from __future__ import annotations

import json

from google.cloud import storage


from .config import FLAC_CHANNELS, FLAC_COMPRESSION_LEVEL, FLAC_SAMPLE_RATE, GCS_UPLOAD_CHUNK_SIZE_MB, GCS_UPLOAD_TIMEOUT

SUPPORTED_AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".mp4", ".m4a", ".opus")
LIST_AUDIO_EXTENSIONS = SUPPORTED_AUDIO_EXTENSIONS


def _get_ffmpeg_exe() -> str:
    """Return an ffmpeg executable path (bundled via imageio-ffmpeg)."""
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        return get_ffmpeg_exe()
    except Exception as e:
        raise RuntimeError(
            "ffmpeg is required to convert audio to FLAC. "
            "Install dependency: pip install imageio-ffmpeg"
        ) from e


def _convert_to_flac(input_path: str, output_path: str) -> None:
    """Convert any supported audio to FLAC using ffmpeg."""
    import subprocess

    ffmpeg = _get_ffmpeg_exe()

    # Clamp/validate settings
    sr = 16000
    ch = 1
    lvl = 5
    try:
        sr = int(FLAC_SAMPLE_RATE) if FLAC_SAMPLE_RATE else 16000
    except Exception:
        sr = 16000
    try:
        ch = int(FLAC_CHANNELS) if FLAC_CHANNELS else 1
    except Exception:
        ch = 1
    try:
        lvl = int(FLAC_COMPRESSION_LEVEL) if FLAC_COMPRESSION_LEVEL else 5
    except Exception:
        lvl = 5

    if sr < 8000:
        sr = 8000
    if sr > 48000:
        sr = 48000
    if ch not in (1, 2):
        ch = 1
    if lvl < 0:
        lvl = 0
    if lvl > 12:
        lvl = 12

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        input_path,
        "-vn",
        "-ac",
        str(ch),
        "-ar",
        str(sr),
        "-c:a",
        "flac",
        "-compression_level",
        str(lvl),
        output_path,
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"ffmpeg convert failed: {err}")


def get_mime_type(uri: str) -> str:
    ext = uri.lower().rsplit(".", 1)[-1]
    return {
        "mp3": "audio/mp3",
        "wav": "audio/wav",
        "flac": "audio/flac",
        "ogg": "audio/ogg",
        "mp4": "audio/mp4",
        "m4a": "audio/mp4",
        "opus": "audio/ogg",
    }.get(ext, "audio/mp3")


def list_audio_files_in_bucket(bucket_name: str, prefix: str | None = None) -> list:
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    list_prefix = (prefix or "").strip().lstrip("/")
    blobs = bucket.list_blobs(prefix=list_prefix or None)

    supported = LIST_AUDIO_EXTENSIONS
    if list_prefix:
        print(f"  Filtering GCS path: gs://{bucket_name}/{list_prefix}")
    uris = []

    for blob in blobs:
        if blob.name.lower().endswith(supported):
            uri = f"gs://{bucket_name}/{blob.name}"
            uris.append(uri)
            print(f"  Found: {uri}")

    return uris


def upload_to_gcs(local_path: str, bucket_name: str, gcs_blob_name: str) -> str:
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(gcs_blob_name)

    # This is only the HTTP transfer chunk size used by GCS resumable uploads.
    # It does not split the audio for transcription; Gemini receives one GCS
    # file URI per batch request and Google manages the processing load.
    try:
        chunk_mb = int(GCS_UPLOAD_CHUNK_SIZE_MB) if GCS_UPLOAD_CHUNK_SIZE_MB else 16
    except Exception:
        chunk_mb = 16
    if chunk_mb <= 0:
        chunk_mb = 16
    blob.chunk_size = max(256 * 1024, chunk_mb * 1024 * 1024)

    timeout_s = 900
    try:
        timeout_s = int(GCS_UPLOAD_TIMEOUT) if GCS_UPLOAD_TIMEOUT else 900
    except Exception:
        timeout_s = 900

    # Use resumable upload path under the hood; timeout applies per request.
    blob.upload_from_filename(local_path, timeout=timeout_s)

    uri = f"gs://{bucket_name}/{gcs_blob_name}"
    print(f"  OK Uploaded to GCS: {uri}")
    return uri
def download_and_parse_results(output_gcs_prefix: str) -> dict:
    storage_client = storage.Client()

    path = output_gcs_prefix.replace("gs://", "")
    bucket_name = path.split("/")[0]
    prefix = "/".join(path.split("/")[1:])

    bucket = storage_client.bucket(bucket_name)
    blobs = list(bucket.list_blobs(prefix=prefix))

    results = {}

    for blob in blobs:
        if not blob.name.endswith(".jsonl"):
            continue

        print(f"  📥 Reading results: gs://{bucket_name}/{blob.name}")
        content = blob.download_as_text(encoding="utf-8")

        for line in content.strip().split("\n"):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                request_id = data.get("id", "")
                status = data.get("status", "")

                if status and status != "OK" and not data.get("response"):
                    print(f"    ⚠️  Request {request_id} failed: {status}")
                    continue

                response = data.get("response", {})
                candidates = response.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if parts:
                        text = parts[0].get("text", "")
                        results[request_id] = text

            except json.JSONDecodeError as e:
                print(f"    ⚠️  Could not parse result line: {e}")

    print(f"\n  ✅ Parsed {len(results)} result(s) from GCS")
    return results


def upload_audio_file(
    local_path: str,
    bucket_name: str,
    prefix: str = "uploads/manual",
    convert_to_flac: bool = False,
) -> list[str]:
    """Upload one local audio file to GCS.

    Returns a single-item list so the caller can keep its existing multi-file flow.
    """
    from datetime import datetime
    from pathlib import Path
    import tempfile

    p = Path(str(local_path).strip().strip('"')).expanduser()
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"File not found: {p}")

    ext = p.suffix.lower()
    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        raise ValueError(f"Unsupported audio type: {ext}. Supported: {SUPPORTED_AUDIO_EXTENSIONS}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    upload_base = p.stem.replace(" ", "_")

    if not convert_to_flac:
        upload_name = f"{upload_base}{ext}"
        blob_name = f"{prefix}/{ts}_{upload_name}"
        uri = upload_to_gcs(str(p), bucket_name, blob_name)
        return [uri]

    tmp_dir = Path(tempfile.gettempdir())
    flac_path = tmp_dir / f"{ts}_{upload_base}.flac"

    if ext == ".flac":
        # Keep original if already FLAC.
        flac_path = p
    else:
        print(f"  Converting to FLAC: {p.name} -> {flac_path.name}")
        _convert_to_flac(str(p), str(flac_path))

    upload_name = f"{upload_base}.flac"
    blob_name = f"{prefix}/{ts}_{upload_name}"
    uri = upload_to_gcs(str(flac_path), bucket_name, blob_name)
    return [uri]
