from __future__ import annotations

import json
import time

from google.genai.types import CreateBatchJobConfig, HttpOptions, JobState

from .config import BATCH_FALLBACK_MODEL, BATCH_MODEL_CANDIDATES, GEMINI_MODEL, LOCATION, PROJECT_ID, SPEAKER_ID_MODE, TRANSCRIPTION_QUALITY
from .gcs_utils import get_mime_type
from .prompts import SUMMARY_PROMPT, TRANSLATION_PROMPT, build_transcription_prompt


def _normalize_vertex_model_name(model: str) -> str:
    """
    Vertex AI publisher models are resource names like:
      publishers/google/models/gemini-2.0-flash-001

    The batches API can require the full resource name even when other calls
    accept the short model id (e.g. "gemini-2.0-flash-001").
    """
    model = (model or "").strip()
    if not model:
        return model
    if "/" in model:
        return model
    return f"publishers/google/models/{model}"


def build_transcription_jsonl(audio_uris: list, jsonl_local_path: str, quality: str | None = None):
    quality = (quality or TRANSCRIPTION_QUALITY or "fast").strip().lower()
    prompt_text = build_transcription_prompt(SPEAKER_ID_MODE, quality).strip()

    # Lower temperature helps factual/wording accuracy and reduces "creative" fills.
    temperature = 0.0
    gen_config = {"temperature": temperature, "topP": 0.9, "maxOutputTokens": 65535}

    with open(jsonl_local_path, "w", encoding="utf-8") as f:
        for idx, uri in enumerate(audio_uris):
            mime = get_mime_type(uri)
            filename_stem = uri.split("/")[-1].rsplit(".", 1)[0]
            file_part = {"fileData": {"fileUri": uri, "mimeType": mime}}

            request_id = f"{idx}|{filename_stem}|transcript"
            entry = {
                "id": request_id,
                "request": {
                    "contents": [
                        {
                            "role": "user",
                            "parts": [file_part, {"text": prompt_text}],
                        }
                    ],
                    "generationConfig": gen_config,
                },
            }
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"  OK Transcription batch input created: {jsonl_local_path}")


def build_text_jsonl(
    audio_uris: list,
    transcripts: dict,
    translate_langs: list,
    include_summary: bool,
    jsonl_local_path: str,
):
    with open(jsonl_local_path, "w", encoding="utf-8") as f:
        for idx, uri in enumerate(audio_uris):
            filename_stem = uri.split("/")[-1].rsplit(".", 1)[0]
            transcript_key = f"{idx}|{filename_stem}|transcript"
            transcript_text = transcripts.get(transcript_key, "")
            gen_config = {"temperature": 0.1, "maxOutputTokens": 65535}

            if not transcript_text:
                print(f"  ⚠️  No transcript found for {filename_stem} — skipping text jobs")
                continue

            for lang in translate_langs:
                request_id = f"{idx}|{filename_stem}|translate_{lang}"
                prompt = TRANSLATION_PROMPT[lang].strip()
                full_text = f"{prompt}\n\n{transcript_text}"
                entry = {
                    "id": request_id,
                    "request": {
                        "contents": [{
                            "role": "user",
                            "parts": [{"text": full_text}]
                        }],
                        "generationConfig": gen_config
                    }
                }
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

            if include_summary:
                request_id = f"{idx}|{filename_stem}|summary"
                full_text = f"{SUMMARY_PROMPT.strip()}\n\n{transcript_text}"
                entry = {
                    "id": request_id,
                    "request": {
                        "contents": [{
                            "role": "user",
                            "parts": [{"text": full_text}]
                        }],
                        "generationConfig": gen_config
                    }
                }
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"  ✅ Translation/summary batch input created: {jsonl_local_path}")


def submit_batch_job(input_gcs_uri: str, output_gcs_prefix: str, model_override: str | None = None):
    from google import genai
    from google.genai import errors as genai_errors

    client = genai.Client(
        vertexai=True,
        project=PROJECT_ID,
        location=LOCATION,
        # v1beta1 is required for model listing in this project/region and has
        # the most complete publisher-model surface.
        http_options=HttpOptions(api_version="v1beta1"),
    )

    requested_model = (model_override or GEMINI_MODEL or "").strip()

    print("\n  Submitting batch job to Vertex AI...")
    print(f"  Model  : {requested_model}")
    print(f"  Input  : {input_gcs_uri}")
    print(f"  Output : {output_gcs_prefix}")

    model_candidates: list[str] = []

    def add_candidate(model_name: str) -> None:
        model_name = (model_name or "").strip()
        if not model_name:
            return
        if model_name not in model_candidates:
            model_candidates.append(model_name)
        normalized = _normalize_vertex_model_name(model_name)
        if normalized and normalized not in model_candidates:
            model_candidates.append(normalized)

    # If the user provided an explicit candidate list (via .env), try those in order.
    # Otherwise, start with the requested model.
    if BATCH_MODEL_CANDIDATES:
        for m in BATCH_MODEL_CANDIDATES:
            add_candidate(m)
    else:
        add_candidate(requested_model)

    # Fallback model: used when a requested model isn't supported by batches.
    add_candidate(BATCH_FALLBACK_MODEL or "gemini-2.5-flash")

    job = None
    used_model: str | None = None
    last_err: Exception | None = None

    for m in model_candidates or [requested_model]:
        try:
            job = client.batches.create(
                model=m,
                src=input_gcs_uri,
                config=CreateBatchJobConfig(dest=output_gcs_prefix),
            )
            used_model = m
            break
        except genai_errors.ClientError as e:
            last_err = e
            msg = str(getattr(e, "message", "")) or str(e)
            if "does not exist" in msg.lower() or "not_found" in msg.lower():
                continue
            raise

    if job is None:
        print("\n  Failed to submit batch job with the configured model(s).")
        # Best-effort hint: list Gemini publisher models visible in this region.
        try:
            import itertools

            gemini_models: list[str] = []
            for model_obj in itertools.islice(client.models.list(), 5000):
                name = getattr(model_obj, "name", "")
                if "gemini" in name.lower():
                    gemini_models.append(name)
            if gemini_models:
                print("  Gemini models available in this project/region include:")
                for name in gemini_models[:30]:
                    print(f"   - {name}")
        except Exception:
            pass

        if last_err is not None:
            raise last_err
        raise RuntimeError("Batch job submission failed (unknown error).")

    if used_model and requested_model and used_model != requested_model:
        print(f"  Using model: {used_model} (requested: {requested_model})")

    print("\n  OK Job submitted!")
    print(f"  Job name  : {job.name}")
    print(f"  Job state : {job.state}")

    return job, client



def wait_for_batch_job(job, client) -> bool:
    print("\n  ⏳ Waiting for Google to process all files...")
    print("     (Checking every 30 seconds — this may take a while for long audio)\n")

    start_time = time.time()

    while job.state not in (JobState.JOB_STATE_SUCCEEDED, JobState.JOB_STATE_FAILED, JobState.JOB_STATE_CANCELLED):
        elapsed = int(time.time() - start_time)
        minutes = elapsed // 60
        seconds = elapsed % 60
        print(f"     [{minutes:02d}:{seconds:02d}] Status: {job.state.name} — still processing...")
        time.sleep(30)

        for attempt in range(5):
            try:
                job = client.batches.get(name=job.name)
                break
            except Exception as e:
                if attempt < 4:
                    wait = (attempt + 1) * 10
                    print(f"     ⚠️  Network error polling status (attempt {attempt+1}/5) — retrying in {wait}s...")
                    time.sleep(wait)
                else:
                    print(f"     ❌ Failed to get job status after 5 attempts: {e}")
                    print(f"     💡 Job name: {job.name}")
                    raise

    elapsed = int(time.time() - start_time)
    minutes = elapsed // 60
    seconds = elapsed % 60

    if job.state.name == "JOB_STATE_SUCCEEDED":
        print(f"\n  ✅ All done! Completed in {minutes}m {seconds}s")
        return True, job

    print(f"\n  ❌ Job failed after {minutes}m {seconds}s")
    print(f"  Error: {job.error}")
    return False, job
