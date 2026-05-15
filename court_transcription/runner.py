from __future__ import annotations

import os
import tempfile
from datetime import datetime

from .batch_jobs import (
    build_text_jsonl,
    build_transcription_jsonl,
    submit_batch_job,
    wait_for_batch_job,
)
from .config import ACCURATE_MODEL, FAST_MODEL, INPUT_BUCKET, OUTPUT_BUCKET, GEMINI_MODEL, LOCATION, PROJECT_ID, TRANSCRIPTION_QUALITY
from .gcs_utils import download_and_parse_results, list_audio_files_in_bucket, upload_to_gcs
from .interactive import ask_gcs_audio_location, ask_summary_option, ask_translation_options, ask_transcription_quality, select_files_interactively, upload_local_audio_files
from .output_utils import save_results_locally


def main():
    print("\n" + "=" * 60)
    print("   Vertex AI Gemini — Court Audio Batch Transcription")
    print("=" * 60)
    print(f"   Project  : {PROJECT_ID}")
    print(f"   Location : {LOCATION}")
    print(f"   Model    : {GEMINI_MODEL}")
    print(f"   Bucket   : gs://{INPUT_BUCKET}")
    print("=" * 60)

    upload_now = input("\nUpload new audio files to the input bucket now? (yes / no): ").strip().lower()
    uploaded_uris: list[str] = []
    if upload_now in ("yes", "y"):
        uploaded_uris = upload_local_audio_files(INPUT_BUCKET)

    transcription_quality = ask_transcription_quality(TRANSCRIPTION_QUALITY)
    transcription_model = ACCURATE_MODEL if transcription_quality == "accurate" else FAST_MODEL

    gcs_audio_prefix = ask_gcs_audio_location()
    print("\n📂 Scanning GCS bucket for audio files...\n")
    all_uris = list_audio_files_in_bucket(INPUT_BUCKET, prefix=gcs_audio_prefix)

    if uploaded_uris:
        # Ensure newly uploaded files show up first in the interactive list.
        # We preserve the upload order and then append the rest of the bucket.
        ordered: list[str] = []
        seen: set[str] = set()
        for u in uploaded_uris:
            if gcs_audio_prefix and f"/{gcs_audio_prefix}" not in u:
                continue
            if u not in seen:
                ordered.append(u)
                seen.add(u)
        for u in all_uris:
            if u not in seen:
                ordered.append(u)
                seen.add(u)
        all_uris = ordered

    if not all_uris:
        print("❌ No audio files found. Upload your files to the bucket first.")
        return

    print(f"\n✅ Found {len(all_uris)} audio file(s).\n")

    audio_uris = select_files_interactively(all_uris)
    translate_langs = ask_translation_options()
    include_summary = ask_summary_option()

    lang_names = {"si": "Sinhala", "ta": "Tamil", "en": "English"}
    total_tasks = len(audio_uris) * (1 + len(translate_langs) + (1 if include_summary else 0))

    print("\n" + "─" * 60)
    print("  📋 TASK SUMMARY")
    print("─" * 60)
    print(f"  Audio files     : {len(audio_uris)}")
    print(f"  Transcription   : Always included ({transcription_quality})")
    if translate_langs:
        print(f"  Translations    : {', '.join(lang_names[l] for l in translate_langs)}")
    else:
        print(f"  Translations    : None")
    print(f"  Summary         : {'✅ Yes' if include_summary else 'No'}")
    print(f"  Total Gemini requests to Google: {total_tasks}")
    print("─" * 60)
    print()

    confirm = input("  ▶ Start processing? (yes / no): ").strip().lower()
    if confirm not in ("yes", "y"):
        print("  ❌ Cancelled.")
        return
    
    
    #Start the process and track time


    process_start_time = datetime.now()
    print("\n" + "=" * 60)
    print(f"  Process started : {process_start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    print("\n📝 Building transcription batch input...")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    jsonl_filename = f"batch_transcription_{timestamp}.jsonl"
    jsonl_local = os.path.join(tempfile.gettempdir(), jsonl_filename)
    jsonl_gcs_blob = f"batch_inputs/{jsonl_filename}"

    build_transcription_jsonl(audio_uris, jsonl_local, quality=transcription_quality)

    print("\n📤 Uploading transcription batch input to GCS...")
    jsonl_gcs_uri = upload_to_gcs(jsonl_local, INPUT_BUCKET, jsonl_gcs_blob)

    output_gcs_prefix_1 = f"gs://{OUTPUT_BUCKET}/batch_outputs/{timestamp}_transcription/"

    print("\n🚀 Submitting transcription job to Vertex AI...\n")
    job, client = submit_batch_job(jsonl_gcs_uri, output_gcs_prefix_1, model_override=transcription_model)
    success, job = wait_for_batch_job(job, client)

    if not success:
        print("\n❌ Transcription job failed.")
        return

    print("\n📥 Downloading transcription results...\n")
    transcripts = download_and_parse_results(output_gcs_prefix_1)

    if not transcripts:
        print("⚠️  No transcription results found.")
        return

    needs_job2 = translate_langs or include_summary

    if needs_job2:
        print("\n📝 Building translation/summary batch input...")
        jsonl_filename2 = f"batch_text_{timestamp}.jsonl"
        jsonl_local2 = os.path.join(tempfile.gettempdir(), jsonl_filename2)
        jsonl_gcs_blob2 = f"batch_inputs/{jsonl_filename2}"

        build_text_jsonl(audio_uris, transcripts, translate_langs, include_summary, jsonl_local2)

        print("\n📤 Uploading translation/summary batch input to GCS...")
        jsonl_gcs_uri2 = upload_to_gcs(jsonl_local2, INPUT_BUCKET, jsonl_gcs_blob2)

        output_gcs_prefix_2 = f"gs://{OUTPUT_BUCKET}/batch_outputs/{timestamp}_text/"

        print("\n🚀 Submitting translation/summary job to Vertex AI...\n")
        job2, client2 = submit_batch_job(jsonl_gcs_uri2, output_gcs_prefix_2, model_override=FAST_MODEL)
        success2, job2 = wait_for_batch_job(job2, client2)

        if not success2:
            print("\n❌ Translation/summary job failed.")
            return

        print("\n📥 Downloading translation/summary results...\n")
        text_results = download_and_parse_results(output_gcs_prefix_2)
        all_results = {**transcripts, **text_results}
    else:
        all_results = transcripts

    print("\n💾 Saving all results to your local machine...\n")
    saved_files = save_results_locally(audio_uris, all_results, translate_langs, include_summary)

    print("\n" + "=" * 60)
    print(f"  ✅ All done! {len(saved_files)} file(s) saved.")


    #get the end time and calculate elapsed time

    process_end_time = datetime.now()
    elapsed_seconds = int((process_end_time - process_start_time).total_seconds())
    hours, remainder = divmod(elapsed_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"  Process ended   : {process_end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Elapsed time    : {hours:02d}:{minutes:02d}:{seconds:02d}")
    today = datetime.now().strftime("%Y-%m-%d")
    print(f"  📁 Location: ./transcripts/{today}/")
    for saved_file in saved_files:
        rel = os.path.relpath(saved_file, "transcripts")
        print(f"  • {rel}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
