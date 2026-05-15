from __future__ import annotations

from .config import INPUT_BUCKET, TRANSCRIPTION_QUALITY
from .gcs_utils import SUPPORTED_AUDIO_EXTENSIONS, upload_audio_file


def ask_gcs_audio_location() -> str | None:
    print("\n" + "-" * 60)
    print("  GCS AUDIO LOCATION")
    print("-" * 60)
    print("  [1] All audio files in the bucket")
    print("  [2] Manual uploads only (uploads/manual/)")
    print()

    raw = input("  > Choose GCS location (1/2) [default: 1]: ").strip().lower()
    if raw in ("2", "manual", "m", "uploads/manual"):
        print("  Manual upload path selected: uploads/manual/")
        return "uploads/manual/"

    print("  Full bucket selected.")
    return None

def select_files_interactively(all_uris: list) -> list:
    print("\n" + "┌" + "─" * 58 + "┐")
    print("│  📂 Files found in your GCS bucket:" + " " * 21 + "│")
    print("├" + "─" * 58 + "┤")

    for i, uri in enumerate(all_uris, start=1):
        filename = uri.replace(f"gs://{INPUT_BUCKET}/", "")
        display = filename if len(filename) <= 50 else "..." + filename[-47:]
        print(f"│  [{i:>2}]  {display:<50}  │")

    print("└" + "─" * 58 + "┘")
    print()
    print("  💡 How to select:")
    print("     • Single file   → type:  1")
    print("     • Multiple      → type:  1,3,5")
    print("     • Range         → type:  1-5")
    print("     • All files     → type:  all")
    print()

    while True:
        raw = input("  ▶ Enter your selection: ").strip().lower()

        if not raw:
            print("  ⚠️  Nothing entered. Please try again.\n")
            continue

        if raw == "all":
            return all_uris

        selected_indices = set()
        parts = raw.replace(" ", "").split(",")
        valid = True

        for part in parts:
            if "-" in part:
                bounds = part.split("-")
                if len(bounds) == 2 and bounds[0].isdigit() and bounds[1].isdigit():
                    selected_indices.update(range(int(bounds[0]), int(bounds[1]) + 1))
                else:
                    print(f"  ❌ Invalid range: '{part}'. Use format like 1-5\n")
                    valid = False
                    break
            elif part.isdigit():
                selected_indices.add(int(part))
            else:
                print(f"  ❌ Invalid input: '{part}'. Use numbers only.\n")
                valid = False
                break

        if not valid:
            continue

        out_of_range = [n for n in selected_indices if n < 1 or n > len(all_uris)]
        if out_of_range:
            print(f"  ❌ Numbers out of range: {out_of_range}. Valid: 1–{len(all_uris)}\n")
            continue

        selected_uris = [all_uris[i - 1] for i in sorted(selected_indices)]

        print(f"\n  ✅ You selected {len(selected_uris)} file(s):")
        for uri in selected_uris:
            print(f"     🎵 {uri.replace(f'gs://{INPUT_BUCKET}/', '')}")
        print()

        confirm = input("  ▶ Confirm? (yes / no): ").strip().lower()
        if confirm in ("yes", "y"):
            return selected_uris
        if confirm in ("no", "n"):
            print("\n  🔄 Restarting selection...\n")
            return select_files_interactively(all_uris)
        print("  ⚠️  Please type 'yes' or 'no'\n")


def ask_translation_options() -> list:
    print("\n" + "─" * 60)
    print("  🌐 TRANSLATION OPTIONS")
    print("─" * 60)
    print("  Do you want translations of the transcript?\n")
    print("  Available languages:")
    print("     [1]  Sinhala (සිංහල)")
    print("     [2]  Tamil (தமிழ்)")
    print("     [3]  English")
    print("     [0]  No translation needed")
    print()
    print("  You can select multiple: e.g. type  1,2  for Sinhala + Tamil")
    print("                                  type  1,2,3  for all three")
    print()

    raw = input("  ▶ Enter your choice: ").strip()

    if raw == "0" or raw == "":
        print("  ℹ️  No translation will be generated.")
        return []

    lang_map = {"1": "si", "2": "ta", "3": "en"}
    selected = []

    for part in raw.replace(" ", "").split(","):
        if part in lang_map:
            lang = lang_map[part]
            if lang not in selected:
                selected.append(lang)
        else:
            print(f"  ⚠️  Ignoring invalid option: '{part}'")

    lang_names = {"si": "Sinhala", "ta": "Tamil", "en": "English"}
    if selected:
        names = [lang_names[l] for l in selected]
        print(f"  ✅ Translation selected: {', '.join(names)}")
    else:
        print("  ℹ️  No valid options selected — no translation will be generated.")

    return selected


def ask_summary_option() -> bool:
    print("\n" + "─" * 60)
    print("  📋 SUMMARY OPTION")
    print("─" * 60)
    print("  Do you want a summary of each audio file?\n")
    print("  The summary will include: case overview, speakers identified,")
    print("  key points discussed, and outcome. Written in English.\n")

    raw = input("  ▶ Generate summary? (yes / no): ").strip().lower()

    if raw in ("yes", "y"):
        print("  ✅ Summary will be generated.")
        return True

    print("  ℹ️  No summary will be generated.")
    return False


def ask_transcription_quality(default: str | None = None) -> str:
    default = (default or TRANSCRIPTION_QUALITY or "fast").strip().lower()
    if default not in ("fast", "accurate"):
        default = "fast"

    print("\n" + "-" * 60)
    print("  TRANSCRIPTION QUALITY")
    print("-" * 60)
    print("  [1] Fast     (gemini flash; good quality; quickest)")
    print("  [2] Accurate (gemini pro; best accuracy; slower)")
    print()

    prompt = "  > Choose quality (1/2)"
    prompt += " [default: 1]: " if default == "fast" else " [default: 2]: "

    raw = input(prompt).strip().lower()
    if not raw:
        return default

    if raw in ("1", "fast", "f"):
        return "fast"
    if raw in ("2", "accurate", "a"):
        return "accurate"

    print("  Invalid choice; using default.")
    return default


def ask_upload_conversion() -> bool:
    print()
    print("  Upload mode:")
    print("     [1] Upload original file directly (single audio file, no conversion)")
    print("     [2] Convert to FLAC, then upload")
    print()

    raw = input("  > Choose upload mode (1/2) [default: 1]: ").strip().lower()
    if raw in ("2", "flac", "convert", "c"):
        print("  FLAC conversion enabled for this upload.")
        return True

    print("  Direct upload selected. The original audio file will be sent as one GCS object.")
    return False

def upload_local_audio_files(bucket_name: str) -> list[str]:
    print("\n" + "-" * 60)
    print("  UPLOAD NEW AUDIO")
    print("-" * 60)
    print("  Paste a local file path to upload to your input bucket.")
    print(f"  Supported types: {', '.join(SUPPORTED_AUDIO_EXTENSIONS)}")
    print("  Tip: you can paste multiple paths separated by commas.")
    print()

    raw = input("  > Local file path(s) (blank to cancel): ").strip()
    if not raw:
        print("  No upload requested.")
        return []

    convert_to_flac = ask_upload_conversion()
    paths = [p.strip() for p in raw.split(',') if p.strip()]

    # If user chose direct upload but provided WAV files, offer FLAC conversion
    if not convert_to_flac:
        has_wav = any(p.lower().endswith('.wav') for p in paths)
        if has_wav:
            print()
            print("  ⚠️  WAV files detected. Some systems prefer FLAC for transcription.")
            raw_wav = input("  ▶ Convert WAV files to FLAC before upload? (yes/no) [default: yes]: ").strip().lower()
            if raw_wav == "" or raw_wav in ("yes", "y"):
                convert_to_flac = True
                print("  FLAC conversion enabled for WAV files.")
            else:
                print("  Proceeding with direct WAV upload.")
    uploaded: list[str] = []

    for pth in paths:
        try:
            print(f"\n  Uploading: {pth}")
            uris = upload_audio_file(pth, bucket_name, convert_to_flac=convert_to_flac)
            uploaded.extend(uris)
        except Exception as e:
            print(f"  Failed to upload {pth}: {e}")

    if uploaded:
        print(f"\n  Uploaded {len(uploaded)} file(s):")
        for uri in uploaded:
            print(f"   - {uri}")

    return uploaded
