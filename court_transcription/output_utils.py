from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from .config import GEMINI_MODEL, REMOVE_REPETITION_LOOPS
from .config import CREATE_MPEG


import re


def remove_repetition_loops(transcript_text: str) -> tuple[str, int]:
    """Remove obvious repeated model-output loops from a transcript.

    Keeps the first copy of a long repeated block and drops the looped copies.
    """

    if not transcript_text:
        return transcript_text, 0

    lines = transcript_text.splitlines()
    out: list[str] = []
    removed = 0
    i = 0

    def normalize_line(line: str) -> str:
        return re.sub(r"\s+", " ", line.strip()).lower()

    normalized = [normalize_line(line) for line in lines]
    max_block_lines = 6
    min_repeats = 8

    while i < len(lines):
        matched = False
        for block_size in range(1, max_block_lines + 1):
            block_end = i + block_size
            if block_end > len(lines):
                continue

            block = normalized[i:block_end]
            if not any(block):
                continue

            repeats = 1
            while (
                i + ((repeats + 1) * block_size) <= len(lines)
                and normalized[
                    i + (repeats * block_size): i + ((repeats + 1) * block_size)
                ] == block
            ):
                repeats += 1

            if repeats >= min_repeats:
                out.extend(lines[i:block_end])
                removed += (repeats - 1) * block_size
                i += repeats * block_size
                matched = True
                break

        if not matched:
            out.append(lines[i])
            i += 1

    collapsed: list[str] = []
    i = 0
    keep_repeated_utterances = 1
    min_utterance_repeats = 6

    def normalize_utterance(line: str) -> str:
        text = re.sub(r"^\[?Speaker\s*\d+\]?:\s*", "", line.strip(), flags=re.IGNORECASE)
        text = re.sub(r"[.?.,;:!?\u0964\u0df4]+$", "", text)
        text = re.sub(r"\s+", " ", text).strip().lower()
        return text

    while i < len(out):
        utterance = normalize_utterance(out[i])
        if not utterance:
            collapsed.append(out[i])
            i += 1
            continue

        j = i + 1
        while j < len(out) and normalize_utterance(out[j]) == utterance:
            j += 1

        repeat_count = j - i
        if repeat_count >= min_utterance_repeats or (repeat_count >= 3 and len(utterance) <= 30):
            collapsed.extend(out[i:i + keep_repeated_utterances])
            removed += repeat_count - keep_repeated_utterances
        else:
            collapsed.extend(out[i:j])
        i = j

    return "\n".join(collapsed), removed

def normalize_transcript_speakers(transcript_text: str) -> str:
    """Post-process transcript to improve speaker label stability.

    1. Renumber [Speaker N] to contiguous numbering in order of first appearance.
       This fixes skips like Speaker 4 without Speaker 3.
    2. If a speaker says "my name is: X" (or "my name is X"), relabel that
       speaker to [X] for the remainder of the transcript.

    This is best-effort text normalization; it cannot fix mis-attribution caused
    by the model itself.
    """

    if not transcript_text:
        return transcript_text

    lines = transcript_text.splitlines()

    # Pass 1: parse labels and build contiguous speaker mapping.
    speaker_order: list[str] = []
    seen: set[str] = set()
    label_re = re.compile(r'^\[(?P<label>[^\]]+)\]:\s*(?P<text>.*)$')

    for ln in lines:
        m = label_re.match(ln)
        if not m:
            continue
        label = m.group('label').strip()
        if label not in seen:
            seen.add(label)
            speaker_order.append(label)

    contiguous_map: dict[str, str] = {}
    speaker_n_re = re.compile(r'^Speaker\s*(\d+)$', re.IGNORECASE)
    next_num = 1

    for label in speaker_order:
        if speaker_n_re.match(label):
            contiguous_map[label] = f"Speaker {next_num}"
            next_num += 1
        else:
            # Keep non-standard labels as-is.
            contiguous_map[label] = label

    # Pass 2: walk lines, capture names, relabel forward.
    # We only capture English "my name is" as requested.
    name_re = re.compile(r'\bmy\s+name\s+is\s*:??\s*(?P<name>[A-Za-z][A-Za-z .\'\-]{0,80})', re.IGNORECASE)

    named_label_for: dict[str, str] = {}  # contiguous label -> Name
    used_names: set[str] = set()

    out_lines: list[str] = []
    for ln in lines:
        m = label_re.match(ln)
        if not m:
            out_lines.append(ln)
            continue

        raw_label = m.group('label').strip()
        text = m.group('text')

        base_label = contiguous_map.get(raw_label, raw_label)

        # Capture name if present.
        nm = name_re.search(text)
        if nm:
            name = nm.group('name').strip()
            # Truncate at common sentence boundaries to avoid capturing the rest of a sentence.
            for cut in ('.', ',', ';', ':', '!', '?'):
                if cut in name:
                    name = name.split(cut, 1)[0].strip()
            # Avoid collisions.
            if name and name not in used_names:
                named_label_for[base_label] = name
                used_names.add(name)

        final_label = named_label_for.get(base_label, base_label)
        out_lines.append(f"[{final_label}]: {text}" if text is not None else f"[{final_label}]:")

    return "\n".join(out_lines)


def save_results_locally(
    audio_uris: list,
    results: dict,
    translate_langs: list,
    include_summary: bool,
    output_dir: str = "transcripts",
):
    lang_names = {"si": "Sinhala", "ta": "Tamil", "en": "English"}
    saved = []
    today = datetime.now().strftime("%Y-%m-%d")

    for idx, uri in enumerate(audio_uris):
        filename_stem = uri.split("/")[-1].rsplit(".", 1)[0]
        file_dir = os.path.join(output_dir, today, filename_stem)
        Path(file_dir).mkdir(parents=True, exist_ok=True)

        print(f"\n  📄 Saving files for: {filename_stem}")
        print(f"     📁 Folder: {file_dir}")

        transcript_id = f"{idx}|{filename_stem}|transcript"
        transcript_text = results.get(transcript_id, "")
        transcript_text = normalize_transcript_speakers(transcript_text)
        removed_repeated_lines = 0
        if REMOVE_REPETITION_LOOPS:
            transcript_text, removed_repeated_lines = remove_repetition_loops(transcript_text)

        if transcript_text:
            txt_path = os.path.join(file_dir, "transcript.txt")
            header = build_header(uri, "COURT AUDIO TRANSCRIPT", "Original transcript — all languages preserved in their own script")
            write_txt(txt_path, header, transcript_text)
            saved.append(txt_path)
            print(f"     💾 Transcript saved → {txt_path}")
            if CREATE_MPEG:
                mpeg_path = os.path.join(file_dir, "transcript.mp3")
                created = transcript_text_to_mpeg_file(transcript_text, mpeg_path, lang="en")
                if created:
                    saved.append(created)
                    print(f"     🎵 MPEG audio saved → {created}")
            if removed_repeated_lines:
                print(f"     WARNING Removed {removed_repeated_lines} repeated model-output line(s)")
        else:
            print(f"     ⚠️  No transcript result found for {filename_stem}")

        for lang in translate_langs:
            trans_id = f"{idx}|{filename_stem}|translate_{lang}"
            trans_text = results.get(trans_id, "")
            lang_name = lang_names[lang]

            if trans_text:
                txt_path = os.path.join(file_dir, f"translation_{lang_name.lower()}.txt")
                header = build_header(uri, f"TRANSLATION — {lang_name.upper()}", f"Full translation of the audio into {lang_name}")
                write_txt(txt_path, header, trans_text)
                saved.append(txt_path)
                print(f"     💾 {lang_name} translation saved → {txt_path}")
            else:
                print(f"     ⚠️  No {lang_name} translation result found for {filename_stem}")

        if include_summary:
            summary_id = f"{idx}|{filename_stem}|summary"
            summary_text = results.get(summary_id, "")

            if summary_text:
                txt_path = os.path.join(file_dir, "summary.txt")
                header = build_header(uri, "CASE SUMMARY", "summary of the court audio")
                write_txt(txt_path, header, summary_text)
                saved.append(txt_path)
                print(f"     💾 Summary saved → {txt_path}")
            else:
                print(f"     ⚠️  No summary result found for {filename_stem}")

    return saved


def build_header(uri: str, title: str, description: str) -> str:
    lines = []
    lines.append(title)
    lines.append("=" * 60)
    lines.append(f"Source File  : {uri}")

    lines.append("=" * 60)
    lines.append("")
    return "\n".join(lines)


def write_txt(path: str, header: str, content: str):
    with open(path, "w", encoding="utf-8") as f:
        f.write(header)
        f.write(content)
        f.write("\n\n" + "=" * 60 + "\nEND")


def transcript_text_to_mpeg_file(transcript_text: str, out_path: str, lang: str = "en") -> str | None:
    """Convert `transcript_text` to an MP3 (MPEG audio) file at `out_path`.

    Uses gTTS (Google Text-to-Speech). Returns the path on success, or None.
    """
    if not transcript_text or not transcript_text.strip():
        return None

    try:
        # Import here so the rest of the codebase doesn't require gTTS unless used.
        from gtts import gTTS

        tts = gTTS(text=transcript_text, lang=lang)
        # Ensure parent dir exists
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        tts.save(out_path)
        return out_path
    except Exception as e:
        print(f"     ⚠️  Could not create MPEG audio: {e}")
        return None
