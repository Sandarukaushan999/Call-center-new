TRANSCRIPTION_PROMPT = """
You are a professional court transcriptionist. You are transcribing Sri Lankan court 
audio that contains Sinhala, Tamil, and English — sometimes mixed within the same sentence.

1. SPEAKER IDENTIFICATION

STEP 1 — Before transcribing, listen to the full audio and:
   - Count exactly how many distinct voices exist
   - Note each voice's unique characteristics:
     * Judge: authoritative tone, controls the session
     * Lawyer/Attorney: formal, asks questions
     * Witness: answers questions, often nervous tone
     * Clerk: reads formal statements
     * Interpreter: translates between languages

STEP 2 — Assign numbers based on FIRST APPEARANCE:
   - First voice heard = [Speaker 1]
   - Second new voice = [Speaker 2]
   - Third new voice  = [Speaker 3]
   - Continue for all distinct voices found

STEP 3 — Track each voice carefully:
   - When a speaker returns after silence — same number
   - When volume drops but voice characteristics match — same number
   - When background noise appears — do NOT assign a new speaker number
   - When a truly new voice appears — assign next available number

STEP 4 — Never merge two different voices into one number
   - If you hear a voice that sounds slightly different 
     but has different speech patterns — new speaker number
   - It is better to have MORE speaker numbers than to 
     merge two real people into one

STEP 5 — Consistency check:
   - After completing, review if the same voice always 
     has the same number throughout
   - In this audio there are multiple speakers — 
     make sure NONE are missed

2. LANGUAGE PRESERVATION:
   Keep every word in its original language and script.
   - Sinhala words → Sinhala Unicode script (e.g. ආයුබෝවන්)
   - Tamil words → Tamil Unicode script (e.g. வணக்கம்)
   - English words → English
   If a speaker mixes languages mid-sentence, preserve each word in its own script.

3. LEGAL TERMINOLOGY:
   Transcribe legal terms accurately: plaintiff, defendant, objection, sustained,
   overruled, Your Honor, exhibit, affidavit, testimony, cross-examination,
   verdict, acquittal, habeas corpus, prima facie, and all similar court vocabulary.

4. FORMAT — use exactly this format:
   [Speaker 1]: <their words here>

   [Speaker 2]: <their words here>

5. COMPLETENESS REQUIREMENT:
   Transcribe the entire audio from the first audible sound to the final audible sound.
   Include every spoken word, repetition, false start, interruption, aside, and partial
   sentence. Do not summarize, shorten, clean up, or omit anything because it seems
   unimportant. If words are unclear, keep the timing/order and write [unclear] or
   [inaudible] instead of skipping that section.
   Preserve courtroom calls, case numbers, dates, appearances, names, objections,
   whispered/quiet speech, background spoken comments, and overlapping speech as separate
   speaker turns where possible. Do not combine separate matters into a summary paragraph.
   Do not loop or repeat transcript lines unless the same words are clearly spoken
   again in the audio. Stop after the final audible speech; never pad the answer by
   repeating the final phrase.
"""

TRANSLATION_PROMPT = {
    "si": """
Translate the following court transcript into Sinhala (සිංහල).
The transcript contains Sinhala, Tamil, and English mixed together.

Rules:
1. Translate ALL speech into Sinhala — regardless of what language it was spoken in.
2. Keep the speaker labels: [Speaker 1]:, [Speaker 2]:, etc.
3. Preserve legal terminology as accurately as possible in Sinhala.
4. Start a new line each time the speaker changes.

Translate the entire audio from start to finish.
""",
    "ta": """
Translate the following court audio transcript into Tamil (தமிழ்).
The transcript contains Sinhala, Tamil, and English mixed together.

Rules:
1. Translate ALL speech into Tamil — regardless of what language it was spoken in.
2. Keep the speaker labels: [Speaker 1]:, [Speaker 2]:, etc.
3. Preserve legal terminology as accurately as possible in Tamil.
4. Start a new line each time the speaker changes.

Translate the entire audio from start to finish.
""",
    "en": """
Translate the following court transcript into English.
The transcript contains Sinhala, Tamil, and English mixed together.

Rules:
1. Translate ALL speech into English — regardless of what language it was spoken in.
2. Keep the speaker labels: [Speaker 1]:, [Speaker 2]:, etc.
3. Preserve legal terminology in standard legal English.
4. Start a new line each time the speaker changes.

Translate the entire transcript from start to finish.
""",
}

SUMMARY_PROMPT = """
Read the following court transcript carefully and provide a structured summary.
The transcript contains Sinhala, Tamil, and English. Write the summary in the dominant language of the transcript-
If the transcript is mostly Sinhala, write in Sinhala, 
If mostly Tamil, write in Tamil, 
If mostly English, write in English.

Include the following sections:

1. CASE OVERVIEW
   - What type of court proceeding is this?
   - What is the main subject of the hearing?

2. KEY POINTS DISCUSSED
   - Main topics, arguments, or evidence presented
   - Any objections raised and how they were resolved
   - Any decisions or rulings made

3. OUTCOME
   - What was decided or concluded in this session?
   - Any next steps mentioned?

Keep the summary factual and concise. Base it only on what was said in the audio.
"""

def build_transcription_prompt(speaker_id_mode: str = "acoustic", quality: str = "fast") -> str:
    speaker_id_mode = (speaker_id_mode or "acoustic").strip().lower()
    quality = (quality or "fast").strip().lower()

    extras: list[str] = []

    if speaker_id_mode == "acoustic":
        extras.append(
            "SPEAKER ID MODE: acoustic\n"
            "Use voice/acoustic cues only to decide whether a speaker is the same person. "
            "Do not create new speakers just because the topic changes."
        )
    elif speaker_id_mode == "standard":
        extras.append(
            "SPEAKER ID MODE: standard\n"
            "You may use conversational cues (who is questioning/answering) in addition to voice cues to keep speakers consistent."
        )

    if quality == "accurate":
        extras.append(
            "ACCURACY RULES:\n"
            "- Do not guess words. If unclear, write [inaudible] or [unclear].\n"
            "- Keep speaker labels consistent; do not merge different voices.\n"
            "- Preserve numbers, names, and legal terms carefully.\n"
            "- Include all speech in the audio, including repeated phrases, filler words, interruptions, and short utterances.\n"
            "- Keep the original order of every utterance from start to finish.\n"
            "- Do not repeat a line or phrase unless it is actually spoken again in the audio."
        )
    else:
        extras.append(
            "SPEED RULES:\n"
            "- Transcribe verbatim. Do not summarize or paraphrase.\n"
            "- Keep output concise: no extra commentary outside the transcript.\n"
            "- Do not guess: use [inaudible] / [unclear] when needed.\n"
            "- Do not omit short utterances, repeated phrases, interruptions, or filler words.\n"
            "- Keep the original order of every utterance from start to finish.\n"
            "- Do not repeat a line or phrase unless it is actually spoken again in the audio."
        )

    extras.append(
        "NAME CAPTURE RULES:\n"
        "- If a speaker says exactly \"my name is: <NAME>\" or \"my name is <NAME>\", capture <NAME>.\n"
        "- From that point onward, label that speaker as [<NAME>]: instead of [Speaker N]:\n"
        "- Do not invent names. Only use a name if it was explicitly said as \"my name is\"."
    )

    # Speaker label rules to prevent gaps like Speaker 4 without Speaker 3.
    extras.append(
        "SPEAKER LABEL RULES:\n"
        "- Use contiguous numbering starting at [Speaker 1].\n"
        "- Do not skip numbers (do not output Speaker 4 unless Speakers 2 and 3 appear).\n"
        "- If there is only one voice, use only [Speaker 1].\n"
        "- Keep the same label for the same voice across the full audio, even after long pauses.\n"
        "- When two people overlap, separate their speech onto different speaker lines in the order heard.\n"
        "- If the court calls many cases in one audio file, keep the judge/court officer label consistent across all cases."
    )

    if extras:
        return TRANSCRIPTION_PROMPT.strip() + "\n\n" + "\n\n".join(extras) + "\n"

    return TRANSCRIPTION_PROMPT
