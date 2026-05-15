from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)

PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT")
LOCATION = os.getenv("VERTEX_AI_LOCATION", "us-central1")
INPUT_BUCKET = os.getenv("GCS_INPUT_BUCKET")
OUTPUT_BUCKET = os.getenv("GCS_OUTPUT_BUCKET")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
BATCH_FALLBACK_MODEL = os.getenv("BATCH_FALLBACK_MODEL", "").strip()
BATCH_MODEL_CANDIDATES = [m.strip() for m in os.getenv("BATCH_MODEL_CANDIDATES", "").split(",") if m.strip()]
SPEAKER_ID_MODE = os.getenv("SPEAKER_ID_MODE", "acoustic").strip().lower()
TRANSCRIPTION_QUALITY = os.getenv("TRANSCRIPTION_QUALITY", "accurate").strip().lower()  # fast | accurate
FAST_MODEL = os.getenv("FAST_MODEL", "gemini-2.5-flash").strip()
ACCURATE_MODEL = os.getenv("ACCURATE_MODEL", "gemini-2.5-pro").strip()
GCS_UPLOAD_TIMEOUT = int(os.getenv("GCS_UPLOAD_TIMEOUT", "900"))  # seconds
GCS_UPLOAD_CHUNK_SIZE_MB = int(os.getenv("GCS_UPLOAD_CHUNK_SIZE_MB", "16"))
FLAC_SAMPLE_RATE = int(os.getenv("FLAC_SAMPLE_RATE", "16000"))  # Hz
FLAC_CHANNELS = int(os.getenv("FLAC_CHANNELS", "1"))  # 1=mono, 2=stereo
FLAC_COMPRESSION_LEVEL = int(os.getenv("FLAC_COMPRESSION_LEVEL", "5"))  # 0-12
REMOVE_REPETITION_LOOPS = os.getenv("REMOVE_REPETITION_LOOPS", "false").strip().lower() in ("1", "true", "yes", "y")
TIMEOUT = int(os.getenv("TRANSCRIPTION_TIMEOUT", 7200))
CREATE_MPEG = os.getenv("CREATE_MPEG", "false").strip().lower() in ("1", "true", "yes", "y")
