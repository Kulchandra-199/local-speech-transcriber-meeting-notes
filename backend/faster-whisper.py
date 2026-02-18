from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os
import datetime
import librosa
import soundfile as sf
from faster_whisper import WhisperModel
from dataclasses import dataclass
from typing import List, Optional
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

@dataclass
class TranscriptionSegment:
    start: float
    end: float
    text: str

@dataclass
class DiarizationSegment:
    start: float
    end: float
    speaker: str

def align_transcript_with_diarization(transcripts: List[TranscriptionSegment], diarization: List[DiarizationSegment]):
    aligned = []
    last_known_speaker = "UNKNOWN"

    for t in transcripts:
        best_speaker = "UNKNOWN"
        max_overlap = 0.0

        for d in diarization:
            overlap = max(
                0.0,
                min(t.end, d.end) - max(t.start, d.start)
            )

            if overlap > max_overlap:
                max_overlap = overlap
                best_speaker = d.speaker

        # Fallback to last known speaker if no overlap (matching VAD gaps)
        if max_overlap == 0 and last_known_speaker != "UNKNOWN":
            best_speaker = last_known_speaker
        
        if best_speaker != "UNKNOWN":
            last_known_speaker = best_speaker

        aligned.append({
            "speaker": best_speaker,
            "start": round(t.start, 2),
            "end": round(t.end, 2),
            "text": t.text.strip()
        })

    return aligned

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from pyannote.audio import Pipeline

# Initialize faster-whisper model
print("Loading faster-whisper model...")
model = WhisperModel(
    "medium",
    device="cpu",
    compute_type="int8",
    num_workers=4
)
print("Faster-whisper model loaded.")

# Initialize Pyannote Diarization (Optional, requires HF token)
# You can set HF_TOKEN environment variable
# Try loading from repo root if not found in current dir
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))
HF_TOKEN = os.environ.get("HF_TOKEN")
diarization_pipeline = None

if HF_TOKEN:
    print(f"HF_TOKEN found (starts with: {HF_TOKEN[:8]}...)")
    try:
        print("Loading pyannote diarization pipeline...")
        diarization_pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            token=HF_TOKEN
        )
        print("Diarization pipeline loaded.")
    except Exception as e:
        print(f"Failed to load diarization pipeline: {e}")
else:
    print("HF_TOKEN not found. Speaker diarization will be skipped.")

def get_diarization(audio_path: str) -> List[DiarizationSegment]:
    if not diarization_pipeline:
        return []
    
    print("Running speaker diarization...")
    dz = diarization_pipeline(audio_path)
    
    segments = []
    for turn, _, speaker in dz.itertracks(yield_label=True):
        segments.append(DiarizationSegment(
            start=turn.start,
            end=turn.end,
            speaker=speaker
        ))
    return segments

def format_aligned_text(aligned_segments):
    """Formats aligned segments into a readable meeting-style transcript."""
    lines = []
    for s in aligned_segments:
        lines.append(f"[{s['speaker']}]: {s['text']}")
    return "\n".join(lines)

async def process_audio_full(file, transcription_params):
    temp_input = None
    temp_wav = None
    
    try:
        print(f"Received file: {file.filename}")
        timestamp_id = datetime.datetime.now().timestamp()
        
        # Save temp input
        temp_input = f"temp_input_{timestamp_id}.tmp"
        with open(temp_input, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Convert to 16kHz WAV
        temp_wav = f"temp_{timestamp_id}.wav"
        print("Converting audio...")
        audio, sr = librosa.load(temp_input, sr=16000, mono=True)
        sf.write(temp_wav, audio, 16000)
        audio_duration = len(audio) / 16000
        
        # 1. Faster-Whisper Transcription
        print(f"Starting transcription with params: {transcription_params}")
        segments, info = model.transcribe(temp_wav, **transcription_params)
        
        whisper_segments = []
        for s in segments:
            whisper_segments.append(TranscriptionSegment(
                start=s.start,
                end=s.end,
                text=s.text
            ))
            
        # 2. Pyannote Diarization
        diarization_segments = get_diarization(temp_wav)
        
        # 3. Alignment
        if diarization_segments:
            print("Aligning transcription with diarization...")
            aligned = align_transcript_with_diarization(whisper_segments, diarization_segments)
            full_text = format_aligned_text(aligned)
        else:
            print("No diarization data available, returning plain transcript.")
            aligned = [{"speaker": "UNKNOWN", "start": s.start, "end": s.end, "text": s.text} for s in whisper_segments]
            full_text = " ".join([s.text for s in whisper_segments]).strip()
            
        # Save to file
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        suffix = transcription_params.get("language", "auto")
        output_filename = os.path.join(TRANSCRIPTION_DIR, f"{timestamp}_{suffix}.txt")
        json_filename = os.path.join(TRANSCRIPTION_DIR, f"{timestamp}_{suffix}.json")
        
        # Save Text version
        with open(output_filename, "w", encoding="utf-8") as f:
            f.write(full_text)
            
        # Save JSON version
        import json
        with open(json_filename, "w", encoding="utf-8") as f:
            json.dump({
                "text": full_text,
                "segments": aligned,
                "metadata": {
                    "audio_duration": round(audio_duration, 2),
                    "detected_language": getattr(info, 'language', None),
                    "model": "faster-whisper-medium",
                    "diarization_available": len(diarization_segments) > 0,
                    "timestamp": timestamp
                }
            }, f, indent=2)
            
        return {
            "text": full_text,
            "segments": aligned,
            "saved_to": output_filename,
            "json_saved_to": json_filename,
            "audio_duration": round(audio_duration, 2),
            "detected_language": getattr(info, 'language', None),
            "language_probability": round(getattr(info, 'language_probability', 0), 3) if hasattr(info, 'language_probability') else 0,
            "diarization_available": len(diarization_segments) > 0
        }
        
    finally:
        for f in [temp_input, temp_wav]:
            if f and os.path.exists(f):
                try: os.remove(f)
                except: pass

TRANSCRIPTION_DIR = "backend/transcriptions"
os.makedirs(TRANSCRIPTION_DIR, exist_ok=True)

@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    params = {
        "language": None,
        "task": "transcribe",
        "beam_size": 5,
        "vad_filter": True,
        "vad_parameters": dict(min_silence_duration_ms=500),
    }
    return await process_audio_full(file, params)

@app.post("/transcribe_hinglish")
async def transcribe_hinglish(file: UploadFile = File(...)):
    params = {
        "language": "en",
        "task": "transcribe",
        "beam_size": 5,
        "vad_filter": True,
        "vad_parameters": dict(min_silence_duration_ms=500),
        "initial_prompt": "English and Hindi mixed conversation",
        "temperature": 0.0,
    }
    return await process_audio_full(file, params)

@app.post("/transcribe_roman_hinglish")
async def transcribe_roman_hinglish(file: UploadFile = File(...)):
    params = {
        "language": "en",
        "task": "transcribe",
        "beam_size": 5,
        "vad_filter": True,
        "initial_prompt": "Hinglish conversation with Hindi words in Roman script like kya, hai, theek",
        "temperature": 0.0,
    }
    return await process_audio_full(file, params)

@app.get("/")
async def root():
    return {
        "status": "Faster-Whisper STT API for Hinglish",
        "model": "faster-whisper-medium",
        "endpoints": {
            "/transcribe": "Auto-detect language",
            "/transcribe_hinglish": "Hinglish with Devanagari script",
            "/transcribe_roman_hinglish": "Hinglish with Roman script (transliterated)"
        }
    }

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)