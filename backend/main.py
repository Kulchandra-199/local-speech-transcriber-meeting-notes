from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os
import datetime
import torch
import librosa
import soundfile as sf

from nemo.collections.asr.models import EncDecMultiTaskModel

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Canary Flash model
device = "cuda" if torch.cuda.is_available() else "cpu"

# MPS has issues with float64, so we'll use CPU for MPS devices
if torch.backends.mps.is_available():
    print("MPS is available, but using CPU due to float64 compatibility issues with NeMo models")
    device = "cpu"

print(f"Loading Canary-1B-Flash model on {device}...")

# Set default dtype to float32 to avoid float64 issues
torch.set_default_dtype(torch.float32)

# Load the model
canary_model = EncDecMultiTaskModel.from_pretrained('nvidia/canary-1b-flash')

# Update decode params for faster inference
decode_cfg = canary_model.cfg.decoding
decode_cfg.beam.beam_size = 1
canary_model.change_decoding_strategy(decode_cfg)

# Only move to device if it's CUDA
if device == "cuda":
    canary_model.to(device)

canary_model.eval()
print(f"Canary-1B-Flash model loaded successfully on {device}.")

TRANSCRIPTION_DIR = "backend/transcriptions"
os.makedirs(TRANSCRIPTION_DIR, exist_ok=True)

@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    temp_input = None
    temp_wav = None
    
    try:
        print(f"Received file: {file.filename}")
        
        # Save uploaded file
        timestamp_id = datetime.datetime.now().timestamp()
        temp_input = f"temp_input_{timestamp_id}.tmp"
        with open(temp_input, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Convert to 16kHz mono WAV (required by Canary)
        temp_wav = f"temp_{timestamp_id}.wav"
        print("Converting audio to 16kHz mono...")
        
        audio, sr = librosa.load(temp_input, sr=16000, mono=True)
        sf.write(temp_wav, audio, 16000)
        
        audio_duration = len(audio) / 16000
        print(f"Audio prepared: duration={audio_duration:.2f}s")
        
        # Transcribe using Canary-1B-Flash
        print("Starting transcription...")
        with torch.no_grad():
            output = canary_model.transcribe(
                audio=[temp_wav],
                batch_size=1,
            )
        
        # Extract text from Hypothesis object
        if isinstance(output, list) and len(output) > 0:
            result = output[0]
            # Check if it's a Hypothesis object with a 'text' attribute
            if hasattr(result, 'text'):
                text = result.text
            elif isinstance(result, str):
                text = result
            else:
                text = str(result)
        else:
            text = str(output)
        
        print(f"Transcription complete: {text}")
        
        # Save transcription
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_filename = os.path.join(TRANSCRIPTION_DIR, f"{timestamp}.txt")
        
        with open(output_filename, "w", encoding="utf-8") as f:
            f.write(text)
        
        return {
            "text": text,
            "saved_to": output_filename,
            "audio_duration": round(audio_duration, 2),
            "model": "nvidia/canary-1b-flash",
            "device": device
        }
        
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"Error occurred:\n{error_trace}")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")
        
    finally:
        # Cleanup temp files
        for temp_file in [temp_input, temp_wav]:
            if temp_file and os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except Exception as e:
                    print(f"Failed to remove {temp_file}: {e}")

@app.post("/transcribe_advanced")
async def transcribe_audio_advanced(
    file: UploadFile = File(...),
    source_lang: str = "en",
    target_lang: str = "en", 
    pnc: str = "yes",
    timestamps: str = "no"
):
    """
    Advanced transcription with language options and timestamps.
    
    Args:
        source_lang: Language of audio input (en, de, es, fr)
        target_lang: Language of text output (en, de, es, fr) - set same as source for ASR
        pnc: Include punctuation and capitalization (yes/no)
        timestamps: Generate word-level timestamps (yes/no)
    """
    temp_input = None
    temp_wav = None
    manifest_file = None
    
    try:
        print(f"Received file: {file.filename}")
        print(f"Settings: source={source_lang}, target={target_lang}, pnc={pnc}, timestamps={timestamps}")
        
        # Save uploaded file
        timestamp_id = datetime.datetime.now().timestamp()
        temp_input = f"temp_input_{timestamp_id}.tmp"
        with open(temp_input, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Convert to 16kHz mono WAV
        temp_wav = f"temp_{timestamp_id}.wav"
        audio_data, sr = librosa.load(temp_input, sr=16000, mono=True)
        sf.write(temp_wav, audio_data, 16000)
        
        # Create manifest file for advanced options
        manifest_file = f"temp_manifest_{timestamp_id}.json"
        import json
        manifest_entry = {
            "audio_filepath": temp_wav,
            "source_lang": source_lang,
            "target_lang": target_lang,
            "pnc": pnc,
            "timestamp": timestamps
        }
        
        with open(manifest_file, "w") as f:
            f.write(json.dumps(manifest_entry) + "\n")
        
        print("Starting transcription with advanced settings...")
        with torch.no_grad():
            output = canary_model.transcribe(
                audio=manifest_file,
                batch_size=1,
            )
        
        # Extract text and timestamps from Hypothesis object
        result = output[0]
        
        # Handle Hypothesis object
        if hasattr(result, 'text'):
            text = result.text
        else:
            text = str(result)
        
        response_data = {
            "text": text,
            "source_lang": source_lang,
            "target_lang": target_lang,
            "model": "nvidia/canary-1b-flash",
            "device": device
        }
        
        # Add timestamps if requested and available
        if timestamps == "yes":
            if hasattr(result, 'timestep'):
                # Word-level timestamps
                response_data["word_timestamps"] = result.timestep.get('word', []) if hasattr(result.timestep, 'get') else []
            if hasattr(result, 'alignments'):
                response_data["alignments"] = str(result.alignments)
        
        # Save transcription
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_filename = os.path.join(TRANSCRIPTION_DIR, f"{timestamp}.txt")
        
        with open(output_filename, "w", encoding="utf-8") as f:
            f.write(text)
        
        response_data["saved_to"] = output_filename
        
        print(f"Transcription complete: {text}")
        return response_data
        
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"Error occurred:\n{error_trace}")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")
        
    finally:
        # Cleanup
        for temp_file in [temp_input, temp_wav, manifest_file]:
            if temp_file and os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except Exception as e:
                    print(f"Failed to remove {temp_file}: {e}")

@app.get("/")
async def root():
    return {
        "status": "Canary-1B-Flash STT API running",
        "device": device,
        "model": "nvidia/canary-1b-flash",
        "supported_languages": ["en", "de", "es", "fr"],
        "features": ["ASR", "Translation", "Timestamps"]
    }

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "device": device,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "model_loaded": canary_model is not None
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)