import os
import sys
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

load_dotenv()
token = os.environ.get("HF_TOKEN")

print(f"Testing token: {token[:10]}...")

try:
    print("Attempting to download config.yaml from pyannote/speaker-diarization-3.1...")
    path = hf_hub_download(
        repo_id="pyannote/speaker-diarization-3.1",
        filename="config.yaml",
        token=token
    )
    print(f"Success! Path: {path}")
except Exception as e:
    print(f"Error type: {type(e).__name__}")
    print(f"Error message: {e}")
    import traceback
    traceback.print_exc()
