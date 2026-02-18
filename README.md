# Voice to Text App

This is a simple voice-to-text application using OpenAI's Whisper model (small) and a minimal web UI.

## Prerequisites

- Python 3.9+
- Node.js (optional, only if you want to use npm tools, not strictly needed for this setup)

## Setup

1.  **Backend Environment**:
    The virtual environment is already created in `backend/venv`.
    
    If you need to recreate it:
    ```bash
    python3 -m venv backend/venv
    source backend/venv/bin/activate
    pip install fastapi uvicorn transformers torch scipy python-multipart soundfile
    ```

## Running the App

1.  **Start the Backend**:
    ```bash
    source backend/venv/bin/activate
    uvicorn backend.main:app --reload --port 8000
    ```
    *Note: The first time you run this, it will download the Whisper model (~1GB).*

2.  **Start the Frontend**:
    In a new terminal:
    ```bash
    cd frontend
    python3 -m http.server 8080
    ```

3.  **Use the App**:
    Open your browser and go to `http://localhost:8080`.
    - Click "Start Recording" to speak.
    - Click "Stop Recording" to transcribe.
    - The text will appear on screen.
    - A timestamped text file will be saved in `backend/transcriptions/`.
