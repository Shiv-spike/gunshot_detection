# app.py (improved)
import io
import numpy as np
import torch
import librosa
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from modeltrain import GunshotCNN  # your model class
import uvicorn

# CONFIG (match training)
SAMPLE_RATE = 16000
N_MFCC = 40
WINDOW_SEC = 1.0
HOP_SEC = 0.5
THRESHOLD = 0.5
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

# Load model once
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = GunshotCNN(in_channels=N_MFCC)
model.load_state_dict(torch.load("models/gunshot_cnn.pth", map_location=device))
model.to(device)
model.eval()

app = FastAPI(title="Gunshot Detector API")

# Serve static folder at /static (put your index.html there)
app.mount("/static", StaticFiles(directory="static"), name="static")

# simple redirect from root to UI
@app.get("/", include_in_schema=False)
def root_redirect():
    return RedirectResponse(url="/static/index.html")

# allow CORS for local dev (adjust origins for production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictResponse(BaseModel):
    score: float
    label: str

def extract_mfcc_windows(y, sr, window_sec=1.0, hop_sec=0.5, n_mfcc=40,
                         n_fft=400, hop_length=160, n_mels=64):
    """
    Returns a list of MFCC arrays for each window.
    Each MFCC has shape (n_mfcc, time_frames).
    """
    win = int(window_sec * sr)
    hop = int(hop_sec * sr)
    frames = max(1, (len(y) - win) // hop + 1)
    feats = []
    for i in range(frames):
        s = i * hop
        e = s + win
        clip = y[s:e]
        if len(clip) < win:
            clip = np.pad(clip, (0, win - len(clip)))
        # compute full MFCC (not averaged)
        mfcc = librosa.feature.mfcc(y=clip, sr=sr, n_mfcc=n_mfcc,
                                    n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
        feats.append(mfcc)  # shape (n_mfcc, time_frames)
    return feats

@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)):
    
    contents = await file.read()
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large")

    try:
        y, sr = librosa.load(io.BytesIO(contents), sr=SAMPLE_RATE, mono=True)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read audio: {e}")

    mfcc_windows = extract_mfcc_windows(y, sr, WINDOW_SEC, HOP_SEC, N_MFCC)

    probs = []
    with torch.no_grad():
        for mfcc in mfcc_windows:
            # mfcc shape: (n_mfcc, time_frames)
            x = torch.tensor(mfcc, dtype=torch.float32).unsqueeze(0).to(device)  # (1, n_mfcc, time)
            # Ensure model gets shape (batch, n_mfcc, time)
            out = model(x)  # expect shape (1,1)
            prob = float(out.squeeze().cpu().numpy())
            probs.append(prob)

    avg_prob = float(np.mean(probs)) if probs else 0.0
    label = "gunshot" if avg_prob >= THRESHOLD else "no_gunshot"
    return JSONResponse(content={"score": avg_prob, "label": label})

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
