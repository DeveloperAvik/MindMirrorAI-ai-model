# serve_model.py
import os
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form
import joblib
import torch
from train_model import MLP
from extract_features import extract_face_embedding, extract_audio_embedding, prosody_features
from pydantic import BaseModel

app = FastAPI()
MODEL_DIR = "models"
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
device = "cuda" if torch.cuda.is_available() else "cpu"
# input_dim must match scaler features
dummy = np.load("data/features/dataset.npz")
input_dim = dummy["X"].shape[1]
model = MLP(input_dim=input_dim).to(device)
model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "wellness_model.pt"), map_location=device))
model.eval()

@app.post("/predict")
async def predict(user_id: str = Form(None), face: UploadFile = File(...), audio: UploadFile = File(...)):
    face_bytes = await face.read()
    tmp_face = f"/tmp/{face.filename}"
    with open(tmp_face, "wb") as f:
        f.write(face_bytes)

    audio_bytes = await audio.read()
    tmp_audio = f"/tmp/{audio.filename}"
    with open(tmp_audio, "wb") as f:
        f.write(audio_bytes)

    face_emb = extract_face_embedding(tmp_face)
    audio_emb = extract_audio_embedding(tmp_audio)
    pros = prosody_features(tmp_audio)

    if face_emb is None or audio_emb is None:
        return {"error": "could not extract embeddings"}

    feat = np.concatenate([face_emb, audio_emb, pros], axis=0).reshape(1, -1)
    feat_scaled = scaler.transform(feat)
    xb = torch.from_numpy(feat_scaled).float().to(device)
    with torch.no_grad():
        pred = model(xb).cpu().numpy().squeeze().item()
    # clamp 0..100
    pred = float(max(0.0, min(100.0, pred)))
    # burnout risk threshold — you can customize
    burnout = 1 if pred < 40.0 else 0
    return {"wellness_score": pred, "burnout_risk": burnout}
