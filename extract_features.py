# extract_features.py
import os
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
from deepface import DeepFace
import librosa
import torch
from transformers import AutoProcessor, AutoModel
import soundfile as sf

# Configuration
DATA_CSV = "data/dataset.csv"   # CSV listing rows (see schema)
OUT_DIR = "data/features"
os.makedirs(OUT_DIR, exist_ok=True)

# Voice embedding model (encoder-only)
VOICE_MODEL_NAME = "superb/hubert-large"  # encoder model
device = "cuda" if torch.cuda.is_available() else "cpu"
processor = AutoProcessor.from_pretrained("facebook/hubert-large-ll60k")  # adjust if needed
voice_model = AutoModel.from_pretrained("facebook/hubert-large-ll60k").to(device)
voice_model.eval()

def extract_face_embedding(image_path):
    # DeepFace represent returns a list; use model 'Facenet' or 'VGG-Face' for embeddings
    try:
        emb = DeepFace.represent(img_path=image_path, model_name="Facenet", enforce_detection=False)
        # DeepFace returns list of floats
        return np.array(emb, dtype=np.float32)
    except Exception as e:
        print("Face emb error", e, image_path)
        return None

def extract_audio_embedding(audio_path):
    try:
        wav, sr = sf.read(audio_path)
        # mono
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        # use processor to get input values (resample inside if needed)
        inputs = processor(wav, sampling_rate=16000, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = voice_model(**inputs, output_hidden_states=True)
            # take mean pooling over last hidden state
            last_hidden = outputs.last_hidden_state.squeeze(0).cpu().numpy()  # (T, D)
            emb = last_hidden.mean(axis=0)
        return emb.astype(np.float32)
    except Exception as e:
        print("Audio emb error", e, audio_path)
        return None

def prosody_features(audio_path):
    try:
        y, sr = librosa.load(audio_path, sr=16000)
        duration = float(len(y) / sr)
        rms = float(np.mean(librosa.feature.rms(y=y)))
        # pitch using librosa.pyin (may be slow)
        try:
            f0, _, _ = librosa.pyin(y, fmin=50, fmax=500, sr=sr)
            pitch = float(np.nanmean(f0)) if f0 is not None else 0.0
        except Exception:
            pitch = 0.0
        # speech_rate: crude estimate = words/sec -> approximate via onset count
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        n_onsets = np.sum(onset_env > np.mean(onset_env))
        speech_rate = float(n_onsets / duration) if duration > 0 else 0.0
        return np.array([rms, pitch, speech_rate, duration], dtype=np.float32)
    except Exception as e:
        print("Prosody error", e, audio_path)
        return np.zeros(4, dtype=np.float32)

def main():
    df = pd.read_csv(DATA_CSV)  # must contain face_path,audio_path,wellness_score columns
    features = []
    labels = []
    ids = []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        fid = row.get("id", "")
        face_path = row["face_path"]
        audio_path = row["audio_path"]
        target = float(row["wellness_score"]) if "wellness_score" in row else None

        face_emb = extract_face_embedding(face_path)
        audio_emb = extract_audio_embedding(audio_path)
        pros = prosody_features(audio_path)

        if face_emb is None or audio_emb is None or target is None:
            # skip rows without embeddings or labels
            continue

        # optionally normalize dims: decide final dims
        # concatenate
        feat = np.concatenate([face_emb, audio_emb, pros], axis=0)
        features.append(feat)
        labels.append(target)
        ids.append(fid)

    X = np.stack(features)
    y = np.array(labels, dtype=np.float32)
    print("X shape", X.shape, "y shape", y.shape)
    np.savez_compressed(os.path.join(OUT_DIR, "dataset.npz"), X=X, y=y, ids=np.array(ids))

if __name__ == "__main__":
    main()
