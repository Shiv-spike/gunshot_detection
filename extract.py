import os
import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

DATASET_PATH = "Urbansound"   # root folder
SAMPLE_RATE = 22050
N_MFCC = 40

def extract_features(file_path):
    try:
        audio, sr = librosa.load(file_path, sr=SAMPLE_RATE)

        # MFCC
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
        mfccs_mean = np.mean(mfccs, axis=1)

        # Chroma
        chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
        chroma_mean = np.mean(chroma, axis=1)

        # Spectral features
        spec_centroid = np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr))
        spec_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=audio, sr=sr))

        # Zero Crossing Rate
        zcr = np.mean(librosa.feature.zero_crossing_rate(audio))

        # RMS Energy
        rms = np.mean(librosa.feature.rms(y=audio))

        features = np.hstack([
            mfccs_mean,
            chroma_mean,
            spec_centroid,
            spec_bandwidth,
            zcr,
            rms
        ])

        return features

    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None


features_list = []
labels_list = []

for fold in sorted(os.listdir(DATASET_PATH)):
    fold_path = os.path.join(DATASET_PATH, fold)
    if not os.path.isdir(fold_path):
        continue

    for file in tqdm(os.listdir(fold_path), desc=f"Processing {fold}"):
        if file.endswith(".wav"):
            file_path = os.path.join(fold_path, file)

            features = extract_features(file_path)
            if features is not None:
                # UrbanSound8K label is in filename: [sliceID]-[classID]-[takeID].wav
                label = int(file.split("-")[1])

                features_list.append(features)
                labels_list.append(label)

# Convert to DataFrame
features_array = np.array(features_list)
labels_array = np.array(labels_list)

df = pd.DataFrame(features_array)
df["label"] = labels_array

df.to_csv("urbansound_features.csv", index=False)
print("✅ Feature extraction complete. Saved as urbansound_features.csv")
