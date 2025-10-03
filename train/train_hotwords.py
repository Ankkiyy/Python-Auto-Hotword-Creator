import os
import glob
import json
import time
import random
import argparse
from pathlib import Path

# Note: relies on librosa, numpy, tensorflow (optional tflite/onnx converters are optional)
import numpy as np
import librosa

# Optional heavy deps
try:
    import tensorflow as tf
    from tensorflow import keras
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False

# Configuration
PROJECT_DIR = Path(__file__).resolve().parent.parent
AUDIO_DIR = PROJECT_DIR / "audio_samples"
# changed output root to go under train/output as requested
OUTPUT_ROOT = PROJECT_DIR / "train" / "output"
SAMPLE_RATE = 22050
N_MFCC = 40
MAX_FRAMES = 128            # truncate/pad MFCC time frames to this
SEED = 1234
BATCH_SIZE = 16
EPOCHS = 30
VALIDATION_SPLIT = 0.15

random.seed(SEED)
np.random.seed(SEED)

def find_keywords(audio_root=AUDIO_DIR):
    if not audio_root.exists():
        return []
    return sorted([p.name for p in audio_root.iterdir() if p.is_dir()])

def gather_wavs_for_keyword(keyword, audio_root=AUDIO_DIR):
    folder = audio_root / keyword
    return sorted([str(p) for p in folder.rglob("*.wav")])

def load_audio(path, sr=SAMPLE_RATE, mono=True):
    y, _ = librosa.load(path, sr=sr, mono=mono)
    return y

def extract_mfcc(y, sr=SAMPLE_RATE, n_mfcc=N_MFCC, max_frames=MAX_FRAMES):
    # Compute MFCC and pad/truncate time axis to max_frames
    mf = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    # mf shape: (n_mfcc, frames)
    frames = mf.shape[1]
    if frames < max_frames:
        pad_width = max_frames - frames
        mf = np.pad(mf, ((0, 0), (0, pad_width)), mode="constant")
    elif frames > max_frames:
        mf = mf[:, :max_frames]
    return mf.astype(np.float32)

def build_dataset_for_keyword(keyword, keywords, audio_root=AUDIO_DIR, neg_ratio=1.0, max_examples_per_negative_folder=50):
    # positives from the keyword folder
    pos_paths = gather_wavs_for_keyword(keyword, audio_root)
    # negatives: sample from other keyword folders
    neg_paths = []
    for k in keywords:
        if k == keyword:
            continue
        pk = gather_wavs_for_keyword(k, audio_root)
        if pk:
            # sample to limit dominating negatives
            neg_paths.extend(random.sample(pk, min(len(pk), max_examples_per_negative_folder)))
    # optionally balance: use neg_ratio times positives
    if neg_ratio > 0 and pos_paths:
        target_neg = int(len(pos_paths) * neg_ratio)
        if len(neg_paths) > target_neg:
            neg_paths = random.sample(neg_paths, target_neg)

    paths = [(p, 1) for p in pos_paths] + [(p, 0) for p in neg_paths]
    random.shuffle(paths)
    X = []
    y = []
    for p, label in paths:
        try:
            audio = load_audio(p)
            mf = extract_mfcc(audio)
            X.append(mf)   # shape (n_mfcc, max_frames)
            y.append(label)
        except Exception:
            continue
    if not X:
        return None, None, None
    X = np.stack(X, axis=0)   # (N, n_mfcc, max_frames)
    # transpose to (N, max_frames, n_mfcc) for Conv1D over time axis
    X = np.transpose(X, (0, 2, 1)).astype(np.float32)
    y = np.array(y).astype(np.int32)
    return X, y, paths

def build_model(input_shape):
    # input_shape: (max_frames, n_mfcc)
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow is required for model training. Install tensorflow and retry.")
    inp = keras.layers.Input(shape=input_shape)
    x = keras.layers.Conv1D(64, 5, activation="relu", padding="same")(inp)
    x = keras.layers.MaxPool1D(2)(x)
    x = keras.layers.Conv1D(128, 5, activation="relu", padding="same")(x)
    x = keras.layers.MaxPool1D(2)(x)
    x = keras.layers.GlobalAveragePooling1D()(x)
    x = keras.layers.Dense(64, activation="relu")(x)
    out = keras.layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs=inp, outputs=out)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

def train_and_save(keyword, force=False):
    keywords = find_keywords()
    if keyword not in keywords:
        print(f"[!] Keyword '{keyword}' not found under {AUDIO_DIR}")
        return
    out_dir = OUTPUT_ROOT / keyword
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[i] Preparing dataset for '{keyword}'...")
    X, y, paths = build_dataset_for_keyword(keyword, keywords)
    if X is None or len(X) < 10:
        print(f"[!] Not enough examples for '{keyword}' (found {0 if y is None else len(y)}). Skipping.")
        return

    # simple train/val split
    idx = np.arange(len(y))
    np.random.shuffle(idx)
    split = int(len(y) * (1 - VALIDATION_SPLIT))
    train_idx, val_idx = idx[:split], idx[split:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    input_shape = X_train.shape[1:]  # (max_frames, n_mfcc)
    print(f"[i] Training samples: {len(y_train)}, Validation: {len(y_val)}, input_shape={input_shape}")

    if not TF_AVAILABLE:
        print("[!] TensorFlow not available: cannot train model. Install tensorflow to enable training.")
        return

    model = build_model(input_shape)
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    ]
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=2
    )

    # Save model artifacts
    h5_path = out_dir / f"{keyword}_model.h5"
    sm_dir = out_dir / "saved_model"
    print(f"[i] Saving model to {h5_path} and {sm_dir}...")
    model.save(str(h5_path))
    # Use tf.saved_model.save instead of deprecated save_format argument
    try:
        # ensure sm_dir exists (tf.saved_model.save will create but ensure parent exists)
        sm_dir.mkdir(parents=True, exist_ok=True)
        if TF_AVAILABLE:
            tf.saved_model.save(model, str(sm_dir))
        else:
            print("[!] TensorFlow not available; skipping SavedModel export.")
    except Exception as e:
        print(f"[!] Warning: failed to save SavedModel to {sm_dir} ({e})")

    # save metadata for preprocessing and labels
    meta = {
        "keyword": keyword,
        "sample_rate": SAMPLE_RATE,
        "n_mfcc": N_MFCC,
        "max_frames": MAX_FRAMES,
        "input_shape": list(input_shape),
        "labels": {"positive": 1, "negative": 0},
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(out_dir / "metadata.json", "w", encoding="utf8") as f:
        json.dump(meta, f, indent=2)

    # Save a tiny example of training filenames
    with open(out_dir / "train_files.txt", "w", encoding="utf8") as f:
        for p, lbl in paths:
            f.write(f"{p}\t{lbl}\n")

    # Optional: export to TFLite
    try:
        converter = tf.lite.TFLiteConverter.from_saved_model(str(sm_dir))
        tflite_model = converter.convert()
        with open(out_dir / f"{keyword}.tflite", "wb") as f:
            f.write(tflite_model)
        print(f"[i] Saved TFLite model to {out_dir / (keyword + '.tflite')}")
    except Exception:
        print("[i] TFLite conversion skipped (requires TF lite support)")

    # Optional: attempt ONNX conversion if tf2onnx available
    try:
        import tf2onnx
        onnx_path = out_dir / f"{keyword}.onnx"
        spec = (tf.TensorSpec((None,)+input_shape, tf.float32, name="input"),)
        model_proto, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=13)
        with open(onnx_path, "wb") as f:
            f.write(model_proto.SerializeToString())
        print(f"[i] Saved ONNX model to {onnx_path}")
    except Exception:
        # silent if tf2onnx not installed
        pass

    print(f"[+] Training finished for '{keyword}'. Artifacts in {out_dir}")

def train_all():
    kws = find_keywords()
    if not kws:
        print(f"[!] No keyword folders found in {AUDIO_DIR}")
        return
    for kw in kws:
        train_and_save(kw)

def parse_args():
    p = argparse.ArgumentParser(description="Train hotword models from ../audio_samples/<keyword>/")
    p.add_argument("--keyword", "-k", help="Train only this keyword (folder name)", default=None)
    p.add_argument("--all", action="store_true", help="Train all keywords (explicit). If no --keyword is provided, training all is the default behavior.")
    return p.parse_args()

def main():
    args = parse_args()
    # Default behavior: train all when no --keyword is provided.
    # Keep explicit --all flag supported as well.
    if args.keyword:
        train_and_save(args.keyword)
    else:
        # either user passed --all explicitly or nothing was provided -> train all
        train_all()

if __name__ == "__main__":
    main()