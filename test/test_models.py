import os
import json
import argparse
import numpy as np
from pathlib import Path
import librosa
import shutil
import subprocess
import time
import platform
import threading
from collections import deque
import math

# add matplotlib import (optional)
try:
    import matplotlib.pyplot as plt
    MPL_AVAILABLE = True
except Exception:
    plt = None
    MPL_AVAILABLE = False

# try to use tensorflow or tflite_runtime for tflite models
TF_AVAILABLE = False
TFLITE_RUNTIME = False
try:
    import tensorflow as tf
    from tensorflow import keras
    TF_AVAILABLE = True
except Exception:
    try:
        import tflite_runtime.interpreter as tflite_runtime
        TFLITE_RUNTIME = True
    except Exception:
        pass

# microphone recording via sounddevice (preferred)
try:
    import sounddevice as sd
except Exception:
    sd = None

# try PyAudio as a fallback for recording if sounddevice not available
try:
    import pyaudio
    PYAUDIO_AVAILABLE = True
except Exception:
    pyaudio = None
    PYAUDIO_AVAILABLE = False

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_ROOT = PROJECT_DIR / "train" / "output"   # models are under train/output
DEFAULT_RECORD_SECONDS = 1.5

def find_model_dirs(root=MODEL_ROOT):
    if not root.exists():
        return []
    return sorted([p for p in root.iterdir() if p.is_dir()])

def load_metadata(model_dir):
    meta_path = model_dir / "metadata.json"
    if not meta_path.exists():
        return None
    with open(meta_path, "r", encoding="utf8") as f:
        return json.load(f)

def find_model_file(model_dir, keyword):
    # prefer tflite, then saved_model dir, then .h5
    tflite_path = model_dir / f"{keyword}.tflite"
    if tflite_path.exists():
        return ("tflite", tflite_path)
    saved_model_dir = model_dir / "saved_model"
    if saved_model_dir.exists():
        return ("saved_model", saved_model_dir)
    h5_path = model_dir / f"{keyword}_model.h5"
    if h5_path.exists():
        return ("h5", h5_path)
    # fallback: any .tflite/.h5 in folder
    for p in model_dir.glob("*.tflite"):
        return ("tflite", p)
    for p in model_dir.glob("*.h5"):
        return ("h5", p)
    if (model_dir / "saved_model").exists():
        return ("saved_model", model_dir / "saved_model")
    return (None, None)

def load_model(model_info):
    mtype, path = model_info
    if mtype == "tflite":
        # try tensorflow.lite or tflite_runtime
        try:
            if TF_AVAILABLE:
                interpreter = tf.lite.Interpreter(model_path=str(path))
            else:
                interpreter = tflite_runtime.Interpreter(model_path=str(path))
            interpreter.allocate_tensors()
            return ("tflite", interpreter)
        except Exception as e:
            print(f"[!] Failed to load TFLite interpreter: {e}")
            return (None, None)
    elif mtype == "saved_model":
        if not TF_AVAILABLE:
            print("[!] TensorFlow not available to load SavedModel.")
            return (None, None)
        try:
            model = tf.saved_model.load(str(path))
            # try to get callable signature if available
            return ("saved_model", model)
        except Exception as e:
            print(f"[!] Failed to load SavedModel: {e}")
            return (None, None)
    elif mtype == "h5":
        if not TF_AVAILABLE:
            print("[!] TensorFlow not available to load .h5 model.")
            return (None, None)
        try:
            model = keras.models.load_model(str(path))
            return ("keras", model)
        except Exception as e:
            print(f"[!] Failed to load Keras .h5 model: {e}")
            return (None, None)
    return (None, None)

def preprocess_audio(y, meta):
    sr = meta.get("sample_rate", 22050)
    n_mfcc = meta.get("n_mfcc", 40)
    max_frames = meta.get("max_frames", 128)
    # if mono input long or short, librosa already resamples when loading with sr
    mf = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    frames = mf.shape[1]
    if frames < max_frames:
        mf = np.pad(mf, ((0,0),(0, max_frames-frames)), mode="constant")
    elif frames > max_frames:
        mf = mf[:, :max_frames]
    # transpose to (max_frames, n_mfcc)
    mf = mf.astype(np.float32)
    mf = np.transpose(mf, (1,0))
    return mf

def predict_from_model(model_tuple, input_array):
    mtype, model = model_tuple
    # input_array shape: (max_frames, n_mfcc)
    x = np.expand_dims(input_array, 0).astype(np.float32)  # (1, max_frames, n_mfcc)
    if mtype == "tflite":
        interpreter = model
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        # set input (handle quantization/dtype)
        it = input_details[0]
        tensor = x.astype(it["dtype"])
        interpreter.set_tensor(it["index"], tensor)
        interpreter.invoke()
        out = interpreter.get_tensor(output_details[0]["index"])
        # flatten
        return float(np.asarray(out).reshape(-1)[0])
    elif mtype == "keras":
        prob = model.predict(x, verbose=0)
        return float(prob.reshape(-1)[0])
    elif mtype == "saved_model":
        # saved_model may expose a callable signature; try common names
        try:
            # if it's a Keras model saved as SavedModel, it might be loadable via tf.keras - attempt direct call
            infer = model.signatures.get("serving_default", None)
            if infer:
                # find the input key
                in_key = list(infer.structured_input_signature[1].keys())[0]
                out = infer(tf.convert_to_tensor(x))[list(infer.structured_outputs.keys())[0]]
                return float(np.asarray(out).reshape(-1)[0])
        except Exception:
            pass
        # last resort: if loaded object is a Keras model wrapped, try calling it
        try:
            # Some saved_models load as callable
            out = model(tf.convert_to_tensor(x))
            return float(np.asarray(out).reshape(-1)[0])
        except Exception as e:
            print(f"[!] SavedModel predict unsupported ({e})")
            return 0.0
    else:
        raise RuntimeError("Unknown model type")

def record_with_ffmpeg(duration, sr):
    """Attempt to record using ffmpeg to stdout (s16le), then convert to float32 numpy array."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    system = platform.system().lower()
    candidates = []
    if system == "windows":
        # try dshow with default device
        candidates.append([ffmpeg, "-f", "dshow", "-i", "audio=default", "-t", str(duration), "-ar", str(sr), "-ac", "1", "-f", "s16le", "pipe:1"])
    elif system == "darwin":
        # macOS avfoundation (device index 0)
        candidates.append([ffmpeg, "-f", "avfoundation", "-i", ":0", "-t", str(duration), "-ar", str(sr), "-ac", "1", "-f", "s16le", "pipe:1"])
    else:
        # linux: try pulse then alsa
        candidates.append([ffmpeg, "-f", "pulse", "-i", "default", "-t", str(duration), "-ar", str(sr), "-ac", "1", "-f", "s16le", "pipe:1"])
        candidates.append([ffmpeg, "-f", "alsa", "-i", "default", "-t", str(duration), "-ar", str(sr), "-ac", "1", "-f", "s16le", "pipe:1"])

    for cmd in candidates:
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            out, _ = proc.communicate(timeout=int(duration) + 10)
            if not out:
                continue
            # interpret bytes as int16 little-endian
            try:
                y_int16 = np.frombuffer(out, dtype=np.int16)
                if y_int16.size == 0:
                    continue
                y = y_int16.astype(np.float32) / 32768.0
                return y
            except Exception:
                continue
        except Exception:
            continue
    return None

def record_from_mic(duration, sr):
    """Record from microphone. Try sounddevice, then PyAudio fallback, then ffmpeg (best-effort)."""
    # try sounddevice
    if sd is not None:
        try:
            print(f"Recording for {duration:.1f}s (sounddevice, {sr}Hz). Please speak.")
            rec = sd.rec(int(duration*sr), samplerate=sr, channels=1, dtype='float32')
            sd.wait()
            return rec.flatten()
        except Exception as e:
            print(f"[!] sounddevice recording failed: {e} — trying other backends.")
    # try PyAudio
    if PYAUDIO_AVAILABLE:
        try:
            print(f"Recording for {duration:.1f}s (PyAudio, {sr}Hz). Please speak.")
            pa = pyaudio.PyAudio()
            FORMAT = pyaudio.paInt16
            CHANNELS = 1
            RATE = int(sr)
            CHUNK = 1024
            stream = pa.open(format=FORMAT, channels=CHANNELS, rate=RATE, input=True, frames_per_buffer=CHUNK)
            frames = []
            num_frames = int(RATE / CHUNK * duration)
            for _ in range(num_frames):
                data = stream.read(CHUNK, exception_on_overflow=False)
                frames.append(data)
            stream.stop_stream()
            stream.close()
            pa.terminate()
            audio_bytes = b"".join(frames)
            y_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
            y = y_int16.astype(np.float32) / 32768.0
            return y
        except Exception as e:
            print(f"[!] PyAudio recording failed: {e} — trying ffmpeg fallback.")

    # try ffmpeg fallback
    y_ff = record_with_ffmpeg(duration, sr)
    if y_ff is not None:
        print("[i] Recorded via ffmpeg fallback.")
        return y_ff

    # if we get here, no mic method available
    print("[!] No microphone recording backend available (sounddevice, PyAudio, nor ffmpeg).")
    return None

# new helper: load WAV file from disk
def load_wav_file(path, sr):
    if not os.path.exists(path):
        print(f"[!] File not found: {path}")
        return None
    try:
        y, _ = librosa.load(path, sr=sr, mono=True)
        return y
    except Exception as e:
        print(f"[!] Failed to load WAV file {path}: {e}")
        return None

# new helper: record via mic if available, otherwise prompt user for WAV path
def record_or_load(duration, sr, prompt_label="sample"):
    """
    Prefer recording from mic (sounddevice/PyAudio/ffmpeg). If none available, ask user:
    - Press Enter to skip/abort, or
    - Type a WAV path if they still want to provide a file (optional).
    """
    y = record_from_mic(duration, sr)
    if y is not None:
        return y

    # no mic backend available — ask user what to do
    print("No mic recording backend found. Install 'sounddevice' or 'pyaudio' or ensure ffmpeg is in PATH to use live recording.")
    choice = input("Type WAV file path to load a file instead, or press Enter to skip/abort: ").strip()
    if not choice:
        return None
    # user provided a WAV path
    return load_wav_file(choice, sr)

# new: validate recorded audio (non-empty, not silent, no NaNs)
def is_valid_audio(y, sr, min_duration_sec=0.15, min_rms=1e-5):
    if y is None:
        return False
    y = np.asarray(y)
    if y.size == 0:
        return False
    if np.isnan(y).any() or np.isinf(y).any():
        return False
    duration = y.shape[0] / float(sr) if sr else 0.0
    if duration < min_duration_sec:
        return False
    rms = np.sqrt(np.mean(y.astype(np.float64) ** 2))
    if rms < min_rms:
        return False
    return True

# new: continuously listen and run sliding-window detection until model probability > threshold
def listen_for_trigger(meta, model_tuple, window_sec=1.5, hop_sec=0.3, threshold=0.6, timeout=30):
    sr = int(meta.get("sample_rate", 22050))
    window_samples = int(window_sec * sr)
    hop_samples = max(1, int(hop_sec * sr))
    buf = deque(maxlen=window_samples)
    stop_evt = threading.Event()
    result = {"y": None, "prob": None}

    def check_window_and_maybe_trigger(arr):
        if arr.size < window_samples:
            return False, None
        if not is_valid_audio(arr, sr):
            return False, None
        mf = preprocess_audio(arr, meta)
        if np.isnan(mf).any() or np.isinf(mf).any():
            return False, None
        try:
            prob = predict_from_model(model_tuple, mf)
        except Exception:
            return False, None
        if prob is None or (not math.isfinite(prob)):
            return False, None
        if prob >= threshold:
            return True, float(prob)
        return False, float(prob)

    # prefer sounddevice streaming with live dominant-frequency plot (low-latency)
    if sd is not None:
        # callback: only append samples to buffer (fast)
        def callback(indata, frames, time_info, status):
            if status:
                pass
            buf.extend(indata[:, 0].tolist())

        # Initialize plot variables outside try block
        fig = None
        freq_hist = None
        line = None
        ax = None

        # If matplotlib is available, create a non-blocking live plot of dominant frequency
        if MPL_AVAILABLE:
            try:
                print("[i] Setting up live frequency plot...")
                plt.ion()
                fig, ax = plt.subplots(figsize=(10, 6))
                hist_len = max(1, int(min(200, math.ceil(timeout / max(hop_sec, 0.01)))))
                x = np.linspace(- (hist_len - 1) * hop_sec, 0.0, hist_len)
                freq_hist = deque([0.0] * hist_len, maxlen=hist_len)
                line, = ax.plot(x, list(freq_hist), 'b-', lw=2)
                ax.set_xlim(x[0], 0.0)
                ax.set_ylim(0, 2000)  # Start with reasonable range
                ax.set_xlabel("Time (s)")
                ax.set_ylabel("Dominant frequency (Hz)")
                ax.set_title(f"Live Audio Analysis - Threshold: {threshold}")
                ax.grid(True, alpha=0.3)
                plt.tight_layout()
                fig.canvas.draw()
                plt.show(block=False)
                # Force window to appear
                fig.canvas.flush_events()
                print("[i] Plot window should now be visible.")
            except Exception as e:
                print(f"[!] Failed to setup plot: {e}")
                fig = None

        try:
            with sd.InputStream(samplerate=sr, channels=1, callback=callback, blocksize=hop_samples):
                print(f"[i] Listening for trigger (threshold={threshold})... speak now.")
                start = time.time()
                last_check = 0.0
                while not stop_evt.is_set():
                    time.sleep(max(0.01, hop_sec * 0.25))
                    # periodic processing at hop interval
                    if (time.time() - last_check) < hop_sec:
                        if timeout and (time.time() - start) > timeout:
                            break
                        continue
                    last_check = time.time()

                    if len(buf) == 0:
                        if timeout and (time.time() - start) > timeout:
                            break
                        continue

                    arr = np.array(buf)
                    # compute dominant frequency on recent samples (use up to 4096 for FFT)
                    n = min(4096, arr.shape[0])
                    if n >= 512:  # Need minimum samples for meaningful FFT
                        segment = arr[-n:]
                        try:
                            # Apply window and compute FFT
                            win = np.hanning(n)
                            fft_data = np.fft.rfft(segment * win)
                            spec = np.abs(fft_data)
                            freqs = np.fft.rfftfreq(n, d=1.0 / sr)
                            
                            # Find dominant frequency (exclude DC component)
                            if spec.size > 1:
                                dom_idx = int(np.argmax(spec[1:])) + 1  # Skip DC
                                dom_freq = float(freqs[dom_idx])
                            else:
                                dom_freq = 0.0
                        except Exception as e:
                            dom_freq = 0.0
                    else:
                        dom_freq = 0.0

                    # update plot if available
                    if fig is not None and freq_hist is not None and line is not None:
                        try:
                            freq_hist.append(dom_freq)
                            line.set_ydata(list(freq_hist))
                            # dynamic y-limits to keep plot informative
                            current_freqs = [f for f in freq_hist if f > 0]
                            if current_freqs:
                                ymax = max(1000.0, max(current_freqs) * 1.2)
                            else:
                                ymax = 2000.0
                            ax.set_ylim(0.0, ymax)
                            fig.canvas.draw_idle()
                            fig.canvas.flush_events()
                        except Exception as e:
                            print(f"[!] Plot update error: {e}")

                    # check model on windowed audio if we have enough samples
                    if arr.size >= window_samples:
                        success, prob = check_window_and_maybe_trigger(arr[-window_samples:])
                        if success:
                            result["y"] = arr[-window_samples:]
                            result["prob"] = prob
                            stop_evt.set()
                            break

                    if timeout and (time.time() - start) > timeout:
                        break
        except Exception as e:
            print(f"[!] sounddevice stream failed: {e}")

        # close plot if opened
        if fig is not None:
            try:
                plt.ioff()
                plt.close(fig)
                print("[i] Plot window closed.")
            except Exception:
                pass

    # fallback: PyAudio (polling)
    if not stop_evt.is_set() and PYAUDIO_AVAILABLE:
        try:
            pa = pyaudio.PyAudio()
            FORMAT = pyaudio.paInt16
            CHANNELS = 1
            RATE = sr
            CHUNK = hop_samples
            stream = pa.open(format=FORMAT, channels=CHANNELS, rate=RATE, input=True, frames_per_buffer=CHUNK)
            print(f"[i] Listening for trigger via PyAudio (threshold={threshold})... speak now.")
            start = time.time()
            while not stop_evt.is_set():
                data = stream.read(CHUNK, exception_on_overflow=False)
                chunk_arr = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                buf.extend(chunk_arr.tolist())
                if len(buf) >= window_samples:
                    arr = np.array(buf)
                    success, prob = check_window_and_maybe_trigger(arr[-window_samples:])
                    if success:
                        result["y"] = arr[-window_samples:]
                        result["prob"] = prob
                        stop_evt.set()
                        break
                if timeout and (time.time() - start) > timeout:
                    break
            stream.stop_stream()
            stream.close()
            pa.terminate()
        except Exception as e:
            print(f"[!] PyAudio stream failed: {e}")

    # last fallback: ffmpeg (blocking reads of window_sec)
    if not stop_evt.is_set():
        start = time.time()
        while not stop_evt.is_set():
            if timeout and (time.time() - start) > timeout:
                break
            y = record_with_ffmpeg(window_sec, sr)
            if y is None:
                break
            buf.clear()
            buf.extend(y.tolist()[-window_samples:])
            arr = np.array(buf)
            success, prob = check_window_and_maybe_trigger(arr)
            if success:
                result["y"] = arr
                result["prob"] = prob
                break

    if result["y"] is not None:
        print(f"[+] Trigger detected (prob={result['prob']:.3f})")
    else:
        print("[i] No trigger detected (timeout or no backend).")
    return result["y"], result["prob"]

# new: listen for any speech (not keyword) once and return captured window
def listen_for_speech_once(meta, max_wait=30, window_sec=1.5, speech_rms=1e-4):
    sr = int(meta.get("sample_rate", 22050))
    window_samples = int(window_sec * sr)
    buf = deque(maxlen=window_samples)
    start = time.time()

    # try sounddevice first
    if sd is not None:
        try:
            def cb(indata, frames, t, status):
                buf.extend(indata[:,0].tolist())
            with sd.InputStream(samplerate=sr, channels=1, callback=cb, blocksize=1024):
                print("[i] Listening for speech (speak anything)...")
                while True:
                    if len(buf) >= 1024:
                        arr = np.array(buf)
                        rms = np.sqrt(np.mean(arr[-1024:].astype(np.float64) ** 2))
                        if rms >= speech_rms:
                            # capture next window_sec of audio (blocking)
                            y = record_from_mic(window_sec, sr)
                            return y
                    time.sleep(0.05)
                    if (time.time() - start) > max_wait:
                        break
        except Exception:
            pass

    # fallback PyAudio polling
    if PYAUDIO_AVAILABLE:
        try:
            pa = pyaudio.PyAudio()
            stream = pa.open(format=pyaudio.paInt16, channels=1, rate=sr, input=True, frames_per_buffer=1024)
            print("[i] Listening for speech via PyAudio (speak anything)...")
            while True:
                data = stream.read(1024, exception_on_overflow=False)
                arr = np.frombuffer(data, dtype=np.int16).astype(np.float32)/32768.0
                rms = np.sqrt(np.mean(arr.astype(np.float64) ** 2))
                if rms >= speech_rms:
                    y = record_from_mic(window_sec, sr)
                    stream.stop_stream()
                    stream.close()
                    pa.terminate()
                    return y
                if (time.time() - start) > max_wait:
                    break
            stream.stop_stream()
            stream.close()
            pa.terminate()
        except Exception:
            pass

    # ffmpeg fallback: just record a window and return (best-effort)
    y = record_with_ffmpeg(window_sec, sr)
    return y

def test_keyword(model_dir, keyword, meta, model_tuple):
    print(f"\n=== Testing keyword: {keyword} ===")
    sr = meta.get("sample_rate", 22050)

    # POSITIVE: start continuous listening and stop when model detects the keyword
    input("Press Enter to START listening for POSITIVE sample (speak the keyword). Listening will stop when detected.")
    y_pos, prob_pos = listen_for_trigger(meta, model_tuple, window_sec=1.5, hop_sec=0.3, threshold=0.6, timeout=40)
    if y_pos is None:
        print("[!] No positive detection via live listening. Falling back to manual recording/file input.")
        ypos = record_or_load(DEFAULT_RECORD_SECONDS, sr, prompt_label="positive sample")
        if ypos is None:
            print("[!] Skipping keyword due to no positive sample.")
            return {"keyword": keyword, "pos_prob": 0.0, "neg_prob": 0.0, "pass": False}
        mf_pos = preprocess_audio(ypos, meta)
        prob_pos = predict_from_model(model_tuple, mf_pos)
    else:
        # already have detected window
        mf_pos = preprocess_audio(y_pos, meta)

    print(f"[+] Positive sample probability: {prob_pos:.4f}")

    # NEGATIVE: listen for any speech (not the keyword) and evaluate
    input("Press Enter to START listening for NEGATIVE sample (say something else).")
    y_neg = listen_for_speech_once(meta, max_wait=40, window_sec=1.5)
    if y_neg is None:
        print("[!] No negative speech captured via live listening. Falling back to manual recording/file input.")
        yneg = record_or_load(DEFAULT_RECORD_SECONDS, sr, prompt_label="negative sample")
        if yneg is None:
            print("[!] Skipping keyword due to no negative sample.")
            return {"keyword": keyword, "pos_prob": prob_pos, "neg_prob": 0.0, "pass": False}
        mf_neg = preprocess_audio(yneg, meta)
        prob_neg = predict_from_model(model_tuple, mf_neg)
    else:
        mf_neg = preprocess_audio(y_neg, meta)
        prob_neg = predict_from_model(model_tuple, mf_neg)

    print(f"[+] Negative sample probability: {prob_neg:.4f}")

    # summary and simple decision
    print(f"\nResult for '{keyword}': positive_prob={prob_pos:.4f}, negative_prob={prob_neg:.4f}")
    passed = (prob_pos > 0.5) and (prob_neg < 0.5)
    print("[PASS]" if passed else "[FAIL]")
    return {"keyword": keyword, "pos_prob": prob_pos, "neg_prob": prob_neg, "pass": passed}

def main():
    p = argparse.ArgumentParser(description="Interactive test for trained hotword models in train/output/<keyword>")
    p.add_argument("--keyword", "-k", help="Test only this keyword (folder name)", default=None)
    p.add_argument("--all", action="store_true", help="Explicit: test all keywords (default behavior if --keyword not given)")
    args = p.parse_args()

    # default behavior: test all when no keyword provided
    model_dirs = find_model_dirs(MODEL_ROOT)
    if not model_dirs:
        print(f"[!] No trained models found in {MODEL_ROOT}")
        return

    targets = []
    if args.keyword:
        md = MODEL_ROOT / args.keyword
        if md.exists() and md.is_dir():
            targets = [md]
        else:
            print(f"[!] Keyword folder not found: {md}")
            return
    else:
        targets = model_dirs

    results = []
    for md in targets:
        keyword = md.name
        meta = load_metadata(md)
        if not meta:
            print(f"[!] No metadata.json for {keyword}, skipping.")
            continue
        mtype_path = find_model_file(md, keyword)
        if mtype_path[0] is None:
            print(f"[!] No model found for {keyword} in {md}, skipping.")
            continue
        model_tuple = load_model(mtype_path)
        if model_tuple[0] is None:
            print(f"[!] Failed to load model for {keyword}, skipping.")
            continue
        try:
            res = test_keyword(md, keyword, meta, model_tuple)
            results.append(res)
        except KeyboardInterrupt:
            print("\n[!] Aborted by user.")
            break
        except Exception as e:
            print(f"[!] Error testing {keyword}: {e}")
            continue

    # final summary
    print("\n=== Summary ===")
    for r in results:
        status = "PASS" if r["pass"] else "FAIL"
        print(f"{r['keyword']}: {status} (pos={r['pos_prob']:.3f}, neg={r['neg_prob']:.3f})")

if __name__ == "__main__":
    main()