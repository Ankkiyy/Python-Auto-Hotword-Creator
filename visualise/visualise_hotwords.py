import os
import glob
import librosa
import numpy as np
import matplotlib.pyplot as plt
from itertools import cycle

"""
Visualise all WAV files per keyword folder.
Saves one PNG per keyword in ./visualise/output
"""

# BASE_AUDIO_DIR was pointing to project root; change to ../audio_samples relative to this visualise file
BASE_AUDIO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "audio_samples"))
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEFAULT_SR = 22050  # common sampling rate for plotting

def find_keyword_dirs(base_dir=BASE_AUDIO_DIR):
	# each subdirectory in base_dir is treated as a keyword
	if not os.path.isdir(base_dir):
		return []
	return sorted([os.path.join(base_dir, d) for d in os.listdir(base_dir)
		if os.path.isdir(os.path.join(base_dir, d))])

def gather_wavs(keyword_dir):
	# find wav files recursively
	pattern = os.path.join(keyword_dir, "**", "*.wav")
	return sorted(glob.glob(pattern, recursive=True))

def load_and_pad(wav_paths, sr=DEFAULT_SR):
	signals = []
	lengths = []
	for p in wav_paths:
		try:
			y, _ = librosa.load(p, sr=sr, mono=True)
		except Exception:
			# skip bad files
			continue
		signals.append((p, y))
		lengths.append(len(y))
	# return a consistent tuple even if nothing was loaded
	if not signals:
		return [], 0
	max_len = max(lengths) if lengths else 0
	# pad to max_len
	padded = [(os.path.basename(p), np.pad(y, (0, max_len - len(y)), mode="constant")) for p, y in signals]
	return padded, max_len

def plot_keyword_waveforms(keyword_dir, save_dir=OUTPUT_DIR, sr=DEFAULT_SR):
	keyword = os.path.basename(keyword_dir)
	wavs = gather_wavs(keyword_dir)
	if not wavs:
		print(f"[!] No WAVs for '{keyword}', skipping.")
		return
	padded_list, max_len = load_and_pad(wavs, sr=sr)
	if not padded_list:
		print(f"[!] Failed to load WAVs for '{keyword}', skipping.")
		return

	t = np.linspace(0, max_len / sr, num=max_len)
	plt.figure(figsize=(10, 4))
	colors = cycle(plt.cm.tab10.colors)
	for fname, y in padded_list:
		c = next(colors)
		# no label per user request (remove per-file legend entries)
		plt.plot(t, y, alpha=0.6, linewidth=0.9, color=c)
	plt.title(f"Waveforms for keyword: {keyword}")
	plt.xlabel("Time (s)")
	plt.ylabel("Amplitude")
	# removed legend to avoid many labels
	# plt.legend(loc="upper right", fontsize="x-small", ncol=2)
	plt.tight_layout()
	out_path = os.path.join(save_dir, f"{keyword}_waveforms.png")
	plt.savefig(out_path, dpi=150)
	plt.close()
	print(f"[+] Saved visualization for '{keyword}' -> {out_path}")

def main(base_dir=BASE_AUDIO_DIR, out_dir=OUTPUT_DIR):
	kw_dirs = find_keyword_dirs(base_dir)
	if not kw_dirs:
		print(f"[!] No keyword folders found in {base_dir}")
		return
	print(f"[i] Found {len(kw_dirs)} keyword(s). Creating visualisations in {out_dir}")
	for kd in kw_dirs:
		plot_keyword_waveforms(kd, save_dir=out_dir)

if __name__ == "__main__":
	main()