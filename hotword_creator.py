import os
import pyttsx3
from pydub import AudioSegment
import librosa
import soundfile as sf
import sys
import time

# =========================
# Configuration
# =========================
BASE_DIR = "audio_samples"  # Updated base directory
os.makedirs(BASE_DIR, exist_ok=True)

PITCHS = [-3, -2, -1, 0, 1, 2, 3]  # expanded pitch shift steps around zero
RATES = [150, 180, 210]    # Speaking speeds
VOLUMES = [0.7, 1.0]       # Volume levels
SAMPLES_PER_COMBO = 2      # Multiple recordings per combination

# new: simple CLI progress tracker
class ProgressTracker:
	"""Minimal CLI progress display: updates a single line with current/total and percent."""
	def __init__(self):
		self.total = 0
		self.current = 0
		self.desc = ""

	def start(self, total, desc=""):
		self.total = total or 0
		self.current = 0
		self.desc = desc
		self._print()

	def update(self, n=1):
		self.current += n
		if self.current > self.total:
			self.current = self.total
		self._print()

	def finish(self):
		self.current = self.total
		self._print()
		sys.stdout.write("\n")
		sys.stdout.flush()

	# new: allow updating the description shown in the progress line
	def set_desc(self, desc):
		self.desc = desc
		self._print()

	def _print(self):
		if self.total:
			pct = (self.current / self.total) * 100
		else:
			pct = 100
		sys.stdout.write(f"\r[{self.desc}] {self.current}/{self.total} ({pct:.0f}%)")
		sys.stdout.flush()

# =========================
# Functions
# =========================

# new: detect available male/female voice ids (with fallbacks)
def detect_voice_map():
	eng = pyttsx3.init()
	voices = eng.getProperty("voices") or []
	voice_map = {}
	for v in voices:
		name = (v.name or "").lower()
		vid = (v.id or "").lower()
		# heuristics for common voice names
		if any(k in name for k in ("female", "zira", "samantha", "zira")) or any(k in vid for k in ("zira", "samantha")):
			if "female" not in voice_map:
				voice_map["female"] = v.id
		if any(k in name for k in ("male", "david", "alex")) or any(k in vid for k in ("david", "alex")):
			if "male" not in voice_map:
				voice_map["male"] = v.id
	# fallback assignments
	if "female" not in voice_map and voices:
		voice_map["female"] = voices[0].id
	if "male" not in voice_map:
		voice_map["male"] = voices[1].id if len(voices) > 1 else voices[0].id if voices else None
	try:
		eng.stop()
	except Exception:
		pass
	return voice_map

VOICE_MAP = detect_voice_map()
VOICE_VARIANTS = [k for k in ("female", "male") if VOICE_MAP.get(k)]

def generate_base_tts(hotword, rate, volume, output_path, voice_id=None, wait_timeout=15.0):
    """Generates base TTS WAV using pyttsx3. Creates engine per-call and waits for output file."""
    # create engine per file to avoid long-lived queue issues
    engine_local = pyttsx3.init()
    engine_local.setProperty('rate', rate)
    engine_local.setProperty('volume', volume)
    if voice_id:
        try:
            engine_local.setProperty('voice', voice_id)
        except Exception:
            pass
    engine_local.save_to_file(hotword, output_path)
    engine_local.runAndWait()
    try:
        engine_local.stop()
    except Exception:
        pass
    # wait for the file to appear / be written (helps when engine writes asynchronously)
    start = time.time()
    while True:
        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            break
        if time.time() - start > wait_timeout:
            # give up waiting; continue so overall process isn't stuck
            print(f"\n[!] Warning: output file not ready after {wait_timeout}s: {output_path}")
            break
        time.sleep(0.1)

    # Ensure WAV format if possible; fall back silently if conversion fails
    try:
        sound = AudioSegment.from_file(output_path)
        sound.export(output_path, format="wav")
    except Exception as e:
        # conversion failed (e.g., ffmpeg missing) — continue with whatever was produced
        print(f"\n[!] Warning: failed to convert {output_path} to WAV ({e}); continuing")


def apply_pitch_shift(file_path, n_steps):
    """Applies pitch shift using librosa."""
    y, sr = librosa.load(file_path, sr=None)
    # original call raised TypeError in newer librosa: positional sr is not allowed
    # changed to pass sr as a keyword-only argument
    y_shifted = librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)
    shifted_path = file_path.replace(".wav", f"_shift{n_steps}.wav")
    sf.write(shifted_path, y_shifted, sr)
    return shifted_path


def generate_hotword_variations(hotword, outer_tracker=None):
	"""Generates all TTS variations for a hotword in audio_samples/<hotword>/"""
	word_dir = os.path.join(BASE_DIR, hotword)
	os.makedirs(word_dir, exist_ok=True)

	# compute how many tasks: one base file + pitch-shifts (non-zero) per base file, across voices
	base_count = len(RATES) * len(VOLUMES) * SAMPLES_PER_COMBO * max(1, len(VOICE_VARIANTS))
	per_base_tasks = 1 + sum(1 for p in PITCHS if p != 0)
	total_tasks = base_count * per_base_tasks

	tracker = ProgressTracker()
	tracker.start(total_tasks, hotword)

	for voice_label in VOICE_VARIANTS:
		voice_id = VOICE_MAP.get(voice_label)
		for rate in RATES:
			for volume in VOLUMES:
				for i in range(SAMPLES_PER_COMBO):
					base_file = os.path.join(word_dir, f"{hotword}_{voice_label}_r{rate}_v{volume}_{i}.wav")
					# show what we're doing so the CLI doesn't "look stuck"
					tracker.set_desc(f"{hotword}:{voice_label} TTS r{rate} v{volume} #{i}")
					generate_base_tts(hotword, rate, volume, base_file, voice_id=voice_id)
					tracker.update(1)
					if outer_tracker:
						outer_tracker.update(1)

					# Apply pitch shifts
					for pitch in PITCHS:
						if pitch != 0:
							tracker.set_desc(f"{hotword}:{voice_label} pitch {pitch} r{rate} v{volume} #{i}")
							apply_pitch_shift(base_file, pitch)
							tracker.update(1)
							if outer_tracker:
								outer_tracker.update(1)

	tracker.finish()
	print(f"[+] Generated data for '{hotword}' in {word_dir}")


# =========================
# Example Usage
# =========================
hotwords = ["Scarlet", "Jarvis", "Friday"]  # Add your hotwords here

# compute grand total
base_count = len(RATES) * len(VOLUMES) * SAMPLES_PER_COMBO * max(1, len(VOICE_VARIANTS))
per_base_tasks = 1 + sum(1 for p in PITCHS if p != 0)
grand_total = len(hotwords) * base_count * per_base_tasks

overall = ProgressTracker()
overall.start(grand_total, "Overall")

for word in hotwords:
	generate_hotword_variations(word, outer_tracker=overall)

overall.finish()
print("[+] All hotword variations generated.")