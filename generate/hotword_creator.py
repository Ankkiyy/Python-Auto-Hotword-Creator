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
BASE_DIR = "../audio_samples"  # Updated base directory
os.makedirs(BASE_DIR, exist_ok=True)

PITCHS = [-3, -2, -1, 0, 1, 2, 3]  # expanded pitch shift steps around zero
RATES = [150, 180, 210]    # Speaking speeds
VOLUMES = [0.3, 0.7, 1.0]  # include lowest volume 0.3 up to 1.0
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

# replace previous accent detection with accent+gender detection
def detect_accent_gender_map():
	"""Detect one male+female voice id per accent (us, uk, in, arabic, japanese) with fallbacks."""
	try:
		eng = pyttsx3.init()
		voices = eng.getProperty("voices") or []
	except Exception:
		voices = []
	accent_keys = {
		"US": ("en-us", "us", "american", "alex", "samantha"),
		"UK": ("en-gb", "en_gb", "british", "english_rp", "uk"),
		"IN": ("en-in", "india", "indian", "hindi"),
		"ARABIC": ("ar", "arabic", "arab"),
		"JAPANESE": ("ja", "japanese", "jp")
	}
	# gender tokens
	female_tokens = ("female", "zira", "samantha", "karen", "vicki")
	male_tokens = ("male", "david", "alex", "tom", "mark")

	def tokens_of(v):
		toks = []
		name = (getattr(v, "name", "") or "").lower()
		vid = (getattr(v, "id", "") or "").lower()
		toks.extend(name.split())
		toks.extend(vid.split())
		langs = getattr(v, "languages", None) or []
		for L in langs:
			try:
				s = L.decode() if isinstance(L, (bytes, bytearray)) else str(L)
			except Exception:
				s = str(L)
			toks.append(s.lower())
		return " ".join(toks)

	# init map: accent -> { 'male': id, 'female': id }
	accent_map = {k: {"male": None, "female": None} for k in accent_keys}

	# try to find per-accent gendered voices
	for v in voices:
		toks = tokens_of(v)
		for accent, keys in accent_keys.items():
			if any(k in toks for k in keys):
				# prefer female if token matches female tokens
				if any(ft in toks for ft in female_tokens) and not accent_map[accent]["female"]:
					accent_map[accent]["female"] = v.id
				if any(mt in toks for mt in male_tokens) and not accent_map[accent]["male"]:
					accent_map[accent]["male"] = v.id

	# second pass: fill any remaining gender slots using heuristics
	for v in voices:
		toks = tokens_of(v)
		for accent in accent_keys:
			if accent_map[accent]["female"] is None and any(ft in toks for ft in female_tokens):
				accent_map[accent]["female"] = v.id
			if accent_map[accent]["male"] is None and any(mt in toks for mt in male_tokens):
				accent_map[accent]["male"] = v.id

	# final fallbacks: assign distinct voices where possible or reuse
	used = set()
	for accent in accent_map:
		# try to pick a voice that matches accent at all
		if not accent_map[accent]["female"]:
			for v in voices:
				if v.id not in used:
					accent_map[accent]["female"] = v.id
					used.add(v.id)
					break
		if not accent_map[accent]["male"]:
			for v in voices:
				if v.id not in used:
					accent_map[accent]["male"] = v.id
					used.add(v.id)
					break
		# final fallback to any first voice if still None
		if not accent_map[accent]["female"] and voices:
			accent_map[accent]["female"] = voices[0].id
		if not accent_map[accent]["male"] and voices:
			accent_map[accent]["male"] = voices[0].id

	# stop engine if available
	try:
		if 'eng' in locals():
			eng.stop()
	except Exception:
		pass
	return accent_map

ACCENT_GENDER_MAP = detect_accent_gender_map()
ACCENT_VARIANTS = [k for k in ACCENT_GENDER_MAP.keys()]
GENDERS = ["male", "female"]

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
    """Applies pitch shift using librosa and writes file with explicit PITCH{n} in name."""
    y, sr = librosa.load(file_path, sr=None)
    y_shifted = librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)
    # try to replace PITCH0 token if present, otherwise append
    base, ext = os.path.splitext(file_path)
    if "_PITCH0_" in base:
        shifted_base = base.replace("_PITCH0_", f"_PITCH{n_steps}_")
    else:
        shifted_base = f"{base}_PITCH{n_steps}"
    shifted_path = f"{shifted_base}{ext}"
    sf.write(shifted_path, y_shifted, sr)
    return shifted_path


def generate_hotword_variations(hotword, outer_tracker=None):
	"""Generates all TTS variations for a hotword in audio_samples/<hotword>/"""
	word_dir = os.path.join(BASE_DIR, hotword)
	os.makedirs(word_dir, exist_ok=True)

	# compute how many tasks: one base file + pitch-shifts (non-zero) per base file, across accents and genders
	base_count = len(RATES) * len(VOLUMES) * SAMPLES_PER_COMBO * max(1, len(ACCENT_VARIANTS)) * len(GENDERS)
	per_base_tasks = 1 + sum(1 for p in PITCHS if p != 0)
	total_tasks = base_count * per_base_tasks

	tracker = ProgressTracker()
	tracker.start(total_tasks, hotword)

	for accent_label in ACCENT_VARIANTS:
		for gender_label in GENDERS:
			voice_id = ACCENT_GENDER_MAP.get(accent_label, {}).get(gender_label)
			for rate in RATES:
				for volume in VOLUMES:
					for i in range(SAMPLES_PER_COMBO):
						# filename format: Scarlet_UK_MALE_PITCH0_R180_V0.3_0.wav
						base_file = os.path.join(
							word_dir,
							f"{hotword}_{accent_label}_{gender_label.upper()}_PITCH0_R{rate}_V{volume}_{i}.wav"
						)
						tracker.set_desc(f"{hotword}:{accent_label}:{gender_label} TTS r{rate} v{volume} #{i}")
						generate_base_tts(hotword, rate, volume, base_file, voice_id=voice_id)
						tracker.update(1)
						if outer_tracker:
							outer_tracker.update(1)

						# Apply pitch shifts (non-zero)
						for pitch in PITCHS:
							if pitch != 0:
								tracker.set_desc(f"{hotword}:{accent_label}:{gender_label} pitch {pitch} r{rate} v{volume} #{i}")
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
base_count = len(RATES) * len(VOLUMES) * SAMPLES_PER_COMBO * max(1, len(ACCENT_VARIANTS)) * len(GENDERS)
per_base_tasks = 1 + sum(1 for p in PITCHS if p != 0)
grand_total = len(hotwords) * base_count * per_base_tasks

overall = ProgressTracker()
overall.start(grand_total, "Overall")

for word in hotwords:
	generate_hotword_variations(word, outer_tracker=overall)

overall.finish()
print("[+] All hotword variations generated.")