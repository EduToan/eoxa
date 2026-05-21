import sys
import torch
import whisper
import os
from pathlib import Path
from nltk.corpus import cmudict
from phonemizer import phonemize
from pydub import AudioSegment
from praatio import textgrid
import librosa
import numpy as np
import json
from collections import defaultdict

os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = r"C:\Program Files\eSpeak NG\libespeak-ng.dll"

# Force UTF-8 output so IPA characters from phonemizer don't crash on Windows cp1252
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')



# Load CMU dictionary
cmu = cmudict.dict()

os.makedirs("wav_input", exist_ok=True)
sound = AudioSegment.from_mp3("input/free.mp3")
sound.export("wav_input/free.wav", format="wav")
print("WAV file created successfully!")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})")
model = whisper.load_model("small", device=device)
result = model.transcribe("wav_input/free.wav", language='en')

# Get transcribed text
text = result["text"]
print("Transcribed text:", text)

# Export transcription to text file
with open("wav_input/free.txt", "w", encoding="utf-8") as f:
    f.write(text)
print("Transcription saved to wav_input/free.txt")

# Run MFA alignment
import subprocess
print("\nRunning MFA alignment...")
os.makedirs("aligned_output", exist_ok=True)

# Delete stale TextGrid so a failed alignment can never silently reuse old data
stale_tg = "aligned_output/free.TextGrid"
if os.path.exists(stale_tg):
    os.remove(stale_tg)
    print("Removed stale TextGrid.")

try:
    # Run MFA align command — --clean wipes MFA's corpus database, --overwrite forces fresh output
    mfa_command = r"C:\Users\admin\miniconda3\Scripts\conda.exe run -n mfa mfa align --clean --overwrite wav_input english_us_arpa english_us_arpa aligned_output"
    result = subprocess.run(mfa_command, shell=True, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode == 0:
        print("MFA alignment completed successfully!")
    else:
        print("MFA alignment failed:")
        print(result.stderr)
except Exception as e:
    print(f"Error running MFA: {e}")

# Process each word for phonemes
# expected: list of dicts, one per word token, preserving transcript order
# Each dict: {"word": original, "clean": lowercased+stripped, "phonemes": [ARPABET, ...], "source": "cmu"|"espeak"}
# phonemes are ARPABET strings as returned by CMUdict (e.g. ["T", "R", "AE1", "N", "S", "P", "AO1", "R", "T"])
# stress markers (0/1/2) are kept so vowel stress analysis is possible later
words = text.split()
expected = []

for word in words:
    word_clean = word.lower().strip('.,!?;:\'\"')

    if word_clean in cmu:
        # CMUdict returns ARPABET with stress markers — take first pronunciation
        phoneme_list = list(cmu[word_clean][0])
        source = "cmu"
    else:
        # Phonemizer returns IPA; store raw IPA and mark source so a
        # later conversion step can handle OOV words properly
        ipa = phonemize(word_clean, language='en-us', backend='espeak').strip()
        phoneme_list = ipa.split()
        source = "espeak_ipa"

    entry = {
        "word": word,
        "clean": word_clean,
        "phonemes": phoneme_list,
        "source": source,
    }
    expected.append(entry)
    print(f"{word} ({source}): {' '.join(phoneme_list)}")

print(f"\nBuilt expected phoneme table for {len(expected)} word tokens.")

# Build observed: list of per-word phone intervals from MFA TextGrid
# observed[i] corresponds to expected[i] — same word order, same index
# Each entry: {"word": str, "start": float, "end": float, "phones": [{"label","start","end","duration_ms"}]}
textgrid_path = "aligned_output/free.TextGrid"
observed = []

if os.path.exists(textgrid_path):
    tg = textgrid.openTextgrid(textgrid_path, includeEmptyIntervals=False)
    print(f"\nTextGrid loaded from {textgrid_path}")
    print(f"Tiers: {tg.tierNames}")

    # MFA names tiers "words" and "phones" — find them by substring match
    # so the code works even if the model prefixes tier names
    word_tier_name  = next((n for n in tg.tierNames if "word"  in n.lower()), None)
    phone_tier_name = next((n for n in tg.tierNames if "phone" in n.lower()), None)

    if word_tier_name is None or phone_tier_name is None:
        print(f"ERROR: could not locate word/phone tiers. Found: {tg.tierNames}")
    else:
        word_tier  = tg.getTier(word_tier_name)
        phone_tier = tg.getTier(phone_tier_name)
        phone_entries = list(phone_tier.entries)

        # MFA silence labels that should not be treated as real phonemes
        SILENCE_LABELS = {"sp", "sil", "SIL", "SP", "<eps>", ""}

        for word_entry in word_tier.entries:
            # Collect every phone whose boundaries sit inside this word's span.
            # Use a small epsilon (1 ms) to tolerate floating-point boundary jitter.
            word_phones = []
            for ph in phone_entries:
                within = (ph.start >= word_entry.start - 0.001 and
                          ph.end   <= word_entry.end   + 0.001)
                if within and ph.label not in SILENCE_LABELS:
                    word_phones.append({
                        "label":       ph.label,
                        "start":       ph.start,
                        "end":         ph.end,
                        "duration_ms": round((ph.end - ph.start) * 1000, 1),
                    })

            observed.append({
                "word":   word_entry.label,
                "start":  word_entry.start,
                "end":    word_entry.end,
                "phones": word_phones,
            })

        # Print alignment summary — flag any word-label mismatches between
        # Whisper transcript (expected) and MFA word tier (observed)
        print(f"\nObserved phone sequence ({len(observed)} words aligned):")
        for i, obs in enumerate(observed):
            exp_clean = expected[i]["clean"] if i < len(expected) else "???"
            match_flag = " " if obs["word"].lower() == exp_clean else "!"
            phones_str = " ".join(p["label"] for p in obs["phones"]) or "(none)"
            print(f"  [{match_flag}] {obs['word']:<15s} "
                  f"phones: [{phones_str}]  "
                  f"({obs['start']:.3f}s – {obs['end']:.3f}s)")

        if len(observed) != len(expected):
            print(f"\nWARNING: expected {len(expected)} words from transcript "
                  f"but TextGrid has {len(observed)} word intervals. "
                  f"Index alignment may be off for words beyond index "
                  f"{min(len(observed), len(expected)) - 1}.")
else:
    print(f"\nTextGrid file not found at {textgrid_path}")

# Load the WAV into memory as a numpy array for acoustic analysis.
# sr=None preserves the file's native sample rate (no resampling).
# Everything from this point forward reads from `audio` and `sr`.
wav_path = "wav_input/free.wav"
audio, sr = librosa.load(wav_path, sr=None, mono=True)
print(f"\nAudio loaded: {len(audio)} samples at {sr} Hz "
      f"({len(audio)/sr:.2f}s total)")

# ---------------------------------------------------------------------------
# Step 4: Deletion detection
# A phoneme is flagged as deleted when the audio in its aligned time window
# is effectively silent — meaning the speaker did not produce that sound.
#
# Two independent checks (both can fire; having both raises confidence):
#   1. Duration < MIN_PHONEME_DURATION_MS  — MFA gave it almost no time
#   2. RMS energy < silence_threshold      — the waveform is near-silence
#
# silence_threshold is computed dynamically as the 5th-percentile of
# frame-level RMS across the whole file, so it scales with recording volume.
# ---------------------------------------------------------------------------

MIN_PHONEME_DURATION_MS = 20.0

def _has_stop_closure(segment):
    """Return True if `segment` contains a real stop closure phase.

    A produced stop has:  [vowel tail] → [closure silence] → [burst / aspiration]
    A deleted stop has:   [vowel tail] → [continued silence] — no burst after the drop.
    A sharp vowel cutoff: [vowel]      → [silence]           — same shape as deleted stop.

    We require TWO conditions:
      1. An energy drop: the minimum-energy frame is < CLOSURE_RATIO of the max.
      2. A recovery after the minimum: energy rises again after the lowest frame,
         indicating a burst/aspiration follows the closure.
         Without recovery, the drop is just the vowel ending — not a real stop.
    """
    CLOSURE_RATIO    = 0.20   # min frame must be < 20 % of max
    RECOVERY_RATIO   = 0.30   # frame after min must recover to > 30 % of max
    MIN_FRAMES       = 5      # need at least 5 frames to check pre/post-min

    n = len(segment)
    if n < MIN_FRAMES:
        return False

    frame_size = max(n // MIN_FRAMES, 1)
    rms_vals = []
    for k in range(MIN_FRAMES):
        frame = segment[k * frame_size : (k + 1) * frame_size]
        rms_vals.append(float(np.sqrt(np.mean(frame ** 2))) if len(frame) > 0 else 0.0)

    max_rms = max(rms_vals)
    if max_rms < 1e-9:
        return False   # whole segment is silence — let is_quiet handle it

    min_idx = rms_vals.index(min(rms_vals))

    # Condition 1: there must be a significant energy drop
    if (rms_vals[min_idx] / max_rms) >= CLOSURE_RATIO:
        return False

    # Condition 2: energy must recover after the minimum (burst follows closure).
    # If the minimum is the last frame, no recovery is possible → not a real stop.
    if min_idx >= len(rms_vals) - 1:
        return False
    post_min_rms = max(rms_vals[min_idx + 1:])
    if (post_min_rms / max_rms) < RECOVERY_RATIO:
        return False   # energy stays low after the drop → vowel cutoff, not a burst

    return True


# Compute file-wide RMS distribution to derive a data-driven silence floor
rms_frames = librosa.feature.rms(y=audio, frame_length=512, hop_length=256)[0]
silence_threshold = float(np.percentile(rms_frames, 5))
print(f"\nSilence threshold (5th-percentile RMS): {silence_threshold:.6f}")

# errors accumulates every detected issue across all steps
errors = []

for i, obs in enumerate(observed):
    word_label = obs["word"]
    phones     = obs["phones"]
    n_phones   = len(phones)

    for j, ph in enumerate(phones):
        # Position within word — final consonant deletions carry higher penalty
        if j == 0:
            position = "initial"
        elif j == n_phones - 1:
            position = "final"
        else:
            position = "medial"

        # Extract the waveform segment for this phoneme
        start_sample = int(ph["start"] * sr)
        end_sample   = int(ph["end"]   * sr)
        segment      = audio[start_sample : end_sample]

        rms = float(np.sqrt(np.mean(segment ** 2))) if len(segment) > 0 else 0.0

        is_short = ph["duration_ms"] < MIN_PHONEME_DURATION_MS
        is_quiet = rms < silence_threshold

        # Extra check for final stops: look for closure silence.
        # MFA forces a time-slice even for deleted stops, and vowel tail
        # energy makes is_quiet and is_short both false. A real stop will
        # have a sudden energy drop (closure phase) somewhere in its window;
        # if the window is just smoothly decaying vowel, no closure exists.
        base_label_d = ph["label"].rstrip("012")
        STOPS_SET = {"P", "T", "K", "B", "D", "G"}
        is_final_stop = (position == "final" and base_label_d in STOPS_SET)
        no_closure = is_final_stop and not _has_stop_closure(segment)

        if is_short or is_quiet or no_closure:
            # Penalty: final consonant deletions hurt intelligibility most
            base_penalty = 15 if position == "final" else 10
            # Confidence: multiple checks firing = strong evidence (1.0);
            # only one check = weaker (0.6), except no_closure on a final
            # stop which is strong evidence on its own (1.0).
            n_signals = sum([is_short, is_quiet, no_closure])
            confidence = 1.0 if (n_signals >= 2 or no_closure) else 0.6
            effective_penalty = round(base_penalty * confidence)

            evidence_parts = []
            if is_short:
                evidence_parts.append(f"duration={ph['duration_ms']}ms < {MIN_PHONEME_DURATION_MS}ms")
            if is_quiet:
                evidence_parts.append(f"rms={rms:.6f} < threshold={silence_threshold:.6f}")
            if no_closure:
                evidence_parts.append("no closure silence detected (likely vowel tail bleed)")

            errors.append({
                "word":        word_label,
                "word_index":  i,
                "phoneme":     ph["label"],
                "position":    position,
                "timestamp":   [round(ph["start"], 3), round(ph["end"], 3)],
                "type":        "deletion",
                "severity":    "major" if position == "final" else "moderate",
                "duration_ms": ph["duration_ms"],
                "rms":         round(rms, 6),
                "evidence":    ", ".join(evidence_parts),
                "penalty":     effective_penalty,
                "feedback": (
                    f"/{ph['label']}/ in '{word_label}' appears missing "
                    f"({', '.join(evidence_parts)})."
                ),
            })

print(f"\nDeletion detection: {len(errors)} issue(s) found.")
for e in errors:
    print(f"  [{e['severity'].upper():8s}] {e['word']:<15s} "
          f"/{e['phoneme']:4s} ({e['position']:7s}) "
          f"{e['duration_ms']:6.1f}ms  rms={e['rms']:.6f}  "
          f"penalty={e['penalty']}")

def has_burst_spike(audio, start_sample, end_sample, sr):
    """Return True if there is a clear burst transient at the stop release onset.

    Voiceless stops (P, T, K) produce a brief high-energy burst at release.
    Voiced stops (B, D, G) do not — their onset is smooth periodic voicing.

    Method: compare peak amplitude in the first 10 ms (burst window) against
    mean amplitude in the following 10–20 ms (post-burst / aspiration window).
    A burst ratio > BURST_RATIO_THRESHOLD indicates a real voiceless release.

    Returns False if the segment is too short to measure reliably.
    """
    BURST_RATIO_THRESHOLD = 1.8   # peak must be 1.8× the post-burst mean

    burst_end    = start_sample + int(0.010 * sr)   # first 10 ms
    postburst_end = start_sample + int(0.020 * sr)  # next 10 ms

    # Need enough samples for both windows
    if postburst_end > end_sample or burst_end >= postburst_end:
        return False

    burst_window    = audio[start_sample : burst_end]
    postburst_window = audio[burst_end    : postburst_end]

    peak_burst    = float(np.max(np.abs(burst_window)))
    mean_postburst = float(np.mean(np.abs(postburst_window)))

    if mean_postburst < 1e-9:   # near-silence — can't compute ratio
        return False

    return (peak_burst / mean_postburst) > BURST_RATIO_THRESHOLD


def is_flap_environment(phones, index):
    """Return True if the phone at *index* is a T in a natural flap environment.

    American English T is realised as a voiced flap [ɾ] when it sits
    between two vowels (intervocalic), e.g. butter, city, water, better.
    In that context a voiced acoustic signal is expected — not an error.

    phones  – list of phone dicts from the observed word (each has 'label')
    index   – position of the T within that list
    """
    VOWELS = {"AA","AE","AH","AO","AW","AY","EH","ER","EY",
              "IH","IY","OW","OY","UH","UW"}
    if phones[index]["label"].rstrip("012") != "T":
        return False
    prev  = phones[index - 1]["label"].rstrip("012") if index > 0 else None
    next_ = phones[index + 1]["label"].rstrip("012") if index < len(phones) - 1 else None
    return (prev  in VOWELS if prev  else False) and \
           (next_ in VOWELS if next_ else False)


# ---------------------------------------------------------------------------
# Step 5: Voicing error detection for stop consonants
# Compares what the audio actually sounds like at the onset of each stop
# against what it should sound like (voiced vs voiceless).
#
# Acoustic basis:
#   Voiced stops   (B D G): vocal cords vibrate → periodic signal → LOW ZCR
#   Voiceless stops (P T K): no voicing at onset → noisy/silent → HIGH ZCR
#
# We measure zero-crossing rate (ZCR) on the first 30 ms of the stop
# (the onset/release region where the voicing contrast is strongest).
# ZCR = how often the waveform crosses zero → proxy for periodicity.
#
# ZCR thresholds are fixed but scaled to be robust at typical sample rates.
# ---------------------------------------------------------------------------

VOICELESS_STOPS = {"P", "T", "K"}
VOICED_STOPS    = {"B", "D", "G"}
ALL_STOPS       = VOICELESS_STOPS | VOICED_STOPS

# ZCR decision boundaries (empirically consistent at 16–44 kHz)
VOICED_ZCR_MAX    = 0.05   # below this → clearly periodic/voiced
VOICELESS_ZCR_MIN = 0.10   # above this → clearly noisy/voiceless

# Voiced→voiceless substitution map and vice-versa
VOICING_PAIR = {"P": "B", "T": "D", "K": "G",
                "B": "P", "D": "T", "G": "K"}

# Skip phonemes already flagged as deletions — no signal to analyse
deleted_keys = {(e["word_index"], e["phoneme"]) for e in errors if e["type"] == "deletion"}

voicing_errors_found = 0

for i, obs in enumerate(observed):
    word_label = obs["word"]
    phones     = obs["phones"]
    n_phones   = len(phones)

    for j, ph in enumerate(phones):
        # Strip ARPABET stress digit (e.g. "AE1" → "AE"); stops have none but
        # strip defensively in case MFA ever annotates them differently
        base_label = ph["label"].rstrip("012")

        if base_label not in ALL_STOPS:
            continue
        if (i, ph["label"]) in deleted_keys:
            continue

        if j == 0:
            position = "initial"
        elif j == n_phones - 1:
            position = "final"
        else:
            position = "medial"

        start_sample = int(ph["start"] * sr)
        end_sample   = int(ph["end"]   * sr)

        # Analyse only the first 30 ms — the closure/release onset.
        # The full stop region includes the vowel transition; onset is cleaner.
        onset_samples = min(int(0.020 * sr), end_sample - start_sample)
        onset_segment = audio[start_sample : start_sample + onset_samples]

        if len(onset_segment) < 8:
            continue  # segment too short for meaningful ZCR

        # Duration gate: stops < 50 ms are likely reduced/weak;
        # ZCR on very short segments is acoustically unreliable
        if ph["duration_ms"] < 50:
            continue

        frame_len = min(len(onset_segment), 256)
        hop_len   = max(frame_len // 4, 1)
        zcr = librosa.feature.zero_crossing_rate(
            y=onset_segment, frame_length=frame_len, hop_length=hop_len
        )[0]
        mean_zcr = float(np.mean(zcr))

        # voicing_score: 1.0 = strongly voiced, 0.0 = strongly voiceless
        # Linear interpolation across the ZCR range [0, VOICELESS_ZCR_MIN]
        voicing_score = float(np.clip(1.0 - mean_zcr / VOICELESS_ZCR_MIN, 0.0, 1.0))

        error_detected = False
        base_penalty   = 0
        confidence     = 0.0

        if (base_label in VOICELESS_STOPS and mean_zcr < VOICED_ZCR_MAX
                and not is_flap_environment(phones, j)
                and not has_burst_spike(audio, start_sample, end_sample, sr)):
            # Expected voiceless, but onset is periodic AND no burst detected
            # → genuinely sounds voiced. (Low ZCR alone can be vowel bleed.)
            error_detected = True
            base_penalty   = 16
            confidence     = voicing_score   # stronger voicing = higher confidence

        elif base_label in VOICED_STOPS and mean_zcr > VOICELESS_ZCR_MIN:
            # Expected voiced, but onset is noisy → sounds voiceless
            error_detected = True
            base_penalty   = 16
            confidence     = 1.0 - voicing_score

        if error_detected:
            effective_penalty = round(base_penalty * confidence)
            expected_label    = base_label
            heard_like        = VOICING_PAIR[base_label]

            if base_label in VOICELESS_STOPS:
                feedback = (f"/{expected_label}/ in '{word_label}' sounded like /{heard_like}/. "
                            f"/{expected_label}/ is voiceless — release the stop without "
                            f"vibrating your vocal cords.")
            else:
                feedback = (f"/{expected_label}/ in '{word_label}' sounded like /{heard_like}/. "
                            f"/{expected_label}/ is voiced — your vocal cords should vibrate "
                            f"before and during the release.")

            errors.append({
                "word":          word_label,
                "word_index":    i,
                "phoneme":       ph["label"],
                "position":      position,
                "timestamp":     [round(ph["start"], 3), round(ph["end"], 3)],
                "type":          "substitution",
                "subtype":       "voicing",
                "severity":      "major",
                "expected":      expected_label,
                "observed_like": heard_like,
                "duration_ms":   ph["duration_ms"],
                "mean_zcr":      round(mean_zcr, 6),
                "voicing_score": round(voicing_score, 3),
                "evidence":      f"mean_zcr={mean_zcr:.6f}, voicing_score={voicing_score:.3f}",
                "penalty":       effective_penalty,
                "feedback":      feedback,
            })
            voicing_errors_found += 1

print(f"\nVoicing error detection: {voicing_errors_found} issue(s) found.")
for e in [x for x in errors if x.get("subtype") == "voicing"]:
    print(f"  [MAJOR   ] {e['word']:<15s} /{e['phoneme']:4s} ({e['position']:7s}) "
          f"expected=/{e['expected']}/  heard-like=/{e['observed_like']}/  "
          f"zcr={e['mean_zcr']:.4f}  score={e['voicing_score']:.3f}  "
          f"penalty={e['penalty']}")

# ---------------------------------------------------------------------------
# Step 5b: Fricative quality detection
# Detects when a fricative (DH, TH, V, F, Z, S, SH, ZH) was replaced by a
# stop or vowel. Common non-native errors:
#   DH → D  ("there" → "dere")    TH → T  ("think" → "tink")
#   V  → B  ("very"  → "bery")    F  → P  (less common)
#
# Acoustic basis:
#   Fricatives have turbulent airflow → energy in high frequencies.
#   Stops/vowels concentrate energy in low frequencies.
#
# Measure: spectral centroid — the "centre of mass" of the frequency
# spectrum. High centroid = fricative-like, low centroid = stop/vowel-like.
# ---------------------------------------------------------------------------

# Fricatives and what they commonly get replaced with
FRICATIVES = {"DH", "TH", "V", "F", "Z", "S", "SH", "ZH"}

# DH and TH are dental fricatives — their spectral centroid overlaps with /d/ and /t/
# because all four are dental/alveolar sounds with energy in the low frequencies.
# Instead, detect them by air continuity: a real /ð/ or /θ/ never fully blocks airflow.
# If the audio shows a stop closure (energy drop → burst), the speaker said /d/ or /t/.
CLOSURE_FRICATIVES = {"DH", "TH"}
FRICATIVE_SUB = {
    "DH": "D",  "TH": "T",
    "V":  "B",  "F":  "P",
    "Z":  "S_stop",  "S": "T_stop",
    "SH": "CH", "ZH": "JH",
}

# Spectral centroid thresholds (Hz).
# True fricatives typically have centroid > 2000 Hz.
# If the centroid is below MIN_CENTROID, the sound lacks fricative turbulence.
MIN_FRICATIVE_CENTROID_HZ = 1800

# Typical DH/TH duration when correctly produced (continuous airflow = takes time).
# If MFA squeezes DH/TH into a very short window, the speaker likely made a quick
# /d/ or /t/ tap instead of sustained fricative airflow.
MIN_DENTAL_FRICATIVE_MS = 45  # real /ð/ or /θ/ is almost always ≥ 50 ms

# Skip already-flagged phonemes
deleted_keys_5b = {(e["word_index"], e["phoneme"]) for e in errors if e["type"] == "deletion"}

fricative_errors_found = 0

for i, obs in enumerate(observed):
    word_label = obs["word"]
    phones     = obs["phones"]
    n_phones   = len(phones)

    for j, ph in enumerate(phones):
        base_label = ph["label"].rstrip("012")

        if base_label not in FRICATIVES:
            continue
        if (i, ph["label"]) in deleted_keys_5b:
            continue

        # Duration gate — very short segments are unreliable to measure.
        # Exception: for DH/TH we use short duration *itself* as evidence,
        # because a real /ð/ or /θ/ requires sustained airflow (≥ 45-50ms).
        # A /d/ or /t/ tap is naturally very short (10-30ms).
        if base_label not in CLOSURE_FRICATIVES and ph["duration_ms"] < 30:
            continue

        if j == 0:
            position = "initial"
        elif j == n_phones - 1:
            position = "final"
        else:
            position = "medial"

        start_sample = int(ph["start"] * sr)
        end_sample   = int(ph["end"]   * sr)
        segment      = audio[start_sample : end_sample]

        if len(segment) < 64:
            continue

        heard_like  = FRICATIVE_SUB.get(base_label, "?")
        flagged     = False
        confidence  = 0.0
        evidence    = ""
        centroid_hz = None

        if base_label in CLOSURE_FRICATIVES:
            # --- Dental fricative /ð/ and /θ/ detection ---
            # Two independent signals, either can flag an error:
            #
            # Signal 1 — Stop closure: a real /ð/ never blocks airflow.
            #   If energy drops to near-zero then bursts, the speaker made /d/.
            #
            # Signal 2 — Abnormally short duration: a real /ð/ needs sustained
            #   airflow (typically 50-100ms). A /d/ or /t/ tap is 10-30ms.
            #   When MFA forces DH into a tiny window, that's strong evidence.

            has_closure   = _has_stop_closure(segment)
            is_too_short  = ph["duration_ms"] < MIN_DENTAL_FRICATIVE_MS

            if has_closure and is_too_short:
                flagged    = True
                confidence = 0.85
                evidence   = (f"stop closure detected AND duration only "
                              f"{ph['duration_ms']:.0f}ms (expected ≥{MIN_DENTAL_FRICATIVE_MS}ms)")
            elif has_closure:
                flagged    = True
                confidence = 0.75
                evidence   = "stop closure detected: air blocked then burst"
            elif is_too_short:
                flagged    = True
                confidence = 0.65
                evidence   = (f"duration only {ph['duration_ms']:.0f}ms "
                              f"(expected ≥{MIN_DENTAL_FRICATIVE_MS}ms for sustained airflow)")
        else:
            # --- Spectral centroid check for sibilants and labiodentals ---
            # S, Z, SH, ZH, F, V have strong high-frequency turbulence.
            # Their stop counterparts (T, D, P, B) concentrate energy much lower.
            # Centroid reliably separates these pairs.
            centroid = librosa.feature.spectral_centroid(
                y=segment, sr=sr, n_fft=min(512, len(segment)),
                hop_length=max(len(segment) // 4, 1)
            )[0]
            mean_centroid = float(np.mean(centroid))
            centroid_hz   = round(mean_centroid, 1)
            if mean_centroid < MIN_FRICATIVE_CENTROID_HZ:
                centroid_ratio = mean_centroid / MIN_FRICATIVE_CENTROID_HZ
                confidence     = float(np.clip(1.0 - centroid_ratio, 0.0, 1.0))
                evidence       = f"centroid={mean_centroid:.1f}Hz < {MIN_FRICATIVE_CENTROID_HZ}Hz"
                flagged        = True

        if not flagged:
            continue

        base_penalty     = 14
        effective_penalty = round(base_penalty * confidence)
        if effective_penalty < 2:
            continue  # barely below threshold — not worth flagging

        if base_label in CLOSURE_FRICATIVES:
            feedback = (f"/{base_label}/ in '{word_label}': your tongue fully blocked the air "
                        f"(like /{heard_like}/). "
                        f"For /{base_label}/, put your tongue between your teeth and "
                        f"keep air flowing continuously — don't let it stop.")
        else:
            feedback = (f"/{base_label}/ in '{word_label}' lacked fricative turbulence "
                        f"({evidence}). "
                        f"It may have sounded more like /{heard_like}/. "
                        f"Push air through a narrow gap rather than fully blocking it.")

        err = {
            "word":           word_label,
            "word_index":     i,
            "phoneme":        ph["label"],
            "position":       position,
            "timestamp":      [round(ph["start"], 3), round(ph["end"], 3)],
            "type":           "substitution",
            "subtype":        "fricative_quality",
            "severity":       "major" if confidence > 0.6 else "moderate",
            "expected":       base_label,
            "observed_like":  heard_like,
            "duration_ms":    ph["duration_ms"],
            "confidence":     round(confidence, 3),
            "evidence":       evidence,
            "penalty":        effective_penalty,
            "feedback":       feedback,
        }
        if centroid_hz is not None:
            err["centroid_hz"] = centroid_hz
        errors.append(err)
        fricative_errors_found += 1

print(f"\nFricative quality detection: {fricative_errors_found} issue(s) found.")
for e in [x for x in errors if x.get("subtype") == "fricative_quality"]:
    centroid_str = f"  centroid={e['centroid_hz']:.0f}Hz" if "centroid_hz" in e else "  [closure method]"
    print(f"  [{e['severity'].upper():8s}] {e['word']:<15s} /{e['phoneme']:4s} ({e['position']:7s}) "
          f"expected=/{e['expected']}/  heard-like=/{e['observed_like']}/{centroid_str}  "
          f"conf={e['confidence']:.3f}  penalty={e['penalty']}")

# ---------------------------------------------------------------------------
# Step 6: Timing anomaly detection
# Flags phonemes whose duration is statistically unusual compared to a
# reference distribution for that phoneme class.
#
# Formula: z = (duration_ms - median) / MAD
#   |z| > 3.0              → error   (2–8 pt penalty scaled by |z|)
#   2.0 < |z| ≤ 3.0        → warning (2–4 pt penalty)
#   primary-stressed vowels → penalty × 1.5  (stress timing matters more)
#
# Reference table: bootstrapped heuristic medians/MADs for conversational
# English. Replace with learned distributions from native data later.
# ---------------------------------------------------------------------------

# (median_ms, MAD_ms) per ARPABET base label (stress digits stripped)
PHONEME_DURATION_REF = {
    # ---- vowels ----
    "AA": (120, 30), "AE": (120, 30), "AH": (90,  25),
    "AO": (130, 30), "AW": (160, 40), "AY": (160, 40),
    "EH": (110, 25), "ER": (130, 30), "EY": (140, 35),
    "IH": (80,  20), "IY": (130, 30), "OW": (150, 35),
    "OY": (170, 40), "UH": (80,  20), "UW": (130, 30),
    # ---- stops ----
    "P":  (85,  15), "T":  (80,  15), "K":  (90,  20),
    "B":  (90,  15), "D":  (85,  15), "G":  (95,  20),
    # ---- fricatives ----
    "F":  (100, 20), "V":  (80,  20), "TH": (110, 25),
    "DH": (70,  20), "S":  (120, 25), "Z":  (100, 25),
    "SH": (130, 25), "ZH": (110, 25),
    # ---- affricates ----
    "CH": (130, 25), "JH": (120, 25),
    # ---- nasals ----
    "M":  (90,  20), "N":  (80,  20), "NG": (90,  25),
    # ---- liquids / glides ----
    "L":  (90,  20), "R":  (90,  20), "W":  (80,  20),
    "Y":  (70,  20),
    # ---- glottal ----
    "HH": (80,  20),
}

# Deleted phonemes already have a timing explanation — skip them here
deleted_keys_t6 = {(e["word_index"], e["phoneme"]) for e in errors if e["type"] == "deletion"}

timing_errors_found = 0

for i, obs in enumerate(observed):
    word_label = obs["word"]
    phones     = obs["phones"]
    n_phones   = len(phones)

    for j, ph in enumerate(phones):
        if (i, ph["label"]) in deleted_keys_t6:
            continue

        # Strip stress digit to look up the base phoneme in the reference table
        base_label   = ph["label"].rstrip("012")
        stress_digit = ph["label"][-1] if ph["label"][-1].isdigit() else "0"
        is_primary_stressed = (stress_digit == "1")

        if base_label not in PHONEME_DURATION_REF:
            continue  # unknown phoneme — skip rather than guess

        median_ms, mad_ms = PHONEME_DURATION_REF[base_label]
        duration_ms = ph["duration_ms"]
        z = (duration_ms - median_ms) / mad_ms
        abs_z = abs(z)

        if abs_z <= 2.0:
            continue  # within acceptable range

        if j == 0:
            position = "initial"
        elif j == n_phones - 1:
            position = "final"
        else:
            position = "medial"

        # Severity and base penalty from |z| magnitude
        if abs_z > 3.0:
            severity     = "moderate"
            # Scale 5→8 as |z| grows beyond 3, capped at 8
            base_penalty = round(5 + min((abs_z - 3.0) * 1.5, 3.0))
        else:
            # warning band: 2 < |z| ≤ 3
            severity     = "minor"
            base_penalty = round(2 + (abs_z - 2.0) * 2)

        # Primary-stressed vowels: timing error matters more (×1.5)
        stress_multiplier = 1.5 if (is_primary_stressed and base_label in PHONEME_DURATION_REF
                                    and base_label[0] in "AEIOU") else 1.0
        effective_penalty = round(base_penalty * stress_multiplier)

        direction = "short" if z < 0 else "long"
        if direction == "short":
            feedback = (f"/{ph['label']}/ in '{word_label}' was too short "
                        f"({duration_ms:.0f}ms; typical ~{median_ms}ms). "
                        f"Hold the sound a little longer.")
        else:
            feedback = (f"/{ph['label']}/ in '{word_label}' was held too long "
                        f"({duration_ms:.0f}ms; typical ~{median_ms}ms). "
                        f"Move on more quickly.")

        errors.append({
            "word":        word_label,
            "word_index":  i,
            "phoneme":     ph["label"],
            "position":    position,
            "timestamp":   [round(ph["start"], 3), round(ph["end"], 3)],
            "type":        "timing",
            "subtype":     direction,
            "severity":    severity,
            "duration_ms": duration_ms,
            "median_ms":   median_ms,
            "z_score":     round(z, 2),
            "evidence":    f"z={z:.2f} (duration={duration_ms}ms, median={median_ms}ms, MAD={mad_ms}ms)",
            "penalty":     effective_penalty,
            "feedback":    feedback,
        })
        timing_errors_found += 1

print(f"\nTiming anomaly detection: {timing_errors_found} issue(s) found.")
for e in [x for x in errors if x["type"] == "timing"]:
    print(f"  [{e['severity'].upper():8s}] {e['word']:<15s} "
          f"/{e['phoneme']:5s} ({e['position']:7s}) "
          f"{e['duration_ms']:6.1f}ms  z={e['z_score']:+.2f}  "
          f"({e['subtype']:5s})  penalty={e['penalty']}")

# ---------------------------------------------------------------------------
# Step 7: Error scoring and JSON report
# Aggregates all detected errors into per-word scores and an utterance score,
# then writes the full structured report to JSON.
#
# Word score      = max(0, 100 - sum of penalties for that word's phonemes)
# Utterance score = weighted average of word scores, weight = word duration
#                   (longer words contribute more to the overall score)
# ---------------------------------------------------------------------------

# Group errors by word index so we can sum penalties per word
errors_by_word = defaultdict(list)
for e in errors:
    errors_by_word[e["word_index"]].append(e)

# Build per-word score records
word_scores = []
for i, obs in enumerate(observed):
    word_errors   = errors_by_word[i]
    total_penalty = sum(e["penalty"] for e in word_errors)
    score         = max(0, 100 - total_penalty)
    duration_s    = obs["end"] - obs["start"]

    word_scores.append({
        "word":          obs["word"],
        "word_index":    i,
        "timestamp":     [round(obs["start"], 3), round(obs["end"], 3)],
        "duration_s":    round(duration_s, 3),
        "score":         score,
        "total_penalty": total_penalty,
        "error_count":   len(word_errors),
        "errors":        word_errors,
    })

# Utterance score: duration-weighted mean of word scores
total_weight = sum(ws["duration_s"] for ws in word_scores)
utterance_score = (
    round(sum(ws["score"] * ws["duration_s"] for ws in word_scores) / total_weight)
    if total_weight > 0 else 0
)

# Summary counts
n_deletions  = sum(1 for e in errors if e["type"] == "deletion")
n_voicing    = sum(1 for e in errors if e.get("subtype") == "voicing")
n_fricative  = sum(1 for e in errors if e.get("subtype") == "fricative_quality")
n_timing     = sum(1 for e in errors if e["type"] == "timing")
n_major      = sum(1 for e in errors if e["severity"] == "major")
n_moderate   = sum(1 for e in errors if e["severity"] == "moderate")
n_minor      = sum(1 for e in errors if e["severity"] == "minor")

report = {
    "utterance_score": utterance_score,
    "total_errors":    len(errors),
    "summary": {
        "deletions":          n_deletions,
        "voicing_errors":     n_voicing,
        "fricative_errors":   n_fricative,
        "timing_anomalies":   n_timing,
        "by_severity": {
            "major":    n_major,
            "moderate": n_moderate,
            "minor":    n_minor,
        },
    },
    "word_scores": word_scores,
}

report_path = "aligned_output/pronunciation_report.json"
with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

# Print human-readable summary
print(f"\n{'=' * 60}")
print(f"PRONUNCIATION REPORT")
print(f"{'=' * 60}")
print(f"Utterance score : {utterance_score}/100")
print(f"Total issues    : {len(errors)}  "
      f"(deletions={n_deletions}, voicing={n_voicing}, "
      f"fricative={n_fricative}, timing={n_timing})")
print(f"By severity     : major={n_major}, moderate={n_moderate}, minor={n_minor}")

print(f"\nPer-word scores:")
for ws in word_scores:
    filled = ws["score"] // 10
    bar    = "#" * filled + "-" * (10 - filled)
    flag   = "  " if ws["score"] >= 80 else ("! " if ws["score"] >= 60 else "!!")
    print(f"  {flag} {ws['word']:<15s} [{bar}] {ws['score']:3d}/100  "
          f"({ws['error_count']} issue(s))")

if errors:
    top5 = sorted(errors, key=lambda e: e["penalty"], reverse=True)[:5]
    print(f"\nTop issues (by penalty):")
    for e in top5:
        print(f"  [{e['severity'].upper():8s}] {e['feedback']}")

print(f"\nFull report written to: {report_path}")
