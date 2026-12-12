"""
Urdu speaker dataset pipeline (single script) — DSP-hybrid edition (fixed)

Stage 1  PROCESS : normalize -> Demucs vocals -> diarize -> Whisper -> per-word chunk
                   -> per-label pitch -> hybrid registry match -> export
Stage 2  CLEANUP : quarantine silent clips, merge duplicate speaker folders
                   (pitch-vetoed), move/flag clips that don't match their folder

Usage (run from the folder containing your batch* folders):
    python dataset_pipeline.py                 # process new files, then clean up
    python dataset_pipeline.py --dry-run       # cleanup only prints its plan
    python dataset_pipeline.py --no-cleanup    # processing only
    python dataset_pipeline.py --cleanup-only  # skip processing, just clean existing output
    python dataset_pipeline.py --reset         # wipe old outputs/logs (asks confirmation)
"""
import os
import re
import sys
import csv
import json
import time
import gc
import shutil
import argparse
import threading
import subprocess
import warnings
import numpy as np
import torch
import torchaudio
import whisperx
import pydub
import librosa
from pathlib import Path
from collections import defaultdict, Counter
from num2words import num2words

warnings.filterwarnings("ignore")
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "120"

# ==========================================
# EMBED YOUR HUGGING FACE TOKEN HERE
# ==========================================
HF_TOKEN = os.environ.get("HF_TOKEN") or "enter key here"

# ---------------- general settings ----------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 1
MODEL_NAME = "small"  # Whisper model size
MASTER_CSV = "master_dataset.csv"
BACKUP_CSV = "master_dataset.backup.csv"
PROCESSED_LOG = "processed_log.txt"
SPEAKER_REGISTRY_PATH = "speaker_registry.json"
EMBED_CACHE = "clip_embeddings.npz"
TEMP_NORM_DIR = "temp_norm"
TEMP_VOCAL_DIR = "temp_vocals"
QUARANTINE = Path("_quarantine")
PYANNOTE_MODEL = "pyannote/speaker-diarization-community-1"
EMBED_MODEL = "pyannote/wespeaker-voxceleb-resnet34-LM"

# ---------------- tuning knobs ----------------
SPEAKER_MATCH_THRESHOLD = 0.6
SILENCE_DBFS = -50.0
MERGE_THRESHOLD = 0.70
OUTLIER_THRESHOLD = 0.40
REASSIGN_THRESHOLD = 0.60
MIN_CLIPS_FOR_OUTLIERS = 5

# ---- chunking knobs ----
MIN_CLIP_SEC = 1.5         # shorter clips are rejected
MAX_CLIP_SEC = 8.0         # group length cap
MIN_WORDS = 2              # clips with fewer words are rejected
MAX_GAP_SEC = 1.0          # silence gap inside a clip that forces a new clip
SPEAKER_FALLBACK_TOL = 0.5 # word outside any diarization seg -> nearest seg within this (s)
OVERLAP_TOL = 0.1          # seconds of overlap that marks a word as overlapped

# ---- DSP tuning ----
PITCH_MIN_HZ = 60.0        # speech floor  (avoid octave errors below this)
PITCH_MAX_HZ = 500.0       # speech ceiling
MIN_VOICED_FRAMES = 20     # need >= this many voiced frames for a reliable median
MALE_MAX_HZ = 150.0        # median below this  -> clearly male
FEMALE_MIN_HZ = 190.0      # median above this  -> clearly female
PITCH_MAX_SECONDS = 30.0   # cap audio used per label for pitch extraction


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


# =====================================================================
#  DSP: pitch extraction + gender classification
# =====================================================================
def extract_pitch(y, sr):
    """Return median F0 (Hz) over voiced frames, or 0.0 if unreliable."""
    if y is None or len(y) < sr * 0.1:
        return 0.0
    try:
        f0, _, _ = librosa.pyin(
            y.astype(np.float32), sr=sr,
            fmin=PITCH_MIN_HZ, fmax=PITCH_MAX_HZ,
            frame_length=1024, hop_length=256,
        )
    except Exception:
        return 0.0
    valid = f0[~np.isnan(f0)]
    if len(valid) < MIN_VOICED_FRAMES:
        return 0.0
    return float(np.median(valid))


def gender_of(pitch):
    if pitch is None or pitch <= 0:
        return "unknown"
    if pitch < MALE_MAX_HZ:
        return "male"
    if pitch > FEMALE_MIN_HZ:
        return "female"
    return "ambiguous"


def gender_mismatch(p1, p2):
    """True only when one side is clearly male and the other clearly female."""
    g1, g2 = gender_of(p1), gender_of(p2)
    if "unknown" in (g1, g2) or "ambiguous" in (g1, g2):
        return False
    return g1 != g2


def pitch_for_label(audio, d_segments, label, max_seconds=PITCH_MAX_SECONDS,
                    min_segment_ms=300):
    """Median F0 across this label's diarization segments in one file."""
    total_s = 0.0
    pitches = []
    for seg in d_segments:
        if seg["speaker"] != label:
            continue
        if total_s >= max_seconds:
            break
        start_ms, end_ms = int(seg["start"] * 1000), int(seg["end"] * 1000)
        if end_ms - start_ms < min_segment_ms:
            continue
        chunk = audio[start_ms:end_ms]
        if len(chunk) < min_segment_ms:
            continue
        try:
            if chunk.dBFS < SILENCE_DBFS:
                continue
        except Exception:
            continue
        y = np.array(chunk.get_array_of_samples(), dtype=np.float32) / 32768.0
        if chunk.channels == 2:
            y = y.reshape((-1, 2)).mean(axis=1)
        p = extract_pitch(y, chunk.frame_rate)
        if p > 0:
            pitches.append(p)
        total_s += len(chunk) / 1000.0
    return float(np.median(pitches)) if pitches else 0.0


# =====================================================================
#  Speaker registry — DSP-aware
# =====================================================================
class SpeakerRegistry:
    def __init__(self, path=SPEAKER_REGISTRY_PATH, threshold=SPEAKER_MATCH_THRESHOLD):
        self.path = path
        self.threshold = threshold
        self.centroids = {}
        self.pitches = {}
        self.counts = {}
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.centroids = {k: np.array(v, dtype=np.float64) for k, v in data["c"].items()}
            self.pitches = data.get("p", {})
            self.counts = data["n"]
            print(f"Loaded speaker registry with {len(self.centroids)} known speakers.")

    def _new_id(self):
        nums = [int(k.split("_")[1]) for k in self.centroids if k.startswith("Speaker_")]
        return f"Speaker_{max(nums + [0]) + 1:03d}"

    def match(self, emb, pitch, exclude=None):
        """Called once per file-label. Pitch only ever *vetoes* a match.
        `exclude` = registry IDs already taken by another label in the same file
        (two different people in one file must never share an ID)."""
        exclude = exclude or set()
        emb = unit(np.asarray(emb, dtype=np.float64))
        best_id, best_sim = None, -1.0
        for sid, c in self.centroids.items():
            if sid in exclude:
                continue
            sim = float(np.dot(emb, unit(c)))
            if sim > best_sim:
                best_id, best_sim = sid, sim

        vetoed = False
        if best_id is not None and best_sim >= self.threshold:
            known = self.pitches.get(best_id, 0.0)
            if gender_mismatch(pitch, known):
                print(f"    ⚠️ DSP veto: emb sim {best_sim:.2f} → {best_id}, "
                      f"but pitch {pitch:.0f}Hz vs {known:.0f}Hz")
                vetoed = True

        if not vetoed and best_id is not None and best_sim >= self.threshold:
            n = self.counts[best_id]
            self.centroids[best_id] = (self.centroids[best_id] * n + emb) / (n + 1)
            known = self.pitches.get(best_id, 0.0)
            if pitch > 0 and known > 0:
                self.pitches[best_id] = (known * n + pitch) / (n + 1)
            elif pitch > 0:
                self.pitches[best_id] = pitch
            self.counts[best_id] = n + 1
            return best_id

        new_id = self._new_id()
        self.centroids[new_id] = emb
        self.pitches[new_id] = pitch if pitch > 0 else 0.0
        self.counts[new_id] = 1
        return new_id

    def save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({
                "c": {k: v.tolist() for k, v in self.centroids.items()},
                "p": self.pitches,
                "n": self.counts,
            }, f)


# =====================================================================
#  Helpers
# =====================================================================
class LiveTimer:
    def __init__(self, message, total_steps=1, current_step=1):
        self.message = message
        self.start_time = time.time()
        self.stop_event = threading.Event()
        self.total_steps = total_steps
        self.current_step = current_step
        self.thread = threading.Thread(target=self._update, daemon=True)

    def _update(self):
        while not self.stop_event.is_set():
            elapsed = time.time() - self.start_time
            if self.current_step > 1 and self.total_steps > 1:
                avg = elapsed / self.current_step
                eta = avg * (self.total_steps - self.current_step)
                sys.stdout.write(f"\r{self.message} [Elapsed: {elapsed:.1f}s | ETA: {eta:.1f}s]")
            else:
                sys.stdout.write(f"\r{self.message} [Elapsed: {elapsed:.1f}s]")
            sys.stdout.flush()
            time.sleep(0.5)
        elapsed = time.time() - self.start_time
        sys.stdout.write(f"\r{self.message} [Done in {elapsed:.2f}s]   \n")
        sys.stdout.flush()

    def __enter__(self):
        print("")
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop_event.set()
        self.thread.join()


def flush_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    time.sleep(0.5)


def normalize_audio(input_file, unique_name):
    output_file = os.path.join(TEMP_NORM_DIR, f"norm_{unique_name}.wav")
    cmd = [
        "ffmpeg", "-y", "-i", str(input_file),
        "-af", "acompressor=threshold=-20dB:ratio=4:attack=5:release=50,loudnorm=I=-16:TP=-1.5:LRA=11",
        "-ar", "16000", "-ac", "1", output_file,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    return output_file


def isolate_vocals(norm_path):
    cmd = ["demucs", "-d", DEVICE, "--two-stems", "vocals",
           "-n", "htdemucs", "-j", "1", "-o", TEMP_VOCAL_DIR, str(norm_path)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    base_name = Path(norm_path).stem
    return os.path.join(TEMP_VOCAL_DIR, "htdemucs", base_name, "vocals.wav")


def clean_and_translate_text(text):
    text = re.sub(r'\[.*?\]|\(.*?\)|\*.*?\*', '', text)

    def replace_num(match):
        try:
            return num2words(int(match.group()), lang='ur')
        except Exception:
            return str(match.group())

    text = re.sub(r'\d+', replace_num, text)
    text = re.sub(r'[a-zA-Z]', '', text)
    words = text.split()
    cleaned_words = []
    for i, word in enumerate(words):
        if i >= 2 and word == words[i - 1] and word == words[i - 2]:
            continue
        cleaned_words.append(word)
    return re.sub(r'\s+', ' ', " ".join(cleaned_words)).strip()


# =====================================================================
#  Stage 1: processing
# =====================================================================
def run_diarization(audio_path):
    """Returns (exclusive_segs, label_to_emb, overlap_intervals)."""
    with LiveTimer("  [3/6] Pyannote Diarization (GPU)..."):
        import logging
        logging.getLogger("pyannote").setLevel(logging.ERROR)
        from pyannote.audio import Pipeline

        try:
            pipeline = Pipeline.from_pretrained(PYANNOTE_MODEL, token=HF_TOKEN)
        except TypeError:
            pipeline = Pipeline.from_pretrained(PYANNOTE_MODEL, use_auth_token=HF_TOKEN)

        if pipeline is None:
            raise RuntimeError("❌ Pipeline could not be loaded. Check token and model access.")
        if torch.cuda.is_available():
            pipeline.to(torch.device("cuda"))

        try:
            waveform, sample_rate = torchaudio.load(str(audio_path))
            output = pipeline({"waveform": waveform, "sample_rate": sample_rate})
        except Exception as e:
            if "torchcodec" in str(e):
                raise RuntimeError("❌ Audio decoding failed. Run: pip install torchcodec==0.7.0")
            raise

        exclusive = getattr(output, "exclusive_speaker_diarization", None)
        regular = getattr(output, "speaker_diarization", output)
        diarization = exclusive if exclusive is not None else regular

        d_segs = [{"start": t.start, "end": t.end, "speaker": s}
                  for t, _, s in diarization.itertracks(yield_label=True)]

        # Overlaps from the *non-exclusive* output (exclusive has none).
        # Sweep over start-sorted segments so NON-adjacent overlaps are caught too.
        reg_segs = sorted(
            ({"start": t.start, "end": t.end, "speaker": s}
             for t, _, s in regular.itertracks(yield_label=True)),
            key=lambda x: x["start"],
        )
        overlap_intervals = []
        for i, a in enumerate(reg_segs):
            for b in reg_segs[i + 1:]:
                if b["start"] >= a["end"]:
                    break
                if a["speaker"] != b["speaker"]:
                    overlap_intervals.append((b["start"], min(a["end"], b["end"])))

        label_to_emb = {}
        embs = getattr(output, "speaker_embeddings", None)
        if embs is not None:
            embs = np.asarray(embs)
            for i, lab in enumerate(regular.labels()):
                if i < len(embs) and not np.isnan(embs[i]).any() and np.linalg.norm(embs[i]) > 0:
                    label_to_emb[lab] = embs[i]

        del pipeline
        flush_vram()

    return d_segs, label_to_emb, overlap_intervals


def transcribe_audio(audio_path):
    with LiveTimer("  [4/6] Whisper Transcription (GPU)..."):
        model = whisperx.load_model(
            MODEL_NAME, DEVICE,
            compute_type="float16" if DEVICE == "cuda" else "int8",
            language="ur",
        )
        audio = whisperx.load_audio(audio_path)
        result = model.transcribe(audio, batch_size=BATCH_SIZE, language="ur")

        model_a, metadata = whisperx.load_align_model(language_code="ur", device=DEVICE)
        result = whisperx.align(result["segments"], model_a, metadata, audio,
                                DEVICE, return_char_alignments=False)

        del model, model_a
        flush_vram()
    return result["segments"]


def save_clip(audio, start, end, text, speaker_id, e_batch_dir, master_csv_file,
              clip_id, source_name):
    """Returns None on success, otherwise a short string with the rejection reason."""
    if (end - start) < MIN_CLIP_SEC:
        return "too_short"
    if len(text.split()) < MIN_WORDS:
        return "too_few_words"
    segment = audio[int(start * 1000):int(end * 1000)]
    if len(segment) == 0:
        return "empty_audio"
    try:
        if segment.dBFS < SILENCE_DBFS:
            return "silent"
    except Exception:
        return "silent"

    clip_name = f"{source_name}_{clip_id:04d}.wav"
    clip_dir = os.path.join(e_batch_dir, speaker_id)
    os.makedirs(clip_dir, exist_ok=True)

    segment.export(os.path.join(clip_dir, clip_name), format="wav")
    master_csv_file.writerow([f"{Path(e_batch_dir).name}/{speaker_id}/{clip_name}",
                              text, speaker_id])
    return None


def _fill_word_times(words, seg_start, seg_end):
    """Words WhisperX couldn't align (numbers etc.) have no start/end -> interpolate."""
    out = [{"word": wd.get("word", ""), "start": wd.get("start"), "end": wd.get("end")}
           for wd in words]
    for i, w in enumerate(out):
        if w["start"] is None:
            w["start"] = out[i - 1]["end"] if i > 0 and out[i - 1]["end"] is not None else seg_start
        if w["end"] is None:
            nxt = next((x["start"] for x in out[i + 1:] if x["start"] is not None), seg_end)
            w["end"] = max(nxt, w["start"])
    return out


def _assign_word_speakers(whisper_segments, d_segments, overlap_intervals):
    """Flatten Whisper into word-level items and give each a speaker + overlap flag."""
    items = []
    for w_seg in whisper_segments:
        w_start = w_seg["start"] if isinstance(w_seg, dict) else w_seg.start
        w_end = w_seg["end"] if isinstance(w_seg, dict) else w_seg.end
        raw_text = w_seg.get("text", "") if isinstance(w_seg, dict) else getattr(w_seg, "text", "")
        words = w_seg.get("words", []) if isinstance(w_seg, dict) else getattr(w_seg, "words", [])

        if not words:
            items.append({"start": w_start, "end": w_end, "text": raw_text,
                          "is_word": False})
        else:
            for wd in _fill_word_times(words, w_start, w_end):
                items.append({
                    "start": wd["start"],
                    "end": wd["end"],
                    "text": wd["word"],
                    "is_word": True,
                })

    for it in items:
        best_spk, best_ov = None, 0.0
        for d_seg in d_segments:
            ov = max(0.0, min(it["end"], d_seg["end"]) - max(it["start"], d_seg["start"]))
            if ov > best_ov:
                best_ov, best_spk = ov, d_seg["speaker"]

        # fallback: word just outside any diarization segment -> nearest one
        if best_spk is None and d_segments:
            mid = (it["start"] + it["end"]) / 2
            best_dist = SPEAKER_FALLBACK_TOL
            for d_seg in d_segments:
                if d_seg["start"] <= mid <= d_seg["end"]:
                    dist = 0.0
                else:
                    dist = min(abs(mid - d_seg["start"]), abs(mid - d_seg["end"]))
                if dist <= best_dist:
                    best_dist, best_spk = dist, d_seg["speaker"]

        it["speaker"] = best_spk
        it["overlapped"] = any(
            max(0.0, min(it["end"], o_end) - max(it["start"], o_start)) > OVERLAP_TOL
            for o_start, o_end in overlap_intervals
        )
    return items


def process_and_export(whisper_segments, diarize_segments, overlap_intervals,
                       speaker_map, audio, e_batch_dir, master_csv_file,
                       source_name, total_steps=100, current_step=1):
    """Returns a Counter of what happened (saved + every rejection reason)."""
    stats = Counter()
    with LiveTimer("  [5/6] Per-word chunking & export...", total_steps, current_step):
        items = _assign_word_speakers(whisper_segments, diarize_segments, overlap_intervals)
        stats["words_total"] = len(items)

        # Group consecutive non-overlapped items with the same speaker, <= MAX_CLIP_SEC.
        # NOTE: words are joined WITH A SPACE (WhisperX words carry no spaces).
        groups = []
        current = None

        def new_group(it):
            return {"start": it["start"], "end": it["end"],
                    "text": it["text"].strip(), "speaker": it["speaker"]}

        for it in items:
            if it["speaker"] is None:
                stats["words_no_speaker"] += 1
                if current is not None:
                    groups.append(current)
                    current = None
                continue
            if it["overlapped"]:
                stats["words_overlapped"] += 1
                if current is not None:
                    groups.append(current)
                    current = None
                continue
            if current is None:
                current = new_group(it)
            elif (current["speaker"] == it["speaker"]
                  and (it["end"] - current["start"]) <= MAX_CLIP_SEC
                  and (it["start"] - current["end"]) <= MAX_GAP_SEC):
                current["end"] = it["end"]
                current["text"] = (current["text"] + " " + it["text"].strip()).strip()
            else:
                groups.append(current)
                current = new_group(it)
        if current is not None:
            groups.append(current)
        stats["groups"] = len(groups)

        counter = 1
        for group in groups:
            text = clean_and_translate_text(group["text"])
            if not text:
                stats["rej_empty_text"] += 1
                continue
            speaker_id = speaker_map.get(group["speaker"],
                                         f"Unmatched_{source_name}_{group['speaker']}")
            reason = save_clip(audio, group["start"], group["end"], text, speaker_id,
                               e_batch_dir, master_csv_file, counter, source_name)
            if reason is None:
                stats["saved"] += 1
                counter += 1
            else:
                stats[f"rej_{reason}"] += 1
    return stats


def print_stats(stats):
    print(f"    words: {stats['words_total']} | dropped (overlap): {stats['words_overlapped']} "
          f"| dropped (no speaker): {stats['words_no_speaker']}")
    rej = {k[4:]: v for k, v in stats.items() if k.startswith("rej_")}
    print(f"    groups: {stats['groups']} | saved: {stats['saved']} | rejected: {rej if rej else 0}")


def run_processing():
    os.makedirs(TEMP_NORM_DIR, exist_ok=True)
    os.makedirs(TEMP_VOCAL_DIR, exist_ok=True)
    current_dir = Path(".")

    batch_dirs = sorted(
        d for d in current_dir.iterdir()
        if d.is_dir() and d.name.startswith("batch") and not d.name.startswith("e_batch")
    )
    all_wavs = []
    for b_dir in batch_dirs:
        all_wavs.extend([f for f in b_dir.glob("*.wav") if not f.name.startswith("norm_")])
    total_files = len(all_wavs)

    processed_files = set()
    if os.path.exists(PROCESSED_LOG):
        with open(PROCESSED_LOG, 'r', encoding='utf-8') as f:
            processed_files = set(line.strip() for line in f)
        print(f"Resuming! Found {len(processed_files)} already processed files.")

    registry = SpeakerRegistry()
    Path(MASTER_CSV).touch(exist_ok=True)
    zero_output_files = []

    with open(MASTER_CSV, 'a', encoding='utf-8', newline='') as f, \
            open(PROCESSED_LOG, 'a', encoding='utf-8') as log_f:
        writer = csv.writer(f, delimiter='|')
        if os.path.getsize(MASTER_CSV) == 0:
            writer.writerow(["Audio_File", "Transcription", "Speaker_ID"])

        file_counter = 0
        for b_dir in batch_dirs:
            e_batch_dir = current_dir / f"e_{b_dir.name}"
            for audio_file in sorted(b_dir.glob("*.wav")):
                log_key = f"{b_dir.name}/{audio_file.name}"
                if audio_file.name.startswith("norm_") or log_key in processed_files:
                    continue

                file_counter += 1
                print(f"\nProcessing File: {log_key} ({file_counter}/{total_files})")
                source_name = f"{b_dir.name}_{audio_file.stem}"
                norm_path = vocal_path = None

                try:
                    with LiveTimer("  [1/6] Normalizing Audio (FFmpeg)..."):
                        norm_path = normalize_audio(audio_file, source_name)
                    with LiveTimer("  [2/6] Isolating Vocals (Demucs)..."):
                        vocal_path = isolate_vocals(norm_path)

                    d_segments, label_to_emb, overlap_intervals = run_diarization(vocal_path)
                    w_segments = transcribe_audio(vocal_path)
                    print(f"    diarization segs: {len(d_segments)} | "
                          f"whisper segs: {len(w_segments)} | "
                          f"overlap intervals: {len(overlap_intervals)}")

                    # Load audio once — reused for pitch and chunking
                    full_audio = (pydub.AudioSegment.from_wav(vocal_path)
                                  .set_frame_rate(16000).set_channels(1))

                    # ---- per-label pitch + registry match (once per label) ----
                    speaker_map = {}
                    used_ids = set()
                    for label, emb in label_to_emb.items():
                        label_pitch = pitch_for_label(full_audio, d_segments, label)
                        sid = registry.match(emb, label_pitch, exclude=used_ids)
                        used_ids.add(sid)
                        speaker_map[label] = sid
                        print(f"    {label} → {sid}  (pitch {label_pitch:.0f}Hz, "
                              f"{gender_of(label_pitch)})")

                    # labels seen but no embedding → per-file fallback
                    all_labels = {s["speaker"] for s in d_segments}
                    for label in all_labels:
                        if label not in speaker_map:
                            speaker_map[label] = f"Unmatched_{source_name}_{label}"
                            print(f"    {label} → {speaker_map[label]}  (no embedding)")

                    stats = process_and_export(
                        w_segments, d_segments, overlap_intervals, speaker_map,
                        full_audio, e_batch_dir, writer,
                        source_name, total_steps=total_files, current_step=file_counter,
                    )
                    print_stats(stats)

                    if stats["saved"] == 0:
                        # Don't mark as processed; don't keep registry changes from this file.
                        print(f"  ⚠️ 0 clips exported from {log_key} — NOT marked as processed. "
                              f"Check the stats above.")
                        zero_output_files.append(log_key)
                        registry = SpeakerRegistry()   # reload from disk, discard this file's updates
                    else:
                        f.flush()
                        registry.save()
                        log_f.write(f"{log_key}\n")
                        log_f.flush()
                        print(f"  ✅ Successfully processed {log_key}")

                    if norm_path and os.path.exists(norm_path):
                        os.remove(norm_path)
                    if vocal_path and os.path.exists(vocal_path):
                        vocal_dir = os.path.dirname(vocal_path)
                        os.remove(vocal_path)
                        if os.path.exists(vocal_dir):
                            shutil.rmtree(vocal_dir)

                except Exception as e:
                    print(f"\n❌ CRITICAL ERROR on {log_key}: {e}")
                    print("🛑 Stopping to prevent corrupted data.")
                    if norm_path and os.path.exists(norm_path):
                        os.remove(norm_path)
                    if vocal_path and os.path.exists(vocal_path):
                        os.remove(vocal_path)
                    flush_vram()
                    sys.exit(1)

    if zero_output_files:
        print(f"\n⚠️ {len(zero_output_files)} file(s) produced 0 clips:")
        for k in zero_output_files:
            print(f"   - {k}")
    print("\n✅ Processing stage complete.")


# =====================================================================
#  Stage 2: cleanup (silence, duplicate folders, stray clips) + DSP veto
# =====================================================================
def load_rows():
    with open(MASTER_CSV, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="|")
        header = next(reader)
        rows = [r for r in reader if len(r) == 3]
    return header, rows


def load_embedder():
    from pyannote.audio import Model, Inference
    try:
        model = Model.from_pretrained(EMBED_MODEL, token=HF_TOKEN)
    except TypeError:
        model = Model.from_pretrained(EMBED_MODEL, use_auth_token=HF_TOKEN)
    if model is None:
        raise RuntimeError("Could not load embedding model. Check token / access.")
    inf = Inference(model, window="whole")
    inf.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    return inf


def load_cache():
    cache = {"embs": {}, "pitches": {}}
    if not os.path.exists(EMBED_CACHE):
        return cache
    data = np.load(EMBED_CACHE, allow_pickle=False)
    if "names" in data.files and "embs" in data.files:
        for p, e in zip(data["names"], data["embs"]):
            cache["embs"][str(p)] = e
    if "pitch_names" in data.files and "pitch_values" in data.files:
        for p, pt in zip(data["pitch_names"], data["pitch_values"]):
            cache["pitches"][str(p)] = float(pt)
    return cache


def save_cache(cache):
    kwargs = {}
    if cache["embs"]:
        kwargs["names"] = np.array(list(cache["embs"].keys()))
        kwargs["embs"] = np.stack(list(cache["embs"].values()))
    if cache["pitches"]:
        kwargs["pitch_names"] = np.array(list(cache["pitches"].keys()))
        kwargs["pitch_values"] = np.array(list(cache["pitches"].values()))
    if kwargs:
        np.savez(EMBED_CACHE, **kwargs)


def analyse_clips(rows):
    cache = load_cache()
    embedder = None
    clips = []
    total = len(rows)

    for i, (rel, text, spk) in enumerate(rows, 1):
        path = Path(rel)
        clip = {"rel": rel, "text": text, "spk": spk, "path": path,
                "name": path.name, "status": "ok", "emb": None,
                "pitch": 0.0, "dur": 0.0}

        if not path.exists():
            clip["status"] = "missing"
            clips.append(clip)
            continue

        wav, sr = torchaudio.load(str(path))
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        clip["dur"] = wav.shape[1] / sr
        dbfs = 20 * np.log10(wav.pow(2).mean().sqrt().item() + 1e-9)

        if dbfs < SILENCE_DBFS:
            clip["status"] = "silent"
            clips.append(clip)
            continue

        # Embedding (cached)
        if clip["name"] in cache["embs"]:
            clip["emb"] = cache["embs"][clip["name"]]
        else:
            if embedder is None:
                embedder = load_embedder()
            emb = np.asarray(embedder({"waveform": wav, "sample_rate": sr}),
                             dtype=np.float64).reshape(-1)
            if np.isnan(emb).any():
                clip["status"] = "bad_embedding"
                clips.append(clip)
                continue
            clip["emb"] = unit(emb)
            cache["embs"][clip["name"]] = clip["emb"]

        # Pitch (cached)
        if clip["name"] in cache["pitches"]:
            clip["pitch"] = cache["pitches"][clip["name"]]
        else:
            y = wav.squeeze(0).float().numpy()
            p = extract_pitch(y, sr)
            clip["pitch"] = p
            cache["pitches"][clip["name"]] = p

        clips.append(clip)
        if i % 50 == 0 or i == total:
            print(f"  analysed {i}/{total} clips", end="\r")

    print()
    save_cache(cache)
    return clips


def centroid_of(clip_list):
    return unit(np.mean([c["emb"] for c in clip_list], axis=0))


def folder_pitch(clip_list):
    ps = [c["pitch"] for c in clip_list if c["pitch"] > 0]
    return float(np.median(ps)) if ps else 0.0


def plan_merges(groups):
    cent = {s: centroid_of(cl) for s, cl in groups.items() if cl}
    folder_pitches = {s: folder_pitch(cl) for s, cl in groups.items() if cl}
    sizes = {s: len(groups[s]) for s in cent}
    alias = {}

    while True:
        ids = list(cent)
        best = None
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                sim = float(np.dot(cent[ids[a]], cent[ids[b]]))
                if sim < MERGE_THRESHOLD:
                    continue
                pa, pb = folder_pitches.get(ids[a], 0.0), folder_pitches.get(ids[b], 0.0)
                if gender_mismatch(pa, pb):
                    print(f"  SKIP merge {ids[a]} ↔ {ids[b]}: sim {sim:.2f} "
                          f"but pitch {pa:.0f}Hz vs {pb:.0f}Hz")
                    continue
                if best is None or sim > best[0]:
                    best = (sim, ids[a], ids[b])
        if best is None:
            break

        sim, a, b = best
        keep, drop = (a, b) if sizes[a] >= sizes[b] else (b, a)
        print(f"  MERGE {drop} ({sizes[drop]} clips) -> {keep} ({sizes[keep]} clips)  similarity={sim:.2f}")

        # FIX: take sizes/pitches BEFORE deleting `drop` (old code hit KeyError here)
        nk, nd = sizes[keep], sizes[drop]
        total = nk + nd
        cent[keep] = unit((cent[keep] * nk + cent[drop] * nd) / total)
        pa, pb = folder_pitches.get(keep, 0.0), folder_pitches.get(drop, 0.0)
        if pa > 0 and pb > 0:
            folder_pitches[keep] = (pa * nk + pb * nd) / total
        elif pb > 0:
            folder_pitches[keep] = pb
        sizes[keep] = total
        del cent[drop], sizes[drop]
        folder_pitches.pop(drop, None)

        alias[drop] = keep
        for k, v in list(alias.items()):
            if v == drop:
                alias[k] = keep

    return alias


def run_cleanup(dry_run=False):
    if not os.path.exists(MASTER_CSV):
        print(f"❌ {MASTER_CSV} not found, nothing to clean up.")
        return

    header, rows = load_rows()
    print(f"\n===== CLEANUP: {len(rows)} clips in {MASTER_CSV} =====")
    if not rows:
        print("  CSV has no clips — nothing to clean up.")
        return

    print("\n[1/3] Checking silence, embedding, and pitch...")
    clips = analyse_clips(rows)
    for status in ("silent", "missing", "bad_embedding"):
        print(f"  {status}: {sum(1 for c in clips if c['status'] == status)}")

    usable = [c for c in clips if c["status"] == "ok"]
    for c in usable:
        c["new_spk"] = c["spk"]

    print("\n[2/3] Looking for duplicate speaker folders (DSP-vetoed)...")
    groups = defaultdict(list)
    for c in usable:
        groups[c["spk"]].append(c)
    alias = plan_merges(groups)
    if not alias:
        print("  no duplicates found at this threshold")
    for c in usable:
        c["new_spk"] = alias.get(c["spk"], c["spk"])

    print("\n[3/3] Looking for clips that don't match their folder...")
    groups = defaultdict(list)
    for c in usable:
        groups[c["new_spk"]].append(c)
    cents = {s: centroid_of(cl) for s, cl in groups.items()}

    moved = reviewed = 0
    for spk, cl in groups.items():
        if len(cl) < MIN_CLIPS_FOR_OUTLIERS:
            continue
        for c in cl:
            own_sim = float(np.dot(c["emb"], cents[spk]))
            if own_sim >= OUTLIER_THRESHOLD:
                continue
            best_spk, best_sim = None, -1.0
            for other, cent in cents.items():
                if other == spk:
                    continue
                sim = float(np.dot(c["emb"], cent))
                if sim > best_sim:
                    best_spk, best_sim = other, sim
            if best_spk is not None and best_sim >= REASSIGN_THRESHOLD:
                print(f"  MOVE {c['name']}: {spk} (sim {own_sim:.2f}) -> {best_spk} (sim {best_sim:.2f})")
                c["new_spk"] = best_spk
                moved += 1
            else:
                print(f"  REVIEW {c['name']}: poor match to {spk} (sim {own_sim:.2f})")
                c["status"] = "review"
                reviewed += 1
    print(f"  reassigned: {moved} | sent to review: {reviewed}")

    final = defaultdict(lambda: [0, 0.0])
    for c in usable:
        if c["status"] == "ok":
            final[c["new_spk"]][0] += 1
            final[c["new_spk"]][1] += c["dur"]
    print("\nResulting speakers (clips / minutes):")
    for spk, (n, secs) in sorted(final.items(), key=lambda x: -x[1][1]):
        print(f"  {spk}: {n} clips, {secs / 60:.1f} min")

    if dry_run:
        print("\nDry run only, nothing changed. Run without --dry-run to apply.")
        return

    print("\nApplying changes...")
    if not os.path.exists(BACKUP_CSV):
        shutil.copy(MASTER_CSV, BACKUP_CSV)
        print(f"  backed up original CSV to {BACKUP_CSV}")

    (QUARANTINE / "silent").mkdir(parents=True, exist_ok=True)
    (QUARANTINE / "review").mkdir(parents=True, exist_ok=True)

    new_rows, removed_rows, touched_dirs = [], [], set()

    for c in clips:
        old_path = c["path"]
        if c["status"] == "missing":
            removed_rows.append([c["rel"], c["text"], c["spk"]])
            continue

        if c["status"] in ("silent", "review", "bad_embedding"):
            dest = QUARANTINE / ("silent" if c["status"] == "silent" else "review")
            shutil.move(str(old_path), str(dest / c["name"]))
            touched_dirs.add(old_path.parent)
            removed_rows.append([c["rel"], c["text"], c["spk"]])
            continue

        if c["new_spk"] != c["spk"]:
            new_dir = Path(old_path.parts[0]) / c["new_spk"]
            new_dir.mkdir(parents=True, exist_ok=True)
            new_path = new_dir / c["name"]
            shutil.move(str(old_path), str(new_path))
            touched_dirs.add(old_path.parent)
            new_rows.append([new_path.as_posix(), c["text"], c["new_spk"]])
        else:
            new_rows.append([c["rel"], c["text"], c["spk"]])

    with open(MASTER_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="|")
        w.writerow(header)
        w.writerows(new_rows)

    removed_csv = QUARANTINE / "removed_rows.csv"
    new_file = not removed_csv.exists()
    with open(removed_csv, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="|")
        if new_file:
            w.writerow(header)
        w.writerows(removed_rows)

    for d in touched_dirs:
        if d.exists() and not any(d.iterdir()):
            d.rmdir()

    # Keep registry in sync (embeddings + pitches)
    if alias and os.path.exists(SPEAKER_REGISTRY_PATH):
        with open(SPEAKER_REGISTRY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        cen, cnt = data["c"], data["n"]
        pit = data.get("p", {})
        for drop, keep in alias.items():
            if drop in cen and keep in cen:
                nk, nd = cnt[keep], cnt[drop]
                cen[keep] = ((np.array(cen[keep]) * nk + np.array(cen[drop]) * nd)
                             / (nk + nd)).tolist()
                pk, pd = pit.get(keep, 0.0), pit.get(drop, 0.0)
                if pk > 0 and pd > 0:
                    pit[keep] = (pk * nk + pd * nd) / (nk + nd)
                elif pd > 0:
                    pit[keep] = pd
                cnt[keep] = nk + nd
                del cen[drop], cnt[drop]
                pit.pop(drop, None)
        data["p"] = pit
        with open(SPEAKER_REGISTRY_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f)
        print("  speaker_registry.json updated with merged IDs + pitches")

    print(f"✅ Cleanup done. Kept {len(new_rows)} clips, quarantined {len(removed_rows)}.")
    print(f"   Removed rows logged in {removed_csv}")


# =====================================================================
#  Reset helper (old runs logged files as "processed" with 0 output)
# =====================================================================
def run_reset():
    files = [MASTER_CSV, BACKUP_CSV, PROCESSED_LOG, SPEAKER_REGISTRY_PATH, EMBED_CACHE]
    dirs = [d for d in Path(".").iterdir()
            if d.is_dir() and (d.name.startswith("e_batch") or d.name in
                               (QUARANTINE.name, TEMP_NORM_DIR, TEMP_VOCAL_DIR))]
    targets = [Path(p) for p in files if os.path.exists(p)] + dirs
    if not targets:
        print("Nothing to reset.")
        return
    print("These will be DELETED (your original batch* folders are NOT touched):")
    for t in targets:
        print(f"  - {t}")
    if input("Type 'yes' to continue: ").strip().lower() != "yes":
        print("Cancelled.")
        return
    for t in targets:
        if t.is_dir():
            shutil.rmtree(t, ignore_errors=True)
        else:
            t.unlink()
    print("✅ Reset done.")


# =====================================================================
#  Entry point
# =====================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Urdu speaker dataset pipeline (DSP-hybrid)")
    parser.add_argument("--no-cleanup", action="store_true", help="only run the processing stage")
    parser.add_argument("--cleanup-only", action="store_true", help="skip processing, only run cleanup")
    parser.add_argument("--dry-run", action="store_true", help="cleanup prints its plan but changes nothing")
    parser.add_argument("--reset", action="store_true", help="delete old outputs/logs/registry and exit")
    args = parser.parse_args()

    if args.reset:
        run_reset()
        sys.exit(0)

    if not HF_TOKEN.startswith("hf_"):
        print("❌ ERROR: Set your Hugging Face token (HF_TOKEN env var or in the script).")
        sys.exit(1)

    if not args.cleanup_only:
        run_processing()
        flush_vram()

    if not args.no_cleanup:
        run_cleanup(dry_run=args.dry_run)

    print("\n🎉 ALL DONE!")
