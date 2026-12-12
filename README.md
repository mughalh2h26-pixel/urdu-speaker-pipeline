# urdu-speaker-pipeline
diarization of urdu audio files in order to train urdu speaking avatars or models
# urdu-speaker-pipeline

> Turn a folder of raw Urdu audio into a clean, speaker-labelled TTS dataset — one clip per speaker turn, one folder per speaker, one row per clip.

![status](https://img.shields.io/badge/status-beta-yellow)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![cuda](https://img.shields.io/badge/cuda-recommended-76B900)

---

## What it does

You have hours of Urdu audio (interviews, news, dramas, podcasts) and you want a TTS training dataset:

- **one folder per speaker**
- **clips 1.5–8 s**, each containing a single speaker turn
- **each clip with an Urdu transcription**
- **the same person → the same `Speaker_NNN` ID** across every file you ever process
- **the same transcript in `master_dataset.csv`** ready for training

`dataset_pipeline.py` does all of that in one script, resumably, and then runs a cleanup pass that quarantines silence, merges duplicate speaker folders, and moves clips that don't match their folder.

It was built for Urdu, but the language is one variable (`LANGUAGE = "ur"`) — everything else works on any language WhisperX supports.

---

## Pipeline at a glance

```
  batch_XX/*.wav
       │
       ▼
┌─────────────────────────────────────────────────────────────────┐
│  STAGE 1  PROCESS                                                │
│                                                                   │
│  [1] ffmpeg loudnorm          ── normalize to -16 LUFS mono 16k   │
│  [2] Demucs htdemucs          ── strip music / background         │
│  [3] pyannote community-1     ── speaker diarization + embeddings │
│  [4] WhisperX (small)         ── word-level Urdu transcript       │
│  [5] per-word chunking        ── assign each word a speaker,      │
│       + DSP pitch veto            cut at turn changes & overlaps, │
│       + embedding registry        match to a global Speaker_NNN   │
│  [6] export                   ── e_batch_XX/Speaker_NNN/*.wav     │
│                                    + row in master_dataset.csv    │
└─────────────────────────────────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────────────────────────────┐
│  STAGE 2  CLEANUP                                                │
│                                                                   │
│  · re-extract embedding + median pitch per clip                   │
│  · quarantine silent clips       → _quarantine/silent/            │
│  · merge duplicate folders       (embedding similarity + pitch)   │
│  · move stray clips between folders                                │
│  · quarantine ambiguous clips    → _quarantine/review/            │
│  · keep speaker_registry.json in sync                             │
└─────────────────────────────────────────────────────────────────┘
       │
       ▼
  e_batch_XX/Speaker_001/…wav
  e_batch_XX/Speaker_002/…wav
  master_dataset.csv
```

---

## Why this is different from just "run pyannote then whisperx"

Naïve diarize → transcribe → chunk pipelines fail in specific, painful ways. This one addresses each:

| Problem | What naïve pipelines do | What this pipeline does |
|---|---|---|
| **Same person → different folders across files** | No global identity | Voice-embedding **registry** persisted to disk; matches new files against accumulated centroids |
| **One person → split across folders within one file** | Match runs per clip; pitch noise splits it | Match runs **once per pyannote label**, using the label's **median pitch**, not per-clip |
| **Different genders merged into one folder** | Embedding alone (male/female voices can score > 0.6 similarity) | **Gender veto**: rejects a match when one pitch is < 150 Hz and the other > 190 Hz |
| **One 30 s Whisper segment → one mixed clip** | Chunk per Whisper segment | **Per-word speaker assignment**, cut at every speaker change |
| **Two people talking over each other → mixed clip** | Overlaps never rejected (exclusive diarization has none) | Overlaps computed from `speaker_diarization` (the non-exclusive output) |
| **Silent clips** | Exported as training data | Rejected at export, quarantined at cleanup |
| **Crash mid-run, lost work** | Reprocess from scratch | `processed_log.txt` resume + clips flushed per file |
| **Duplicate speaker folders** | Manual merge later | Automatic merge (similarity + pitch), `speaker_registry.json` updated in place |

---

## Hardware requirements

| Component | Minimum | Recommended |
|---|---|---|
| GPU | 6 GB VRAM (any CUDA) | 12 GB+ (RTX 3060+) |
| RAM | 8 GB | 16 GB |
| Disk | ~5× your audio corpus | for `temp_vocals/` peak |
| CPU | anything (Demucs will use it) | 8 cores+ |
| OS | Linux / WSL2 | Fedora / Ubuntu |

**Runs on CPU** but expect ~10× slower (Diarization + Whisper + Demucs are all heavy).

---

## Installation

### 1. System dependencies

```bash
# Fedora
sudo dnf install ffmpeg git

# Ubuntu / Debian
sudo apt install ffmpeg git
```

### 2. Clone + install Python deps

```bash
git clone https://github.com/<you>/urdu-speaker-pipeline.git
cd urdu-speaker-pipeline

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

If you have a specific CUDA version, install matching torch wheels **first**:

```bash
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 3. Hugging Face token (required)

pyannote's `speaker-diarization-community-1` and `wespeaker-voxceleb-resnet34-LM` are gated models.

1. Create a token at <https://huggingface.co/settings/tokens> (read scope is enough).
2. Accept the licence on each model page:
   - <https://huggingface.co/pyannote/speaker-diarization-community-1>
   - <https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM>
3. Export it (recommended) or paste into the script:

   ```bash
   export HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
   ```

The script refuses to run if the token doesn't start with `hf_`.

---

## Usage

Drop your audio into `batch_01/`, `batch_02/`, … then run:

```bash
python dataset_pipeline.py
```

That's it. Output appears in `e_batch_01/`, `e_batch_02/`, `master_dataset.csv`.

### Flags

| Flag | Effect |
|---|---|
| *(none)* | Run processing on any new files, then cleanup |
| `--no-cleanup` | Only process (useful when the cleanup pass is expensive on large sets) |
| `--cleanup-only` | Skip processing, just clean the existing output |
| `--dry-run` | Cleanup prints its full plan (merges, moves, quarantines) but changes nothing |
| `--reset` | Delete all outputs, logs, registry, caches — **asks for confirmation** |

### Typical workflows

**First pass on a new corpus:**
```bash
python dataset_pipeline.py
```

**Safe re-run to see what cleanup *would* do:**
```bash
python dataset_pipeline.py --cleanup-only --dry-run
```

**Add a batch later, without re-checking everything:**
```bash
python dataset_pipeline.py --no-cleanup     # process new files only
python dataset_pipeline.py --cleanup-only   # clean up
```

**Something went wrong, start over:**
```bash
python dataset_pipeline.py --reset
```

---

## Output layout

```
.
├── batch_01/                     ← your input (never modified)
│   ├── interview_ali.wav
│   └── interview_zed.wav
├── e_batch_01/                   ← generated
│   ├── Speaker_001/
│   │   ├── batch_01_interview_ali_0001.wav
│   │   └── batch_01_interview_ali_0002.wav
│   └── Speaker_002/
│       ├── batch_01_interview_zed_0001.wav
│       └── ...
├── master_dataset.csv            ← one row per clip
├── processed_log.txt             ← resume tracking
├── speaker_registry.json         ← global speaker identities  ⚠️ back this up
├── clip_embeddings.npz           ← embedding + pitch cache
└── _quarantine/                  ← anything rejected
    ├── silent/
    ├── review/
    └── removed_rows.csv
```

### `master_dataset.csv`

```
Audio_File|Transcription|Speaker_ID
e_batch_01/Speaker_001/batch_01_interview_ali_0001.wav|آج ہم بات کریں گے...|Speaker_001
e_batch_01/Speaker_002/batch_01_interview_zed_0001.wav|جی بالکل...|Speaker_002
```

Pipe-delimited so text can contain commas freely. UTF-8, so Urdu is preserved as-is.

---

## How speaker consistency works across files

The **registry** (`speaker_registry.json`) is the memory that makes this useful. Every new file is matched against it:

```json
{
  "c": { "Speaker_001": [0.13, -0.42, ...], "Speaker_002": [...] },
  "p": { "Speaker_001": 118.4,            "Speaker_002": 212.1 },
  "n": { "Speaker_001": 37,               "Speaker_002": 41 }
}
```

- `c` — 256-d voice centroid
- `p` — running median pitch (Hz)
- `n` — clips seen so far

For every **pyannote label** in every file (not every clip):

1. Compute the label's **median F0** across its segments in that file.
2. Find the closest registry centroid by cosine similarity.
3. If sim ≥ 0.6 **and** pitch doesn't veto → **match**, update centroid + pitch.
4. Otherwise → **new** `Speaker_NNN` is created.

**Gender veto:** reject the match only when one side is clearly male (`< 150 Hz`) and the other clearly female (`> 190 Hz`). 30–40 Hz of intra-speaker variation will not fire.

⚠️ **Back this file up.** If you delete it, new files will start over with `Speaker_001` and your folders will be inconsistent until cleanup merges them (imperfectly). Same for `master_dataset.csv` — cleanup rewrites it in place.

---

## Configuration

All knobs are at the top of `dataset_pipeline.py`. The ones you'll actually want to touch:

| Constant | Default | Meaning | When to change |
|---|---|---|---|
| `MODEL_NAME` | `"small"` | Whisper model | Use `"medium"` for higher accuracy at 3× GPU time |
| `SPEAKER_MATCH_THRESHOLD` | `0.6` | Cosine sim needed to reuse a speaker ID | Raise to `0.7` if two similar voices get merged; lower to `0.5` if the same person gets split |
| `MERGE_THRESHOLD` | `0.7` | Folder-vs-folder sim needed to merge | Same tradeoff at cleanup time |
| `SILENCE_DBFS` | `-50.0` | Clips quieter than this are dropped | Raise to `-45` if you get quiet clips; lower to `-55` if you're losing usable audio |
| `MIN_CLIP_SEC` / `MAX_CLIP_SEC` | `1.5 / 8.0` | Clip length bounds | Change to match your TTS model's preferred clip length |
| `MIN_WORDS` | `2` | Reject clips with fewer words | Bump to `3` for stricter training data |
| `MALE_MAX_HZ` / `FEMALE_MIN_HZ` | `150 / 190` | Gender thresholds | Leave unless you have a lot of children's voices (lower both) |
| `OVERLAP_TOL` | `0.1` | Overlap seconds that disqualify a word | Raise to `0.25` if you're losing too much to pyannote's false-positive overlaps |
| `SPEAKER_FALLBACK_TOL` | `0.5` | Nearest-segment fallback for words outside diarization | Rarely touched |

See [`docs/tuning.md`](docs/tuning.md) for the full list and reasoning.

---

## Troubleshooting

### "It processed 3 files but there's no `e_batch` folder"

Most likely your batch folder name doesn't start with `batch`. It must be `batch1`, `batch_01`, etc. (lowercase `batch`). Output folder is `e_<name>` — so `batch1` → `e_batch1`, `batch_01` → `e_batch_01`.

### "`master_dataset.csv` only has a header, but files say ✅"

The script now prints a per-file stats line:

```
    words: 214 | dropped (overlap): 3 | dropped (no speaker): 0
    groups: 41 | saved: 39 | rejected: {'too_short': 2}
```

If `saved: 0` and `rejected` is all `too_few_words`, your transcript is being collapsed by `clean_and_translate_text` — usually because Whisper returned romanised Urdu and the Latin stripper ate it. See [`docs/troubleshooting.md`](docs/troubleshooting.md#empty-text).

### "Two different people got the same `Speaker_NNN`"

1. Run `--cleanup-only --dry-run`. Look at the merge list — if you see `MERGE A ↔ B` for two people you know are different, raise `MERGE_THRESHOLD` to `0.75`.
2. For future files, raise `SPEAKER_MATCH_THRESHOLD` to `0.7`.
3. If they're different genders and it still merged, your pitch extraction on the anchor was unreliable (short/quiet segments). Verify by opening `speaker_registry.json` and checking `p` for those IDs.

### "Same person got split across two `Speaker_NNN` folders"

Lower `SPEAKER_MATCH_THRESHOLD` to `0.55`. Also check: if one folder is `Speaker_001` and the other is `Unmatched_*`, that file's diarization produced a label with no embedding — see the "no embedding" line in the log.

### "Cleanup moved good clips to `_quarantine/review/`"

`OUTLIER_THRESHOLD = 0.40` — a clip needs ≥ 0.4 similarity to its own folder to stay. Short or noisy clips often score below that even from the right speaker. Lower to `0.30` or set `MIN_CLIPS_FOR_OUTLIERS = 10` to only judge outliers in well-populated folders.

### "`torchcodec` error on first diarization call"

```bash
pip install torchcodec==0.7.0
```

Make sure the version matches your torch (`2.8.0` needs `torchcodec==0.7.0`).

### "HF_TOKEN error / model not found"

You didn't accept the licence on both model pages. Open each in a browser, click *Accept*, then re-run.

---

## Known limitations

- **Overlap is discarded, not attributed.** If two people speak simultaneously, both words are dropped. This is safer than mislabelling, but reduces yield on conversational audio.
- **Same-gender voice confusion** can't be fully prevented by DSP. If two males with very similar voices appear in the same batch, they may merge. Back up `speaker_registry.json` and use `--dry-run` before merging.
- **Crash mid-file duplicates clips on resume.** File is only logged after successful completion; partial clips from a crashed run aren't cleaned up automatically. `--reset` fixes it globally.
- **`clean_and_translate_text` is aggressive.** It strips Latin characters and Arabic-script bracketed tags. If your Whisper output is romanised Urdu, clips will be dropped. See `docs/troubleshooting.md#empty-text`.
- **No VAD pre-pass.** Silence within a file is handled by pyannote + `SILENCE_DBFS`, but a file that's 90% silence wastes GPU time. Pre-trimming with `silero-vad` would speed up batch processing significantly — PR welcome.
- **Not tested on code-switched Urdu/English.** The Latin stripper will remove English words, which may be undesirable for some corpora.

---

## Roadmap

- [ ] Language as a CLI flag (`--language hi|ur|pa`)
- [ ] Silero-VAD pre-pass to skip silent regions before Demucs
- [ ] `--stats` flag to print registry summary (`ID → #files, median pitch, gender`)
- [ ] Export in HuggingFace `datasets` format (`metadata.jsonl` instead of CSV)
- [ ] Optional `piper` / `coqui` training-config template
- [ ] Parallel workers for pitch extraction (currently single-threaded)

PRs welcome.

---

## Contributing

```bash
git clone https://github.com/<you>/urdu-speaker-pipeline.git
cd urdu-speaker-pipeline
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Small PRs are easiest to review. For behavioural changes (thresholds, chunking logic), please include:
- a short before/after example on a small audio file
- the stats line (`words / groups / saved / rejected`) for both

---

## License

MIT — see [`LICENSE`](LICENSE).

Uses **pyannote.audio**, **WhisperX**, **Demucs**, and **librosa** — all MIT / permissive but check their licenses if you ship this commercially. Model weights have their own licences:
- `pyannote/speaker-diarization-community-1` — see model card
- `pyannote/wespeaker-voxceleb-resnet34-LM` — see model card
- `openai/whisper-small` — MIT
- `facebook/demucs` — MIT

---

## Credits

Built for mining Urdu TTS data from mixed-source audio. Design inspired by the failure modes of naive diarize-then-transcribe pipelines — every safeguard in the code is a bug someone hit first.
