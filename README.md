# ChameleonVoice

**Real-time voice anonymization / voice conversion — a pure-DSP, low-latency voice changer with a web console.**

ChameleonVoice transforms a live microphone signal (e.g. male → female) entirely with classical signal processing — no neural networks, no model downloads — and routes the result to a virtual sound card so it can feed VoIP apps (Discord, Zoom, WeChat, …), while a dry/wet monitor mix is played locally for self-checking. It also ships an offline mode that applies the same DSP chain to uploaded WAV files.

## Features

- **Real-time conversion** at 48 kHz / mono / 10 ms blocks (480 samples, `float32`)
- **Four-thread audio stack** with fixed-depth queues (4 blocks each) and a *drop-old-keep-new* policy for graceful degradation instead of crashes
- **YIN pitch detection + WSOLA pitch shifting** with octave-guard and median smoothing
- **Cepstral formant shaping** (512-pt STFT, ±12 dB envelope gain limit) independent of pitch shift
- **Timbre effects**: breath noise (1–10 kHz band), ring modulation (50 Hz carrier), high/low shelf filters, F0 jitter (natural pitch drift), unvoiced bypass (keeps consonants crisp)
- **Robot / voice-lock mode**: force a fixed target F0 (`f0_lock`, β clipped to 0.4–2.5)
- **Factory presets + hot parameter updates** — every parameter applies on the next 10 ms block without restarting the audio stream
- **Rule-based parameter recommender**: answer a short questionnaire, get a preset + parameter suggestion (computed only; applied after confirmation)
- **Dry/wet monitoring** with a dry ring history for aligned A/B listening
- **Live telemetry** over WebSocket at 10 Hz (F0, RMS in/out, RTF, xruns, β, voiced flag)
- **Offline file processing**: upload a WAV (≤ 80 MB, ≤ 15 min), background task with progress/ETA, download the result
- **Web console** (vanilla HTML/CSS/JS, "Ice Fresh" design): Live Console + Offline Processing tabs, device pickers, sliders, and telemetry visualizations

## Architecture

```
Mic ──► T1 capture (PortAudio callback)
            │ in_q (depth 4)
            ▼
        T2 DSP engine ──► ParamBroker snapshot (atomic, hot-update)
            │  DSPChain (see below)          DryHistory (dry ring buffer)
            │ out_q (depth 4)
            ▼
        T3 output dispatcher ──► VoIP device (virtual sound card)
                              └► Monitor device (headphones, dry/wet mix)

        T4 web thread (uvicorn event loop) ──► REST + WebSocket + static frontend
```

**DSP chain (fixed order):**

```
Preprocess (DC blocker → 80 Hz HPF → noise gate → VAD)
  → YIN pitch detection (2048 window, 60–1000 Hz)
  → WSOLA pitch shift × resampling (β = f0_target / f0_detected)
  → Formant shaping (cepstral lifter, 512-pt STFT)
  → Effects (breath noise → ring mod → soft limiter @ −3 dBFS)
  → Timbre shelves (HF tilt @ 3.2 kHz, LF cut @ 200 Hz)
```

Silent blocks skip YIN/search to save CPU; unvoiced blocks skip pitch shifting.

## Requirements

- **Python 3.11+**
- A **virtual sound card** for the VoIP output:
  - Windows: [VB-Cable](https://vb-audio.com/Cable/)
  - macOS: `brew install blackhole-2ch`
- A physical microphone and headphones (for monitoring)

Dependencies (`requirements.txt`): numpy, scipy, sounddevice, fastapi, uvicorn, pydantic, python-multipart. Tests additionally use pytest + httpx; offline evaluation optionally uses faster-whisper / resemblyzer / soundfile.

## Quick start

```bash
# 1. Create a virtual environment (Python 3.11+)
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run (single worker enforced — audio state lives in process memory)
python -m backend.main
```

Open the console at **http://127.0.0.1:8000/**

- On macOS you can simply run `./start_macos.sh` (creates `.venv-mac`, installs deps, starts the server).
- Alternatively: `uvicorn backend.main:app --host 127.0.0.1 --port 8000` (keep **1 worker**).

**Typical setup:** select your physical microphone as *input*, the virtual cable as *VoIP output*, and your headphones as *monitor*. In your VoIP app, choose the virtual cable as microphone.

## API summary

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/devices` | GET | Enumerate input/output devices (flags virtual cards) |
| `/api/start` | POST | Start the audio stack (400 if the virtual card is missing) |
| `/api/stop` | POST | Stop and release (idempotent) |
| `/api/params` | POST | Hot-update any subset of parameters |
| `/api/presets` | GET | List factory presets (read-only) |
| `/api/preset` | POST | Apply a preset by name |
| `/api/stats` | GET | Live snapshot: RTF, xruns, F0, voiced, RMS in/out, β |
| `/api/recommend/questions` | GET | Recommender questionnaire |
| `/api/recommend` | POST | Answers → recommended parameters (not auto-applied) |
| `/api/offline/process` | POST | Upload WAV + params, start offline conversion task |
| `/api/offline/status/{id}` | GET | Task state / progress / ETA |
| `/api/offline/download/{id}` | GET | Download converted WAV |
| `/ws` | WS | Telemetry stream at 10 Hz |

Interactive docs: http://127.0.0.1:8000/docs

Main parameters: `semitones` (±24), `formant_ratio` (0.25–4.0), `wet_ratio`, `voip_gain_db`, `monitor_gain_db`, `breath`, `ring_mod`, `f0_lock` (0–400 Hz), `tilt_db`, `lf_cut_db`, `jitter_cents`, `unvoiced_bypass`.

## Offline mode

The Offline Processing tab (or the `/api/offline/*` endpoints) applies the same DSP chain to files: the client converts audio to 48 kHz/16-bit mono WAV before upload; the server decodes, processes block-by-block with progress reporting, and serves the result for download. Completed tasks are auto-evicted beyond the last 30, and temp files are cleaned on shutdown.

## Evaluation

Utilities under `backend/eval/` (optional heavy deps excluded from base requirements):

```bash
python -m backend.eval.latency              # DSP pipeline latency (pulse-injection method)
python -m backend.eval.latency --strict     # hard 80 ms verdict incl. IO budget
python -m backend.eval.latency --live       # real-device loopback (wired setup)
python -m backend.eval.pilot                # ST-AEDS pitch + speaker-linkage pilot
python -m backend.eval.speech               # transcription / speech-quality evaluation
```

Measured latency breakdown (default parameters): WSOLA stage ≈ 52.8 ms + formant stage ≈ 20.3 ms ≈ **73 ms DSP pipeline delay** (structural, from the OLA geometry), with per-block compute ≈ 1.5 ms (RTF ≈ 0.1). Results are written under `backend/eval/results/`.

## Tests

```bash
pytest tests/ -v
```

Covers preprocessing/VAD, YIN, WSOLA, envelope shaping, effects, dry history, the full chain, recommender, API validation, offline workflow, and end-to-end integration.

## Project structure

```
backend/
  main.py            FastAPI entry + lifespan management
  config.py          All constants (audio, DSP, queues, limits) — no scattered magic numbers
  models.py          Pydantic request/response schemas
  api/               rest.py (REST), ws.py (telemetry WS), offline.py (file conversion)
  audio/             devices.py (enumeration + virtual-card hints), io.py (PortAudio streams)
  core/              context.py (runtime lifecycle), engine.py (T2), dispatcher.py (T3), offline.py (task manager)
  dsp/               chain.py, preproc.py, pitch.py (YIN), pitch_shift.py (WSOLA),
                     envelope.py (formant), effects.py, params.py (ParamSet/PRESETS/broker), dry_history.py
  recommend/         questions.py (questionnaire), engine.py (rule-based recommender)
  eval/              latency.py, pilot.py, speech.py, results/
frontend/            index.html + styles.css + favicon (single-page web console)
tests/               pytest suite
Data/                evaluation corpora (ST-AEDS, LibriSpeech) — optional,
                     only used by backend/eval scripts; safe to exclude
```

## Design notes

- **Stability first**: queues never block the callback; when full, old blocks are dropped and counted as `xruns` instead of crashing.
- **Spec-driven constants**: every DSP/IO constant is centralized in `config.py` with its rationale (e.g. why the formant read delay is 976 samples).
- **Hot updates**: parameters are swapped by atomic reference replacement in `ParamBroker`, so changes land on the next 10 ms block with no audio-stream restart.
- **Single worker**: `/api/start` builds the audio runtime in-process; running uvicorn with >1 worker would break device/queue state.
