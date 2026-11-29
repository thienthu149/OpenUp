# OpenUp local voice engine

A fully offline voice loop for the virtual patient: no cloud APIs, no API keys, no Docker.
You talk, the patient answers in their own voice, and you can interrupt them at any time.

```
mic ─► Silero VAD (own thread) ─► faster-whisper ─► disclosure gate ─► Ollama (streaming) ─► Piper (per sentence) ─► speakers
          │                                                                                                    ▲
          └─ you start talking while the patient thinks or speaks: playback is flushed, generation is cancelled ─┘
```

The browser app (`../nextpatient-mock.html`) connects to the engine automatically and shows the transcript,
the patient's face, the hidden engine state and the debrief. The engine also works on its own in a terminal.

## Why a custom asyncio pipeline (and not Pipecat or LiveKit)

| Option | Fit for VIP |
|---|---|
| **Custom asyncio pipeline (this)** | One process, about 1,000 lines. Barge-in, speculative turn-taking and the patient's disclosure gate live in the same loop, so we control every millisecond. Runs on CPU, no Docker. |
| Pipecat | The closest off-the-shelf fit: it has Silero VAD, Whisper, Ollama and Piper integrations and built-in interruptions. The cost is a large framework, and our disclosure gate and speculative endpointing would have to be wedged into its frame pipeline. A good option if the team outgrows this. |
| LiveKit Agents | Excellent turn detection and WebRTC echo cancellation, but it needs a LiveKit server and WebRTC plumbing. Too much infrastructure for a CPU-only hackathon demo. |

## What makes it feel like a person

- **Barge-in.** The VAD runs continuously in its own thread. If you start speaking while the patient is thinking or talking, the speaker buffer is flushed within one audio block, the Ollama stream is closed (Ollama stops generating) and pending speech synthesis is dropped. The patient's history keeps only the sentences they actually said aloud, ending in "—".
- **"Let me finish."** A reply is prepared speculatively after 250 ms of silence, but it only plays once you've been quiet for 900 ms. If you carry on, the draft is thrown away and your words are joined into one turn. If you trail off with "and…" or "um", it waits a further 0.7 s.
- **Thinking aloud.** "Um", "hmm" or "let me think" on their own get no reply. The patient just waits.
- **Selective disclosure that can't drift.** The gate in `patient.py` (the same rules as the web app) decides which facts may be revealed on each turn, based on the question and the trust level. The LLM only phrases them in character. It is told never to add symptoms, numbers or history.
- **Emotion in the voice.** Each patient has their own Piper voice and speed. Delivery changes with mood: guarded is slower and flatter, open is a little quicker and more expressive.
- **Sounds spoken, not written.** The prompt asks for short turns, fillers and plain words. Research on virtual patients found that missing fillers and overly formal wording are what give an AI patient away (see `../docs/datasets.md`).

## Measured on the dev laptop

Intel i7-10750H (6 cores), 7.8 GB RAM, GTX 1660 Ti 6 GB, Windows 11. Times run from the end of the student's speech
to the first sound from the patient, measured with `tests/sim_audio.py`:

| Setup | Median | Notes |
|---|---|---|
| `gemma3:4b` on the GPU, mode `llm` (auto default when a GPU is found) | **~2.0 s** | STT ~0.45 s, first LLM sentence ~0.85 s, first audio ~0.15 s, partly overlapped with the 0.9 s end-of-turn wait |
| `gemma3:4b` CPU-only, mode `hybrid` (auto default without a GPU) | **~1.0 s** | Fact answers use the case's own words, so no LLM call. Off-script turns go to the LLM. |
| `gemma3:4b` CPU-only, mode `llm` | ~4–5 s | The first token alone takes ~3.6 s on this CPU. Use `hybrid`, or a smaller model. |
| Typed questions in the browser, GPU | ~1.2 s | No end-of-turn wait |

Whisper: `tiny.en` takes ~0.5 s per turn and is the default. `base.en` is more accurate but ~0.9 s. Every turn prints its own timings.

## Setup on Windows (PowerShell)

```powershell
# 1. Tools (skip what you already have)
winget install Python.Python.3.12
winget install Ollama.Ollama

# 2. Python environment
cd voice
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. The LLM (3.3 GB, once). On 8 GB RAM keep to 3-4B models.
ollama pull gemma3:4b

# 4. Run. Voice models (Silero, Whisper, Piper: ~350 MB) download on the first start, then everything is offline.
.\.venv\Scripts\python.exe main.py
```

Then open **http://127.0.0.1:8765**, pick a patient and press *Call in*. Opening `nextpatient-mock.html` directly works too.

If pip fails with "file is being used by another process", your antivirus or editor is scanning the new folder.
Delete `.venv` and run steps 2 again. Don't run `pip install --upgrade pip` inside the new venv.

## Setup on Linux / macOS

```bash
# Linux: sudo apt install python3-venv libportaudio2      macOS: brew install portaudio
curl -fsSL https://ollama.com/install.sh | sh             # macOS: download the app from ollama.com
cd voice && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
ollama pull gemma3:4b
.venv/bin/python main.py
```

## Running it

```powershell
python main.py                                    # web app + engine at http://127.0.0.1:8765
python main.py --case klaus                       # talk in the terminal, no browser
python main.py --case ingrid --text               # type instead of speaking (text fallback)
python main.py --list-devices                     # pick a mic/speaker: --input-device "Headset" --output-device "Headset"
python main.py --mode hybrid                      # force the fast mode
python main.py --model llama3.2:3b                # any Ollama model; qwen3 'thinking' is switched off automatically
python main.py --cpu-only                         # keep the LLM off the GPU
python main.py --whisper base.en                  # more accurate STT
python main.py --silence-ms 1100                  # more patience before the patient answers
python main.py --no-barge-in                      # laptop speakers without a headset (see below)
```

**Use a headset.** There is no acoustic echo cancellation in this pipeline. Through a headset, barge-in is reliable.
On laptop speakers the patient can hear itself and interrupt its own reply. While the patient is speaking, the VAD
already uses a stricter threshold (0.8 for 320 ms). If that isn't enough, use `--no-barge-in`. Real echo
cancellation would mean capturing audio in the browser (WebRTC has it built in) and streaming it to the engine.
That's the natural next step.

## Testing and evaluation

```powershell
python -m unittest discover -s tests                     # disclosure gate: 11 behaviour tests, no models needed
python main.py --case klaus --script tests/klaus.txt     # replays a consultation through the LLM and flags leaks and invented numbers
python tests/sim_audio.py                                # full real-time loop with a synthetic student: pause, barge-in, "um"
```

`--script` checks every reply automatically. A held-back fact's numbers must not appear, and any number the patient
says must come from a fact they have told. The latest run had 14 turns and 0 flags.

## Files

| File | What it does |
|---|---|
| `main.py` | Audio loop, VAD worker, STT, Ollama streaming, Piper, barge-in, browser bridge, CLI |
| `patient.py` | Case loading, the deterministic disclosure gate, LLM prompts |
| `cases.json` | The built-in patients, exported from the web app (`node tools/export_cases.js`) |
| `tests/` | Unit tests, a scripted consultation, the real-time simulator |
| `models/` | Downloaded voice models (git-ignored) |

## Browser protocol (WebSocket `/ws`)

Browser → engine: `hello`, `start {case}`, `text {text}`, `mute {on}`, `pause {on}`, `cue {kind}`, `end`.
Engine → browser: `ready`, `status {s: listening|hearing|thinking|speaking}`, `user {text}`,
`state {trust, mood, st, delta, revealed, notes}`, `say {text}` (one sentence, sent as it starts playing),
`done {text, interrupted, notes}`, `trust {trust}`, `metrics {stt_ms, llm_first_ms, tts_first_ms, total_ms, endpoint_ms}`, `error`.
