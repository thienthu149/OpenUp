# OpenUp

**A voice virtual patient for practising history-taking.** Medical students talk to a patient who answers aloud, has a personality of their own, and only opens up when asked well.

Built at hackaTUM 2026 for the Avelios challenge *VIP: Virtual Interview Patient*.

> [!IMPORTANT]
> OpenUp is a hackathon prototype for practice only. It is not a medical device, gives no medical advice, and its cases have not been reviewed by a clinician.

## Contents

- [Features](#features)
- [Quick start](#quick-start)
- [Cloud voices and replies](#cloud-voices-and-replies-optional)
- [Scripted demo](#scripted-demo)
- [Using the app](#using-the-app)
- [Architecture](#architecture)
- [Patient cases](#patient-cases)
- [Configuration](#configuration)
- [Browser protocol](#browser-protocol)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Performance](#performance)
- [Privacy and data flow](#privacy-and-data-flow)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)
- [Third-party components](#third-party-components)

## Features

| Area | What it does |
|---|---|
| **Spoken consultation** | Talk in English; the patient replies in a synthetic voice. With a headset you can interrupt them. |
| **Selective disclosure** | Facts are revealed only when asked about. Sensitive ones also need trust. |
| **Personality** | Five patients with distinct manner, voice and reactions. Two share the same presenting illness. |
| **Emotion** | Pitch, pace and loudness of the voice follow the situation; the 3D face shows expressions and gaze. |
| **Video-call screen** | Mic, camera, pause, chat, notes and hand-over controls. |
| **Bedside manner coaching** | Opt-in. The patient notices frowning, looking away, a raised or angry-sounding voice, and says so; it appears in the debrief. |
| **Debrief** | Mark sheet with evidence, red flags, trust over the consultation, and the patient's point of view. |
| **History extraction** | What was established, grouped by section, in the patient's words. Copy as JSON. |

## Quick start

### Requirements

- Python 3.10 to 3.12
- [Ollama](https://ollama.com) with the `gemma3:4b` model (about 3.3 GB)
- A microphone, and ideally a headset
- A current browser, with internet access for the 3D face, coaching model and font
- About 350 MB of voice models, downloaded on first start

### macOS and Linux

```bash
# macOS:  brew install portaudio
# Linux:  sudo apt install python3-venv libportaudio2

ollama pull gemma3:4b

python3 -m venv ~/.venvs/openup
~/.venvs/openup/bin/pip install -r voice/requirements.txt
cd voice
~/.venvs/openup/bin/python main.py --mode hybrid
```

Keep the virtual environment at a short path. Speech output failed when it sat inside a very long folder path.

### Windows (PowerShell)

```powershell
winget install Python.Python.3.12
winget install Ollama.Ollama
ollama pull gemma3:4b

cd voice
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --mode hybrid
```

Then open **http://127.0.0.1:8765**. The engine serves the web app itself.

### Without the voice engine

Open `nextpatient-mock.html` directly in a browser. The patient then runs on a built-in script, and the browser's own speech features are used where available. In the **Patient AI** dialog you can instead enter a Claude API key to have Claude play the patient. See [Privacy and data flow](#privacy-and-data-flow) before using either.

## Cloud voices and replies (optional)

For a more natural voice and better free conversation, the engine can use OpenAI and ElevenLabs. Copy `voice/.env.example` to `voice/.env`, paste your keys and restart the engine. `voice/.env` is ignored by git. Never commit keys.

| Service | Used for | Fallback |
|---|---|---|
| OpenAI (`gpt-4o-mini` by default) | Replies the case file does not word itself | Ollama |
| ElevenLabs (`eleven_v4_turbo`) | Every spoken line | Piper |

Expression follows the conversation. Short directions such as `[hesitant]`, `[warmly]` or `[gruff]` are chosen from the patient, what just happened (a guarded answer, kindness, a confession, being judged) and what the sentence says. The model performs them without reading them out, and the same one is never used twice running. Set `ELEVEN_MODEL=eleven_flash_v2_5` for a faster, plainer voice; it is also the automatic fallback if the expressive model is refused.

Each built-in patient gets a different voice, picked from your account by gender, age and accent. Override one with `ELEVEN_VOICE_KLAUS=<voice id>`.

The fallback takes over when a key is missing, a call fails or a limit is reached. Spending is limited by:

| Guardrail | Default |
|---|---|
| OpenAI calls per consultation / per day | 40 / 300 |
| OpenAI tokens per day | 150,000 |
| Tokens per reply | 70 |
| History sent to OpenAI | last 6 exchanges |
| ElevenLabs characters per consultation / per day | 2,500 / 8,000 |
| Characters in one line | 300 |

Also: facts use the case's own words, so most turns need no model call; each spoken line is cached and paid for once; and a new line is only sent to ElevenLabs after you have finished your question. Change limits in `voice/.env`; today's use is kept in `voice/.cache/usage.json`. The daily limits are enforced by this program only, so also set a spending limit in each provider's account.

`--local` ignores the keys.

## Scripted demo

**Lena Hoffmann** (headache, non-smoker) answers entirely from her case file, so the same questions give the same answers. The language model is never used for her. Print the three demo scenarios with:

```bash
cd voice
~/.venvs/openup/bin/python demo_scenarios.py
```

## Using the app

1. Pick a patient under **Your rotations**, then **Go to the waiting room**.
2. Check that the waiting room says the voice engine is connected, and call the patient in.
3. Introduce yourself, then take the history by voice or by typing.
4. To cut the patient off, press **Interrupt** (key `Space`) and then speak, for example "that's okay, but when did it start?". With a headset you can simply talk over them.
5. Use **Pause** (key `P`) to stop listening and stop the clock, and `M` to mute.
6. Select **Hand over** to finish and open the debrief.

Two habits change what the patient tells you:

- **Helps:** open questions, acknowledging feelings, and making a sensitive habit sound normal.
- **Hurts:** medical jargon and judgemental remarks.

## Architecture

OpenUp has two parts: a single-page web app and a local Python voice engine, connected by a WebSocket. The microphone and speakers belong to the engine, not the browser.

```mermaid
flowchart TB
    mic([Student speaks]) --> vad

    subgraph engine["Voice engine"]
        direction TB
        vad["Silero VAD: turn-taking"] --> stt["faster-whisper: speech to text"]
        stt --> gate["Disclosure gate: patient.py"]
        gate -- "instructions" --> llm["Ollama: gemma3:4b"]
        gate -- "case words" --> chunk["Sentence chunker and leak guard"]
        llm -- "token stream" --> chunk
        chunk --> tts["Piper: text to speech"]
    end

    tts --> spk([Patient speaks])

    web["Web app (browser)<br/>cases, consultation screen, 3D patient,<br/>camera coaching, notes, debrief"]
    web <-- "WebSocket /ws" --> engine
```

The browser sends the case, typed questions, controls and camera cues. The engine sends back what it heard, what the patient said, trust and timings.

### Design principle

**Rules decide what the patient may say; the language model only decides how it sounds.** The case file is the single source of truth, so the medical story stays consistent between runs and its behaviour can be unit tested.

### Components

| Component | Responsibility |
|---|---|
| Web app | Screens, patient cases, 3D face, camera coaching, notes, debrief, history export. Also holds a JavaScript copy of the patient rules for use without the engine. |
| `VADWorker` | Detects speech on its own thread, ends turns, and mutes itself while the patient talks on open speakers. |
| `STT` | Transcribes each utterance with faster-whisper (`int8`, CPU). |
| `Patient` (`patient.py`) | Matches the question to facts, tracks trust, decides to share or hold back, builds the model prompt. |
| `Ollama` | Streams the reply from a local language model. |
| `Chunker` | Splits the stream into sentences for early playback and cuts off any copied internal notes. |
| `PiperTTS` | Speaks each sentence with the patient's voice and mood. |

### One turn of conversation

```mermaid
sequenceDiagram
    participant S as Student
    participant E as Engine
    participant G as Disclosure gate
    participant L as Language model
    participant B as Web app

    S->>E: speaks
    Note over E: short pause, prepare a draft reply
    E->>E: transcribe
    E->>G: evaluate(question)
    G-->>E: facts to share or hold, trust, voice style
    opt reply needs the model
        E->>L: prompt with a private note
        L-->>E: token stream
    end
    Note over E: 900 ms of silence, turn is final
    E->>G: apply(turn)
    E->>B: user, state
    loop each sentence
        E->>S: spoken audio
        E->>B: say
    end
    E->>B: done, metrics
```

If the student carries on talking after the short pause, the draft is discarded and the two parts are joined into one question.

### Disclosure and trust

Each patient starts with a trust score from 0 to 100. Every fact has a question pattern and a minimum trust.

| Situation | Result |
|---|---|
| Asked, and trust is high enough | The patient tells the fact |
| Asked, but trust is too low | A guarded answer; the truth is held back |
| Already told | Repeated consistently, never retracted |
| Not asked | Never volunteered |

| What the student does | Effect on trust |
|---|---|
| Normalises ("lots of people...") | +12 |
| Shows empathy | +10 |
| Reassures an anxious patient | +6 |
| Asks an open question | +4 |
| Uses jargon | -8 |
| Judges or lectures | -15 |
| Visible cues (coaching on) | -5 to +3 |
| Rushed, raised or angry-sounding voice (coaching on) | -3 to -12 |
| Rude or aggressive words | -18 |

Mood follows trust: *guarded* below 30, *neutral* below 60, *open* from 60.

### Grounding

The case file is the only source of medical statements.

1. Questions that match a fact are answered in the case's own words (`hybrid` mode).
2. A medical question the case cannot answer gets a fixed "I'm not sure" reply. The model is not asked.
3. Anything the model does write is checked before it is spoken. A sentence with a symptom, body part, medicine, illness, number or time that the case has not given the patient is dropped, along with what follows.

The check is a word list, so it limits invented claims but cannot guarantee none. The cases themselves still need review by a clinician.

### Reply modes

| `--mode` | Fact answers | Everything else | Use it when |
|---|---|---|---|
| `hybrid` | Case's own words | Language model | **Recommended.** Fast, and facts cannot drift |
| `llm` | Model rephrases the facts | Language model | You want more varied wording |
| `scripted` | Case's own words | Fixed lines | No language model is available |
| `auto` (default) | `llm` with a GPU, otherwise `hybrid` | | |

In every mode, introductions and purely guarded answers use the case's own words.

### Turn-taking and audio

- **Speculative replies:** drafting starts after 250 ms of silence and plays after 900 ms.
- **Trailing off:** ending on "and..." or "um" adds a further 700 ms.
- **Barge-in:** speaking over the patient stops playback and cancels generation. History keeps only what was said aloud.
- **Open speakers:** there is no echo cancellation, so when the output device name contains "speaker" the mic is ignored while the patient talks. `--barge-in` overrides this.
- **Voice emotion:** pitch, tempo and loudness change with the style: neutral, guarded, anxious, upset, grave or relaxed.

## Patient cases

| Patient | Presentation | Manner | Facts | Starting trust |
|---|---|---|---|---|
| Klaus Brenner, 58 | Chest pain | Dry humour, plays everything down | 18 | 30 |
| Ingrid Weber, 58 | Chest pain | Anxious, hides what shames them | 18 | 25 |
| Jonas Keller, 24 | Asthma | Casual, in a hurry | 14 | 35 |
| Marco Rossi, 41 | Angry relative of an injured child | Angry, frightened underneath | 9 | 12 |
| Lena Hoffmann, 34 | Daily headaches (scripted demo) | Composed, hides how many painkillers she takes | 22 | 30 |

Cases are defined in `nextpatient-mock.html`. When a consultation starts, the page sends the whole case to the engine. A fact looks like this:

```json
{
  "id": "onset",
  "topic": "started on tuesday",
  "label": "Started on Tuesday",
  "sec": "hpc",
  "req": 0,
  "kw": "when did|since when|how long have|start|began|first notice",
  "says": "Since Tuesday. Hoped it would sort itself out.",
  "hides": "",
  "red": false
}
```

| Field | Meaning |
|---|---|
| `sec` | Section of the history it belongs to |
| `req` | Minimum trust needed to tell it |
| `kw` | Regular expression that recognises the question |
| `says` | The truthful answer |
| `hides` | The guarded answer given when trust is too low |
| `red` | Marks a red-flag finding |

After editing a case, export it again for the tests:

```bash
node voice/tools/export_page_cases.js
```

The Python and JavaScript rules are kept in step by hand: change both together.

## Configuration

Options for `voice/main.py`; run with `--help` for the full list.

| Option | Default | Purpose |
|---|---|---|
| `--mode` | `auto` | `auto`, `llm`, `hybrid` or `scripted` |
| `--model` | `gemma3:4b` | Any installed Ollama model (also `VIP_MODEL`) |
| `--openai-model` | `gpt-4o-mini` | OpenAI model, when a key is set |
| `--local` | off | Ignore cloud keys |
| `--whisper` | `tiny.en` | `base.en` is more accurate and slightly slower |
| `--port` | `8765` | Port for the web app and WebSocket |
| `--input-device`, `--output-device` | system default | Device number or part of its name |
| `--list-devices` | | Show audio devices |
| `--barge-in`, `--no-barge-in` | auto | Force voice interruption on or off |
| `--silence-ms` | `900` | Quiet time that ends your turn |
| `--pause-ms` | `250` | Quiet time before a reply is drafted |
| `--cpu-only` | off | Keep the language model off the GPU |
| `--case`, `--text`, `--script` | | Run in the terminal without the browser |

## Browser protocol

WebSocket at `/ws`, JSON messages with a `type` field.

| Direction | Type | Payload |
|---|---|---|
| Browser to engine | `hello` | |
| | `start` | `case` |
| | `text` | `text` (typed question) |
| | `interrupt` | |
| | `mute`, `pause` | `on` |
| | `cue` | `kind` (visible behaviour) |
| | `end` | |
| Engine to browser | `ready` | speech and model names, `barge_in` |
| | `session` | `case` |
| | `status` | `s`: listening, hearing, thinking or speaking |
| | `user` | `text` (what was heard) |
| | `state` | `trust`, `mood`, `st`, `delta`, `revealed`, `notes` |
| | `say` | `text`, one sentence as it starts playing |
| | `done` | `text`, `interrupted`, `notes` |
| | `trust` | `trust` |
| | `metrics` | timings in milliseconds |
| | `interrupted` | |
| | `error` | `message` |

## Project structure

```text
.
├── nextpatient-mock.html    Web app: UI, cases, 3D face, coaching, debrief
├── vip-mockup.html          iPad mockup with a scripted patient and clinic scene
├── DELIVERABLES.md          Status against the challenge brief
├── docs/datasets.md         Open dialogue datasets, licences, and how we use them
└── voice/
    ├── main.py              Audio loop, speech, model streaming, WebSocket, CLI
    ├── patient.py           Disclosure gate, trust model, prompts
    ├── tone.py              Notices a raised, sharp or rushed voice (opt-in)
    ├── cloud.py             Optional OpenAI and ElevenLabs, limits, fallbacks
    ├── demo_scenarios.py    The scripted demo scenarios
    ├── cases.json           Cases for terminal use
    ├── page_cases.json      Cases exported from the web app, used by tests
    ├── requirements.txt     Pinned Python packages
    ├── tests/               Unit tests, scripted consultation, loop simulator
    ├── tools/               Case export scripts (Node)
    └── models/              Downloaded voice models (not in git)
```

## Testing

Run from the repository root with the engine's Python environment. Without the engine's packages, some tests are skipped.

```bash
~/.venvs/openup/bin/python -m unittest discover -s voice/tests
```

Two further checks run from `voice/` and need the models:

```bash
~/.venvs/openup/bin/python main.py --case klaus --script tests/klaus.txt
```

```bash
~/.venvs/openup/bin/python tests/sim_audio.py
```

The first replays a consultation and flags leaked or invented numbers. The second runs the real-time loop with a synthetic student.

## Performance

Time from the end of the student's speech to the first sound from the patient.

| Machine and setup | Median | Source |
|---|---|---|
| MacBook Pro (M5 Pro, 48 GB), `hybrid` | about 1.0 s | Spoken sessions |
| Windows laptop (i7, GTX 1660 Ti), `llm` | about 2.0 s | Loop simulator |
| Same laptop, CPU only, `hybrid` | about 1.0 s | Loop simulator |

Most of the 1.0 s is the 900 ms wait that confirms the student has finished. Details of the Windows measurements are in [voice/README.md](voice/README.md).

Speech recognition on 24 synthetic questions with added noise (M5 Pro):

| Model | Words missed: clean / 10 dB / 3 dB | Typical time |
|---|---|---|
| `tiny.en` | 10% / 19% / 34% | 80 ms |
| `base.en` | 7% / 14% / 24% | 165 ms |

These used computer-generated voices, so they compare the models rather than predict accuracy in a real room.

## Privacy and data flow

| Mode | Where data goes |
|---|---|
| Voice engine, no keys | Audio, transcripts and replies are processed on your machine. The engine listens on `127.0.0.1` by default. |
| Voice engine with OpenAI key | Transcribed questions and the case notes are sent to OpenAI. Audio stays local. |
| Voice engine with ElevenLabs key | The patient's lines are sent to ElevenLabs. |
| Browser only, speech | The browser's speech recognition may send audio to the browser vendor. |
| Claude patient (optional) | The conversation, with notes on how you come across (voice, typing, facial expression, eye contact), is sent to Anthropic. The API key is stored in the browser's `localStorage`; use a limited development key. |
| Coaching | Opt-in. Frames are analysed in the browser and only a cue name such as `away` reaches the engine. Loudness, pitch and pace are compared with your usual voice on this computer and not stored. Neither is sent to OpenAI. |

Voice models download on first start. The page loads its 3D, face and font libraries from public CDNs, so it is not fully offline. Progress and theme are kept in `localStorage`.

> [!WARNING]
> The EU AI Act restricts emotion recognition in education. Coaching is off by default and not part of the checklist score, but it affects the patient's trust and rating, and it classifies facial expressions and tone of voice. Have it assessed by someone qualified before real use. This is not legal advice.

## Limitations

- Questions are recognised by patterns, so unusual phrasing can be missed or matched wrongly.
- For small talk, the language model can still invent harmless details; medical ones are filtered by a word list.
- Speech recognition struggles with noise. There is no echo cancellation.
- Audio devices are chosen when the engine starts.
- With the engine running, patient-initiated interruptions and the Claude patient are off.
- Feedback and history extraction are rule-based.
- There is no tool for teachers to create cases yet.
- Consultations longer than a few minutes have not been tested by voice.

## Troubleshooting

| Problem | What to do |
|---|---|
| The patient does not hear you | Restart the engine after changing headphones or earbuds. Check mic permission, mute and pause. |
| You cannot talk over the patient | Expected on speakers: press `Space` to interrupt, or use a headset and restart. |
| Frequent mishearing | Use a headset, a quiet room, and `--whisper base.en`. |
| "Address already in use" | Another program has the port. Add `--port 8766`. |
| "Can't reach Ollama" | Run `ollama serve`. |
| Speech output fails on start | Move the virtual environment to a shorter path. |
| Changes to Python code have no effect | Stop the old engine and start it again, then reload the page. |
| pip reports a file in use (Windows) | Delete `.venv` and create it again. |

## Third-party components

[Silero VAD](https://github.com/snakers4/silero-vad), [faster-whisper](https://github.com/SYSTRAN/faster-whisper), [Piper](https://github.com/OHF-Voice/piper1-gpl), [Ollama](https://ollama.com), [Gemma 3](https://ai.google.dev/gemma), the [OpenAI](https://openai.com) and [ElevenLabs](https://elevenlabs.io) APIs (optional), [TalkingHead](https://github.com/met4citizen/TalkingHead), [three.js](https://threejs.org), [face-api](https://github.com/vladmandic/face-api) and IBM Plex Sans.

Each has its own licence; check them before reuse. In particular, **the 3D avatars are free for non-commercial use only**. Investigation results and linked patient records shown in the app are illustrative samples. This repository does not yet include a licence of its own.
