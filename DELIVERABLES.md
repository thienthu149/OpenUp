# OpenUp: deliverables check against the Avelios brief

Updated 29 November 2026.

**What this describes:** the combined app (3D patient page plus the local voice engine).

**Evidence:** 56 automated tests; a scripted consultation with the language model (14 turns each, Klaus and Ingrid); a synthetic-speech run of the real-time loop; browser checks against a silent stand-in engine; and spoken sessions on a MacBook (the longest checked: 17 turns, built-in mic and speakers).

## Short answer

All must-haves are now built and run on a real machine. **Still missing: the demo recording.** Speech recognition in a noisy room is the biggest risk. Three of the four nice-to-haves are in place; the teacher tool is not.

## Must have

| Requirement | Status | Evidence | Gap |
|---|---|---|---|
| Believable medical background story | **Met** | Klaus and Ingrid have 18 facts each, including pain site, severity and surgery | Not checked by a clinician. The three newest answers were drafted by an AI assistant |
| Speaks and understands English | **Met, with errors** | Spoken session worked end to end | Several questions were misheard (`tiny.en` model, laptop mic, people talking nearby) |
| Distinct personality, emotion in the voice | **Met for personality; voice needs a listen** | Same case, clearly different patients. Pitch, pace and loudness now follow the situation | Nobody has judged by ear whether the emotion is audible enough |
| Flowing conversation, facts only when asked | **Mostly met** | Smoking and medication stay guarded until trust builds; an admitted fact is never taken back | Matching is by keywords, so unusual phrasing can miss. On laptop speakers you cannot interrupt by voice |
| Working demo (recording or live) | **Partly** | Live run works | **No recording yet** |

## Nice to have

| Item | Status | Notes |
|---|---|---|
| Structured history extraction | **Met (rule-based)** | Debrief lists what was established, by section, with the patient's words; copy as JSON. It follows the engine's fact tracking, not a trained model |
| Feedback after the talk | **Met (rule-based)** | Mark sheet with evidence, red flags, trust, notes against the truth |
| Teacher tool to create patients | **Not met** | |
| Avatar or facial expressions | **Met** | 3D face with expressions, gaze, gestures, estimated lip timing; 2D fallback |

## Judging criteria

| Criterion | Where we stand |
|---|---|
| Naturalness | Median time to first sound: about 1.0 s in spoken sessions (hybrid mode), 1.0 to 1.1 s in the synthetic run (model writes every reply). Slowest spoken turns seen: 1.5 s and 2.3 s |
| Medical consistency | Rules choose the facts. A 300-turn shuffled test per case and seed found no retractions after the fix. In `llm` mode the model rewords facts and could still drift: **demo in `--mode hybrid`** |
| Personality | Strongest point: two patients, same disease |
| A demo that works | Runs live; record it |

## Beyond the brief

| Feature | What it does | Checked how |
|---|---|---|
| Video-call screen | Patient full screen, own camera tile, bar for mic, camera, coaching, pause, chat, notes, hand over | Browser test with a stand-in engine |
| Pause and resume | Stops listening and the clock, holds the patient's voice mid-sentence | Browser test and a separate audio test; not confirmed by ear |
| Bedside manner coaching (opt-in) | Live box naming the visible expression; notices frowning, wide eyes, looking away, smiles and calm attention; the patient reacts in face and trust; debrief summary; not part of the mark | Real face library on a sample picture ("Smiling 100%"); a spoken session showed the signal reaching the engine. Accuracy for frowning and other expressions not measured |
| Introductions | The patient greets the student back | Unit tests |
| Light and dark screens | Opens light, with a **Dark mode** button; the choice is remembered in the browser | Waiting-room screen checked by screenshot |
| Internal notes kept out of speech | If the model copies its private notes into a reply, the reply is cut at that point; if nothing is left, the case's own words are spoken | Unit tests; 18 off-script replies replayed with no leak |

**Legal check needed for coaching.** The EU AI Act restricts emotion recognition in education. The feature describes visible behaviour, is off by default and stays in the browser, but the underlying model still classifies expressions. Treat it as a prototype until someone qualified has assessed it. This is not legal advice.

## Added since this check

- **Lena Hoffmann**, a fully scripted headache patient for the demo. Tested by typed questions and in the browser with a silent stand-in engine; not yet by voice. Medical content not reviewed.
- **Optional OpenAI replies and ElevenLabs voices** with spending limits and local fallback. Both keys checked with small real requests; not yet tried in a spoken session.
- **Grounding check:** unanswerable medical questions get a fixed reply, and model sentences with medical details outside the case are not spoken.

## Known problems

- Open speakers: voice interruption turns itself off so the patient cannot hear itself (only when the device name contains "speaker"). Use a headset to interrupt.
- A loud room gets transcribed as questions. Use a close headset mic and mute between questions.
- With the engine on, patient-initiated interruptions and the Claude patient option are off.
- In small talk the language model can still invent harmless details. Medical ones are filtered by a word list, which is not a guarantee.
- "We will live back to you" (a mishearing) is taken as a question about home life.
- Coaching, the 3D face and the font load from the internet.
- A consultation longer than a few minutes has not been tried by voice.
- `voice/cases.json` (terminal default) differs from the page's cases, which are exported to `voice/page_cases.json`.
- The Synthea record shown for a case is an illustrative sample. `voice/README.md` cites `docs/datasets.md`, which is not in the repo.
- The 3D avatars are noted in the code as free for **non-commercial** use only and load from the internet.

## How to run (macOS)

From `voice/`, with Ollama running and `gemma3:4b` pulled:

```
python3.12 -m venv ~/.venvs/vip
~/.venvs/vip/bin/pip install -r requirements.txt
~/.venvs/vip/bin/python main.py --mode hybrid
```

Keep the environment at a short path: speech output failed from a very long folder path. If port 8765 is taken, add `--port 8766`. Open the address it prints.

Tests, from the repo root: `~/.venvs/vip/bin/python -m unittest discover -s voice/tests` (without the engine's packages, some tests are skipped).

## Before submitting, in order

1. Headset test; try `--whisper base.en` if mishearing continues.
2. Record the demo: Klaus and Ingrid answering the same questions.
3. Medical mentor check of both chest-pain cases.
4. Listen to the voice emotion and adjust.
5. One 15-minute consultation.
