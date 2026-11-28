# VIP: deliverables check against the Avelios brief

Checked 28 November 2026.

**What was checked:** `main` (f74460a), `ttt` (12506dd) and a local branch `voice-visuals` (494827f), which connects the `ttt` page to the `main` voice engine. **`voice-visuals` is not on GitHub yet**, and this branch contains only this file. Neither `main` nor `ttt` alone gives the combined app: the page on `main` has no connection to the engine, and `ttt` has no engine.

**How it was checked:** code reading; the 11 tests in `voice/tests` (all pass); sample questions run through the real disclosure rules; and a browser run against a stand-in engine with no audio. **Nobody in this check ran real microphone, speech recognition, speech output or the language model.**

## Short answer

The core patient logic and the screens are there. **The one must-have not met is a working demo**, and speaking with the patient still has to be proven on real hardware. Of the four nice-to-haves, two are in place and two are missing.

## Must have

| Requirement | Status | Evidence | Gap |
|---|---|---|---|
| Believable medical background story | **Met, with gaps** | Klaus and Ingrid have 15 facts each (complaint, red flags, past history, medication, allergy, family, social, concerns) | No answer for where the pain is or how bad it is. No clinician review found |
| Speaks and understands English | **Built, not verified** | Speech recognition (faster-whisper) and speech output (Piper) in `voice/main.py` | Never run in this check. Questions are matched by keywords (see below) |
| Distinct personality, emotion in the voice | **Partly** | Same chest-pain case, clearly different patients: dry Klaus, anxious Ingrid | Engine voice emotion is slight: tempo changes of a few percent and some variation, set by trust level only |
| Flowing conversation, facts only when asked | **Partly verified** | Smoking and medication stay guarded until trust is high enough. Barge-in and pause handling are written | Flow and timing not tested with real speech |
| Working demo (recording or live) | **Not met** | No recording in the repo | Run it live and record a backup |

## Nice to have

| Item | Status | Notes |
|---|---|---|
| Structured history extraction from the talk | **Not met** | Students type their own notes. The debrief compares them with what was revealed, but nothing is extracted from the conversation |
| Feedback after the talk | **Met (rule-based)** | Mark sheet with evidence, red flags, trust, notes against the truth. Some parts are placeholders (below) |
| Teacher tool to create patients | **Not met** | The page mentions a "case builder", but none exists. The `vip-ipad-mockup` branch only has a canned mock-up of one |
| Avatar or facial expressions | **Met** | 3D face with expressions, gaze, gestures and estimated lip timing, with a 2D fallback |

## Judging criteria

| Criterion | Where we stand |
|---|---|
| Naturalness | Unproven. `voice/README.md` reports a median of about 2.0 s on a GPU laptop and 1.0 s on CPU in hybrid mode; not re-measured here |
| Medical consistency | Good by design: rules pick the facts. In LLM mode the model rewords them and could still invent; the page does not check its output |
| Personality | Strongest point: two patients, same disease |
| A demo that works | Not shown yet |

## The brief's hard parts

| Hard part | Status |
|---|---|
| Latency | Timed per turn by the engine; needs measuring on the demo machine |
| Selective disclosure | Implemented and unit-tested |
| Consistency at 15 minutes | Not tested. OSCE mode stops at 8 minutes. The engine can trim old history (`--history-turns`) |
| Turn-taking | Barge-in, pauses and "um" handling written; not tested here. Needs a headset |
| Evaluation beyond one run | Partly: unit tests, a scripted consultation (`--script`) and an audio simulator. These use `voice/cases.json`, **not the cases the page sends** |

## Problems found

Sample questions through the real rules (Klaus and Ingrid):

- "How bad is the pain out of ten?", "Where exactly is the pain?", "Have you had any surgery?" and "What do you think is going on?" all got a "don't understand" style reply.
- "Do you do any exercise?" wrongly triggered the exertion symptom.
- The engine lacks the page's extra trust bonus for normalising ("lots of drivers smoke"). It can still unlock a fact if trust is already high enough, but needs more rapport first.
- The engine does not treat "calm down" as judgemental, which matters for the angry-relative case (Marco).
- With the engine on, camera cues, patient interruptions and the Claude patient option are off.
- `voice/tools/export_cases.js` does not work with the `ttt` page, and the two sets of cases have drifted apart.

Do not present these as working:

- The "Play clip" buttons in the debrief: no audio is recorded.
- The "copy review link" button: the link is made up.
- The Synthea record shown for a case is labelled in the code as an illustrative sample.
- `voice/README.md` cites `docs/datasets.md`, which is not in the repo.

Also: the 3D avatars are noted in the code as free for **non-commercial** use only, and they load from the internet, so the full visual demo is not offline.

## Next steps, in order

1. Push `voice-visuals` and agree it is the branch to build on.
2. Set up the engine on the demo machine and hold a full spoken consultation with a headset.
3. Record the backup video.
4. Add pain site, severity, surgery and "what do you think is going on" answers; fix the exercise false match.
5. Point the scripted evaluation at the page's cases and run a long (15-minute) consultation.
6. Make the voice emotion more audible.
7. Have a medically trained mentor check the two chest-pain cases.
8. Only then: history extraction or a case creator. Extraction is likely the cheaper one, since the engine already tracks which facts were told and their history section.
