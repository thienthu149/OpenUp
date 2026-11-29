# Dialogue data for VIP

Research notes, 28 Nov 2026. We weren't given a dialogue dataset, so this is what's openly available, what each one
is good for, and how we use it.

## Recommendation

1. **Don't train on dialogue data. Use it to shape and test the patient.** Our cases are hand-written facts plus a
   deterministic disclosure gate. Datasets help with three things: how real patients phrase things (lay language,
   vagueness, fillers), seeding new cases quickly, and evaluating our patient against human behaviour.
2. **Start with the Fareez OSCE interviews and PriMock57.** Both are English, spoken, and role-played from patient
   case material, which is exactly our setting.
3. **Seed new cases from AgentClinic (MIT) and DDXPlus (CC BY).** Both already structure a patient into demographics,
   symptoms, history and social history, which map onto our case JSON.
4. **Measure naturalness the way the 2026 literature does.** Score on SPBench's eight dimensions, and track fillers and
   formality, the two things that make a virtual patient detectable as AI.

## The datasets

| Dataset | What it is | Size | Licence | Use it for |
|---|---|---|---|---|
| [Fareez et al. 2022, simulated OSCE interviews](https://pmc.ncbi.nlm.nih.gov/articles/PMC9203765/) | Senior medical students and residents role-playing patient and doctor in OSCE-style history taking. Audio (mp3) and corrected transcripts with `D:`/`P:` speaker labels. | 272 interviews, 3,309 min (214 respiratory, 46 musculoskeletal, 6 GI, 5 cardiac, 1 dermatology). Average ~12 min. | Paper is CC BY 4.0. **Dataset licence not confirmed**: the figshare page refused automated access, so check it in a browser before redistributing. | **Best phrasing source.** "Patients" were told to give vague answers to open questions and specific answers to direct ones. That is our selective disclosure, performed by humans. |
| [PriMock57](https://github.com/babylonhealth/primock57) | Mock primary-care consultations by 7 clinicians, with 57 staff acting as patients from case cards. 16 kHz WAV with doctor and patient on separate channels, utterance-level TextGrid transcripts, consultation notes. | 57 consultations, 8 h 38 min | **CC BY 4.0** (`LICENSE.md`) | Patient phrasing. **Testing our speech-to-text on real consultation audio** (Whisper `tiny.en` vs `base.en`). The case cards are a template for our cases. Needs Git LFS. |
| [ACI-Bench](https://github.com/wyim/aci-bench) | Role-played doctor–patient visit dialogues, each paired with a clinical note | 207 dialogues | **CC BY 4.0** | Note → case facts, dialogue → phrasing. Good for checking that a fact list yields a consistent conversation. |
| [MTS-Dialog](https://github.com/abachaa/MTS-Dialog) | Simulated doctor–patient dialogues written from public clinical notes, with section-level summaries | 1,700 (1,201 train / 100 val / 2×200 test) | **CC BY 4.0** (per README) | A large pool of short exchanges by history section (HPI, family, social). Useful for few-shot examples and for testing our history extraction. |
| [AgentClinic](https://github.com/SamuelSchmidgall/AgentClinic) | OSCE-style patient-agent cases from USMLE questions (MedQA) and NEJM cases, as JSON Lines | MedQA set expanded from 107 to 215 cases. NEJM from 15 to 120. | **MIT** | **Case seeds.** Each case has `Patient_Actor` (Demographics, History, Symptoms, Past_Medical_History, Social_History, Review_of_Systems), plus exam findings, tests and `Correct_Diagnosis`. |
| [DDXPlus](https://figshare.com/articles/dataset/DDXPlus_Dataset/20043374) | Synthetic patients with a pathology, symptoms, antecedents and a differential diagnosis | ~1.3 M patients, 49 pathologies, 110 symptoms, 113 antecedents | **CC BY** | Generating many variants of a case, and realistic **negatives** (things the patient doesn't have), which keep the patient from inventing symptoms. Built for acute care. |
| [Medical Speech, Transcription and Intent](https://huggingface.co/datasets/Shamus/Medical_Speech_Transcription_and_Intent) (Figure Eight, on Kaggle) | Short recorded utterances describing symptoms in lay language ("my knee hurts") | 8+ h audio | Original Kaggle licence **not confirmed**. The HF mirror says Apache-2.0 for its own repo. | Lay symptom vocabulary for our trigger lists. Some labels are wrong and some audio is poor. |

### Checked and not recommended

| Dataset | Why not |
|---|---|
| [SPBench](https://arxiv.org/abs/2511.14783) (2025) | Real standardized-patient dialogues, but 58 cases from Chinese-language training books, with no data release or licence stated. **Its rubric is very useful, though** (see below). |
| [Korean OSCE history-taking dialogues](https://huggingface.co/datasets/nwirandx/Korean-OSCE-history-taking-dialogues) (2026) | Korean, CC BY-NC-SA. 49 sessions over 27 scenarios. Good methodology, wrong language. |
| NoteChat / PMC-Patients | GPT-generated dialogues from case reports. Formal, written-sounding speech, which is the problem we're trying to avoid. PMC-Patients is CC BY-NC-SA. |
| MedDialog (EN) / HealthCareMagic | Online text Q&A, not spoken consultations. Licence unclear. |
| MIMIC | Credentialed access and EHR notes, not dialogue. |

## How each one plugs into VIP

**1. Speak like a patient.** From the Fareez transcripts (and PriMock57), take the `P:` turns that answer open
questions. Use them to (a) write each case's `says` and `hides` lines in real patient wording, (b) extend trigger
word lists with lay terms ("puffed out", "tight", "waterworks"), and (c) give the LLM 3–5 short real examples of how
patients talk. Use examples of style, never facts, so the case stays the only source of truth.

**2. Build cases fast.** Convert an AgentClinic case into our case JSON:

| AgentClinic `Patient_Actor` | VIP case |
|---|---|
| `Demographics` | `age`, `name` (invent one), `job` |
| `History` | `complaint` (the vague version) + `chest`-style follow-up fact (the real version) |
| `Symptoms.Primary_Symptom` / `Secondary_Symptoms` | `hpi` facts, red flags marked `red` |
| `Past_Medical_History`, `Current_Medications` | `pmh` facts. Make embarrassing ones need trust (`req` 30–50). |
| `Social_History` | `sh` facts (smoking, alcohol, work) |
| `Review_of_Systems` negatives | facts the patient answers "no" to. This stops invented symptoms. |
| `Correct_Diagnosis` | `diagnosis`, plus a `dx` regex for the assessment step |

The case creator in the web app takes the same fields, so a teacher can paste them in by hand.

**3. Evaluate beyond one lucky demo.** Score transcripts on **SPBench's eight dimensions** (5-point Likert): query
comprehension, case consistency, **controlled disclosure**, response completeness, logical coherence,
**language naturalness**, conversational consistency and patient demeanor. Add two automatic checks inspired by
[Can You Spot the Virtual Patient?](https://arxiv.org/abs/2611.09909) (2026). In that study, GPT-4o patients were more
formal and lexically varied than humans (MTLD 55.96 vs 40.33) and used fewer interjections. That missing
"pragmatic or emotional realism" is what gave them away. So track **filler rate** and **lexical diversity** of our
patient's turns against the Fareez `P:` turns. `voice/main.py --script` already checks every reply automatically for
leaked held-back facts and invented numbers.

**4. Test speech recognition.** Run PriMock57's patient-channel WAVs through Whisper `tiny.en` and `base.en`, and
compare word error rate to its transcripts. That's a cheap, real-audio basis for choosing the STT model.

## Licensing in practice

Use the data for development and evaluation, and don't commit it to this repo. Credit CC BY sources in the demo
and README. Confirm the Fareez figshare licence and the original Kaggle licence before shipping anything derived
from them.

## Sources

- Fareez et al., *A dataset of simulated patient-physician medical interviews with a focus on respiratory cases*, Scientific Data 2022: https://pmc.ncbi.nlm.nih.gov/articles/PMC9203765/ · data: https://doi.org/10.6084/m9.figshare.c.5545842.v1
- PriMock57 (Korfiatis et al., ACL 2022): https://github.com/babylonhealth/primock57 · https://aclanthology.org/2022.acl-short.65
- ACI-Bench (Yim et al., Scientific Data 2023): https://github.com/wyim/aci-bench · https://arxiv.org/abs/2306.02022
- MTS-Dialog (Ben Abacha et al., EACL 2023): https://github.com/abachaa/MTS-Dialog
- AgentClinic (Schmidgall et al.): https://github.com/SamuelSchmidgall/AgentClinic · https://arxiv.org/abs/2405.07960
- DDXPlus (Fansi Tchango et al., NeurIPS 2022): https://figshare.com/articles/dataset/DDXPlus_Dataset/20043374 · https://arxiv.org/abs/2205.09148
- Medical Speech, Transcription and Intent (mirror): https://huggingface.co/datasets/Shamus/Medical_Speech_Transcription_and_Intent
- SPBench, *Human or LLM as Standardized Patients?*: https://arxiv.org/abs/2511.14783
- *Stratified Multi-Rater Evaluation of LLM-Based Virtual Standardized Patients* (Korean OSCE dataset): https://arxiv.org/abs/2610.29312
- *Can You Spot the Virtual Patient (VP)?*: https://arxiv.org/abs/2611.09909
- Paper list: https://github.com/FreedomIntelligence/Awesome-LLM-Patient-Simulators
