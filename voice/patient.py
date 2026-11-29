"""VIP patient engine: a fixed case file, a deterministic disclosure gate, and the LLM prompts.

The gate (not the LLM) decides which facts the patient may reveal on each turn, based on what the
student asked and how much the patient trusts them. The LLM only puts those facts into natural,
in-character speech. This keeps the story consistent and makes behaviour testable.

The rules mirror the JavaScript engine in nextpatient-mock.html. Keep the two in sync.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---- conversation signals (same patterns as the web app) ----
EMP = re.compile(r"sorry|understand|sounds|must be|take your time|thank|no judg|lots of|many people|many patients|normal to|not easy|i['’]?m here|it['’]?s (ok|okay|alright)|safe here|that['’]?s (hard|tough)|stays between us", re.I)
REASSURE = re.compile(r"don['’]?t worry|we['’]?ll (find out|figure|sort)|right place|look after you|you did the right thing", re.I)
OPEN = re.compile(r"^\s*(so,?\s*|okay,?\s*|ok,?\s*|and\s+)?(what|how|tell me|can you (tell|describe)|could you (tell|describe)|describe|in your own words|talk me through|walk me through)", re.I)
CLOSED = re.compile(r"^\s*(so,?\s*|and\s+)?(do|does|did|are|is|have|has|had|any|was|were|would|will|can|could)\b", re.I)
JARGON = re.compile(r"\b(angina|dyspno?ea|exertional|myocardial|infarct\w*|syncope|diaphoresis|isch(a)?emi\w*|hypertension|anamnesis|claudication|polyuria|polydipsia|nocturia|ketoacidosis|photophobia|analgesics?|analgesic use|cephalgia|focal neuro\w*|haematuria|hematuria|dysuria|emesis)\b", re.I)
JUDGE = re.compile(r"you should (stop|quit)|why would you|bad for you|stupid|you need to stop|irresponsible|you have to stop|your own fault|should have come|should know better", re.I)

NORMAL = re.compile(r"lots of \w+|many (people|drivers|teachers|patients)|a lot of people|no judg|common to", re.I)

# what the patient can see of the student's face and attention: (trust change, inner reaction)
CUES = {
    "tense": (-4, "The doctor looks angry with me. Did I say something wrong?"),
    "unsettled": (-2, "The doctor looks unsure, and that worries me."),
    "away": (-3, "They are hardly looking at me."),
    "smile_distress": (-5, "Why are they smiling? This isn't funny."),
    "smile": (2, "They have a friendly smile. That helps."),
    "composed": (3, "They seem calm and interested. That helps."),
}

# rude or aggressive words
HOSTILE = re.compile(
    r"\b(shut up|hurry up|just answer|answer me|stop (wasting|whining|complaining|moaning|lying)|wast(e|ing) my time|"
    r"(don['’]?t|do not) have (the )?time for (this|you)|what the hell|are you (deaf|stupid)|i (really )?don['’]?t care|"
    r"you['’]?re (lying|pathetic|ridiculous|an? idiot|being (ridiculous|difficult|dramatic))|idiot|moron|pathetic|"
    r"for (god|christ|heaven)['’]?s sake|damn it|get (on with it|to the point)|(i['’]?m|i am) (sick of|fed up|losing my patience)|"
    r"fuck\w*|bullshit)\b", re.I)
SORRY = re.compile(r"\b(sorry|apologi[sz]e|apologies)\b", re.I)

# how the student came across: (trust change, inner reaction). Tone is only judged when coaching is on.
MANNER = {
    "hostile": (-18, "They were aggressive with me."),
    "sharp": (-12, "They sound angry with me."),
    "raised": (-8, "They raised their voice at me."),
    "rushed": (-3, "They are rushing me."),
}
# observations from the camera or microphone stay out of the language model's prompt
SENSED = {note for _, note in CUES.values()} | {note for k, (_, note) in MANNER.items() if k != "hostile"}
REACT = {
    "hostile": "Please don't speak to me like that.", "sharp": "You sound angry. Did I say something wrong?",
    "raised": "There's no need to raise your voice.", "rushed": "Sorry, could you slow down a little?",
    "refuse": "I'm not answering while you talk to me like that.", "sorry": "Okay. Thank you for apologising.",
    "away": "Are you listening?", "tense": "You look angry. Is something wrong?",
    "smile_distress": "I don't find this funny.", "unsettled": "You look worried. Should I be?",
}
REMARK_GAP = 3              # turns before the same thing is mentioned again

INTRO = re.compile(r"my name is|i['’]?m (dr|doctor|sam|one of|a (medical )?student)|i am (dr|doctor|a (medical )?student)|nice to meet|is it (ok|okay|alright) if|may i ask|^\s*(hi|hello|good (morning|afternoon|evening))\b", re.I)

PLAN = re.compile(r"\b(we|i)(['’]ll| will|['’]re going to|['’]m going to| am going to| are going to)\b|get back to you|"
                  r"that['’]s (all|everything)|thank you for (telling|coming|your time)|goodbye|see you", re.I)

# ---- grounding: the model may chat, but only the case file may state anything medical ----
MEDICAL = re.compile(
    r"\b(pain\w*|ache\w*|aching|hurt\w*|fever\w*|cough\w*|breath\w*|wheez\w*|chest|heart\w*|head(?:ache)?s?|migraine\w*|"
    r"stomach|tummy|belly|neck|arms?|legs?|ankles?|wrists?|eyes?|ears?|throat|skin|rash\w*|itch\w*|swell\w*|swollen|"
    r"bleed\w*|blood|urin\w*|wee|pee|poo|stools?|bowels?|diarr\w*|constipat\w*|nause\w*|sick\w*|vomit\w*|dizz\w*|faint\w*|"
    r"numb\w*|tingl\w*|weak\w*|seizures?|fits?|weight|appetite|sleep\w*|slept|tired\w*|fatigue|vision|hearing|pregnan\w*|"
    r"allerg\w*|medic\w*|tablets?|pills?|inhalers?|insulin|antibiotic\w*|painkiller\w*|ibuprofen|paracetamol|aspirin|"
    r"steroid\w*|injections?|vaccin\w*|jabs?|surger\w*|operations?|operated|hospital\w*|diagnos\w*|diabet\w*|asthma\w*|"
    r"cancer|tumou?rs?|stroke|infection\w*|covid|flu|cholesterol|thyroid|depress\w*|anxi\w*|panic\w*|suicid\w*|drugs?|"
    r"smok\w*|vap(?:e|es|ing)|cigarette\w*|alcohol|drink\w*|drank|travel\w*|abroad|symptoms?|illness\w*|disease\w*|"
    r"kidneys?|liver|lungs?|sweat\w*|palpitat\w*|injur\w*|fell|x.?rays?|scans?)\b", re.I)
QUANTITY = re.compile(
    r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve|twenty|thirty|forty|fifty|sixty|"
    r"yesterday|days?|nights?|weeks?|months?|years?)\b", re.I)
UNSURE = ["I’m not sure, to be honest. I haven’t really noticed.", "I couldn’t say for certain.",
          "I don’t know. Could you ask me something more specific?"]

# "sorry to stop you", "that's okay, but ..." with nothing else to answer: hand the floor back
REDIRECT = re.compile(r"\b(sorry to (interrupt|stop you|cut)|let me (stop|interrupt) you|can i (stop|interrupt)|hold on|"
                      r"wait a (moment|second|minute)|one (moment|second)|that['’]?s (ok|okay|fine|alright)\b.{0,20}\binstead|"
                      r"(ok|okay|alright),? that['’]?s enough|let['’]?s (move on|talk about something else))", re.I)

OTHER = re.compile(r"\b(other|else|another|apart from|besides)\b", re.I)

DEFAULT_LINES = {
    "hello": "Hello. Yes, go ahead.",
    "open": "Hello, doctor.", "warm": "Thanks. Go on.", "jargon": "Sorry, what does that mean?",
    "fall": ["I'm not sure what you mean.", "Could you ask that a different way?", "I don't know."],
    "deflect": "I'd rather not get into that.", "bye": "Thank you, doctor.",
}
DEFAULT_TH = {"emp": "They were kind. That helped.", "jar": "I didn't understand that.", "judge": "I felt judged."}


def _re(src: Any) -> re.Pattern | None:
    if not src:
        return None
    if isinstance(src, re.Pattern):
        return src
    return re.compile(str(src), re.I)


@dataclass
class Fact:
    id: str
    topic: str
    label: str
    sec: str
    req: int
    kw: re.Pattern
    says: str
    hides: str = ""
    red: bool = False
    follow_after: str | None = None
    follow_kw: re.Pattern | None = None

    def asked_by(self, text: str, states: dict[str, str]) -> bool:
        if self.kw.search(text):
            return True
        return bool(self.follow_kw and states.get(self.follow_after) == "told" and self.follow_kw.search(text))


@dataclass
class Case:
    id: str
    name: str
    first: str
    age: str
    job: str
    trait: str
    start: int
    referral: str
    diagnosis: str
    facts: list[Fact]
    lines: dict[str, Any]
    th: dict[str, str]
    reassure: bool = False
    pitch: float = 1.0
    tts: dict[str, Any] = field(default_factory=dict)
    jargon: re.Pattern | None = None   # extra case-specific words, on top of JARGON
    judge: re.Pattern | None = None    # e.g. "calm down" for an angry relative
    sex: str = ""                       # "f" or "m", for choosing a voice
    scripted: bool = False             # every reply comes from the case; the language model is never asked
    extras: list[tuple[re.Pattern, str]] = field(default_factory=list)   # fixed small talk outside the history

    @classmethod
    def from_json(cls, o: dict[str, Any]) -> "Case":
        facts = []
        for i, f in enumerate(o.get("facts", [])):
            fol = f.get("follow") or {}
            facts.append(Fact(
                id=str(f.get("id") or f"f{i}"), topic=str(f.get("topic") or f.get("label")), label=str(f.get("label")),
                sec=str(f.get("sec") or "hpi"), req=int(f.get("req") or 0), kw=_re(f.get("kw")) or re.compile(r"(?!)"),
                says=str(f.get("says") or ""), hides=str(f.get("hides") or ""), red=bool(f.get("red")),
                follow_after=fol.get("after"), follow_kw=_re(fol.get("kw")),
            ))
        name = str(o.get("name") or "Patient")
        return cls(
            id=str(o.get("id") or name.lower()), name=name, first=str(o.get("first") or name.split()[0]),
            age=str(o.get("age") or ""), job=str(o.get("job") or ""), trait=str(o.get("trait") or ""),
            start=int(o.get("start") or 35), referral=str(o.get("referral") or ""), diagnosis=str(o.get("diagnosis") or ""),
            facts=facts, lines={**DEFAULT_LINES, **(o.get("lines") or {})}, th={**DEFAULT_TH, **(o.get("th") or {})},
            reassure=bool(o.get("reassure")), pitch=float((o.get("voice") or {}).get("pitch") or 1.0), tts=dict(o.get("tts") or {}),
            jargon=_re(o.get("jargon")), judge=_re(o.get("judge")), scripted=bool(o.get("scripted")),
            sex=str(o.get("sex") or ""),
            extras=[(re.compile(e["kw"], re.I), str(e["say"])) for e in o.get("extras") or []],
        )


def load_cases(path: str | Path) -> dict[str, Case]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {c["id"]: Case.from_json(c) for c in data}


@dataclass
class Turn:
    """What the gate decided for one student utterance. Computing it changes nothing; Patient.apply() commits it."""
    text: str
    delta: int
    trust: int
    emp: bool
    jargon: bool
    judge: bool
    open: bool
    closed: bool
    share: list[Fact]          # facts the patient tells honestly now
    repeat: list[Fact]         # subset of share that was already told earlier (must stay identical)
    hold: list[Fact]           # facts asked about but held back (guarded answer)
    kind: str                  # "facts" | "hello" | "jargon" | "warm" | "none" | "unsure"
    line: str                  # scripted fallback line for jargon/warm/none
    notes: list[str]           # the patient's inner reactions (for the debrief)
    states: dict[str, str]     # fact states after this turn
    revealed: list[Fact]       # newly told facts

    voice: str = "neutral"     # how this reply should sound, see voice_style()
    cue_seen: int = 0          # trust from visible cues already included in `trust`
    manner: str = ""           # hostile | sharp | raised | rushed, how the student came across
    remark: str = ""           # what the patient says about it, before the answer
    remark_kind: str = ""
    calmed: bool = False       # an apology after hostility

    @property
    def exact(self) -> bool:
        """A purely guarded answer or a hello: say the case's words, so the model can't invent anything."""
        return self.kind in ("hello", "unsure", "react") or (self.kind == "facts" and bool(self.hold) and not self.share)

    @property
    def feel(self) -> str:
        """What just happened, for the voice: finer than `voice`, and it changes as the conversation does."""
        if self.judge or self.manner in ("hostile", "sharp", "raised"):
            return "judged"
        if self.jargon:
            return "confused"
        if self.hold:
            return "guarded"
        if any(f.req >= 30 for f in self.revealed):
            return "confiding"
        if any(f.red for f in self.share):
            return "serious"
        if self.kind == "unsure":
            return "unsure"
        if self.emp:
            return "touched"
        if PLAN.search(self.text) and not self.share:
            return "hopeful"
        return "open" if self.trust >= 60 else "early" if self.trust < 45 else "settled"

    @property
    def scripted(self) -> str:
        """The deterministic reply, used in scripted mode and as a reference."""
        return f"{self.remark} {self.answer}".strip()

    @property
    def answer(self) -> str:
        if self.kind != "facts":
            return self.line
        return " ".join([f.says for f in self.share] + [f.hides or "" for f in self.hold]).strip()


# pitch factor, tempo factor (>1 is faster), loudness
VOICE_STYLES = {
    "neutral": (1.00, 1.00, 1.00),
    "guarded": (0.96, 0.90, 0.75),   # holding something back: lower, slower, quieter
    "anxious": (1.07, 1.14, 0.95),
    "upset":   (1.03, 1.10, 1.30),   # judged, or angry
    "grave":   (0.95, 0.86, 0.80),   # a frightening fact
    "relaxed": (1.01, 0.97, 1.05),
}


def voice_style(case: Case, trust: int, jargon: bool, judge: bool, emp: bool, hold: list, share: list) -> str:
    if judge:
        return "upset"
    if jargon:
        return "anxious" if case.reassure else "neutral"
    if hold:
        return "guarded"
    if any(f.red for f in share):
        return "anxious" if case.reassure else "grave"
    if emp or trust >= 60:
        return "relaxed"
    if case.reassure:
        return "anxious"
    return "upset" if trust < 25 and case.judge else "neutral"


class Patient:
    def __init__(self, case: Case):
        self.case = case
        self.trust = case.start
        self.states: dict[str, str] = {}
        self.turns = 0
        self.cue_total = 0
        self.cue_notes: list[str] = []
        self.noticed: list[str] = []            # camera cues not mentioned yet
        self.remarked: dict[str, int] = {}      # kind: turn it was last mentioned
        self.hostility = 0

    @property
    def mood(self) -> str:
        return "guarded" if self.trust < 30 else "neutral" if self.trust < 60 else "open"

    def _may_remark(self, kind: str) -> bool:
        return self.turns - self.remarked.get(kind, -99) >= REMARK_GAP

    def evaluate(self, text: str, tone: str = "") -> Turn:
        c, t = self.case, text.strip()
        notes: list[str] = []
        emp, opn = bool(EMP.search(t)), bool(OPEN.search(t))
        jar = bool(JARGON.search(t) or (c.jargon and c.jargon.search(t)))
        judge = bool(JUDGE.search(t) or (c.judge and c.judge.search(t)))
        d = 0
        if emp:
            d += 10; notes.append(c.th["emp"])
        if NORMAL.search(t):
            d += 12; notes.append("They made it sound normal. Easier to be honest.")
        if c.reassure and REASSURE.search(t):
            d += 6; notes.append(c.th.get("reassure", ""))
        if opn:
            d += 4
        if jar:
            d -= 8; notes.append(c.th["jar"])
        manner = "hostile" if HOSTILE.search(t) else tone if tone in MANNER else ""
        if judge:
            notes.append(c.th["judge"])
            if manner != "hostile":
                d -= 15
        if manner:
            d += MANNER[manner][0]; notes.append(MANNER[manner][1])
        react = {**REACT, **(c.lines.get("react") or {})}
        attack = manner in ("hostile", "sharp")
        calmed = bool(self.hostility and not attack and SORRY.search(t))
        remark_kind = ""
        if manner and (manner == "hostile" or self._may_remark(manner)):
            remark_kind = manner
        elif calmed:
            remark_kind = "sorry"
        elif not manner:
            remark_kind = next((k for k in ("smile_distress", "away", "tense", "unsettled")
                                if k in self.noticed and self._may_remark(k)), "")
        trust = max(0, min(100, self.trust + d))
        notes += self.cue_notes
        st = dict(self.states)
        share: list[Fact] = []; repeat: list[Fact] = []; hold: list[Fact] = []; revealed: list[Fact] = []
        kind, line = "facts", ""
        if attack and self.hostility:             # it happened before: no more answers until they change their tone
            kind, line, remark_kind = "react", react["refuse"], ""
        elif jar:
            kind, line = "jargon", c.lines["jargon"]
        else:
            hits = [f for f in c.facts if f.asked_by(t, st)]
            if len(hits) > 1:
                hits = [f for f in hits if f.id != "complaint"]
            # "problem" or "wrong" in passing, or "any other problems?", is not asking for the main complaint again
            if (st.get("complaint") == "told" and [f.id for f in hits] == ["complaint"]
                    and (OTHER.search(t) or not (t.endswith("?") or OPEN.search(t)))):
                hits = []
            fresh = [f for f in hits if st.get(f.id) != "told"]
            hits = fresh[:2] if fresh else hits[:1]
            for f in hits:
                prev = st.get(f.id)
                if trust >= f.req or prev == "told":      # never take back what was already admitted
                    share.append(f)
                    if prev == "told":
                        repeat.append(f)
                    else:
                        revealed.append(f)
                        if prev == "guarded":
                            notes.append(f"Felt safe enough to tell the truth about {f.topic.lower()}.")
                        elif f.req >= 30:
                            notes.append(f"Trusted them enough to mention {f.topic.lower()}.")
                    st[f.id] = "told"
                else:
                    hold.append(f)
                    if prev != "told":
                        st[f.id] = "guarded"
                    notes.append(f"Not ready to be honest about {f.topic.lower()}.")
            if not hits:
                fall = c.lines.get("fall") or DEFAULT_LINES["fall"]
                if REDIRECT.search(t):
                    kind, line = "hello", c.lines.get("cut") or ("Fine. What?" if c.judge else "Oh. Sure, go ahead.")
                elif INTRO.search(t):                # an introduction deserves a hello, not "what do you mean?"
                    kind, line = "hello", c.lines["hello"]
                elif judge and c.lines.get("judge"):
                    kind, line = "none", c.lines["judge"]
                elif c.lines.get("plan") and PLAN.search(t) and not emp:
                    kind, line = "none", c.lines["plan"]
                elif (extra := next((say for kw, say in c.extras if kw.search(t)), None)):
                    kind, line = "none", extra
                elif (MEDICAL.search(t) and not PLAN.search(t)
                      and (t.endswith("?") or OPEN.search(t) or CLOSED.search(t))):
                    kind, line = "unsure", UNSURE[self.turns % len(UNSURE)]
                elif emp:
                    warms = c.lines.get("warms") or [c.lines["warm"]]
                    kind, line = "warm", warms[self.turns % len(warms)]
                else:
                    kind, line = "none", fall[self.turns % len(fall)]
        remark = react.get(remark_kind, "")
        if remark and kind in ("none", "warm", "unsure", "hello") and remark_kind in (*MANNER, "sorry"):
            if not (kind == "hello" and INTRO.search(t)):     # nothing to answer: the reaction is the reply
                kind, line, remark = "react", remark, ""
        return Turn(text=t, delta=d, trust=trust, emp=emp, jargon=jar, judge=judge, open=opn,
                    closed=not opn and bool(CLOSED.search(t)), share=share, repeat=repeat, hold=hold, kind=kind,
                    line=line, notes=[n for n in notes if n], states=st, revealed=revealed,
                    voice=voice_style(c, trust, jar, judge or attack or manner == "raised", emp, hold, share), cue_seen=self.cue_total,
                    manner=manner, remark=remark, remark_kind=remark_kind, calmed=calmed)

    def grounded(self, sentence: str, turn: Turn) -> bool:
        """False if a model-written sentence says something medical, or a number or time, that the case has not
        given the patient. Words the doctor used may be asked back ("An inhaler?") but not asserted."""
        c = self.case
        known = [c.lines.get("open", ""), c.referral, turn.line]
        known += [f.says for f in c.facts if turn.states.get(f.id) == "told"]
        known += [f.hides for f in turn.hold]
        allowed = " ".join(known).lower()
        if sentence.rstrip().endswith("?"):
            allowed += " " + turn.text.lower()
        words = {m.group(0).lower() for rx in (MEDICAL, QUANTITY) for m in rx.finditer(sentence)}
        return all(re.search(rf"\b{re.escape(w)}\b", allowed) for w in words)

    def apply(self, turn: Turn) -> None:
        # a cue may have arrived while this reply was being prepared: don't lose it
        self.trust, self.states = max(0, min(100, turn.trust + self.cue_total - turn.cue_seen)), turn.states
        self.cue_notes = [n for n in self.cue_notes if n not in turn.notes]
        if turn.remark_kind:
            self.remarked[turn.remark_kind] = self.turns
        self.noticed.clear()                      # too late to mention on a later turn
        self.hostility = 0 if turn.calmed else self.hostility + (turn.manner in ("hostile", "sharp"))
        self.turns += 1

    def cue(self, kind: str) -> int:
        """The student's visible behaviour (from the camera) moves trust; returns the change."""
        if kind not in CUES:
            return 0
        delta, note = CUES[kind]
        before = self.trust
        self.trust = max(0, min(100, self.trust + delta))
        self.cue_total += self.trust - before
        if note not in self.cue_notes:
            self.cue_notes.append(note)
        if kind not in self.noticed:
            self.noticed.append(kind)
        return self.trust - before

    # ---------- prompts ----------
    def system_prompt(self, opening: bool = False) -> str:
        c = self.case
        who = ", ".join(x for x in [f"{c.age} years old" if c.age else "", c.job] if x)
        said = f'\nYou have just sat down and said: "{c.lines["open"]}"' if opening else ""
        return f"""You are {c.name}{f' ({who})' if who else ''}, a patient seeing a doctor. The doctor is a medical student practising history-taking. Stay in character as {c.first} the whole time, whatever the doctor says.

Your personality: {c.trait}
Why you are here: {c.referral}{said}

How you talk:
- Like a real person speaking, not writing. Usually one or two short sentences, under 35 words.
- Plain everyday words and contractions. Never sound polished or formal.
- Most replies have no filler at all. Now and then, start with "um" or "well". Never end a reply with "I mean" or "you know".
- Add nothing to a fact: no extra amounts, times, feelings or examples.
- Reply with only the words you say out loud. Never write square brackets, notes or what you are thinking.
- Never use a medical term the doctor hasn't said first. No lists, no stage directions, no asterisks, no emojis. Don't start with your name. No swearing or slang that could offend.
- React to how the doctor treats you, in character.

What you are allowed to say:
- Each doctor message ends with a NOTE in square brackets from the simulation. The doctor can't see it. Never mention it.
- Only use facts from the NOTEs and things you have already said. Put them in your own words, but keep their meaning, numbers and details exactly the same.
- If the NOTE says HOLD BACK, give only the guarded answer and keep the truth to yourself.
- If the doctor asks about something no NOTE covers, answer briefly in your own words that you don't know or haven't noticed. Never make up symptoms, medicines, names, numbers or history.
- You don't know your diagnosis and you never give medical advice."""

    def turn_message(self, turn: Turn, mood: str | None = None) -> str:
        c = self.case
        mood = mood or ("guarded" if turn.trust < 30 else "neutral" if turn.trust < 60 else "open")
        parts = [f"You feel {mood} towards the doctor."]
        thoughts = [n for n in turn.notes if n not in SENSED]
        if thoughts:
            parts.append("Inside you think: " + " ".join(thoughts))
        if turn.remark:
            parts.append(f'You have just said: "{turn.remark}" Carry on from there and do not repeat it.')
        for f in turn.share:
            again = " You already told them this; say the same thing again." if f in turn.repeat else ""
            parts.append(f'TELL them ({f.topic.lower()}): "{f.says}"{again}')
        for f in turn.hold:
            parts.append(f'HOLD BACK the truth about {f.topic.lower()}. Only say something like: "{f.hides or c.lines["deflect"]}"')
        if turn.kind == "jargon":
            parts.append(f'The doctor used a medical word you don\'t understand. Say so, like: "{turn.line}"')
        elif turn.kind == "hello":
            parts.append(f'The doctor is introducing themselves. Greet them, like: "{turn.line}"')
        elif turn.kind in ("warm", "none"):
            # no example line here: a small model copies it word for word, and the patient sounds stuck
            parts.append("No new fact for this turn. Reply to what the doctor actually just said, in one short sentence "
                         f"that fits their words, the way {c.first} would say it. {self._react_to(turn)} "
                         "Do not repeat a sentence you have already said.")
        return f'Doctor: "{turn.text}"\n[NOTE: {" ".join(parts)}]'

    @staticmethod
    def _react_to(turn: Turn) -> str:
        t = turn.text
        if PLAN.search(t):
            return "They are telling you what happens next or wrapping up: react to that, perhaps asking about what you came for."
        if turn.kind == "warm":
            return "They are being kind: accept it your way, maybe with how you feel right now."
        if t.endswith("?") or OPEN.search(t) or CLOSED.search(t):
            return ("They asked something your story does not cover: answer vaguely and honestly without inventing any "
                    "detail, for example that you are not sure or have not noticed. Do not say yes or no to anything about your health or past.")
        return "If it is a comment, acknowledge it. If the words make no sense, ask them to say it again."

    def state_dict(self) -> dict[str, Any]:
        return {"trust": self.trust, "mood": self.mood, "st": self.states}
