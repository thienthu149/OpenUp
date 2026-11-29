"""Optional cloud services: OpenAI for replies and ElevenLabs for voices, with spending limits.

The local models stay the fallback: if a key is missing, a limit is reached or a call fails, the reply comes from
Ollama and the speech from Piper. Keys are read from the environment or from voice/.env, which git ignores.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import numpy as np

HERE = Path(__file__).resolve().parent
OPENAI_URL = "https://api.openai.com/v1"
ELEVEN_URL = "https://api.elevenlabs.io/v1"


def load_env(path: Path = HERE / ".env") -> None:
    """KEY=value lines. Variables already set in the shell win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            v = v.strip().strip("\"'")
            if v:
                os.environ.setdefault(k.strip(), v)


def openai_key() -> str:
    return os.environ.get("OPENAI_API_KEY", "")


def eleven_key() -> str:
    return os.environ.get("ELEVENLABS_API_KEY") or os.environ.get("ELEVENLABS_API", "")


# ───────────────────────────── spending limits ─────────────────────────────
LIMITS = {                      # name: default; override with an environment variable of the same name
    "OPENAI_SESSION_CALLS": 40,        # one consultation
    "OPENAI_DAILY_CALLS": 300,
    "OPENAI_DAILY_TOKENS": 150_000,    # prompt and reply together
    "OPENAI_MAX_REPLY_TOKENS": 70,
    "ELEVEN_SESSION_CHARS": 2_500,     # one consultation
    "ELEVEN_DAILY_CHARS": 8_000,
    "ELEVEN_MAX_LINE_CHARS": 300,
}
HISTORY_MESSAGES = 12           # last six exchanges go to the cloud model, not the whole consultation


class Budget:
    """Counts what has been used today (kept on disk, so restarting doesn't reset it) and in this consultation."""

    def __init__(self, path: Path = HERE / ".cache" / "usage.json", today: Callable[[], str] | None = None):
        self.path, self.lock = path, threading.Lock()
        self.today = today or (lambda: datetime.date.today().isoformat())
        self.session = {"openai_calls": 0, "eleven_chars": 0}
        self.warned: set[str] = set()
        try:
            self.day = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            self.day = {}

    @staticmethod
    def limit(name: str) -> int:
        try:
            return int(os.environ.get(name, LIMITS[name]))
        except ValueError:
            return LIMITS[name]

    def _day(self) -> dict:
        if self.day.get("date") != self.today():
            self.day = {"date": self.today(), "openai_calls": 0, "openai_tokens": 0, "eleven_chars": 0}
        return self.day

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.day), encoding="utf-8")

    def new_session(self) -> None:
        self.session = {"openai_calls": 0, "eleven_chars": 0}
        self.warned.clear()

    def warn(self, what: str) -> None:
        """Say once per consultation that a limit was reached."""
        if what not in self.warned:
            self.warned.add(what)
            print(f"  {what}. {self.summary()}", flush=True)

    def take_openai_call(self) -> bool:
        with self.lock:
            d = self._day()
            if (self.session["openai_calls"] >= self.limit("OPENAI_SESSION_CALLS")
                    or d["openai_calls"] >= self.limit("OPENAI_DAILY_CALLS")
                    or d["openai_tokens"] >= self.limit("OPENAI_DAILY_TOKENS")):
                return False
            self.session["openai_calls"] += 1
            d["openai_calls"] += 1
            self._save()
            return True

    def add_tokens(self, n: int) -> None:
        with self.lock:
            self._day()["openai_tokens"] += n
            self._save()

    def take_chars(self, n: int) -> bool:
        with self.lock:
            d = self._day()
            if (n > self.limit("ELEVEN_MAX_LINE_CHARS")
                    or self.session["eleven_chars"] + n > self.limit("ELEVEN_SESSION_CHARS")
                    or d["eleven_chars"] + n > self.limit("ELEVEN_DAILY_CHARS")):
                return False
            self.session["eleven_chars"] += n
            d["eleven_chars"] += n
            self._save()
            return True

    def summary(self) -> str:
        d = self._day()
        return (f"today: OpenAI {d['openai_calls']}/{self.limit('OPENAI_DAILY_CALLS')} calls, "
                f"{d['openai_tokens']}/{self.limit('OPENAI_DAILY_TOKENS')} tokens · "
                f"ElevenLabs {d['eleven_chars']}/{self.limit('ELEVEN_DAILY_CHARS')} characters")


# ───────────────────────────── replies: OpenAI, then Ollama ─────────────────────────────
class CloudLLM:
    """Same `stream` call as the local model. Falls back to it before the first word, never half way through."""

    def __init__(self, key: str, model: str, backup: Any, budget: Budget, client: Any = None):
        import httpx
        self.model, self.backup, self.budget = model, backup, budget
        self.http = client or httpx.AsyncClient(base_url=OPENAI_URL, timeout=httpx.Timeout(6.0, connect=3.0),
                                                headers={"Authorization": f"Bearer {key}"})
        self.off_until = 0.0

    async def _cloud(self, messages: list[dict], num_predict: int) -> AsyncIterator[str]:
        short = messages[:1] + messages[1:][-HISTORY_MESSAGES:]
        payload = {"model": self.model, "messages": short, "stream": True, "temperature": 0.6,
                   "max_completion_tokens": min(num_predict, self.budget.limit("OPENAI_MAX_REPLY_TOKENS")),
                   "stream_options": {"include_usage": True}}
        used, chars = 0, 0
        try:
            async with self.http.stream("POST", "/chat/completions", json=payload) as r:
                if r.status_code != 200:
                    # a bad key or no credit won't fix itself; a busy service might
                    self.off_until = time.monotonic() + (3600 if r.status_code in (401, 403, 404) else 60)
                    raise RuntimeError(f"OpenAI answered {r.status_code}")
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    j = json.loads(data)
                    used = (j.get("usage") or {}).get("total_tokens") or used
                    for choice in j.get("choices") or []:
                        delta = (choice.get("delta") or {}).get("content") or ""
                        if delta:
                            chars += len(delta)
                            yield delta
        finally:
            # a cancelled reply reports no usage, so estimate it (about four characters per token)
            if used or chars:
                self.budget.add_tokens(used or (sum(len(m["content"]) for m in short) + chars) // 4)

    async def stream(self, messages: list[dict], num_predict: int = 90) -> AsyncIterator[str]:
        said = False
        if time.monotonic() >= self.off_until:
            if self.budget.take_openai_call():
                try:
                    async for delta in self._cloud(messages, num_predict):
                        said = True
                        yield delta
                except Exception as e:
                    print(f"  OpenAI unavailable ({str(e) or type(e).__name__}); using the local model", flush=True)
                if said:
                    return
            else:
                self.budget.warn("OpenAI limit reached; using the local model")
        if self.backup:
            async for delta in self.backup.stream(messages, num_predict):
                yield delta

    async def warm(self, system: str) -> float:
        """Only the local model needs loading; warming the cloud one would cost tokens for nothing."""
        return await self.backup.warm(system) if self.backup else 0.0


# ───────────────────────────── voices: ElevenLabs, then Piper ─────────────────────────────
# who each built-in patient should sound like
PROFILES = {"klaus": ("male", "old"), "weber": ("female", "old"), "jonas": ("male", "young"),
            "marco": ("male", "middle"), "lena": ("female", "middle")}
# ElevenLabs' standard voices, used if the key is not allowed to list voices
STANDARD = [{"voice_id": "JBFqnCBsd6RMkjVDRZzb", "name": "George", "labels": {"gender": "male", "age": "middle_aged", "accent": "british"}},
            {"voice_id": "nPczCjzI2devNBz1zQrb", "name": "Brian", "labels": {"gender": "male", "age": "middle_aged", "accent": "american"}},
            {"voice_id": "TX3LPaxmHKxFdv7VOQHE", "name": "Liam", "labels": {"gender": "male", "age": "young", "accent": "american"}},
            {"voice_id": "Xb7hH8MSUJpSzmj4jzoB", "name": "Alice", "labels": {"gender": "female", "age": "middle_aged", "accent": "british"}},
            {"voice_id": "EXAVITQu4vr4xnSDxMaL", "name": "Sarah", "labels": {"gender": "female", "age": "young", "accent": "american"}}]
# how each mood sounds: stability (lower is more expressive), speed, loudness
MOODS = {"neutral": (0.50, 1.00, 1.00), "guarded": (0.70, 0.92, 0.80), "anxious": (0.30, 1.10, 0.95),
         "upset": (0.28, 1.08, 1.20), "grave": (0.65, 0.90, 0.85), "relaxed": (0.50, 0.98, 1.05)}


# Directions the expressive models act out and don't read aloud. One short tag per line keeps the extra cost small.
EXPRESSIVE = ("eleven_v3", "eleven_v4")
CHEAP_MODEL = "eleven_flash_v2_5"       # used if the expressive model is refused
TAGS = {
    "klaus": {"neutral": "dry", "guarded": "evasive", "relaxed": "wry", "grave": "quietly serious", "anxious": "uneasy", "upset": "gruff"},
    "weber": {"neutral": "nervous", "guarded": "hesitant", "relaxed": "relieved", "grave": "frightened", "anxious": "anxious", "upset": "upset"},
    "jonas": {"neutral": "casual", "guarded": "defensive", "relaxed": "easygoing", "grave": "quietly", "anxious": "worried", "upset": "annoyed"},
    "marco": {"neutral": "frustrated", "guarded": "curt", "relaxed": "calmer", "grave": "voice breaking", "anxious": "worried", "upset": "angry"},
    "lena": {"neutral": "tired", "guarded": "guarded", "relaxed": "softly", "grave": "quietly", "anxious": "worried", "upset": "defensive"},
}
GENERIC = {"guarded": "hesitant", "grave": "quietly serious", "anxious": "anxious", "upset": "upset"}


def tagged(text: str, patient: str, mood: str, model: str) -> str:
    if not model.startswith(EXPRESSIVE):
        return text                      # other models would read the tag out loud
    tag = TAGS.get(patient, GENERIC).get(mood if mood in MOODS else "neutral")
    return f"[{tag}] {text}" if tag else text


def _age(v: str) -> str:
    v = v.lower().replace("_", " ")
    return "young" if "young" in v else "old" if "old" in v else "middle"


def _score(voice: dict, gender: str, age: str) -> tuple:
    labels = voice.get("labels") or {}
    have = _age(str(labels.get("age", "")))
    return (str(labels.get("gender", "")).lower() == gender,
            2 if have == age else 1 if {have, age} == {"old", "middle"} else 0,
            voice.get("category", "premade") == "premade",       # free accounts can't use library voices by API
            "british" in str(labels.get("accent", "")).lower())


def assign_voices(voices: list[dict]) -> dict[str, dict]:
    """A different voice for each built-in patient, the same one every run."""
    ordered = sorted(voices, key=lambda v: str(v.get("voice_id")))
    used: set[str] = set()
    out = {}
    for pid, (gender, age) in PROFILES.items():
        same = [v for v in ordered if _score(v, gender, age)[0]] or ordered
        pool = [v for v in same if v["voice_id"] not in used] or same
        if pool:
            out[pid] = max(pool, key=lambda v: _score(v, gender, age))
            used.add(out[pid]["voice_id"])
    return out


class ElevenLabs:
    def __init__(self, key: str, budget: Budget, client: Any = None, cache: Path = HERE / ".cache" / "tts"):
        import httpx
        self.budget, self.cache = budget, cache
        self.model = os.environ.get("ELEVEN_MODEL", "eleven_v4_turbo")
        self.http = client or httpx.Client(base_url=ELEVEN_URL, timeout=httpx.Timeout(8.0, connect=3.0),
                                           headers={"xi-api-key": key})
        self.off = False
        try:
            r = self.http.get("/voices")
            if r.status_code != 200:
                raise RuntimeError(f"status {r.status_code}")
            voices = r.json()["voices"]
        except Exception as e:
            print(f"  couldn't list ElevenLabs voices ({e}); using the standard ones", flush=True)
            voices = STANDARD
        self.voices = voices or STANDARD
        self.assigned = assign_voices(self.voices)

    def voice_for(self, case_id: str, sex: str, age: str) -> dict:
        chosen = os.environ.get(f"ELEVEN_VOICE_{case_id.upper()}")
        if chosen:
            return {"voice_id": chosen, "name": chosen}
        if case_id in self.assigned:
            return self.assigned[case_id]
        years = int(age) if str(age).isdigit() else 40
        want = ("female" if sex == "f" else "male", "young" if years < 32 else "middle" if years < 55 else "old")
        return max(self.voices, key=lambda v: _score(v, *want))


class ElevenVoice:
    """Called like the Piper voice and returns audio at the same rate, so either can speak any sentence."""

    def __init__(self, service: ElevenLabs, voice: dict, local: Any, patient: str = ""):
        self.service, self.voice, self.local, self.patient = service, voice, local, patient
        self.rate, self.name = local.rate, f"ElevenLabs {voice.get('name')}"
        self.gap = np.zeros(int(self.rate * 0.12), np.float32)

    def _path(self, text: str, mood: str) -> Path:
        said = tagged(text, self.patient, mood, self.service.model)
        key = f"{self.service.model}|{self.voice['voice_id']}|{mood}|{said}"
        return self.service.cache / f"{hashlib.sha256(key.encode()).hexdigest()[:32]}.pcm"

    def cached(self, text: str, mood: str = "neutral") -> bool:
        """True if speaking this costs nothing."""
        return self.service.off or self._path(text, mood).exists()

    def _fetch(self, text: str, mood: str) -> bytes | None:
        s = self.service
        if s.off:
            return None
        said = tagged(text, self.patient, mood, s.model)
        if not s.budget.take_chars(len(said)):
            s.budget.warn("ElevenLabs limit reached; using the local voice")
            return None
        stability, speed, _ = MOODS.get(mood, MOODS["neutral"])
        try:
            r = s.http.post(f"/text-to-speech/{self.voice['voice_id']}", params={"output_format": "pcm_22050"},
                            json={"text": said, "model_id": s.model,
                                  "voice_settings": {"stability": stability, "similarity_boost": 0.75, "speed": speed}})
            if r.status_code in (400, 404, 422) and s.model != CHEAP_MODEL:
                print(f"  ElevenLabs refused {s.model} ({r.status_code}); switching to {CHEAP_MODEL}", flush=True)
                s.model = CHEAP_MODEL
                return self._fetch(text, mood)
            if r.status_code != 200:
                s.off = r.status_code in (401, 402, 403, 429)
                print(f"  ElevenLabs answered {r.status_code}; using the local voice", flush=True)
                return None
            return r.content
        except Exception as e:
            print(f"  ElevenLabs unavailable ({type(e).__name__}); using the local voice", flush=True)
            return None

    def __call__(self, text: str, mood: str = "neutral") -> np.ndarray:
        path = self._path(text, mood)
        data = path.read_bytes() if path.exists() else self._fetch(text, mood)
        if not data:
            return self.local(text, mood)
        path = self._path(text, mood)               # the model may have changed while fetching
        if not path.exists():                       # the same line in the same mood is never paid for twice
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        audio = np.frombuffer(data[: len(data) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
        if self.rate != 22050:
            n = int(len(audio) * self.rate / 22050)
            audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio)
        audio = np.clip(audio * MOODS.get(mood, MOODS["neutral"])[2], -1.0, 1.0).astype(np.float32)
        return np.concatenate([audio, self.gap])
