"""VIP local voice engine: talk to a virtual patient, fully offline, with barge-in.

    mic ─► Silero VAD (own thread) ─► faster-whisper ─► disclosure gate ─► Ollama (streaming) ─► Piper (per sentence) ─► speakers
              │                                                                                                   ▲
              └──── you start talking while the patient thinks or speaks: playback is flushed, generation is cancelled

Turn-taking: the reply is prepared speculatively after a short pause (--pause-ms) but only played once you have
been quiet for --silence-ms. If you carry on talking, the speculative reply is thrown away and your words are joined.

Run `python main.py --help` for options. See README.md for setup.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import logging
import os
import queue
import re
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import numpy as np

import cloud
import tone
from patient import VOICE_STYLES, Case, Patient, Turn, load_cases

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
WEB_APP = HERE.parent / "nextpatient-mock.html"
SR = 16000            # mic sample rate for VAD and Whisper
FRAME = 512           # 32 ms frames, the size Silero VAD v5 expects at 16 kHz
FRAME_MS = FRAME * 1000 / SR
SILERO_URL = "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
PIPER_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/{lang}/{loc}/{name}/{quality}/{voice}{ext}"
THINKING_MODELS = ("qwen3", "deepseek-r1", "gpt-oss", "magistral", "phi4-reasoning")
FILLERS = {"um", "uh", "erm", "hmm", "mm", "mhm", "ah", "okay", "ok", "right", "so", "well", "let me think", "one moment", "hang on", "uh huh"}
INCOMPLETE = re.compile(r"(\b(and|but|so|or|because|um|uh|erm|the|a|an|my|your|with|about|of|to|if|when|like)|,|\.\.\.|…)\s*$", re.I)
WHISPER_JUNK = {"you", "thank you.", "thanks for watching!", "thank you for watching.", ".", "bye.", "so", "uh"}

log = logging.getLogger("vip")


# ───────────────────────────── model files ─────────────────────────────
def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {dest.name} …", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def ensure_silero() -> Path:
    p = MODELS / "silero_vad.onnx"
    if not p.exists():
        fetch(SILERO_URL, p)
    return p


def ensure_piper_voice(voice: str) -> Path:
    """voice like 'en_GB-alan-medium'. Downloads the .onnx and .onnx.json once."""
    p = MODELS / f"{voice}.onnx"
    loc, name, quality = voice.split("-", 2)
    for ext in (".onnx", ".onnx.json"):
        f = MODELS / f"{voice}{ext}"
        if not f.exists():
            fetch(PIPER_URL.format(lang=loc.split("_")[0], loc=loc, name=name, quality=quality, voice=voice, ext=ext), f)
    return p


# ───────────────────────────── voice activity ─────────────────────────────
class SileroVAD:
    """Silero VAD v5 via onnxruntime (no torch). One call per 512-sample frame, about 1 ms on a laptop CPU."""

    def __init__(self, path: Path):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
        self.sr = np.array(SR, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self.state = np.zeros((2, 1, 128), np.float32)
        self.ctx = np.zeros((1, 64), np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate([self.ctx, frame.reshape(1, -1)], axis=1).astype(np.float32)
        out, self.state = self.sess.run(None, {"input": x, "state": self.state, "sr": self.sr})
        self.ctx = x[:, -64:]
        return float(out[0, 0])


@dataclass
class VADConfig:
    start: float = 0.5          # speech probability to open a turn
    end: float = 0.35           # below this counts as silence
    min_speech_ms: int = 160    # voiced time needed to open a turn
    barge_start: float = 0.8    # stricter while the patient's voice is playing (echo / coughs)
    barge_min_ms: int = 320
    pause_ms: int = 350         # silence after which a reply is prepared speculatively
    silence_ms: int = 900       # silence that ends the turn ("let me finish")
    preroll_ms: int = 300       # audio kept from before speech started
    max_utterance_s: float = 25.0
    echo_tail_ms: int = 500     # half-duplex only: keep ignoring the mic this long after the patient's audio stops


class VADWorker(threading.Thread):
    """Reads mic frames, runs VAD and endpointing, emits events: start, pause(audio), resume, end."""

    def __init__(self, vad: SileroVAD, frames: "queue.Queue[np.ndarray]", emit: Callable[..., None], cfg: VADConfig,
                 agent_audio: threading.Event, muted: threading.Event, barge_in: bool):
        super().__init__(daemon=True, name="vad")
        self.vad, self.frames, self.emit, self.cfg = vad, frames, emit, cfg
        self.agent_audio, self.muted, self.barge_in = agent_audio, muted, barge_in
        self.stop_flag = threading.Event()
        self.release = threading.Event()   # the student pressed Interrupt: listen at once, no echo tail

    def run(self) -> None:
        cfg = self.cfg
        pre: collections.deque[np.ndarray] = collections.deque(maxlen=max(1, int(cfg.preroll_ms / FRAME_MS)))
        in_speech = paused = False
        voiced_ms = silence_ms = 0.0
        resume_run = 0
        buf: list[np.ndarray] = []
        last_voice = time.monotonic()
        deaf_ms = 0.0
        while not self.stop_flag.is_set():
            try:
                frame = self.frames.get(timeout=0.25)
            except queue.Empty:
                continue
            if self.muted.is_set():
                if in_speech:
                    self.emit("end", last_voice)
                in_speech = paused = False; buf = []; pre.clear(); voiced_ms = 0
                self.vad.reset()
                continue
            talking = self.agent_audio.is_set()
            if self.release.is_set():
                self.release.clear()
                deaf_ms = 0.0
            if not self.barge_in:                  # half-duplex: ignore the mic while the patient speaks
                if talking:
                    deaf_ms = cfg.echo_tail_ms
                if talking or deaf_ms > 0:         # and just after, while the room and sound card still carry it
                    if not talking:
                        deaf_ms -= FRAME_MS
                    if in_speech:                  # the student was mid-sentence when the patient started
                        self.emit("end", last_voice)
                    in_speech = paused = False; buf = []; pre.clear(); voiced_ms = 0
                    self.vad.reset()
                    continue
            p = self.vad(frame)
            now = time.monotonic()
            if not in_speech:
                pre.append(frame)
                th, need = (cfg.barge_start, cfg.barge_min_ms) if talking else (cfg.start, cfg.min_speech_ms)
                voiced_ms = voiced_ms + FRAME_MS if p >= th else 0
                if voiced_ms >= need:
                    in_speech, paused, silence_ms, resume_run = True, False, 0.0, 0
                    buf = list(pre); pre.clear(); last_voice = now
                    self.emit("start", now)
                continue
            buf.append(frame)
            if p < cfg.end:
                silence_ms += FRAME_MS; resume_run = 0
                if not paused and silence_ms >= cfg.pause_ms:
                    paused = True
                    self.emit("pause", np.concatenate(buf), last_voice)
                if silence_ms >= cfg.silence_ms:
                    in_speech, voiced_ms = False, 0
                    buf = []
                    self.emit("end", last_voice)
            elif p >= cfg.start:
                resume_run += 1
                if resume_run >= 2:          # 64 ms of clear speech after a pause = still talking
                    last_voice, silence_ms = now, 0.0
                    if paused:
                        paused = False
                        self.emit("resume")
            if in_speech and len(buf) * FRAME_MS / 1000 > cfg.max_utterance_s:
                self.emit("pause", np.concatenate(buf), last_voice)
                self.emit("end", last_voice)
                in_speech, paused, voiced_ms, buf = False, False, 0, []


# ───────────────────────────── audio devices ─────────────────────────────
def pick_device(spec: str | None, kind: str) -> int | None:
    if spec is None or spec == "":
        return None
    import sounddevice as sd
    if spec.isdigit():
        return int(spec)
    for i, d in enumerate(sd.query_devices()):
        if spec.lower() in d["name"].lower() and d[f"max_{kind}_channels"] > 0:
            return i
    raise SystemExit(f"No {kind} device matching '{spec}'. Run with --list-devices.")


class Mic:
    """Microphone to 16 kHz mono 512-sample frames (resamples if the device can't do 16 kHz)."""

    def __init__(self, device: int | None, out: "queue.Queue[np.ndarray]"):
        import sounddevice as sd
        self.out, self.rest = out, np.zeros(0, np.float32)
        try:
            self.rate = SR
            self.stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=FRAME, device=device,
                                         latency="low", callback=self._cb)
        except Exception:
            self.rate = int(sd.query_devices(device, "input")["default_samplerate"])
            self.stream = sd.InputStream(samplerate=self.rate, channels=1, dtype="float32", device=device,
                                         latency="low", callback=self._cb)

    def _cb(self, indata, frames, t, status) -> None:  # PortAudio thread: keep it tiny
        x = indata[:, 0]
        if self.rate != SR:
            n = int(round(len(x) * SR / self.rate))
            x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
        self.rest = np.concatenate([self.rest, x])
        while len(self.rest) >= FRAME:
            self.out.put_nowait(self.rest[:FRAME].copy())
            self.rest = self.rest[FRAME:]

    def start(self) -> None: self.stream.start()
    def close(self) -> None: self.stream.stop(); self.stream.close()


class Player:
    """Speaker output fed from a queue of audio chunks. flush() silences it within one audio block."""
    paused = False          # held, not dropped: playback carries on from the same spot

    def __init__(self, device: int | None, rate: int, on_chunk: Callable[[Any], None], on_drained: Callable[[], None],
                 agent_audio: threading.Event):
        import sounddevice as sd
        self.rate, self.on_chunk, self.on_drained, self.agent_audio = rate, on_chunk, on_drained, agent_audio
        self.q: collections.deque[tuple[np.ndarray, Any]] = collections.deque()
        self.lock = threading.Lock()
        self.cur: np.ndarray | None = None
        self.pos = 0
        self.active = False
        self.stream = sd.OutputStream(samplerate=rate, channels=1, dtype="float32", device=device, latency="low",
                                      callback=self._cb)
        self.stream.start()

    def push(self, audio: np.ndarray, tag: Any = None) -> None:
        with self.lock:
            self.q.append((audio.astype(np.float32, copy=False), tag))

    def flush(self) -> None:
        with self.lock:
            self.q.clear(); self.cur = None; self.pos = 0
            self.active = False
        self.agent_audio.clear()

    def _cb(self, outdata, frames, t, status) -> None:
        outdata.fill(0)
        if self.paused:
            return
        n, started, drained = 0, [], False
        with self.lock:
            while n < frames:
                if self.cur is None:
                    if not self.q:
                        break
                    self.cur, tag = self.q.popleft(); self.pos = 0
                    started.append(tag)
                take = min(frames - n, len(self.cur) - self.pos)
                outdata[n:n + take, 0] = self.cur[self.pos:self.pos + take]
                n += take; self.pos += take
                if self.pos >= len(self.cur):
                    self.cur = None
            if n and not self.active:
                self.active = True
                self.agent_audio.set()
            if not n and self.active and self.cur is None and not self.q:
                self.active, drained = False, True
                self.agent_audio.clear()
        for tag in started:
            self.on_chunk(tag)
        if drained:
            self.on_drained()

    def close(self) -> None: self.stream.stop(); self.stream.close()


# ───────────────────────────── speech to text ─────────────────────────────
class STT:
    PROMPT = "A doctor talking with a patient about their symptoms, medication and history."

    def __init__(self, model: str, threads: int):
        from faster_whisper import WhisperModel
        root = str(MODELS / "whisper")
        try:
            self.m = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=threads, download_root=root,
                                  local_files_only=True)
        except Exception:
            print(f"  downloading Whisper {model} (first run only) …", flush=True)
            self.m = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=threads, download_root=root)
        self.name = model

    def __call__(self, audio: np.ndarray) -> str:
        segs, _ = self.m.transcribe(audio, language="en", beam_size=1, best_of=1, temperature=0.0,
                                    condition_on_previous_text=False, without_timestamps=True, vad_filter=False,
                                    initial_prompt=self.PROMPT)
        segs = [s for s in segs if s.no_speech_prob < 0.6]
        text = " ".join(s.text.strip() for s in segs).strip()
        if text.lower() in WHISPER_JUNK and len(audio) < SR * 1.5:
            return ""
        return text


# ───────────────────────────── text to speech ─────────────────────────────
NOISE = {"guarded": 0.55, "grave": 0.55, "anxious": 0.85, "upset": 0.85}   # more variation when agitated


class PiperTTS:
    def __init__(self, voice: str, speed: float = 1.0):
        from piper import PiperVoice, SynthesisConfig
        self._cfg = SynthesisConfig
        self.voice = PiperVoice.load(str(ensure_piper_voice(voice)))
        self.rate = self.voice.config.sample_rate
        self.speed, self.name = speed, voice
        self.gap = np.zeros(int(self.rate * 0.12), np.float32)

    def __call__(self, text: str, mood: str = "neutral") -> np.ndarray:
        pitch, tempo, gain = VOICE_STYLES.get(mood, VOICE_STYLES["neutral"])
        # resampling below raises pitch and tempo together, so the length scale cancels out the extra tempo
        cfg = self._cfg(length_scale=pitch / (tempo * self.speed), noise_scale=NOISE.get(mood, 0.667), noise_w_scale=0.8)
        chunks = [c.audio_float_array for c in self.voice.synthesize(text, cfg)]
        if not chunks:
            return self.gap
        audio = np.concatenate(chunks)
        if pitch != 1.0:
            audio = np.interp(np.arange(0, len(audio), pitch), np.arange(len(audio)), audio)
        audio = np.clip(audio * gain, -1.0, 1.0).astype(np.float32)
        return np.concatenate([audio, self.gap])


def voice_for(case: Case, default: str) -> tuple[str, float]:
    if case.tts.get("voice"):
        return case.tts["voice"], float(case.tts.get("speed") or 1.0)
    if case.pitch < 0.95:
        return "en_GB-northern_english_male-medium", 1.0
    if case.pitch > 1.1:
        return "en_GB-jenny_dioco-medium", 1.04
    return default, 1.0


# ───────────────────────────── LLM (Ollama) ─────────────────────────────
class Ollama:
    def __init__(self, host: str, model: str, cpu_only: bool, num_ctx: int):
        import httpx
        self.model, self.cpu_only, self.num_ctx = model, cpu_only, num_ctx
        self.http = httpx.AsyncClient(base_url=host, timeout=httpx.Timeout(120.0, connect=5.0))

    def _payload(self, messages: list[dict], stream: bool, num_predict: int) -> dict:
        opts: dict[str, Any] = {"temperature": 0.6, "top_p": 0.9, "repeat_penalty": 1.1, "num_ctx": self.num_ctx,
                                "num_predict": num_predict}
        if self.cpu_only:
            opts["num_gpu"] = 0
        p: dict[str, Any] = {"model": self.model, "messages": messages, "stream": stream, "keep_alive": "30m",
                             "options": opts}
        if self.model.lower().startswith(THINKING_MODELS):
            p["think"] = False
        return p

    async def check(self) -> None:
        try:
            r = await self.http.get("/api/tags")
        except Exception as e:
            raise SystemExit(f"Can't reach Ollama at {self.http.base_url} ({e}). Start it with:  ollama serve") from None
        names = [m["name"] for m in r.json().get("models", [])]
        if not any(n == self.model or n.split(":")[0] == self.model for n in names):
            raise SystemExit(f"Ollama model '{self.model}' not found. Pull it with:  ollama pull {self.model}\n"
                             f"Installed: {', '.join(names) or 'none'}")

    async def warm(self, system: str) -> float:
        """Loads the model and caches the system prompt, so the first real turn is fast."""
        t = time.perf_counter()
        await self.http.post("/api/chat", json=self._payload(
            [{"role": "system", "content": system}, {"role": "user", "content": "[NOTE: say hello]"}], False, 1))
        return time.perf_counter() - t

    async def on_gpu(self) -> bool:
        """True if Ollama has the model (at least partly) in GPU memory."""
        try:
            r = await self.http.get("/api/ps")
            return any(m.get("name", "").split(":")[0] == self.model.split(":")[0] and m.get("size_vram", 0) > 0
                       for m in r.json().get("models", []))
        except Exception:
            return False

    async def stream(self, messages: list[dict], num_predict: int = 90) -> AsyncIterator[str]:
        async with self.http.stream("POST", "/api/chat", json=self._payload(messages, True, num_predict)) as r:
            if r.status_code != 200:
                raise RuntimeError(f"Ollama error {r.status_code}: {(await r.aread()).decode(errors='replace')[:200]}")
            async for line in r.aiter_lines():
                if not line:
                    continue
                j = json.loads(line)
                if j.get("error"):
                    raise RuntimeError(j["error"])
                delta = (j.get("message") or {}).get("content") or ""
                if delta:
                    yield delta
                if j.get("done"):
                    return
        # leaving the `async with` early (cancellation) closes the connection, and Ollama stops generating


# ───────────────────────────── sentence chunking ─────────────────────────────
STAGE = re.compile(r"\*[^*]*\*|\([^)]*\)|\[[^\]]*\]|<think>.*?</think>", re.S)
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")


def clean(s: str, name: str) -> str:
    s = STAGE.sub(" ", s)
    s = EMOJI.sub("", s)
    s = re.sub(rf"^\s*({re.escape(name)}|patient)\s*:\s*", "", s, flags=re.I)
    s = s.replace('"', "").replace("“", "").replace("”", "")
    return re.sub(r"\s+", " ", s).strip()


class Chunker:
    """Turns a token stream into speakable sentences. The first chunk may be a clause, so audio starts sooner."""
    END = re.compile(r"[.!?…]+[\"'”’)]*\s")
    # small models sometimes copy the hidden instructions into their reply; nothing from there on is speech
    LEAK = re.compile(r"\[|\(\s*(?i:note)\b|\bNOTE\b|\bDoctor\s*:|\b(?i:inside you think)\b")

    def __init__(self, name: str):
        self.buf, self.first, self.name = "", True, name
        self.leaked = False

    def feed(self, delta: str) -> list[str]:
        if self.leaked:
            return []
        self.buf += delta
        if (leak := self.LEAK.search(self.buf)):
            self.buf, self.leaked = self.buf[:leak.start()], True
        out = []
        while (m := self.END.search(self.buf)):
            out.append(self.buf[:m.end()]); self.buf = self.buf[m.end():]
        if self.first and not out and len(self.buf) >= 48:
            i = max(self.buf.rfind(", "), self.buf.rfind("; "), self.buf.rfind(" - "))
            if i >= 20:
                out.append(self.buf[:i + 1]); self.buf = self.buf[i + 1:]
        out = [c for c in (clean(s, self.name) for s in out) if c]
        if out:
            self.first = False
        return out

    def flush(self) -> list[str]:
        s, self.buf = clean(self.buf, self.name), ""
        return [s] if s else []


# ───────────────────────────── a single patient reply ─────────────────────────────
@dataclass
class Reply:
    audio: np.ndarray | None = None          # None for typed input
    sound: Any = None                        # how it was said, only measured with coaching on
    tone: str = ""
    text: str = ""                           # what the student said
    t_voice: float = 0.0                     # when the student stopped speaking
    committed: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None
    turn: Turn | None = None
    sentences: list[str] = field(default_factory=list)
    spoken: set[int] = field(default_factory=set)
    pending: list[tuple[np.ndarray, Any]] = field(default_factory=list)
    carry: bool = False                      # if cancelled by new speech, join this audio with the next utterance
    produced: bool = False                   # LLM and TTS finished
    drained: asyncio.Event = field(default_factory=asyncio.Event)
    interrupted: bool = False
    m: dict[str, float] = field(default_factory=dict)


# ───────────────────────────── the engine ─────────────────────────────
class Engine:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.loop: asyncio.AbstractEventLoop | None = None
        self.events: asyncio.Queue = asyncio.Queue()
        self.agent_audio, self.muted = threading.Event(), threading.Event()
        self.clients: set[Any] = set()
        self.patient: Patient | None = None
        self.history: list[dict] = []
        self.tts: PiperTTS | None = None
        self.voices: dict[str, PiperTTS] = {}
        self.player: Player | None = None
        self.vad_worker: VADWorker | None = None
        self.coach = False                     # the student agreed to have their tone noticed
        self.tone = tone.Tone()
        self.budget: cloud.Budget | None = None
        self.eleven: cloud.ElevenLabs | None = None
        self.spec: Reply | None = None         # reply being prepared while the student may still be talking
        self.reply: Reply | None = None        # committed reply (thinking or speaking)
        self.carry_audio: np.ndarray | None = None
        self.listening = False
        self.metrics: list[dict] = []

    # ---- output to terminal and browser ----
    def send(self, msg: dict) -> None:
        if self.clients:
            data = json.dumps(msg)
            for ws in list(self.clients):
                asyncio.ensure_future(self._safe_send(ws, data))

    @staticmethod
    async def _safe_send(ws: Any, data: str) -> None:
        try:
            await ws.send(data)
        except Exception:
            pass

    def status(self, s: str) -> None:
        self.send({"type": "status", "s": s})

    # ---- loading ----
    async def load(self) -> None:
        a = self.args
        print("VIP voice engine: loading models (CPU)…", flush=True)
        t = time.perf_counter()
        self.vad = SileroVAD(ensure_silero())
        self.stt = STT(a.whisper, a.stt_threads)
        self.llm = None if a.mode == "scripted" else Ollama(a.ollama, a.model, a.cpu_only, a.num_ctx)
        if not a.local:
            cloud.load_env()
            self.budget = cloud.Budget()
        use_openai = bool(self.budget and self.llm and cloud.openai_key())
        where = "CPU"
        if self.llm:
            try:
                await self.llm.check()
                await self.llm.warm("You are a patient.")      # loads the model so we can see where it runs
                gpu = await self.llm.on_gpu()
                where = "GPU" if gpu else "CPU"
            except (Exception, SystemExit) as e:
                if not use_openai:
                    raise
                print(f"  no local backup model: {e}", flush=True)
                self.llm, gpu = None, False
            if a.mode == "auto":                               # hybrid asks a cloud model least often
                a.mode = "llm" if gpu and not use_openai else "hybrid"
        if use_openai:
            self.llm = cloud.CloudLLM(cloud.openai_key(), a.openai_model, self.llm, self.budget)
        if self.budget and cloud.eleven_key():
            self.eleven = await asyncio.to_thread(cloud.ElevenLabs, cloud.eleven_key(), self.budget)
        llm = (f"OpenAI {a.openai_model}, backup {a.model} on {where}, mode {a.mode}" if use_openai
               else f"{a.model} on {where}, mode {a.mode}" if self.llm else "off (scripted)")
        print(f"  ready in {time.perf_counter() - t:.1f}s · STT whisper {a.whisper} int8 · LLM {llm} · "
              f"TTS {'ElevenLabs, backup Piper' if self.eleven else 'Piper'}", flush=True)
        if use_openai or self.eleven:
            print(f"  cloud is on: what is said leaves this computer (--local turns it off). {self.budget.summary()}",
                  flush=True)
        if self.llm and a.mode == "hybrid":
            print("  hybrid: fact answers use the case's own words (fast); the LLM handles everything else", flush=True)

    def voice(self, case: Case) -> PiperTTS:
        name, speed = voice_for(case, self.args.voice)
        key = f"{name}@{speed}"
        if key not in self.voices:
            self.voices[key] = PiperTTS(name, speed)
        if not self.eleven:
            return self.voices[key]
        chosen = self.eleven.voice_for(case.id, case.sex, case.age)
        return cloud.ElevenVoice(self.eleven, chosen, self.voices[key], case.id)

    def set_pause(self, on: bool) -> None:
        """The student paused: stop listening, drop a half-heard question and hold the patient's voice."""
        if on:
            self.cancel_spec()
            self.carry_audio = None
            self.muted.set()
        else:
            self.muted.clear()
        if self.player:
            self.player.paused = on

    # ---- session lifecycle ----
    async def start_session(self, case: Case) -> None:
        await self.stop_session(say_bye=False)
        self.set_pause(False)
        self.patient = Patient(case)
        self.tone = tone.Tone()
        if self.budget:
            self.budget.new_session()                          # the per-consultation limits start again
        self.history = [{"role": "system", "content": self.patient.system_prompt(opening=True)}]
        self.tts = await asyncio.to_thread(self.voice, case)
        if self.player is None or self.player.rate != self.tts.rate:
            if self.player:
                self.player.close()
            self.player = Player(self.out_dev, self.tts.rate, self._on_chunk, self._on_drained, self.agent_audio)
        self.metrics = []
        print(f"\n— {case.name} ({case.age}, {case.job}) comes in. Voice {self.tts.name}. "
              f"{'Type your questions.' if self.args.text else 'Just talk; interrupt any time.'} —", flush=True)
        if self.llm:
            w = await self.llm.warm(self.history[0]["content"])
            log.info("LLM warm-up %.1fs", w)
        self.listening = True
        self.send({"type": "session", "case": case.id})
        await self.say_scripted(case.lines["open"])   # already part of the system prompt, so not added to history

    async def stop_session(self, say_bye: bool = True) -> None:
        self.listening = False
        self.set_pause(False)
        self.cancel_spec()
        if self.reply and self.reply.task and not self.reply.task.done():
            self.reply.task.cancel()
        if self.player:
            self.player.flush()
        if say_bye and self.patient:
            await self.say_scripted(self.patient.case.lines["bye"], show=False)   # the browser shows it itself
        if self.metrics:
            tot = [m["total_ms"] for m in self.metrics if "total_ms" in m]
            if tot:
                print(f"  latency over {len(tot)} turns: median {int(np.median(tot))} ms, worst {int(max(tot))} ms", flush=True)

    async def say_scripted(self, text: str, show: bool = True) -> None:
        """Speak a fixed line (greeting, goodbye) without the LLM."""
        assert self.tts and self.patient
        r = Reply(text="", t_voice=time.monotonic())
        r.committed.set()
        r.sentences = [text]
        p = self.patient                      # greetings and goodbyes carry the patient's manner too
        mood = ("upset" if p.case.judge and p.trust < 25 else "anxious" if p.case.reassure
                else "guarded" if p.mood == "guarded" else "neutral")
        feel = {"feel": "judged" if mood == "upset" else "early"} if hasattr(self.tts, "cached") else {}
        audio = await asyncio.to_thread(self.tts, text, mood, **feel)
        self.reply = r
        self._out(r, audio, 0)
        r.produced = True
        print(f"  {self.patient.case.first}: {text}", flush=True)
        if show:
            self.send({"type": "done", "text": text, "interrupted": False, "notes": []})

    # ---- VAD events ----
    def emit_threadsafe(self, *ev: Any) -> None:
        assert self.loop
        self.loop.call_soon_threadsafe(self.events.put_nowait, ev)

    async def event_loop(self) -> None:
        while True:
            ev = await self.events.get()
            if not self.listening:
                continue
            kind = ev[0]
            if kind == "start":
                self.on_speech_start()
            elif kind == "pause":
                self.on_pause(ev[1], ev[2])
            elif kind == "resume":
                self.cancel_spec()
            elif kind == "end":
                self.on_end()

    def on_speech_start(self) -> None:
        self.status("hearing")
        self.barge_in()
        if self.spec:
            if self.spec.carry and self.spec.audio is not None:
                self.carry_audio = self.spec.audio      # they kept going after "and…": join the two parts
            self.cancel_spec()

    def barge_in(self) -> None:
        r = self.reply
        if r and r.task and not r.task.done():
            r.interrupted = True
            if self.player:
                self.player.flush()
            r.task.cancel()
            self.send({"type": "interrupted"})
            print("  [interrupted]", flush=True)
        elif r and self.player and self.player.active:   # a scripted line (greeting) is playing
            self.player.flush()

    def interrupt(self) -> None:
        """The student pressed Interrupt: the patient stops talking and listens. Works on open speakers too."""
        if not self.listening:
            return
        r = self.reply
        speaking = bool((self.player and self.player.active) or (r and r.task and not r.task.done()))
        if not speaking:
            return
        self.cancel_spec()
        was_reply = bool(r and r.task and not r.task.done())
        self.barge_in()
        if not was_reply:                          # a greeting was cut off
            self.send({"type": "interrupted"})
        if self.vad_worker:
            self.vad_worker.release.set()
        self.status("listening")

    def cancel_spec(self) -> None:
        if self.spec and self.spec.task and not self.spec.task.done():
            self.spec.task.cancel()
        self.spec = None

    def on_pause(self, audio: np.ndarray, t_voice: float) -> None:
        self.cancel_spec()
        if self.carry_audio is not None:
            audio = np.concatenate([self.carry_audio, audio])
        r = Reply(audio=audio, t_voice=t_voice)
        r.m["pause"] = time.monotonic()
        r.task = asyncio.create_task(self.run_reply(r))
        self.spec = r

    def on_end(self) -> None:
        if self.spec:
            self.spec.m["end"] = time.monotonic()
            self.spec.committed.set()
        else:
            self.status("listening")

    async def typed(self, text: str) -> None:
        """Text fallback: a typed question goes through the same pipeline, minus STT."""
        if not self.listening or not text.strip():
            return
        self.barge_in()
        self.cancel_spec()
        r = Reply(text=text.strip(), t_voice=time.monotonic())
        r.m["end"] = r.t_voice
        r.committed.set()
        r.task = asyncio.create_task(self.run_reply(r))
        self.spec = r

    # ---- one reply: STT → gate → LLM → TTS → speakers ----
    async def run_reply(self, r: Reply) -> None:
        assert self.patient and self.tts
        p = self.patient
        try:
            if r.audio is not None:
                t = time.perf_counter()
                r.text = await asyncio.to_thread(self.stt, r.audio)
                r.m["stt_ms"] = (time.perf_counter() - t) * 1000
                if not r.text or r.text.lower().strip(" .,!?") in FILLERS:
                    await r.committed.wait()        # thinking aloud or noise: the patient just waits
                    self._release(r, spoke=False)
                    return
                if INCOMPLETE.search(r.text):
                    r.carry = True
                    await r.committed.wait()
                    await asyncio.sleep(self.args.hold_ms / 1000)   # "and…" usually means more is coming
                    r.carry = False
            if self.coach and r.audio is not None:
                r.sound = await asyncio.to_thread(tone.measure, r.audio, r.text)
                r.tone = self.tone.label(r.sound)
            turn = p.evaluate(r.text, r.tone)
            r.turn = turn
            user_msg = {"role": "user", "content": p.turn_message(turn)}
            mood = turn.voice
            synth_q: asyncio.Queue[str | None] = asyncio.Queue()
            children = [asyncio.create_task(self._synth_worker(r, synth_q, mood)),
                        asyncio.create_task(self._commit(r, user_msg))]
            try:
                t_llm = time.perf_counter()
                use_llm = self.llm is not None and not turn.exact and not p.case.scripted and (
                    self.args.mode == "llm" or (self.args.mode == "hybrid" and turn.kind != "facts"))
                if use_llm:
                    chunker = Chunker(p.case.first)
                    first, spoke, blocked = True, False, False
                    if turn.remark:                      # what the patient noticed comes from the case, not the model
                        ch = Chunker(p.case.first)
                        for s in ch.feed(turn.remark + " ") + ch.flush():
                            synth_q.put_nowait(s)

                    def say(sentences: list[str]) -> None:
                        nonlocal spoke, blocked
                        for s in sentences:
                            if not blocked and not p.grounded(s, turn):
                                blocked = True            # nothing after an invented claim is trusted either
                                print(f"  (not said, the case doesn't support it: {s!r})", flush=True)
                            if not blocked:
                                synth_q.put_nowait(s)
                                spoke = True

                    async for delta in self.llm.stream(self.history + [user_msg], self.args.max_tokens):
                        if first:
                            r.m["llm_first_ms"] = (time.perf_counter() - t_llm) * 1000; first = False
                        say(chunker.feed(delta))
                    say(chunker.flush())
                    if not spoke:                        # the whole reply was unusable: use the case's own words
                        ch = Chunker(p.case.first)
                        for s in ch.feed(turn.answer + " ") + ch.flush():
                            synth_q.put_nowait(s)
                else:
                    r.m["llm_first_ms"] = 0.0
                    ch = Chunker(p.case.first)           # sentence by sentence: faster start, precise barge-in
                    for s in ch.feed(turn.scripted + " ") + ch.flush():
                        synth_q.put_nowait(s)
                synth_q.put_nowait(None)
                await asyncio.gather(*children)
            finally:
                for c in children:
                    c.cancel()
            r.produced = True
            if not r.sentences:
                self._release(r, spoke=False)
                return
            if self.player and not self.player.active and not self.player.q:
                r.drained.set()
            await r.drained.wait()
            self._finish(r)
        except asyncio.CancelledError:
            if r.committed.is_set() and r.turn and r is self.reply:
                self._finish(r)          # interrupted: keep only what was actually said aloud
            raise
        except Exception as e:  # keep the engine alive if one turn fails (e.g. Ollama restarted)
            log.exception("reply failed")
            self.send({"type": "error", "message": f"Patient engine error: {e}"})
            self._release(r, spoke=False)

    async def _commit(self, r: Reply, user_msg: dict) -> None:
        """Waits until the student has really finished, then makes this reply official."""
        await r.committed.wait()
        assert self.patient and r.turn
        if self.spec is r:
            self.spec = None
        self.carry_audio = None
        self.reply = r
        self.patient.apply(r.turn)
        if self.coach:
            self.tone.learn(r.sound, r.tone)
        self.history.append(user_msg)
        print(f"\n  You: {r.text}", flush=True)
        self.send({"type": "user", "text": r.text})
        self.send({"type": "state", **self.patient.state_dict(), "delta": r.turn.delta,
                   "revealed": [f.id for f in r.turn.revealed], "notes": r.turn.notes,
                   "manner": r.turn.manner})
        if r.turn.manner:
            print(f"  (came across as: {r.turn.manner})", flush=True)
        self.status("thinking")
        for audio, tag in r.pending:
            self._out(r, audio, tag)
        r.pending.clear()

    async def _synth_worker(self, r: Reply, q: "asyncio.Queue[str | None]", mood: str) -> None:
        assert self.tts
        cached = getattr(self.tts, "cached", None)
        while (s := await q.get()) is not None:
            extra = {"feel": r.turn.feel, "follow": bool(r.sentences)} if cached and r.turn else {}   # cloud voices only
            if cached and not cached(s, mood, **extra):
                await r.committed.wait()     # don't pay for a draft that is thrown away if the student carries on
            t = time.perf_counter()
            audio = await asyncio.to_thread(self.tts, s, mood, **extra)
            if not r.sentences:
                r.m["tts_first_ms"] = (time.perf_counter() - t) * 1000
            idx = len(r.sentences)
            r.sentences.append(s)
            if r.committed.is_set() and self.reply is r:
                self._out(r, audio, idx)
            else:
                r.pending.append((audio, idx))

    def _out(self, r: Reply, audio: np.ndarray, idx: int) -> None:
        if self.player:
            self.player.push(audio, (id(r), idx))

    def _on_chunk(self, tag: Any) -> None:  # audio thread
        if self.loop and tag:
            self.loop.call_soon_threadsafe(self._chunk_started, tag)

    def _chunk_started(self, tag: tuple[int, int]) -> None:
        r = self.reply
        if not r or id(r) != tag[0] or tag[1] in r.spoken:
            return
        r.spoken.add(tag[1])
        if tag[1] == 0 and "end" in r.m:
            r.m["total_ms"] = (time.monotonic() - r.t_voice) * 1000
        self.status("speaking")
        if r.task:                    # scripted lines (greeting) are sent whole by say_scripted
            self.send({"type": "say", "text": r.sentences[tag[1]]})

    def _on_drained(self) -> None:  # audio thread
        if self.loop:
            self.loop.call_soon_threadsafe(self._drained)

    def _drained(self) -> None:
        r = self.reply
        if r and r.produced:
            r.drained.set()
            if not r.task:            # scripted line finished
                self.status("listening")

    def _release(self, r: Reply, spoke: bool) -> None:
        if self.spec is r:
            self.spec = None
        if not spoke and r.committed.is_set():
            self.status("listening")

    def _finish(self, r: Reply) -> None:
        assert self.patient and r.turn
        said = [r.sentences[i] for i in sorted(r.spoken) if i < len(r.sentences)]
        text = " ".join(said) + (" —" if r.interrupted and said else "")
        if r.interrupted and not said:
            text = "(interrupted before answering)"
        self.history.append({"role": "assistant", "content": text})
        if self.args.history_turns and len(self.history) > 1 + 2 * self.args.history_turns:
            self.history = self.history[:1] + self.history[-2 * self.args.history_turns:]
        m = {k: round(v) for k, v in r.m.items() if k.endswith("_ms")}
        if "end" in r.m and "pause" in r.m:
            m["endpoint_ms"] = round((r.m["end"] - r.t_voice) * 1000)
        if "total_ms" in m:           # only turns where the patient actually started speaking
            self.metrics.append(m)
        name = self.patient.case.first
        print(f"  {name}: {text}", flush=True)
        print("  ⏱  " + " · ".join(f"{k[:-3]} {v} ms" for k, v in m.items()) +
              f"   trust {self.patient.trust} ({self.patient.mood})", flush=True)
        self.send({"type": "done", "text": text, "interrupted": r.interrupted, "notes": r.turn.notes})
        self.send({"type": "metrics", **m})
        if self.reply is r and not r.interrupted:
            self.status("listening")

    # ---- browser bridge ----
    async def ws_handler(self, ws: Any) -> None:
        self.clients.add(ws)
        try:
            async for raw in ws:
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                t = msg.get("type")
                if t == "hello":
                    await ws.send(json.dumps({"type": "ready", "stt": f"whisper {self.args.whisper}",
                                              "llm": getattr(self.llm, "model", "scripted"),
                                              "tts": "ElevenLabs" if self.eleven else "Piper",
                                              "barge_in": not self.args.no_barge_in}))
                elif t == "start" and isinstance(msg.get("case"), dict):
                    await self.start_session(Case.from_json(msg["case"]))
                elif t == "text":
                    await self.typed(str(msg.get("text", "")))
                elif t == "mute":
                    (self.muted.set if msg.get("on") else self.muted.clear)()
                elif t == "cue" and self.patient and self.listening:
                    if self.patient.cue(str(msg.get("kind"))):
                        self.send({"type": "trust", "trust": self.patient.trust})
                        print(f"  (the patient noticed: {msg.get('kind')}, trust {self.patient.trust})", flush=True)
                elif t == "coach":
                    self.coach = bool(msg.get("on"))
                    if not self.coach:
                        self.tone = tone.Tone()          # forget what was learned
                elif t == "interrupt":
                    self.interrupt()
                elif t == "pause":
                    self.set_pause(bool(msg.get("on")))
                elif t == "end":
                    await self.stop_session(say_bye=True)
        finally:
            self.clients.discard(ws)

    def process_request(self, connection: Any, request: Any) -> Any:
        """Serves the web app at / so one command gives you the whole thing."""
        from websockets.datastructures import Headers
        from websockets.http11 import Response
        path = request.path.split("?")[0]
        if path == "/ws":
            return None
        if path in ("/", "/index.html") and WEB_APP.exists():
            body = WEB_APP.read_bytes()
            return Response(200, "OK", Headers([("Content-Type", "text/html; charset=utf-8"),
                                                ("Content-Length", str(len(body))), ("Cache-Control", "no-store")]), body)
        return connection.respond(404, "Not found\n")

    # ---- run ----
    async def run(self) -> None:
        a = self.args
        self.loop = asyncio.get_running_loop()
        await self.load()
        self.out_dev = pick_device(a.output_device, "output")
        if not a.text and not a.no_barge_in and not getattr(a, "barge_in", False):
            import sounddevice as sd
            name = sd.query_devices(self.out_dev, "output")["name"]
            if "speaker" in name.lower():          # no echo cancellation: open speakers would interrupt the patient
                a.no_barge_in = True
                print(f"  playing through '{name}': voice interruptions are off so the patient can't hear itself.\n"
                      "  Plug in headphones and restart to interrupt by voice (or force it with --barge-in).", flush=True)
        frames: "queue.Queue[np.ndarray]" = queue.Queue()
        mic = None
        if not a.text:
            mic = Mic(pick_device(a.input_device, "input"), frames)
            cfg = VADConfig(pause_ms=a.pause_ms, silence_ms=a.silence_ms)
            self.vad_worker = VADWorker(self.vad, frames, self.emit_threadsafe, cfg, self.agent_audio, self.muted,
                                        not a.no_barge_in)
            self.vad_worker.start()
            mic.start()
        tasks = [asyncio.create_task(self.event_loop())]
        server = None
        if not a.no_web:
            from websockets.asyncio.server import serve
            origins = [None, "null", f"http://127.0.0.1:{a.port}", f"http://localhost:{a.port}"]
            server = await serve(self.ws_handler, a.host, a.port, origins=origins, process_request=self.process_request,
                                 max_size=2 ** 22)
            print(f"  web app: http://{a.host}:{a.port}  (or open nextpatient-mock.html; it connects automatically)",
                  flush=True)
        if a.case:
            cases = load_cases(a.cases)
            if a.case not in cases:
                raise SystemExit(f"Unknown case '{a.case}'. Available: {', '.join(cases)}")
            await self.start_session(cases[a.case])
        elif server:
            print("  waiting for the browser: pick a patient and press 'Call in'", flush=True)
        if a.text:
            tasks.append(asyncio.create_task(self.read_terminal()))
        try:
            await asyncio.gather(*tasks)
        finally:
            if mic:
                mic.close()
            if server:
                server.close()

    async def read_terminal(self) -> None:
        print("  (type a question and press Enter; 'quit' to stop)", flush=True)
        while True:
            line = await asyncio.to_thread(sys.stdin.readline)
            if not line or line.strip().lower() in ("quit", "exit"):
                await self.stop_session(say_bye=True)
                await asyncio.sleep(2.5)
                os._exit(0)
            await self.typed(line)


# ───────────────────────────── scripted evaluation (no audio) ─────────────────────────────
NUM = re.compile(r"\b\d+\b|\b(?:two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|forty|fifty|sixty)\b", re.I)


def numbers(s: str) -> set[str]:
    return {m.group(0).lower() for m in NUM.finditer(s)}


async def run_script(args: argparse.Namespace) -> None:
    """Replays questions from a file through the gate and the LLM and checks every reply:
    held-back facts must not leak, and numbers must come from facts the patient has told."""
    cases = load_cases(args.cases)
    p = Patient(cases[args.case])
    if args.mode == "auto":
        args.mode = "llm"          # the script evaluates the LLM's phrasing unless you ask for hybrid/scripted
    llm = None if args.mode == "scripted" else Ollama(args.ollama, args.model, args.cpu_only, args.num_ctx)
    if llm:
        await llm.check()
        w = await llm.warm(p.system_prompt())
        print(f"warm-up {w:.1f}s")
    history = [{"role": "system", "content": p.system_prompt(opening=True)}]
    lines = [l.strip() for l in Path(args.script).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    issues, firsts, totals = 0, [], []
    for q in lines:
        turn = p.evaluate(q)
        msg = {"role": "user", "content": p.turn_message(turn)}
        t = time.perf_counter(); first = None; reply = ""
        if llm and not turn.exact and not p.case.scripted and (args.mode == "llm" or turn.kind != "facts"):
            ch = Chunker(p.case.first)
            async for d in llm.stream(history + [msg], args.max_tokens):
                first = first or (time.perf_counter() - t)
                reply += d
            reply = " ".join(ch.feed(reply + " ") + ch.flush())
        else:
            reply, first = turn.scripted, 0.0
        total = time.perf_counter() - t
        p.apply(turn)
        history += [msg, {"role": "assistant", "content": reply}]
        told = " ".join(f.says for f in p.case.facts if p.states.get(f.id) == "told") + " " + p.case.lines["open"]
        flags = []
        for f in turn.hold:                                  # a held-back fact's numbers must not appear
            if numbers(reply) & (numbers(f.says) - numbers(f.hides or "")):
                flags.append(f"LEAK {f.id}")
        for n in numbers(reply) - numbers(told + " " + q):  # numbers must come from the case, not the LLM
            flags.append(f"new number '{n}'")
        issues += bool(flags)
        firsts.append(first * 1000); totals.append(total * 1000)
        print(f"\nYou: {q}\n{p.case.first}: {reply}\n   gate: {turn.kind} share={[f.id for f in turn.share]} "
              f"hold={[f.id for f in turn.hold]} trust={p.trust} · first token {first * 1000:.0f} ms · "
              f"full reply {total * 1000:.0f} ms" + (f"   ⚠ {', '.join(flags)}" if flags else ""))
    told = [f for f in p.case.facts if p.states.get(f.id) == "told"]
    print(f"\n{len(lines)} turns · {len(told)}/{len(p.case.facts)} facts uncovered · {issues} turn(s) flagged · "
          f"median first token {np.median(firsts):.0f} ms · median full reply {np.median(totals):.0f} ms")


# ───────────────────────────── CLI ─────────────────────────────
def main() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="VIP local voice patient (offline STT + LLM + TTS with barge-in)")
    ap.add_argument("--case", help="start this patient right away in the terminal (klaus, ingrid, jonas)")
    ap.add_argument("--text", action="store_true", help="type instead of speaking (text fallback)")
    ap.add_argument("--script", help="replay questions from a file and check the replies (no audio)")
    ap.add_argument("--mode", choices=["auto", "llm", "hybrid", "scripted"], default="auto",
                    help="llm: LLM phrases every reply; hybrid: fact answers use the case's own words (fastest), "
                         "LLM handles the rest; scripted: no LLM; auto: llm if Ollama runs on a GPU, else hybrid")
    ap.add_argument("--model", default=os.environ.get("VIP_MODEL", "gemma3:4b"), help="Ollama model")
    ap.add_argument("--openai-model", default=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
                    help="used when OPENAI_API_KEY is set (see .env.example)")
    ap.add_argument("--local", action="store_true", help="ignore cloud keys: nothing leaves this computer")
    ap.add_argument("--ollama", default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
    ap.add_argument("--cpu-only", action="store_true", help="keep the LLM off the GPU (num_gpu=0)")
    ap.add_argument("--num-ctx", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=90, help="cap on reply length")
    ap.add_argument("--history-turns", type=int, default=24, help="exchanges kept in the LLM context")
    ap.add_argument("--whisper", default="tiny.en", help="tiny.en (fastest) or base.en (more accurate, ~0.4 s slower)")
    ap.add_argument("--stt-threads", type=int, default=max(2, (os.cpu_count() or 4) // 2), help="defaults to the number of physical cores")
    ap.add_argument("--cases", default=str(HERE / "cases.json"), help="case file for --case and --script")
    ap.add_argument("--voice", default="en_GB-alan-medium", help="default Piper voice for custom patients")
    ap.add_argument("--silence-ms", type=int, default=900, help="quiet time that ends your turn")
    ap.add_argument("--pause-ms", type=int, default=250, help="quiet time after which a reply is prepared")
    ap.add_argument("--hold-ms", type=int, default=700, help="extra wait when you trail off with 'and…'")
    ap.add_argument("--barge-in", action="store_true", help="allow voice interruptions even on open speakers")
    ap.add_argument("--no-barge-in", action="store_true", help="ignore the mic while the patient speaks (laptop speakers)")
    ap.add_argument("--input-device", help="mic index or name part (see --list-devices)")
    ap.add_argument("--output-device", help="speaker index or name part")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-web", action="store_true", help="don't start the browser bridge")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return
    try:
        if args.script:
            if not args.case:
                raise SystemExit("--script needs --case")
            asyncio.run(run_script(args))
        else:
            asyncio.run(Engine(args).run())
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
