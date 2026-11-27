"""Axel voice server: Pipecat pipeline + wake word. Started by the desktop app (desktop/), which loads web/notch.html from it."""

import asyncio
import functools
import os
import threading

import pipecat.services.kokoro.tts as kokoro_mod
import pipecat.services.piper.tts as piper_mod
import pipecat.services.whisper.stt as whisper_mod
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import InterruptionFrame, TTSAudioRawFrame, TTSStoppedFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner import run as pipecat_run
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.kokoro.tts import KokoroTTSService
from pipecat.services.ollama.llm import OLLamaLLMService
from pipecat.services.piper.tts import PiperTTSService
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.workers.runner import WorkerRunner

import pc
from guard import ConfirmGate
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import TransportParams

# Knobs: swap models without touching code.
LLM_MODEL = os.getenv("AXEL_LLM", "qwen3.5:2b")
STT_MODEL = os.getenv("AXEL_STT", "small.en")
STT_DEVICE = os.getenv("AXEL_STT_DEVICE", "cuda")  # GTX 1050: 0.4s vs 3.3s on CPU; fits next to the LLM
# Switch voices with AXEL_TTS=kokoro (default, human-sounding) or AXEL_TTS=piper (instant, robotic).
TTS = os.getenv("AXEL_TTS", "kokoro")  # "kokoro": human-sounding, ~0.6-1s to first word | "piper": robotic, instant
VOICE = os.getenv("AXEL_VOICE", "en_US-lessac-medium" if TTS == "piper" else "af_heart")


# Services reload their models on every session (~3.5s for Whisper + Piper), which makes
# the notch hotkey feel dead. Load each model once per process and share it.
whisper_mod.WhisperModel = functools.cache(whisper_mod.WhisperModel)
piper_mod.PiperVoice.load = functools.cache(piper_mod.PiperVoice.load)
kokoro_mod.Kokoro = functools.cache(kokoro_mod.Kokoro)


def make_stt():
    return WhisperSTTService(
        device=STT_DEVICE,
        compute_type="int8",
        settings=WhisperSTTService.Settings(model=STT_MODEL, language=Language.EN),
    )


def word_times(text: str, start: float, duration: float) -> list[tuple[str, float]]:
    """Spread a sentence's audio duration over its words, weighted by length (+ a pause after punctuation).
    ponytail: proportional estimate, not real alignment; use Piper phoneme alignments if words drift."""
    words = text.split()
    weights = [len(w) + 1 + (3 if w[-1] in ",.;:!?" else 0) for w in words]
    total, t, out = sum(weights) or 1, start, []
    for w, wt in zip(words, weights):
        out.append((w, t))
        t += duration * wt / total
    return out


# Lines Axel says over and over. Synthesized once at startup, so they play with no TTS delay
# (Kokoro needs ~0.6-1s per sentence otherwise). Shared by all sessions.
CANNED = ["Let me check.", "Okay, cancelled.", "Done.", "Typed it.", "Opening it.", "Locking.", "Next.",
          "Going back.", "Muted.", "Filled it in.", "I need to look at the screen first.",
          "Hmm, I couldn't find anything on that."]
_canned: dict[str, list[tuple[bytes, int, int]]] = {}


class EstimatedWordTimes:
    """Mixin for TTS engines that give no word timings (Piper, Kokoro), so the notch could only light up
    whole sentences. After each sentence is synthesized, estimate per-word times from its audio length and
    hand them to Pipecat, which then reports each word to the client as it is spoken.
    Also plays the CANNED lines from memory."""

    def __init__(self, **kwargs):
        super().__init__(push_text_frames=False, **kwargs)
        self._t = 0.0  # seconds of audio already queued in the current audio context

    async def synth(self, text: str, context_id: str) -> list:
        if clips := _canned.get(text.strip()):
            return [TTSAudioRawFrame(audio=a, sample_rate=sr, num_channels=ch, context_id=context_id) for a, sr, ch in clips]
        frames = [f async for f in super().run_tts(text, context_id)]
        if text.strip() in CANNED and frames and all(isinstance(f, TTSAudioRawFrame) for f in frames):
            _canned[text.strip()] = [(f.audio, f.sample_rate, f.num_channels) for f in frames]
        return frames

    async def warm(self):
        """Pre-synthesize the CANNED lines (run once at startup, off the main thread)."""
        for line in CANNED:
            await self.synth(line, "warm")

    async def push_frame(self, frame, direction=FrameDirection.DOWNSTREAM):
        await super().push_frame(frame, direction)
        if isinstance(frame, (InterruptionFrame, TTSStoppedFrame)):
            self._t = 0.0  # Pipecat restarts word timing at these points

    async def run_tts(self, text: str, context_id: str):
        frames = await self.synth(text, context_id)
        audio = [f for f in frames if isinstance(f, TTSAudioRawFrame)]
        duration = sum(len(f.audio) / 2 / f.sample_rate / f.num_channels for f in audio)
        if duration:
            await self.add_word_timestamps(word_times(text, self._t, duration), context_id)
            self._t += duration
        for f in frames:
            yield f


class PiperWords(EstimatedWordTimes, PiperTTSService):
    pass


class KokoroWords(EstimatedWordTimes, KokoroTTSService):
    pass


def make_tts():
    if TTS == "kokoro":
        return KokoroWords(settings=KokoroTTSService.Settings(voice=VOICE))
    return PiperWords(settings=PiperTTSService.Settings(voice=VOICE))

SYSTEM = (
    pc.PROMPT
    + " Personality: you are Axel, warm and upbeat, talking like a real person in a casual chat: short, natural "
    "and expressive, with contractions and small reactions like 'oh nice', 'hmm', 'got it'. One or two short "
    "sentences, straight to the point. You're spoken aloud: no lists, markdown or emoji. Always English. "
    "If you get cut off, just respond to what the user said."
)


async def bot(runner_args: RunnerArguments):
    transport = await create_transport(
        runner_args,
        {"webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True)},
    )

    stt = make_stt()
    llm = OLLamaLLMService(
        # 127.0.0.1, not localhost: Ollama listens on IPv4 only and Windows tries IPv6 first,
        # which cost 2-3.6s per new connection.
        base_url="http://127.0.0.1:11434/v1",
        # reasoning_effort=none turns off qwen's thinking pass (~seconds of latency).
        settings=OLLamaLLMService.Settings(
            model=LLM_MODEL, system_instruction=SYSTEM, extra={"reasoning_effort": "none"}
        ),
    )
    tts = make_tts()

    context = LLMContext(tools=pc.TOOLS)
    gate = ConfirmGate()  # destructive tools need two spoken yeses (guard.py)
    # Defaults: Silero VAD starts the user turn (and interrupts the bot),
    # smart-turn v3 decides when the user is done.
    agg = LLMContextAggregatorPair(
        context, user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer())
    )

    resources = {"gate": gate, "screen": None, "task": None}  # shared with the pc.py tools
    pipeline = Pipeline(
        [transport.input(), stt, agg.user(), gate, pc.Router(gate, resources), llm, tts, transport.output(), agg.assistant()]
    )
    task = PipelineWorker(
        pipeline,
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
        app_resources=resources,
    )

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        await task.cancel()

    await WorkerRunner(handle_sigint=runner_args.handle_sigint).run(task)


# ---- "Hey Axel": runs in this process (it shares the loaded libraries) and pushes events to the
# notch over Server-Sent Events. The notch tells us when a conversation is open so it can pause.
_wake_subs: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = set()
_wake = None


def _push(msg: str):
    for loop, q in list(_wake_subs):
        loop.call_soon_threadsafe(q.put_nowait, msg)


@pipecat_run.app.get("/wake/events")
async def wake_events():
    q: asyncio.Queue = asyncio.Queue()
    sub = (asyncio.get_running_loop(), q)
    _wake_subs.add(sub)

    async def stream():
        try:
            yield ": connected\n\n"
            while True:
                try:
                    yield f"data: {await asyncio.wait_for(q.get(), 15)}\n\n"
                except asyncio.TimeoutError:
                    yield ": ping\n\n"  # keeps the connection alive and notices disconnects
        finally:
            _wake_subs.discard(sub)

    return StreamingResponse(stream(), media_type="text/event-stream")


@pipecat_run.app.post("/wake/active")
async def wake_active(on: bool):
    if _wake:
        _wake.paused.set() if on else _wake.paused.clear()
    return {"paused": on}


if __name__ == "__main__":
    web = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
    pipecat_run.app.mount("/app", StaticFiles(directory=web, html=True), name="app")
    make_stt()  # warm the model cache so the first session starts fast
    warm_tts = make_tts()
    threading.Thread(target=lambda: asyncio.run(warm_tts.warm()), daemon=True).start()
    if os.getenv("AXEL_WAKE", "1") != "0":
        from wake import WakeListener

        _wake = WakeListener(lambda: _push("wake"), lambda on: _push(f"voice:{int(on)}")).start()
    pipecat_run.main()
