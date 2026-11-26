"""Offline round-trip check (also pre-downloads models): Kokoro speaks -> Whisper hears -> LLM answers.
Run: uv run check.py"""

import json
import time
import urllib.request

import numpy as np
from faster_whisper import WhisperModel
import bot

PHRASE = "What is the capital of France?"

wt = bot.word_times("Hi there, friend.", 0.0, 2.0)  # per-word highlight timing
assert [w for w, _ in wt] == ["Hi", "there,", "friend."] and wt[0][1] == 0 < wt[1][1] < wt[2][1] < 2.0, wt

tts = bot.make_tts()  # constructing it downloads the voice
t = time.perf_counter()
if bot.TTS == "kokoro":
    audio, sr = tts._kokoro.create(PHRASE, voice=bot.VOICE, lang="en-us")
else:
    chunks = list(tts._voice.synthesize(PHRASE))
    sr = chunks[0].sample_rate
    audio = np.concatenate([c.audio_float_array for c in chunks])
print(f"tts  {time.perf_counter() - t:5.2f}s  ({len(audio) / sr:.1f}s of audio @ {sr} Hz, {bot.TTS})")

t = time.perf_counter()
stt = WhisperModel(bot.STT_MODEL, device=bot.STT_DEVICE, compute_type="int8")
pcm16k = np.interp(np.arange(0, len(audio), sr / 16000), np.arange(len(audio)), audio).astype(np.float32)
t = time.perf_counter()  # time transcription only, not model load
heard = " ".join(s.text for s in stt.transcribe(pcm16k, language="en")[0]).strip()
print(f"stt  {time.perf_counter() - t:5.2f}s  -> {heard!r}")
assert "france" in heard.lower(), heard

t = time.perf_counter()
req = urllib.request.Request(
    "http://127.0.0.1:11434/v1/chat/completions",
    json.dumps({"model": bot.LLM_MODEL, "reasoning_effort": "none",
                "messages": [{"role": "system", "content": bot.SYSTEM}, {"role": "user", "content": heard}]}).encode(),
    {"Content-Type": "application/json"},
)
answer = json.load(urllib.request.urlopen(req, timeout=120))["choices"][0]["message"]["content"]
print(f"llm  {time.perf_counter() - t:5.2f}s  -> {answer!r}")
assert "paris" in answer.lower(), answer
print("OK")
