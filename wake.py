"""'Hey Axel' wake word, fully local: Silero VAD gates the mic, tiny.en Whisper reads short bursts.
Self-check: uv run wake.py   (asserts the matcher, then listens and prints what it hears)"""

import os
import re
import threading
from collections import deque

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from pipecat.audio.vad.silero import SileroVADAnalyzer

SR, FRAME = 16000, 512                     # Silero wants 512-sample frames at 16 kHz (32 ms)
VOICE_ON, VOICE_OFF = 0.6, 0.35            # VAD hysteresis
END_SILENCE = 12                           # frames (~0.4 s) of quiet that end a burst
MIN_S, MAX_S = 0.4, 8.0                    # long enough for "Hey Axel, open YouTube and search for..."
MODEL = os.getenv("AXEL_WAKE_MODEL", "tiny.en")
DEVICE = os.getenv("AXEL_WAKE_DEVICE", "cuda")

# Whisper writes "Axel" many ways; the "hey/hi/ok" prefix keeps false triggers down.
# ponytail: transcribe-and-match, swap for a trained openWakeWord model if false triggers annoy.
WAKE = re.compile(r"\b(hey|hi|hay|ok(ay)?|yo)[\s,.!]*(axel|axl|axle|axil|axle?s|aksel|accel|excel|access|ax ?el)\b")


def wake_match(text: str):
    """The wake phrase, only near the start: "um, hey Axel..." wakes, a long sentence ending in it doesn't."""
    m = WAKE.search(text.lower())
    return m if m and m.start() <= 12 else None


def is_wake(text: str) -> bool:
    return wake_match(text) is not None


def command_after(text: str) -> str:
    """What was said after the wake phrase: "Hey Axel, open YouTube." -> "open YouTube"."""
    m = wake_match(text)
    return text[m.end():].strip(" ,.!?") if m else ""


class WakeListener:
    def __init__(self, on_wake, on_voice=lambda speaking: None):
        """on_wake(command): command is whatever followed "Hey Axel" in the same breath ("" if nothing)."""
        self.on_wake, self.on_voice = on_wake, on_voice
        self.paused = threading.Event()    # set while a conversation is open
        self.vad = SileroVADAnalyzer()
        self.vad.set_sample_rate(SR)  # the constructor arg alone doesn't apply it
        self.stt = WhisperModel(MODEL, device=DEVICE, compute_type="int8")

    def heard(self, audio: np.ndarray) -> str:
        segs, _ = self.stt.transcribe(audio, language="en", beam_size=1, initial_prompt="Hey Axel.",
                                      condition_on_previous_text=False, without_timestamps=True)
        return " ".join(s.text for s in segs).strip()

    def run(self):
        pre = deque(maxlen=8)              # ~250 ms of pre-roll so "hey" isn't clipped
        burst, quiet, talking = [], 0, False
        with sd.InputStream(samplerate=SR, channels=1, dtype="int16", blocksize=FRAME) as mic:
            while True:
                frame, _ = mic.read(FRAME)
                if self.paused.is_set():
                    if talking:
                        self.on_voice(False)
                    burst, talking = [], False
                    continue
                conf = float(np.ravel(self.vad.voice_confidence(frame.tobytes()))[0])
                if not talking:
                    pre.append(frame)
                    if conf > VOICE_ON:
                        talking, burst, quiet, too_long = True, list(pre), 0, False
                        self.on_voice(True)
                    continue
                burst.append(frame)
                quiet = quiet + 1 if conf < VOICE_OFF else 0
                secs = len(burst) * FRAME / SR
                if secs > MAX_S:           # long speech: not a wake phrase, drop audio until it ends
                    too_long, burst = True, burst[-1:]
                if quiet >= END_SILENCE:
                    talking = False
                    self.on_voice(False)
                    if not too_long and MIN_S <= secs:
                        text = self.heard(np.concatenate(burst)[:, 0].astype(np.float32) / 32768)
                        print(f"[wake] heard {text!r}", flush=True)
                        if is_wake(text):
                            self.on_wake(command_after(text))

    def start(self):
        threading.Thread(target=self.run, daemon=True, name="wake").start()
        return self


if __name__ == "__main__":
    for yes in ["Hey Axel.", "hey axle", "Hey, Axel!", "Okay Axel", "hi axl what's up", "Hey Excel."]:
        assert is_wake(yes), yes
    for no in ["Axel", "hey there", "I took the axle off", "hey Alexa", "the excel sheet",
               "so I was telling my friend about it and then I said hey axel"]:
        assert not is_wake(no), no
    assert command_after("Hey Axel, open YouTube.") == "open YouTube" and command_after("Hey Axel.") == ""
    print("matcher OK. Say 'Hey Axel' (Ctrl+C to stop)...")
    WakeListener(lambda cmd: print(f"[wake] *** WAKE *** {cmd!r}", flush=True)).run()
