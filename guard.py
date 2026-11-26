"""Double confirmation for destructive actions, enforced in code (never left to the LLM).

A destructive tool calls `gate.request(...)` instead of acting. The gate asks "Are you sure?", and
while an action is pending it sits between the user's turn and the LLM: the user's next replies
go to the gate, not the model. Two clear yeses run the action; anything else cancels it.
Self-check: uv run guard.py
"""

import asyncio
import re
import time
from dataclasses import dataclass
from typing import Callable

from pipecat.frames.frames import LLMContextFrame, TTSSpeakFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

YES = re.compile(r"^\W*(yes|yeah|yep|yup|sure|confirm(ed)?|do it|go ahead|ok(ay)?|absolutely|proceed|"
                 r"affirmative|correct|i'?m sure|definitely)\b", re.I)
NO = re.compile(r"\b(no|nope|not|don'?t|cancel|stop|wait|never|hold on)\b", re.I)
TIMEOUT_S = 45  # a pending action expires if nobody answers


def affirmative(text: str) -> bool:
    return bool(YES.match(text)) and not NO.search(text)


@dataclass
class Pending:
    what: str                      # "delete report.docx", spoken back to the user
    action: Callable[[], str]      # blocking; returns what to say when done
    stage: int = 1
    at: float = 0.0


def last_user_text(context) -> str:
    for m in reversed(context.messages):
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, list):
                c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
            return c or ""
    return ""


class ConfirmGate(FrameProcessor):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.pending: Pending | None = None

    async def request(self, what: str, action: Callable[[], str]):
        self.pending = Pending(what, action, at=time.monotonic())
        await self.say(f"That will {what}. Are you sure?")

    async def say(self, text: str):
        await self.push_frame(TTSSpeakFrame(text), FrameDirection.DOWNSTREAM)

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        p = self.pending
        if p and time.monotonic() - p.at > TIMEOUT_S:
            self.pending = p = None
        if not (p and isinstance(frame, LLMContextFrame)):
            await self.push_frame(frame, direction)
            return
        if frame.speculation:      # no speculative LLM runs while we wait for an answer
            return
        await self.answer(last_user_text(frame.context))

    async def answer(self, text: str):
        p = self.pending
        if not affirmative(text):
            self.pending = None
            await self.say("Okay, cancelled.")
        elif p.stage == 1:
            p.stage, p.at = 2, time.monotonic()
            await self.say(f"Please confirm once more. Should I {p.what}?")
        else:
            self.pending = None
            try:
                result = await asyncio.to_thread(p.action)
            except Exception as e:
                result = f"That failed: {e}"
            await self.say(result)


if __name__ == "__main__":
    for y in ["Yes.", "yeah do it", "Confirm", "OK", "go ahead please", "I'm sure"]:
        assert affirmative(y), y
    for n in ["No.", "yes, no wait", "don't", "cancel that", "hmm", "what?", "okay stop", ""]:
        assert not affirmative(n), n

    async def demo():
        gate, said, ran = ConfirmGate(), [], []

        async def capture(text):
            said.append(text)
        gate.say = capture
        await gate.request("delete notes.txt", lambda: ran.append(1) or "Deleted.")
        await gate.answer("yes")
        assert not ran and gate.pending.stage == 2, "one yes must not run it"
        await gate.answer("yes")
        assert ran == [1] and gate.pending is None and said[-1] == "Deleted."
        await gate.request("shut down the PC", lambda: ran.append(2) or "Bye.")
        await gate.answer("yes")
        await gate.answer("no")
        assert ran == [1] and said[-1] == "Okay, cancelled."
    asyncio.run(demo())
    print("guard OK")
