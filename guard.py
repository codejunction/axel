"""Double confirmation for destructive actions, enforced in code (never left to the LLM).

A destructive action calls `gate.request(...)` instead of running. The gate asks "Are you sure?", and while
an action is pending it sits between the user's turn and the rest of the pipeline: the user's next replies
go to the gate. Two clear yeses run the action, then `resume` picks up the rest of a multi-step request.
A no cancels (and stops the request). A hesitant "hmm?" gets asked once more. Anything else cancels and is
handled as a new request, so "actually, what time is it?" still gets answered.
Self-check: uv run guard.py
"""

import asyncio
import inspect
import re
import time
from dataclasses import dataclass
from typing import Awaitable, Callable

from pipecat.frames.frames import LLMContextFrame, TTSSpeakFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

YES = re.compile(r"^\W*(yes|yeah|yep|yup|ya|yea|sure|confirm(ed)?|do it|go ahead|go for it|ok(ay)?|absolutely|proceed|"
                 r"affirmative|correct|i'?m sure|definitely|of course|please do|that's right|right)\b", re.I)
NO = re.compile(r"\b(no|nope|nah|not|don'?t|cancel|stop|wait|never|hold on|abort|forget it)\b", re.I)
TIMEOUT_S = 45  # a pending action expires if nobody answers


def affirmative(text: str) -> bool:
    return bool(YES.match(text)) and not NO.search(text)


def reply_kind(text: str) -> str:
    """'yes' | 'no' | 'unclear' (a short 'hmm?', asked again) | 'other' (a new request: cancel and handle it)."""
    words = re.findall(r"[\w']+", text)
    if affirmative(text):
        return "yes"
    if not words or NO.search(" ".join(words[:3])):
        return "no"
    return "unclear" if len(words) <= 3 else "other"


@dataclass
class Pending:
    what: str                                   # "close Google Chrome", spoken back to the user
    action: Callable                            # returns what to say; may be blocking or return an awaitable
    resume: Callable[[object], Awaitable] | None = None  # continue the request after the action (gets the context)
    stage: int = 1
    at: float = 0.0
    asked_again: bool = False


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

    async def request(self, what: str, action: Callable, resume=None):
        self.pending = Pending(what, action, resume, at=time.monotonic())
        await self.say(f"That will {what}. Are you sure?")

    async def say(self, text: str, remember: bool = True):
        if text:
            await self.push_frame(TTSSpeakFrame(text, append_to_context=remember), FrameDirection.DOWNSTREAM)

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        p = self.pending
        if p and time.monotonic() - p.at > TIMEOUT_S:
            self.pending = p = None
        if not (p and isinstance(frame, LLMContextFrame) and direction == FrameDirection.DOWNSTREAM
                and not getattr(frame, "axel_resume", False)):
            await self.push_frame(frame, direction)
            return
        if frame.speculation:      # only with eager turn detection: wait for the real end of the turn
            return
        await self.answer(last_user_text(frame.context), frame)

    async def answer(self, text: str, frame=None):
        p = self.pending
        kind = reply_kind(text)
        if kind == "yes" and p.stage == 1:
            p.stage, p.at = 2, time.monotonic()
            await self.say(f"Please confirm once more. Should I {p.what}?")
        elif kind == "yes":
            self.pending = None
            try:
                result = await asyncio.to_thread(p.action)
                if inspect.isawaitable(result):
                    result = await result
            except Exception as e:
                await self.say(str(e) or "That didn't work.")
                return
            await self.say(result)
            if p.resume and frame is not None:
                await p.resume(frame.context)
        elif kind == "unclear" and not p.asked_again:
            p.asked_again, p.at = True, time.monotonic()
            await self.say(f"Sorry, should I {p.what}? Yes or no.")
        elif kind == "other":
            self.pending = None
            await self.say("Okay, I'll leave that.")
            if frame is not None:
                await self.push_frame(frame, FrameDirection.DOWNSTREAM)  # handle what they said instead
        else:
            self.pending = None
            await self.say("Okay, cancelled." + (" I'll stop there." if p.resume else ""))


if __name__ == "__main__":
    for y in ["Yes.", "yeah do it", "Confirm", "OK", "go ahead please", "I'm sure", "yep, go for it"]:
        assert affirmative(y), y
    for n in ["No.", "yes, no wait", "don't", "cancel that", "hmm", "what?", "okay stop", ""]:
        assert not affirmative(n), n
    assert reply_kind("yes please") == "yes" and reply_kind("no") == "no" and reply_kind("nah, leave it") == "no"
    assert reply_kind("hmm?") == "unclear" and reply_kind("") == "no"
    assert reply_kind("actually what time is it") == "other" and reply_kind("wait, what does that do") == "no"

    async def demo():
        gate, said, ran, resumed, passed = ConfirmGate(), [], [], [], []

        async def capture(text):
            said.append(text)

        async def push(frame, direction=None):
            passed.append(frame)
        gate.say, gate.push_frame = capture, push

        class Frame:
            context = "ctx"
        await gate.request("delete notes.txt", lambda: ran.append(1) or "Deleted.", resume=lambda c: resumed.append(c) or asyncio.sleep(0))
        await gate.answer("yes", Frame)
        assert not ran and gate.pending.stage == 2, "one yes must not run it"
        await gate.answer("yes", Frame)
        assert ran == [1] and gate.pending is None and said[-1] == "Deleted." and resumed == ["ctx"]

        async def async_action():
            return "Closed it."
        await gate.request("close Chrome", async_action)
        await gate.answer("yes")
        await gate.answer("yes")
        assert said[-1] == "Closed it."
        await gate.request("shut down the PC", lambda: ran.append(2) or "Bye.", resume=lambda c: None)
        await gate.answer("yes")
        await gate.answer("no")
        assert ran == [1] and said[-1] == "Okay, cancelled. I'll stop there."
        await gate.request("close Chrome", lambda: ran.append(3) or "Closed.")
        await gate.answer("hmm?")
        assert gate.pending and said[-1] == "Sorry, should I close Chrome? Yes or no."
        await gate.answer("what time is it right now", Frame)
        assert gate.pending is None and passed == [Frame] and ran == [1] and said[-1] == "Okay, I'll leave that."

        def fails():
            raise RuntimeError("I couldn't delete x.")
        await gate.request("delete x", fails)
        await gate.answer("yes")
        await gate.answer("yes")
        assert said[-1] == "I couldn't delete x."
    asyncio.run(demo())
    print("guard OK")
