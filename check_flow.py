"""Whole requests through the real Router + confirmation gate in a Pipecat pipeline. Actions are faked, so
nothing on the PC is touched and no LLM runs. Run: uv run check_flow.py"""

import asyncio

from pipecat.frames.frames import LLMContextFrame, LLMTextFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frameworks.rtvi import RTVIServerMessageFrame
from pipecat.tests.utils import SleepFrame, run_test

import actions as A
import pc
from guard import ConfirmGate

ran: list[tuple[str, dict]] = []


async def fake_run(name, args, task=None):
    ran.append((name, {k: v for k, v in args.items() if k not in ("hwnd", "kind", "keys") and not (k == "name" and name != "shortcut")}))
    if name == "open_app" and args["name"] == "photoshop":
        raise A.Failed("I couldn't find an app called photoshop.")
    return f"did {name}"


async def fake_prepare(name, args):
    if name == "window" and args.get("action") == "close":
        return {**args, "label": (args.get("app") or "notepad").title()}, None
    return args, None

A.run, A.prepare = fake_run, fake_prepare
A.front_app = lambda want_url=False: ("", None)  # as if no app were in front
A._apps.update({"notepad": "n", "spotify": "s", "google chrome": "c"})


async def turns(*said):
    """Send each utterance as a user turn through gate + router; return what was spoken and what reached the LLM."""
    gate = ConfirmGate()
    resources = {"gate": gate, "task": None}
    frames, history = [], []
    for s in said:
        history.append({"role": "user", "content": s})
        frames += [LLMContextFrame(context=LLMContext(messages=list(history))), SleepFrame(0.15)]  # turns come apart
    down, _ = await run_test(Pipeline([gate, pc.Router(gate, resources)]), frames_to_send=frames, expected_down_frames=None)
    spoken = [f.text for f in down if isinstance(f, TTSSpeakFrame)]
    to_llm = [f for f in down if isinstance(f, LLMContextFrame)]
    return spoken, to_llm


async def main():
    # a confirmation in the middle keeps the request going after two yeses
    ran.clear()
    spoken, to_llm = await turns("close notepad and then open spotify", "yes", "yes")
    assert spoken == ["That will close Notepad. Are you sure?", "Please confirm once more. Should I close Notepad?",
                      "did window", "did open_app"], spoken
    assert [n for n, _ in ran] == ["window", "open_app"] and not to_llm

    # a no stops the rest of the request
    ran.clear()
    spoken, _ = await turns("close notepad and then open spotify", "yes", "no")
    assert spoken[-1] == "Okay, cancelled. I'll stop there." and ran == [], (spoken, ran)

    # something unrelated cancels it and is handled as a new request
    ran.clear()
    spoken, _ = await turns("close notepad", "what time is it")
    assert spoken == ["That will close Notepad. Are you sure?", "Okay, I'll leave that.", "did status"], spoken
    assert ran == [("status", {"what": "time"})]

    # after the confirmed step, a fuzzy step goes to the LLM with the plan attached
    ran.clear()
    spoken, to_llm = await turns("open notepad, close it and then tell me a joke about cats", "yes", "yes")
    assert spoken[0] == "did open_app" and spoken[-1] == "did window", spoken
    assert len(to_llm) == 1 and getattr(to_llm[0], "axel_resume", False)
    msgs = to_llm[0].context.messages
    note = msgs[-1]["content"]
    assert "Already done: open notepad; close it." in note and "'tell me a joke about cats'" in note, note
    calls = [m for m in msgs if m.get("tool_calls")]  # code-run steps reach the LLM as real tool calls
    assert calls and calls[-1]["tool_calls"][0]["function"]["name"] == "window", msgs

    # writing something: code asks the model for just the text and types it (no tool choice mid-request)
    ran.clear()
    spoken, to_llm = await turns("open notepad and write a short poem about cats")
    assert spoken == ["did open_app", "Writing it.", "did write_text"] and not to_llm, spoken

    # what's on screen: code reads it, the LLM answers from what was read
    ran.clear()
    spoken, to_llm = await turns("what's this page about")
    assert not spoken and len(to_llm) == 1 and ran == [("read_screen", {})]
    msgs = to_llm[0].context.messages
    assert msgs[-3]["tool_calls"][0]["function"]["name"] == "read_screen" and "Answer" in msgs[-1]["content"], msgs

    # a failed step stops the steps after it (typing into the wrong window would be worse)
    ran.clear()
    spoken, to_llm = await turns("open photoshop and type hello")
    assert spoken == ["I couldn't find an app called photoshop."] and [n for n, _ in ran] == ["open_app"] and not to_llm

    # plain chat and questions reach the LLM untouched; "stop" doesn't
    ran.clear()
    spoken, to_llm = await turns("how are you doing")
    assert not spoken and len(to_llm) == 1 and len(to_llm[0].context.messages) == 1
    spoken, to_llm = await turns("never mind")
    assert spoken == ["Okay."] and not to_llm

    # a risky single key goes to the gate; a hesitant answer gets asked again
    spoken, _ = await turns("close this tab", "hmm?", "yes", "yes")
    assert spoken == ["That will close this tab. Are you sure?", "Sorry, should I close this tab? Yes or no.",
                      "Please confirm once more. Should I close this tab?", "did shortcut"], spoken

    # inside the app in front: a search in a browser on YouTube searches YouTube; VS Code has its own terminal
    asked = []
    A.front_app = lambda want_url=False: (asked.append(want_url), ("browser", "youtube.com/watch?v=x"))[1]
    ran.clear()
    await turns("search for lofi beats")
    assert ran == [("search_site", {"site": "youtube", "query": "lofi beats"})] and asked == [True], (ran, asked)
    A.front_app = lambda want_url=False: ("code", None)
    ran.clear()
    await turns("open the terminal and then go to line 12")
    assert ran == [("shortcut", {"name": "terminal"}), ("in_app", {"do": "go_to_line", "text": "12"})], ran
    A.front_app = lambda want_url=False: ("", None)

    # emoji are reacted to, not read out: the voice gets a reaction word, the notch gets the emoji
    import bot
    down, _ = await run_test(bot.Expressive(), frames_to_send=[LLMTextFrame("Ha, got it! 😂"), LLMTextFrame(" Done 👍")],
                             expected_down_frames=None)
    texts = [f.text for f in down if isinstance(f, LLMTextFrame)]
    reacts = [f.data["emoji"] for f in down if isinstance(f, RTVIServerMessageFrame)]
    assert texts == ["Ha, got it! Haha!", " Done"] and reacts == ["😂", "👍"], (texts, reacts)
    print("flows OK")

asyncio.run(main())
