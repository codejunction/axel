"""Does each request end up as the right action? Replays the live flow against the real LLM (Ollama) with the
PC actions faked: code handles what it can (plan.py), the LLM gets the rest with the real tools and prompt.
Run after changing tools, prompts, patterns or the model: uv run check_tools.py"""

import asyncio
import inspect
import json
import sys
import time
import urllib.request

import actions as A
import bot
import pc
import plan
from pipecat.processors.aggregators.llm_context import LLMContext

TOOLS = [{"type": "function", "function": t.to_default_dict()} for t in LLMContext(tools=pc.TOOLS).tools.standard_tools]
READ_TOOLS = {"read_screen", "list_windows", "web_search", "get_status", "find_files"}

CASES = [  # (said, acceptable action/tool names, check on args)
    ("open spotify", {"open_app"}, lambda a: "spotify" in a["name"].lower()),
    ("switch to vs code", {"open_app"}, lambda a: "code" in a["name"].lower()),
    ("go to youtube", {"open_website"}, lambda a: "youtube" in a["url"]),
    ("search for best pizza near me", {"web_search", "search_site"}, lambda a: "pizza" in a["query"]),
    ("turn the volume down to 20", {"volume", "set_volume"}, lambda a: int(a["level"]) == 20),
    ("make it louder", {"volume", "media"}, None),
    ("could you crank the volume all the way down", {"volume", "set_volume", "media"}, None),
    ("pause the music", {"media"}, lambda a: a["action"] == "play_pause"),
    ("skip this song", {"media"}, lambda a: a["action"] == "next"),
    ("open my downloads folder", {"open_folder"}, lambda a: "download" in a["folder"].lower()),
    ("type hello world", {"type_text"}, lambda a: "hello world" in a["text"].lower()),
    ("save this file", {"shortcut"}, lambda a: a["name"] == "save"),
    ("close this tab", {"shortcut"}, lambda a: a["name"] == "close tab"),
    ("undo that", {"shortcut"}, lambda a: a["name"] == "undo"),
    ("press F2", {"shortcut"}, lambda a: a["name"] == "f2"),
    ("what's on my screen", {"read_screen"}, None),
    ("what's this page about", {"read_screen"}, None),
    ("close chrome", {"window"}, lambda a: a["action"] == "close" and "chrome" in a["app"].lower()),
    ("maximize this window", {"window"}, lambda a: a["action"] == "maximize"),
    ("minimize spotify for me", {"window"}, lambda a: a["action"] == "minimize"),
    ("scroll down", {"scroll"}, lambda a: a["direction"] == "down"),
    ("lock my computer", {"power"}, lambda a: a["action"] == "lock"),
    ("shut down the pc", {"power"}, lambda a: a["action"] == "shutdown"),
    ("put my laptop to sleep", {"power"}, lambda a: a["action"] == "sleep"),
    ("turn on dark mode", {"appearance"}, lambda a: a.get("dark") is True or a.get("mode") == "dark"),
    ("make the screen brighter", {"brightness", "set_brightness"}, None),
    ("it's way too bright, dim the display", {"brightness", "set_brightness"}, None),
    ("open bluetooth settings", {"open_settings"}, lambda a: a["page"] == "bluetooth"),
    ("what time is it", {"status", "get_status"}, None),
    ("how much battery do I have", {"status", "get_status"}, None),
    ("set a timer for 10 minutes", {"set_timer"}, lambda a: a.get("seconds") == 600 or float(a.get("minutes", 0)) == 10),
    ("remind me to call mom in 20 minutes", {"set_timer"}, lambda a: "mom" in (a.get("about") or a.get("reminder", ""))),
    ("I need a reminder in an hour to drink water", {"set_timer"},
     lambda a: float(a.get("minutes", 0)) == 60 and "water" in a.get("reminder", "")),
    ("wake me up at 7 am", {"set_timer"}, lambda a: a.get("when", "").startswith("at 7:00 AM")),
    ("click the sign in button", {"click"}, lambda a: "sign in" in a.get("label", a.get("target", "")).lower()),
    ("find my resume", {"find_files", "open_file"}, None),
    ("what windows do I have open", {"list_windows"}, None),
    ("what's the latest news about spacex", {"web_search"}, lambda a: "spacex" in a["query"].lower()),
    ("search youtube for lofi music", {"search_site"}, lambda a: a["site"] == "youtube" and "lofi" in a["query"]),
    ("what's two plus two", {None}, None),
    ("how are you doing today", {None}, None),
]

# Multi-step: each expected step must appear in order (extra steps in between are fine).
CHAINS = [
    ("open chrome then youtube and search for claude",
     [("open_app", lambda a: "chrome" in a["name"].lower()),
      ("search_site", lambda a: a["site"] == "youtube" and "claude" in a["query"].lower())]),
    ("open notepad and type hello world",
     [("open_app", lambda a: "notepad" in a["name"].lower()), ("type_text", lambda a: "hello world" in a["text"].lower())]),
    ("pause the music and then set the volume to 30",
     [("media", lambda a: a["action"] == "play_pause"), ("volume", lambda a: int(a["level"]) == 30)]),
    ("go to github and then search for pipecat",
     [("search_site", lambda a: a["site"] == "github" and "pipecat" in a["query"].lower())]),
    ("open notepad, write a short poem about cats and then save it",  # the model only writes the text
     [("open_app", lambda a: "notepad" in a["name"].lower()), ("write_text", lambda a: "cats" in a["prompt"]),
      ("shortcut", lambda a: a["name"] == "save")]),
    ("open notepad, type hello there and then press enter",
     [("open_app", lambda a: "notepad" in a["name"].lower()), ("type_text", lambda a: "hello there" in a["text"].lower()),
      ("shortcut", lambda a: a["name"] == "enter")]),
    ("close chrome and then open spotify",  # a confirmation in the middle, then it carries on
     [("window", lambda a: a["action"] == "close"), ("open_app", lambda a: "spotify" in a["name"].lower())]),
    ("close chrome, then open notepad and write a haiku about rain",  # confirmation, then it carries on
     [("window", lambda a: a["action"] == "close"), ("open_app", lambda a: "notepad" in a["name"].lower()),
      ("write_text", lambda a: "haiku" in a["prompt"])]),
    ("open notepad and then tell me a fun fact about the moon",  # code step, then the LLM just talks
     [("open_app", lambda a: "notepad" in a["name"].lower())]),
    ("open youtube and then click on the search box", [("open_website", lambda a: "youtube" in a["url"]),
                                                       ("click", lambda a: "search" in a["label"])]),
    ("set the volume to 40, turn on dark mode and then remind me to stretch in 30 minutes",
     [("volume", lambda a: a["level"] == 40), ("appearance", lambda a: a["dark"]),
      ("set_timer", lambda a: a["seconds"] == 1800)]),
]


def ask(text, history=()):
    body = {"model": bot.LLM_MODEL, "reasoning_effort": "none", "tools": TOOLS,
            "messages": [{"role": "system", "content": bot.SYSTEM}, {"role": "user", "content": text}, *history]}
    req = urllib.request.Request("http://127.0.0.1:11434/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=180))["choices"][0]["message"]


steps: list[tuple[str, dict, str]] = []


async def fake_run(name, args, task=None):
    steps.append((name, args, "code"))
    return {"open_app": f"Opening {args.get('name', '').title()}.", "type_text": "Typed it."}.get(name, "Done.")


async def fake_prepare(name, args):
    return args, None

A.run, A.prepare = fake_run, fake_prepare  # nothing on the PC is touched
A.front_app = lambda want_url=False: ("", None)  # as if no app were in front


class AutoYes:
    """Stands in for the confirmation gate: the user says yes twice to everything."""

    async def say(self, text, remember=True):
        pass

    async def request(self, what, action, resume=None):
        result = action()
        if inspect.isawaitable(result):
            await result
        if resume:
            await resume(Context())

    async def push_frame(self, frame, direction=None):
        pass


class Context:
    messages: list = []

    def add_message(self, m):
        pass


async def quiet(text):
    pass


def run(said: str, first_only: bool = False) -> list[tuple[str, dict, str]]:
    """The live flow without the PC: Router-like code first, then LLM rounds told which step is next."""
    steps.clear()
    task, gate = plan.Task(plan.steps_of(said)), AutoYes()
    asyncio.run(pc.advance(task, quiet, gate))
    history = []
    for _ in range(6):
        if not task.next or (first_only and steps):
            break
        # as pc.hand_over: code-run steps as tool calls, then which step is next
        history += pc.history(task) + ([{"role": "system", "content": task.note()}] if task.done or len(task.steps) > 1 else [])
        msg = ask(said, history)
        calls = msg.get("tool_calls") or []
        if not calls:
            break
        history.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
        for c in calls:
            name, args = c["function"]["name"], json.loads(c["function"]["arguments"] or "{}")
            steps.append((name, args, "llm"))
            read = name in READ_TOOLS
            if task.record(name, args, read=read) and not read:
                asyncio.run(pc.advance(task, quiet, gate))
            also = [f"{pc.as_tool(n, a)[0]}: {s}" for n, a, s in task.log[task.logged:]]  # as pc.act
            task.logged = len(task.log)
            result = {"result": "ok" if not read else "(screen/search data)", **({"then_axel_did": also} if also else {})}
            history.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": json.dumps(result)})
        if first_only:
            break
    return list(steps)


def in_order(got, want):
    i = 0
    for name, args, _by in got:
        try:
            if i < len(want) and name == want[i][0] and want[i][1](args):
                i += 1
        except (KeyError, ValueError, TypeError):
            pass
    return i == len(want)


ok, times, coded = 0, [], 0
for said, want, check in CASES:
    t = time.perf_counter()
    got = run(said, first_only=True)
    times.append(time.perf_counter() - t)
    name, args, by = got[0] if got else (None, {}, "llm")
    try:
        good = name in want and (check is None or check(args))
    except (KeyError, ValueError, TypeError):
        good = False
    ok += good
    coded += by == "code"
    print(f"{'PASS' if good else 'FAIL'} {times[-1]:4.1f}s  {said!r:46} -> {name} {args} [{by}]")
print(f"\n{bot.LLM_MODEL}: {ok}/{len(CASES)} correct, {coded} handled in code, median {sorted(times)[len(times) // 2]:.1f}s\n")

chain_ok = 0
for said, want in CHAINS:
    t = time.perf_counter()
    got = run(said)
    good = in_order(got, want)
    chain_ok += good
    print(f"{'PASS' if good else 'FAIL'} {time.perf_counter() - t:4.1f}s  {said!r}")
    for name, args, by in got:
        print(f"           -> {name} {args} [{by}]")
print(f"\nchains: {chain_ok}/{len(CHAINS)}")
sys.exit(0 if ok >= len(CASES) - 3 and chain_ok >= len(CHAINS) - 1 else 1)
