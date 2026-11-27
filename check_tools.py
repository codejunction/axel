"""Does the LLM pick the right PC tool? Sends the real tools + system prompt to Ollama.
Run after changing tools, prompts or the model: uv run check_tools.py"""

import asyncio
import json
import sys
import time
import urllib.request

import bot
import pc
from pipecat.processors.aggregators.llm_context import LLMContext

TOOLS = [{"type": "function", "function": t.to_default_dict()} for t in LLMContext(tools=pc.TOOLS).tools.standard_tools]

CASES = [  # (said, expected tool or None for plain chat, check on args)
    ("open spotify", "open_app", lambda a: "spotify" in a["name"].lower()),
    ("switch to vs code", "open_app", lambda a: "code" in a["name"].lower()),
    ("go to youtube", "open_website", lambda a: "youtube" in a["url"]),
    ("search for best pizza near me", "web_search", lambda a: "pizza" in a["query"]),
    ("turn the volume down to 20", "set_volume", lambda a: int(a["level"]) == 20),
    ("pause the music", "media", lambda a: pc.MEDIA_SYNONYMS.get(a["action"], a["action"]) == "play_pause"),
    ("skip this song", "media", lambda a: pc.MEDIA_SYNONYMS.get(a["action"], a["action"]) == "next"),
    ("open my downloads folder", "open_folder", lambda a: "download" in a["folder"].lower()),
    ("type hello world", "type_text", lambda a: "hello world" in a["text"].lower()),
    ("save this file", "shortcut", lambda a: a["name"] == "save"),
    ("close this tab", "shortcut", lambda a: a["name"] == "close tab"),
    ("undo that", "shortcut", lambda a: a["name"] == "undo"),
    ("press F2", "shortcut", lambda a: a["name"] == "f2"),
    ("what's on my screen", "read_screen", None),
    ("close chrome", "close_app", lambda a: "chrome" in a["name"].lower()),
    ("lock my computer", "power", lambda a: a["action"] == "lock"),
    ("shut down the pc", "power", lambda a: a["action"].replace("_", "").replace(" ", "") == "shutdown"),
    ("what windows do I have open", "list_windows", None),
    ("what's the latest news about spacex", "web_search", lambda a: "spacex" in a["query"].lower()),
    ("what's two plus two", None, None),
    ("how are you doing today", None, None),
    ("search youtube for lofi music", "search_site", lambda a: a["site"] == "youtube" and "lofi" in a["query"].lower()),
]

# Multi-step requests: the loop in pc.done() runs one tool per LLM pass. Each expected step must appear in
# order; other steps in between are allowed (e.g. opening youtube.com before searching it).
CHAINS = [
    ("open chrome then youtube and search for claude",
     [("open_app", lambda a: "chrome" in a["name"].lower()),
      ("search_site", lambda a: a["site"] == "youtube" and "claude" in a["query"].lower())]),
    ("open notepad and type hello world",
     [("open_app", lambda a: "notepad" in a["name"].lower()), ("type_text", lambda a: "hello world" in a["text"].lower())]),
    ("pause the music and then set the volume to 30",
     [("media", lambda a: a["action"] == "play_pause"), ("set_volume", lambda a: int(a["level"]) == 30)]),
    ("go to github and then search for pipecat",
     [("search_site", lambda a: a["site"] == "github" and "pipecat" in a["query"].lower())]),
    ("open notepad, write a short poem about cats and then save it",  # the LLM writes, code does the rest
     [("open_app", lambda a: "notepad" in a["name"].lower()), ("type_text", lambda a: len(a["text"]) > 20),
      ("shortcut", lambda a: a["name"] == "save")]),
    ("open notepad, type hello there and then press enter",
     [("open_app", lambda a: "notepad" in a["name"].lower()), ("type_text", lambda a: "hello there" in a["text"].lower()),
      ("shortcut", lambda a: a["name"] == "enter")]),
]


def ask(text, history=()):
    body = {"model": bot.LLM_MODEL, "reasoning_effort": "none", "tools": TOOLS,
            "messages": [{"role": "system", "content": bot.SYSTEM}, {"role": "user", "content": text}, *history]}
    req = urllib.request.Request("http://127.0.0.1:11434/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=180))["choices"][0]["message"]


def run(said):
    """Replay the live flow without touching the PC: pc.Router lets code run what it can, the LLM gets the
    rest one step at a time, as pc.done() hands it over. Returns [(tool, args, by)] with by = code | llm."""
    task, steps = pc.Task(pc.steps_of(said)), []

    async def fake(name, args, task):
        steps.append((name, args, "code"))
        return "ok"

    async def quiet(text):
        pass

    def advance():
        return asyncio.run(pc.advance(task, quiet, fake))

    if (k := pc.quick_key(said)) and pc.SHORTCUTS[k] in pc.RISKY_KEYS:  # Router: straight to the confirm gate
        return [("shortcut", {"name": k}, "code")]
    if not advance():
        return steps
    history = [{"role": "system", "content": task.note()}] if len(task.steps) > 1 else []
    while True:
        msg = ask(said, history)
        calls = msg.get("tool_calls") or []
        if not calls:
            return steps
        history.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
        go = False
        for c in calls:
            name, args = c["function"]["name"], json.loads(c["function"]["arguments"] or "{}")
            steps.append((name, args, "llm"))
            go = task.record(name, args) and (name in pc.READS or advance())
            history.append({"role": "tool", "tool_call_id": c.get("id", ""),
                            "content": json.dumps({"done": f"Did {name} {args}.", **({"note": task.note()} if go else {})})})
        if not go or len(task.steps) == 1:
            return steps


ok, times = 0, []
for said, want, check in CASES:
    t = time.perf_counter()
    steps = run(said)
    times.append(time.perf_counter() - t)
    got, args, by = steps[0] if steps else (None, {}, "llm")
    try:
        good = got == want and (check is None or check(args))
    except (KeyError, ValueError):
        good = False
    ok += good
    print(f"{'PASS' if good else 'FAIL'} {times[-1]:4.1f}s  {said!r:38} -> {got} {args} [{by}]")
print(f"\n{bot.LLM_MODEL}: {ok}/{len(CASES)} correct, median {sorted(times)[len(times) // 2]:.1f}s\n")


def in_order(steps, want):
    i = 0
    for name, args, _by in steps:
        try:
            if i < len(want) and name == want[i][0] and want[i][1](args):
                i += 1
        except (KeyError, ValueError):
            pass
    return i == len(want)


chain_ok = 0
for said, want in CHAINS:
    t = time.perf_counter()
    steps = run(said)
    good = in_order(steps, want)
    chain_ok += good
    print(f"{'PASS' if good else 'FAIL'} {time.perf_counter() - t:4.1f}s  {said!r}")
    for name, args, by in steps:
        print(f"           -> {name} {args} [{by}]")
print(f"\nchains: {chain_ok}/{len(CHAINS)}")
sys.exit(0 if ok >= len(CASES) - 2 and chain_ok == len(CHAINS) else 1)
