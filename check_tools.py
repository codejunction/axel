"""Does the LLM pick the right PC tool? Sends the real tools + system prompt to Ollama.
Run after changing tools, prompts or the model: uv run check_tools.py"""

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
]


def ask(text):
    body = {"model": bot.LLM_MODEL, "reasoning_effort": "none", "tools": TOOLS,
            "messages": [{"role": "system", "content": bot.SYSTEM}, {"role": "user", "content": text}]}
    req = urllib.request.Request("http://127.0.0.1:11434/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=180))["choices"][0]["message"]


ok, times = 0, []
for said, want, check in CASES:
    t = time.perf_counter()
    quick = pc.quick_key(said)  # same order as the pipeline: code fast path, then the LLM
    msg = {"tool_calls": [{"function": {"name": "shortcut", "arguments": json.dumps({"name": quick})}}]} if quick else ask(said)
    times.append(time.perf_counter() - t)
    calls = msg.get("tool_calls") or []
    got = calls[0]["function"]["name"] if calls else None
    args = json.loads(calls[0]["function"]["arguments"] or "{}") if calls else {}
    try:
        good = got == want and (check is None or check(args))
    except (KeyError, ValueError):
        good = False
    ok += good
    print(f"{'PASS' if good else 'FAIL'} {times[-1]:4.1f}s  {said!r:34} -> {got} {args if calls else ''}")
print(f"\n{bot.LLM_MODEL}: {ok}/{len(CASES)} correct, median {sorted(times)[len(times) // 2]:.1f}s")
sys.exit(0 if ok >= len(CASES) - 2 else 1)
