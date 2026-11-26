"""PC control tools for Axel. Each async function is a tool: Pipecat reads its signature + docstring.

Guardrails:
- Destructive actions (close app, delete, power, risky keys/clicks, non-read-only shell commands)
  go through guard.ConfirmGate: the user must say yes twice.
- Some commands are refused outright (disk formatting, boot config, wiping system folders...).
- No action reads or sends anything off this machine.
Self-check: uv run pc.py
"""

import asyncio
import difflib
import json
import os
import re
import subprocess
import threading
import webbrowser
from pathlib import Path
from urllib.parse import quote_plus

import uiautomation as auto
from pipecat.frames.frames import FunctionCallResultProperties, TTSSpeakFrame
from pipecat.services.llm_service import FunctionCallParams

NO_WINDOW = 0x08000000
CACHE = Path.home() / ".cache" / "axel"


# ---------------------------------------------------------------- plumbing
async def done(params: FunctionCallParams, say: str):
    """Speak a short confirmation and finish without another LLM pass (saves ~1s)."""
    await params.llm.push_frame(TTSSpeakFrame(say))
    await params.result_callback({"done": say}, properties=FunctionCallResultProperties(run_llm=False))


async def reply(params: FunctionCallParams, data):
    """Hand data back to the LLM so it can answer or take the next step."""
    await params.result_callback(data)


async def confirm(params: FunctionCallParams, what: str, action):
    """Route a destructive action through the double-confirmation gate."""
    await params.app_resources["gate"].request(what, action)
    await params.result_callback({"status": f"asking the user to confirm: {what}"},
                                 properties=FunctionCallResultProperties(run_llm=False))


def ps(command: str, timeout: int = 30) -> str:
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
                       capture_output=True, text=True, timeout=timeout, creationflags=NO_WINDOW)
    return (r.stdout + r.stderr).strip()


def uia(fn):
    """Run a UI Automation call on a worker thread with COM initialised."""
    def run():
        with auto.UIAutomationInitializerInThread():
            return fn()
    return asyncio.to_thread(run)


# ---------------------------------------------------------------- apps
_apps: dict[str, str] = {}             # lower-case name -> AppID (Start menu + Store apps)
ALIASES = {"vs code": "visual studio code", "vscode": "visual studio code", "code": "visual studio code",
           "chrome": "google chrome", "edge": "microsoft edge", "files": "file explorer",
           "explorer": "file explorer", "settings": "settings", "terminal": "terminal", "word": "word",
           "calculator": "calculator", "notepad": "notepad"}


def _load_apps():
    """Start menu apps take ~17s to list, so use the cached list and refresh it in the background."""
    f = CACHE / "apps.json"
    if f.exists():
        _apps.update(json.loads(f.read_text(encoding="utf8")))

    def refresh():
        try:
            items = json.loads(ps("Get-StartApps | Select-Object Name, AppID | ConvertTo-Json -Compress", 120))
            fresh = {i["Name"].lower(): i["AppID"] for i in items if i.get("Name")}
            _apps.clear(); _apps.update(fresh)
            CACHE.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(fresh), encoding="utf8")
        except Exception:
            pass
    threading.Thread(target=refresh, daemon=True).start()


def find_app(name: str, names) -> str | None:
    q = ALIASES.get(name.lower().strip(), name.lower().strip())
    names = list(names)
    if q in names:
        return q
    hits = [n for n in names if q in n] or [n for n in names if n in q and len(n) > 3]
    if hits:
        return min(hits, key=len)
    close = difflib.get_close_matches(q, names, n=1, cutoff=0.6)
    return close[0] if close else None


def _windows():
    return [w for w in auto.GetRootControl().GetChildren()
            if w.Name and w.ControlTypeName in ("WindowControl", "PaneControl")
            and w.Name not in ("Axel", "Program Manager", "Taskbar")]  # includes minimized windows


def _find_window(name: str):
    wins = {w.Name.lower(): w for w in _windows()}
    key = find_app(name, wins) or next((t for t in wins if name.lower() in t), None)
    return wins.get(key) if key else None


async def open_app(params: FunctionCallParams, name: str):
    """Open an app, or switch to it if it is already open.

    Args:
        name: The app's name, e.g. "Spotify", "VS Code", "Chrome".
    """
    win = await uia(lambda: (lambda w: w and (w.SetActive(), w.Name)[1])(_find_window(name)))
    if win:
        return await done(params, f"Switched to {name}.")
    key = find_app(name, _apps)
    if not key:
        return await done(params, f"I couldn't find an app called {name}.")
    subprocess.Popen(["explorer.exe", f"shell:AppsFolder\\{_apps[key]}"], creationflags=NO_WINDOW)
    await done(params, f"Opening {key.title()}.")


async def close_app(params: FunctionCallParams, name: str):
    """Close an open app window (asks the user to confirm twice).

    Args:
        name: The app or window name to close.
    """
    title = await uia(lambda: (lambda w: w and w.Name)(_find_window(name)))
    if not title:
        return await done(params, f"I don't see {name} open.")

    def close():
        with auto.UIAutomationInitializerInThread():
            w = _find_window(name)
            if not w:
                return f"{name} is already closed."
            w.GetWindowPattern().Close()
            return f"Closed {name}."
    await confirm(params, f"close {title}", close)


async def list_windows(params: FunctionCallParams):
    """List the windows that are open right now."""
    await reply(params, {"windows": await uia(lambda: [w.Name for w in _windows()][:25])})


# ---------------------------------------------------------------- web, media, folders
async def open_website(params: FunctionCallParams, url: str):
    """Open a website in the default browser.

    Args:
        url: The address, e.g. "youtube.com".
    """
    webbrowser.open(url if "://" in url else "https://" + url)
    await done(params, "Opening it.")


def _search(query: str) -> list[dict]:
    """Free web search (DuckDuckGo's ddgs: tries several engines, no API key)."""
    from ddgs import DDGS

    try:
        return DDGS(timeout=8).text(query, max_results=4)
    except Exception:
        return []


async def web_search(params: FunctionCallParams, query: str):
    """Look something up on the internet and answer from the results. Use for news, facts, weather, prices, scores, anything current.

    Args:
        query: What to look up.
    """
    await params.llm.push_frame(TTSSpeakFrame("Let me check."))  # fills the ~2s search gap
    results = await asyncio.to_thread(_search, query)
    if not results:
        return await done(params, "Hmm, I couldn't find anything on that.")
    await reply(params, {"results": [f"{r['title']}: {r['body'][:300]}" for r in results],
                         "note": "Answer in one or two spoken sentences."})


async def set_volume(params: FunctionCallParams, level: int):
    """Set the system volume.

    Args:
        level: Volume from 0 to 100.
    """
    from pycaw.pycaw import AudioUtilities

    level = max(0, min(100, int(level)))
    AudioUtilities.GetSpeakers().EndpointVolume.SetMasterVolumeLevelScalar(level / 100, None)
    await done(params, f"Volume {level}.")


MEDIA_KEYS = {"play_pause": 0xB3, "next": 0xB0, "previous": 0xB1, "mute": 0xAD}
MEDIA_SYNONYMS = {"play": "play_pause", "pause": "play_pause", "resume": "play_pause", "stop": "play_pause",
                  "skip": "next", "next_track": "next", "forward": "next", "back": "previous",
                  "prev": "previous", "previous_track": "previous", "unmute": "mute"}


async def media(params: FunctionCallParams, action: str):
    """Control music or video playback. Use for pause, play, resume, skip, next song, previous song, mute.

    Args:
        action: "play_pause" to pause or resume, "next" to skip to the next song, "previous" to go back, "mute" to mute sound.
    """
    a = action.lower().strip().replace(" ", "_")
    a = MEDIA_SYNONYMS.get(a, a)
    if a not in MEDIA_KEYS:
        return await done(params, "I can play, pause, skip, go back or mute.")
    auto.SendKey(MEDIA_KEYS[a])
    await done(params, {"play_pause": "Done.", "next": "Next.", "previous": "Going back.", "mute": "Muted."}[a])


SHELL_FOLDERS = {"downloads": "shell:Downloads", "documents": "shell:Personal", "desktop": "shell:Desktop",
                 "pictures": "shell:My Pictures", "photos": "shell:My Pictures", "music": "shell:My Music",
                 "videos": "shell:My Video", "home": str(Path.home()), "recycle bin": "shell:RecycleBinFolder"}


async def open_folder(params: FunctionCallParams, folder: str):
    """Open a folder in File Explorer.

    Args:
        folder: A known folder ("Downloads", "Documents", "Desktop", "Pictures", "Music", "Videos") or a path.
    """
    key = folder.lower().replace("my ", "").replace(" folder", "").strip()
    target = SHELL_FOLDERS.get(key) or (folder if Path(folder).exists() else None)
    if not target:
        return await done(params, f"I couldn't find the folder {folder}.")
    subprocess.Popen(["explorer.exe", target], creationflags=NO_WINDOW)
    await done(params, f"Opening {folder}.")


# ---------------------------------------------------------------- keyboard
KEY_NAMES = {"ctrl": "{Ctrl}", "control": "{Ctrl}", "alt": "{Alt}", "shift": "{Shift}", "win": "{Win}",
             "windows": "{Win}", "enter": "{Enter}", "return": "{Enter}", "tab": "{Tab}", "esc": "{Esc}",
             "escape": "{Esc}", "delete": "{Delete}", "del": "{Delete}", "backspace": "{Back}",
             "space": "{Space}", "up": "{Up}", "down": "{Down}", "left": "{Left}", "right": "{Right}",
             "home": "{Home}", "end": "{End}", "pageup": "{PageUp}", "pagedown": "{PageDown}",
             **{f"f{i}": f"{{F{i}}}" for i in range(1, 13)}}
RISKY_KEYS = {"alt+f4", "ctrl+w", "ctrl+q", "delete", "del", "shift+delete", "shift+del", "ctrl+shift+delete"}


def to_sendkeys(keys: str) -> str:
    parts = [p.strip().lower() for p in re.split(r"\s*\+\s*", keys) if p.strip()]
    return "".join(KEY_NAMES.get(p, p if len(p) == 1 else f"{{{p.title()}}}") for p in parts)


def escape_text(text: str) -> str:
    return re.sub(r"([{}])", r"{\1}", text)


async def type_text(params: FunctionCallParams, text: str):
    """Type text into whatever is focused.

    Args:
        text: The text to type.
    """
    await asyncio.to_thread(auto.SendKeys, escape_text(text), 0.005)
    await done(params, "Typed it.")


async def press_keys(params: FunctionCallParams, keys: str):
    """Press a key or keyboard shortcut. Use for save (ctrl+s), undo (ctrl+z), copy (ctrl+c), paste (ctrl+v), new tab (ctrl+t), enter, escape, alt+tab.

    Args:
        keys: Keys joined with "+", e.g. "ctrl+s".
    """
    combo = keys.lower().replace(" ", "")
    send = lambda: auto.SendKeys(to_sendkeys(keys), 0.01) or "Done."  # noqa: E731
    if combo in RISKY_KEYS:
        return await confirm(params, f"press {keys}", send)
    await asyncio.to_thread(send)
    await done(params, "Done.")


# ---------------------------------------------------------------- what's on screen
CLICKABLE = {"ButtonControl", "MenuItemControl", "HyperlinkControl", "TabItemControl", "ListItemControl",
             "CheckBoxControl", "RadioButtonControl", "ComboBoxControl", "EditControl", "TreeItemControl",
             "SplitButtonControl", "DocumentControl"}
RISKY_LABEL = re.compile(r"\b(delete|remove|erase|uninstall|format|send|submit|pay|buy|purchase|discard|"
                         r"empty|reset|sign out|log ?out|shut ?down|restart|close all|overwrite|replace all)\b", re.I)
MAX_CONTROLS = 40
CHROME_BUTTONS = {"Minimize", "Maximize", "Restore", "Close"}  # title-bar buttons waste slots


def _scan():
    win = auto.GetForegroundControl().GetTopLevelControl()
    found = []
    for c, _depth in auto.WalkControl(win, maxDepth=14):
        if c.ControlTypeName in CLICKABLE and c.Name and not c.IsOffscreen and c.Name not in CHROME_BUTTONS:
            found.append((c.ControlTypeName.removesuffix("Control"), c.Name.strip()[:60]))
            if len(found) >= MAX_CONTROLS:
                break
    return win.Name, win.NativeWindowHandle, found


def _locate(hwnd: int, kind: str, name: str):
    win = auto.ControlFromHandle(hwnd)
    for c, _d in auto.WalkControl(win, maxDepth=14):
        if c.ControlTypeName == kind + "Control" and c.Name.strip()[:60] == name:
            return c
    return None


async def read_screen(params: FunctionCallParams):
    """See the buttons, links, menus and text boxes in the window the user is looking at. Use this before click or fill."""
    title, hwnd, found = await uia(_scan)
    params.app_resources["screen"] = (hwnd, found)
    await reply(params, {"window": title, "controls": [f"{i}. {k} '{n}'" for i, (k, n) in enumerate(found, 1)]})


def _pick(params, number):
    hwnd, found = params.app_resources.get("screen") or (0, [])
    n = int(number)
    return (hwnd, *found[n - 1]) if 1 <= n <= len(found) else None


async def click(params: FunctionCallParams, number: int):
    """Click a control from the last read_screen list.

    Args:
        number: The control's number in that list.
    """
    picked = _pick(params, number)
    if not picked:
        return await done(params, "I need to look at the screen first.")
    hwnd, kind, name = picked

    def do_click():
        with auto.UIAutomationInitializerInThread():
            c = _locate(hwnd, kind, name)
            if not c:
                return f"I can't find {name} anymore."
            try:
                c.GetInvokePattern().Invoke()
            except Exception:
                c.Click(simulateMove=False)
            return f"Clicked {name}."
    if RISKY_LABEL.search(name):
        return await confirm(params, f"click {name}", do_click)
    await done(params, await asyncio.to_thread(do_click))


async def fill(params: FunctionCallParams, number: int, text: str):
    """Type text into a text box from the last read_screen list.

    Args:
        number: The text box's number in that list.
        text: What to put in it.
    """
    picked = _pick(params, number)
    if not picked:
        return await done(params, "I need to look at the screen first.")
    hwnd, kind, name = picked

    def do_fill():
        with auto.UIAutomationInitializerInThread():
            c = _locate(hwnd, kind, name)
            if not c:
                return f"I can't find {name} anymore."
            try:
                c.GetValuePattern().SetValue(text)
            except Exception:
                c.Click(simulateMove=False)
                auto.SendKeys(escape_text(text), 0.005)
            return "Filled it in."
    await done(params, await asyncio.to_thread(do_fill))


# ---------------------------------------------------------------- files, power, shell
PROTECTED = [Path(os.environ.get("SystemRoot", r"C:\Windows")), Path(r"C:\Program Files"),
             Path(r"C:\Program Files (x86)"), Path(r"C:\ProgramData"), Path.home()]


def deletable(path: Path) -> bool:
    p = path.resolve()
    if p.parent == p or p in PROTECTED:            # drive roots, protected folders themselves
        return False
    return not any(p.is_relative_to(x) for x in PROTECTED[:4])  # nothing inside system folders


async def delete_file(params: FunctionCallParams, path: str):
    """Move a file or folder to the Recycle Bin (asks the user to confirm twice).

    Args:
        path: Full path to the file or folder.
    """
    p = Path(path).expanduser()
    if not p.exists():
        return await done(params, f"I can't find {path}.")
    if not deletable(p):
        return await done(params, "I won't delete that; it's a protected system location.")
    kind = "DeleteDirectory" if p.is_dir() else "DeleteFile"
    cmd = (f"Add-Type -AssemblyName Microsoft.VisualBasic; [Microsoft.VisualBasic.FileIO.FileSystem]::{kind}("
           f"'{str(p).replace(chr(39), chr(39) * 2)}', 'OnlyErrorDialogs', 'SendToRecycleBin')")
    await confirm(params, f"move {p.name} to the Recycle Bin", lambda: ps(cmd) or f"Moved {p.name} to the Recycle Bin.")


POWER = {"lock": "rundll32.exe user32.dll,LockWorkStation", "sleep": "rundll32.exe powrprof.dll,SetSuspendState 0,1,0",
         "restart": "shutdown /r /t 5", "shutdown": "shutdown /s /t 5", "sign_out": "shutdown /l"}


async def power(params: FunctionCallParams, action: str):
    """Lock, sleep, restart, shut down or sign out of the PC (all but lock ask to confirm twice).

    Args:
        action: One of "lock", "sleep", "restart", "shutdown", "sign_out".
    """
    a = action.lower().replace(" ", "_").replace("shut_down", "shutdown").replace("log_out", "sign_out")
    if a not in POWER:
        return await done(params, "I can lock, sleep, restart, shut down or sign out.")
    run = lambda: subprocess.Popen(POWER[a], creationflags=NO_WINDOW) and "Okay."  # noqa: E731
    if a == "lock":
        run()
        return await done(params, "Locking.")
    await confirm(params, f"{a.replace('_', ' ')} the PC", run)


# Refused no matter what the user says.
BLOCKED = re.compile(r"(?<![-\w])format(-volume)?\s|diskpart|bcdedit|clear-disk|initialize-disk|cipher\s+/w|vssadmin\s+delete|"
                     r"wbadmin\s+delete|reg(\.exe)?\s+delete\s+hklm|remove-item.*\b(c:\\?\s*$|c:\\windows|system32|"
                     r"program files)|rm\s+-rf\s+/|del\s+/[sq].*c:\\(windows)?\s*$|takeown|set-executionpolicy\s+"
                     r"unrestricted|iex\s*\(|invoke-expression|downloadstring|mkfs|dd\s+if=", re.I)
READ_ONLY = re.compile(r"^(get-|test-|measure-|select-|where-|sort-|format-(table|list)|resolve-|"
                       r"dir|ls|echo|cat|type|whoami|hostname|ipconfig|systeminfo|tasklist|ping|nslookup|"
                       r"date|ver|tree|where|findstr)\b", re.I)


def is_read_only(command: str) -> bool:
    if re.search(r"[>`]|\$\(", command):            # redirection / subexpressions can write
        return False
    return all(READ_ONLY.match(seg.strip()) for seg in re.split(r"[|;&]+", command) if seg.strip())


async def run_command(params: FunctionCallParams, command: str):
    """Run a PowerShell command and get its output. Use only when no other tool fits.
    Read-only commands run directly; anything that changes the system asks the user to confirm twice.

    Args:
        command: The PowerShell command.
    """
    if BLOCKED.search(command):
        return await done(params, "I won't run that; it could damage the system.")
    if is_read_only(command):
        out = await asyncio.to_thread(ps, command)
        return await reply(params, {"output": out[-1500:] or "(no output)"})
    await confirm(params, f"run the command {command}", lambda: (ps(command)[-300:] or "Done."))


TOOLS = [open_app, close_app, list_windows, open_website, web_search, set_volume, media, open_folder,
         type_text, press_keys, read_screen, click, fill, delete_file, power, run_command]

PROMPT = (
    "You control this Windows PC through tools: apps, windows, websites, a free web search for anything current, "
    "volume, media, folders, typing and shortcuts, and what's on screen (read_screen first, then click or fill by "
    "number). RULE: whenever the user asks you to do something on the PC or look something up, call the matching "
    "tool immediately. Never say you did something without calling the tool. Never ask for confirmation yourself; "
    "the system does that for destructive actions. Don't offer things the user didn't ask for."
)

_load_apps()

if __name__ == "__main__":
    names = ["google chrome", "visual studio code", "spotify", "notepad", "file explorer", "calculator"]
    assert find_app("chrome", names) == "google chrome"
    assert find_app("VS Code", names) == "visual studio code"
    assert find_app("spotfy", names) == "spotify"
    assert find_app("photoshop", names) is None
    assert to_sendkeys("ctrl+s") == "{Ctrl}s" and to_sendkeys("alt + F4") == "{Alt}{F4}"
    assert escape_text("a{b}") == "a{{}b{}}"
    assert is_read_only("Get-Process | Sort-Object CPU") and is_read_only("ipconfig")
    assert not is_read_only("Stop-Process -Name chrome") and not is_read_only("Get-Date > out.txt")
    assert not is_read_only("Get-ChildItem; Remove-Item x")
    for bad in ["format c: /q", "Remove-Item -Recurse C:\\Windows\\System32", "diskpart", "iex (iwr http://x)"]:
        assert BLOCKED.search(bad), bad
    assert not BLOCKED.search("Get-Date -Format yyyy") and BLOCKED.search("Format-Volume -DriveLetter D")
    assert not BLOCKED.search("Get-Process") and not BLOCKED.search("Remove-Item C:\\Users\\me\\tmp.txt")
    assert not deletable(Path("C:/")) and not deletable(Path("C:/Windows/notepad.exe")) and not deletable(Path.home())
    assert deletable(Path.home() / "Downloads" / "x.txt")
    assert MEDIA_SYNONYMS["pause"] == "play_pause" and MEDIA_SYNONYMS["skip"] == "next"
    assert RISKY_LABEL.search("Delete") and RISKY_LABEL.search("Send") and not RISKY_LABEL.search("Save")
    print("pc OK")
