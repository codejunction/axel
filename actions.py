"""Everything Axel does on the PC: plain functions, no Pipecat. Each action returns what to say, or raises
Failed with what to say instead. pc.py wires them to the LLM and to the code-run steps (plan.py).

Guardrails live here too: risk() names the actions that need two spoken yeses, prepare() checks an action
can be done before anyone is asked, and some commands are refused outright.
Self-check: uv run actions.py   (pure parts only; nothing on the PC is touched)
"""

import asyncio
import ctypes
import difflib
import json
import os
import re
import subprocess
import threading
import time
import webbrowser
import winreg
from ctypes import wintypes
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, quote_plus

import uiautomation as auto
from loguru import logger

NO_WINDOW = 0x08000000
CACHE = Path.home() / ".cache" / "axel"
UIA_TIMEOUT = 15  # seconds before a hung app counts as not responding
user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32


class Failed(Exception):
    """An action that couldn't be done. The message is spoken as is."""


# ---------------------------------------------------------------- plumbing
def ps(command: str, timeout: int = 30) -> str:
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
                       capture_output=True, text=True, timeout=timeout, creationflags=NO_WINDOW)
    return (r.stdout + r.stderr).strip()


async def uia(fn, timeout: float = UIA_TIMEOUT):
    """Run a blocking UI Automation / COM call on a worker thread with COM initialised. A hung app can't
    freeze Axel: after `timeout` the call is abandoned (its thread finishes on its own)."""
    def run():
        with auto.UIAutomationInitializerInThread():
            return fn()
    try:
        return await asyncio.wait_for(asyncio.to_thread(run), timeout)
    except asyncio.TimeoutError:
        raise Failed("That app isn't responding.") from None


def wait_until(check, timeout: float) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.1)
    return False


# ---------------------------------------------------------------- apps and windows
_apps: dict[str, str] = {}  # lower-case Start menu name -> AppID
ALIASES = {"vs code": "visual studio code", "vscode": "visual studio code", "code": "visual studio code",
           "chrome": "google chrome", "edge": "microsoft edge", "files": "file explorer", "explorer": "file explorer",
           "my files": "file explorer", "terminal": "terminal", "command prompt": "command prompt", "cmd": "command prompt",
           "powershell": "windows powershell", "store": "microsoft store", "teams": "microsoft teams",
           "outlook": "outlook", "mail": "outlook", "calendar": "outlook", "word": "word", "excel": "excel",
           "powerpoint": "powerpoint", "camera": "camera", "photos": "photos", "clock": "clock", "alarms": "clock"}
EXE = {"google chrome": "chrome", "microsoft edge": "msedge", "visual studio code": "code", "word": "winword",
       "excel": "excel", "powerpoint": "powerpnt", "outlook": "olk", "file explorer": "explorer",
       "microsoft teams": "ms-teams", "terminal": "windowsterminal", "settings": "systemsettings",
       "calculator": "calculatorapp", "task manager": "taskmgr", "paint": "mspaint", "photos": "photos"}
NOT_APPS = {"Axel", "Program Manager", "Taskbar", ""}  # the notch itself, the desktop, the taskbar


def load_apps():
    """Start menu apps take ~17s to list, so use the cached list and refresh it in the background."""
    f = CACHE / "apps.json"
    if f.exists():
        _apps.update(json.loads(f.read_text(encoding="utf8")))

    def refresh():
        try:
            items = json.loads(ps("Get-StartApps | Select-Object Name, AppID | ConvertTo-Json -Compress", 120))
            fresh = {i["Name"].lower(): i["AppID"] for i in items if i.get("Name")}
            _apps.clear()
            _apps.update(fresh)
            CACHE.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(fresh), encoding="utf8")
        except Exception as e:
            logger.warning(f"app list refresh failed: {e}")
    threading.Thread(target=refresh, daemon=True).start()


def find_app(name: str, names=None, strict: bool = False) -> str | None:
    """Best Start menu name for what the user said ("vs code" -> "visual studio code"), or None.
    strict: only near-certain matches (code acting on its own, without the LLM, must not guess wildly)."""
    names = list(_apps if names is None else names)
    q = ALIASES.get(name.lower().strip(), name.lower().strip())
    if q in names:
        return q
    if len(q) < 3:
        return None
    hits = [n for n in names if q in n] or [n for n in names if n in q and len(n) > 3]
    if hits:
        return min(hits, key=len)
    close = difflib.get_close_matches(q, names, n=1, cutoff=0.8 if strict else 0.6)
    return close[0] if close else None


def exact_app(name: str) -> str | None:
    """An installed app that is clearly what was said ("spotify"), not a loose match ("google" -> Chrome)."""
    q = ALIASES.get(name.lower().strip(), name.lower().strip())
    return q if q in _apps else next(iter(difflib.get_close_matches(q, list(_apps), n=1, cutoff=0.88)), None)


def process_name(pid: int) -> str:
    """'chrome' for a Chrome window's process id."""
    h = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return ""
    try:
        buf, n = ctypes.create_unicode_buffer(512), ctypes.c_ulong(512)
        return Path(buf.value).stem.lower() if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)) else ""
    finally:
        kernel32.CloseHandle(h)


def windows():
    """Top-level app windows, minimized ones included."""
    return [w for w in auto.GetRootControl().GetChildren()
            if w.ControlTypeName in ("WindowControl", "PaneControl") and w.Name not in NOT_APPS]


def find_windows(name: str) -> list:
    """Windows of the app the user named: by its process first ("code" is VS Code, not a tab titled 'code'),
    then by title."""
    q = name.lower().strip()
    app = ALIASES.get(q, q)
    exe = EXE.get(app, app.replace(" ", ""))
    wins = windows()
    by_exe = [w for w in wins if process_name(w.ProcessId) == exe]
    return by_exe or [w for w in wins if len(q) >= 3 and q in w.Name.lower()]


def front_window():
    w = auto.GetForegroundControl()
    w = w.GetTopLevelControl() if w else None
    return w if w and w.Name not in NOT_APPS else None


def app_label(title: str) -> str:
    """'claude - YouTube - Google Chrome' -> 'Google Chrome' (the app part of a window title)."""
    return title.rsplit(" - ", 1)[-1].strip() or title


# Apps whose own keys and boxes Axel knows, by process: commands act inside them ("new tab" in VS Code is a new file)
APP_KINDS = {"chrome": "browser", "msedge": "browser", "firefox": "browser", "brave": "browser", "opera": "browser",
             "code": "code", "cursor": "code", "windsurf": "code", "code - insiders": "code",
             "windowsterminal": "terminal", "notepad": "notepad", "winword": "word"}


def app_kind(w) -> str:
    """'browser', 'code', 'explorer', ... for a window (its process name for other apps, '' for none)."""
    if not w:
        return ""
    p = process_name(w.ProcessId)
    if p == "explorer":  # explorer.exe also runs the desktop and the taskbar
        return "explorer" if w.ClassName == "CabinetWClass" else ""
    return APP_KINDS.get(p, p)


def front_app(want_url: bool = False) -> tuple[str, str | None]:
    """(kind of the app in front, the address its tab shows if it's a browser and want_url). ~4 ms; reading the
    address bar adds ~150 ms."""
    w = front_window()
    kind = app_kind(w)
    return kind, (browser_url(w) if want_url and kind == "browser" else None)


def outside_pages(w, budget: float = 1.0):
    """A window's controls breadth first, without going into web pages or documents (they can be huge)."""
    end, todo = time.monotonic() + budget, [w]
    while todo and time.monotonic() < end:
        for c in todo.pop(0).GetChildren():
            yield c
            if c.ControlTypeName != "DocumentControl":
                todo.append(c)


async def launch(name: str, task=None) -> str:
    """Switch to the app if it's open, else start it from the Start menu and wait for its window."""
    global _browser
    win = await uia(lambda: (lambda ws: ws and (ws[0].SetActive(), (ws[0].Name, ws[0].NativeWindowHandle))[1])(find_windows(name)))
    if win:
        _browser = next((b for b in BROWSERS if b in win[0].lower()), _browser)
        if task:
            task.tab = False  # the user's own window: never navigate away from their page
            task.window = win[1]
        await asyncio.sleep(0.3)
        return f"Switched to {app_label(win[0])}."
    key = find_app(name)
    if not key:
        raise Failed(f"I couldn't find an app called {name}.")
    before = user32.GetForegroundWindow()
    subprocess.Popen(["explorer.exe", f"shell:AppsFolder\\{_apps[key]}"], creationflags=NO_WINDOW)
    browser = next((b for b in BROWSERS if b in key), None)
    _browser = browser or _browser
    appeared = await asyncio.to_thread(wait_new_window, before)  # the next step (typing, a URL) needs it in front
    if task:
        task.tab = bool(browser)  # a browser we just started shows a fresh tab
        task.window = user32.GetForegroundWindow() if appeared else 0
    return f"Opening {key.title()}."


def wait_new_window(before: int, timeout: float = 8.0) -> bool:
    """Block until a different window comes to the front (a just-launched app), then let it settle."""
    if wait_until(lambda: user32.GetForegroundWindow() not in (0, before), timeout):
        time.sleep(0.5)
        return True
    return False


SW = {"minimize": 6, "maximize": 3, "restore": 9}
SNAP = {"snap_left": "win+left", "snap_right": "win+right"}
WINDOW_DONE = {"minimize": "Minimized.", "maximize": "Maximized.", "restore": "Restored.", "snap_left": "Snapped left.",
               "snap_right": "Snapped right.", "focus": "There you go."}


def targets(app: str) -> list:
    if app and app.lower() not in ("this", "it", "this window", "the window", "that"):
        return find_windows(app)
    w = front_window()
    return [w] if w else []


def window_action(action: str, app: str = "") -> str:
    wins = targets(app)
    if not wins:
        raise Failed(f"I don't see {app} open." if app else "There's no window in front.")
    if action == "close":
        for w in wins:
            user32.PostMessageW(w.NativeWindowHandle, 0x0010, 0, 0)  # WM_CLOSE: the app can still ask to save
        return f"Closed {app_label(wins[0].Name)}."
    w = wins[0]
    if action in SW:
        user32.ShowWindow(w.NativeWindowHandle, SW[action])
        if action != "minimize":
            w.SetActive()
    elif action in SNAP:
        w.SetActive()
        time.sleep(0.2)
        send_keys(SNAP[action])
    elif action == "focus":
        w.SetActive()
    else:
        raise Failed("I can minimize, maximize, restore, snap or close a window.")
    return WINDOW_DONE[action]


# ---------------------------------------------------------------- browser and websites
BROWSERS = {"chrome": "chrome.exe", "edge": "msedge.exe", "firefox": "firefox.exe", "brave": "brave.exe",
            "opera": "opera.exe"}  # name in the app / process -> executable
_browser: str | None = None  # the browser the user last opened or switched to
SITES = {"youtube": "youtube.com", "google": "google.com", "gmail": "mail.google.com", "google drive": "drive.google.com",
         "google docs": "docs.google.com", "google sheets": "sheets.google.com", "google maps": "maps.google.com",
         "google calendar": "calendar.google.com", "google photos": "photos.google.com", "amazon": "amazon.com",
         "github": "github.com", "wikipedia": "wikipedia.org", "reddit": "reddit.com", "x": "x.com", "twitter": "x.com",
         "facebook": "facebook.com", "instagram": "instagram.com", "linkedin": "linkedin.com", "netflix": "netflix.com",
         "spotify": "open.spotify.com", "whatsapp": "web.whatsapp.com", "chatgpt": "chatgpt.com", "claude": "claude.ai",
         "outlook": "outlook.live.com", "stack overflow": "stackoverflow.com", "twitch": "twitch.tv", "bing": "bing.com",
         "duckduckgo": "duckduckgo.com", "google news": "news.google.com", "hacker news": "news.ycombinator.com",
         "prime video": "primevideo.com", "disney plus": "disneyplus.com", "pinterest": "pinterest.com",
         "ebay": "ebay.com", "maps": "maps.google.com", "news": "news.google.com", "translate": "translate.google.com",
         "google translate": "translate.google.com"}
SEARCH_URLS = {"youtube": "https://www.youtube.com/results?search_query={}", "google": "https://www.google.com/search?q={}",
               "google images": "https://www.google.com/search?tbm=isch&q={}", "google maps": "https://www.google.com/maps/search/{}",
               "amazon": "https://www.amazon.com/s?k={}", "github": "https://github.com/search?q={}",
               "wikipedia": "https://en.wikipedia.org/w/index.php?search={}", "reddit": "https://www.reddit.com/search/?q={}",
               "x": "https://x.com/search?q={}", "spotify": "https://open.spotify.com/search/{}",
               "stack overflow": "https://stackoverflow.com/search?q={}", "bing": "https://www.bing.com/search?q={}",
               "ebay": "https://www.ebay.com/sch/i.html?_nkw={}", "netflix": "https://www.netflix.com/search?q={}"}
SEARCH_ALIASES = {"twitter": "x", "maps": "google maps", "images": "google images", "stackoverflow": "stack overflow"}


def host(url: str) -> str:
    return re.sub(r"^(https?://)?(www\.|en\.|m\.)?", "", url.lower()).split("/")[0]


def site_of(url: str) -> str | None:
    """The searchable site a url belongs to: 'youtube.com' -> 'youtube' (None if we can't search it)."""
    h = host(url)
    return next((k for k, v in SEARCH_URLS.items() if host(v) == h), None)


FILE_EXTS = {".pdf", ".doc", ".docx", ".xls", ".xlsx", ".csv", ".ppt", ".pptx", ".txt", ".md", ".rtf", ".png", ".jpg",
             ".jpeg", ".gif", ".webp", ".heic", ".mp4", ".mov", ".mkv", ".avi", ".mp3", ".wav", ".m4a", ".flac",
             ".zip", ".rar", ".7z", ".json", ".py", ".js", ".html", ".exe", ".msi", ".iso", ".epub"}


def site_url(name: str) -> str | None:
    """'youtube' -> 'youtube.com', 'stripe.com' -> 'stripe.com', 'report.pdf' -> None (that's a file)."""
    name = name.lower().strip().replace(" dot com", ".com").replace(" dot ", ".")
    if name in SITES:
        return SITES[name]
    if not re.fullmatch(r"[\w-]+(\.[\w-]+)+(/\S*)?", name) or Path(name.split("/")[0]).suffix in FILE_EXTS:
        return None
    return name


def app_path(exe: str) -> str | None:
    for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            return winreg.QueryValue(root, rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe}").strip('"')
        except OSError:
            pass
    return None


def front_is_browser() -> bool:
    return app_kind(front_window()) == "browser"


def browser_url(w) -> str | None:
    """What a browser window's address bar shows ('youtube.com/results?...'): its first edit box outside the page.
    None if it has no address bar (Chrome's profile picker, an installed web app's window)."""
    for c in outside_pages(w, 2.0):  # found in ~0.15 s; more when the PC is busy
        if c.ControlTypeName == "EditControl":
            try:
                return c.GetValuePattern().Value
            except Exception:
                return ""
    return None


def new_tab_page(title: str) -> bool:
    return bool(re.match(r"new tab\b", title, re.I))


def in_address_bar(c) -> bool:
    """Is the focused control the browser's address bar (an edit box outside the web page)?"""
    if not c or c.ControlTypeName != "EditControl":
        return False
    for _ in range(25):
        c = c.GetParentControl()
        if not c or c.ControlTypeName == "DocumentControl":
            return not c
    return True


def front_title() -> str:
    w = front_window()
    return w.Name if w else ""


def navigate_here(url: str, new_tab: bool = False, wait: bool = True) -> bool:
    """Go to url in the browser window in front (in a new tab of it with new_tab): address bar, paste, enter,
    and with `wait` until the page title changes (a next step needs the page). False (nothing typed) if the
    address bar didn't take focus: keys must never land in the page."""
    auto.SendKeys("{Ctrl}t" if new_tab else "{Ctrl}l", 0.05)
    if not wait_until(lambda: in_address_bar(auto.GetFocusedControl()), 1.5):
        return False
    before = front_title()
    type_into(url)
    auto.SendKeys("{Delete}{Enter}", 0.02)  # {Delete} drops Chrome's inline autocomplete
    if wait:
        wait_until(lambda: front_title() != before, 5)
    return True


def front_browser() -> tuple[str, str, str] | None:
    """(browser name, address, title) of the browser window in front, or None (also without an address bar)."""
    w = front_window()
    if app_kind(w) != "browser" or (url := browser_url(w)) is None:
        return None
    p = process_name(w.ProcessId)
    return next((b for b, e in BROWSERS.items() if Path(e).stem == p), p), url, w.Name


async def open_url(url: str, task=None, browser: str | None = None):
    """Open url in the browser window in front, if there is one (and it's the browser named, if any): in the tab
    it shows when that's a new tab, the same site, or a tab this request opened; else in a new tab of that same
    window, so a page on another site is never navigated away from. No browser in front: a new tab in the browser
    named or used last, else the default browser."""
    global _browser
    url = url if "://" in url else "https://" + url
    front = await uia(front_browser)
    if front and (not browser or front[0] == browser):
        here = (task and task.tab) or not front[1] or new_tab_page(front[2]) or host(front[1]) == host(url)  # '': new tab page
        more = bool(task and task.next)  # the step being run is already counted: next is the one after it
        if await uia(lambda: navigate_here(url, new_tab=not here, wait=more)):
            _browser = front[0]
            if task:
                task.tab, task.window = True, user32.GetForegroundWindow()
            return
    if browser:
        _browser = browser
    exe = _browser and app_path(BROWSERS[_browser])
    if exe:
        subprocess.Popen([exe, url], creationflags=NO_WINDOW)
    elif browser:
        raise Failed(f"I can't find {browser} on this PC.")
    else:
        webbrowser.open(url)
    if task:
        task.tab = True
        await uia(lambda: wait_until(front_is_browser, 3))  # so the next step finds the tab in front
        task.window = user32.GetForegroundWindow()


def search_url(site: str, query: str) -> str:
    site = SEARCH_ALIASES.get(site.lower(), site.lower())
    if site not in SEARCH_URLS:
        raise Failed(f"I can't search {site} yet.")
    q = quote(query) if "{}" in SEARCH_URLS[site].split("?")[0] else quote_plus(query)  # path vs query string
    return SEARCH_URLS[site].format(q)


LLM_MODEL = os.getenv("AXEL_LLM", "qwen3.5:2b")
LLM_URL = "http://127.0.0.1:11434/v1/chat/completions"  # 127.0.0.1: Windows tries IPv6 first for "localhost"


def compose(request: str) -> str:
    """Write the text for 'write a short poem about cats' (the model only writes; code types it in).
    Asking for plain text is far more reliable with a small model than asking it to pick a tool mid-request."""
    import urllib.request

    body = {"model": LLM_MODEL, "reasoning_effort": "none", "messages": [
        {"role": "system", "content": "Write the text the user asks for. It is typed straight into their app, so reply "
                                      "with only that text: no intro, no quotes, no markdown, no emoji."},
        {"role": "user", "content": request}]}
    req = urllib.request.Request(LLM_URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    text = json.load(urllib.request.urlopen(req, timeout=90))["choices"][0]["message"]["content"] or ""
    text = re.sub(r"<think>.*?</think>|[*#`]", "", text, flags=re.S).strip().strip('"')
    if not text:
        raise Failed("I couldn't come up with anything, sorry.")
    return text


def web_search(query: str) -> list[str]:
    """Free web search (DuckDuckGo's ddgs: tries several engines, no API key)."""
    from ddgs import DDGS

    try:
        return [f"{r['title']}: {r['body'][:300]}" for r in DDGS(timeout=8).text(query, max_results=4)]
    except Exception as e:
        logger.warning(f"web search failed: {e}")
        return []


# ---------------------------------------------------------------- keyboard and typing
VK = {"ctrl": 0x11, "control": 0x11, "alt": 0x12, "shift": 0x10, "win": 0x5B, "windows": 0x5B, "enter": 0x0D,
      "return": 0x0D, "tab": 0x09, "esc": 0x1B, "escape": 0x1B, "delete": 0x2E, "del": 0x2E, "backspace": 0x08,
      "space": 0x20, "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27, "home": 0x24, "end": 0x23,
      "pageup": 0x21, "pagedown": 0x22, **{f"f{i}": 0x6F + i for i in range(1, 13)}}
EXTENDED = {0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E, 0x5B}  # arrows, home/end, page keys, del, win
SHORTCUTS = {"save": "ctrl+s", "save as": "ctrl+shift+s", "copy": "ctrl+c", "paste": "ctrl+v", "cut": "ctrl+x",
             "undo": "ctrl+z", "redo": "ctrl+y", "select all": "ctrl+a", "find": "ctrl+f", "print": "ctrl+p",
             "new tab": "ctrl+t", "close tab": "ctrl+w", "reopen closed tab": "ctrl+shift+t", "next tab": "ctrl+tab",
             "previous tab": "ctrl+shift+tab", "address bar": "ctrl+l", "reload": "f5", "go back": "alt+left",
             "go forward": "alt+right", "new window": "ctrl+n", "switch app": "alt+tab", "quit app": "alt+f4",
             "close window": "alt+f4", "minimize window": "win+down", "maximize window": "win+up",
             "snap left": "win+left", "snap right": "win+right", "show desktop": "win+d", "screenshot": "win+shift+s",
             "full screen": "f11", "zoom in": "ctrl+=", "zoom out": "ctrl+-", "reset zoom": "ctrl+0",
             "task manager": "ctrl+shift+escape", "clipboard history": "win+v", "emoji picker": "win+.",
             "bold": "ctrl+b", "italic": "ctrl+i", "underline": "ctrl+u", "new folder": "ctrl+shift+n",
             "rename": "f2", "file explorer": "win+e", "run dialog": "win+r", "start menu": "win",
             "enter": "enter", "escape": "escape", "tab": "tab", "space": "space", "backspace": "backspace",
             "delete": "delete", "up": "up", "down": "down", "left": "left", "right": "right", "home": "home",
             "end": "end", "page up": "pageup", "page down": "pagedown", **{f"f{i}": f"f{i}" for i in range(1, 13)}}
# What a name means in the app in front, before SHORTCUTS (None: no such thing there; VS Code's F5 runs code)
APP_SHORTCUTS = {
    "code": {"terminal": "ctrl+`", "new terminal": "ctrl+shift+`", "command palette": "ctrl+shift+p",
             "new file": "ctrl+n", "new tab": "ctrl+n", "new window": "ctrl+shift+n", "sidebar": "ctrl+b",
             "split editor": "ctrl+\\", "format document": "shift+alt+f", "comment line": "ctrl+/",
             "go to definition": "f12", "problems": "ctrl+shift+m", "run code": "f5", "stop running": "shift+f5",
             "files": "ctrl+shift+e", "source control": "ctrl+shift+g", "extensions": "ctrl+shift+x",
             "quick open": "ctrl+p", "reload": None},
    "browser": {"bookmark": "ctrl+d", "history": "ctrl+h", "downloads": "ctrl+j", "incognito window": "ctrl+shift+n",
                "developer tools": "f12"},
    "explorer": {"go up": "alt+up"},
    "terminal": {"new tab": "ctrl+shift+t", "close tab": "ctrl+shift+w", "copy": "ctrl+shift+c", "find": "ctrl+shift+f"},
}
APP_NAMES = {"browser": "the web browser", "code": "VS Code", "explorer": "File Explorer", "terminal": "Terminal",
             "notepad": "Notepad", "word": "Word"}
RISKY_KEYS = {"alt+f4", "ctrl+w", "ctrl+q", "delete", "shift+delete", "ctrl+shift+delete", "ctrl+shift+w"}
RISKY_KEY_WHAT = {"close tab": "close this tab", "quit app": "quit this app", "close window": "close this window",
                  "delete": "press delete"}


def keys_for(name: str, kind: str) -> str:
    own = APP_SHORTCUTS.get(kind, {})
    if name in own:
        if not own[name]:
            raise Failed(f"That doesn't work in {APP_NAMES.get(kind, 'this app')}.")
        return own[name]
    if name not in SHORTCUTS:
        raise Failed("That shortcut doesn't work in this app.")
    return SHORTCUTS[name]


def key_codes(keys: str) -> list[int]:
    """'ctrl+shift+p' -> virtual-key codes, modifiers first."""
    codes = []
    for p in (p.strip().lower() for p in re.split(r"(?<=\w)\s*\+\s*", keys) if p.strip()):
        code = VK.get(p) if p in VK else (user32.VkKeyScanW(ord(p)) & 0xFF if len(p) == 1 else 0xFF)
        if code == 0xFF:
            raise Failed(f"I don't know the key {p}.")
        codes.append(code)
    return codes


def send_keys(keys: str) -> str:
    """Press a combination. Not uiautomation's SendKeys: it flags every key as extended, which turns Alt into
    the right Alt key (alt+up did nothing in File Explorer). Only the keys that are extended get the flag."""
    codes = key_codes(keys)
    for down in (True, False):
        for code in (codes if down else reversed(codes)):
            user32.keybd_event(code, user32.MapVirtualKeyW(code, 0), (0 if down else 2) | (code in EXTENDED), 0)
            time.sleep(0.01)
    return "Done."


def escape_text(text: str) -> str:
    return re.sub(r"([{}])", r"{\1}", text)


# Own copies of the clipboard API with proper 64-bit types (setting argtypes on ctypes.windll would change
# them for uiautomation too).
_u32, _k32 = ctypes.WinDLL("user32", use_last_error=True), ctypes.WinDLL("kernel32", use_last_error=True)
for _f, _res, _args in [
        (_u32.OpenClipboard, wintypes.BOOL, [wintypes.HWND]), (_u32.CloseClipboard, wintypes.BOOL, []),
        (_u32.EmptyClipboard, wintypes.BOOL, []), (_u32.EnumClipboardFormats, wintypes.UINT, [wintypes.UINT]),
        (_u32.GetClipboardData, wintypes.HANDLE, [wintypes.UINT]),
        (_u32.SetClipboardData, wintypes.HANDLE, [wintypes.UINT, wintypes.HANDLE]),
        (_u32.GetClipboardFormatNameW, ctypes.c_int, [wintypes.UINT, wintypes.LPWSTR, ctypes.c_int]),
        (_k32.GlobalLock, wintypes.LPVOID, [wintypes.HGLOBAL]), (_k32.GlobalUnlock, wintypes.BOOL, [wintypes.HGLOBAL]),
        (_k32.GlobalSize, ctypes.c_size_t, [wintypes.HGLOBAL]), (_k32.GlobalAlloc, wintypes.HGLOBAL, [wintypes.UINT, ctypes.c_size_t])]:
    _f.restype, _f.argtypes = _res, _args
GDI_FORMATS = {2, 3, 9, 14}         # handles, not memory: Windows rebuilds them from the DIB / metafile data
SYNTHESIZED = {1, 7}                # CF_TEXT, CF_OEMTEXT: Windows makes these from CF_UNICODETEXT
OLE_PRIVATE = {"DataObject", "Ole Private Data", "Ole Clipboard Persist On Flush"}  # pointers into the source app


def _open_clipboard() -> bool:
    return wait_until(lambda: _u32.OpenClipboard(None), 0.5)  # another app may hold it for a moment


def clipboard_save() -> list[tuple[int, bytes]] | None:
    """Every memory-based clipboard format (text, rich text, HTML, images, copied files), or None if busy."""
    if not _open_clipboard():
        return None
    items, fmt, name = [], 0, ctypes.create_unicode_buffer(128)
    try:
        while fmt := _u32.EnumClipboardFormats(fmt):
            if fmt in GDI_FORMATS or fmt in SYNTHESIZED:
                continue
            if fmt >= 0xC000 and _u32.GetClipboardFormatNameW(fmt, name, 128) and name.value in OLE_PRIVATE:
                continue
            h = _u32.GetClipboardData(fmt)
            p = h and _k32.GlobalLock(h)
            if p:
                items.append((fmt, ctypes.string_at(p, _k32.GlobalSize(h))))
                _k32.GlobalUnlock(h)
    finally:
        _u32.CloseClipboard()
    return items


def clipboard_restore(items: list[tuple[int, bytes]] | None):
    if items is None or not _open_clipboard():
        return
    try:
        _u32.EmptyClipboard()
        for fmt, data in items:
            h = _k32.GlobalAlloc(0x0002, max(1, len(data)))  # GMEM_MOVEABLE; the clipboard owns it after Set
            p = _k32.GlobalLock(h)
            ctypes.memmove(p, data, len(data))
            _k32.GlobalUnlock(h)
            _u32.SetClipboardData(fmt, h)
    finally:
        _u32.CloseClipboard()


def type_into(text: str):
    """Put text into the focused field by pasting it, then put the user's clipboard back exactly as it was.
    Typing key by key garbles in apps like the new Notepad ("hello from axel" -> "hello mmmm llll"), even
    with Unicode key events, while a paste lands exactly."""
    saved = clipboard_save()
    auto.SetClipboardText(text)
    auto.SendKeys("{Ctrl}v", 0.02)
    time.sleep(0.35)  # let the app read the clipboard before it changes back
    clipboard_restore(saved)


TERMINALS = {"windowsterminal", "openconsole", "cmd", "powershell", "pwsh", "conhost", "wezterm-gui", "alacritty",
             "mintty", "wsl", "bash", "putty", "kitty"}


def typing_problem(text: str, expect_window: int = 0) -> str | None:
    """Why typing here would be a mistake, or None. Learned the hard way: text meant for Notepad once landed in a
    locked web app's password box because Notepad wasn't in front."""
    f = auto.GetFocusedControl()
    try:
        if f is not None and f.IsPassword:
            return "That's a password box, so I won't type there."
    except Exception:
        pass
    if expect_window and user32.GetForegroundWindow() != expect_window:
        return "The window I opened isn't in front anymore, so I didn't type."
    if "\n" in text.strip():
        w = front_window()
        name = (f.Name if f else "").lower()
        if (w and process_name(w.ProcessId) in TERMINALS) or "terminal" in name:
            return "That's a terminal, and typing several lines there would run them, so I didn't."
    return None


def type_checked(text: str, expect_window: int = 0):
    if problem := typing_problem(text, expect_window):
        raise Failed(problem)
    type_into(text)


# Boxes inside apps: (apps it works in, keys that open the box, seconds before enter)
IN_APP = {"quick_open": ({"code"}, "ctrl+p", 0), "search": ({"code"}, "ctrl+shift+f", 0.2),
          "find": ({"browser", "code", "notepad", "word", "explorer"}, "ctrl+f", 0.2), "go_to_line": ({"code"}, "ctrl+g", 0.2)}
IN_APP_DONE = {"search": "Searching for {}.", "find": "Looking for {}.", "go_to_line": "Line {}."}


EDITOR_NAME = re.compile(r"the editor is not accessible|editor content", re.I)  # VS Code's editor is an edit box too


def new_box(before):
    """The box that just took focus, or None: not there yet (an app still loading focuses a bare pane), the same
    control as before, or the document editor itself. VS Code's quick open reports its highlighted row as
    focused until something is typed, so a list row counts too; after typing, the focus must be a text box."""
    f = auto.GetFocusedControl()
    if (f is None or f.ControlTypeName not in ("EditControl", "ListItemControl")
            or (before is not None and auto.ControlsAreSame(f, before))):
        return None
    return None if EDITOR_NAME.match(f.Name or "") else f


def result_rows(box, hwnd: int) -> list[str]:
    """The result list of a quick-open box (VS Code's sits a few levels above its input), top row first."""
    p = box
    for _ in range(8):
        p = p.GetParentControl()
        if p is None or p.NativeWindowHandle == hwnd:
            return []
        try:
            rows = [c.Name for c, _ in auto.WalkControl(p, maxDepth=8) if c.ControlTypeName == "ListItemControl"]
        except Exception:  # the list changed under us while it was being read: try again on the next look
            return []
        if rows:
            return rows
    return []


def landed(text: str) -> bool:
    """Did typed text end up in the box that has focus (and not in the document)?"""
    f = auto.GetFocusedControl()
    if f is None:
        return False
    if f.ControlTypeName == "EditControl" and not EDITOR_NAME.match(f.Name or ""):
        try:
            return text in f.GetValuePattern().Value
        except Exception:
            return True  # a text box that can't be read back
    # VS Code keeps a list row focused: "guard.py", "Go to line 40, column 1. Press Enter to navigate."
    return f.ControlTypeName == "ListItemControl" and text.lower() in (f.Name or "").lower()


def in_app(do: str, text: str) -> str:
    """Use the app's own box: quick open a file in VS Code, search the project, find on the page, go to a line,
    switch tabs. Types only into a box that has just opened (never the document), checks the text landed there,
    and in quick open presses enter only once the top result is the file asked for."""
    w = front_window()
    kind = app_kind(w)
    if do == "tab":
        return switch_tab(w, text)
    apps, keys, pause = IN_APP[do]
    if kind not in apps:
        raise Failed(f"I can't do that in {APP_NAMES.get(kind, 'this app')}.")
    hwnd, title, before = w.NativeWindowHandle, w.Name, auto.GetFocusedControl()
    send_keys(keys)
    box, end = None, time.monotonic() + 2.0
    while not (box := new_box(before)) and time.monotonic() < end:
        time.sleep(0.1)
    if not box:
        raise Failed("Nothing opened to type in, so I didn't.")
    type_checked(text, hwnd)
    f = auto.GetFocusedControl()
    if f is not None and EDITOR_NAME.match(f.Name or ""):
        auto.SendKeys("{Ctrl}z", 0.02)  # it went into the file: take it back out
        raise Failed("That went into the file instead, so I undid it.")
    if not wait_until(lambda: landed(text), 2):  # a busy app updates its box a moment later
        auto.SendKeys("{Esc}", 0.02)
        raise Failed("That didn't go where I expected, so I stopped.")
    box = auto.GetFocusedControl()
    if do != "quick_open":
        time.sleep(pause)
        auto.SendKeys("{Enter}", 0.02)
        return IN_APP_DONE[do].format(text)
    # Right after typing the list can still show the old rows, and in a project that just opened the file
    # search takes seconds: wait for the top row to be the file (or "No matching results").
    want = Path(text).stem.lower()

    def top():
        rows = result_rows(box, hwnd)
        return rows[0] if rows and (want in rows[0].lower() or rows[0].startswith("No matching")) else None
    first_row, end = None, time.monotonic() + 8
    while not (first_row := top()) and time.monotonic() < end:
        time.sleep(0.2)
    if not first_row or first_row.startswith("No matching"):
        auto.SendKeys("{Esc}", 0.02)
        raise Failed(f"I couldn't find {text} in this project.")
    auto.SendKeys("{Enter}", 0.02)
    if wait_until(lambda: front_title() != title, 2) or want in front_title().lower():
        return f"Opened {first_row.split(',')[0]}."
    raise Failed(f"I couldn't open {text}.")


ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
            "ninth": 9, "tenth": 10}


def tab_title(name: str) -> str:
    """'(82) YouTube - Memory usage - 205 MB' -> 'YouTube' (Chrome adds its hover card to the tab's name)."""
    name = re.split(r" - (?:Pinned|Memory usage|Audio playing|Muted|Network error|Crashed)\b", name)[0]
    return re.sub(r"^\(\d+\)\s*", "", name).strip()


def switch_tab(w, which: str) -> str:
    """'youtube', '3', 'last': select that tab of the window in front (browsers, Terminal, Notepad, Explorer)."""
    tabs = [c for c in outside_pages(w, 3.0) if c.ControlTypeName == "TabItemControl"] if w else []  # ~0.3 s idle
    if not tabs:
        raise Failed("I don't see any tabs here.")
    which = which.lower().strip()
    n = len(tabs) if which == "last" else ORDINALS.get(which) or (int(which) if which.isdigit() else 0)
    if n:
        if n > len(tabs):
            raise Failed(f"There are only {len(tabs)} tabs.")
        t = tabs[n - 1]
    else:
        t = max(tabs, key=lambda c: label_score(which, tab_title(c.Name)))
        if label_score(which, tab_title(t.Name)) < 0.6:
            raise Failed(f"I don't see a {which} tab.")
    try:
        t.GetSelectionItemPattern().Select()
    except Exception:
        mouse_click(t, tab_title(t.Name))
    return f"Switched to {tab_title(t.Name)}."


WHEEL = {"little": 3, "page": 8, "lot": 25}


def scroll(direction: str, amount: str = "page") -> str:
    """Scroll the window in front: the mouse wheel over its middle (the cursor goes back after), or
    ctrl+home / ctrl+end for the very top or bottom."""
    if direction in ("top", "bottom"):
        send_keys("ctrl+home" if direction == "top" else "ctrl+end")
        return "Top." if direction == "top" else "Bottom."
    w = front_window()
    if not w:
        raise Failed("There's nothing in front to scroll.")
    r = w.BoundingRectangle
    old = auto.GetCursorPos()
    auto.SetCursorPos(r.xcenter(), r.ycenter())
    (auto.WheelDown if direction == "down" else auto.WheelUp)(wheelTimes=WHEEL.get(amount, 8), interval=0.01, waitTime=0)
    auto.SetCursorPos(*old)
    return ""  # the page moving is the answer


# ---------------------------------------------------------------- sound, display, settings
MEDIA_KEYS = {"play_pause": 0xB3, "next": 0xB0, "previous": 0xB1}
MEDIA_DONE = {"play_pause": "Okay.", "next": "Next.", "previous": "Going back."}


def media(action: str) -> str:
    auto.SendKey(MEDIA_KEYS[action])
    return MEDIA_DONE[action]


def _speakers():
    from pycaw.pycaw import AudioUtilities

    return AudioUtilities.GetSpeakers().EndpointVolume


def volume(level: int | None = None, change: int = 0, mute: bool | None = None) -> str:
    ep = _speakers()
    if mute is not None:
        ep.SetMute(int(mute), None)
        return "Muted." if mute else "Unmuted."
    now = round(ep.GetMasterVolumeLevelScalar() * 100)
    new = max(0, min(100, int(level) if level is not None else now + change))
    ep.SetMasterVolumeLevelScalar(new / 100, None)
    if new and ep.GetMute():
        ep.SetMute(0, None)  # "turn it up" while muted should be heard
    return f"Volume {new}."


def brightness(level: int | None = None, change: int = 0) -> str:
    """Laptop screens only (WMI); external monitors don't take it."""
    if level is None:
        cur = ps("(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightness -ErrorAction Stop).CurrentBrightness")
        if not cur.split("\n")[0].strip().isdigit():
            raise Failed("I can't change this screen's brightness.")
        level = int(cur.split("\n")[0]) + change
    level = max(0, min(100, int(level)))
    out = ps("Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightnessMethods -ErrorAction Stop | "
             f"Invoke-CimMethod -MethodName WmiSetBrightness -Arguments @{{Timeout=0; Brightness={level}}} | Out-Null")
    if out:
        raise Failed("I can't change this screen's brightness.")
    return f"Brightness {level}."


def appearance(dark: bool) -> str:
    key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
                         0, winreg.KEY_SET_VALUE)
    for name in ("AppsUseLightTheme", "SystemUsesLightTheme"):
        winreg.SetValueEx(key, name, 0, winreg.REG_DWORD, 0 if dark else 1)
    winreg.CloseKey(key)
    # tell open apps and the taskbar (WM_SETTINGCHANGE "ImmersiveColorSet", skipping hung windows)
    user32.SendMessageTimeoutW(0xFFFF, 0x001A, 0, "ImmersiveColorSet", 0x0002, 200, None)
    return "Dark mode on." if dark else "Light mode on."


SETTINGS = {"bluetooth": "bluetooth", "wifi": "network-wifi", "wi-fi": "network-wifi", "network": "network",
            "internet": "network", "display": "display", "screen": "display", "sound": "sound", "audio": "sound",
            "notifications": "notifications", "power": "powersleep", "battery": "batterysaver", "storage": "storagesense",
            "apps": "appsfeatures", "default apps": "defaultapps", "update": "windowsupdate", "updates": "windowsupdate",
            "windows update": "windowsupdate", "privacy": "privacy", "mouse": "mousetouchpad", "touchpad": "devices-touchpad",
            "keyboard": "keyboard", "language": "regionlanguage", "time": "dateandtime", "date and time": "dateandtime",
            "personalization": "personalization", "background": "personalization-background", "wallpaper":
            "personalization-background", "colors": "colors", "themes": "themes", "lock screen": "lockscreen",
            "account": "yourinfo", "accounts": "yourinfo", "vpn": "network-vpn", "airplane mode": "network-airplanemode",
            "hotspot": "network-mobilehotspot", "printers": "printers", "printer": "printers", "camera": "privacy-webcam",
            "microphone": "privacy-microphone", "night light": "nightlight", "focus": "quiethours",
            "do not disturb": "quiethours", "about": "about", "multitasking": "multitasking", "startup apps": "startupapps"}


def open_settings(page: str = "") -> str:
    key = page.lower().replace(" settings", "").strip()
    if key and key not in SETTINGS:
        raise Failed(f"I don't know the {page} settings page.")
    os.startfile(f"ms-settings:{SETTINGS.get(key, '')}")
    return f"Opening {key} settings." if key else "Opening settings."


# ---------------------------------------------------------------- time, battery, timers
class _Power(ctypes.Structure):
    _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("percent", ctypes.c_ubyte),
                ("saver", ctypes.c_ubyte), ("secs", ctypes.c_ulong), ("full_secs", ctypes.c_ulong)]


def battery() -> tuple[int | None, bool, int | None]:
    """(percent or None without a battery, plugged in, seconds left or None)."""
    s = _Power()
    kernel32.GetSystemPowerStatus(ctypes.byref(s))
    percent = None if s.percent == 255 or s.flag == 128 else s.percent
    return percent, s.ac == 1, None if s.secs == 0xFFFFFFFF else s.secs


def clock(t: datetime) -> str:
    return t.strftime("%I:%M %p").lstrip("0")


def human(seconds: float) -> str:
    """90 -> '1 minute and 30 seconds', 3600 -> '1 hour'."""
    s = int(round(seconds))
    parts = [(s // 3600, "hour"), (s % 3600 // 60, "minute"), (s % 60 if s < 600 else 0, "second")]
    words = [f"{n} {u}{'s' if n != 1 else ''}" for n, u in parts if n]
    return " and ".join(words[:2]) or "0 seconds"


def status(what: str = "all", now: datetime | None = None, power=None) -> str:
    """Spoken answer for 'what time is it' / 'what's the date' / 'how much battery'."""
    now = now or datetime.now()
    out = []
    if what in ("time", "all"):
        out.append(f"It's {clock(now)}.")
    if what in ("date", "all"):
        out.append(f"It's {now.strftime('%A, %B')} {now.day}.")
    if what in ("battery", "all"):
        percent, plugged, secs = power or battery()
        if percent is None:
            out.append("This PC has no battery." if what == "battery" else "")
        else:
            left = f", about {human(secs)} left" if secs and not plugged else ""
            out.append(f"Battery's at {percent} percent{', charging' if plugged and percent < 100 else ''}{left}.")
    if what in ("timers", "all"):
        out.append(timers_text(quiet=what == "all"))
    return " ".join(o for o in out if o)


@dataclass(eq=False)
class Timer:
    due: float        # time.time() when it rings
    seconds: float
    about: str        # "to call mom", "about the meeting", "" for a plain timer
    when: str         # how it was set, for speaking: "in 5 minutes", "at 7:00 AM"
    handle: asyncio.TimerHandle | None = None


TIMERS: list[Timer] = []
announce = lambda text: logger.info(f"[timer] {text}")  # noqa: E731 — bot.py replaces it: speaks through the notch


def set_timer(seconds: float, about: str = "", when: str = "") -> str:
    """Runs on the event loop that outlives sessions, so it rings after the conversation closes."""
    if not 0 < seconds <= 7 * 86400:
        raise Failed("I can set timers from a few seconds up to a week.")
    when = when or f"in {human(seconds)}"
    t = Timer(time.time() + seconds, seconds, about, when)
    t.handle = asyncio.get_running_loop().call_later(seconds, ring, t)
    TIMERS.append(t)
    if about:
        return f"Okay, I'll remind you {about} {when}."
    return f"Timer set for {human(seconds)}." if when.startswith("in ") else f"Alarm set for {when.removeprefix('at ')}."
    # ponytail: timers live in memory; one that should survive an app restart needs a file in CACHE


def ring(t: Timer):
    if t in TIMERS:
        TIMERS.remove(t)
    if t.about:
        announce(f"Hey, here's your reminder {t.about}.")
    elif t.when.startswith("at "):
        announce(f"Hey, it's {t.when.removeprefix('at ')}. That's your alarm.")
    else:
        announce(f"Hey, your {human(t.seconds)} timer is done.")


def cancel_timers() -> str:
    n = len(TIMERS)
    for t in TIMERS:
        t.handle and t.handle.cancel()
    TIMERS.clear()
    return "No timers to cancel." if not n else ("Cancelled your timer." if n == 1 else f"Cancelled {n} timers.")


def timers_text(quiet: bool = False) -> str:
    if not TIMERS:
        return "" if quiet else "No timers running."
    soon = sorted(TIMERS, key=lambda t: t.due)
    lines = [f"{t.about.removeprefix('to ').removeprefix('about ') or 'timer'} in {human(t.due - time.time())}"
             for t in soon[:3]]
    return f"{'One timer' if len(soon) == 1 else f'{len(soon)} timers'}: " + ", ".join(lines) + "."


# ---------------------------------------------------------------- files and folders
SHELL_FOLDERS = {"downloads": "shell:Downloads", "documents": "shell:Personal", "desktop": "shell:Desktop",
                 "pictures": "shell:My Pictures", "photos": "shell:My Pictures", "music": "shell:My Music",
                 "videos": "shell:My Video", "home": str(Path.home()), "recycle bin": "shell:RecycleBinFolder",
                 "trash": "shell:RecycleBinFolder", "onedrive": os.environ.get("OneDrive", str(Path.home()))}
EXECUTABLE = {".exe", ".msi", ".bat", ".cmd", ".ps1", ".vbs", ".vbe", ".js", ".jse", ".wsf", ".scr", ".com",
              ".lnk", ".reg", ".hta", ".cpl"}
JUNK = re.compile(r"\\(\.[^\\]+|AppData|node_modules|site-packages|\$Recycle\.Bin)\\", re.I)


def open_folder(folder: str) -> str:
    key = folder.lower().replace("my ", "").replace(" folder", "").strip()
    target = SHELL_FOLDERS.get(key) or (folder if Path(folder).exists() else None)
    if not target:
        raise Failed(f"I couldn't find the folder {folder}.")
    if app_kind(front_window()) == "explorer":  # File Explorer in front: go there in the same window
        auto.SendKeys("{Ctrl}l", 0.05)
        if wait_until(lambda: in_address_bar(auto.GetFocusedControl()), 1.5):
            type_into(target)
            auto.SendKeys("{Enter}", 0.02)
            return f"Here's {key}." if key in SHELL_FOLDERS else "There you go."
    subprocess.Popen(["explorer.exe", target], creationflags=NO_WINDOW)
    return f"Opening {key}." if key in SHELL_FOLDERS else "Opening it."


def find_files(name: str, limit: int = 5) -> list[Path]:
    """Files under the user's folders whose name has every word, newest first. Windows Search's index
    answers in about a second; if it's off, walk the usual folders for at most 3 seconds."""
    words = [w for w in re.findall(r"[\w-]+", name.lower())
             if w not in {"the", "my", "a", "an", "file", "document", "called", "named"}]
    if not words:
        return []
    home = str(Path.home()).replace("\\", "/")
    where = " AND ".join(f"System.FileName LIKE '%{w}%'" for w in words)
    out = ps("$c = New-Object -ComObject ADODB.Connection; $c.Open(\"Provider=Search.CollatorDSO;"
             "Extended Properties='Application=Windows';\"); $rs = $c.Execute(\"SELECT TOP 40 System.ItemPathDisplay "
             f"FROM SYSTEMINDEX WHERE {where} AND SCOPE='file:{home}' ORDER BY System.DateModified DESC\"); "
             "while(-not $rs.EOF){ $rs.Fields.Item(0).Value; $rs.MoveNext() }", 15)
    hits = [Path(p) for p in out.splitlines() if p.strip() and ":\\" in p and not JUNK.search(p)]
    if not hits:
        end, found = time.monotonic() + 3, []
        for base in ["Desktop", "Documents", "Downloads", "Pictures", "Videos", "Music", "OneDrive"]:
            for root, dirs, files in os.walk(Path.home() / base):
                dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("node_modules", "AppData")]
                found += [Path(root) / f for f in files if all(w in f.lower() for w in words)]
                if time.monotonic() > end:
                    break
        hits = sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)
    return hits[:limit]


def where(p: Path) -> str:
    """'report.pdf in Downloads' for speaking."""
    try:
        rel = p.parent.relative_to(Path.home())
        return f"{p.name} in {rel.parts[0] if rel.parts else 'your home folder'}"
    except ValueError:
        return f"{p.name} in {p.parent}"


def open_file(path: str) -> str:
    p = Path(path)
    if not p.exists():
        raise Failed(f"I can't find {p.name}.")
    os.startfile(str(p))
    return f"Opening {p.name}."


PROTECTED = [Path(os.environ.get("SystemRoot", r"C:\Windows")), Path(r"C:\Program Files"),
             Path(r"C:\Program Files (x86)"), Path(r"C:\ProgramData"), Path.home()]


def deletable(path: Path) -> bool:
    p = path.resolve()
    if p.parent == p or p in PROTECTED:            # drive roots, protected folders themselves
        return False
    return not any(p.is_relative_to(x) for x in PROTECTED[:4])  # nothing inside system folders


def recycle(path: str) -> str:
    p = Path(path)
    kind = "DeleteDirectory" if p.is_dir() else "DeleteFile"
    out = ps(f"Add-Type -AssemblyName Microsoft.VisualBasic; [Microsoft.VisualBasic.FileIO.FileSystem]::{kind}("
             f"'{str(p).replace(chr(39), chr(39) * 2)}', 'OnlyErrorDialogs', 'SendToRecycleBin')")
    if out:
        raise Failed(f"I couldn't delete {p.name}.")
    return f"Moved {p.name} to the Recycle Bin."


# ---------------------------------------------------------------- what's on screen
CLICKABLE = {"ButtonControl", "MenuItemControl", "HyperlinkControl", "TabItemControl", "ListItemControl",
             "CheckBoxControl", "RadioButtonControl", "ComboBoxControl", "EditControl", "TreeItemControl",
             "SplitButtonControl", "DocumentControl", "MenuBarItemControl"}
FIELDS = {"EditControl", "ComboBoxControl", "DocumentControl"}
RISKY_LABEL = re.compile(r"\b(delete|remove|erase|uninstall|format|send|submit|pay|buy|purchase|order|discard|"
                         r"empty|reset|sign out|log ?out|shut ?down|restart|close all|overwrite|replace all|"
                         r"unsubscribe|deactivate|transfer)\b", re.I)
MAX_CONTROLS = 40
CHROME_BUTTONS = {"Minimize", "Maximize", "Restore", "Close"}  # title-bar buttons waste slots


def walk(win, budget: float = 2.5, depth: int = 16):
    """Controls of a window, stopping after `budget` seconds (huge pages can take a long time)."""
    end = time.monotonic() + budget
    for c, _d in auto.WalkControl(win, maxDepth=depth):
        if time.monotonic() > end:
            return
        yield c


def screen_text(win, limit: int = 1800) -> str:
    """The visible text of a window: a document's on-screen text (browsers, editors) or its text labels."""
    for c in walk(win, 1.0, 10):
        if c.ControlTypeName == "DocumentControl":
            try:
                text = " ".join(r.GetText(limit) for r in c.GetTextPattern().GetVisibleRanges())
                if text.strip():
                    return re.sub(r"\s+", " ", text)[:limit]
            except Exception:
                pass
    seen, out = set(), []
    for c in walk(win, 1.5):
        if c.ControlTypeName == "TextControl" and c.Name and c.Name not in seen and not c.IsOffscreen:
            seen.add(c.Name)
            out.append(c.Name.strip())
            if sum(map(len, out)) > limit:
                break
    return " · ".join(out)[:limit]


def scan(with_text: bool = True) -> dict:
    win = front_window()
    if not win:
        raise Failed("There's no window in front.")
    found = []
    for c in walk(win):
        if c.ControlTypeName in CLICKABLE and c.Name and c.Name not in CHROME_BUTTONS and not c.IsOffscreen:
            found.append((c.ControlTypeName.removesuffix("Control"), c.Name.strip()[:60]))
            if len(found) >= MAX_CONTROLS:
                break
    return {"window": win.Name, "hwnd": win.NativeWindowHandle, "controls": found,
            "text": screen_text(win) if with_text else ""}


def label_score(want: str, name: str) -> float:
    """How well a control's label matches what the user said (1 = exactly)."""
    w, n = (re.sub(r"[^\w ]", "", s.lower()).strip() for s in (want, name))
    if not w or not n:
        return 0.0
    if w == n:
        return 1.0
    if n.startswith(w) or (w.startswith(n) and len(n) >= 3):
        return 0.9
    if f" {w} " in f" {n} ":
        return 0.85 - min(0.2, (len(n) - len(w)) / 200)
    return difflib.SequenceMatcher(None, w, n).ratio() * 0.85


def find_control(label: str, kinds: set[str] = CLICKABLE) -> tuple[int, str, str] | None:
    """(window handle, kind, exact label) of the control in the front window best matching `label`."""
    win = front_window()
    if not win:
        return None
    best, score = None, 0.6
    for c in walk(win, 3.0, 18):
        if c.ControlTypeName in kinds and c.Name and not c.IsOffscreen and c.Name not in CHROME_BUTTONS:
            s = label_score(label, c.Name)
            if s > score:
                best, score = (win.NativeWindowHandle, c.ControlTypeName.removesuffix("Control"), c.Name.strip()[:60]), s
                if s == 1.0:
                    break
    return best


def locate(hwnd: int, kind: str, name: str):
    for c in walk(auto.ControlFromHandle(hwnd), 3.0, 18):
        if c.ControlTypeName == kind + "Control" and c.Name.strip()[:60] == name:
            return c
    return None


def related(a, b, same, parent, hops: int = 20) -> bool:
    """True if a and b are the same control or one contains the other."""
    for start, other in ((a, b), (b, a)):
        cur = start
        for _ in range(hops):
            if cur is None:
                break
            if same(cur, other):
                return True
            cur = parent(cur)
    return False


def on_top(c) -> bool:
    """Is c what a mouse click at its centre would actually hit? (Not covered by a popup or another window.)"""
    r = c.BoundingRectangle
    hit = auto.ControlFromPoint(r.xcenter(), r.ycenter())
    return hit is None or related(hit, c, auto.ControlsAreSame, lambda x: x.GetParentControl())


def mouse_click(c, name: str):
    if c.IsOffscreen:
        raise Failed(f"{name} is off screen now.")
    if not on_top(c):
        raise Failed(f"Something is covering {name}.")
    c.Click(simulateMove=False)


def click_control(hwnd: int, kind: str, name: str) -> str:
    c = locate(hwnd, kind, name)
    if not c:
        raise Failed(f"I can't find {name} anymore.")
    if not c.IsEnabled:
        raise Failed(f"{name} is greyed out.")
    try:
        c.GetInvokePattern().Invoke()
    except Exception:
        mouse_click(c, name)
    return f"Clicked {name}."


def fill_control(hwnd: int, kind: str, name: str, text: str) -> str:
    c = locate(hwnd, kind, name)
    if not c:
        raise Failed(f"I can't find {name} anymore.")
    if not c.IsEnabled:
        raise Failed(f"{name} is greyed out.")
    try:
        if c.IsPassword:
            raise Failed("That's a password box, so I won't type there.")
    except Failed:
        raise
    except Exception:
        pass
    try:
        c.GetValuePattern().SetValue(text)
    except Exception:
        mouse_click(c, name)
        type_checked(text)
    return "Filled it in."


# ---------------------------------------------------------------- power and shell
POWER = {"lock": "rundll32.exe user32.dll,LockWorkStation", "sleep": "rundll32.exe powrprof.dll,SetSuspendState 0,1,0",
         "restart": "shutdown /r /t 5", "shutdown": "shutdown /s /t 5", "sign_out": "shutdown /l"}
POWER_DONE = {"lock": "Locking.", "sleep": "Going to sleep.", "restart": "Restarting in 5 seconds.",
              "shutdown": "Shutting down in 5 seconds.", "sign_out": "Signing out."}


def power(action: str) -> str:
    subprocess.Popen(POWER[action], creationflags=NO_WINDOW)
    return POWER_DONE[action]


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


def run_shell(command: str) -> str:
    return ps(command)[-300:] or "Done."


# ---------------------------------------------------------------- one entry point for every action
async def prepare(name: str, args: dict) -> tuple[dict, str | None]:
    """Check an action can be done and pin down its target before anyone is asked to confirm it.
    Returns (args with the target filled in, problem to say instead) ."""
    try:
        if name == "window" and args.get("action") == "close":
            wins = await uia(lambda: [w.Name for w in targets(args.get("app", ""))])
            if not wins:
                return args, f"I don't see {args['app']} open." if args.get("app") else "There's no window in front."
            return {**args, "label": app_label(wins[0])}, None
        if name in ("click", "fill") and "hwnd" not in args:
            kinds = FIELDS if name == "fill" else CLICKABLE
            hit = await uia(lambda: find_control(args["label"], kinds))
            if not hit:
                return args, f"I can't see {args['label']} on screen."
            return {**args, "hwnd": hit[0], "kind": hit[1], "name": hit[2]}, None
        if name == "open_file":
            p = Path(args["path"]).expanduser()
            if not p.exists():
                hits = await asyncio.to_thread(find_files, args["path"], 1)
                if not hits:
                    return args, f"I couldn't find a file called {args['path']}."
                p = hits[0]
            return {**args, "path": str(p)}, None
        if name == "shortcut":  # what the name means in the app in front
            return {**args, "keys": await uia(lambda: keys_for(args["name"], app_kind(front_window())))}, None
        if name == "delete_file":
            p = Path(args["path"]).expanduser()
            if not p.exists():
                return args, f"I can't find {args['path']}."
            if not deletable(p):
                return args, "I won't delete that; it's a protected system location."
        if name == "run_command" and BLOCKED.search(args["command"]):
            return args, "I won't run that; it could damage the system."
    except Failed as e:
        return args, str(e)
    return args, None


def risk(name: str, args: dict) -> str | None:
    """What a destructive action would do, for 'That will ... Are you sure?'; None if it's safe."""
    if name == "shortcut" and (args.get("keys") or SHORTCUTS.get(args["name"])) in RISKY_KEYS:
        return RISKY_KEY_WHAT.get(args["name"], f"press {args['name']}")
    if name == "window" and args.get("action") == "close":
        return f"close {args.get('label') or args.get('app') or 'this window'}"
    if name == "click" and RISKY_LABEL.search(args.get("name") or args.get("label", "")):
        return f"click {args.get('name') or args['label']}"
    if name == "delete_file":
        return f"move {Path(args['path']).name} to the Recycle Bin"
    if name == "power" and args["action"] != "lock":
        return f"{args['action'].replace('_', ' ')} the PC"
    if name == "run_command" and not is_read_only(args["command"]):
        return f"run the command {args['command']}"
    if name == "open_file" and Path(args["path"]).suffix.lower() in EXECUTABLE:
        return f"run {Path(args['path']).name}"
    return None


async def run(name: str, args: dict, task=None) -> str:
    """Do one action and return what to say. Any failure becomes Failed with something speakable."""
    try:
        return await _run(name, args, task)
    except Failed:
        raise
    except Exception as e:
        logger.exception(f"action {name} {args} failed: {e}")
        raise Failed("Hmm, that didn't work.") from None


async def _run(name: str, a: dict, task) -> str:
    if name == "open_app":
        return await launch(a["name"], task)
    if name == "window":
        return await uia(lambda: window_action(a["action"], a.get("app", "")))
    if name == "open_website":
        await open_url(a["url"], task, a.get("browser"))
        return f"Opening {next((k for k, v in SITES.items() if v == host(a['url'])), host(a['url']))}."
    if name == "search_site":
        await open_url(search_url(a["site"], a["query"]), task, a.get("browser"))
        return f"Searching {SEARCH_ALIASES.get(a['site'], a['site'])} for {a['query']}."
    if name == "shortcut":
        return await uia(lambda: send_keys(a.get("keys") or keys_for(a["name"], app_kind(front_window()))))
    if name == "in_app":
        return await uia(lambda: in_app(a["do"], a["text"]))
    expect = getattr(task, "window", 0)  # in "open notepad and type...", type only into what was opened
    if name == "type_text":
        await uia(lambda: type_checked(a["text"], expect))
        return "Typed it."
    if name == "write_text":
        if problem := await uia(lambda: typing_problem("x", expect)):
            raise Failed(problem)  # check before spending seconds writing it
        a["text"] = await asyncio.to_thread(compose, a["prompt"])  # kept for the LLM's history
        await uia(lambda: type_checked(a["text"], expect))
        return "Done, it's in."
    if name == "read_screen":
        s = await uia(scan)
        return json.dumps({"window": s["window"], "text": s["text"],
                           "controls": [f"{k} '{n}'" for k, n in s["controls"]][:25]})
    if name == "scroll":
        return await uia(lambda: scroll(a["direction"], a.get("amount", "page")))
    if name == "media":
        return await uia(lambda: media(a["action"]))
    if name == "volume":
        return await uia(lambda: volume(a.get("level"), a.get("change", 0), a.get("mute")))
    if name == "brightness":
        return await asyncio.to_thread(brightness, a.get("level"), a.get("change", 0))
    if name == "appearance":
        return await asyncio.to_thread(appearance, a["dark"])
    if name == "open_settings":
        return open_settings(a.get("page", ""))
    if name == "status":
        return status(a.get("what", "all"))
    if name == "set_timer":
        return set_timer(a["seconds"], a.get("about", ""), a.get("when", ""))
    if name == "cancel_timers":
        return cancel_timers()
    if name == "open_folder":
        return await uia(lambda: open_folder(a["folder"]))
    if name == "open_file":
        return open_file(a["path"])
    if name == "find_files":
        hits = await asyncio.to_thread(find_files, a["name"], 3)
        return ("Found " + "; ".join(map(where, hits)) + ".") if hits else f"I couldn't find a file called {a['name']}."
    if name == "click":
        return await uia(lambda: click_control(a["hwnd"], a["kind"], a["name"]))
    if name == "fill":
        return await uia(lambda: fill_control(a["hwnd"], a["kind"], a["name"], a["text"]))
    if name == "delete_file":
        return await asyncio.to_thread(recycle, a["path"])
    if name == "power":
        return power(a["action"])
    if name == "run_command":
        return await asyncio.to_thread(run_shell, a["command"])
    raise ValueError(f"unknown action {name}")


if __name__ == "__main__":
    names = ["google chrome", "visual studio code", "spotify", "notepad", "file explorer", "calculator"]
    assert find_app("chrome", names) == "google chrome" and find_app("VS Code", names) == "visual studio code"
    assert find_app("spotfy", names) == "spotify" and find_app("photoshop", names) is None
    assert key_codes("ctrl+s") == [0x11, 0x53] and key_codes("alt + F4") == [0x12, 0x73] and key_codes("win+.") == [0x5B, 0xBE]
    assert key_codes("ctrl+=") == [0x11, 0xBB] and key_codes("ctrl+-") == [0x11, 0xBD] and key_codes("ctrl+`") == [0x11, 0xC0]
    assert key_codes("shift+alt+f") == [0x10, 0x12, 0x46] and key_codes("ctrl+\\") == [0x11, 0xDC]
    for name, keys in [*SHORTCUTS.items(), *((n, k) for t in APP_SHORTCUTS.values() for n, k in t.items() if k)]:
        assert key_codes(keys), name  # every shortcut maps to real keys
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
    assert RISKY_LABEL.search("Delete") and RISKY_LABEL.search("Send") and not RISKY_LABEL.search("Save")
    assert site_of("youtube.com") == "youtube" and site_of("https://www.github.com/x") == "github"
    assert site_of("en.wikipedia.org") == "wikipedia" and site_of("example.com") is None
    assert site_url("gmail") == "mail.google.com" and site_url("stripe dot com") == "stripe.com" and site_url("chrome") is None
    assert site_url("report.pdf") is None and site_url("news.ycombinator.com") == "news.ycombinator.com"
    assert find_app("photoshp", names, strict=True) is None and find_app("spotfy", names, strict=True) == "spotify"
    assert search_url("youtube", "lofi music") == "https://www.youtube.com/results?search_query=lofi+music"
    assert search_url("spotify", "daft punk") == "https://open.spotify.com/search/daft%20punk"
    assert search_url("twitter", "x") == "https://x.com/search?q=x"
    assert app_label("claude - YouTube - Google Chrome") == "Google Chrome" and app_label("Settings") == "Settings"
    assert label_score("sign in", "Sign in") == 1 and label_score("sign in", "Sign in with Google") == 0.9
    assert label_score("submit", "Submit form") > 0.8 and label_score("next", "Settings") < 0.6
    assert human(90) == "1 minute and 30 seconds" and human(3600) == "1 hour" and human(300) == "5 minutes"
    assert human(4500) == "1 hour and 15 minutes"
    t = datetime(2026, 11, 28, 15, 7)
    assert status("time", t) == "It's 3:07 PM." and status("date", t) == "It's Saturday, November 28."
    assert status("battery", t, (76, False, 5400)) == "Battery's at 76 percent, about 1 hour and 30 minutes left."
    assert status("battery", t, (90, True, None)) == "Battery's at 90 percent, charging."
    assert status("battery", t, (None, True, None)) == "This PC has no battery."
    assert risk("shortcut", {"name": "close tab"}) == "close this tab" and risk("shortcut", {"name": "save"}) is None
    assert keys_for("new tab", "code") == "ctrl+n" and keys_for("new tab", "browser") == "ctrl+t" and keys_for("save", "") == "ctrl+s"
    assert risk("shortcut", {"name": "close tab", "keys": keys_for("close tab", "terminal")}) == "close this tab"
    for bad in [("reload", "code"), ("bookmark", "code"), ("nonsense", "")]:
        try:
            keys_for(*bad)
            raise AssertionError(bad)
        except Failed:
            pass
    assert tab_title("(82) YouTube - Memory usage - 205 MB") == "YouTube"
    assert tab_title("shelldeck - Pinned - Memory usage - 93.0 MB") == "shelldeck" and tab_title("bot.py") == "bot.py"
    assert new_tab_page("New Tab - Google Chrome") and new_tab_page("New tab - Microsoft Edge") and not new_tab_page("x - New Tab")
    assert risk("window", {"action": "close", "label": "Google Chrome"}) == "close Google Chrome"
    assert risk("window", {"action": "minimize"}) is None and risk("power", {"action": "lock"}) is None
    assert risk("open_file", {"path": "C:/x/setup.exe"}) == "run setup.exe" and risk("open_file", {"path": "a.pdf"}) is None
    assert risk("click", {"label": "the red one", "name": "Delete account"}) == "click Delete account"
    assert risk("run_command", {"command": "Get-Process"}) is None and risk("run_command", {"command": "Stop-Process x"})

    async def timers():
        rang = []
        global announce
        announce = rang.append
        assert set_timer(0.05) == "Timer set for 0 seconds."
        say = set_timer(0.05, "to stretch")
        assert say.startswith("Okay, I'll remind you to stretch in "), say
        assert timers_text().startswith("2 timers: timer in ")
        await asyncio.sleep(0.15)
        assert rang[-1] == "Hey, here's your reminder to stretch." and not TIMERS, rang
        set_timer(60)
        assert cancel_timers() == "Cancelled your timer." and cancel_timers() == "No timers to cancel."
    asyncio.run(timers())
    print("actions OK")
