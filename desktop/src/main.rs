//! Axel notch: a transparent, click-through, always-on-top Tauri window at the top of the screen.
//! Starts Ollama (if needed) and the Python voice server, then shows web/notch.html from it.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::fs::File;
use std::net::TcpStream;
use std::os::windows::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use std::{env, thread};

use tauri::{Manager, RunEvent, WebviewUrl, WebviewWindowBuilder};
use tauri_plugin_global_shortcut::ShortcutState;

const W: f64 = 560.0; // window size (logical px); only the notch inside it is painted
const H: f64 = 190.0;
const SERVER: &str = "http://localhost:7860/app/notch.html";
const NO_WINDOW: u32 = 0x0800_0000; // CREATE_NO_WINDOW

/// Size of the notch (incl. ears) that should take clicks; set by the page as it animates.
struct Hit(Mutex<(f64, f64)>);
struct Backend(Mutex<Option<Child>>);

#[tauri::command]
fn set_hit(w: f64, h: f64, hit: tauri::State<Hit>) {
    *hit.0.lock().unwrap() = (w, h);
}

fn up(port: u16) -> bool {
    TcpStream::connect_timeout(&([127, 0, 0, 1], port).into(), Duration::from_millis(300)).is_ok()
}

fn wait_for(port: u16, secs: u64) -> bool {
    let end = Instant::now() + Duration::from_secs(secs);
    while Instant::now() < end {
        if up(port) {
            return true;
        }
        thread::sleep(Duration::from_millis(300));
    }
    false
}

/// Project root: AXEL_ROOT, else the folder above desktop/.
fn root() -> PathBuf {
    env::var_os("AXEL_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(".."))
}

fn start_backend() -> Option<Child> {
    if !up(11434) {
        let _ = Command::new("ollama").arg("serve").creation_flags(NO_WINDOW).spawn();
    }
    if up(7860) {
        return None; // a server is already running (e.g. `uv run bot.py` in a terminal)
    }
    let root = root();
    let log = File::create(root.join("axel.log")).expect("can't create axel.log");
    let child = Command::new(root.join(".venv/Scripts/python.exe"))
        .arg("bot.py")
        .current_dir(&root)
        .env("PYTHONUNBUFFERED", "1")
        .stdout(Stdio::from(log.try_clone().unwrap()))
        .stderr(Stdio::from(log))
        .creation_flags(NO_WINDOW)
        .spawn()
        .expect("can't start the voice server (run `uv sync` in the project root)");
    Some(child)
}

fn main() {
    let backend = start_backend();
    if !wait_for(7860, 180) {
        eprintln!("voice server did not start; see axel.log");
        std::process::exit(1);
    }

    let hotkey = env::var("AXEL_HOTKEY").unwrap_or_else(|_| "ctrl+alt+space".into());
    tauri::Builder::default()
        .plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_shortcuts([hotkey.as_str()])
                .expect("bad AXEL_HOTKEY")
                .with_handler(|app, _shortcut, event| {
                    if event.state == ShortcutState::Pressed {
                        if let Some(w) = app.get_webview_window("notch") {
                            let _ = w.eval("window.toggle()");
                        }
                    }
                })
                .build(),
        )
        .manage(Hit(Mutex::new((200.0, 30.0))))
        .manage(Backend(Mutex::new(backend)))
        .invoke_handler(tauri::generate_handler![set_hit])
        .setup(|app| {
            let mon = app.primary_monitor()?.expect("no monitor");
            let screen_w = mon.size().width as f64 / mon.scale_factor();
            let win = WebviewWindowBuilder::new(app, "notch", WebviewUrl::External(SERVER.parse()?))
                .title("Axel")
                .inner_size(W, H)
                .position((screen_w - W) / 2.0, 0.0)
                .transparent(true)
                .decorations(false)
                .shadow(false)
                .always_on_top(true)
                .skip_taskbar(true)
                .resizable(false)
                .focused(false)
                // Tauri's defaults + auto-grant the mic (localhost page only) + autoplay the bot's voice.
                .additional_browser_args(
                    "--disable-features=msWebOOUI,msPdfOOUI,msSmartScreenProtection \
                     --use-fake-ui-for-media-stream --autoplay-policy=no-user-gesture-required",
                )
                .build()?;
            win.set_ignore_cursor_events(true)?;

            // Click-through everywhere except the notch: poll the cursor (~30 Hz, negligible CPU)
            // and only take mouse input while it is over the notch's current shape.
            let handle = app.handle().clone();
            thread::spawn(move || {
                let mut inside = false;
                loop {
                    thread::sleep(Duration::from_millis(33));
                    let Some(w) = handle.get_webview_window("notch") else { break };
                    let (hw, hh) = *handle.state::<Hit>().0.lock().unwrap();
                    let (Ok(c), Ok(pos), Ok(sf)) =
                        (handle.cursor_position(), w.outer_position(), w.scale_factor())
                    else {
                        continue;
                    };
                    let (x, y) = ((c.x - pos.x as f64) / sf, (c.y - pos.y as f64) / sf);
                    let now = (x - W / 2.0).abs() <= hw / 2.0 && (0.0..=hh).contains(&y);
                    if now != inside {
                        inside = now;
                        let _ = w.set_ignore_cursor_events(!now);
                    }
                }
            });
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error building Axel")
        .run(|app, event| {
            if let RunEvent::Exit = event {
                if let Some(mut child) = app.state::<Backend>().0.lock().unwrap().take() {
                    let _ = child.kill();
                }
            }
        });
}
