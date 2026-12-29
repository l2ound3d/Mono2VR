//! Native Mono2VR window. The UI is static HTML. Conversion runs in Python.

mod locate;

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use serde_json::{json, Value};
use tauri::{AppHandle, Emitter, Manager, Window, WindowEvent};
use tauri_plugin_dialog::DialogExt;

struct BridgeClient {
    stdin: Mutex<ChildStdin>,
    pending: Arc<Mutex<HashMap<u64, Sender<Value>>>>,
    next: AtomicU64,
    _child: Child,
}

struct Shared {
    client: Mutex<Option<BridgeClient>>,
    startup_error: Mutex<Option<String>>,
}

pub fn run() {
    #[cfg(windows)]
    if let Some(root) = std::env::current_exe().ok().and_then(|exe| locate::project_root_from(&exe)) {
        // Set before WebView2 starts, including when launched directly from Explorer.
        std::env::set_var("WEBVIEW2_USER_DATA_FOLDER", root.join(".local/webview2"));
    }
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(Shared {
            client: Mutex::new(None),
            startup_error: Mutex::new(None),
        })
        .invoke_handler(tauri::generate_handler![
            bridge_call,
            pick_videos,
            pick_folder,
            show_in_folder,
            media_url
        ])
        .setup(|app| {
            match spawn_bridge() {
                Ok(client) => {
                    *app.state::<Shared>().client.lock().expect("bridge lock") = Some(client);
                }
                Err(err) => {
                    *app.state::<Shared>().startup_error.lock().expect("error lock") = Some(err);
                }
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::DragDrop(drag) = event {
                handle_drag(window, drag);
            }
        })
        .run(tauri::generate_context!())
        .expect("Mono2VR window failed to start");
}

fn handle_drag(window: &Window, drag: &tauri::DragDropEvent) {
    match drag {
        tauri::DragDropEvent::Enter { .. } | tauri::DragDropEvent::Over { .. } => {
            let _ = window.emit("drag-hover", true);
        }
        tauri::DragDropEvent::Leave => {
            let _ = window.emit("drag-hover", false);
        }
        tauri::DragDropEvent::Drop { paths, .. } => {
            let _ = window.emit("drag-hover", false);
            let files: Vec<String> = paths.iter().map(|path| path.display().to_string()).collect();
            let _ = window.emit("files-dropped", files);
        }
        _ => {}
    }
}

fn spawn_bridge() -> Result<BridgeClient, String> {
    let python = std::env::var_os("MONO2VR_PYTHON")
        .map(PathBuf::from)
        .filter(|path| path.is_file())
        .or_else(|| {
            let start = std::env::current_exe().ok()?;
            let project = locate::project_root_from(&start)?;
            locate::python_executable(&project)
        })
        .ok_or_else(|| {
            "Could not find .local/venv/Scripts/python.exe. Run scripts/setup.ps1 first.".to_string()
        })?;
    let project = locate::project_root_from(&python)
        .or_else(|| std::env::current_exe().ok().and_then(|exe| locate::project_root_from(&exe)))
        .ok_or_else(|| "Could not find the Mono2VR project next to the Python runtime.".to_string())?;

    let mut command = Command::new(&python);
    command
        .arg("-u")
        .arg("-m")
        .arg("mono2vr.bridge")
        .current_dir(&project)
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONPATH", &project)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let local = project.join(".local");
    if local.is_dir() {
        command.env("MONO2VR_LOCAL", &local);
    }
    let mut child = command.spawn().map_err(|err| format!("Could not start the converter: {err}"))?;
    let stdin = child.stdin.take().ok_or_else(|| "The converter has no stdin.".to_string())?;
    let stdout = child.stdout.take().ok_or_else(|| "The converter has no stdout.".to_string())?;
    let stderr = child.stderr.take();
    let pending = Arc::new(Mutex::new(HashMap::new()));
    let pending_reader = Arc::clone(&pending);
    thread::spawn(move || read_stdout(stdout, pending_reader));
    if let Some(stderr) = stderr {
        thread::spawn(move || {
            let reader = BufReader::new(stderr);
            for line in reader.lines().map_while(Result::ok) {
                eprintln!("bridge: {line}");
            }
        });
    }
    Ok(BridgeClient {
        stdin: Mutex::new(stdin),
        pending,
        next: AtomicU64::new(1),
        _child: child,
    })
}

fn read_stdout(stdout: impl std::io::Read, pending: Arc<Mutex<HashMap<u64, Sender<Value>>>>) {
    let reader = BufReader::new(stdout);
    for line in reader.lines().map_while(Result::ok) {
        let value: Value = match serde_json::from_str(&line) {
            Ok(value) => value,
            Err(_) => continue,
        };
        let kind = value.get("type").and_then(Value::as_str).unwrap_or("");
        if kind == "progress" {
            // Progress is delivered by the waiting command's caller through the
            // same process. The window listener is attached in `bridge_call`.
            if let Some(app) = PROGRESS.get() {
                let _ = app.emit("bridge-progress", value);
            }
            continue;
        }
        let Some(id) = value.get("id").and_then(Value::as_u64) else {
            continue;
        };
        if let Some(sender) = pending.lock().expect("pending").remove(&id) {
            let _ = sender.send(value);
        }
    }
    if let Ok(mut pending) = pending.lock() {
        for (_, sender) in pending.drain() {
            let _ = sender.send(json!({
                "type": "result",
                "ok": false,
                "error": "The converter process ended."
            }));
        }
    }
}

static PROGRESS: std::sync::OnceLock<AppHandle> = std::sync::OnceLock::new();

#[tauri::command]
async fn bridge_call(app: AppHandle, request: Value) -> Result<Value, String> {
    let _ = PROGRESS.set(app.clone());
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<Shared>();
        let timeout = match request["cmd"].as_str() {
            // A movie can take more than 12 hours. On bridge exit the
            // stdout reader resolves all pending requests with an error.
            Some("convert") => None,
            Some("scan" | "probe" | "defaults") => Some(Duration::from_secs(60)),
            _ => Some(Duration::from_secs(60 * 60 * 12)),
        };
        let (id, receiver, pending) = {
            let guard = state.client.lock().map_err(|err| err.to_string())?;
            let client = guard.as_ref().ok_or_else(|| startup_error(&state))?;
            let (id, receiver) = client.begin(request)?;
            (id, receiver, Arc::clone(&client.pending))
        };
        let reply = match timeout {
            Some(limit) => receiver.recv_timeout(limit).ok(),
            None => receiver.recv().ok(),
        };
        reply.ok_or_else(|| {
            if let Ok(mut requests) = pending.lock() {
                requests.remove(&id);
            }
            "The converter stopped responding. Restart Mono2VR and try again.".to_string()
        })
    })
    .await
    .map_err(|err| err.to_string())?
}

fn startup_error(state: &Shared) -> String {
    state
        .startup_error
        .lock()
        .ok()
        .and_then(|slot| slot.clone())
        .unwrap_or_else(|| "The converter is not running.".to_string())
}

impl BridgeClient {
    fn begin(&self, mut request: Value) -> Result<(u64, mpsc::Receiver<Value>), String> {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let Some(object) = request.as_object_mut() else {
            return Err("Expected a JSON object.".to_string());
        };
        object.insert("id".to_string(), json!(id));
        let (sender, receiver) = mpsc::channel();
        self.pending.lock().map_err(|err| err.to_string())?.insert(id, sender);
        let line = serde_json::to_string(&request).map_err(|err| err.to_string())?;
        let write = (|| {
            let mut stdin = self.stdin.lock().map_err(|err| err.to_string())?;
            writeln!(stdin, "{line}").map_err(|err| format!("Could not talk to the converter: {err}"))?;
            stdin.flush().map_err(|err| err.to_string())
        })();
        if let Err(err) = write {
            self.pending.lock().ok().map(|mut pending| pending.remove(&id));
            return Err(err);
        }
        Ok((id, receiver))
    }
}

#[tauri::command]
async fn pick_videos(app: AppHandle) -> Result<Vec<String>, String> {
    let picked = tauri::async_runtime::spawn_blocking(move || {
        app.dialog()
            .file()
            .set_title("Add videos")
            .add_filter("Video", &["mp4", "mov", "mkv", "avi", "webm", "m4v"])
            .blocking_pick_files()
    })
    .await
    .map_err(|err| err.to_string())?;
    Ok(paths_of(picked))
}

#[tauri::command]
async fn pick_folder(app: AppHandle) -> Result<Option<String>, String> {
    let picked = tauri::async_runtime::spawn_blocking(move || {
        app.dialog().file().set_title("Choose a folder").blocking_pick_folder()
    })
    .await
    .map_err(|err| err.to_string())?;
    Ok(picked.and_then(path_of))
}

fn paths_of(picked: Option<Vec<tauri_plugin_dialog::FilePath>>) -> Vec<String> {
    picked.unwrap_or_default().into_iter().filter_map(path_of).collect()
}

fn path_of(file: tauri_plugin_dialog::FilePath) -> Option<String> {
    match file.into_path() {
        Ok(path) => Some(path.display().to_string()),
        Err(_) => None,
    }
}

#[tauri::command]
fn show_in_folder(path: String) -> Result<(), String> {
    reveal(Path::new(&path))
}

fn reveal(path: &Path) -> Result<(), String> {
    #[cfg(windows)]
    {
        let argument = if path.is_file() {
            format!("/select,{}", path.display())
        } else {
            path.display().to_string()
        };
        Command::new("explorer")
            .arg(argument)
            .spawn()
            .map_err(|err| err.to_string())?;
        return Ok(());
    }
    #[cfg(not(windows))]
    {
        let target = if path.is_dir() { path } else { path.parent().unwrap_or(path) };
        Command::new("xdg-open")
            .arg(target)
            .spawn()
            .map_err(|err| err.to_string())?;
        Ok(())
    }
}

#[tauri::command]
fn media_url(path: String) -> String {
    locate::asset_url(&path)
}
