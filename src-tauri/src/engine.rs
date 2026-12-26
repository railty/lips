use crate::{autopaste, deps, settings};
use serde::Serialize;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const CMD_END_PHRASE: u8 = 0x00;
const CMD_RESET: u8 = 0x01;
const CMD_QUICK_FINISH: u8 = 0x04;
const CMD_FORMAT: u8 = 0x06;
const CMD_PUNCT_UNLOAD: u8 = 0x07;
const CMD_PUNCT_WARM: u8 = 0x08;
const CMD_RAW_CROP: u8 = 0x10;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineStatus {
    pub running: bool,
    pub ready: bool,
    pub device: Option<String>,
    pub gpu: Option<String>,
    pub vram_mib: u64,
    pub last_error: Option<String>,
}

struct EngineInner {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    status: EngineStatus,
    paste_next_final: bool,
}

#[derive(Clone)]
pub struct EngineManager {
    inner: Arc<Mutex<EngineInner>>,
}

impl Default for EngineManager {
    fn default() -> Self {
        Self {
            inner: Arc::new(Mutex::new(EngineInner {
                child: None,
                stdin: None,
                status: EngineStatus {
                    running: false,
                    ready: false,
                    device: None,
                    gpu: None,
                    vram_mib: 0,
                    last_error: None,
                },
                paste_next_final: false,
            })),
        }
    }
}

impl EngineManager {
    pub fn status(&self) -> EngineStatus {
        self.inner
            .lock()
            .map(|g| g.status.clone())
            .unwrap_or(EngineStatus {
                running: false,
                ready: false,
                device: None,
                gpu: None,
                vram_mib: 0,
                last_error: Some("Engine lock poisoned".to_string()),
            })
    }

    pub fn set_paste_next_final(&self, paste: bool) {
        if let Ok(mut g) = self.inner.lock() {
            g.paste_next_final = paste;
        }
    }

    pub fn start(&self, app: &AppHandle) -> Result<EngineStatus, String> {
        self.stop(app);

        let setup = deps::check_status(app)?;
        if !setup.runtime_ready {
            return Err("Python runtime is not installed yet.".to_string());
        }
        if !setup.models_ready {
            return Err("FLARE model assets are not downloaded yet.".to_string());
        }

        let py = deps::venv_python_path(app)?;
        let engine_dir = deps::resolve_engine_dir(app)?;
        let live_py = engine_dir.join("live.py");
        let assets_dir = deps::models_dir(app)?;
        let cfg = settings::load(app);

        let mut cmd = Command::new(&py);
        cmd.arg("-B")
            .arg("-u")
            .arg(&live_py)
            .current_dir(&engine_dir)
            .env("SPEECHLESS_ASSETS", &assets_dir)
            .env(
                "SPEECHLESS_PUNCTUATION",
                if cfg.use_punctuation { "1" } else { "0" },
            )
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn Python engine: {e}"))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "Failed to open engine stdin".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "Failed to open engine stdout".to_string())?;
        let stderr = child.stderr.take();

        {
            let mut g = self.inner.lock().map_err(|_| "Engine lock poisoned")?;
            g.child = Some(child);
            g.stdin = Some(stdin);
            g.status = EngineStatus {
                running: true,
                ready: false,
                device: None,
                gpu: None,
                vram_mib: 0,
                last_error: None,
            };
        }

        let app_clone = app.clone();
        let inner_arc = self.inner.clone();
        std::thread::Builder::new()
            .name("speechless-engine-stdout".to_string())
            .spawn(move || {
                let reader = BufReader::new(stdout);
                for line in reader.lines().map_while(Result::ok) {
                    if let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) {
                        let ev = val.get("event").and_then(|v| v.as_str()).unwrap_or("");
                        match ev {
                            "ready" => {
                                if let Ok(mut g) = inner_arc.lock() {
                                    g.status.ready = true;
                                    g.status.device = val
                                        .get("device")
                                        .and_then(|v| v.as_str())
                                        .map(String::from);
                                    g.status.gpu = val
                                        .get("gpu")
                                        .and_then(|v| v.as_str())
                                        .map(String::from);
                                    g.status.vram_mib = val
                                        .get("vram_mib")
                                        .and_then(|v| v.as_u64())
                                        .unwrap_or(0);
                                }
                            }
                            "error" => {
                                let msg = val
                                    .get("message")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("Engine error")
                                    .to_string();
                                if let Ok(mut g) = inner_arc.lock() {
                                    g.status.last_error = Some(msg);
                                }
                            }
                            "final" => {
                                let text = val
                                    .get("text")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("")
                                    .to_string();
                                let should_paste = inner_arc
                                    .lock()
                                    .map(|mut g| {
                                        let p = g.paste_next_final;
                                        g.paste_next_final = false;
                                        p
                                    })
                                    .unwrap_or(false);
                                if should_paste && !text.trim().is_empty() {
                                    let cfg = settings::load(&app_clone);
                                    let _ = autopaste::deliver(&text, cfg.auto_paste);
                                }
                            }
                            _ => {}
                        }
                        let _ = app_clone.emit("engine-event", &val);
                    }
                }
                if let Ok(mut g) = inner_arc.lock() {
                    g.status.running = false;
                    g.status.ready = false;
                    g.stdin = None;
                    g.child = None;
                }
                let _ = app_clone.emit(
                    "engine-event",
                    serde_json::json!({ "event": "exited" }),
                );
            })
            .ok();

        if let Some(err_pipe) = stderr {
            let inner_err = self.inner.clone();
            std::thread::Builder::new()
                .name("speechless-engine-stderr".to_string())
                .spawn(move || {
                    for line in BufReader::new(err_pipe).lines().map_while(Result::ok) {
                        eprintln!("[engine] {line}");
                        if line.contains("Speechless startup:") {
                            if let Ok(mut g) = inner_err.lock() {
                                g.status.last_error = Some(line);
                            }
                        }
                    }
                })
                .ok();
        }

        Ok(self.status())
    }

    pub fn stop(&self, _app: &AppHandle) {
        if let Ok(mut g) = self.inner.lock() {
            g.stdin = None;
            if let Some(mut child) = g.child.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
            g.status.running = false;
            g.status.ready = false;
        }
    }

    fn write_bytes(&self, bytes: &[u8]) -> Result<(), String> {
        let mut g = self.inner.lock().map_err(|_| "Engine lock poisoned")?;
        let stdin = g
            .stdin
            .as_mut()
            .ok_or_else(|| "Engine is not running".to_string())?;
        stdin
            .write_all(bytes)
            .map_err(|e| format!("Failed writing to engine stdin: {e}"))?;
        stdin
            .flush()
            .map_err(|e| format!("Failed flushing engine stdin: {e}"))?;
        Ok(())
    }

    pub fn push_crop(&self, pts_us: u64, energy: f32, lip_and_face: &[u8]) -> Result<(), String> {
        if lip_and_face.len() != 96 * 96 * 2 {
            return Err(format!(
                "Expected {} crop bytes, got {}",
                96 * 96 * 2,
                lip_and_face.len()
            ));
        }
        let mut buf = Vec::with_capacity(1 + 8 + 4 + lip_and_face.len());
        buf.push(CMD_RAW_CROP);
        buf.extend_from_slice(&pts_us.to_be_bytes());
        buf.extend_from_slice(&energy.to_be_bytes());
        buf.extend_from_slice(lip_and_face);
        self.write_bytes(&buf)
    }

    pub fn end_phrase(&self, quick: bool) -> Result<(), String> {
        self.write_bytes(&[if quick {
            CMD_QUICK_FINISH
        } else {
            CMD_END_PHRASE
        }])
    }

    pub fn reset(&self) -> Result<(), String> {
        self.write_bytes(&[CMD_RESET])
    }

    pub fn set_punctuation(&self, enabled: bool) -> Result<(), String> {
        self.write_bytes(&[if enabled {
            CMD_PUNCT_WARM
        } else {
            CMD_PUNCT_UNLOAD
        }])
    }

    pub fn format_text(&self, id: i64, text: &str) -> Result<(), String> {
        let payload = serde_json::json!({ "id": id, "text": text }).to_string();
        let raw = payload.as_bytes();
        let mut buf = Vec::with_capacity(1 + 4 + raw.len());
        buf.push(CMD_FORMAT);
        buf.extend_from_slice(&(raw.len() as u32).to_be_bytes());
        buf.extend_from_slice(raw);
        self.write_bytes(&buf)
    }
}
