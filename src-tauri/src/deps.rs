use crate::gpu;
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use tauri::ipc::Channel;
use tauri::{AppHandle, Manager};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const UV_WINDOWS_ZIP: &str =
    "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip";
const PYTORCH_CUDA_INDEX: &str = "https://download.pytorch.org/whl/cu124";
const SLIM_PACKAGES: &[&str] = &[
    "numpy==1.26.4",
    "safetensors==0.4.3",
    "einops==0.8.1",
    "onnxruntime==1.23.2",
    "sentencepiece==0.2.0",
];
const MODEL_FILES: &[&str] = &[
    "encoder.safetensors",
    "decoder.safetensors",
    "manifest.json",
    "LICENSE",
    "landmarks.task",
    "english.model",
    "english.onnx",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SetupStatus {
    pub runtime_dir: String,
    pub models_dir: String,
    pub uv_installed: bool,
    pub python_installed: bool,
    pub runtime_ready: bool,
    pub models_ready: bool,
    pub missing_models: Vec<String>,
    pub landmarks_path: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "event", content = "data", rename_all = "camelCase")]
pub enum SetupEvent {
    Stage {
        name: String,
    },
    Download {
        name: String,
        percent: u8,
        bytes: u64,
        total: u64,
    },
    Log {
        line: String,
    },
    Done {
        name: String,
    },
    Error {
        message: String,
    },
}

pub fn data_root(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("Failed to resolve app data dir: {e}"))?;
    fs::create_dir_all(&dir).map_err(|e| format!("Failed to create app data dir: {e}"))?;
    Ok(dir)
}

pub fn runtime_dir(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = data_root(app)?.join("runtime");
    fs::create_dir_all(&dir).map_err(|e| format!("Failed to create runtime dir: {e}"))?;
    Ok(dir)
}

pub fn models_dir(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = data_root(app)?.join("models").join("flare-large-mit");
    fs::create_dir_all(&dir).map_err(|e| format!("Failed to create models dir: {e}"))?;
    Ok(dir)
}

pub fn uv_exe_path(app: &AppHandle) -> Result<PathBuf, String> {
    Ok(runtime_dir(app)?.join("uv.exe"))
}

pub fn venv_dir(app: &AppHandle) -> Result<PathBuf, String> {
    Ok(runtime_dir(app)?.join("venv"))
}

pub fn venv_python_path(app: &AppHandle) -> Result<PathBuf, String> {
    Ok(venv_dir(app)?.join("Scripts").join("python.exe"))
}

fn runtime_marker_path(app: &AppHandle) -> Result<PathBuf, String> {
    Ok(runtime_dir(app)?.join("runtime_ready.json"))
}

pub fn resolve_engine_dir(app: &AppHandle) -> Result<PathBuf, String> {
    // Prefer bundled resource path in production, fallback to repo root in dev.
    if let Ok(res_dir) = app.path().resource_dir() {
        let bundled = res_dir.join("engine");
        if bundled.join("live.py").is_file() {
            return Ok(bundled);
        }
        let up_one = res_dir.join("_up_").join("engine");
        if up_one.join("live.py").is_file() {
            return Ok(up_one);
        }
    }
    let cwd_engine = std::env::current_dir()
        .map_err(|e| format!("Failed to read cwd: {e}"))?
        .join("engine");
    if cwd_engine.join("live.py").is_file() {
        return Ok(cwd_engine);
    }
    let parent_engine = std::env::current_dir()
        .map_err(|e| format!("Failed to read cwd: {e}"))?
        .parent()
        .map(|p| p.join("engine"));
    if let Some(p) = parent_engine {
        if p.join("live.py").is_file() {
            return Ok(p);
        }
    }
    Err("Could not locate engine/live.py directory.".to_string())
}

pub fn check_status(app: &AppHandle) -> Result<SetupStatus, String> {
    let rdir = runtime_dir(app)?;
    let mdir = models_dir(app)?;
    let uv_installed = uv_exe_path(app)?.is_file();
    let python_installed = venv_python_path(app)?.is_file();
    let runtime_ready = python_installed && runtime_marker_path(app)?.is_file();

    let mut missing_models = Vec::new();
    for file in MODEL_FILES {
        if !mdir.join(file).is_file() {
            missing_models.push((*file).to_string());
        }
    }
    let models_ready = missing_models.is_empty();
    let landmarks = mdir.join("landmarks.task");
    let landmarks_path = if landmarks.is_file() {
        Some(landmarks.to_string_lossy().to_string())
    } else {
        None
    };

    Ok(SetupStatus {
        runtime_dir: rdir.to_string_lossy().to_string(),
        models_dir: mdir.to_string_lossy().to_string(),
        uv_installed,
        python_installed,
        runtime_ready,
        models_ready,
        missing_models,
        landmarks_path,
    })
}

fn ensure_gpu_ok() -> Result<(), String> {
    let info = gpu::detect_gpu();
    if !info.meets_requirement {
        return Err(info.message);
    }
    Ok(())
}

async fn download_uv(dest_exe: &Path, channel: &Channel<SetupEvent>) -> Result<(), String> {
    let _ = channel.send(SetupEvent::Stage {
        name: "Downloading uv Python manager...".to_string(),
    });
    let tmp_zip = dest_exe
        .parent()
        .ok_or("Invalid runtime path")?
        .join("uv-download.zip");

    let client = reqwest::Client::builder()
        .user_agent("speechless-win/0.1")
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;

    let resp = client
        .get(UV_WINDOWS_ZIP)
        .send()
        .await
        .map_err(|e| format!("Failed to download uv: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("uv download failed with HTTP {}", resp.status()));
    }
    let total = resp.content_length().unwrap_or(0);
    let mut done: u64 = 0;
    let mut last_pct: u8 = 255;

    let mut file = tokio::fs::File::create(&tmp_zip)
        .await
        .map_err(|e| format!("Failed to create temp uv zip: {e}"))?;
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let bytes = chunk.map_err(|e| format!("Download stream error: {e}"))?;
        file.write_all(&bytes)
            .await
            .map_err(|e| format!("Write error: {e}"))?;
        done += bytes.len() as u64;
        if total > 0 {
            let pct = ((done.saturating_mul(100)) / total).min(100) as u8;
            if pct != last_pct {
                last_pct = pct;
                let _ = channel.send(SetupEvent::Download {
                    name: "uv.exe".to_string(),
                    percent: pct,
                    bytes: done,
                    total,
                });
            }
        }
    }
    file.flush()
        .await
        .map_err(|e| format!("Flush error: {e}"))?;
    drop(file);

    let zip_path = tmp_zip.clone();
    let out_exe = dest_exe.to_path_buf();
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        let reader =
            fs::File::open(&zip_path).map_err(|e| format!("Failed to open uv zip: {e}"))?;
        let mut archive =
            zip::ZipArchive::new(reader).map_err(|e| format!("Invalid uv zip archive: {e}"))?;
        for i in 0..archive.len() {
            let mut entry = archive
                .by_index(i)
                .map_err(|e| format!("Failed to read zip entry: {e}"))?;
            let name = entry.name().to_string();
            if name.ends_with("uv.exe") {
                let mut out = fs::File::create(&out_exe)
                    .map_err(|e| format!("Failed to extract uv.exe: {e}"))?;
                io::copy(&mut entry, &mut out)
                    .map_err(|e| format!("Failed to write uv.exe: {e}"))?;
                let _ = fs::remove_file(&zip_path);
                return Ok(());
            }
        }
        let _ = fs::remove_file(&zip_path);
        Err("uv.exe not found inside downloaded archive".to_string())
    })
    .await
    .map_err(|e| format!("Extract task error: {e}"))?
}

async fn run_streaming_cmd(
    program: &Path,
    args: &[&str],
    channel: &Channel<SetupEvent>,
) -> Result<(), String> {
    let mut cmd = Command::new(program);
    cmd.args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to launch {}: {e}", program.display()))?;

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    let ch_out = channel.clone();
    let out_task = tokio::spawn(async move {
        if let Some(s) = stdout {
            let mut lines = BufReader::new(s).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if !line.trim().is_empty() {
                    let _ = ch_out.send(SetupEvent::Log { line });
                }
            }
        }
    });

    let ch_err = channel.clone();
    let err_task = tokio::spawn(async move {
        if let Some(s) = stderr {
            let mut lines = BufReader::new(s).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if !line.trim().is_empty() {
                    let _ = ch_err.send(SetupEvent::Log { line });
                }
            }
        }
    });

    let status = child
        .wait()
        .await
        .map_err(|e| format!("Process wait error: {e}"))?;
    let _ = out_task.await;
    let _ = err_task.await;

    if !status.success() {
        return Err(format!(
            "Command failed with exit code {:?}",
            status.code()
        ));
    }
    Ok(())
}

pub async fn install_runtime(app: AppHandle, channel: Channel<SetupEvent>) -> Result<SetupStatus, String> {
    ensure_gpu_ok()?;

    let uv = uv_exe_path(&app)?;
    if !uv.is_file() {
        download_uv(&uv, &channel).await?;
    }

    let _ = channel.send(SetupEvent::Stage {
        name: "Installing Python 3.12...".to_string(),
    });
    run_streaming_cmd(&uv, &["python", "install", "3.12"], &channel).await?;

    let venv = venv_dir(&app)?;
    let venv_str = venv.to_string_lossy().to_string();
    if !venv_python_path(&app)?.is_file() {
        let _ = channel.send(SetupEvent::Stage {
            name: "Creating isolated Python environment...".to_string(),
        });
        run_streaming_cmd(&uv, &["venv", "--python", "3.12", &venv_str], &channel).await?;
    }

    let py = venv_python_path(&app)?;
    let py_str = py.to_string_lossy().to_string();

    let _ = channel.send(SetupEvent::Stage {
        name: "Installing PyTorch (CUDA 12.4)... This may take a few minutes.".to_string(),
    });
    run_streaming_cmd(
        &uv,
        &[
            "pip",
            "install",
            "--python",
            &py_str,
            "--index-url",
            PYTORCH_CUDA_INDEX,
            "torch",
        ],
        &channel,
    )
    .await?;

    let _ = channel.send(SetupEvent::Stage {
        name: "Installing lightweight inference dependencies...".to_string(),
    });
    let mut pkg_args = vec!["pip", "install", "--python", &py_str];
    pkg_args.extend_from_slice(SLIM_PACKAGES);
    run_streaming_cmd(&uv, &pkg_args, &channel).await?;

    let marker = runtime_marker_path(&app)?;
    fs::write(
        &marker,
        serde_json::json!({
            "python": "3.12",
            "cudaIndex": PYTORCH_CUDA_INDEX,
            "packages": SLIM_PACKAGES,
        })
        .to_string(),
    )
    .map_err(|e| format!("Failed to write runtime marker: {e}"))?;

    let _ = channel.send(SetupEvent::Done {
        name: "Python runtime & PyTorch CUDA installed.".to_string(),
    });
    check_status(&app)
}

pub async fn download_models(app: AppHandle, channel: Channel<SetupEvent>) -> Result<SetupStatus, String> {
    ensure_gpu_ok()?;

    let py = venv_python_path(&app)?;
    if !py.is_file() {
        return Err("Python runtime is not installed yet. Run Step 1 first.".to_string());
    }
    let engine_dir = resolve_engine_dir(&app)?;
    let converter = engine_dir.join("convert_flare.py");
    if !converter.is_file() {
        return Err(format!(
            "convert_flare.py not found at {}",
            converter.display()
        ));
    }
    let out_dir = models_dir(&app)?;

    let mut cmd = Command::new(&py);
    cmd.arg("-u")
        .arg(&converter)
        .arg("--out")
        .arg(&out_dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to start convert_flare.py: {e}"))?;

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    let ch_out = channel.clone();
    let out_task = tokio::spawn(async move {
        if let Some(s) = stdout {
            let mut lines = BufReader::new(s).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) {
                    match val.get("event").and_then(|v| v.as_str()) {
                        Some("stage") => {
                            let name = val
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("Working...")
                                .to_string();
                            let _ = ch_out.send(SetupEvent::Stage { name });
                        }
                        Some("download") | Some("convert") => {
                            let name = val
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("model")
                                .to_string();
                            let percent = val
                                .get("percent")
                                .and_then(|v| v.as_u64())
                                .unwrap_or(0)
                                .min(100) as u8;
                            let bytes = val.get("bytes").and_then(|v| v.as_u64()).unwrap_or(0);
                            let total = val.get("total").and_then(|v| v.as_u64()).unwrap_or(0);
                            let _ = ch_out.send(SetupEvent::Download {
                                name,
                                percent,
                                bytes,
                                total,
                            });
                        }
                        Some("done") => {
                            let _ = ch_out.send(SetupEvent::Done {
                                name: "FLARE Large model & punctuation assets ready.".to_string(),
                            });
                        }
                        Some("error") => {
                            let msg = val
                                .get("message")
                                .and_then(|v| v.as_str())
                                .unwrap_or("Model setup error")
                                .to_string();
                            let _ = ch_out.send(SetupEvent::Error { message: msg });
                        }
                        _ => {}
                    }
                } else if !line.trim().is_empty() {
                    let _ = ch_out.send(SetupEvent::Log { line });
                }
            }
        }
    });

    let ch_err = channel.clone();
    let err_task = tokio::spawn(async move {
        if let Some(s) = stderr {
            let mut lines = BufReader::new(s).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if !line.trim().is_empty() {
                    let _ = ch_err.send(SetupEvent::Log { line });
                }
            }
        }
    });

    let status = child
        .wait()
        .await
        .map_err(|e| format!("Converter wait error: {e}"))?;
    let _ = out_task.await;
    let _ = err_task.await;

    if !status.success() {
        return Err("Model download/conversion failed. See log output for details.".to_string());
    }
    check_status(&app)
}

pub fn remove_all(app: &AppHandle) -> Result<SetupStatus, String> {
    let root = data_root(app)?;
    for sub in ["runtime", "models"] {
        let path = root.join(sub);
        if path.exists() {
            fs::remove_dir_all(&path)
                .map_err(|e| format!("Failed to remove '{}': {e}", path.display()))?;
        }
    }
    check_status(app)
}
