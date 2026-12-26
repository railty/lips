mod autopaste;
mod deps;
mod engine;
mod gpu;
mod hotkey;
mod settings;

use deps::{SetupEvent, SetupStatus};
use engine::{EngineManager, EngineStatus};
use gpu::GpuInfo;
use settings::AppSettings;
use tauri::ipc::Channel;
use tauri::menu::{Menu, MenuItem};
use tauri::tray::TrayIconBuilder;
use tauri::{AppHandle, Manager, PhysicalPosition, State};

#[tauri::command]
fn check_gpu() -> GpuInfo {
    gpu::detect_gpu()
}

#[tauri::command]
fn get_setup_status(app: AppHandle) -> Result<SetupStatus, String> {
    deps::check_status(&app)
}

#[tauri::command]
async fn install_python_runtime(
    app: AppHandle,
    on_event: Channel<SetupEvent>,
) -> Result<SetupStatus, String> {
    deps::install_runtime(app, on_event).await
}

#[tauri::command]
async fn download_flare_models(
    app: AppHandle,
    on_event: Channel<SetupEvent>,
) -> Result<SetupStatus, String> {
    deps::download_models(app, on_event).await
}

#[tauri::command]
fn remove_runtime_and_models(
    app: AppHandle,
    engine_mgr: State<EngineManager>,
) -> Result<SetupStatus, String> {
    engine_mgr.stop(&app);
    deps::remove_all(&app)
}

#[tauri::command]
fn get_settings(app: AppHandle) -> AppSettings {
    settings::load(&app)
}

#[tauri::command]
fn save_settings(
    app: AppHandle,
    engine_mgr: State<EngineManager>,
    new_settings: AppSettings,
) -> Result<AppSettings, String> {
    settings::save(&app, &new_settings)?;
    hotkey::set_hotkey(&new_settings.hotkey);
    let _ = engine_mgr.set_punctuation(new_settings.use_punctuation);
    Ok(new_settings)
}

#[tauri::command]
fn start_engine(app: AppHandle, engine_mgr: State<EngineManager>) -> Result<EngineStatus, String> {
    engine_mgr.start(&app)
}

#[tauri::command]
fn stop_engine(app: AppHandle, engine_mgr: State<EngineManager>) -> EngineStatus {
    engine_mgr.stop(&app);
    engine_mgr.status()
}

#[tauri::command]
fn get_engine_status(engine_mgr: State<EngineManager>) -> EngineStatus {
    engine_mgr.status()
}

#[tauri::command]
fn engine_push_crop(
    engine_mgr: State<EngineManager>,
    pts_us: u64,
    energy: f32,
    crops: Vec<u8>,
) -> Result<(), String> {
    engine_mgr.push_crop(pts_us, energy, &crops)
}

#[tauri::command]
fn engine_end_phrase(
    engine_mgr: State<EngineManager>,
    quick: bool,
    auto_paste: bool,
) -> Result<(), String> {
    engine_mgr.set_paste_next_final(auto_paste);
    hotkey::set_active(false);
    engine_mgr.end_phrase(quick)
}

#[tauri::command]
fn engine_reset(engine_mgr: State<EngineManager>) -> Result<(), String> {
    hotkey::set_active(false);
    engine_mgr.reset()
}

#[tauri::command]
fn engine_format_text(engine_mgr: State<EngineManager>, id: i64, text: String) -> Result<(), String> {
    engine_mgr.format_text(id, &text)
}

#[tauri::command]
fn copy_or_paste_text(text: String, paste: bool) -> Result<String, String> {
    autopaste::deliver(&text, paste)
}

#[tauri::command]
fn set_overlay_visible(app: AppHandle, visible: bool) -> Result<(), String> {
    if let Some(win) = app.get_webview_window("overlay") {
        if visible {
            if let Ok(Some(monitor)) = win.primary_monitor() {
                let size = monitor.size();
                let x = ((size.width as i32) - 440) / 2;
                let _ = win.set_position(PhysicalPosition::new(x.max(0), 16));
            }
            let _ = win.show();
        } else {
            let _ = win.hide();
        }
    }
    Ok(())
}

pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .manage(EngineManager::default())
        .setup(|app| {
            let handle = app.handle().clone();
            let cfg = settings::load(&handle);
            hotkey::install(handle.clone(), &cfg.hotkey);

            if let Ok(show_item) = MenuItem::with_id(app, "show", "Open Speechless", true, None::<&str>) {
                if let Ok(quit_item) = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>) {
                    if let Ok(menu) = Menu::with_items(app, &[&show_item, &quit_item]) {
                        let _ = TrayIconBuilder::new()
                            .menu(&menu)
                            .tooltip("Speechless — Silent Dictation")
                            .on_menu_event(|app, event| match event.id().as_ref() {
                                "show" => {
                                    if let Some(win) = app.get_webview_window("main") {
                                        let _ = win.show();
                                        let _ = win.set_focus();
                                    }
                                }
                                "quit" => {
                                    app.state::<EngineManager>().stop(app);
                                    app.exit(0);
                                }
                                _ => {}
                            })
                            .build(app);
                    }
                }
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            if window.label() == "main" {
                if let tauri::WindowEvent::CloseRequested { .. } = event {
                    window.app_handle().state::<EngineManager>().stop(window.app_handle());
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            check_gpu,
            get_setup_status,
            install_python_runtime,
            download_flare_models,
            remove_runtime_and_models,
            get_settings,
            save_settings,
            start_engine,
            stop_engine,
            get_engine_status,
            engine_push_crop,
            engine_end_phrase,
            engine_reset,
            engine_format_text,
            copy_or_paste_text,
            set_overlay_visible,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Speechless");
}
