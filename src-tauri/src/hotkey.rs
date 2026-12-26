use serde::Serialize;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::OnceLock;
use tauri::{AppHandle, Emitter};

#[cfg(windows)]
use std::ptr;
#[cfg(windows)]
use windows_sys::Win32::Foundation::{LPARAM, LRESULT, WPARAM};
#[cfg(windows)]
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
#[cfg(windows)]
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{VK_ESCAPE, VK_F9, VK_RCONTROL, VK_RMENU};
#[cfg(windows)]
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CallNextHookEx, DispatchMessageW, GetMessageW, SetWindowsHookExW, TranslateMessage,
    UnhookWindowsHookEx, KBDLLHOOKSTRUCT, MSG, WH_KEYBOARD_LL, WM_KEYDOWN, WM_KEYUP,
    WM_SYSKEYDOWN, WM_SYSKEYUP,
};

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HotkeyEvent {
    pub action: String, // "start" | "stop" | "cancel"
    pub hands_free: bool,
}

static APP_HANDLE: OnceLock<AppHandle> = OnceLock::new();
static TRIGGER_VK: AtomicU32 = AtomicU32::new(0xA3); // VK_RCONTROL default
static KEY_DOWN: AtomicBool = AtomicBool::new(false);
static ACTIVE: AtomicBool = AtomicBool::new(false);
static HANDS_FREE: AtomicBool = AtomicBool::new(false);
static LAST_TAP_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn vk_for_name(name: &str) -> u32 {
    match name {
        "right_alt" => 0xA5,  // VK_RMENU
        "f9" => 0x78,         // VK_F9
        _ => 0xA3,            // VK_RCONTROL
    }
}

pub fn set_hotkey(name: &str) {
    TRIGGER_VK.store(vk_for_name(name), Ordering::SeqCst);
}

pub fn set_active(active: bool) {
    ACTIVE.store(active, Ordering::SeqCst);
    if !active {
        HANDS_FREE.store(false, Ordering::SeqCst);
    }
}

fn emit_action(action: &str, hands_free: bool) {
    if let Some(app) = APP_HANDLE.get() {
        let _ = app.emit(
            "hotkey-event",
            HotkeyEvent {
                action: action.to_string(),
                hands_free,
            },
        );
    }
}

#[cfg(windows)]
fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

#[cfg(windows)]
unsafe extern "system" fn keyboard_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if code >= 0 && lparam != 0 {
        let kb = unsafe { &*(lparam as *const KBDLLHOOKSTRUCT) };
        let vk = kb.vkCode;
        let msg = wparam as u32;
        let is_down = msg == WM_KEYDOWN || msg == WM_SYSKEYDOWN;
        let is_up = msg == WM_KEYUP || msg == WM_SYSKEYUP;

        let target = TRIGGER_VK.load(Ordering::Relaxed);
        let valid_target = matches!(
            target as u16,
            x if x == VK_RCONTROL || x == VK_RMENU || x == VK_F9
        );

        if is_down && vk == VK_ESCAPE as u32 && ACTIVE.load(Ordering::Relaxed) {
            ACTIVE.store(false, Ordering::SeqCst);
            HANDS_FREE.store(false, Ordering::SeqCst);
            emit_action("cancel", false);
            return 1; // Suppress Esc while canceling active dictation.
        }

        if valid_target && vk == target {
            if is_down && !KEY_DOWN.swap(true, Ordering::SeqCst) {
                let now = now_ms();
                let prev = LAST_TAP_MS.swap(now, Ordering::SeqCst);
                if HANDS_FREE.load(Ordering::Relaxed) {
                    // Single tap finishes hands-free mode.
                    HANDS_FREE.store(false, Ordering::SeqCst);
                    ACTIVE.store(false, Ordering::SeqCst);
                    emit_action("stop", false);
                } else if now.saturating_sub(prev) < 350 {
                    // Double-tap locks hands-free mode.
                    HANDS_FREE.store(true, Ordering::SeqCst);
                    ACTIVE.store(true, Ordering::SeqCst);
                    emit_action("start", true);
                } else {
                    ACTIVE.store(true, Ordering::SeqCst);
                    emit_action("start", false);
                }
            } else if is_up && KEY_DOWN.swap(false, Ordering::SeqCst) {
                if !HANDS_FREE.load(Ordering::Relaxed) && ACTIVE.load(Ordering::Relaxed) {
                    ACTIVE.store(false, Ordering::SeqCst);
                    emit_action("stop", false);
                }
            }
        }
    }
    unsafe { CallNextHookEx(ptr::null_mut(), code, wparam, lparam) }
}

pub fn install(app: AppHandle, initial_hotkey: &str) {
    let _ = APP_HANDLE.set(app);
    set_hotkey(initial_hotkey);

    #[cfg(windows)]
    std::thread::Builder::new()
        .name("speechless-hotkey".to_string())
        .spawn(|| unsafe {
            let hmod = GetModuleHandleW(ptr::null());
            let hook = SetWindowsHookExW(WH_KEYBOARD_LL, Some(keyboard_proc), hmod, 0);
            if hook.is_null() {
                eprintln!("Speechless: failed to install WH_KEYBOARD_LL hook");
                return;
            }
            let mut msg: MSG = std::mem::zeroed();
            while GetMessageW(&mut msg, ptr::null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            UnhookWindowsHookEx(hook);
        })
        .ok();
}
