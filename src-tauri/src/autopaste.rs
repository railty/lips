#[cfg(windows)]
use std::ptr;
#[cfg(windows)]
use windows_sys::Win32::System::DataExchange::{
    CloseClipboard, EmptyClipboard, OpenClipboard, SetClipboardData,
};
#[cfg(windows)]
use windows_sys::Win32::System::Memory::{GlobalAlloc, GlobalLock, GlobalUnlock, GMEM_MOVEABLE};
#[cfg(windows)]
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP,
    VK_CONTROL, VK_LCONTROL, VK_LMENU, VK_LSHIFT, VK_MENU, VK_RCONTROL, VK_RMENU, VK_RSHIFT,
    VK_SHIFT, VK_V,
};

#[cfg(windows)]
const CF_UNICODETEXT: u32 = 13;

#[cfg(windows)]
fn modifiers_held() -> bool {
    let keys = [
        VK_LCONTROL,
        VK_RCONTROL,
        VK_LMENU,
        VK_RMENU,
        VK_LSHIFT,
        VK_RSHIFT,
        VK_CONTROL,
        VK_MENU,
        VK_SHIFT,
    ];
    unsafe { keys.iter().any(|&vk| (GetAsyncKeyState(vk as i32) as u16) & 0x8000 != 0) }
}

#[cfg(windows)]
pub fn copy_to_clipboard(text: &str) -> Result<(), String> {
    let wide: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
    let byte_len = wide.len() * std::mem::size_of::<u16>();

    unsafe {
        if OpenClipboard(ptr::null_mut()) == 0 {
            return Err("Failed to open Windows clipboard.".to_string());
        }
        EmptyClipboard();
        let hmem = GlobalAlloc(GMEM_MOVEABLE, byte_len);
        if hmem.is_null() {
            CloseClipboard();
            return Err("Failed to allocate clipboard memory.".to_string());
        }
        let dst = GlobalLock(hmem) as *mut u16;
        if dst.is_null() {
            CloseClipboard();
            return Err("Failed to lock clipboard memory.".to_string());
        }
        ptr::copy_nonoverlapping(wide.as_ptr(), dst, wide.len());
        GlobalUnlock(hmem);
        let res = SetClipboardData(CF_UNICODETEXT, hmem);
        CloseClipboard();
        if res.is_null() {
            return Err("Failed to write text to clipboard.".to_string());
        }
    }
    Ok(())
}

#[cfg(windows)]
fn send_ctrl_v() {
    let make_key = |vk: u16, up: bool| INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: vk,
                wScan: 0,
                dwFlags: if up { KEYEVENTF_KEYUP } else { 0 },
                time: 0,
                dwExtraInfo: 0,
            },
        },
    };
    let inputs = [
        make_key(VK_CONTROL, false),
        make_key(VK_V, false),
        make_key(VK_V, true),
        make_key(VK_CONTROL, true),
    ];
    unsafe {
        SendInput(
            inputs.len() as u32,
            inputs.as_ptr(),
            std::mem::size_of::<INPUT>() as i32,
        );
    }
}

#[cfg(windows)]
pub fn deliver(text: &str, paste: bool) -> Result<String, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok("No text".to_string());
    }
    // Wait briefly so trigger modifiers are released before pasting.
    if paste {
        for _ in 0..30 {
            if !modifiers_held() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }
    copy_to_clipboard(trimmed)?;
    if paste {
        send_ctrl_v();
        Ok("Pasted".to_string())
    } else {
        Ok("Copied".to_string())
    }
}

#[cfg(not(windows))]
pub fn deliver(_text: &str, _paste: bool) -> Result<String, String> {
    Ok("Unsupported platform".to_string())
}
