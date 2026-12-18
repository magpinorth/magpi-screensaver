//! Knows whether the displays are off, so that the screensaver stops drawing while nobody can
//! see it (Windows turns the screens off after a while but leaves the screensaver running).

use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, Ordering};
use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::System::Power::{POWERBROADCAST_SETTING, RegisterPowerSettingNotification};
use windows_sys::Win32::System::SystemServices::GUID_CONSOLE_DISPLAY_STATE;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DEVICE_NOTIFY_WINDOW_HANDLE, DefWindowProcW, PBT_POWERSETTINGCHANGE,
    RegisterClassW, WM_POWERBROADCAST, WNDCLASSW,
};

static DISPLAY_OFF: AtomicBool = AtomicBool::new(false);

pub fn display_off() -> bool {
    DISPLAY_OFF.load(Ordering::Relaxed)
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Creates a hidden window that receives the display on/off notifications. Must be called on
/// the thread that runs the event loop, which also delivers this window's messages.
pub fn watch() {
    unsafe {
        let hinst = GetModuleHandleW(null());
        let class = wide("MagpiScreensaverPowerWatch");
        let wc = WNDCLASSW {
            style: 0,
            lpfnWndProc: Some(wndproc),
            cbClsExtra: 0,
            cbWndExtra: 0,
            hInstance: hinst,
            hIcon: null_mut(),
            hCursor: null_mut(),
            hbrBackground: null_mut(),
            lpszMenuName: null(),
            lpszClassName: class.as_ptr(),
        };
        RegisterClassW(&wc);
        let hwnd = CreateWindowExW(
            0,
            class.as_ptr(),
            class.as_ptr(),
            0,
            0,
            0,
            0,
            0,
            null_mut(),
            null_mut(),
            hinst,
            null(),
        );
        if !hwnd.is_null() {
            RegisterPowerSettingNotification(
                hwnd,
                &GUID_CONSOLE_DISPLAY_STATE,
                DEVICE_NOTIFY_WINDOW_HANDLE,
            );
        }
    }
}

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    unsafe {
        if msg == WM_POWERBROADCAST && wp as u32 == PBT_POWERSETTINGCHANGE && lp != 0 {
            let s = &*(lp as *const POWERBROADCAST_SETTING);
            let g = &s.PowerSetting;
            let want = &GUID_CONSOLE_DISPLAY_STATE;
            let same = g.data1 == want.data1
                && g.data2 == want.data2
                && g.data3 == want.data3
                && g.data4 == want.data4;
            if same && s.DataLength >= 4 {
                // 0 = off, 1 = on, 2 = dimmed
                let state = std::ptr::read_unaligned(s.Data.as_ptr() as *const u32);
                DISPLAY_OFF.store(state == 0, Ordering::Relaxed);
            }
            return 1;
        }
        DefWindowProcW(hwnd, msg, wp, lp)
    }
}
