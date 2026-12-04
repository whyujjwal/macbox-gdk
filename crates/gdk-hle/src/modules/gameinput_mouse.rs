//! Optional foreground mouse input for the keyboard's stand-in gamepad.

use super::{PadState, mac};

/// Motion and buttons reported by the focused host since its last poll.
#[derive(Clone, Copy, Default)]
pub(super) struct Sample {
    pub(super) motion: [i32; 2],
    pub(super) left_button: bool,
    pub(super) right_button: bool,
}

/// Keep relative movement and taps until a current reading reaches the title.
#[derive(Default)]
pub(super) struct Pad {
    motion: [i32; 2],
    motion_at: u64,
    held: [bool; 2],
    pressed_at: [Option<u64>; 2],
}

const INPUT_MAX_AGE_US: u64 = 250_000;
const COUNTS_FOR_FULL_STICK: f32 = 24.0;

impl Pad {
    pub(super) fn poll(&mut self, sample: Option<Sample>, now: u64) {
        let Some(sample) = sample else {
            self.reset();
            return;
        };
        if now.saturating_sub(self.motion_at) > INPUT_MAX_AGE_US {
            self.motion = [0; 2];
        }
        if sample.motion != [0; 2] {
            for (total, delta) in self.motion.iter_mut().zip(sample.motion) {
                *total = total.saturating_add(delta);
            }
            self.motion_at = now;
        }
        self.held = [sample.left_button, sample.right_button];
        for (press, down) in self.pressed_at.iter_mut().zip(self.held) {
            if down {
                *press = Some(now);
            }
        }
    }

    pub(super) fn apply(&self, base: PadState, now: u64) -> PadState {
        let axis = |counts: i32| (counts as f32 / COUNTS_FOR_FULL_STICK).clamp(-1.0, 1.0);
        let trigger = |i: usize| {
            let recent_press =
                self.pressed_at[i].is_some_and(|at| now.saturating_sub(at) <= INPUT_MAX_AGE_US);
            if self.held[i] || recent_press {
                1.0
            } else {
                0.0
            }
        };
        mac::merged(
            base,
            PadState {
                right_x: axis(self.motion[0]),
                right_y: -axis(self.motion[1]),
                left_trigger: trigger(1),
                right_trigger: trigger(0),
                ..PadState::default()
            },
        )
    }

    pub(super) fn handed(&mut self) {
        self.motion = [0; 2];
        self.pressed_at = [None; 2];
    }

    pub(super) fn reset(&mut self) {
        *self = Self::default();
    }
}

#[cfg(windows)]
pub(super) use host::RawMouse;

#[cfg(windows)]
mod host {
    use std::ptr::{null, null_mut};

    use windows_sys::Win32::Foundation::HWND;
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::Input::{
        GetRawInputData, GetRegisteredRawInputDevices, MOUSE_MOVE_ABSOLUTE, RAWINPUT,
        RAWINPUTDEVICE, RAWINPUTHEADER, RAWMOUSE, RID_INPUT, RIM_TYPEMOUSE,
        RegisterRawInputDevices,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, HWND_MESSAGE, MSG, PM_REMOVE, PeekMessageW,
        RI_MOUSE_LEFT_BUTTON_DOWN, RI_MOUSE_LEFT_BUTTON_UP, RI_MOUSE_RIGHT_BUTTON_DOWN,
        RI_MOUSE_RIGHT_BUTTON_UP, WM_INPUT,
    };

    use super::Sample;

    const GENERIC_DESKTOP: u16 = 1;
    const MOUSE: u16 = 2;
    const DEVICE_SIZE: u32 = size_of::<RAWINPUTDEVICE>() as u32;

    pub(in super::super) struct RawMouse {
        // Owned and pumped by the host polling thread for the process lifetime.
        window: usize,
        held: [bool; 2],
    }

    fn free_mouse_registration() -> bool {
        let mut count = 0;
        // SAFETY: a null buffer asks for the required number of devices.
        if unsafe { GetRegisteredRawInputDevices(null_mut(), &mut count, DEVICE_SIZE) } == u32::MAX
        {
            return false;
        }
        if count == 0 {
            return true;
        }
        let mut devices = vec![RAWINPUTDEVICE::default(); count as usize];
        // SAFETY: the buffer has room for count registrations.
        let count =
            unsafe { GetRegisteredRawInputDevices(devices.as_mut_ptr(), &mut count, DEVICE_SIZE) };
        count != u32::MAX
            && !devices
                .iter()
                .take(count as usize)
                .any(|device| device.usUsagePage == GENERIC_DESKTOP && device.usUsage == MOUSE)
    }

    impl RawMouse {
        pub(in super::super) fn start() -> Option<Self> {
            if std::env::var("MACBOX_MOUSE_PAD").as_deref() != Ok("1") {
                return None;
            }
            if !free_mouse_registration() {
                tracing::warn!("mouse pad could not reserve the raw mouse device");
                return None;
            }
            // SAFETY: use a system class and a message-only window on this thread.
            let window = unsafe {
                CreateWindowExW(
                    0,
                    windows_sys::w!("STATIC"),
                    null(),
                    0,
                    0,
                    0,
                    0,
                    0,
                    HWND_MESSAGE,
                    null_mut(),
                    GetModuleHandleW(null()),
                    null(),
                )
            };
            if window.is_null() {
                tracing::warn!(error = %std::io::Error::last_os_error(), "mouse pad window creation failed");
                return None;
            }
            let device = RAWINPUTDEVICE {
                usUsagePage: GENERIC_DESKTOP,
                usUsage: MOUSE,
                dwFlags: 0,
                hwndTarget: window,
            };
            // SAFETY: one initialized device descriptor for the live window.
            if unsafe { RegisterRawInputDevices(&device, 1, DEVICE_SIZE) } == 0 {
                tracing::warn!(error = %std::io::Error::last_os_error(), "mouse pad registration failed");
                // SAFETY: this thread created the window.
                unsafe { DestroyWindow(window) };
                return None;
            }
            tracing::info!(
                "mouse pad enabled: movement drives the right stick, clicks drive the triggers"
            );
            Some(Self {
                window: window as usize,
                held: [false; 2],
            })
        }

        pub(in super::super) fn poll(&mut self, focused: bool) -> Option<Sample> {
            let mut motion = [0i32; 2];
            let mut pressed = [false; 2];
            let mut message = MSG::default();
            // SAFETY: this is our window, on the thread that created it.
            while unsafe {
                PeekMessageW(
                    &mut message,
                    self.window as HWND,
                    WM_INPUT,
                    WM_INPUT,
                    PM_REMOVE,
                )
            } != 0
            {
                if focused && let Some(mouse) = raw_mouse(&message) {
                    if mouse.usFlags & MOUSE_MOVE_ABSOLUTE == 0 {
                        motion[0] = motion[0].saturating_add(mouse.lLastX);
                        motion[1] = motion[1].saturating_add(mouse.lLastY);
                    }
                    // SAFETY: the raw mouse packet reports button flags in this field.
                    let flags = u32::from(unsafe { mouse.Anonymous.Anonymous.usButtonFlags });
                    let buttons = [
                        (RI_MOUSE_LEFT_BUTTON_DOWN, RI_MOUSE_LEFT_BUTTON_UP),
                        (RI_MOUSE_RIGHT_BUTTON_DOWN, RI_MOUSE_RIGHT_BUTTON_UP),
                    ];
                    for (i, (down, up)) in buttons.into_iter().enumerate() {
                        if flags & down != 0 {
                            pressed[i] = true;
                            self.held[i] = true;
                        }
                        if flags & up != 0 {
                            self.held[i] = false;
                        }
                    }
                }
                // SAFETY: clean up the removed WM_INPUT message after reading it.
                unsafe {
                    DefWindowProcW(
                        message.hwnd,
                        message.message,
                        message.wParam,
                        message.lParam,
                    )
                };
            }
            if !focused {
                self.held = [false; 2];
                return None;
            }
            Some(Sample {
                motion,
                left_button: self.held[0] || pressed[0],
                right_button: self.held[1] || pressed[1],
            })
        }
    }

    fn raw_mouse(message: &MSG) -> Option<RAWMOUSE> {
        let mut input = RAWINPUT::default();
        let mut size = size_of::<RAWINPUT>() as u32;
        let header = size_of::<RAWINPUTHEADER>() as u32;
        // SAFETY: lParam is the removed WM_INPUT handle, and input is an aligned buffer.
        let read = unsafe {
            GetRawInputData(
                message.lParam as _,
                RID_INPUT,
                (&mut input as *mut RAWINPUT).cast(),
                &mut size,
                header,
            )
        };
        if read == u32::MAX
            || read < header + size_of::<RAWMOUSE>() as u32
            || input.header.dwType != RIM_TYPEMOUSE
        {
            return None;
        }
        // SAFETY: the successful read returned a complete mouse packet.
        Some(unsafe { input.data.mouse })
    }
}
