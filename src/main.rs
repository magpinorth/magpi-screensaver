//! Magpi Screensaver: a calm Windows screensaver with mathematical visuals.
//!
//! Windows starts a screensaver (an .exe renamed .scr) with one of these arguments:
//!   /s           run full screen on every monitor until the mouse or keyboard is used
//!   /p <hwnd>    draw a preview inside the given window (the Screen Saver Settings dialog)
//!   /c[:<hwnd>]  show settings; also used when there are no arguments
//! Two more are for development:
//!   /w [scene] [variant]                         run in an ordinary window
//!   /render <scene> <variant> <seconds> <w> <h> <out.bmp>   draw one frame to a file

#![windows_subsystem = "windows"]
// With scenes left out of the build (features in Cargo.toml), some small shared helpers go unused.
#![cfg_attr(
    not(all(
        feature = "mandelbrot",
        feature = "lorenz",
        feature = "attractors",
        feature = "lissajous",
        feature = "spirograph",
        feature = "fourier",
        feature = "life",
        feature = "logo"
    )),
    allow(dead_code, unused_imports)
)]

mod gpu;
mod power;
mod rng;
mod scenes;

use gpu::{Gpu, Target};
use rng::Rng;
use scenes::{Director, Frame, Kind};
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Fullscreen, Window, WindowId};

/// Frames per second: the visuals are slow, so 30 is plenty and keeps the GPU almost idle.
const FPS: f64 = 30.0;

#[derive(Clone, Debug)]
enum Mode {
    Screensaver,
    Preview(isize),
    Config(isize),
    Windowed {
        scene: Option<Kind>,
        variant: Option<usize>,
    },
    Render {
        scene: Option<Kind>,
        variant: Option<usize>,
        seconds: f32,
        w: u32,
        h: u32,
        out: String,
    },
    /// A scene name on the command line that is unknown or not built in.
    BadScene(String),
}

/// The scene named on the command line: none for all scenes, or an error for a name that is
/// unknown or belongs to a scene left out of this build.
fn scene_arg(s: &str) -> Result<Option<Kind>, String> {
    if s.is_empty() {
        return Ok(None);
    }
    match Kind::from_name(s) {
        Some(k) if k.is_built() => Ok(Some(k)),
        Some(k) => Err(format!(
            "The {} scene is not built into this program.",
            k.name()
        )),
        None => Err(format!("There is no scene called \"{s}\".")),
    }
}

fn parse_args(args: &[String]) -> Mode {
    let Some(first) = args.first() else {
        return Mode::Config(0);
    };
    let first = first.trim_start_matches(['/', '-']).to_ascii_lowercase();
    let (flag, inline) = match first.split_once(':') {
        Some((a, b)) => (a.to_string(), Some(b.to_string())),
        None => (first.clone(), None),
    };
    let hwnd = || -> isize {
        inline
            .clone()
            .or_else(|| args.get(1).cloned())
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0)
    };
    let arg = |i: usize| args.get(i).map(String::as_str).unwrap_or("");
    match flag.as_str() {
        "s" => Mode::Screensaver,
        "p" | "l" => Mode::Preview(hwnd()),
        "c" => Mode::Config(hwnd()),
        "w" | "render" => match scene_arg(arg(1)) {
            Err(e) => Mode::BadScene(e),
            Ok(scene) if flag == "w" => Mode::Windowed {
                scene,
                variant: arg(2).parse().ok(),
            },
            Ok(scene) => Mode::Render {
                scene,
                variant: arg(2).parse().ok(),
                seconds: arg(3).parse().unwrap_or(30.0),
                w: arg(4).parse().unwrap_or(1920),
                h: arg(5).parse().unwrap_or(1080),
                out: if arg(6).is_empty() {
                    "frame.bmp".into()
                } else {
                    arg(6).into()
                },
            },
        },
        _ => Mode::Config(0),
    }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn message_box(owner: isize, text: &str) {
    use windows_sys::Win32::UI::WindowsAndMessaging::{MB_ICONINFORMATION, MB_OK, MessageBoxW};
    let (t, c) = (wide(text), wide("Magpi Screensaver"));
    unsafe {
        MessageBoxW(
            owner as _,
            t.as_ptr(),
            c.as_ptr(),
            MB_OK | MB_ICONINFORMATION,
        );
    }
}

/// The settings message: what the screensaver shows, listing the scenes built in.
fn settings_text() -> String {
    let scenes: Vec<&str> = Kind::built().into_iter().map(Kind::describe).collect();
    let list = match scenes.split_last() {
        Some((last, [])) => format!("It shows {last}."),
        Some((last, rest)) => format!("It cycles through {} and {last}.", rest.join(", ")),
        None => String::new(),
    };
    format!("Magpi Screensaver, a mathematical screensaver.\n\n{list}\n\nThere is nothing to set.")
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = parse_args(&args);
    match mode {
        Mode::Config(owner) => message_box(owner, &settings_text()),
        Mode::BadScene(e) => {
            message_box(0, &e);
            std::process::exit(1);
        }
        Mode::Render {
            scene,
            variant,
            seconds,
            w,
            h,
            out,
        } => {
            if let Err(e) = render_to_file(scene, variant, seconds, w, h, &out) {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
        mode => {
            let event_loop = match EventLoop::new() {
                Ok(l) => l,
                Err(_) => return,
            };
            let mut app = App::new(mode);
            let _ = event_loop.run_app(&mut app);
            if let Some(e) = app.error {
                if matches!(app.mode, Mode::Windowed { .. }) {
                    message_box(0, &e);
                }
                std::process::exit(1);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------

struct Win {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    target: Target,
    frame: Frame,
    director: Director,
    last: Instant,
    seed: u64,
}

struct App {
    mode: Mode,
    gpu: Option<Gpu>,
    wins: Vec<Win>,
    start: Instant,
    next_frame: Instant,
    cursor_start: Option<(i32, i32)>,
    started: bool,
    error: Option<String>,
}

impl App {
    fn new(mode: Mode) -> Self {
        let now = Instant::now();
        App {
            mode,
            gpu: None,
            wins: Vec::new(),
            start: now,
            next_frame: now,
            cursor_start: None,
            started: false,
            error: None,
        }
    }

    fn exits_on_input(&self) -> bool {
        matches!(self.mode, Mode::Screensaver)
    }

    fn scene_choice(&self) -> (Option<Kind>, Option<usize>) {
        match self.mode {
            Mode::Windowed { scene, variant } => (scene, variant),
            Mode::Preview(_) => (Some(Kind::preview()), None),
            _ => (None, None),
        }
    }

    fn create_windows(&mut self, el: &ActiveEventLoop) -> Result<(), String> {
        let base = Window::default_attributes().with_title("Magpi Screensaver");
        let mut attrs = Vec::new();
        match self.mode {
            Mode::Screensaver => {
                // Not always-on-top: DXGI then fails to create or resize the swap chain of a
                // full-screen window (seen with wgpu 31 on DirectX 12).
                for m in el.available_monitors() {
                    attrs.push(
                        base.clone()
                            .with_decorations(false)
                            .with_fullscreen(Some(Fullscreen::Borderless(Some(m)))),
                    );
                }
                if attrs.is_empty() {
                    attrs.push(
                        base.clone()
                            .with_fullscreen(Some(Fullscreen::Borderless(None))),
                    );
                }
            }
            Mode::Preview(parent) => {
                use winit::raw_window_handle::{RawWindowHandle, Win32WindowHandle};
                let nz = std::num::NonZeroIsize::new(parent).ok_or("no preview window")?;
                let (w, h) = client_size(parent);
                let a = base
                    .clone()
                    .with_decorations(false)
                    .with_inner_size(PhysicalSize::new(w.max(1), h.max(1)))
                    .with_position(PhysicalPosition::new(0, 0));
                // SAFETY: the handle comes from Windows' Screen Saver Settings dialog and is checked
                // with IsWindow on every frame.
                attrs.push(unsafe {
                    a.with_parent_window(Some(RawWindowHandle::Win32(Win32WindowHandle::new(nz))))
                });
            }
            _ => attrs.push(
                base.clone()
                    .with_inner_size(LogicalSize::new(1280.0, 720.0)),
            ),
        }

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let mut made = Vec::new();
        for a in attrs {
            let window = Arc::new(el.create_window(a).map_err(|e| e.to_string())?);
            if self.exits_on_input() {
                window.set_cursor_visible(false);
            }
            let surface = instance
                .create_surface(window.clone())
                .map_err(|e| e.to_string())?;
            made.push((window, surface));
        }
        let gpu = Gpu::new(instance, made.first().map(|m| &m.1))?;
        let (scene, variant) = self.scene_choice();
        for (i, (window, surface)) in made.into_iter().enumerate() {
            let size = window.inner_size();
            let (w, h) = (size.width.max(1), size.height.max(1));
            let caps = surface.get_capabilities(&gpu.adapter);
            let format = caps
                .formats
                .iter()
                .copied()
                .find(|f| {
                    matches!(
                        f,
                        wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm
                    )
                })
                .or_else(|| caps.formats.first().copied())
                .ok_or("the window cannot be drawn to")?;
            let mut config = surface
                .get_default_config(&gpu.adapter, w, h)
                .ok_or("the window cannot be drawn to")?;
            config.format = format;
            config.present_mode = wgpu::PresentMode::Fifo;
            config.desired_maximum_frame_latency = 2;
            surface.configure(&gpu.device, &config);
            let target = Target::new(&gpu, w, h, format);
            let mut frame = Frame::new(w, h);
            let seed = Rng::from_time(i as u64).next_u64();
            let director = Director::new(Rng::new(seed), &mut frame, scene, variant);
            self.wins.push(Win {
                window,
                surface,
                config,
                target,
                frame,
                director,
                last: Instant::now(),
                seed,
            });
        }
        self.gpu = Some(gpu);
        Ok(())
    }

    fn resize(&mut self, id: WindowId, size: PhysicalSize<u32>) {
        let (scene, variant) = self.scene_choice();
        let Some(gpu) = &self.gpu else { return };
        let Some(win) = self.wins.iter_mut().find(|w| w.window.id() == id) else {
            return;
        };
        let (w, h) = (size.width.max(1), size.height.max(1));
        if w == win.config.width && h == win.config.height {
            return;
        }
        win.config.width = w;
        win.config.height = h;
        win.surface.configure(&gpu.device, &win.config);
        win.target = Target::new(gpu, w, h, win.config.format);
        win.frame = Frame::new(w, h);
        win.director = Director::new(Rng::new(win.seed), &mut win.frame, scene, variant);
    }

    fn draw(&mut self, id: WindowId) {
        let Some(gpu) = &self.gpu else { return };
        let time = self.start.elapsed().as_secs_f32();
        let Some(win) = self.wins.iter_mut().find(|w| w.window.id() == id) else {
            return;
        };
        let now = Instant::now();
        let dt = (now - win.last).as_secs_f32();
        win.last = now;
        win.director.update(dt, &mut win.frame);
        match win.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(st)
            | wgpu::CurrentSurfaceTexture::Suboptimal(st) => {
                let view = st.texture.create_view(&Default::default());
                win.target.render(gpu, &mut win.frame, &view, time);
                win.window.pre_present_notify();
                gpu.queue.present(st);
            }
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                win.surface.configure(&gpu.device, &win.config);
            }
            _ => {}
        }
    }
}

fn client_size(hwnd: isize) -> (u32, u32) {
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::UI::WindowsAndMessaging::GetClientRect;
    let mut r = RECT {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };
    unsafe {
        GetClientRect(hwnd as _, &mut r);
    }
    (
        (r.right - r.left).max(0) as u32,
        (r.bottom - r.top).max(0) as u32,
    )
}

fn cursor_pos() -> (i32, i32) {
    use windows_sys::Win32::Foundation::POINT;
    use windows_sys::Win32::UI::WindowsAndMessaging::GetCursorPos;
    let mut p = POINT { x: 0, y: 0 };
    unsafe {
        GetCursorPos(&mut p);
    }
    (p.x, p.y)
}

fn window_alive(hwnd: isize) -> bool {
    use windows_sys::Win32::UI::WindowsAndMessaging::IsWindow;
    unsafe { IsWindow(hwnd as _) != 0 }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.started {
            return;
        }
        self.started = true;
        power::watch();
        if let Err(e) = self.create_windows(el) {
            self.error = Some(e);
            el.exit();
            return;
        }
        self.start = Instant::now();
        self.cursor_start = Some(cursor_pos());
        self.next_frame = self.start;
        for w in &self.wins {
            w.window.request_redraw();
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        // Input ends the screensaver, but not in the first half second, while the windows settle
        // (and a key released after starting it by hand is not taken for a new key press).
        let exits = self.exits_on_input() && self.start.elapsed() > Duration::from_millis(500);
        let start = self.start;
        let quit = |el: &ActiveEventLoop, why: &str| {
            eprintln!("exit after {:.1} s: {why}", start.elapsed().as_secs_f32());
            el.exit();
        };
        match event {
            WindowEvent::CloseRequested | WindowEvent::Destroyed => quit(el, "window closed"),
            WindowEvent::RedrawRequested => self.draw(id),
            WindowEvent::Resized(size) => self.resize(id, size),
            WindowEvent::KeyboardInput {
                event,
                is_synthetic,
                ..
            } => {
                // Synthetic events are winit telling about keys already down when the window got
                // focus; only a real key press counts.
                let pressed = event.state == ElementState::Pressed && !is_synthetic;
                let escape = event.logical_key == Key::Named(NamedKey::Escape);
                if pressed && (exits || escape) {
                    quit(el, &format!("key {:?}", event.logical_key));
                }
            }
            WindowEvent::MouseInput { .. } | WindowEvent::MouseWheel { .. } if exits => {
                quit(el, "mouse button")
            }
            WindowEvent::CursorMoved { .. } if exits => {
                // Compare screen positions: the position in the event is relative to the window,
                // which moves and grows while it goes full screen.
                let p = cursor_pos();
                let p0 = *self.cursor_start.get_or_insert(p);
                if (p.0 - p0.0).abs() + (p.1 - p0.1).abs() > 10 {
                    quit(el, &format!("mouse moved from {p0:?} to {p:?}"));
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        if gpu::failed() {
            self.error = Some("the graphics device reported an error".into());
            el.exit();
            return;
        }
        if let Mode::Preview(parent) = self.mode {
            if !window_alive(parent) {
                el.exit();
                return;
            }
        }
        let now = Instant::now();
        let step = Duration::from_secs_f64(1.0 / FPS);
        if power::display_off() {
            // Nobody can see it: check again in a second.
            self.next_frame = now + Duration::from_secs(1);
            for w in &mut self.wins {
                w.last = now;
            }
        } else if now >= self.next_frame {
            for w in &self.wins {
                w.window.request_redraw();
            }
            self.next_frame += step;
            if self.next_frame < now {
                self.next_frame = now + step;
            }
        }
        el.set_control_flow(ControlFlow::WaitUntil(self.next_frame));
    }
}

// ---------------------------------------------------------------------------------------------
// Development: draw one frame offscreen and write it as a 24-bit BMP.

fn render_to_file(
    scene: Option<Kind>,
    variant: Option<usize>,
    seconds: f32,
    w: u32,
    h: u32,
    out: &str,
) -> Result<(), String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let gpu = Gpu::new(instance, None)?;
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut target = Target::new(&gpu, w, h, format);
    let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("out"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&Default::default());
    let mut frame = Frame::new(w, h);
    let mut director = Director::new(Rng::new(1), &mut frame, scene, variant);
    let steps = (seconds * FPS as f32).round().max(1.0) as usize;
    for _ in 0..steps {
        director.update(1.0 / FPS as f32, &mut frame);
    }
    target.render(&gpu, &mut frame, &view, seconds);

    let bpr = (w * 4).div_ceil(256) * 256;
    let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (bpr * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bpr),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue.submit([enc.finish()]);
    buf.map_async(wgpu::MapMode::Read, .., |_| {});
    gpu.device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .map_err(|e| e.to_string())?;
    let data = buf.get_mapped_range(..).map_err(|e| format!("{e:?}"))?;

    let row = (w * 3).div_ceil(4) * 4;
    let mut bmp = Vec::with_capacity((54 + row * h) as usize);
    let le32 = |v: &mut Vec<u8>, x: u32| v.extend_from_slice(&x.to_le_bytes());
    bmp.extend_from_slice(b"BM");
    le32(&mut bmp, 54 + row * h);
    le32(&mut bmp, 0);
    le32(&mut bmp, 54);
    le32(&mut bmp, 40);
    le32(&mut bmp, w);
    le32(&mut bmp, h);
    bmp.extend_from_slice(&1u16.to_le_bytes());
    bmp.extend_from_slice(&24u16.to_le_bytes());
    for _ in 0..6 {
        le32(&mut bmp, 0);
    }
    for y in (0..h).rev() {
        let start = bmp.len();
        for x in 0..w {
            let i = (y * bpr + x * 4) as usize;
            bmp.extend_from_slice(&[data[i + 2], data[i + 1], data[i]]);
        }
        bmp.resize(start + row as usize, 0);
    }
    std::fs::write(out, bmp).map_err(|e| e.to_string())
}
