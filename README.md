# Magpi Screensaver – a mathematical screensaver

A calm Windows screensaver with mathematical visuals on a dark background. It cycles between eight
scenes, each shown for one and a half to three minutes, with slow fades between them:

| Scene | What it shows |
| --- | --- |
| Mandelbrot | a slow, slightly rotating zoom into one of ten points on the boundary of the set; hue from the smooth iteration count, brightness from the distance estimate, so the boundary glows |
| Lorenz | three trajectories of the Lorenz system that start 10⁻⁴ apart and drift apart, in a slowly rotating 3D projection |
| Attractors | Clifford and de Jong attractors built up as density maps (log scale) in 15 s each; the finished map turns slowly while its colours drift |
| Lissajous | Lissajous curves drawn by a moving pen while their phase turns |
| Spirograph | hypotrochoids drawn by a circle rolling inside another |
| Fourier | a chain of 80 epicycles (the largest terms of a discrete Fourier transform) drawing a heart, a star, π or a Dala horse |
| Life | Conway's Game of Life on a torus; cells glow up when born and fade when they die, and a new random pattern starts when the old one settles |
| Logo | the Magpi North logo, each outline drawn by its own chain of 120 epicycles, left to right |

Every monitor gets its own window and its own order of scenes.

It is meant to be light: everything is drawn on the GPU (wgpu on DirectX 12) at no more than 30
frames per second, the CPU only computes curves and attractor points, and nothing is drawn while
Windows has turned the displays off.

## No network, no data

Magpi Screensaver never contacts the network. It has no network code and links no network library; it reads no
files, writes no files and stores no settings. Everything it shows is computed on the PC.

## How it works

Each frame, the scene of the moment fills a list of glowing line segments (and, for the Mandelbrot
and attractor scenes, a full-screen background). The GPU draws them in two passes: first into a
floating-point texture, where light adds up, then to the screen with a soft roll-off for bright
areas, the fade between scenes, sRGB encoding and a little dither against banding.

The mathematics, in short (the comments in `src/scenes.rs` and `src/shaders.wgsl` give the details):

- **Mandelbrot**: z → z² + c from z = 0. The smooth iteration count μ = n + 1 − log₂(log |z|) gives
  the hue without bands; the distance estimate |z| log |z| / |z′| says how far a pixel is from the
  boundary, and pixels near it glow.
- **Strange attractors**: Clifford, x′ = sin(a y) + c cos(a x), y′ = sin(b x) + d cos(b y); de Jong,
  x′ = sin(a y) − cos(b x), y′ = sin(c x) − cos(d y). Millions of iterations, counted per pixel and
  shown on a log scale.
- **Lorenz**: dx/dt = σ(y − x), dy/dt = x(ρ − z) − y, dz/dt = xy − βz with σ = 10, ρ = 28,
  β = 8/3, integrated with fourth-order Runge–Kutta.
- **Lissajous**: x = sin(a t + φ), y = sin(b t) for small whole-number ratios a : b.
- **Spirograph**: a circle of radius r rolling inside one of radius R, with the pen at distance d.
- **Fourier epicycles**: a closed outline is sampled at N points, read as complex numbers and
  transformed; each term c_k is a circle of radius |c_k| turning k times per round, and the chain
  of circles traces the outline. The logo's outlines come from `assets/magpi-north-logo.svg`, which
  `build.rs` turns into points when the program is built.
- **Game of Life**: a dead cell with three live neighbours is born; a live cell with two or three
  survives; every other cell dies.

## Command line

Windows calls a screensaver with these arguments; `magpi-screensaver.scr` handles them:

| Argument | Meaning |
| --- | --- |
| `/s` | run full screen on every monitor; any key, click, wheel or mouse move ends it |
| `/p <hwnd>` | preview inside the Screen Saver Settings dialog (shows the Lissajous scene, or the first scene built in if it is left out) |
| `/c`, `/c:<hwnd>` or none | settings: a message box, there is nothing to set |

For development:

| Argument | Meaning |
| --- | --- |
| `/w [scene] [variant]` | run in an ordinary 1280×720 window; Esc closes it. Without `scene` it cycles through all scenes; `scene` is one of `mandelbrot`, `lorenz`, `attractors`, `lissajous`, `spirograph`, `fourier`, `life`, `logo` (a prefix is enough) and shows only that one; `variant` picks its first figure |
| `/render <scene> <variant> <seconds> <width> <height> <out.bmp>` | draw one frame offscreen after `seconds` of the scene and save it as a BMP |

A scene that is left out of the build (see Build) cannot be named; the program says so in a message
box.

## Build

Releases are built on Linux or WSL with Rust's GNU target, `x86_64-pc-windows-gnu`, and the
mingw-w64 cross compiler. On Ubuntu or Debian, once:

```sh
sudo apt-get install mingw-w64
rustup target add x86_64-pc-windows-gnu
```

Then, from the repository folder:

```sh
tools/build-release.sh                       # all scenes
tools/build-release.sh --exclude life,logo   # without the scenes named
```

The script builds the program and packs `dist/magpi-screensaver-<version>.zip` (with `-no-life-logo`
or the like in the name when scenes are excluded). The zip holds the program as
`magpi-screensaver.scr` and the files that go with it (see Licence). The script prints the SHA-256 of
the program and of the zip. Built from the same source with the same toolchain, both are meant to
come out byte for byte the same, so that a release can be checked by building it again.

The screensaver is the program renamed to `.scr`. It needs nothing installed besides Windows 10 or
11 and a DirectX 12 graphics card: its C runtime is `msvcrt.dll`, which is part of Windows, and the
other DLLs it imports are Windows' own as well.

Each scene is a Cargo feature, all on by default; `--exclude` turns the named ones off. A scene that
is left out is not compiled into the program at all: without `logo`, for instance, neither the logo
nor the SVG step in `build.rs` is part of it. For all scenes, the script calls cargo like this:

```sh
RUSTFLAGS="-C link-self-contained=no -C link-arg=-Wl,--no-insert-timestamp \
--remap-path-prefix=$HOME=~ --remap-path-prefix=$PWD=." \
  cargo build --release --locked --target x86_64-pc-windows-gnu --no-default-features \
  --features mandelbrot,lorenz,attractors,lissajous,spirograph,fourier,life,logo
```

- `-C link-self-contained=no` makes Rust link the mingw-w64 runtime installed by apt instead of the
  start-up files that come with its target, so the runtime in the program is the version whose
  licence is in `licenses/`.
- `--no-insert-timestamp` leaves the link time out of the program, so that the same source gives the
  same file.
- The two `--remap-path-prefix` flags keep the builder's home and project folders out of the program;
  Rust would otherwise write the source paths of what it compiles into it.
- `.gitattributes` gives every checkout LF line endings, Windows too: the shader source is compiled
  into the program, so a checkout with other line endings would give a different file.

Dependencies are few and pinned in `Cargo.lock`: `wgpu` (DirectX 12 backend and WGSL only), `winit`,
`windows-sys`, `bytemuck` and `pollster`, plus `usvg` at build time only.

## Install

For one user, without administrator rights:

1. Unpack the zip to a folder where it can stay, for example `%LOCALAPPDATA%\Programs`.
2. Right-click `magpi-screensaver.scr` and choose **Install**. Windows sets it as the screensaver of
   the signed-in user (the Install verb runs `rundll32.exe desk.cpl,InstallScreenSaver` on the file).

**Install** does not copy the file: Windows remembers where it is (`SCRNSAVE.EXE` below), so the
screensaver stops working if the folder is moved or deleted. Unsigned, the file may get a
SmartScreen warning.

To make it available to every user of the PC, or to set it up by hand:

1. Copy `magpi-screensaver.scr` to `C:\Windows\System32\magpi-screensaver.scr` (needs administrator
   rights). The Screen Saver Settings dialog lists the `.scr` files in that folder.
2. Select it in the Screen Saver Settings dialog (`control desk.cpl,,@screensaver`), or set these
   values under `HKCU\Control Panel\Desktop` (all are `REG_SZ` strings):

   | Value | Data |
   | --- | --- |
   | `SCRNSAVE.EXE` | `C:\Windows\System32\magpi-screensaver.scr` |
   | `ScreenSaveActive` | `1` |
   | `ScreenSaveTimeOut` | `600` (seconds of idle time before it starts) |
   | `ScreenSaverIsSecure` | `0`, or `1` to show the sign-in screen afterwards |

   The registry values are read at sign-in; to apply them at once, sign out and in, or open and
   close the Screen Saver Settings dialog. A group policy for the screensaver overrides them.
3. When the displays turn off is a separate power setting, not part of the screensaver, for example
   `powercfg /change monitor-timeout-ac <minutes>`.

## Layout

| File | Contents |
| --- | --- |
| `src/main.rs` | arguments, windows (one per monitor), frame pacing, exit on input, offscreen rendering |
| `src/gpu.rs` | the wgpu device and pipelines, and a render target per window |
| `src/shaders.wgsl` | Mandelbrot, density map, anti-aliased glowing line segments, final tone mapping and dither |
| `src/scenes.rs` | the scenes and the director that cycles between them |
| `src/power.rs` | listens for the display on/off notification |
| `src/rng.rs` | a small random number generator |
| `build.rs` | turns the logo SVG into outlines at build time |
| `assets/magpi-north-logo.svg` | the Magpi North logo (magpinorth.com) |
| `licenses/` | licence texts of the mingw-w64 runtime and the Rust standard library |
| `tools/build-release.sh` | builds a release and packs it as a zip (see Build) |
| `tools/third-party-licenses.ps1` | writes `THIRD-PARTY-LICENSES` from cargo's list of dependencies |
| `.gitattributes` | LF line endings in every checkout |
| `LICENSE`, `TRADEMARKS.md`, `THIRD-PARTY-LICENSES` | see Licence below |

## Licence

The source code is released under the MIT License (`LICENSE`).

The name "Magpi North" and the Magpi North logo (`assets/magpi-north-logo.svg` and everything derived
from it) are not covered by the MIT License. You may build on the code, but not publish your version as
Magpi North's or with the logo; see `TRADEMARKS.md`.

The program contains code from the Rust crates listed in `THIRD-PARTY-LICENSES`, with their licences
and licence texts, and from the Rust standard library, the mingw-w64 runtime and GCC's runtime
library, which the top of that file describes. The crates' licences all allow use in an
MIT-licensed program.

When you give the program to others, give these files with it (the zip from
`tools/build-release.sh` holds them all):

- `magpi-screensaver.scr`
- `LICENSE` and `TRADEMARKS.md`
- `THIRD-PARTY-LICENSES`
- `licenses/COPYRIGHT-library.html`

After a dependency or the toolchain changes, run
`powershell -ExecutionPolicy Bypass -File tools\third-party-licenses.ps1` on Windows to write
`THIRD-PARTY-LICENSES` again.
