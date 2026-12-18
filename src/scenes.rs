//! The scenes and the director that cycles between them.
//!
//! A scene does not draw anything itself: each frame it fills a `Frame` with a background
//! (Mandelbrot view or attractor density histogram) and a list of line segments in pixels.

use crate::rng::Rng;
use bytemuck::{Pod, Zeroable};
#[cfg(any(feature = "lorenz", feature = "life"))]
use std::collections::VecDeque;
#[cfg(feature = "fourier")]
use std::f32::consts::PI;
use std::f32::consts::TAU;

// ---------------------------------------------------------------------------------------------
// Frame

#[cfg_attr(not(feature = "mandelbrot"), allow(dead_code))]
pub struct MandelView {
    pub center: [f64; 2],
    pub scale: f64, // complex units per pixel
    pub iter: f32,
    pub angle: f32,
    pub phase: f32,
}

pub enum Background {
    Black,
    #[cfg_attr(not(feature = "mandelbrot"), allow(dead_code))]
    Mandel(MandelView),
    /// The attractor histogram, turned by `angle` (radians) with its hue shifted by `hue`.
    #[cfg_attr(not(feature = "attractors"), allow(dead_code))]
    Density {
        angle: f32,
        hue: f32,
    },
}

/// One line segment, as the GPU reads it (see `SegIn` in shaders.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Seg {
    pub a: [f32; 2],
    pub b: [f32; 2],
    pub color: [f32; 4],
    pub wg: [f32; 2],
}

pub struct Frame {
    pub w: f32,
    pub h: f32,
    pub bg: Background,
    pub segs: Vec<Seg>,
    /// Attractor visit counts, one per pixel, row-major.
    pub hist: Vec<u32>,
    pub hist_dirty: bool,
    /// The count shown at full brightness.
    pub hist_ref: f32,
    pub density_gamma: f32,
    /// Four linear-RGB colours for the background shaders.
    pub pal: [[f32; 4]; 4],
    /// Brightness of the whole frame, 0..1.
    pub fade: f32,
}

impl Frame {
    pub fn new(w: u32, h: u32) -> Self {
        Frame {
            w: w as f32,
            h: h as f32,
            bg: Background::Black,
            segs: Vec::with_capacity(8192),
            hist: vec![0; (w * h) as usize],
            hist_dirty: true,
            hist_ref: 1.0,
            density_gamma: 1.0,
            pal: [[0.0; 4]; 4],
            fade: 0.0,
        }
    }

    /// Length unit: 1.0 on a 1080-pixel-high screen.
    pub fn unit(&self) -> f32 {
        self.w.min(self.h) / 1080.0
    }

    pub fn clear_hist(&mut self) {
        self.hist.fill(0);
        self.hist_ref = 1.0;
        self.hist_dirty = true;
    }

    #[cfg(any(feature = "mandelbrot", feature = "attractors"))]
    pub fn set_palette(&mut self, p: &[[f32; 3]; 4]) {
        for (dst, src) in self.pal.iter_mut().zip(p) {
            let l = srgb(*src);
            *dst = [l[0], l[1], l[2], 1.0];
        }
    }

    /// A line in pixels; `color` is linear RGB, `width` in pixels, `glow` the halo strength.
    pub fn line(
        &mut self,
        a: [f32; 2],
        b: [f32; 2],
        color: [f32; 3],
        intensity: f32,
        width: f32,
        glow: f32,
    ) {
        // Thin lines are drawn one pixel wide and dimmer, which looks the same and stays smooth.
        let (w, i) = if width < 1.0 {
            (1.0, intensity * width)
        } else {
            (width, intensity)
        };
        self.segs.push(Seg {
            a,
            b,
            color: [color[0], color[1], color[2], i],
            wg: [w, glow],
        });
    }

    #[cfg(any(feature = "spirograph", feature = "fourier", feature = "logo"))]
    pub fn circle(&mut self, c: [f32; 2], r: f32, color: [f32; 3], intensity: f32, width: f32) {
        let n = (r * 0.5).clamp(12.0, 72.0) as usize;
        let mut prev = [c[0] + r, c[1]];
        for i in 1..=n {
            let a = TAU * i as f32 / n as f32;
            let p = [c[0] + r * a.cos(), c[1] + r * a.sin()];
            self.line(prev, p, color, intensity, width, 0.0);
            prev = p;
        }
    }

    /// A bright round dot (a segment of length zero).
    #[cfg(any(
        feature = "lorenz",
        feature = "lissajous",
        feature = "spirograph",
        feature = "fourier",
        feature = "logo"
    ))]
    pub fn dot(&mut self, c: [f32; 2], color: [f32; 3], intensity: f32, size: f32) {
        self.line(c, c, color, intensity, size, 1.0);
    }
}

/// sRGB colour to linear RGB.
pub fn srgb(c: [f32; 3]) -> [f32; 3] {
    let f = |x: f32| {
        if x <= 0.04045 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        }
    };
    [f(c[0]), f(c[1]), f(c[2])]
}

#[cfg(any(
    feature = "lissajous",
    feature = "spirograph",
    feature = "fourier",
    feature = "life"
))]
fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Brightness of a part that runs from 0 to `len` seconds: fades in and out over `edge` seconds.
fn window(t: f32, len: f32, edge: f32) -> f32 {
    smooth(t / edge) * smooth((len - t) / edge)
}

// ---------------------------------------------------------------------------------------------
// Palettes (sRGB)

/// Cyclic palettes for the Mandelbrot set.
#[cfg(feature = "mandelbrot")]
const MANDEL_PALETTES: [[[f32; 3]; 4]; 4] = [
    // ocean and gold
    [
        [0.05, 0.12, 0.35],
        [0.10, 0.55, 0.68],
        [0.96, 0.90, 0.70],
        [0.85, 0.45, 0.12],
    ],
    // aurora
    [
        [0.18, 0.06, 0.40],
        [0.70, 0.22, 0.58],
        [0.42, 0.88, 0.72],
        [0.10, 0.36, 0.72],
    ],
    // ember
    [
        [0.38, 0.05, 0.08],
        [0.96, 0.52, 0.14],
        [1.00, 0.93, 0.68],
        [0.38, 0.16, 0.52],
    ],
    // ice
    [
        [0.04, 0.10, 0.25],
        [0.30, 0.62, 0.90],
        [0.92, 0.97, 1.00],
        [0.30, 0.40, 0.70],
    ],
];

/// Palettes from dark to bright for the density maps.
#[cfg(feature = "attractors")]
const DENSITY_PALETTES: [[[f32; 3]; 4]; 4] = [
    // ice
    [
        [0.05, 0.10, 0.28],
        [0.10, 0.40, 0.65],
        [0.45, 0.80, 0.90],
        [0.96, 0.99, 1.00],
    ],
    // ember
    [
        [0.25, 0.04, 0.06],
        [0.70, 0.20, 0.08],
        [0.98, 0.60, 0.20],
        [1.00, 0.95, 0.80],
    ],
    // violet
    [
        [0.14, 0.05, 0.30],
        [0.45, 0.14, 0.55],
        [0.88, 0.45, 0.72],
        [1.00, 0.90, 0.97],
    ],
    // jade
    [
        [0.03, 0.16, 0.14],
        [0.08, 0.45, 0.35],
        [0.50, 0.85, 0.60],
        [0.94, 1.00, 0.88],
    ],
];

/// Pairs of line colours (sRGB): older/darker, newer/brighter.
#[cfg(any(
    feature = "lissajous",
    feature = "spirograph",
    feature = "fourier",
    feature = "life"
))]
const LINE_COLOURS: [([f32; 3], [f32; 3]); 5] = [
    ([0.20, 0.30, 0.85], [0.55, 0.95, 1.00]),
    ([0.85, 0.30, 0.15], [1.00, 0.85, 0.50]),
    ([0.50, 0.20, 0.85], [1.00, 0.65, 0.90]),
    ([0.10, 0.55, 0.45], [0.70, 1.00, 0.75]),
    ([0.70, 0.55, 0.20], [1.00, 0.95, 0.75]),
];

// ---------------------------------------------------------------------------------------------
// Director

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Mandelbrot,
    Lorenz,
    Attractors,
    Lissajous,
    Spirograph,
    Fourier,
    Life,
    Logo,
}

pub const ALL: [Kind; 8] = [
    Kind::Mandelbrot,
    Kind::Lorenz,
    Kind::Attractors,
    Kind::Lissajous,
    Kind::Spirograph,
    Kind::Fourier,
    Kind::Life,
    Kind::Logo,
];

// Each scene is a Cargo feature, all on by default; `cargo build --no-default-features --features
// ...` or `tools/build-release.sh --exclude ...` leaves some out. A scene that is left out is not
// compiled at all: its items below carry `#[cfg(feature = "...")]`.
#[cfg(not(any(
    feature = "mandelbrot",
    feature = "lorenz",
    feature = "attractors",
    feature = "lissajous",
    feature = "spirograph",
    feature = "fourier",
    feature = "life",
    feature = "logo"
)))]
compile_error!("Magpi Screensaver needs at least one scene: enable one of its scene features.");

impl Kind {
    /// The scene whose name starts with `s` (any case), built in or not.
    pub fn from_name(s: &str) -> Option<Kind> {
        let s = s.to_ascii_lowercase();
        ALL.iter().copied().find(|k| k.name().starts_with(&s))
    }

    /// The name used on the command line and for the Cargo feature.
    pub fn name(self) -> String {
        format!("{self:?}").to_ascii_lowercase()
    }

    /// Whether the scene was compiled into this program.
    pub fn is_built(self) -> bool {
        match self {
            Kind::Mandelbrot => cfg!(feature = "mandelbrot"),
            Kind::Lorenz => cfg!(feature = "lorenz"),
            Kind::Attractors => cfg!(feature = "attractors"),
            Kind::Lissajous => cfg!(feature = "lissajous"),
            Kind::Spirograph => cfg!(feature = "spirograph"),
            Kind::Fourier => cfg!(feature = "fourier"),
            Kind::Life => cfg!(feature = "life"),
            Kind::Logo => cfg!(feature = "logo"),
        }
    }

    /// The scenes compiled into this program, in the order of `ALL`.
    pub fn built() -> Vec<Kind> {
        ALL.iter().copied().filter(|k| k.is_built()).collect()
    }

    /// The scene shown in the small preview of the Screen Saver Settings dialog.
    pub fn preview() -> Kind {
        if Kind::Lissajous.is_built() {
            Kind::Lissajous
        } else {
            Kind::built()[0]
        }
    }

    /// What the scene shows, for the settings message.
    pub fn describe(self) -> &'static str {
        match self {
            Kind::Mandelbrot => "a Mandelbrot zoom",
            Kind::Lorenz => "the Lorenz attractor",
            Kind::Attractors => "Clifford and de Jong attractors",
            Kind::Lissajous => "Lissajous curves",
            Kind::Spirograph => "a spirograph",
            Kind::Fourier => "Fourier epicycles",
            Kind::Life => "Conway's Game of Life",
            Kind::Logo => "the Magpi North logo drawn by epicycles",
        }
    }

    /// Seconds the scene is shown.
    fn duration(self) -> f32 {
        match self {
            Kind::Mandelbrot => 160.0,
            Kind::Lorenz => 140.0,
            Kind::Attractors => 152.0,
            Kind::Lissajous => 112.0,
            Kind::Spirograph => 114.0,
            Kind::Fourier => 144.0,
            Kind::Life => 120.0,
            Kind::Logo => 100.0,
        }
    }
}

trait Scene {
    /// `t` is seconds since the scene started.
    fn update(&mut self, t: f32, dt: f32, f: &mut Frame);
}

fn make(kind: Kind, rng: &mut Rng, f: &mut Frame, variant: Option<usize>) -> Box<dyn Scene> {
    f.clear_hist();
    // Only scenes that are built in reach this point (`Director` uses `Kind::built()`). Some scenes
    // take no random numbers or variant; with only those built in, these would be unused.
    let _ = (&rng, variant);
    match kind {
        #[cfg(feature = "mandelbrot")]
        Kind::Mandelbrot => Box::new(MandelScene::new(rng, variant)),
        #[cfg(feature = "lorenz")]
        Kind::Lorenz => Box::new(LorenzScene::new(rng)),
        #[cfg(feature = "attractors")]
        Kind::Attractors => Box::new(AttractorScene::new(rng, variant)),
        #[cfg(feature = "lissajous")]
        Kind::Lissajous => Box::new(LissajousScene::new(rng, variant)),
        #[cfg(feature = "spirograph")]
        Kind::Spirograph => Box::new(SpiroScene::new(rng, variant)),
        #[cfg(feature = "fourier")]
        Kind::Fourier => Box::new(FourierScene::new(rng, variant)),
        #[cfg(feature = "life")]
        Kind::Life => Box::new(LifeScene::new(rng)),
        #[cfg(feature = "logo")]
        Kind::Logo => Box::new(LogoScene::new()),
        #[allow(unreachable_patterns)]
        _ => unreachable!("{kind:?} is not built in"),
    }
}

const SCENE_FADE: f32 = 3.0;

pub struct Director {
    order: Vec<Kind>,
    idx: usize,
    scene: Box<dyn Scene>,
    t: f32,
    rng: Rng,
    only: Option<Kind>,
    variant: Option<usize>,
}

impl Director {
    /// `only` keeps showing one kind of scene; `variant` picks its first figure (for testing).
    pub fn new(mut rng: Rng, f: &mut Frame, only: Option<Kind>, variant: Option<usize>) -> Self {
        let mut order = Kind::built();
        rng.shuffle(&mut order);
        if let Some(k) = only {
            order = vec![k];
        }
        let scene = make(order[0], &mut rng, f, variant);
        Director {
            order,
            idx: 0,
            scene,
            t: 0.0,
            rng,
            only,
            variant,
        }
    }

    pub fn update(&mut self, dt: f32, f: &mut Frame) {
        let dt = dt.clamp(0.0, 0.1);
        self.t += dt;
        let dur = self.order[self.idx].duration();
        if self.t >= dur {
            self.t = 0.0;
            self.idx += 1;
            if self.idx >= self.order.len() {
                self.idx = 0;
                let last = *self.order.last().unwrap();
                self.rng.shuffle(&mut self.order);
                if self.order.len() > 1 && self.order[0] == last {
                    self.order.swap(0, 1);
                }
            }
            let variant = if self.only.is_some() {
                self.variant
            } else {
                None
            };
            self.scene = make(self.order[self.idx], &mut self.rng, f, variant);
        }
        let dur = self.order[self.idx].duration();
        f.segs.clear();
        f.bg = Background::Black;
        f.fade = 1.0;
        self.scene.update(self.t, dt, f);
        f.fade *= window(self.t, dur, SCENE_FADE);
    }
}

// ---------------------------------------------------------------------------------------------
// Mandelbrot zoom

/// Points to zoom into: centre (re, im) and the height of the view at the end of the zoom.
/// The depth is limited by the GPU's 32-bit floats.
#[cfg(feature = "mandelbrot")]
const MANDEL_TARGETS: [(f64, f64, f64); 10] = [
    (-0.743_643_887, 0.131_825_904, 0.0015), // seahorse valley
    (-0.775_683_77, 0.136_467_37, 0.0015),   // spirals off the period-2 bulb
    (0.001_643_721_971, -0.822_467_633_3, 0.002), // dendrites
    (-0.101_096_36, 0.956_286_51, 0.002),    // a Misiurewicz point in the north
    (-0.745_3, 0.112_7, 0.003),              // double spirals in seahorse valley
    (-0.160_701_35, 1.037_566_5, 0.003),     // the northern tendril
    (0.428_84, -0.231_345, 0.003),           // east of the main cardioid
    (-1.543_689, 0.0, 0.004),                // on the antenna
    (0.360_240_443_4, -0.641_313_061, 0.002), // triple spirals
    (-1.768_778_833, -0.001_738_996, 0.003), // a small copy on the antenna
];

#[cfg(feature = "mandelbrot")]
struct MandelScene {
    legs: Vec<(usize, usize, f32)>, // target, palette, start angle
    leg_len: f32,
    spin: f32,
}

#[cfg(feature = "mandelbrot")]
impl MandelScene {
    fn new(rng: &mut Rng, variant: Option<usize>) -> Self {
        let targets = rng.pick(MANDEL_TARGETS.len(), 2, variant);
        let legs = targets
            .into_iter()
            .map(|t| (t, rng.below(MANDEL_PALETTES.len()), (rng.f32() - 0.5) * 1.2))
            .collect::<Vec<_>>();
        let spin = if rng.f32() < 0.5 { -1.0 } else { 1.0 };
        MandelScene {
            leg_len: Kind::Mandelbrot.duration() / legs.len() as f32,
            legs,
            spin,
        }
    }
}

#[cfg(feature = "mandelbrot")]
impl Scene for MandelScene {
    fn update(&mut self, t: f32, _dt: f32, f: &mut Frame) {
        let leg = ((t / self.leg_len) as usize).min(self.legs.len() - 1);
        let lt = t - leg as f32 * self.leg_len;
        let (target, pal, angle0) = self.legs[leg];
        let (tx, ty, h1) = MANDEL_TARGETS[target];
        let h0 = 3.0f64;
        let u = (lt / self.leg_len).clamp(0.0, 1.0) as f64;
        let h = h0 * (h1 / h0).powf(u);
        // Move the centre from the whole set towards the target. With a factor of exactly `s` the
        // target would keep its place on the screen; the extra power drifts it to the middle.
        let s = (h / h0).powf(1.3);
        let (sx, sy) = (-0.6, 0.0);
        let center = [tx + (sx - tx) * s, ty + (sy - ty) * s];
        let iter = (150.0 + 70.0 * (h0 / h).log2()).min(1400.0) as f32;
        f.set_palette(&MANDEL_PALETTES[pal]);
        f.bg = Background::Mandel(MandelView {
            center,
            scale: h / f.h as f64,
            iter,
            angle: angle0 + self.spin * 0.01 * lt,
            phase: 0.004 * lt,
        });
        f.fade = window(lt, self.leg_len, 2.5);
    }
}

// ---------------------------------------------------------------------------------------------
// Clifford and de Jong attractors as density maps
//
// Both are maps of the plane iterated millions of times; the visits per pixel form the picture.
//   Clifford: x' = sin(a y) + c cos(a x),  y' = sin(b x) + d cos(b y)
//   de Jong:  x' = sin(a y) - cos(b x),    y' = sin(c x) - cos(d y)

#[cfg(feature = "attractors")]
const CLIFFORD: [[f32; 4]; 5] = [
    [-1.4, 1.6, 1.0, 0.7],
    [1.7, 1.7, 0.06, 1.2],
    [1.3, 1.7, 0.5, 1.4],
    [-1.8, -2.0, -0.5, -0.9],
    [1.5, -1.8, 1.6, 0.9],
];

#[cfg(feature = "attractors")]
const DE_JONG: [[f32; 4]; 5] = [
    [1.4, -2.3, 2.4, -2.1],
    [2.01, -2.53, 1.61, -0.33],
    [-2.24, 0.43, -0.65, -2.43],
    [-0.827, -1.637, 1.659, -0.943],
    [1.641, 1.902, 0.316, 1.525],
];

#[cfg(feature = "attractors")]
fn attractor_step(id: usize, x: f32, y: f32) -> (f32, f32) {
    if id < CLIFFORD.len() {
        let [a, b, c, d] = CLIFFORD[id];
        (
            (a * y).sin() + c * (a * x).cos(),
            (b * x).sin() + d * (b * y).cos(),
        )
    } else {
        let [a, b, c, d] = DE_JONG[id - CLIFFORD.len()];
        ((a * y).sin() - (b * x).cos(), (c * x).sin() - (d * y).cos())
    }
}

/// Seconds to build up an attractor; the scene shows each one only a little longer than that.
#[cfg(feature = "attractors")]
const BUILD_SECONDS: f32 = 15.0;

#[cfg(feature = "attractors")]
struct AttractorScene {
    list: Vec<(usize, usize)>, // attractor id, palette
    per: f32,
    cur: Option<usize>,
    x: f32,
    y: f32,
    map: [f32; 3], // offset x, offset y, scale
    done: u64,
    goal: u64,
    per_frame: u64,
    frames: u32,
    hits: u64, // points that landed on the screen
    lit: u64,  // pixels with at least one point
}

#[cfg(feature = "attractors")]
impl AttractorScene {
    fn new(rng: &mut Rng, variant: Option<usize>) -> Self {
        let n = CLIFFORD.len() + DE_JONG.len();
        let ids = rng.pick(n, 7, variant);
        let list = ids
            .into_iter()
            .map(|i| (i, rng.below(DENSITY_PALETTES.len())))
            .collect::<Vec<_>>();
        AttractorScene {
            per: Kind::Attractors.duration() / list.len() as f32,
            list,
            cur: None,
            x: 0.1,
            y: 0.1,
            map: [0.0; 3],
            done: 0,
            goal: 0,
            per_frame: 0,
            frames: 0,
            hits: 0,
            lit: 0,
        }
    }

    fn start(&mut self, i: usize, f: &mut Frame) {
        self.cur = Some(i);
        let id = self.list[i].0;
        f.clear_hist();
        let (mut x, mut y) = (0.1f32, 0.1f32);
        for _ in 0..1000 {
            (x, y) = attractor_step(id, x, y);
        }
        let (mut x0, mut x1, mut y0, mut y1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for _ in 0..200_000 {
            (x, y) = attractor_step(id, x, y);
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
        }
        // Fit the circle around the attractor, so that it stays on the screen while it turns.
        let r = 0.5 * (x1 - x0).hypot(y1 - y0).max(1e-3);
        let k = 0.48 * f.w.min(f.h) / r;
        self.map = [
            0.5 * f.w - k * 0.5 * (x0 + x1),
            0.5 * f.h + k * 0.5 * (y0 + y1),
            k,
        ];
        (self.x, self.y) = (x, y);
        self.done = 0;
        self.goal = (f.w * f.h * 14.0) as u64;
        self.per_frame = self.goal / (BUILD_SECONDS as u64 * 30);
        self.frames = 0;
        self.hits = 0;
        self.lit = 0;
    }
}

#[cfg(feature = "attractors")]
impl Scene for AttractorScene {
    fn update(&mut self, t: f32, _dt: f32, f: &mut Frame) {
        let i = ((t / self.per) as usize).min(self.list.len() - 1);
        if self.cur != Some(i) {
            self.start(i, f);
        }
        let (id, pal) = self.list[i];
        if self.done < self.goal {
            let (w, h) = (f.w as i32, f.h as i32);
            let [ox, oy, k] = self.map;
            let (mut x, mut y) = (self.x, self.y);
            let (mut hits, mut lit) = (self.hits, self.lit);
            for _ in 0..self.per_frame {
                (x, y) = attractor_step(id, x, y);
                let px = (ox + k * x) as i32;
                let py = (oy - k * y) as i32;
                if px >= 0 && py >= 0 && px < w && py < h {
                    let c = &mut f.hist[(py * w + px) as usize];
                    lit += (*c == 0) as u64;
                    *c += 1;
                    hits += 1;
                }
            }
            (self.x, self.y) = (x, y);
            (self.hits, self.lit) = (hits, lit);
            // Full brightness at a few times the average density, so that thin attractors show.
            f.hist_ref = 3.0 * hits as f32 / lit.max(1) as f32;
            self.done += self.per_frame;
            self.frames += 1;
            if self.frames % 2 == 0 || self.done >= self.goal {
                f.hist_dirty = true;
            }
        }
        f.set_palette(&DENSITY_PALETTES[pal]);
        f.density_gamma = 1.0;
        let lt = t - i as f32 * self.per;
        // The finished picture turns slowly while its colours drift round the colour wheel.
        let spin = if i % 2 == 0 { 1.0 } else { -1.0 };
        f.bg = Background::Density {
            angle: spin * 0.03 * lt,
            hue: 0.12 * lt,
        };
        f.fade = window(lt, self.per, 2.5);
    }
}

// ---------------------------------------------------------------------------------------------
// Lorenz attractor: three trajectories that start almost together and drift apart
//
//   dx/dt = sigma (y - x),  dy/dt = x (rho - z) - y,  dz/dt = x y - beta z
// with the classic sigma = 10, rho = 28, beta = 8/3, integrated with fourth-order Runge-Kutta.
// Nearby starts separate exponentially: the system is chaotic.

#[cfg(feature = "lorenz")]
struct LorenzScene {
    pts: [[f64; 3]; 3],
    trails: [VecDeque<[f32; 3]>; 3],
    acc: f32,
    angle0: f32,
    colours: [[f32; 3]; 3],
}

#[cfg(feature = "lorenz")]
const LORENZ_DT: f64 = 0.0035;
#[cfg(feature = "lorenz")]
const LORENZ_SPEED: f32 = 0.3; // model time per second
#[cfg(feature = "lorenz")]
const LORENZ_TRAIL: usize = 4500;

#[cfg(feature = "lorenz")]
fn lorenz(p: [f64; 3]) -> [f64; 3] {
    let (s, r, b) = (10.0, 28.0, 8.0 / 3.0);
    [
        s * (p[1] - p[0]),
        p[0] * (r - p[2]) - p[1],
        p[0] * p[1] - b * p[2],
    ]
}

#[cfg(feature = "lorenz")]
fn rk4(p: [f64; 3], h: f64) -> [f64; 3] {
    let add =
        |a: [f64; 3], b: [f64; 3], k: f64| [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
    let k1 = lorenz(p);
    let k2 = lorenz(add(p, k1, h / 2.0));
    let k3 = lorenz(add(p, k2, h / 2.0));
    let k4 = lorenz(add(p, k3, h));
    [
        p[0] + h / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
        p[1] + h / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
        p[2] + h / 6.0 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]),
    ]
}

#[cfg(feature = "lorenz")]
impl LorenzScene {
    fn new(rng: &mut Rng) -> Self {
        let mut p = [0.1 + rng.f32() as f64, 0.0, 0.0];
        for _ in 0..3000 {
            p = rk4(p, LORENZ_DT);
        }
        let pts = [p, [p[0] + 1e-4, p[1], p[2]], [p[0], p[1] + 1e-4, p[2]]];
        let colours = [
            srgb([0.30, 0.80, 0.95]),
            srgb([1.00, 0.62, 0.25]),
            srgb([0.72, 0.45, 1.00]),
        ];
        LorenzScene {
            pts,
            trails: Default::default(),
            acc: 0.0,
            angle0: rng.f32() * TAU,
            colours,
        }
    }
}

#[cfg(feature = "lorenz")]
impl Scene for LorenzScene {
    fn update(&mut self, t: f32, dt: f32, f: &mut Frame) {
        self.acc += dt * LORENZ_SPEED;
        while self.acc >= LORENZ_DT as f32 {
            self.acc -= LORENZ_DT as f32;
            for (p, trail) in self.pts.iter_mut().zip(self.trails.iter_mut()) {
                *p = rk4(*p, LORENZ_DT);
                trail.push_back([p[0] as f32, p[1] as f32, p[2] as f32]);
                if trail.len() > LORENZ_TRAIL {
                    trail.pop_front();
                }
            }
        }
        let u = f.unit();
        let (sa, ca) = (self.angle0 + 0.07 * t).sin_cos();
        let (st, ct) = 0.3f32.sin_cos();
        let k = f.h / 58.0;
        let (cx, cy) = (0.5 * f.w, 0.5 * f.h);
        let project = |p: [f32; 3]| -> [f32; 2] {
            let (x, y, z) = (p[0], p[1], p[2] - 25.0);
            let xr = x * ca - y * sa;
            let yr = x * sa + y * ca;
            let up = z * ct - yr * st;
            let depth = yr * ct + z * st;
            let persp = 90.0 / (90.0 + depth);
            [cx + xr * k * persp, cy - up * k * persp]
        };
        for (trail, col) in self.trails.iter().zip(self.colours) {
            let n = trail.len();
            if n < 2 {
                continue;
            }
            let mut prev = project(trail[0]);
            for i in 1..n {
                let p = project(trail[i]);
                let age = i as f32 / LORENZ_TRAIL as f32;
                f.line(prev, p, col, 0.04 + 0.7 * age.powf(1.6), 1.5 * u, 0.25);
                prev = p;
            }
            f.dot(prev, col, 1.2, 4.0 * u);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Lissajous curves, drawn by a moving pen while their phase slowly turns
//
//   x = sin(a t + phase),  y = sin(b t)
// with a small whole-number ratio a : b, which closes the curve.

#[cfg(feature = "lissajous")]
const RATIOS: [(f32, f32); 8] = [
    (3.0, 2.0),
    (5.0, 4.0),
    (4.0, 3.0),
    (5.0, 6.0),
    (3.0, 4.0),
    (7.0, 6.0),
    (2.0, 3.0),
    (7.0, 4.0),
];

#[cfg(feature = "lissajous")]
struct LissajousScene {
    legs: Vec<(usize, usize, f32)>, // ratio, colours, start phase
    per: f32,
}

#[cfg(feature = "lissajous")]
impl LissajousScene {
    fn new(rng: &mut Rng, variant: Option<usize>) -> Self {
        let legs = rng
            .pick(RATIOS.len(), 4, variant)
            .into_iter()
            .map(|r| (r, rng.below(LINE_COLOURS.len()), rng.f32() * TAU))
            .collect::<Vec<_>>();
        LissajousScene {
            per: Kind::Lissajous.duration() / legs.len() as f32,
            legs,
        }
    }
}

#[cfg(feature = "lissajous")]
impl Scene for LissajousScene {
    fn update(&mut self, t: f32, _dt: f32, f: &mut Frame) {
        let leg = ((t / self.per) as usize).min(self.legs.len() - 1);
        let lt = t - leg as f32 * self.per;
        let (ri, ci, phase0) = self.legs[leg];
        let (a, b) = RATIOS[ri];
        let (old, new) = LINE_COLOURS[ci];
        let (old, new) = (srgb(old), srgb(new));
        let delta = phase0 + 0.16 * lt;
        let head = TAU / 15.0 * lt; // one loop in 15 s
        let len = head.min(TAU * 0.999);
        let n = ((len / TAU) * 1400.0).max(2.0) as usize;
        let r = 0.40 * f.h;
        let (cx, cy) = (0.5 * f.w, 0.5 * f.h);
        let u = f.unit();
        let at = |tau: f32| [cx + r * (a * tau + delta).sin(), cy - r * (b * tau).sin()];
        let mut prev = at(head - len);
        for i in 1..=n {
            let s = i as f32 / n as f32;
            let p = at(head - len + len * s);
            let age = s * len / TAU; // 1 at the pen, 0 a full loop behind it
            f.line(
                prev,
                p,
                mix3(old, new, age),
                0.08 + 0.85 * age * age,
                1.6 * u,
                0.3,
            );
            prev = p;
        }
        f.dot(prev, new, 1.3, 4.5 * u);
        f.fade = window(lt, self.per, 2.5);
    }
}

// ---------------------------------------------------------------------------------------------
// Spirograph: hypotrochoids drawn by a circle rolling inside another
//
// A circle of radius r rolls inside one of radius R; a pen at distance d from its centre draws
//   x = (R - r) cos t + d cos((R - r) t / r),  y = (R - r) sin t - d sin((R - r) t / r)

#[cfg(feature = "spirograph")]
const SPIROS: [(i32, i32, f32); 8] = [
    (7, 3, 2.2),
    (9, 4, 3.0),
    (11, 6, 4.8),
    (10, 7, 6.3),
    (13, 8, 6.0),
    (8, 3, 4.5),
    (12, 5, 5.5),
    (15, 4, 3.2),
];

#[cfg(feature = "spirograph")]
fn gcd(a: i32, b: i32) -> i32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

#[cfg(feature = "spirograph")]
struct SpiroScene {
    legs: Vec<(usize, usize, f32)>, // spiro, colours, rotation
    per: f32,
}

#[cfg(feature = "spirograph")]
const SPIRO_DRAW: f32 = 30.0;

#[cfg(feature = "spirograph")]
impl SpiroScene {
    fn new(rng: &mut Rng, variant: Option<usize>) -> Self {
        let legs = rng
            .pick(SPIROS.len(), 3, variant)
            .into_iter()
            .map(|s| (s, rng.below(LINE_COLOURS.len()), rng.f32() * TAU))
            .collect::<Vec<_>>();
        SpiroScene {
            per: Kind::Spirograph.duration() / legs.len() as f32,
            legs,
        }
    }
}

#[cfg(feature = "spirograph")]
impl Scene for SpiroScene {
    fn update(&mut self, t: f32, _dt: f32, f: &mut Frame) {
        let leg = ((t / self.per) as usize).min(self.legs.len() - 1);
        let lt = t - leg as f32 * self.per;
        let (si, ci, rot) = self.legs[leg];
        let (big, small, d) = SPIROS[si];
        let (rb, rs) = (big as f32, small as f32);
        let turns = (small / gcd(big, small)) as f32;
        let total = TAU * turns;
        let k = 0.42 * f.h / (rb - rs + d);
        let (cx, cy) = (0.5 * f.w, 0.5 * f.h);
        let u = f.unit();
        let (sr, cr) = rot.sin_cos();
        let place = |x: f32, y: f32| [cx + k * (x * cr - y * sr), cy - k * (x * sr + y * cr)];
        let pen = |th: f32| {
            let q = (rb - rs) / rs * th;
            place(
                (rb - rs) * th.cos() + d * q.cos(),
                (rb - rs) * th.sin() - d * q.sin(),
            )
        };
        let (c1, c2) = LINE_COLOURS[ci];
        let (c1, c2) = (srgb(c1), srgb(c2));

        let progress = smooth(lt / SPIRO_DRAW * 0.98 + 0.01).min(1.0);
        let steps = (900.0 * turns) as usize;
        let shown = (progress * steps as f32) as usize;
        let mut prev = pen(0.0);
        for i in 1..=shown {
            let th = total * i as f32 / steps as f32;
            let p = pen(th);
            let tint = 0.5 - 0.5 * (TAU * 2.0 * i as f32 / steps as f32).cos();
            f.line(prev, p, mix3(c1, c2, tint), 0.7, 1.4 * u, 0.25);
            prev = p;
        }

        // The circles, faint, while the pen is drawing.
        let gear = 1.0 - smooth((lt - SPIRO_DRAW) / 2.0);
        if gear > 0.0 {
            let th = total * progress;
            let grey = srgb([0.55, 0.62, 0.75]);
            f.circle(place(0.0, 0.0), k * rb, grey, 0.22 * gear, 1.2 * u);
            let centre = place((rb - rs) * th.cos(), (rb - rs) * th.sin());
            f.circle(centre, k * rs, grey, 0.35 * gear, 1.2 * u);
            let tip = pen(th);
            f.line(centre, tip, grey, 0.5 * gear, 1.2 * u, 0.0);
            f.dot(tip, c2, 1.2 * gear, 4.5 * u);
        }
        f.fade = window(lt, self.per, 2.5);
    }
}

// ---------------------------------------------------------------------------------------------
// Fourier epicycles: a chain of rotating circles whose tip draws a figure
//
// A closed outline, read as complex numbers z_j at N even steps, is its discrete Fourier series
//   z(u) = sum_k c_k e^(i 2 pi k u),  c_k = (1/N) sum_j z_j e^(-i 2 pi k j / N).
// Each term is a circle of radius |c_k| turning k times per round; chained tip to tail, largest
// first, their end point traces the outline. Keeping only the largest terms smooths it.

/// Closed outlines, x and y in about -1..1 with y up.
#[cfg(feature = "fourier")]
fn figure(i: usize) -> Vec<[f32; 2]> {
    match i {
        // heart
        0 => (0..400)
            .map(|k| {
                let t = TAU * k as f32 / 400.0;
                let x = 16.0 * t.sin().powi(3);
                let y = 13.0 * t.cos()
                    - 5.0 * (2.0 * t).cos()
                    - 2.0 * (3.0 * t).cos()
                    - (4.0 * t).cos();
                [x / 16.0, y / 16.0]
            })
            .collect(),
        // five-pointed star
        1 => (0..10)
            .map(|k| {
                let r = if k % 2 == 0 { 1.0 } else { 0.42 };
                let a = PI / 2.0 + TAU * k as f32 / 10.0;
                [r * a.cos(), r * a.sin()]
            })
            .collect(),
        // the letter pi
        2 => vec![
            [-0.95, 0.55],
            [-0.85, 0.68],
            [-0.7, 0.75],
            [1.0, 0.75],
            [1.0, 0.5],
            [0.55, 0.5],
            [0.55, -0.55],
            [0.6, -0.68],
            [0.7, -0.72],
            [0.8, -0.68],
            [0.86, -0.58],
            [0.95, -0.62],
            [0.9, -0.8],
            [0.78, -0.92],
            [0.6, -0.95],
            [0.45, -0.88],
            [0.36, -0.72],
            [0.32, -0.5],
            [0.32, 0.5],
            [-0.22, 0.5],
            [-0.28, 0.0],
            [-0.38, -0.45],
            [-0.52, -0.8],
            [-0.66, -0.95],
            [-0.8, -0.93],
            [-0.86, -0.82],
            [-0.8, -0.7],
            [-0.68, -0.55],
            [-0.6, -0.3],
            [-0.52, 0.1],
            [-0.47, 0.5],
            [-0.7, 0.5],
            [-0.82, 0.47],
            [-0.9, 0.5],
        ],
        // a Dala horse
        _ => vec![
            [-0.8, -1.0],
            [-0.42, -1.0],
            [-0.38, -0.75],
            [-0.25, -0.62],
            [-0.05, -0.6],
            [0.12, -0.65],
            [0.22, -0.8],
            [0.25, -1.0],
            [0.62, -1.0],
            [0.6, -0.35],
            [0.72, -0.15],
            [0.78, 0.1],
            [0.72, 0.35],
            [0.92, 0.42],
            [1.08, 0.48],
            [1.12, 0.62],
            [1.08, 0.75],
            [0.9, 0.88],
            [0.72, 0.98],
            [0.66, 1.12],
            [0.58, 0.95],
            [0.45, 0.78],
            [0.32, 0.5],
            [0.18, 0.3],
            [-0.1, 0.25],
            [-0.45, 0.25],
            [-0.68, 0.22],
            [-0.8, 0.3],
            [-0.95, 0.2],
            [-0.88, 0.08],
            [-0.8, -0.1],
        ],
    }
}
#[cfg(feature = "fourier")]
const FIGURES: usize = 4;

/// Points spaced evenly along a closed polyline.
#[cfg(any(feature = "fourier", feature = "logo"))]
fn resample(pts: &[[f32; 2]], n: usize) -> Vec<[f32; 2]> {
    let m = pts.len();
    let seg = |i: usize| {
        let (a, b) = (pts[i], pts[(i + 1) % m]);
        ((b[0] - a[0]).hypot(b[1] - a[1]), a, b)
    };
    let total: f32 = (0..m).map(|i| seg(i).0).sum();
    let mut out = Vec::with_capacity(n);
    let (mut i, mut walked) = (0, 0.0);
    for k in 0..n {
        let want = total * k as f32 / n as f32;
        while walked + seg(i).0 < want && i < m - 1 {
            walked += seg(i).0;
            i += 1;
        }
        let (l, a, b) = seg(i);
        let s = if l > 0.0 {
            ((want - walked) / l).clamp(0.0, 1.0)
        } else {
            0.0
        };
        out.push([a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s]);
    }
    out
}

#[cfg(any(feature = "fourier", feature = "logo"))]
struct Epicycles {
    terms: Vec<(f32, f32, f32)>, // frequency, radius, phase; largest first
    table: Vec<[f32; 2]>,        // the drawn figure, sampled over one turn
}

#[cfg(feature = "fourier")]
const EPICYCLES: usize = 80;
#[cfg(any(feature = "fourier", feature = "logo"))]
const FOURIER_SAMPLES: usize = 1024;
#[cfg(any(feature = "fourier", feature = "logo"))]
const FOURIER_TABLE: usize = 2048;

#[cfg(any(feature = "fourier", feature = "logo"))]
impl Epicycles {
    /// One of the built-in figures, centred and scaled to fit -1..1.
    #[cfg(feature = "fourier")]
    fn new(fig: usize) -> Self {
        let pts = resample(&figure(fig), FOURIER_SAMPLES);
        let (mut x0, mut x1, mut y0, mut y1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for p in &pts {
            x0 = x0.min(p[0]);
            x1 = x1.max(p[0]);
            y0 = y0.min(p[1]);
            y1 = y1.max(p[1]);
        }
        let s = 2.0 / (x1 - x0).max(y1 - y0);
        let (mx, my) = (0.5 * (x0 + x1), 0.5 * (y0 + y1));
        let pts: Vec<[f32; 2]> = pts
            .iter()
            .map(|p| [(p[0] - mx) * s, (p[1] - my) * s])
            .collect();
        Self::from_points(&pts, EPICYCLES)
    }

    /// The `count` largest terms of the discrete Fourier transform of a closed outline, given as
    /// points evenly spaced along it; the chain draws the outline in the points' own coordinates.
    fn from_points(pts: &[[f32; 2]], count: usize) -> Self {
        let n = pts.len();
        let mut terms = Vec::with_capacity(n);
        for kk in 0..n as i32 {
            let k = if kk <= n as i32 / 2 {
                kk
            } else {
                kk - n as i32
            };
            // Sum of p_j * e^(-i 2 pi k j / n), the exponential kept up by repeated rotation.
            let (ws, wc) = (-std::f64::consts::TAU * k as f64 / n as f64).sin_cos();
            let (mut zr, mut zi) = (1.0f64, 0.0f64);
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for p in pts {
                let (x, y) = (p[0] as f64, p[1] as f64);
                re += x * zr - y * zi;
                im += x * zi + y * zr;
                (zr, zi) = (zr * wc - zi * ws, zr * ws + zi * wc);
            }
            re /= n as f64;
            im /= n as f64;
            terms.push((k as f32, re.hypot(im) as f32, im.atan2(re) as f32));
        }
        // The constant term (k = 0) stays first: it is the centre the chain hangs from.
        terms[1..].sort_by(|a, b| b.1.total_cmp(&a.1));
        terms.truncate(count);
        let table = (0..FOURIER_TABLE)
            .map(|i| {
                let u = i as f32 / FOURIER_TABLE as f32;
                let mut p = [0.0f32; 2];
                for &(k, r, ph) in &terms {
                    let a = TAU * k * u + ph;
                    p[0] += r * a.cos();
                    p[1] += r * a.sin();
                }
                p
            })
            .collect();
        Epicycles { terms, table }
    }

    fn sample(&self, u: f32) -> [f32; 2] {
        let x = u.rem_euclid(1.0) * FOURIER_TABLE as f32;
        let i = x as usize % FOURIER_TABLE;
        let j = (i + 1) % FOURIER_TABLE;
        let s = x.fract();
        let (a, b) = (self.table[i], self.table[j]);
        [a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s]
    }
}

#[cfg(feature = "fourier")]
struct FourierScene {
    legs: Vec<(Epicycles, usize)>,
    per: f32,
}

#[cfg(feature = "fourier")]
const FOURIER_TURN: f32 = 22.0; // seconds per turn

#[cfg(feature = "fourier")]
impl FourierScene {
    fn new(rng: &mut Rng, variant: Option<usize>) -> Self {
        let legs = rng
            .pick(FIGURES, 3, variant)
            .into_iter()
            .map(|i| (Epicycles::new(i), rng.below(LINE_COLOURS.len())))
            .collect::<Vec<_>>();
        FourierScene {
            per: Kind::Fourier.duration() / legs.len() as f32,
            legs,
        }
    }
}

#[cfg(feature = "fourier")]
impl Scene for FourierScene {
    fn update(&mut self, t: f32, _dt: f32, f: &mut Frame) {
        let leg = ((t / self.per) as usize).min(self.legs.len() - 1);
        let lt = t - leg as f32 * self.per;
        let (epi, ci) = &self.legs[leg];
        let (c1, c2) = LINE_COLOURS[*ci];
        let (c1, c2) = (srgb(c1), srgb(c2));
        let u = f.unit();
        let scale = 0.40 * f.h;
        let (cx, cy) = (0.5 * f.w, 0.5 * f.h);
        let place = |p: [f32; 2]| [cx + scale * p[0], cy - scale * p[1]];
        let head = lt / FOURIER_TURN;

        // The figure drawn so far: at most one full turn behind the pen.
        let len = head.min(0.999);
        let n = (len * 1200.0).max(2.0) as usize;
        let mut prev = place(epi.sample(head - len));
        for i in 1..=n {
            let s = i as f32 / n as f32;
            let p = place(epi.sample(head - len + len * s));
            let age = s * len;
            f.line(
                prev,
                p,
                mix3(c1, c2, age),
                0.25 + 0.7 * age * age,
                1.8 * u,
                0.35,
            );
            prev = p;
        }

        // The chain of circles.
        let circle_col = srgb([0.40, 0.52, 0.75]);
        let arm_col = srgb([0.75, 0.80, 0.90]);
        let mut p = [0.0f32; 2];
        for (idx, &(k, r, ph)) in epi.terms.iter().enumerate() {
            let a = TAU * k * head + ph;
            let q = [p[0] + r * a.cos(), p[1] + r * a.sin()];
            if idx > 0 {
                let rp = r * scale;
                if rp > 1.5 {
                    f.circle(place(p), rp, circle_col, 0.16, 1.0 * u);
                }
                if rp > 0.3 {
                    f.line(place(p), place(q), arm_col, 0.45, 1.0 * u, 0.0);
                }
            }
            p = q;
        }
        f.dot(place(p), c2, 1.3, 4.5 * u);
        f.fade = window(lt, self.per, 2.5);
    }
}

// ---------------------------------------------------------------------------------------------
// The Magpi North logo, drawn outline by outline with Fourier epicycles

#[cfg(feature = "logo")]
mod logo {
    include!(concat!(env!("OUT_DIR"), "/logo.rs"));
}

/// One outline of the logo with the epicycles that draw it.
#[cfg(feature = "logo")]
struct LogoPart {
    epi: Epicycles,
    colour: [f32; 3],
    start: f32,     // seconds into the scene when its chain starts
    len: f32,       // seconds the chain takes to go round once
    perimeter: f32, // length of the outline, SVG units
}

#[cfg(feature = "logo")]
struct LogoScene {
    parts: Vec<LogoPart>,
    centre: [f32; 2], // middle of the logo, SVG units
    size: [f32; 2],   // width and height of the logo, SVG units
}

#[cfg(feature = "logo")]
const LOGO_LEAD: f32 = 2.5; // seconds before the first chain starts
#[cfg(feature = "logo")]
const LOGO_DRAW: f32 = 72.0; // seconds to draw all outlines
#[cfg(feature = "logo")]
const LOGO_TERMS: usize = 120;

#[cfg(feature = "logo")]
impl LogoScene {
    fn new() -> Self {
        let outlines: Vec<([f32; 3], Vec<[f32; 2]>)> = logo::LOGO
            .iter()
            .map(|(c, pts)| {
                let c = srgb(c.map(|v| v as f32 / 255.0));
                (c, resample(pts, FOURIER_SAMPLES))
            })
            .collect();
        let (mut x0, mut x1, mut y0, mut y1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for p in outlines.iter().flat_map(|o| &o.1) {
            x0 = x0.min(p[0]);
            x1 = x1.max(p[0]);
            y0 = y0.min(p[1]);
            y1 = y1.max(p[1]);
        }
        // Time for each outline grows with its length, but less than in proportion, so that
        // small letters are not rushed.
        let perimeter = |pts: &[[f32; 2]]| -> f32 {
            (0..pts.len())
                .map(|i| {
                    let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
                    (b[0] - a[0]).hypot(b[1] - a[1])
                })
                .sum()
        };
        let lengths: Vec<f32> = outlines.iter().map(|o| perimeter(&o.1)).collect();
        let total: f32 = lengths.iter().map(|l| l.powf(0.6)).sum();
        let mut start = LOGO_LEAD;
        let parts = outlines
            .into_iter()
            .zip(lengths)
            .map(|((colour, pts), perimeter)| {
                let wgt = perimeter.powf(0.6);
                let len = LOGO_DRAW * wgt / total;
                let part = LogoPart {
                    epi: Epicycles::from_points(&pts, LOGO_TERMS),
                    colour,
                    start,
                    len,
                    perimeter,
                };
                start += len;
                part
            })
            .collect();
        LogoScene {
            parts,
            centre: [0.5 * (x0 + x1), 0.5 * (y0 + y1)],
            size: [x1 - x0, y1 - y0],
        }
    }
}

#[cfg(feature = "logo")]
impl Scene for LogoScene {
    fn update(&mut self, t: f32, _dt: f32, f: &mut Frame) {
        let [bw, bh] = self.size;
        // Pixels per SVG unit.
        let s = (0.84 * f.w / bw).min(0.5 * f.h / bh);
        let u = f.unit();
        let [mx, my] = self.centre;
        let (cx, cy) = (0.5 * f.w, 0.5 * f.h);
        let place = |p: [f32; 2]| [cx + s * (p[0] - mx), cy + s * (p[1] - my)];
        let circle_col = srgb([0.40, 0.52, 0.75]);
        let arm_col = srgb([0.75, 0.80, 0.90]);
        let all_done = self.parts.last().map_or(0.0, |p| p.start + p.len);
        // Once the whole logo is there it breathes slowly.
        let breath = if t > all_done {
            0.08 * (1.0 - (0.6 * (t - all_done)).cos())
        } else {
            0.0
        };

        for part in &self.parts {
            if t < part.start {
                break;
            }
            let head = ((t - part.start) / part.len).min(1.0);
            // Pieces of about 4 px: much shorter ones make the glow ragged.
            let n = (head * part.perimeter * s / 4.0).clamp(2.0, 2000.0) as usize;
            let mut prev = place(part.epi.sample(0.0));
            for i in 1..=n {
                let v = head * i as f32 / n as f32;
                let p = place(part.epi.sample(v.min(0.9999)));
                // While a chain draws, its newest stretch is brightest.
                let fresh = if head < 1.0 {
                    (1.0 - (head - v) * 3.0).max(0.0)
                } else {
                    0.0
                };
                f.line(
                    prev,
                    p,
                    part.colour,
                    0.75 + 0.35 * fresh + breath,
                    2.0 * u,
                    0.2,
                );
                prev = p;
            }
            if head < 1.0 {
                let mut p = [0.0f32; 2];
                for (idx, &(k, r, ph)) in part.epi.terms.iter().enumerate() {
                    let a = TAU * k * head + ph;
                    let q = [p[0] + r * a.cos(), p[1] + r * a.sin()];
                    if idx > 0 {
                        let rp = r * s;
                        if rp > 1.5 {
                            f.circle(place(p), rp, circle_col, 0.16, 1.0 * u);
                        }
                        if rp > 0.3 {
                            f.line(place(p), place(q), arm_col, 0.45, 1.0 * u, 0.0);
                        }
                    }
                    p = q;
                }
                f.dot(place(p), part.colour, 1.3, 4.5 * u);
            }
        }
        f.fade = window(t, Kind::Logo.duration(), 2.5);
    }
}

// ---------------------------------------------------------------------------------------------
// Conway's Game of Life: glowing cells that are born quickly and fade slowly when they die
//
// A dead cell with exactly three live neighbours is born; a live cell with two or three survives;
// every other cell is dead in the next generation. The grid wraps round at the edges (a torus).

#[cfg(feature = "life")]
struct LifeScene {
    cols: usize,
    rows: usize,
    cells: Vec<bool>,
    next: Vec<bool>,
    glow: Vec<f32>, // shown brightness, follows the cells smoothly
    age: Vec<u16>,  // generations a cell has been alive
    clock: f32,
    history: VecDeque<u64>,
    run_t: f32,
    ending: Option<f32>, // time left before a new pattern
    colours: (usize, usize),
    rng: Rng,
}

#[cfg(feature = "life")]
const LIFE_RATE: f32 = 4.0; // generations per second
#[cfg(feature = "life")]
const LIFE_MAX_RUN: f32 = 70.0;
#[cfg(feature = "life")]
const LIFE_END: f32 = 3.0;

#[cfg(feature = "life")]
impl LifeScene {
    fn new(rng: &mut Rng) -> Self {
        let rng = Rng::new(rng.next_u64());
        LifeScene {
            cols: 0,
            rows: 0,
            cells: Vec::new(),
            next: Vec::new(),
            glow: Vec::new(),
            age: Vec::new(),
            clock: 0.0,
            history: VecDeque::new(),
            run_t: 0.0,
            ending: None,
            colours: (0, 0),
            rng,
        }
    }

    fn seed(&mut self, f: &Frame) {
        let cell = (f.h / 90.0).max(1.0);
        self.cols = ((f.w / cell) as usize).max(8);
        self.rows = ((f.h / cell) as usize).max(8);
        let n = self.cols * self.rows;
        let density = 0.22 + 0.12 * self.rng.f32();
        self.cells = (0..n).map(|_| self.rng.f32() < density).collect();
        self.next = vec![false; n];
        self.glow = vec![0.0; n];
        self.age = vec![0; n];
        self.history.clear();
        self.run_t = 0.0;
        self.ending = None;
        self.clock = 0.0;
        self.colours = (
            self.rng.below(LINE_COLOURS.len()),
            self.rng.below(LINE_COLOURS.len()),
        );
    }

    fn step(&mut self) {
        let (c, r) = (self.cols, self.rows);
        for y in 0..r {
            for x in 0..c {
                let mut n = 0;
                for dy in [r - 1, 0, 1] {
                    for dx in [c - 1, 0, 1] {
                        if (dx != 0 || dy != 0) && self.cells[((y + dy) % r) * c + (x + dx) % c] {
                            n += 1;
                        }
                    }
                }
                let i = y * c + x;
                let alive = n == 3 || (n == 2 && self.cells[i]);
                self.next[i] = alive;
                self.age[i] = if alive {
                    self.age[i].saturating_add(1)
                } else {
                    0
                };
            }
        }
        std::mem::swap(&mut self.cells, &mut self.next);
        // A pattern that repeats within the last few dozen generations has settled down.
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for (i, &a) in self.cells.iter().enumerate() {
            if a {
                hash = (hash ^ i as u64).wrapping_mul(0x100_0000_01b3);
            }
        }
        if self.history.contains(&hash) && self.ending.is_none() {
            self.ending = Some(LIFE_END + 4.0);
        }
        self.history.push_back(hash);
        if self.history.len() > 40 {
            self.history.pop_front();
        }
    }
}

#[cfg(feature = "life")]
impl Scene for LifeScene {
    fn update(&mut self, _t: f32, dt: f32, f: &mut Frame) {
        if self.cells.is_empty() {
            self.seed(f);
        }
        self.run_t += dt;
        if self.run_t > LIFE_MAX_RUN && self.ending.is_none() {
            self.ending = Some(LIFE_END);
        }
        if let Some(left) = self.ending.as_mut() {
            *left -= dt;
            if *left <= 0.0 {
                self.seed(f);
            }
        }
        self.clock += dt * LIFE_RATE;
        while self.clock >= 1.0 {
            self.clock -= 1.0;
            self.step();
        }

        let rise = 1.0 - (-dt * 10.0).exp();
        let fall = (-dt * 2.2).exp();
        let cell = (f.w / self.cols as f32).min(f.h / self.rows as f32);
        let (ox, oy) = (
            0.5 * (f.w - cell * self.cols as f32),
            0.5 * (f.h - cell * self.rows as f32),
        );
        let (young, _) = LINE_COLOURS[self.colours.0];
        let (old, _) = LINE_COLOURS[self.colours.1];
        let young = srgb(mix3(young, [1.0, 1.0, 1.0], 0.6));
        let old = srgb(old);
        for i in 0..self.cells.len() {
            let g = &mut self.glow[i];
            if self.cells[i] {
                *g += (1.0 - *g) * rise;
            } else {
                *g *= fall;
            }
            if *g < 0.02 {
                continue;
            }
            let (x, y) = (i % self.cols, i / self.cols);
            let p = [ox + (x as f32 + 0.5) * cell, oy + (y as f32 + 0.5) * cell];
            let maturity = (self.age[i] as f32 / 12.0).min(1.0);
            let col = if self.cells[i] {
                mix3(young, old, maturity)
            } else {
                old
            };
            f.segs.push(Seg {
                a: p,
                b: p,
                color: [col[0], col[1], col[2], 0.7 * *g],
                wg: [0.78 * cell, 0.0],
            });
        }
        let start = smooth(self.run_t / 2.0);
        let end = self.ending.map_or(1.0, |left| smooth(left / LIFE_END));
        f.fade = start * end;
    }
}
