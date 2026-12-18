// All shaders for the screensaver.
//
// Pass 1 (into an Rgba16Float "hdr" texture): one background (Mandelbrot or density map), then
// line segments drawn additively on top.
// Pass 2 (into the window): tone mapping, global fade, sRGB encoding and dithering.

struct Globals {
    screen: vec2<f32>,      // target size in pixels
    time: f32,              // seconds since start, used for dither noise
    fade: f32,              // 0 = black, 1 = full brightness
    m_center: vec2<f32>,    // Mandelbrot: centre of the view in the complex plane
    m_scale: f32,           // Mandelbrot: complex units per pixel
    m_iter: f32,            // Mandelbrot: maximum iterations
    m_rot: vec2<f32>,       // Mandelbrot: (cos, sin) of the view rotation
    m_phase: f32,           // Mandelbrot: colour phase
    d_logmax: f32,          // density: ln(1 + highest count)
    manual_srgb: f32,       // 1 when the window format is not an sRGB format
    d_gamma: f32,           // density: exponent applied to the normalised log density
    _pad: vec2<f32>,
    pal: array<vec4<f32>, 4>, // four colours (linear RGB) used by Mandelbrot and density
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var hist: texture_2d<u32>;
@group(1) @binding(0) var hdr: texture_2d<f32>;

// A triangle that covers the whole target.
@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
}

// Cyclic gradient through the four palette colours.
fn ramp_cyclic(t: f32) -> vec3<f32> {
    let x = fract(t) * 4.0;
    let i = u32(floor(x));
    let f = smoothstep(0.0, 1.0, fract(x));
    let a = g.pal[i % 4u].rgb;
    let b = g.pal[(i + 1u) % 4u].rgb;
    return mix(a, b, f);
}

// Gradient from black through the four palette colours, t in [0, 1].
fn ramp_linear(t: f32) -> vec3<f32> {
    let x = clamp(t, 0.0, 1.0) * 4.0;
    if (x < 1.0) {
        return mix(vec3<f32>(0.0), g.pal[0].rgb, x);
    }
    let i = min(u32(floor(x)) - 1u, 2u);
    let f = clamp(x - f32(i + 1u), 0.0, 1.0);
    return mix(g.pal[i].rgb, g.pal[i + 1u].rgb, f);
}

// ---------------------------------------------------------------------------------------------
// Mandelbrot set: smooth iteration count for the hue, distance estimate for the brightness, so
// the boundary glows and the plane far from the set stays dark.

@fragment
fn fs_mandel(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    let d = (p.xy - 0.5 * g.screen) * g.m_scale;
    let dd = vec2<f32>(d.x, -d.y);
    let r = vec2<f32>(dd.x * g.m_rot.x - dd.y * g.m_rot.y, dd.x * g.m_rot.y + dd.y * g.m_rot.x);
    let c = g.m_center + r;

    // Skip the main cardioid and the period-2 bulb: they are inside the set.
    let xq = c.x - 0.25;
    let q = xq * xq + c.y * c.y;
    if (q * (q + xq) <= 0.25 * c.y * c.y || (c.x + 1.0) * (c.x + 1.0) + c.y * c.y <= 0.0625) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    var z = vec2<f32>(0.0);
    var dz = vec2<f32>(0.0);
    var dz_log = 0.0; // natural log of the factor dz has been scaled down by
    var n = 0.0;
    var r2 = 0.0;
    loop {
        if (n >= g.m_iter) { break; }
        dz = 2.0 * vec2<f32>(z.x * dz.x - z.y * dz.y, z.x * dz.y + z.y * dz.x) + vec2<f32>(exp(-dz_log), 0.0);
        z = vec2<f32>(z.x * z.x - z.y * z.y, 2.0 * z.x * z.y) + c;
        r2 = dot(z, z);
        if (r2 > 65536.0) { break; }
        if (dot(dz, dz) > 1e20) {
            dz = dz * 1e-10;
            dz_log = dz_log + 23.02585;
        }
        n = n + 1.0;
    }
    if (n >= g.m_iter) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let lr = 0.5 * log(r2);
    let mu = n + 1.0 - log2(max(lr, 1e-6));
    let de = sqrt(r2) * lr / max(length(dz), 1e-30) * exp(-dz_log);
    let px = de / g.m_scale; // distance to the set in pixels

    let glow = 1.0 / (1.0 + pow(px * 0.35, 1.5));
    let hue = ramp_cyclic(log2(mu + 1.0) * 0.55 + g.m_phase);
    let col = hue * (0.012 + 1.1 * glow);
    return vec4<f32>(col, 1.0);
}

// ---------------------------------------------------------------------------------------------
// Density map of a strange attractor: a histogram of visits, shown on a log scale, turned by
// m_rot about the middle of the screen and with its hue shifted by m_phase.

// Normalised log density of one histogram texel; 0 outside the texture.
fn density_at(q: vec2<i32>) -> f32 {
    let size = vec2<i32>(textureDimensions(hist));
    if (q.x < 0 || q.y < 0 || q.x >= size.x || q.y >= size.y) {
        return 0.0;
    }
    let n = textureLoad(hist, q, 0).r;
    return log(1.0 + f32(n)) / max(g.d_logmax, 1e-3);
}

// Rotates a colour about the grey axis.
fn hue_shift(c: vec3<f32>, a: f32) -> vec3<f32> {
    let k = vec3<f32>(0.57735);
    let ca = cos(a);
    return max(c * ca + cross(k, c) * sin(a) + k * dot(k, c) * (1.0 - ca), vec3<f32>(0.0));
}

@fragment
fn fs_density(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    // Where this pixel was before the rotation, sampled bilinearly from four texels.
    let mid = 0.5 * g.screen;
    let d = p.xy - mid;
    let q = vec2<f32>(d.x * g.m_rot.x + d.y * g.m_rot.y, -d.x * g.m_rot.y + d.y * g.m_rot.x) + mid - 0.5;
    let i = vec2<i32>(floor(q));
    let f = fract(q);
    let v = mix(
        mix(density_at(i), density_at(i + vec2<i32>(1, 0)), f.x),
        mix(density_at(i + vec2<i32>(0, 1)), density_at(i + vec2<i32>(1, 1)), f.x),
        f.y,
    );
    if (v <= 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    return vec4<f32>(hue_shift(ramp_linear(pow(v, g.d_gamma)), g.m_phase), 1.0);
}

// ---------------------------------------------------------------------------------------------
// Anti-aliased line segments with a soft glow, one instance per segment, blended additively.

struct SegIn {
    @location(0) a: vec2<f32>,      // start, pixels
    @location(1) b: vec2<f32>,      // end, pixels
    @location(2) color: vec4<f32>,  // linear RGB, alpha = intensity
    @location(3) wg: vec2<f32>,     // core width in pixels, glow strength
};

struct SegOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) local: vec2<f32>,  // along the segment from its start, across from its axis (px)
    @location(1) color: vec4<f32>,
    @location(2) wg: vec2<f32>,
    @location(3) lr: vec2<f32>,     // segment length, half-length of the end ramps (0 = a dot)
};

fn glow_radius(width: f32) -> f32 {
    return 2.0 * width + 2.0;
}

@vertex
fn vs_seg(@builtin(vertex_index) vi: u32, s: SegIn) -> SegOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    );
    let k = corners[vi];
    let d = s.b - s.a;
    let len = length(d);
    var dir = vec2<f32>(1.0, 0.0);
    if (len > 1e-3) { dir = d / len; }
    let nrm = vec2<f32>(-dir.y, dir.x);
    var extent = 0.5 * s.wg.x + 1.0;
    if (s.wg.y > 0.0) { extent = extent + 2.0 * glow_radius(s.wg.x); }

    var along: f32;
    var ramp: f32;
    if (len > 1e-3) {
        // Segments overlap their neighbours by `ramp` at each end and fade in and out there, so
        // that the pieces of a curved polyline add up to an even line without gaps or seams.
        ramp = min(2.0, 0.5 * len);
        along = mix(-ramp, len + ramp, k.x);
    } else {
        // A segment of length zero is a round dot.
        ramp = 0.0;
        along = (k.x * 2.0 - 1.0) * extent;
    }
    let across = k.y * extent;
    let pos = s.a + dir * along + nrm * across;

    var o: SegOut;
    o.pos = vec4<f32>(pos.x / g.screen.x * 2.0 - 1.0, 1.0 - pos.y / g.screen.y * 2.0, 0.0, 1.0);
    o.local = vec2<f32>(along, across);
    o.color = s.color;
    o.wg = s.wg;
    o.lr = vec2<f32>(len, ramp);
    return o;
}

@fragment
fn fs_seg(i: SegOut) -> @location(0) vec4<f32> {
    var dist = abs(i.local.y);
    var weight = 1.0;
    let ramp = i.lr.y;
    if (ramp > 0.0) {
        let s = i.local.x;
        weight = clamp((s + ramp) / (2.0 * ramp), 0.0, 1.0) * clamp((i.lr.x + ramp - s) / (2.0 * ramp), 0.0, 1.0);
    } else {
        dist = length(i.local);
    }
    let core = clamp(0.5 * i.wg.x + 0.5 - dist, 0.0, 1.0);
    let gr = dist / glow_radius(i.wg.x);
    let halo = i.wg.y * exp(-gr * gr);
    let a = i.color.a * weight * (core + halo);
    return vec4<f32>(i.color.rgb * a, 0.0);
}

// ---------------------------------------------------------------------------------------------
// Final pass: soft shoulder for bright additive light, fade, sRGB and dither.

fn hash(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(0.1031, 0.1030));
    let r = q + dot(q, q.yx + 33.33);
    return fract((r.x + r.y) * r.x);
}

fn shoulder(x: f32) -> f32 {
    let k = 0.6;
    if (x < k) { return x; }
    return k + (1.0 - k) * (1.0 - exp(-(x - k) / (1.0 - k)));
}

fn to_srgb(x: f32) -> f32 {
    if (x <= 0.0031308) { return 12.92 * x; }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

@fragment
fn fs_composite(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    let src = textureLoad(hdr, vec2<i32>(p.xy), 0).rgb;
    var c = vec3<f32>(shoulder(src.r), shoulder(src.g), shoulder(src.b)) * g.fade;
    if (g.manual_srgb > 0.5) {
        c = vec3<f32>(to_srgb(c.r), to_srgb(c.g), to_srgb(c.b));
        let t = fract(g.time * 7.31);
        let noise = hash(p.xy + t * 97.0) + hash(p.xy * 1.37 + 11.0 + t * 53.0) - 1.0;
        c = c + noise / 255.0;
    }
    return vec4<f32>(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
