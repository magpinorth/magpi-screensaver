//! GPU side: one device with the pipelines, and a `Target` per window (or offscreen image) that
//! owns the textures and buffers a frame is drawn with.

use crate::scenes::{Background, Frame, Seg};
use bytemuck::{Pod, Zeroable};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

static FAILED: AtomicBool = AtomicBool::new(false);

/// True once wgpu has reported an error; the screensaver then quits instead of panicking.
pub fn failed() -> bool {
    FAILED.load(Ordering::Relaxed)
}

/// Uniforms shared by every shader; mirrors `Globals` in shaders.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    screen: [f32; 2],
    time: f32,
    fade: f32,
    m_center: [f32; 2],
    m_scale: f32,
    m_iter: f32,
    m_rot: [f32; 2],
    m_phase: f32,
    d_logmax: f32,
    manual_srgb: f32,
    d_gamma: f32,
    _pad: [f32; 2],
    pal: [[f32; 4]; 4],
}

const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

pub struct Gpu {
    /// Kept alive for the surfaces made from it.
    _instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    shader: wgpu::ShaderModule,
    bgl_scene: wgpu::BindGroupLayout,
    bgl_hdr: wgpu::BindGroupLayout,
    layout_comp: wgpu::PipelineLayout,
    mandel: wgpu::RenderPipeline,
    density: wgpu::RenderPipeline,
    lines: wgpu::RenderPipeline,
}

fn pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    vs: &str,
    fs: &str,
    buffers: &[Option<wgpu::VertexBufferLayout>],
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(fs),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(vs),
            compilation_options: Default::default(),
            buffers,
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fs),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

impl Gpu {
    pub fn new(instance: wgpu::Instance, surface: Option<&wgpu::Surface>) -> Result<Self, String> {
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: surface,
            apply_limit_buckets: false,
        }))
        .map_err(|e| format!("no graphics adapter: {e}"))?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("magpi-screensaver"),
            ..Default::default()
        }))
        .map_err(|e| format!("no graphics device: {e}"))?;
        device.on_uncaptured_error(Arc::new(|e| {
            eprintln!("wgpu: {e}");
            FAILED.store(true, Ordering::Relaxed);
        }));

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("magpi-screensaver"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders.wgsl").into()),
        });
        let bgl_scene = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let bgl_hdr = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hdr"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let layout_scene = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene"),
            bind_group_layouts: &[Some(&bgl_scene)],
            immediate_size: 0,
        });
        let layout_comp = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("composite"),
            bind_group_layouts: &[Some(&bgl_scene), Some(&bgl_hdr)],
            immediate_size: 0,
        });

        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::OVER,
        };
        let seg_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Seg>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2, 2 => Float32x4, 3 => Float32x2],
        };
        let mandel = pipeline(
            &device,
            &layout_scene,
            &shader,
            "vs_full",
            "fs_mandel",
            &[],
            HDR_FORMAT,
            None,
        );
        let density = pipeline(
            &device,
            &layout_scene,
            &shader,
            "vs_full",
            "fs_density",
            &[],
            HDR_FORMAT,
            None,
        );
        let lines = pipeline(
            &device,
            &layout_scene,
            &shader,
            "vs_seg",
            "fs_seg",
            &[Some(seg_layout)],
            HDR_FORMAT,
            Some(additive),
        );

        Ok(Gpu {
            _instance: instance,
            adapter,
            device,
            queue,
            shader,
            bgl_scene,
            bgl_hdr,
            layout_comp,
            mandel,
            density,
            lines,
        })
    }
}

/// Everything needed to draw frames of one size into one output format.
pub struct Target {
    pub w: u32,
    pub h: u32,
    manual_srgb: bool,
    hdr_view: wgpu::TextureView,
    hist: wgpu::Texture,
    ubuf: wgpu::Buffer,
    segbuf: wgpu::Buffer,
    segcap: usize,
    bg_scene: wgpu::BindGroup,
    bg_hdr: wgpu::BindGroup,
    composite: wgpu::RenderPipeline,
}

impl Target {
    pub fn new(gpu: &Gpu, w: u32, h: u32, format: wgpu::TextureFormat) -> Self {
        let dev = &gpu.device;
        let size = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let hdr = dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("hdr"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let hist = dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("hist"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Uint,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let hdr_view = hdr.create_view(&Default::default());
        let hist_view = hist.create_view(&Default::default());
        let ubuf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let segcap = 4096;
        let segbuf = Self::seg_buffer(dev, segcap);
        let bg_scene = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene"),
            layout: &gpu.bgl_scene,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&hist_view),
                },
            ],
        });
        let bg_hdr = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hdr"),
            layout: &gpu.bgl_hdr,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&hdr_view),
            }],
        });
        let composite = pipeline(
            dev,
            &gpu.layout_comp,
            &gpu.shader,
            "vs_full",
            "fs_composite",
            &[],
            format,
            None,
        );
        Target {
            w,
            h,
            manual_srgb: format.remove_srgb_suffix() == format,
            hdr_view,
            hist,
            ubuf,
            segbuf,
            segcap,
            bg_scene,
            bg_hdr,
            composite,
        }
    }

    fn seg_buffer(dev: &wgpu::Device, cap: usize) -> wgpu::Buffer {
        dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("segments"),
            size: (cap * std::mem::size_of::<Seg>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Records and submits one frame into `out`, a view of a texture of this target's size.
    pub fn render(&mut self, gpu: &Gpu, frame: &mut Frame, out: &wgpu::TextureView, time: f32) {
        let mut g = Globals {
            screen: [self.w as f32, self.h as f32],
            time,
            fade: frame.fade.clamp(0.0, 1.0),
            m_center: [0.0; 2],
            m_scale: 1.0,
            m_iter: 0.0,
            m_rot: [1.0, 0.0],
            m_phase: 0.0,
            d_logmax: (1.0 + frame.hist_ref).ln(),
            manual_srgb: if self.manual_srgb { 1.0 } else { 0.0 },
            d_gamma: frame.density_gamma,
            _pad: [0.0; 2],
            pal: frame.pal,
        };
        if let Background::Mandel(m) = &frame.bg {
            g.m_center = [m.center[0] as f32, m.center[1] as f32];
            g.m_scale = m.scale as f32;
            g.m_iter = m.iter;
            g.m_rot = [m.angle.cos(), m.angle.sin()];
            g.m_phase = m.phase;
        }
        if let Background::Density { angle, hue } = frame.bg {
            // The density shader reuses these: rotation of the picture and hue shift.
            g.m_rot = [angle.cos(), angle.sin()];
            g.m_phase = hue;
        }
        gpu.queue
            .write_buffer(&self.ubuf, 0, bytemuck::bytes_of(&g));

        if frame.hist_dirty && frame.hist.len() == (self.w * self.h) as usize {
            gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.hist,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&frame.hist),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * self.w),
                    rows_per_image: Some(self.h),
                },
                wgpu::Extent3d {
                    width: self.w,
                    height: self.h,
                    depth_or_array_layers: 1,
                },
            );
            frame.hist_dirty = false;
        }

        let nseg = frame.segs.len();
        if nseg > self.segcap {
            self.segcap = nseg.next_power_of_two();
            self.segbuf = Self::seg_buffer(&gpu.device, self.segcap);
        }
        if nseg > 0 {
            gpu.queue
                .write_buffer(&self.segbuf, 0, bytemuck::cast_slice(&frame.segs));
        }

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            rp.set_bind_group(0, &self.bg_scene, &[]);
            match frame.bg {
                Background::Black => {}
                Background::Mandel(_) => {
                    rp.set_pipeline(&gpu.mandel);
                    rp.draw(0..3, 0..1);
                }
                Background::Density { .. } => {
                    rp.set_pipeline(&gpu.density);
                    rp.draw(0..3, 0..1);
                }
            }
            if nseg > 0 {
                rp.set_pipeline(&gpu.lines);
                rp.set_vertex_buffer(0, self.segbuf.slice(..));
                rp.draw(0..6, 0..nseg as u32);
            }
        }
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: out,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            rp.set_pipeline(&self.composite);
            rp.set_bind_group(0, &self.bg_scene, &[]);
            rp.set_bind_group(1, &self.bg_hdr, &[]);
            rp.draw(0..3, 0..1);
        }
        gpu.queue.submit([enc.finish()]);
    }
}
