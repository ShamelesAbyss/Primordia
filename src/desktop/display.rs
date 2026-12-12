use super::Camera;
use crate::{
    gpu::{GpuSim, ResidentSim},
    ui::palette::Palette,
    World,
};
use anyhow::{anyhow, Context, Result};
use bytemuck::{Pod, Zeroable};
use std::sync::{Arc, Mutex};
use winit::{dpi::PhysicalSize, window::Window};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct View {
    center: [f32; 2],
    coverage: [f32; 2],
    texel: [f32; 2],
    smooth: u32,
    phase_optics: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Optical {
    width: u32,
    height: u32,
    channels: u32,
    selected: u32,
    colors: [[f32; 4]; 16],
}

struct Projector {
    uniforms: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    groups: [wgpu::BindGroup; 2],
}

type Projection<'a> = (&'a ResidentSim, &'a Palette, Option<(usize, usize)>);

pub(super) struct Display {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    drawable: bool,
    texture: wgpu::Texture,
    view: wgpu::Buffer,
    bind: wgpu::BindGroup,
    pipeline: wgpu::RenderPipeline,
    bytes: Vec<u8>,
    grid: (usize, usize),
    fault: Arc<Mutex<Option<String>>>,
    projector: Option<Projector>,
}

impl Display {
    pub(super) fn new(
        window: Arc<Window>,
        w: usize,
        h: usize,
        resident_world: Option<World>,
    ) -> Result<(Self, Option<ResidentSim>)> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY),
            ..Default::default()
        });
        let size = window.inner_size();
        let surface = instance
            .create_surface(window)
            .context("create native surface")?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: if resident_world.is_some() {
                wgpu::PowerPreference::HighPerformance
            } else {
                wgpu::PowerPreference::LowPower
            },
            compatible_surface: Some(&surface),
            force_fallback_adapter:
                std::env::var("PRIMORDIA_GPU_FALLBACK_ADAPTER").is_ok_and(|value| value == "1"),
        }))
        .ok_or_else(|| anyhow!("no WGPU adapter supports the native window"))?;
        let info = adapter.get_info();
        let caps = surface.get_capabilities(&adapter);
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .ok_or_else(|| anyhow!("no native surface configuration"))?;
        config.format = caps
            .formats
            .iter()
            .copied()
            .find(wgpu::TextureFormat::is_srgb)
            .unwrap_or(config.format);
        config.present_mode = wgpu::PresentMode::Fifo;
        let (device, queue, resident) = if let Some(world) = resident_world {
            let mut limits = GpuSim::device_limits(&adapter);
            limits.max_texture_dimension_2d = adapter.limits().max_texture_dimension_2d;
            // Native grids are bounded. Avoid staging/heap blocks intended
            // for long high-throughput compute jobs on integrated adapters
            // and Windows' software DX12 driver.
            let sim = GpuSim::from_adapter(&adapter, limits, wgpu::MemoryHints::MemoryUsage)
                .map_err(|e| anyhow!("{e}"))?;
            let (device, queue) = sim.presentation_device();
            let resident = sim.into_resident(world).map_err(|e| anyhow!("{e}"))?;
            (device, queue, Some(resident))
        } else {
            let mut limits = wgpu::Limits::downlevel_defaults();
            limits.max_texture_dimension_2d = adapter.limits().max_texture_dimension_2d;
            let (device, queue) = pollster::block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("Darkfield presentation"),
                    required_features: wgpu::Features::empty(),
                    required_limits: limits,
                    memory_hints: wgpu::MemoryHints::MemoryUsage,
                },
                None,
            ))
            .context("create WGPU presentation device")?;
            (device, queue, None)
        };
        let fault = Arc::new(Mutex::new(None));
        if resident.is_none() {
            let errors = Arc::clone(&fault);
            device.on_uncaptured_error(Box::new(move |error| {
                if let Ok(mut message) = errors.lock() {
                    message.get_or_insert_with(|| error.to_string());
                }
            }));
            let lost = Arc::clone(&fault);
            device.set_device_lost_callback(move |reason, detail| {
                if let Ok(mut message) = lost.lock() {
                    message
                        .get_or_insert_with(|| format!("render device lost: {reason:?}: {detail}"));
                }
            });
        }
        let tex_size = wgpu::Extent3d {
            width: w as u32,
            height: h as u32,
            depth_or_array_layers: 1,
        };
        let is_resident = resident.is_some();
        // Use one typed linear texture for both UAV writes and sampled reads.
        // Windows software DX12 did not survive the mixed linear/sRGB views
        // of a storage texture; it lost the device during render allocation.
        let format = if is_resident {
            wgpu::TextureFormat::Rgba16Float
        } else {
            wgpu::TextureFormat::Rgba8UnormSrgb
        };
        device.push_error_scope(wgpu::ErrorFilter::Internal);
        device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Darkfield cell colors"),
            size: tex_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | if is_resident {
                    wgpu::TextureUsages::STORAGE_BINDING
                } else {
                    wgpu::TextureUsages::COPY_DST
                },
            view_formats: &[],
        });
        let image = texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(format),
            usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
            ..Default::default()
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Darkfield display interpolation"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let view = uniform_buffer::<View>(&device, "Darkfield view transform");
        let shader = device.create_shader_module(wgpu::include_wgsl!("darkfield.wgsl"));
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Darkfield optical shader"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vertex_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fragment_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Darkfield field bindings"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&image),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: view.as_entire_binding(),
                },
            ],
        });
        // Balance the validation scope even if the resident session is unhealthy.
        let projector = resident
            .as_ref()
            .map(|sim| Projector::new(&device, &texture, sim))
            .transpose();
        let validation = pollster::block_on(device.pop_error_scope());
        let oom = pollster::block_on(device.pop_error_scope());
        let internal = pollster::block_on(device.pop_error_scope());
        if let Some(error) = internal.or(oom).or(validation) {
            return Err(anyhow!("Darkfield render setup: {error}"));
        }
        let projector = projector?;
        if let Some(error) = fault.lock().ok().and_then(|guard| guard.clone()) {
            return Err(anyhow!("Darkfield render setup: {error}"));
        }
        eprintln!(
            "Darkfield renderer: {} ({:?}, {:?}); simulation: {}",
            info.name,
            info.backend,
            info.device_type,
            if is_resident { "GPU-resident" } else { "CPU" }
        );
        let mut display = Self {
            surface,
            device,
            queue,
            config,
            drawable: false,
            texture,
            view,
            bind,
            pipeline,
            bytes: if is_resident {
                Vec::new()
            } else {
                vec![0; w * h * 4]
            },
            grid: (w, h),
            fault,
            projector,
        };
        display.resize(size);
        Ok((display, resident))
    }

    pub(super) fn resize(&mut self, size: PhysicalSize<u32>) {
        let max = self.device.limits().max_texture_dimension_2d;
        self.drawable =
            size.width > 0 && size.height > 0 && size.width <= max && size.height <= max;
        if !self.drawable {
            return;
        }
        self.config.width = size.width;
        self.config.height = size.height;
        self.surface.configure(&self.device, &self.config);
    }

    pub(super) fn upload(
        &mut self,
        world: &World,
        palette: &Palette,
        specimen: Option<(usize, usize)>,
        contour: Option<super::atlas::Contour<'_>>,
    ) {
        encode_field(world, palette, specimen, contour, &mut self.bytes);
        self.send_texels();
    }

    pub(super) fn upload_tidal(
        &mut self,
        field: &crate::tidal::Field,
        palette: &Palette,
        selected: Option<(usize, usize)>,
    ) {
        let selected = selected.map(|(x, y)| y * self.grid.0 + x);
        let tone = palette
            .colors
            .first()
            .copied()
            .flatten()
            .unwrap_or(crate::ui::color::Rgb(120, 190, 255));
        for (i, (&mass, out)) in field
            .density()
            .iter()
            .zip(self.bytes.chunks_exact_mut(4))
            .enumerate()
        {
            // Fixed optical scale. Interpolation and saturation do not change mass.
            let exposure = (1.0 - (-4.0 * mass).exp()).clamp(0.0, 1.0);
            let peak = exposure.powi(4) * 0.8;
            for (slot, hue) in out[..3].iter_mut().zip([tone.0, tone.1, tone.2]) {
                *slot = (exposure * f64::from(hue) * (1.0 - peak) + peak * 255.0).round() as u8;
            }
            if selected == Some(i) {
                out[..3].copy_from_slice(&[245, 220, 255]);
            }
            out[3] = (exposure * 255.0).round() as u8;
        }
        self.send_texels();
    }

    fn send_texels(&self) {
        self.queue.write_texture(
            self.texture.as_image_copy(),
            &self.bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.configured_grid().0 * 4),
                rows_per_image: Some(self.configured_grid().1),
            },
            self.texture.size(),
        );
    }

    fn configured_grid(&self) -> (u32, u32) {
        (self.grid.0 as u32, self.grid.1 as u32)
    }

    pub(super) fn draw(
        &mut self,
        window: &Window,
        camera: &Camera,
        projection: Option<Projection<'_>>,
    ) -> Result<bool> {
        if let Some(error) = self.fault.lock().ok().and_then(|guard| guard.clone()) {
            return Err(anyhow!("Darkfield render fault: {error}"));
        }
        if !self.drawable {
            return Ok(false);
        }
        let frame = match self.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.resize(window.inner_size());
                return Ok(false);
            }
            Err(wgpu::SurfaceError::Timeout) => return Ok(false),
            Err(error) => return Err(anyhow!("acquire Darkfield surface: {error}")),
        };
        let view_data = View {
            center: camera.center,
            coverage: camera.coverage(
                PhysicalSize::new(self.config.width, self.config.height),
                self.grid,
            ),
            texel: [1.0 / self.grid.0 as f32, 1.0 / self.grid.1 as f32],
            smooth: u32::from(camera.smooth),
            phase_optics: u32::from(camera.phase_optics),
        };
        self.queue
            .write_buffer(&self.view, 0, bytemuck::bytes_of(&view_data));
        let view = frame.texture.create_view(&Default::default());
        let mut commands = self.device.create_command_encoder(&Default::default());
        if let Some((sim, palette, selected)) = projection {
            self.projector
                .as_ref()
                .context("missing GPU projection")?
                .encode(&self.queue, &mut commands, sim, palette, selected)?;
        }
        {
            let mut pass = commands.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Darkfield image"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit([commands.finish()]);
        window.pre_present_notify();
        frame.present();
        Ok(true)
    }
}

// Both uniforms are written before their first render use. Unmapped
// allocations let the error scope catch creation errors before a backend
// helper attempts get_mapped_range on an invalid resource.
fn uniform_buffer<T: Pod>(device: &wgpu::Device, label: &'static str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: std::mem::size_of::<T>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl Projector {
    fn new(device: &wgpu::Device, texture: &wgpu::Texture, sim: &ResidentSim) -> Result<Self> {
        let (buffers, _) = sim.presentation_state().map_err(|e| anyhow!("{e}"))?;
        let image = texture.create_view(&wgpu::TextureViewDescriptor {
            usage: Some(wgpu::TextureUsages::STORAGE_BINDING),
            ..Default::default()
        });
        let uniforms = uniform_buffer::<Optical>(device, "Marrowlight optical settings");
        let shader = device.create_shader_module(wgpu::include_wgsl!("marrowlight.wgsl"));
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Marrowlight per-cell projection"),
            layout: None,
            module: &shader,
            entry_point: Some("project"),
            compilation_options: Default::default(),
            cache: None,
        });
        let layout = pipeline.get_bind_group_layout(0);
        let groups = buffers.each_ref().map(|buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Marrowlight resident field"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&image),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: uniforms.as_entire_binding(),
                    },
                ],
            })
        });
        Ok(Self {
            uniforms,
            pipeline,
            groups,
        })
    }

    fn encode(
        &self,
        queue: &wgpu::Queue,
        commands: &mut wgpu::CommandEncoder,
        sim: &ResidentSim,
        palette: &Palette,
        selected: Option<(usize, usize)>,
    ) -> Result<()> {
        let (_, current) = sim.presentation_state().map_err(|e| anyhow!("{e}"))?;
        let (w, h) = sim.dimensions();
        let mut data = Optical {
            width: w as u32,
            height: h as u32,
            channels: sim.channel_count() as u32,
            selected: selected.map_or(u32::MAX, |(x, y)| (y * w + x) as u32),
            colors: [[0.0; 4]; 16],
        };
        for (slot, color) in data.colors.iter_mut().zip(&palette.colors) {
            if let Some(c) = color {
                *slot = [
                    f32::from(c.0) / 255.0,
                    f32::from(c.1) / 255.0,
                    f32::from(c.2) / 255.0,
                    1.0,
                ];
            }
        }
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&data));
        let mut pass = commands.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Marrowlight optical projection"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.groups[current], &[]);
        pass.dispatch_workgroups(data.width.div_ceil(8), data.height.div_ceil(8), 1);
        Ok(())
    }
}

fn encode_field(
    world: &World,
    palette: &Palette,
    selected: Option<(usize, usize)>,
    contour: Option<super::atlas::Contour<'_>>,
    out: &mut [u8],
) {
    let selected = selected.map(|(x, y)| y * world.w + x);
    for (i, (site, rgba)) in world
        .cells
        .chunks_exact(world.channels)
        .zip(out.chunks_exact_mut(4))
        .enumerate()
    {
        let mut emission = [0.0_f32; 3];
        let (mut luminous, mut strongest, mut absorber) = (0.0_f32, 0.0_f32, 0.0_f32);
        for (&v, color) in site.iter().zip(&palette.colors) {
            let density = v.clamp(0.0, 1.0);
            if let Some(color) = color {
                let power = density * density;
                emission[0] += power * f32::from(color.0);
                emission[1] += power * f32::from(color.1);
                emission[2] += power * f32::from(color.2);
                luminous += power;
                strongest = strongest.max(density);
            } else {
                absorber = absorber.max(density);
            }
        }
        let gain = strongest.sqrt() * (1.0 - 0.85 * absorber) / luminous.max(0.000_001);
        for (slot, value) in rgba.iter_mut().zip(emission) {
            *slot = (value * gain).round() as u8;
        }
        if contour.as_ref().is_some_and(|c| c.border(i)) {
            rgba[..3].copy_from_slice(&[206, 126, 255]);
        }
        if selected == Some(i) {
            rgba[..3].copy_from_slice(&[245, 220, 255]);
        }
        rgba[3] = (strongest * 255.0).round() as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::palette::Scheme;
    #[test]
    fn optical_upload_has_one_texel_per_cell_and_does_not_change_world() {
        let mut world = World::from_seed(1, 24, 12, None);
        world.cells.fill(0.0);
        world.cells[0] = 0.8;
        let original = world.cells.clone();
        let palette = Palette::build(Scheme::Abyss, world.seed, world.channels);
        let mut texels = vec![0; world.w * world.h * 4];
        encode_field(&world, &palette, Some((2, 0)), None, &mut texels);
        assert_eq!(world.cells, original);
        assert_eq!(texels[3], 204);
        assert_eq!(&texels[4..8], &[0, 0, 0, 0]);
        assert_eq!(&texels[8..12], &[245, 220, 255, 0]);
    }
}
