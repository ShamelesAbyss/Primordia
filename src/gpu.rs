//! Optional wgpu compute backend.
//!
//! Design (see docs/GPU.md):
//! * One device per [`GpuSim`], created once and reused for the whole session.
//!   Pipelines, bind groups and buffers are cached and only reallocated when
//!   the field shape or rule topology outgrows them.
//! * Simulation state stays resident in two ping-pong storage buffers. The CPU
//!   copy is only uploaded when it diverges from the last synced mirror (brush,
//!   reseed, genome injection, resize) and is read back once per batch.
//! * Many ticks are dispatched per submission; telemetry is folded per batch.
//! * The shader reproduces `World::step` exactly (same accumulation order,
//!   diffusion, pressure and the 64-bit deterministic noise hash, emulated with
//!   32-bit limbs), so CPU and GPU agree to float rounding.
//! * Validation errors, out-of-memory and device loss are captured and surfaced
//!   as `Err`, letting the caller fall back to the CPU without crashing.

#[derive(Debug, Clone)]
pub struct GpuStatus {
    pub enabled: bool,
    pub available: bool,
    pub compute_ok: bool,
    pub adapter_name: String,
    pub backend: String,
    pub note: String,
}

impl GpuStatus {
    #[allow(dead_code)]
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            available: false,
            compute_ok: false,
            adapter_name: "none".to_string(),
            backend: "cpu-rayon".to_string(),
            note: "GPU feature disabled, using Rayon CPU backend".to_string(),
        }
    }

    #[allow(dead_code)]
    pub fn label(&self) -> String {
        if self.enabled && self.available && self.compute_ok {
            format!(
                "gpu={} backend={} compute=ok",
                self.adapter_name, self.backend
            )
        } else if self.enabled && self.available {
            format!(
                "gpu={} backend={} compute=detected-not-forced",
                self.adapter_name, self.backend
            )
        } else {
            self.note.clone()
        }
    }
}

/// Largest batch of ticks submitted at once (bounded by the params ring).
pub const MAX_BATCH: u32 = 64;
/// Default VRAM budget for simulation buffers, overridable with
/// `PRIMORDIA_GPU_MEM_MB`.
pub const DEFAULT_MEM_BUDGET_MB: u64 = 1024;

#[cfg(feature = "gpu")]
pub use imp::*;

#[cfg(feature = "gpu")]
mod imp {
    use super::*;
    use crate::World;
    use std::collections::HashMap;
    use std::num::NonZeroU64;
    use std::sync::{Arc, Mutex};

    #[repr(C)]
    #[derive(Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
    pub struct GpuRuleData {
        pub src_ch: u32,
        pub to: u32,
        pub tap_start: u32,
        pub tap_count: u32,
        pub mu: f32,
        pub sigma: f32,
        pub weight: f32,
        pub _pad: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
    pub struct GpuTapData {
        pub dx: i32,
        pub dy: i32,
        pub weight: f32,
        pub _pad: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Params {
        width: u32,
        height: u32,
        channels: u32,
        rule_count: u32,
        seed_lo: u32,
        seed_hi: u32,
        tick_lo: u32,
        tick_hi: u32,
        diffusion: f32,
        _pad: [f32; 3],
    }

    /// Base diffusion coefficient of `World::step`.
    pub const BASE_DIFFUSION: f32 = 0.007;

    const TILE: u32 = 16;
    const MAX_CH: usize = 16;

    /// Flatten world rules into GPU tables. Returns (rules, taps, halo).
    pub fn flatten_rules(world: &World) -> (Vec<GpuRuleData>, Vec<GpuTapData>, u32) {
        let mut rules = Vec::with_capacity(world.rules.len());
        let mut taps = Vec::new();
        let mut reach = 1i32;
        for rule in &world.rules {
            let tap_start = taps.len() as u32;
            for tap in &rule.taps {
                reach = reach.max(tap.dx.abs()).max(tap.dy.abs());
                taps.push(GpuTapData {
                    dx: tap.dx,
                    dy: tap.dy,
                    weight: tap.weight,
                    _pad: 0.0,
                });
            }
            rules.push(GpuRuleData {
                src_ch: rule.from as u32,
                to: rule.to as u32,
                tap_start,
                tap_count: rule.taps.len() as u32,
                mu: rule.mu,
                sigma: rule.sigma,
                weight: rule.weight,
                _pad: 0.0,
            });
        }
        // Round the halo up so a handful of pipelines cover every radius.
        let halo = (reach.max(1) as u32).div_ceil(4) * 4;
        (rules, taps, halo)
    }

    struct Field {
        w: u32,
        h: u32,
        channels: u32,
        cell_len: usize,
        state: [wgpu::Buffer; 2],
        readback: wgpu::Buffer,
        rules_buf: wgpu::Buffer,
        taps_buf: wgpu::Buffer,
        rule_cap: usize,
        tap_cap: usize,
        bind_groups: [wgpu::BindGroup; 2],
        /// Index of the buffer holding the current state.
        cur: usize,
    }

    #[derive(Default)]
    struct ErrorSink {
        lost: Option<String>,
        error: Option<String>,
    }

    /// Persistent GPU simulation engine.
    pub struct GpuSim {
        device: wgpu::Device,
        queue: wgpu::Queue,
        info: wgpu::AdapterInfo,
        limits: wgpu::Limits,
        layout: wgpu::BindGroupLayout,
        pipeline_layout: wgpu::PipelineLayout,
        pipelines: HashMap<u32, wgpu::ComputePipeline>,
        params_buf: wgpu::Buffer,
        params_stride: u64,
        params_block: Vec<u8>,
        field: Option<Field>,
        /// Exact copy of what the GPU current-state buffer holds.
        mirror: Vec<f32>,
        rules_cache: Vec<GpuRuleData>,
        taps_cache: Vec<GpuTapData>,
        sink: Arc<Mutex<ErrorSink>>,
        mem_budget: u64,
        /// Laplacian coefficient (0.007 matches the CPU; detail mode
        /// rescales it for finer grids).
        pub diffusion: f32,
        pub uploads: u64,
        pub readbacks: u64,
        pub submits: u64,
    }

    fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    fn request_adapter(instance: &wgpu::Instance) -> Option<wgpu::Adapter> {
        let force_fallback =
            std::env::var("PRIMORDIA_GPU_FALLBACK_ADAPTER").is_ok_and(|v| v == "1");
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: force_fallback,
        }))
    }

    impl GpuSim {
        pub fn new() -> Result<Self, String> {
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY),
                ..Default::default()
            });
            let adapter = request_adapter(&instance).ok_or("no GPU adapter found")?;
            let limits = Self::device_limits(&adapter);
            Self::from_adapter(&adapter, limits, wgpu::MemoryHints::Performance)
        }

        pub(crate) fn device_limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
            let alimits = adapter.limits();

            // Conservative baseline, raised only where the simulation needs it
            // and the adapter supports it.
            let mut limits = wgpu::Limits::downlevel_defaults();
            limits.max_storage_buffer_binding_size = alimits.max_storage_buffer_binding_size;
            limits.max_buffer_size = alimits.max_buffer_size;
            limits.max_compute_workgroup_storage_size = alimits.max_compute_workgroup_storage_size;
            limits.max_compute_invocations_per_workgroup = 256;
            limits.max_compute_workgroup_size_x = 16;
            limits.max_compute_workgroup_size_y = 16;

            limits
        }

        pub(crate) fn from_adapter(
            adapter: &wgpu::Adapter,
            limits: wgpu::Limits,
            memory_hints: wgpu::MemoryHints,
        ) -> Result<Self, String> {
            let (device, queue) = pollster::block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("Primordia device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: limits.clone(),
                    memory_hints,
                },
                None,
            ))
            .map_err(|e| format!("request_device failed: {e}"))?;
            Self::from_device(adapter.get_info(), device, queue)
        }

        fn from_device(
            info: wgpu::AdapterInfo,
            device: wgpu::Device,
            queue: wgpu::Queue,
        ) -> Result<Self, String> {
            let limits = device.limits();
            let sink = Arc::new(Mutex::new(ErrorSink::default()));
            {
                let sink = sink.clone();
                device.on_uncaptured_error(Box::new(move |err| {
                    if let Ok(mut s) = sink.lock() {
                        s.error.get_or_insert_with(|| err.to_string());
                    }
                }));
            }
            {
                let sink = sink.clone();
                device.set_device_lost_callback(move |reason, msg| {
                    if let Ok(mut s) = sink.lock() {
                        s.lost.get_or_insert_with(|| format!("{reason:?}: {msg}"));
                    }
                });
            }

            let uniform_entry = wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(std::mem::size_of::<Params>() as u64),
                },
                count: None,
            };
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Primordia layout"),
                entries: &[
                    storage_entry(0, true),
                    storage_entry(1, false),
                    storage_entry(2, true),
                    storage_entry(3, true),
                    uniform_entry,
                ],
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Primordia pipeline layout"),
                bind_group_layouts: &[&layout],
                push_constant_ranges: &[],
            });

            let align = limits.min_uniform_buffer_offset_alignment.max(1) as u64;
            let params_stride = (std::mem::size_of::<Params>() as u64).div_ceil(align) * align;
            let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Primordia params ring"),
                size: params_stride * MAX_BATCH as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let mem_budget = std::env::var("PRIMORDIA_GPU_MEM_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(DEFAULT_MEM_BUDGET_MB)
                * 1024
                * 1024;

            Ok(Self {
                device,
                queue,
                info,
                limits,
                layout,
                pipeline_layout,
                pipelines: HashMap::new(),
                params_buf,
                params_stride,
                params_block: vec![0; (params_stride * u64::from(MAX_BATCH)) as usize],
                field: None,
                mirror: Vec::new(),
                rules_cache: Vec::new(),
                taps_cache: Vec::new(),
                sink,
                mem_budget,
                diffusion: BASE_DIFFUSION,
                uploads: 0,
                readbacks: 0,
                submits: 0,
            })
        }

        #[cfg(feature = "desktop")]
        pub(crate) fn presentation_device(&self) -> (wgpu::Device, wgpu::Queue) {
            (self.device.clone(), self.queue.clone())
        }

        /// Largest kernel reach the shader tile can hold on this device.
        pub fn max_halo(&self) -> u32 {
            let words = self.limits.max_compute_workgroup_storage_size / 4;
            let tw = (words as f64).sqrt() as u32;
            (tw.saturating_sub(TILE) / 2) / 4 * 4
        }

        pub fn adapter_label(&self) -> String {
            format!("{} ({:?})", self.info.name, self.info.backend)
        }

        pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
            &self.info
        }

        fn check_health(&self) -> Result<(), String> {
            let s = self.sink.lock().map_err(|_| "GPU error sink poisoned")?;
            if let Some(lost) = &s.lost {
                return Err(format!("GPU device lost ({lost})"));
            }
            if let Some(err) = &s.error {
                return Err(format!("GPU error: {err}"));
            }
            Ok(())
        }

        fn pipeline(&mut self, halo: u32) -> Result<(), String> {
            if self.pipelines.contains_key(&halo) {
                return Ok(());
            }
            let tw = TILE + 2 * halo;
            let bytes = tw * tw * 4;
            if bytes > self.limits.max_compute_workgroup_storage_size {
                return Err(format!(
                    "kernel halo {halo} needs {bytes} B workgroup memory (limit {})",
                    self.limits.max_compute_workgroup_storage_size
                ));
            }
            let src = SHADER
                .replace("{HALO}", &halo.to_string())
                .replace("{DT}", &format!("{:?}", crate::world::DT));
            self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let module = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("Primordia step"),
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                });
            let pipeline = self
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("Primordia step pipeline"),
                    layout: Some(&self.pipeline_layout),
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                });
            if let Some(err) = pollster::block_on(self.device.pop_error_scope()) {
                return Err(format!("shader/pipeline error: {err}"));
            }
            self.pipelines.insert(halo, pipeline);
            Ok(())
        }

        fn make_bind_groups(
            &self,
            state: &[wgpu::Buffer; 2],
            rules_buf: &wgpu::Buffer,
            taps_buf: &wgpu::Buffer,
        ) -> [wgpu::BindGroup; 2] {
            let mk = |src: usize| {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Primordia bind group"),
                    layout: &self.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: state[src].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: state[1 - src].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: rules_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: taps_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &self.params_buf,
                                offset: 0,
                                size: NonZeroU64::new(std::mem::size_of::<Params>() as u64),
                            }),
                        },
                    ],
                })
            };
            [mk(0), mk(1)]
        }

        /// Bytes of GPU memory a field of this shape needs.
        pub fn field_bytes(cell_len: usize, rules: usize, taps: usize) -> u64 {
            let cell = (cell_len * 4) as u64;
            cell * 3 + (rules.max(1) * 32 + taps.max(1) * 16) as u64
        }

        /// Make sure buffers exist for this world. Returns true if reallocated.
        fn ensure_field(
            &mut self,
            world: &World,
            rules: usize,
            taps: usize,
        ) -> Result<bool, String> {
            let (w, h, ch) = (world.w as u32, world.h as u32, world.channels as u32);
            let cell_len = world.cells.len();
            if world.channels > MAX_CH {
                return Err(format!(
                    "{} channels exceeds GPU limit {MAX_CH}",
                    world.channels
                ));
            }
            if let Some(f) = &self.field {
                if f.w == w
                    && f.h == h
                    && f.channels == ch
                    && rules <= f.rule_cap
                    && taps <= f.tap_cap
                {
                    return Ok(false);
                }
            }
            let cell_bytes = (cell_len * 4) as u64;
            let need = Self::field_bytes(cell_len, rules, taps);
            if need > self.mem_budget {
                return Err(format!(
                    "field needs {} MB, over GPU budget {} MB (PRIMORDIA_GPU_MEM_MB)",
                    need >> 20,
                    self.mem_budget >> 20
                ));
            }
            if cell_bytes > self.limits.max_storage_buffer_binding_size as u64 {
                return Err(format!(
                    "field of {cell_bytes} B exceeds storage binding limit {}",
                    self.limits.max_storage_buffer_binding_size
                ));
            }

            // Drop the old field before allocating to keep peak memory low.
            self.field = None;
            // Headroom so small rule mutations never force reallocation.
            let rule_cap = (rules.max(1) * 3 / 2).max(32);
            let tap_cap = (taps.max(1) * 3 / 2).max(4096);

            self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let mk = |label, size, usage| {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage,
                    mapped_at_creation: false,
                })
            };
            use wgpu::BufferUsages as U;
            let state = [
                mk(
                    "Primordia state A",
                    cell_bytes,
                    U::STORAGE | U::COPY_DST | U::COPY_SRC,
                ),
                mk(
                    "Primordia state B",
                    cell_bytes,
                    U::STORAGE | U::COPY_DST | U::COPY_SRC,
                ),
            ];
            let readback = mk("Primordia readback", cell_bytes, U::MAP_READ | U::COPY_DST);
            let rules_buf = mk(
                "Primordia rules",
                (rule_cap * 32) as u64,
                U::STORAGE | U::COPY_DST,
            );
            let taps_buf = mk(
                "Primordia taps",
                (tap_cap * 16) as u64,
                U::STORAGE | U::COPY_DST,
            );
            let validation = pollster::block_on(self.device.pop_error_scope());
            let oom = pollster::block_on(self.device.pop_error_scope());
            if let Some(err) = oom.or(validation) {
                return Err(format!("GPU allocation failed: {err}"));
            }

            let bind_groups = self.make_bind_groups(&state, &rules_buf, &taps_buf);
            let field = Field {
                w,
                h,
                channels: ch,
                cell_len,
                state,
                readback,
                rules_buf,
                taps_buf,
                rule_cap,
                tap_cap,
                bind_groups,
                cur: 0,
            };
            self.field = Some(field);
            self.mirror.clear();
            self.rules_cache.clear();
            self.taps_cache.clear();
            Ok(true)
        }

        /// Push CPU-side changes (cells, rules) to the GPU if they differ from
        /// what the GPU already holds.
        fn sync_in(&mut self, world: &World) -> Result<u32, String> {
            let (rules, taps, halo) = flatten_rules(world);
            self.pipeline(halo)?;
            self.ensure_field(world, rules.len(), taps.len())?;
            let f = self.field.as_ref().expect("field allocated");
            if self.rules_cache != rules || self.taps_cache != taps {
                if !rules.is_empty() {
                    self.queue
                        .write_buffer(&f.rules_buf, 0, bytemuck::cast_slice(&rules));
                }
                if !taps.is_empty() {
                    self.queue
                        .write_buffer(&f.taps_buf, 0, bytemuck::cast_slice(&taps));
                }
                self.rules_cache = rules;
                self.taps_cache = taps;
            }
            if self.mirror != world.cells {
                self.queue
                    .write_buffer(&f.state[f.cur], 0, bytemuck::cast_slice(&world.cells));
                self.mirror.clear();
                self.mirror.extend_from_slice(&world.cells);
                self.uploads += 1;
            }
            Ok(halo)
        }

        fn encode_steps(
            &mut self,
            enc: &mut wgpu::CommandEncoder,
            seed: u64,
            tick: u64,
            steps: u32,
            halo: u32,
        ) {
            let steps = steps.clamp(1, MAX_BATCH);
            let f = self.field.as_mut().expect("field allocated");
            let block = &mut self.params_block[..(self.params_stride * u64::from(steps)) as usize];
            for i in 0..steps as u64 {
                let tick = tick + i;
                let p = Params {
                    width: f.w,
                    height: f.h,
                    channels: f.channels,
                    rule_count: self.rules_cache.len() as u32,
                    seed_lo: seed as u32,
                    seed_hi: (seed >> 32) as u32,
                    tick_lo: tick as u32,
                    tick_hi: (tick >> 32) as u32,
                    diffusion: self.diffusion,
                    _pad: [0.0; 3],
                };
                let at = (i * self.params_stride) as usize;
                block[at..at + std::mem::size_of::<Params>()]
                    .copy_from_slice(bytemuck::bytes_of(&p));
            }
            self.queue.write_buffer(&self.params_buf, 0, block);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Primordia steps"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines[&halo]);
            let gx = f.w.div_ceil(TILE);
            let gy = f.h.div_ceil(TILE);
            for i in 0..steps {
                let off = (i as u64 * self.params_stride) as u32;
                pass.set_bind_group(0, &f.bind_groups[f.cur], &[off]);
                pass.dispatch_workgroups(gx, gy, 1);
                f.cur = 1 - f.cur;
            }
        }

        fn encoder(&self, label: &'static str) -> wgpu::CommandEncoder {
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
        }

        /// Either append a readback to an existing batch, or sample the already
        /// submitted resident field without running any simulation ticks.
        fn read_field(
            &mut self,
            mut enc: wgpu::CommandEncoder,
            world: &mut World,
        ) -> Result<(), String> {
            let f = self.field.as_ref().expect("field allocated");
            let bytes = (f.cell_len * 4) as u64;
            enc.copy_buffer_to_buffer(&f.state[f.cur], 0, &f.readback, 0, bytes);
            let idx = self.queue.submit(Some(enc.finish()));
            self.submits += 1;

            let slice = f.readback.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            self.device
                .poll(wgpu::Maintain::WaitForSubmissionIndex(idx));
            let mapped = rx
                .recv()
                .map_err(|_| "GPU readback channel closed".to_string())
                .and_then(|r| r.map_err(|e| format!("GPU readback failed: {e}")));
            if let Err(e) = mapped {
                self.check_health()?;
                return Err(e);
            }
            {
                let data = slice.get_mapped_range();
                let vals: &[f32] = bytemuck::cast_slice(&data);
                world.cells.copy_from_slice(vals);
                self.mirror.clear();
                self.mirror.extend_from_slice(vals);
            }
            f.readback.unmap();
            self.readbacks += 1;
            self.check_health()
        }

        fn run_batch(&mut self, world: &mut World, steps: u32, halo: u32) -> Result<(), String> {
            let mut commands = self.encoder("Primordia synchronized batch");
            self.encode_steps(&mut commands, world.seed, world.tick, steps, halo);
            self.read_field(commands, world)
        }

        /// Move a seeded world into exclusive GPU ownership. No live CPU world
        /// can accidentally overwrite the ping-pong buffers after this call.
        pub fn into_resident(mut self, world: World) -> Result<ResidentSim, String> {
            if world.w < 9
                || world.h < 7
                || world.channels == 0
                || world
                    .w
                    .checked_mul(world.h)
                    .and_then(|n| n.checked_mul(world.channels))
                    != Some(world.cells.len())
                || world.tick == u64::MAX
            {
                return Err("invalid world for a resident GPU session".into());
            }
            // Never inherit the detailed simulation's rescaled diffusion.
            self.diffusion = BASE_DIFFUSION;
            self.release_field();
            self.uploads = 0;
            self.readbacks = 0;
            self.submits = 0;
            let halo = self.sync_in(&world)?;
            // Flush setup writes before creating presentation resources. Let a
            // failed allocator/device report its real setup error, not a later
            // render bind to an invalid buffer.
            let upload = self.queue.submit([]);
            self.device
                .poll(wgpu::Maintain::WaitForSubmissionIndex(upload));
            self.check_health()?;
            Ok(ResidentSim {
                sim: self,
                world,
                halo,
                fresh: true,
                failed: false,
                pending: 0,
            })
        }

        /// Advance `world` by `steps` ticks on the GPU with the same semantics
        /// as calling `World::step` repeatedly. Telemetry (motion/entropy) is
        /// folded once per batch. Returns the number of ticks performed.
        pub fn advance(&mut self, world: &mut World, steps: u32) -> Result<u32, String> {
            self.advance_inner(world, steps, true)
        }

        /// Advance the display `world` by `steps` ticks, simulating on a grid
        /// `k` times finer when `k > 1` (see [`crate::detail`]). `field` caches
        /// the fine grid between calls.
        pub fn advance_detailed(
            &mut self,
            world: &mut World,
            field: &mut Option<crate::detail::DetailField>,
            k: usize,
            steps: u32,
        ) -> Result<u32, String> {
            if k <= 1 {
                *field = None;
                self.diffusion = BASE_DIFFUSION;
                return self.advance(world, steps);
            }
            if field.as_ref().is_none_or(|f| f.k != k) {
                *field = Some(crate::detail::DetailField::new(world, k));
            }
            let f = field.as_mut().expect("detail field");
            f.sync_from_display(world);
            self.diffusion = crate::detail::diffusion_for(k, BASE_DIFFUSION);
            let done = self.advance_inner(&mut f.hi, steps, false)?;
            f.write_display(world);
            world.update_motion_memory_over(done);
            Ok(done)
        }

        /// Largest detail factor whose kernels fit this device's tile memory.
        pub fn max_detail_for(&self, world: &World) -> usize {
            let (_, _, halo) = flatten_rules(world);
            let reach = halo.max(1);
            let mut k = 1;
            while k < crate::detail::MAX_DETAIL
                && ((reach * (k as u32 + 1)).div_ceil(4) * 4) <= self.max_halo()
            {
                k += 1;
            }
            k
        }

        fn advance_inner(
            &mut self,
            world: &mut World,
            steps: u32,
            telemetry: bool,
        ) -> Result<u32, String> {
            self.check_health()?;
            let mut done = 0;
            while done < steps {
                let halo = self.sync_in(world)?;
                // Stop exactly on reseed boundaries so `seed_life` happens at
                // the same tick and with the same RNG draw as on the CPU.
                let to_boundary = 2400 - (world.tick % 2400) as u32;
                let n = (steps - done).min(to_boundary).min(MAX_BATCH);
                self.run_batch(world, n, halo)?;
                world.tick += n as u64;
                if telemetry {
                    world.update_motion_memory_over(n);
                }
                if world.tick.is_multiple_of(2400) && !world.field_is_zero() {
                    world.seed_life();
                }
                done += n;
            }
            Ok(done)
        }

        /// Drop the cached field (frees VRAM, keeps the device).
        pub fn release_field(&mut self) {
            self.field = None;
            self.mirror = Vec::new();
            self.rules_cache.clear();
            self.taps_cache.clear();
        }

        pub fn resident_bytes(&self) -> u64 {
            self.field.as_ref().map_or(0, |f| {
                (f.cell_len * 12 + f.rule_cap * 32 + f.tap_cap * 16) as u64
            })
        }
    }

    /// Bounded, fixed-shape GPU session. The CPU copy is private and may
    /// be stale between snapshots; it cannot be used for CPU checkpoints,
    /// naturalist analysis, or motion telemetry.
    pub struct ResidentSim {
        sim: GpuSim,
        world: World,
        halo: u32,
        fresh: bool,
        failed: bool,
        pending: u8,
    }

    impl ResidentSim {
        pub fn tick(&self) -> u64 {
            self.world.tick
        }

        #[cfg(feature = "desktop")]
        pub(crate) fn channel_count(&self) -> usize {
            self.world.channels
        }

        #[cfg(feature = "desktop")]
        pub(crate) fn dimensions(&self) -> (usize, usize) {
            (self.world.w, self.world.h)
        }

        #[cfg(feature = "desktop")]
        pub(crate) fn seed(&self) -> u64 {
            self.world.seed
        }

        #[cfg(feature = "desktop")]
        pub(crate) fn presentation_state(&self) -> Result<(&[wgpu::Buffer; 2], usize), String> {
            self.sim.check_health()?;
            if self.failed {
                return Err("resident GPU session is no longer usable".into());
            }
            let field = self.sim.field.as_ref().ok_or("resident field is missing")?;
            Ok((&field.state, field.cur))
        }

        #[cfg(feature = "desktop")]
        pub(crate) fn finish_presentation(&self) -> Result<(), String> {
            self.sim.device.poll(wgpu::Maintain::Wait);
            self.sim.check_health()
        }

        /// (Full-field CPU→GPU uploads, full-field GPU→CPU readbacks).
        pub fn field_transfers(&self) -> (u64, u64) {
            (self.sim.uploads, self.sim.readbacks)
        }

        /// Schedule up to MAX_BATCH ticks. Read back only at the normal
        /// reseed boundary; keep the exact RNG schedule from the seeded world.
        pub fn advance(&mut self, steps: u32) -> Result<(), String> {
            if self.failed {
                return Err("resident GPU session failed; restart from the original seed".into());
            }
            if steps > MAX_BATCH || self.world.tick.checked_add(u64::from(steps)).is_none() {
                return Err(format!(
                    "resident advance requires at most {MAX_BATCH} ticks without overflow"
                ));
            }
            let result = self.advance_inner(steps);
            self.failed = result.is_err();
            result
        }

        fn advance_inner(&mut self, mut steps: u32) -> Result<(), String> {
            self.sim.check_health()?;
            while steps != 0 {
                let to_boundary = 2400 - (self.world.tick % 2400) as u32;
                let n = steps.min(to_boundary);
                let mut enc = self.sim.encoder("Primordia resident batch");
                self.sim
                    .encode_steps(&mut enc, self.world.seed, self.world.tick, n, self.halo);
                self.fresh = false;
                if n == to_boundary {
                    self.sim.read_field(enc, &mut self.world)?;
                    if !self.world.field_is_zero() {
                        self.world.seed_life();
                        self.sim.sync_in(&self.world)?;
                    }
                    self.fresh = true;
                    self.pending = 0;
                } else {
                    let submission = self.sim.queue.submit(Some(enc.finish()));
                    self.sim.submits += 1;
                    // Keep the device's staging/submission backlog bounded;
                    // this polls completion without transferring the field.
                    self.pending += 1;
                    if self.pending == 4 {
                        self.sim
                            .device
                            .poll(wgpu::Maintain::WaitForSubmissionIndex(submission));
                        self.pending = 0;
                    } else {
                        self.sim.device.poll(wgpu::Maintain::Poll);
                    }
                    self.sim.check_health()?;
                }
                self.world.tick += u64::from(n);
                steps -= n;
            }
            Ok(())
        }

        /// Synchronously read the current field, if needed. Repeated snapshots
        /// of the same tick avoid duplicate transfers. This is not a checkpoint.
        pub fn snapshot_cells(&mut self) -> Result<&[f32], String> {
            if self.failed {
                return Err("resident GPU session failed; snapshot is not available".into());
            }
            self.sim.check_health()?;
            if !self.fresh {
                let enc = self.sim.encoder("Primordia resident snapshot");
                if let Err(error) = self.sim.read_field(enc, &mut self.world) {
                    self.failed = true;
                    return Err(error);
                }
                self.fresh = true;
                self.pending = 0;
            }
            Ok(&self.world.cells)
        }
    }

    /// The compute shader. `{HALO}` is substituted per kernel reach.
    const SHADER: &str = r#"
const HALO: i32 = {HALO};
const TS: i32 = 16;
const TW: i32 = TS + 2 * HALO;
const TILE_LEN: u32 = u32(TW * TW);

struct Rule { src_ch: u32, to: u32, tap_start: u32, tap_count: u32, mu: f32, sigma: f32, weight: f32, pad: f32, }
struct Tap { dx: i32, dy: i32, weight: f32, pad: f32, }
struct Params { width: u32, height: u32, channels: u32, rule_count: u32, seed_lo: u32, seed_hi: u32, tick_lo: u32, tick_hi: u32, diffusion: f32, p0: f32, p1: f32, p2: f32, }

@group(0) @binding(0) var<storage, read> cells: array<f32>;
@group(0) @binding(1) var<storage, read_write> next_cells: array<f32>;
@group(0) @binding(2) var<storage, read> rules: array<Rule>;
@group(0) @binding(3) var<storage, read> taps: array<Tap>;
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> tile: array<f32, TILE_LEN>;

// ---- 64-bit integer emulation (x = low word, y = high word) ----
fn mul_wide(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xFFFFu; let a1 = a >> 16u;
    let b0 = b & 0xFFFFu; let b1 = b >> 16u;
    let p00 = a0 * b0; let p01 = a0 * b1; let p10 = a1 * b0; let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    let lo = (p00 & 0xFFFFu) | (mid << 16u);
    let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    return vec2<u32>(lo, hi);
}
fn mul64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let w = mul_wide(a.x, b.x);
    return vec2<u32>(w.x, w.y + a.x * b.y + a.y * b.x);
}
fn shr64(a: vec2<u32>, s: u32) -> vec2<u32> {
    return vec2<u32>((a.x >> s) | (a.y << (32u - s)), a.y >> s);
}
fn noise(x: u32, y: u32, c: u32) -> f32 {
    let K1 = vec2<u32>(0x7F4A7C15u, 0x9E3779B9u);
    let K2 = vec2<u32>(0x1CE4E5B9u, 0xBF58476Du);
    let K3 = vec2<u32>(0x133111EBu, 0x94D049BBu);
    let K4 = vec2<u32>(0xAA35558Du, 0xD6E8FD9Du);
    var n = vec2<u32>(params.seed_lo, params.seed_hi)
        ^ mul64(vec2<u32>(params.tick_lo, params.tick_hi), K1)
        ^ mul64(vec2<u32>(x, 0u), K2)
        ^ mul64(vec2<u32>(y, 0u), K3)
        ^ mul64(vec2<u32>(c, 0u), K4);
    n = n ^ shr64(n, 30u);
    n = mul64(n, K2);
    n = n ^ shr64(n, 27u);
    n = mul64(n, K3);
    n = n ^ shr64(n, 31u);
    let unit = clamp((f32(n.y) + f32(n.x) * 2.3283064365386963e-10) * 2.3283064365386963e-10, 0.0, 1.0);
    return unit * 2.0 - 1.0;
}

fn wrapi(v: i32, m: i32) -> i32 { return ((v % m) + m) % m; }

fn bell(x: f32, mu: f32, sigma: f32) -> f32 {
    let d = x - mu;
    return exp(-(d * d) / (2.0 * sigma * sigma));
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let w = i32(params.width);
    let h = i32(params.height);
    let C = params.channels;
    let lx = i32(lid.x);
    let ly = i32(lid.y);
    let x = i32(wid.x) * TS + lx;
    let y = i32(wid.y) * TS + ly;
    let inside = x < w && y < h;
    let ox = i32(wid.x) * TS - HALO;
    let oy = i32(wid.y) * TS - HALO;
    let lin = lid.y * 16u + lid.x;
    let base = (ly + HALO) * TW + (lx + HALO);

    var delta: array<f32, 16>;
    for (var r: u32 = 0u; r < params.rule_count; r = r + 1u) {
        let src = rules[r].src_ch;
        workgroupBarrier();
        for (var i: u32 = lin; i < TILE_LEN; i = i + 256u) {
            let gx = wrapi(ox + i32(i % u32(TW)), w);
            let gy = wrapi(oy + i32(i / u32(TW)), h);
            tile[i] = cells[(u32(gy) * params.width + u32(gx)) * C + src];
        }
        workgroupBarrier();
        if (inside) {
            let rule = rules[r];
            var conv = 0.0;
            for (var t: u32 = 0u; t < rule.tap_count; t = t + 1u) {
                let tap = taps[rule.tap_start + t];
                conv = conv + tile[base + tap.dy * TW + tap.dx] * tap.weight;
            }
            delta[rule.to] = delta[rule.to] + (bell(conv, rule.mu, rule.sigma) * 2.0 - 1.0) * rule.weight;
        }
    }
    if (!inside) { return; }

    let ux = u32(x);
    let uy = u32(y);
    let up = u32(wrapi(y - 1, h));
    let down = u32(wrapi(y + 1, h));
    let left = u32(wrapi(x - 1, w));
    let right = u32(wrapi(x + 1, w));
    let W = params.width;
    for (var c: u32 = 0u; c < C; c = c + 1u) {
        let i = (uy * W + ux) * C + c;
        let old = cells[i];
        var lap = 0.0;
        lap = lap + cells[(up * W + ux) * C + c];
        lap = lap + cells[(down * W + ux) * C + c];
        lap = lap + cells[(uy * W + left) * C + c];
        lap = lap + cells[(uy * W + right) * C + c];
        lap = lap - old * 4.0;
        let pressure = old * old * 0.060;
        let nz = noise(ux, uy, c) * 0.0007;
        next_cells[i] = clamp(old + {DT} * delta[c] + lap * params.diffusion + nz - pressure, 0.0, 1.0);
    }
}
"#;

    /// Lightweight adapter probe (no device creation).
    pub fn probe_gpu() -> GpuStatus {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY),
            ..Default::default()
        });
        match request_adapter(&instance) {
            Some(adapter) => {
                let info = adapter.get_info();
                GpuStatus {
                    enabled: true,
                    available: true,
                    compute_ok: false,
                    adapter_name: info.name,
                    backend: format!("{:?}", info.backend),
                    note: "GPU adapter detected; engine starts on first use (press g).".into(),
                }
            }
            None => GpuStatus {
                enabled: true,
                available: false,
                compute_ok: false,
                adapter_name: "none".into(),
                backend: "unavailable".into(),
                note: "GPU feature enabled, but no adapter found. Using Rayon CPU.".into(),
            },
        }
    }
}

#[cfg(not(feature = "gpu"))]
pub fn probe_gpu() -> GpuStatus {
    GpuStatus::disabled()
}
