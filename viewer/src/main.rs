mod bvh;
mod path_tracer;

use crate::bvh::Bvh;

use eframe::{
    egui,
    egui_wgpu::wgpu::util::DeviceExt as _,
    egui_wgpu::{self, wgpu},
};
use egui_file_dialog::FileDialog;
use glam::{Mat4, Vec3};
use obj::{Obj, load_obj};

use std::path::PathBuf;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};
use std::{fs::File, thread};
use std::{io::BufReader, thread::JoinHandle};

static TEXTURE_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn light_direction() -> Vec3 {
    Vec3::new(0.4, 1.0, 0.3).normalize()
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    view: [f32; 16],
    proj: [f32; 16],
    /// Light direction in view space. 4th element is padding to satisfy vec3 alignment.
    light_dir_view: [f32; 4],
}

struct ModelGeometry {
    /// This acts as the ID of the model.
    path: PathBuf,
    index_buffer: wgpu::Buffer,
    vertex_buffer: wgpu::Buffer,
    index_count: u32,
}

impl ModelGeometry {
    fn new(device: &wgpu::Device, model: &Model) -> Self {
        let vertices: Vec<Vertex> = model
            .obj
            .vertices
            .iter()
            .map(|vertex| Vertex {
                position: vertex.position,
                normal: vertex.normal,
            })
            .collect();

        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("preview vertex buffer"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });

        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("preview index buffer"),
            contents: bytemuck::cast_slice(&model.obj.indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        Self {
            path: model.path.clone(),
            index_buffer,
            vertex_buffer,
            index_count: model.obj.indices.len() as u32,
        }
    }
}

/// An equirectangular environment map, used for both the preview background and as the
/// background radiance in path traced renders. `None` path means the default all-white map.
#[derive(Clone)]
struct Environment {
    equirect: Arc<image::Rgb32FImage>,
    path: Option<PathBuf>,
}

impl Default for Environment {
    fn default() -> Self {
        Self {
            equirect: Arc::new(image::Rgb32FImage::from_pixel(
                1,
                1,
                image::Rgb([1.0, 1.0, 1.0]),
            )),
            path: None,
        }
    }
}

struct Preview {
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    uniform_buffer: wgpu::Buffer,
    geometry: Mutex<Option<ModelGeometry>>,
}

impl Preview {
    const INDEX_FORMAT: wgpu::IndexFormat = wgpu::IndexFormat::Uint16;

    const VERTEX_LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3],
    };

    fn new(render_state: &egui_wgpu::RenderState) -> Self {
        let device = &render_state.device;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("preview shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("preview uniforms"),
            size: std::mem::size_of::<Uniforms>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("preview bind group layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("preview bind group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("preview pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("preview pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Self::VERTEX_LAYOUT],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(render_state.target_format.into())],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        Self {
            pipeline,
            bind_group,
            uniform_buffer,
            geometry: Mutex::new(None),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SkyboxUniforms {
    inverse_view: [f32; 16],
    inverse_proj: [f32; 16],
}

struct SkyboxTexture {
    source: Arc<image::Rgb32FImage>,
    bind_group: wgpu::BindGroup,
}

/// Renders the environment map as a background behind the model in the preview.
struct Skybox {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform_buffer: wgpu::Buffer,
    texture: Mutex<Option<SkyboxTexture>>,
}

impl Skybox {
    fn new(render_state: &egui_wgpu::RenderState) -> Self {
        let device = &render_state.device;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("skybox shader"),
            source: wgpu::ShaderSource::Wgsl(SKYBOX_SHADER.into()),
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("skybox uniforms"),
            size: std::mem::size_of::<SkyboxUniforms>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("skybox sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("skybox bind group layout"),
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
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("skybox pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("skybox pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(render_state.target_format.into())],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        Self {
            pipeline,
            bind_group_layout,
            sampler,
            uniform_buffer,
            texture: Mutex::new(None),
        }
    }
}

struct Model {
    path: PathBuf,
    bvh: Bvh,
    obj: Obj,
    /// Bounding sphere of the mesh, used to frame the camera.
    center: Vec3,
    radius: f32,
}

impl Model {
    fn from_obj(path: PathBuf, obj: Obj) -> Self {
        let positions: Vec<Vec3> = obj
            .indices
            .iter()
            .map(|index| Vec3::from_array(obj.vertices[*index as usize].position))
            .collect();
        let bvh = Bvh::new(&positions);

        let mut min = Vec3::INFINITY;
        let mut max = Vec3::NEG_INFINITY;

        for position in &positions {
            min = min.min(*position);
            max = max.max(*position);
        }

        let center = (min + max) * 0.5;
        let radius = (max - center).length().max(f32::MIN_POSITIVE);

        Self {
            path,
            bvh,
            obj,
            center,
            radius,
        }
    }
}

struct ModelCallback {
    model: Arc<Model>,
    proj: Mat4,
    view: Mat4,
}

impl egui_wgpu::CallbackTrait for ModelCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let preview: &Preview = resources.get().unwrap();

        let light_dir_view = (self.view * light_direction().extend(0.0))
            .truncate()
            .normalize();
        let uniforms = Uniforms {
            view: self.view.to_cols_array(),
            proj: self.proj.to_cols_array(),
            light_dir_view: light_dir_view.extend(0.0).into(),
        };
        queue.write_buffer(&preview.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let mut geometry = preview.geometry.lock().unwrap();
        let stale = geometry
            .as_ref()
            .is_none_or(|geometry| geometry.path != self.model.path);
        if stale {
            *geometry = Some(ModelGeometry::new(device, &self.model));
        }

        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        let preview: &Preview = resources.get().unwrap();

        let geometry = preview.geometry.lock().unwrap();
        let Some(geometry) = geometry.as_ref() else {
            return;
        };

        render_pass.set_pipeline(&preview.pipeline);
        render_pass.set_bind_group(0, &preview.bind_group, &[]);
        render_pass.set_vertex_buffer(0, geometry.vertex_buffer.slice(..));
        render_pass.set_index_buffer(geometry.index_buffer.slice(..), Preview::INDEX_FORMAT);
        render_pass.draw_indexed(0..geometry.index_count, 0, 0..1);
    }
}

struct SkyboxCallback {
    equirect: Arc<image::Rgb32FImage>,
    proj: Mat4,
    view: Mat4,
}

impl egui_wgpu::CallbackTrait for SkyboxCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let skybox: &Skybox = resources.get().unwrap();

        let uniforms = SkyboxUniforms {
            inverse_view: self.view.inverse().to_cols_array(),
            inverse_proj: self.proj.inverse().to_cols_array(),
        };
        queue.write_buffer(&skybox.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let mut skybox_texture = skybox.texture.lock().unwrap();
        let stale = skybox_texture
            .as_ref()
            .is_none_or(|gpu| !Arc::ptr_eq(&gpu.source, &self.equirect));
        if stale {
            let width = self.equirect.width();
            let height = self.equirect.height();

            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("environment texture"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });

            let rgba = tonemap(&self.equirect);

            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                rgba.as_raw(),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 4),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );

            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("skybox bind group"),
                layout: &skybox.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: skybox.uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&skybox.sampler),
                    },
                ],
            });

            *skybox_texture = Some(SkyboxTexture {
                source: Arc::clone(&self.equirect),
                bind_group,
            });
        }

        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        let skybox: &Skybox = resources.get().unwrap();

        let gpu = skybox.texture.lock().unwrap();
        let Some(gpu) = gpu.as_ref() else {
            return;
        };

        render_pass.set_pipeline(&skybox.pipeline);
        render_pass.set_bind_group(0, &gpu.bind_group, &[]);
        render_pass.draw(0..3, 0..1);
    }
}

#[derive(Clone, Default)]
struct Progress {
    progress: Arc<Mutex<f32>>,
}

impl Progress {
    fn set(&self, progress: f32) {
        let Ok(mut value) = self.progress.as_ref().lock() else {
            return;
        };
        *value = progress;
    }

    fn get(&self) -> Option<f32> {
        self.progress.as_ref().lock().ok().map(|v| *v)
    }
}

enum RenderContent {
    InProgress {
        progress: Progress,
        result: JoinHandle<image::Rgb32FImage>,
    },
    Done {
        raw: image::Rgb32FImage,
        image: Option<egui::TextureHandle>,
    },
}

struct Render {
    content: RenderContent,
    config: path_tracer::Config,
    material: openpbr::Material,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Window {
    Preview,
    Render(usize),
}

struct Viewer {
    file_dialog: FileDialog,
    env_file_dialog: FileDialog,
    error: Option<String>,
    model: Option<Arc<Model>>,
    material: openpbr::Material,
    environment: Environment,
    config: path_tracer::Config,
    renders: Vec<Render>,
    window: Window,

    /// Orbit camera angles in radians, driven by dragging the preview.
    yaw: f32,
    pitch: f32,
}

impl Viewer {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let render_state = cc
            .wgpu_render_state
            .as_ref()
            .expect("the wgpu backend must be enabled");
        let preview = Preview::new(render_state);
        let skybox = Skybox::new(render_state);
        {
            let mut resources = render_state.renderer.write();
            resources.callback_resources.insert(preview);
            resources.callback_resources.insert(skybox);
        }

        let config = path_tracer::Config {
            width: 512,
            height: 512,
            samples: 16,
            bounces: 4,
            implementation: path_tracer::Implementation::OpenPBR,
        };

        Self {
            file_dialog: FileDialog::new(),
            env_file_dialog: FileDialog::new(),
            material: openpbr::Material::default(),
            environment: Environment::default(),
            renders: Vec::new(),
            window: Window::Preview,
            error: None,
            model: None,
            config,
            yaw: 0.6,
            pitch: 0.4,
        }
    }

    fn camera(&self, model: &Model, width: f32, height: f32) -> path_tracer::Camera {
        let fov = 45f32.to_radians();
        let distance = model.radius / (fov * 0.5).sin() * 1.2;
        let direction = Vec3::new(
            self.yaw.cos() * self.pitch.cos(),
            self.pitch.sin(),
            self.yaw.sin() * self.pitch.cos(),
        );
        let position = model.center + direction * distance;

        let view = Mat4::look_at_rh(position, model.center, Vec3::Y);
        let aspect = (width / height).max(f32::MIN_POSITIVE);
        let near = (distance - model.radius).max(distance * 0.01);
        let far = distance + model.radius;
        let proj = Mat4::perspective_rh(fov, aspect, near, far);

        path_tracer::Camera {
            view,
            proj,
            position,
        }
    }

    fn poll_renders(&mut self, ctx: &egui::Context) {
        let mut any_in_progress = false;
        for render in &mut self.renders {
            match &render.content {
                RenderContent::InProgress { result, .. } if result.is_finished() => {}
                RenderContent::InProgress { .. } => {
                    any_in_progress = true;
                    continue;
                }
                RenderContent::Done { .. } => continue,
            }
            let old = std::mem::replace(
                &mut render.content,
                RenderContent::Done {
                    raw: image::Rgb32FImage::default(),
                    image: None,
                },
            );
            if let RenderContent::InProgress { result, .. } = old {
                let raw = result.join().unwrap_or_default();
                let image = tonemap_to_texture(ctx, &raw, &render.config);
                render.content = RenderContent::Done {
                    raw,
                    image: Some(image),
                };
            }
        }
        if any_in_progress {
            ctx.request_repaint();
        }
    }

    fn show_preview(&mut self, ui: &mut egui::Ui, model: &Arc<Model>) {
        let (rect, response) = ui.allocate_exact_size(ui.available_size(), egui::Sense::drag());

        let drag = response.drag_delta();
        self.yaw += drag.x * 0.01;
        self.pitch = (self.pitch + drag.y * 0.01).clamp(
            -std::f32::consts::FRAC_PI_2 + 0.01,
            std::f32::consts::FRAC_PI_2 - 0.01,
        );

        let camera = self.camera(model, rect.width(), rect.height());

        ui.painter().add(egui_wgpu::Callback::new_paint_callback(
            rect,
            SkyboxCallback {
                equirect: Arc::clone(&self.environment.equirect),
                proj: camera.proj,
                view: camera.view,
            },
        ));

        ui.painter().add(egui_wgpu::Callback::new_paint_callback(
            rect,
            ModelCallback {
                model: Arc::clone(model),
                proj: camera.proj,
                view: camera.view,
            },
        ));
    }
}

fn tonemap(raw: &image::Rgb32FImage) -> image::RgbaImage {
    let (width, height) = raw.dimensions();
    let pixels: Vec<_> = raw
        .pixels()
        .flat_map(|&image::Rgb(color)| {
            let color = Vec3::from_array(color);

            // Reinhard tone mapping then gamma correction.
            let mapped = color / (color + Vec3::ONE);
            let gamma = Vec3::new(
                mapped.x.powf(1.0 / 2.2),
                mapped.y.powf(1.0 / 2.2),
                mapped.z.powf(1.0 / 2.2),
            );

            let r = (gamma.x.clamp(0.0, 1.0) * 255.0) as u8;
            let g = (gamma.y.clamp(0.0, 1.0) * 255.0) as u8;
            let b = (gamma.z.clamp(0.0, 1.0) * 255.0) as u8;

            [r, g, b, 255u8]
        })
        .collect();
    image::RgbaImage::from_raw(width, height, pixels).expect("failed to tonemap image")
}

fn tonemap_to_texture(
    ctx: &egui::Context,
    raw: &image::Rgb32FImage,
    config: &path_tracer::Config,
) -> egui::TextureHandle {
    let pixels = tonemap(raw);
    let color_image =
        egui::ColorImage::from_rgba_unmultiplied([config.width, config.height], pixels.as_raw());

    let id = TEXTURE_COUNTER.fetch_add(1, Ordering::Relaxed);
    ctx.load_texture(
        format!("render_{id}"),
        color_image,
        egui::TextureOptions::LINEAR,
    )
}

fn show_pixel_inspector(
    ui: &mut egui::Ui,
    pointer: egui::Pos2,
    image_rect: egui::Rect,
    image_size: egui::Vec2,
    col: u32,
    row: u32,
    pixel: image::Rgb<f32>,
) {
    let painter = ui.painter();

    // Outline the exact pixel being sampled, snapped to the displayed grid.
    let pixel_size = image_rect.size() / image_size;
    let pixel_min = image_rect.min + egui::vec2(col as f32, row as f32) * pixel_size;
    let pixel_rect = egui::Rect::from_min_size(pixel_min, pixel_size).expand(1.0);
    painter.rect_stroke(
        pixel_rect,
        0.0,
        egui::Stroke::new(1.5, egui::Color32::WHITE),
        egui::StrokeKind::Outside,
    );
    painter.rect_stroke(
        pixel_rect,
        0.0,
        egui::Stroke::new(1.0, egui::Color32::BLACK),
        egui::StrokeKind::Inside,
    );

    let gamma = Vec3::new(
        pixel[0].powf(1.0 / 2.2),
        pixel[1].powf(1.0 / 2.2),
        pixel[2].powf(1.0 / 2.2),
    );
    let srgb = egui::Color32::from_rgb(
        (gamma.x.clamp(0.0, 1.0) * 255.0).round() as u8,
        (gamma.y.clamp(0.0, 1.0) * 255.0).round() as u8,
        (gamma.z.clamp(0.0, 1.0) * 255.0).round() as u8,
    );

    let swatch_size = 28.0;
    let padding = 8.0;
    let row_height = 16.0;
    let font = egui::FontId::monospace(12.0);

    let lines = [
        format!("x {col}, y {row}"),
        format!("hdr {:.3} {:.3} {:.3}", pixel[0], pixel[1], pixel[2]),
        format!("srgb #{:02x}{:02x}{:02x}", srgb.r(), srgb.g(), srgb.b()),
    ];

    let text_width = lines
        .iter()
        .map(|line| {
            painter
                .layout_no_wrap(line.clone(), font.clone(), egui::Color32::WHITE)
                .size()
                .x
        })
        .fold(0.0f32, f32::max);

    let card_size = egui::vec2(
        padding * 3.0 + swatch_size + text_width,
        padding * 2.0 + swatch_size.max(lines.len() as f32 * row_height),
    );

    // Anchor near the pointer but flip to the opposite side of whichever
    // screen edge it would otherwise overflow, so the card never covers the
    // cursor or gets clipped.
    let gap = 16.0;
    let screen = ui.clip_rect();
    let mut origin = pointer + egui::vec2(gap, gap);
    if origin.x + card_size.x > screen.right() {
        origin.x = pointer.x - gap - card_size.x;
    }
    if origin.y + card_size.y > screen.bottom() {
        origin.y = pointer.y - gap - card_size.y;
    }
    let card_rect = egui::Rect::from_min_size(origin, card_size);

    painter.rect_filled(card_rect, 6.0, egui::Color32::from_black_alpha(220));
    painter.rect_stroke(
        card_rect,
        6.0,
        egui::Stroke::new(1.0, egui::Color32::from_white_alpha(60)),
        egui::StrokeKind::Inside,
    );

    let swatch_rect = egui::Rect::from_min_size(
        card_rect.min + egui::vec2(padding, (card_size.y - swatch_size) * 0.5),
        egui::vec2(swatch_size, swatch_size),
    );
    painter.rect_filled(swatch_rect, 4.0, srgb);
    painter.rect_stroke(
        swatch_rect,
        4.0,
        egui::Stroke::new(1.0, egui::Color32::from_white_alpha(80)),
        egui::StrokeKind::Inside,
    );

    let text_origin = egui::pos2(
        swatch_rect.right() + padding,
        card_rect.min.y + (card_size.y - lines.len() as f32 * row_height) * 0.5,
    );
    for (i, line) in lines.iter().enumerate() {
        painter.text(
            text_origin + egui::vec2(0.0, i as f32 * row_height),
            egui::Align2::LEFT_TOP,
            line,
            font.clone(),
            egui::Color32::WHITE,
        );
    }
}

fn show_material_info(ui: &mut egui::Ui, m: &openpbr::Material) {
    let color_label = |ui: &mut egui::Ui, label: &str, c: Vec3| {
        ui.horizontal(|ui| {
            let color = egui::Color32::from_rgb(
                (c.x.clamp(0.0, 1.0) * 255.0) as u8,
                (c.y.clamp(0.0, 1.0) * 255.0) as u8,
                (c.z.clamp(0.0, 1.0) * 255.0) as u8,
            );
            ui.label(egui::RichText::new("■").color(color));
            ui.label(format!("{label}: ({:.2}, {:.2}, {:.2})", c.x, c.y, c.z));
        });
    };

    ui.collapsing("Base", |ui| {
        ui.label(format!("Weight: {:.2}", m.base_weight));
        color_label(ui, "Color", m.base_color);
        ui.label(format!(
            "Diffuse Roughness: {:.2}",
            m.base_diffuse_roughness
        ));
        ui.label(format!("Metalness: {:.2}", m.base_metalness));
    });

    ui.collapsing("Specular", |ui| {
        ui.label(format!("Weight: {:.2}", m.specular_weight));
        color_label(ui, "Color", m.specular_color);
        ui.label(format!("IOR: {:.2}", m.specular_ior));
        ui.label(format!("Roughness: {:.2}", m.specular_roughness));
        ui.label(format!(
            "Anisotropy: {:.2}",
            m.specular_roughness_anisotropy
        ));
        ui.label(format!("Rotation: {:.2}", m.specular_rotation));
    });

    ui.collapsing("Transmission", |ui| {
        ui.label(format!("Weight: {:.2}", m.transmission_weight));
        color_label(ui, "Color", m.transmission_color);
        ui.label(format!("Depth: {:.2}", m.transmission_depth));
        ui.label(format!(
            "Dispersion: {:.2}",
            m.transmission_dispersion_scale
        ));
        ui.label(format!(
            "Abbe Number: {:.2}",
            m.transmission_dispersion_abbe_number
        ));
    });

    ui.collapsing("Coat", |ui| {
        ui.label(format!("Weight: {:.2}", m.coat_weight));
        color_label(ui, "Color", m.coat_color);
        ui.label(format!("IOR: {:.2}", m.coat_ior));
        ui.label(format!("Roughness: {:.2}", m.coat_roughness));
        ui.label(format!("Anisotropy: {:.2}", m.coat_roughness_anisotropy));
        ui.label(format!("Rotation: {:.2}", m.coat_rotation));
        ui.label(format!("Darkening: {:.2}", m.coat_darkening));
    });

    ui.collapsing("Fuzz", |ui| {
        ui.label(format!("Weight: {:.2}", m.fuzz_weight));
        color_label(ui, "Color", m.fuzz_color);
        ui.label(format!("Roughness: {:.2}", m.fuzz_roughness));
    });

    ui.collapsing("Thin-Film", |ui| {
        ui.label(format!("Weight: {:.2}", m.thin_film_weight));
        ui.label(format!("Weight: {:.2}", m.thin_film_thickness));
        ui.label(format!("IOR: {:.2}", m.thin_film_ior));
    });
}

fn main() -> eframe::Result {
    env_logger::init();

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1024.0, 1024.0]),
        depth_buffer: 32,
        ..Default::default()
    };

    eframe::run_native(
        "Viewer",
        options,
        Box::new(|cc| Ok(Box::new(Viewer::new(cc)))),
    )
}

impl eframe::App for Viewer {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_renders(ui.ctx());

        egui::Panel::left("control_panel").show(ui, |ui| {
            ui.heading("Object");

            if ui.button("Load Object").clicked() {
                self.error = None;
                self.file_dialog.pick_file();
            }

            self.file_dialog.update(ui.ctx());

            if let Some(path) = self.file_dialog.take_picked() {
                let path = path.to_path_buf();

                if let Ok(file) = File::open(&path) {
                    match load_obj(BufReader::new(file)) {
                        Ok(obj) => self.model = Some(Arc::new(Model::from_obj(path.clone(), obj))),
                        Err(err) => self.error = Some(err.to_string()),
                    }
                }
            }

            if let Some(error) = &self.error {
                ui.label(format!("Failed to load obj: {error}"));
            }

            ui.separator();
            ui.heading("Environment");

            ui.horizontal(|ui| {
                if ui.button("Load Environment Map").clicked() {
                    self.error = None;
                    self.env_file_dialog.pick_file();
                }
                if ui.button("Reset to White").clicked() {
                    self.environment = Environment::default();
                }
            });

            let env_label = self
                .environment
                .path
                .as_ref()
                .and_then(|path| path.file_name())
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| "Default (white)".to_string());
            ui.label(format!("Environment: {env_label}"));

            self.env_file_dialog.update(ui.ctx());

            if let Some(path) = self.env_file_dialog.take_picked() {
                let path = path.to_path_buf();

                match image::open(&path) {
                    Ok(image) => {
                        self.environment = Environment {
                            equirect: Arc::new(image.into_rgb32f()),
                            path: Some(path),
                        };
                    }
                    Err(err) => self.error = Some(err.to_string()),
                }
            }

            ui.separator();
            ui.heading("Material");

            egui::ScrollArea::vertical().show(ui, |ui| {
                let m = &mut self.material;

                ui.collapsing("Base", |ui| {
                    ui.add(egui::Slider::new(&mut m.base_weight, 0.0..=1.0).text("Weight"));
                    ui.horizontal(|ui| {
                        let mut c = m.base_color.to_array();
                        ui.color_edit_button_rgb(&mut c);
                        ui.label("Color");
                        m.base_color = Vec3::from_array(c);
                    });
                    ui.add(
                        egui::Slider::new(&mut m.base_diffuse_roughness, 0.0..=1.0)
                            .text("Diffuse Roughness"),
                    );
                    ui.add(egui::Slider::new(&mut m.base_metalness, 0.0..=1.0).text("Metalness"));
                });

                ui.collapsing("Specular", |ui| {
                    ui.add(egui::Slider::new(&mut m.specular_weight, 0.0..=1.0).text("Weight"));
                    ui.horizontal(|ui| {
                        let mut c = m.specular_color.to_array();
                        ui.color_edit_button_rgb(&mut c);
                        ui.label("Color");
                        m.specular_color = Vec3::from_array(c);
                    });
                    ui.add(egui::Slider::new(&mut m.specular_ior, 1.0..=3.0).text("IOR"));
                    ui.add(
                        egui::Slider::new(&mut m.specular_roughness, 0.0..=1.0).text("Roughness"),
                    );
                    ui.add(
                        egui::Slider::new(&mut m.specular_roughness_anisotropy, 0.0..=1.0)
                            .text("Anisotropy"),
                    );
                    ui.add(egui::Slider::new(&mut m.specular_rotation, 0.0..=1.0).text("Rotation"));
                });

                ui.collapsing("Transmission", |ui| {
                    ui.add(egui::Slider::new(&mut m.transmission_weight, 0.0..=1.0).text("Weight"));
                    ui.horizontal(|ui| {
                        let mut c = m.transmission_color.to_array();
                        ui.color_edit_button_rgb(&mut c);
                        ui.label("Color");
                        m.transmission_color = Vec3::from_array(c);
                    });
                    ui.add(egui::Slider::new(&mut m.transmission_depth, 0.0..=10.0).text("Depth"));
                    ui.add(
                        egui::Slider::new(&mut m.transmission_dispersion_scale, 0.0..=5.0)
                            .text("Dispersion"),
                    );
                    ui.add(
                        egui::Slider::new(&mut m.transmission_dispersion_abbe_number, 10.0..=95.0)
                            .text("Abbe Number"),
                    );
                });

                ui.collapsing("Coat", |ui| {
                    ui.add(egui::Slider::new(&mut m.coat_weight, 0.0..=1.0).text("Weight"));
                    ui.horizontal(|ui| {
                        let mut c = m.coat_color.to_array();
                        ui.color_edit_button_rgb(&mut c);
                        ui.label("Color");
                        m.coat_color = Vec3::from_array(c);
                    });
                    ui.add(egui::Slider::new(&mut m.coat_ior, 1.0..=3.0).text("IOR"));
                    ui.add(egui::Slider::new(&mut m.coat_roughness, 0.0..=1.0).text("Roughness"));
                    ui.add(
                        egui::Slider::new(&mut m.coat_roughness_anisotropy, 0.0..=1.0)
                            .text("Anisotropy"),
                    );
                    ui.add(egui::Slider::new(&mut m.coat_rotation, 0.0..=1.0).text("Rotation"));
                    ui.add(egui::Slider::new(&mut m.coat_darkening, 0.0..=1.0).text("Darkening"));
                });

                ui.collapsing("Fuzz", |ui| {
                    ui.add(egui::Slider::new(&mut m.fuzz_weight, 0.0..=1.0).text("Weight"));
                    ui.horizontal(|ui| {
                        let mut c = m.fuzz_color.to_array();
                        ui.color_edit_button_rgb(&mut c);
                        ui.label("Color");
                        m.fuzz_color = Vec3::from_array(c);
                    });
                    ui.add(egui::Slider::new(&mut m.fuzz_roughness, 0.0..=1.0).text("Roughness"));
                });

                ui.collapsing("Thin-Film", |ui| {
                    ui.add(egui::Slider::new(&mut m.thin_film_weight, 0.0..=1.0).text("Weight"));
                    ui.add(
                        egui::Slider::new(&mut m.thin_film_thickness, 1.0..=5.0).text("Thickness"),
                    );
                    ui.add(egui::Slider::new(&mut m.thin_film_ior, 1.0..=3.0).text("IOR"));
                });

                ui.separator();
                ui.heading("Render");

                ui.collapsing("Settings", |ui| {
                    let c = &mut self.config;
                    ui.add(egui::Slider::new(&mut c.width, 64..=2048).text("Width"));
                    ui.add(egui::Slider::new(&mut c.height, 64..=2048).text("Height"));
                    ui.add(egui::Slider::new(&mut c.samples, 1..=256).text("Samples"));
                    ui.add(egui::Slider::new(&mut c.bounces, 1..=16).text("Bounces"));
                    ui.horizontal(|ui| {
                        ui.label("Implementation:");
                        ui.selectable_value(
                            &mut c.implementation,
                            path_tracer::Implementation::OpenPBR,
                            "OpenPBR",
                        );
                        ui.selectable_value(
                            &mut c.implementation,
                            path_tracer::Implementation::Oracle,
                            "Oracle",
                        );
                        ui.selectable_value(
                            &mut c.implementation,
                            path_tracer::Implementation::MonteCarloLayered,
                            "MC Layered",
                        );
                    });
                });

                if ui.button("Render").clicked()
                    && let Some(model) = self.model.clone()
                {
                    let progress = Progress::default();

                    let config = self.config.clone();
                    let material = self.material.clone();

                    let camera = self.camera(&model, config.width as f32, config.height as f32);

                    let light = path_tracer::DirectionalLight {
                        direction: light_direction(),
                        radiance: Vec3::splat(0.5),
                    };

                    let environment = Arc::clone(&self.environment.equirect);

                    self.renders.push(Render {
                        config: config.clone(),
                        material: material.clone(),
                        content: RenderContent::InProgress {
                            progress: progress.clone(),
                            result: thread::spawn(move || {
                                path_tracer::path_trace(
                                    config,
                                    camera,
                                    model,
                                    material,
                                    environment,
                                    light,
                                    progress,
                                )
                            }),
                        },
                    });
                }
            });
        });

        egui::Panel::top("top_bar").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.visuals_mut().button_frame = false;

                if ui
                    .selectable_label(self.window == Window::Preview, "Preview")
                    .clicked()
                {
                    self.window = Window::Preview;
                }

                for (index, _) in self.renders.iter().enumerate() {
                    if ui
                        .selectable_label(
                            self.window == Window::Render(index),
                            format!("Render {index}"),
                        )
                        .clicked()
                    {
                        self.window = Window::Render(index);
                    }
                }
            });
        });

        match self.window {
            Window::Preview => {
                if let Some(model) = self.model.clone() {
                    self.show_preview(ui, &model);
                } else {
                    ui.centered_and_justified(|ui| {
                        ui.label("Load an object to preview it.");
                    });
                }
            }
            Window::Render(index) => {
                egui::Panel::right("render_info")
                    .resizable(true)
                    .show(ui, |ui| {
                        egui::ScrollArea::vertical().show(ui, |ui| {
                            let render = &self.renders[index];
                            let c = &render.config;
                            ui.heading("Render Settings");
                            ui.label(format!("Size: {}×{}", c.width, c.height));
                            ui.label(format!("Samples: {}", c.samples));
                            ui.label(format!("Bounces: {}", c.bounces));
                            ui.label(format!(
                                "Implementation: {}",
                                match c.implementation {
                                    path_tracer::Implementation::OpenPBR => "OpenPBR",
                                    path_tracer::Implementation::Oracle => "Oracle",
                                    path_tracer::Implementation::MonteCarloLayered => "MC Layered",
                                }
                            ));
                            ui.separator();
                            ui.heading("Material");
                            show_material_info(ui, &render.material);
                        });
                    });

                match &self.renders[index].content {
                    RenderContent::InProgress { progress, .. } => {
                        if let Some(progress) = progress.get() {
                            ui.centered_and_justified(|ui| {
                                ui.heading(format!("{:.0}%", progress * 100.0));
                            });
                        }
                    }
                    RenderContent::Done { image, raw } => {
                        if let Some(texture) = image {
                            let available = ui.available_size();
                            let tex_size = texture.size_vec2();
                            let scale = (available.x / tex_size.x).min(available.y / tex_size.y);
                            let display_size = tex_size * scale;
                            let (rect, _) = ui.allocate_exact_size(available, egui::Sense::hover());
                            let image_rect =
                                egui::Rect::from_center_size(rect.center(), display_size);

                            ui.painter().image(
                                texture.id(),
                                image_rect,
                                egui::Rect::from_min_max(
                                    egui::pos2(0.0, 0.0),
                                    egui::pos2(1.0, 1.0),
                                ),
                                egui::Color32::WHITE,
                            );

                            if let Some(pointer) = ui.pointer_interact_pos()
                                && image_rect.contains(pointer)
                            {
                                let width = self.renders[index].config.width as u32;
                                let height = self.renders[index].config.height as u32;

                                let position = (pointer - image_rect.min) / image_rect.size();
                                let x = ((width as f32 * position.x) as u32).min(width - 1);
                                let y = ((height as f32 * position.y) as u32).min(height - 1);

                                if let Some(pixel) = raw.get_pixel_checked(x, y) {
                                    show_pixel_inspector(
                                        ui,
                                        pointer,
                                        image_rect,
                                        egui::vec2(width as f32, height as f32),
                                        x,
                                        y,
                                        *pixel,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

const SKYBOX_SHADER: &str = r#"
struct Uniforms {
    inverse_view: mat4x4<f32>,
    inverse_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var env_texture: texture_2d<f32>;
@group(0) @binding(2) var env_sampler: sampler;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

// A fullscreen triangle, so no vertex buffer is needed.
@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );

    var out: VertexOutput;
    out.ndc = positions[index];
    // Placed at the far plane so opaque geometry always draws over it.
    out.clip_position = vec4<f32>(out.ndc, 1.0, 1.0);
    return out;
}

const PI: f32 = 3.14159265358979323846;

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // Reconstructs the world space view ray, mirroring the CPU-side path tracer's camera_ray.
    let view_space_point = uniforms.inverse_proj * vec4<f32>(in.ndc.x, in.ndc.y, 1.0, 1.0);
    let direction = normalize((uniforms.inverse_view * vec4<f32>(view_space_point.xyz, 0.0)).xyz);

    // Mirrors direction_to_equirectangular_coordinates in environment.rs.
    let u = (atan2(direction.z, direction.x) + PI) / (2.0 * PI);
    let v = (PI / 2.0 - asin(clamp(direction.y, -1.0, 1.0))) / PI;

    let color = textureSampleLevel(env_texture, env_sampler, vec2<f32>(u, v), 0.0).rgb;
    return vec4<f32>(color, 1.0);
}
"#;

const SHADER: &str = r#"
struct Uniforms {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    light_dir_view: vec3<f32>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) view_position: vec3<f32>,
    @location(1) view_normal: vec3<f32>,
};

@vertex
fn vs_main(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
) -> VertexOutput {
    var out: VertexOutput;
    let view_position = uniforms.view * vec4<f32>(position, 1.0);
    out.view_position = view_position.xyz;
    out.view_normal = (uniforms.view * vec4<f32>(normal, 0.0)).xyz;
    out.clip_position = uniforms.proj * view_position;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let base_color = vec3<f32>(0.8, 0.8, 0.85);

    // Fall back to a flat (per-face) normal if the mesh has no vertex normals.
    var normal = in.view_normal;
    if (dot(normal, normal) < 1e-8) {
        normal = cross(dpdx(in.view_position), dpdy(in.view_position));
    }
    normal = normalize(normal);

    if (dot(normal, in.view_position) > 0.0) {
        normal = -normal;
    }

    let light = normalize(uniforms.light_dir_view);
    let view_dir = normalize(-in.view_position);
    let half = normalize(light + view_dir);
    let diffuse = max(dot(normal, light), 0.0);
    let specular = pow(max(dot(normal, half), 0.0), 32.0);

    let ambient = 0.15;
    let color = base_color * (ambient + 0.8 * diffuse) + vec3<f32>(0.3 * specular);
    return vec4<f32>(color, 1.0);
}
"#;
