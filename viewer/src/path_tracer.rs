use super::Model;
use crate::{Progress, bvh::Ray};
use std::{f32::consts::PI, sync::Arc};

use glam::{Mat4, Vec2, Vec3, Vec4};
use openpbr::{
    Bsdf, Material,
    math::SurfaceBasis,
    optics::{ChannelWeights, Channels},
};
use rand::RngExt;

#[allow(dead_code)]
pub struct DirectionalLight {
    /// Normalized direction pointing *toward* the light in world space.
    pub direction: Vec3,
    /// Emitted radiance.
    pub radiance: Vec3,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Implementation {
    OpenPBR,
    Oracle,
    MonteCarloLayered,
}

#[derive(Clone)]
pub struct Config {
    pub width: usize,
    pub height: usize,
    pub samples: usize,
    pub bounces: usize,
    pub implementation: Implementation,
}

pub struct Camera {
    pub view: Mat4,
    pub proj: Mat4,
    pub position: Vec3,
}

struct Constants {
    inverse_view: Mat4,
    inverse_proj: Mat4,
}

impl Constants {
    fn new(camera: &Camera) -> Self {
        Self {
            inverse_proj: camera.proj.inverse(),
            inverse_view: camera.view.inverse(),
        }
    }
}

struct PathState {
    accumulated: Vec3,
    throughput: Vec3,
    ray: Ray,
    channel: Channels,
    channel_weights: ChannelWeights,
}

fn sample_ndc(x: u32, y: u32, config: &Config, rng: &mut impl rand::Rng) -> Vec2 {
    let offset = Vec2::new(rng.random(), rng.random()) - 0.5;
    ((Vec2::new(x as f32, y as f32) + offset)
        / Vec2::new(config.width as f32, config.height as f32))
        * 2.0
        - 1.0
}

fn camera_ray(ndc: Vec2, camera: &Camera, constants: &Constants) -> Ray {
    let view_space_point = constants.inverse_proj * Vec4::new(ndc.x, -ndc.y, 1.0, 1.0);
    let direction = (constants.inverse_view * view_space_point.with_w(0.0))
        .truncate()
        .normalize();
    Ray {
        origin: camera.position,
        direction,
    }
}

fn material_to_oracle_inputs(m: &Material) -> openpbr_oracle::ResolvedInputs {
    let defaults = openpbr_oracle::ResolvedInputs::default();
    let spec_angle = m.specular_rotation * std::f32::consts::TAU;
    let coat_angle = m.coat_rotation * std::f32::consts::TAU;
    openpbr_oracle::ResolvedInputs {
        base_weight: m.base_weight,
        base_color: m.base_color.to_array(),
        base_diffuse_roughness: m.base_diffuse_roughness,
        base_metalness: m.base_metalness,
        specular_weight: m.specular_weight,
        specular_color: m.specular_color.to_array(),
        specular_roughness: m.specular_roughness,
        specular_roughness_anisotropy: m.specular_roughness_anisotropy,
        specular_ior: m.specular_ior,
        specular_anisotropy_rotation_cos_sin: [spec_angle.cos(), spec_angle.sin()],
        coat_weight: m.coat_weight,
        coat_color: m.coat_color.to_array(),
        coat_roughness: m.coat_roughness,
        coat_roughness_anisotropy: m.coat_roughness_anisotropy,
        coat_ior: m.coat_ior,
        coat_darkening: m.coat_darkening,
        coat_anisotropy_rotation_cos_sin: [coat_angle.cos(), coat_angle.sin()],
        fuzz_weight: m.fuzz_weight,
        fuzz_color: m.fuzz_color.to_array(),
        fuzz_roughness: m.fuzz_roughness,
        transmission_weight: m.transmission_weight,
        transmission_color: m.transmission_color.to_array(),
        transmission_depth: m.transmission_depth,
        thin_film_weight: m.thin_film_weight,
        thin_film_thickness: m.thin_film_thickness,
        thin_film_ior: m.thin_film_ior,
        transmission_dispersion_scale: m.transmission_dispersion_scale,
        transmission_dispersion_abbe_number: m.transmission_dispersion_abbe_number,
        ..defaults
    }
}

fn sample_equirectangular_in_direction(
    image: &image::Rgb32FImage,
    direction: Vec3,
) -> image::Rgb<f32> {
    let u = (direction.z.atan2(direction.x) + PI) / (2.0 * PI);
    let v = (PI / 2.0 - direction.y.asin()) / PI;
    image::imageops::sample_bilinear(image, u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)).unwrap()
}

fn next_bounce(
    path_state: &mut PathState,
    model: &Model,
    material: &Material,
    environment: &image::Rgb32FImage,
    _light: &DirectionalLight,
    implementation: Implementation,
    rng: &mut impl rand::Rng,
) -> bool {
    let Some(hit) = model.bvh.hit(&path_state.ray) else {
        let image::Rgb(radiance) =
            sample_equirectangular_in_direction(environment, path_state.ray.direction);
        path_state.accumulated += path_state.throughput
            * Vec3::from_array(radiance)
            * path_state.channel_weights.weight();
        return false;
    };

    let base_index = hit.index * 3;

    let i1 = model.obj.indices[base_index] as usize;
    let i2 = model.obj.indices[base_index + 1] as usize;
    let i3 = model.obj.indices[base_index + 2] as usize;

    let v1 = model.obj.vertices[i1];
    let v2 = model.obj.vertices[i2];
    let v3 = model.obj.vertices[i3];

    let barycentric = Vec3::new(1.0 - hit.u - hit.v, hit.u, hit.v);

    let position = Vec3::from(v1.position) * barycentric.x
        + Vec3::from(v2.position) * barycentric.y
        + Vec3::from(v3.position) * barycentric.z;

    let normal = (Vec3::from(v1.normal) * barycentric.x
        + Vec3::from(v2.normal) * barycentric.y
        + Vec3::from(v3.normal) * barycentric.z)
        .normalize();

    let basis = SurfaceBasis::any_with_normal(normal);
    let wo = basis.inverse_transform(-path_state.ray.direction);

    match implementation {
        Implementation::OpenPBR => {
            let bsdf = Bsdf::new(material, wo).in_channels(path_state.channel);

            /*
            let wi_light = basis.inverse_transform(light.direction);
            if wi_light.z > 0.0 {
                let shadow_ray = Ray {
                    origin: position + wi_light.dot(normal).signum() * normal * 1e-4,
                    direction: light.direction,
                };
                if model.bvh.hit(&shadow_ray).is_none() {
                    let direct = bsdf.eval(wi_light);
                    let nee = direct * wi_light.z * light.radiance;
                    path_state.accumulated += path_state.throughput * nee;
                }
            }
            */

            let Some(sample) = bsdf.sample(rng) else {
                return false;
            };

            let wi_world = basis.transform(sample.wi);
            path_state.throughput *= sample.throughput * sample.wi.z.abs() / sample.density;
            path_state.channel = sample.channel;
            path_state
                .channel_weights
                .scatter(sample.channel_densities, sample.density);
            path_state.ray = Ray {
                origin: position + wi_world.dot(normal).signum() * normal * 1e-4,
                direction: wi_world,
            };
        }
        Implementation::Oracle => {
            let inputs = material_to_oracle_inputs(material);
            let bsdf = openpbr_oracle::PreparedBsdf::prepare(
                &inputs,
                [1.0, 1.0, 1.0],
                openpbr_oracle::RGB_WAVELENGTHS_NM,
                openpbr_oracle::VACUUM_IOR,
                wo.to_array(),
            );

            /*
            let wi_light = basis.inverse_transform(light.direction);
            if wi_light.z > 0.0 {
                let shadow_ray = Ray {
                    origin: position + wi_light.dot(normal).signum() * normal * 1e-4,
                    direction: light.direction,
                };
                if model.bvh.hit(&shadow_ray).is_none() {
                    let direct = bsdf.eval(wi_light.into());
                    let nee =
                        (Vec3::from(direct.diffuse) + Vec3::from(direct.specular)) * light.radiance;
                    path_state.accumulated += path_state.throughput * nee;
                }
            }
            */

            let sample = bsdf.sample([
                rng.random::<f32>(),
                rng.random::<f32>(),
                rng.random::<f32>(),
            ]);

            if sample.pdf <= 0.0 || !sample.pdf.is_finite() {
                return false;
            }

            let wi = Vec3::from(sample.light_direction);
            let wi_world = basis.transform(wi);
            // `sample.weight` is already `f(wi, wo) * cos_theta / pdf` (the oracle's own pdf
            // cancellation), so it must be used directly rather than divided by `pdf` again.
            let weight = Vec3::from(sample.weight.diffuse) + Vec3::from(sample.weight.specular);
            path_state.throughput *= weight;
            path_state.ray = Ray {
                origin: position + wi_world.dot(normal).signum() * normal * 1e-4,
                direction: wi_world,
            };
        }
        Implementation::MonteCarloLayered => {
            let bsdf = openpbr::LayeredBsdf::new(material, wo);
            let Some(sample) = bsdf.sample(rng) else {
                return false;
            };

            let wi_world = basis.transform(sample.wi);
            // `sample.weight` already includes every bounce's `throughput * cos / density`, so it is
            // applied directly.
            path_state.throughput *= sample.weight;
            path_state.ray = Ray {
                origin: position + wi_world.dot(normal).signum() * normal * 1e-4,
                direction: wi_world,
            };
        }
    }

    true
}

fn integrate_pixel(
    x: u32,
    y: u32,
    config: &Config,
    constants: &Constants,
    camera: &Camera,
    model: &Model,
    material: &Material,
    environment: &image::Rgb32FImage,
    light: &DirectionalLight,
    rng: &mut impl rand::Rng,
) -> Vec3 {
    let mut accumulated = Vec3::ZERO;

    for _ in 0..config.samples {
        let ndc = sample_ndc(x, y, config, rng);
        let mut path_state = PathState {
            ray: camera_ray(ndc, camera, constants),
            accumulated: Vec3::ZERO,
            throughput: Vec3::ONE,
            channel: Channels::All,
            channel_weights: ChannelWeights::default(),
        };

        for _ in 0..config.bounces {
            if !next_bounce(
                &mut path_state,
                model,
                material,
                environment,
                light,
                config.implementation,
                rng,
            ) {
                break;
            }
        }

        accumulated += path_state.accumulated;
    }

    accumulated / config.samples as f32
}

pub fn path_trace(
    config: Config,
    camera: Camera,
    model: Arc<Model>,
    material: Material,
    environment: Arc<image::Rgb32FImage>,
    light: DirectionalLight,
    progress: Progress,
) -> image::Rgb32FImage {
    let constants = Constants::new(&camera);
    let mut rng = rand::rng();

    let size = config.width * config.height;
    let mut processed = 0;

    image::Rgb32FImage::from_fn(config.width as u32, config.height as u32, |x, y| {
        progress.set(processed as f32 / size as f32);
        processed += 1;

        image::Rgb::from(
            integrate_pixel(
                x,
                y,
                &config,
                &constants,
                &camera,
                &model,
                &material,
                &environment,
                &light,
                &mut rng,
            )
            .to_array(),
        )
    })
}
