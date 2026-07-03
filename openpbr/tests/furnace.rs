//! White furnace test: a fully white, non-specular diffuse surface must reflect exactly as much
//! light as it receives, i.e. `Bsdf::sample` should have a Monte Carlo estimate of directional
//! albedo of exactly 1 at every view angle.

use glam::Vec3;
use openpbr::{material::Material, Bsdf};

fn estimate_directional_albedo(material: &Material, cos_wo: f32, samples: usize) -> Vec3 {
    let wo = Vec3::new((1.0 - cos_wo * cos_wo).sqrt(), 0.0, cos_wo);
    let bsdf = Bsdf::new(material, wo);
    let mut rng = rand::rng();

    let mut sum = Vec3::ZERO;
    for _ in 0..samples {
        if let Some(sample) = bsdf.sample(wo, &mut rng) {
            sum += sample.throughput.total() * sample.wi.z.abs() / sample.density;
        }
    }

    sum / samples as f32
}

#[test]
fn white_diffuse_furnace_test() {
    let material = Material {
        base_color: Vec3::ONE,
        specular_weight: 0.0,
        ..Material::default()
    };

    for cos_wo in [0.1, 0.3, 0.5, 0.7, 0.9, 1.0] {
        let albedo = estimate_directional_albedo(&material, cos_wo, 200_000);
        assert!(
            albedo.abs_diff_eq(Vec3::ONE, 3e-2),
            "cos_wo = {cos_wo}: expected albedo close to 1, got {albedo:?}",
        );
    }
}
