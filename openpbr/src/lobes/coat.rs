use crate::{
    Sampler,
    material::Material,
    math::{LocalRotation, SphericalCoordinates},
    microfacet::{self, Microfacet},
    optics::{Channels, Ior},
};
use glam::Vec3;
use core::f32::consts::PI;

use super::{Lobe, LobeType, Sample};

fn brdf_and_density(
    microfacet: &Microfacet,
    wo: Vec3,
    wi: Vec3,
    microfacet_normal: Vec3,
    ior: Ior,
) -> (Vec3, f32) {
    let fresnel = Vec3::splat(ior.reflectance(wo.dot(microfacet_normal).abs()));
    microfacet::torrance_sparrow(microfacet, wo, wi, microfacet_normal, fresnel)
}

/// The coat lobe.
///
/// This is essentially just a standard specular dielectric surface. Any tint must be applied
/// after the fact.
#[derive(Clone, Copy, Debug)]
pub struct Coat {
    /// The index of refraction.
    pub ior: Ior,
    /// The microfacet roughness.
    pub roughness: f32,
    /// The anisotropy of the microfacets.
    pub roughness_anisotropy: f32,
    /// The rotation of the microfacets in percentage. That is, they are rotated rotated aroud
    /// the normal by angle `2 * PI * rotation`. Only relevant if `roughness_anisotropy > 0`.
    pub rotation: f32,
}

impl From<&Material> for Coat {
    fn from(m: &Material) -> Self {
        Self {
            ior: Ior(m.coat_ior),
            roughness: m.coat_roughness,
            roughness_anisotropy: m.coat_roughness_anisotropy,
            rotation: m.coat_rotation,
        }
    }
}

impl Coat {
    fn ior(&self, wi: Vec3) -> Ior {
        self.ior.relative(wi.is_in_upper_hemisphere())
    }

    fn wo_is_valid(&self, wo: Vec3) -> bool {
        wo.is_in_upper_hemisphere() && !self.ior(wo).is_degenerate()
    }
}

impl Lobe for Coat {
    fn eval(&self, wo: Vec3, wi: Vec3) -> Vec3 {
        if !wo.is_in_same_hemisphere(&wi) {
            return Vec3::ZERO;
        }

        let ior = self.ior(wo);
        if ior.is_degenerate() {
            return Vec3::ZERO;
        }

        let microfacet = Microfacet::new(self.roughness, self.roughness_anisotropy);
        let rotation = LocalRotation::new(2.0 * PI * self.rotation);

        let (brdf, _) = brdf_and_density(
            &microfacet,
            rotation.rotate(wo),
            rotation.rotate(wi),
            (wi + wo).normalize(),
            ior,
        );

        brdf
    }

    fn sample<S: Sampler>(&self, rng: &mut S, wo: Vec3) -> Option<Sample> {
        if !self.wo_is_valid(wo) {
            return None;
        }

        let microfacet = Microfacet::new(self.roughness, self.roughness_anisotropy);
        let rotation = LocalRotation::new(2.0 * PI * self.rotation);

        let wo = rotation.rotate(wo);

        if !wo.is_in_upper_hemisphere() {
            return None;
        }

        let microfacet_normal = microfacet.sample(wo, rng.next_vec2());

        let wi = -wo.reflect(microfacet_normal);
        if !wo.is_in_same_hemisphere(&wi) {
            return None;
        }

        let ior = self.ior(wo);
        let (brdf, density) = brdf_and_density(&microfacet, wo, wi, microfacet_normal, ior);

        Some(Sample {
            lobe_type: LobeType::Coat,
            throughput: brdf,
            wi: rotation.inverse_rotate(wi),
            density,
            channel_densities: Vec3::splat(density),
            channel: Channels::All,
        })
    }

    fn density(&self, wo: Vec3, wi: Vec3) -> f32 {
        if !wo.is_in_same_hemisphere(&wi) || !self.wo_is_valid(wo) {
            return 0.0;
        }

        let microfacet = Microfacet::new(self.roughness, self.roughness_anisotropy);

        let rotation = LocalRotation::new(2.0 * PI * self.rotation);

        let (_, density) = brdf_and_density(
            &microfacet,
            rotation.rotate(wo),
            rotation.rotate(wi),
            (wi + wo).normalize(),
            self.ior(wo),
        );

        density
    }

    fn estimate_directional_albedo(&self, wo: Vec3) -> Vec3 {
        if !self.wo_is_valid(wo) {
            return Vec3::ZERO;
        }

        Vec3::splat(self.ior(wo).reflectance(wo.cos_theta().abs()))
    }
}
