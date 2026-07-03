use std::f32::consts::PI;

use glam::Vec3;

use super::{Lobe, LobeType, Sample};
use crate::consts::DENSITY_EPSILON;
use crate::fresnel;
use crate::math::{LocalRotation, SphericalCoordinates};
use crate::microfacet::{self, Microfacet};
use crate::{Material, Sampler};

fn brdf_and_density(
    microfacet: &Microfacet,
    microfacet_normal: Vec3,
    wo: Vec3,
    wi: Vec3,
    f0: Vec3,
    tint: Vec3,
) -> (Vec3, f32) {
    let fresnel = fresnel::metal(wo.dot(microfacet_normal).abs(), f0, tint);
    microfacet::torrance_sparrow(microfacet, wo, wi, microfacet_normal, fresnel)
}

/// The metal lobe.
///
/// It's a specular lobe with the F82 fresnel model. It takes `base_color` at normal incidence
/// and `specular_color` at incident angles.
#[derive(Clone, Copy, Debug)]
pub struct Metal {
    /// Weighs albedo at normal incidence.
    pub base_weight: f32,
    /// The tint at normal incidence.
    pub base_color: Vec3,
    /// Weighs albedo of the fresnel effect.
    pub specular_weight: f32,
    /// Tints the specular highlights.
    pub specular_color: Vec3,
    /// The roughness of the micrfacets.
    pub roughness: f32,
    /// The anisoptropy of the microfacets.
    pub roughness_anisotropy: f32,
    /// The rotation of the microfacets in percentage. That is, they are rotated rotated aroud
    /// the normal by angle `2 * PI * rotation`. Only relevant if `roughness_anisotropy > 0`.
    pub rotation: f32,
}

impl From<&Material> for Metal {
    fn from(m: &Material) -> Self {
        Self {
            base_weight: m.base_weight,
            base_color: m.base_color,
            specular_weight: m.specular_weight,
            specular_color: m.specular_color,
            roughness: m.specular_roughness,
            roughness_anisotropy: m.specular_roughness_anisotropy,
            rotation: m.specular_rotation,
        }
    }
}

impl Metal {
    fn f0_tint(&self) -> (Vec3, Vec3) {
        let f0 = self.base_weight * self.base_color;
        let tint = self.specular_weight * self.specular_color;
        (f0, tint)
    }
}

impl Lobe for Metal {
    fn eval(&self, wo: Vec3, wi: Vec3) -> Vec3 {
        if !wo.is_in_upper_hemisphere() || !wi.is_in_upper_hemisphere() {
            return Vec3::ZERO;
        }

        let microfacet = Microfacet::new(self.roughness, self.roughness_anisotropy);

        let rotation = LocalRotation::new(2.0 * PI * self.rotation);
        let wo = rotation.rotate(wo);
        let wi = rotation.rotate(wi);

        let microfacet_normal = (wo + wi).normalize();
        let (f0, tint) = self.f0_tint();

        let (brdf, _) = brdf_and_density(&microfacet, microfacet_normal, wo, wi, f0, tint);

        brdf
    }

    fn sample<S: Sampler>(&self, rng: &mut S, wo: Vec3) -> Option<Sample> {
        if !wo.is_in_upper_hemisphere() {
            return None;
        }

        let microfacet = Microfacet::new(self.roughness, self.roughness_anisotropy);

        let rotation = LocalRotation::new(2.0 * PI * self.rotation);
        let wo = rotation.rotate(wo);
        let microfacet_normal = microfacet.sample(wo, rng.next_vec2());
        let wi = -wo.reflect(microfacet_normal);

        if !wo.is_in_same_hemisphere(&wi) {
            return None;
        }

        let (f0, tint) = self.f0_tint();
        let (brdf, density) = brdf_and_density(&microfacet, microfacet_normal, wo, wi, f0, tint);

        Some(Sample {
            lobe_type: LobeType::Metal,
            throughput: brdf,
            wi: rotation.inverse_rotate(wi),
            density,
        })
    }

    fn density(&self, wo: Vec3, wi: Vec3) -> f32 {
        if !wo.is_in_upper_hemisphere() || !wi.is_in_upper_hemisphere() {
            return DENSITY_EPSILON;
        }

        let microfacet = Microfacet::new(self.roughness, self.roughness_anisotropy);

        let rotation = LocalRotation::new(2.0 * PI * self.rotation);
        let wo = rotation.rotate(wo);
        let wi = rotation.rotate(wi);

        let microfacet_normal = (wo + wi).normalize();
        let (f0, tint) = self.f0_tint();
        let (_, density) = brdf_and_density(&microfacet, microfacet_normal, wo, wi, f0, tint);

        density
    }

    fn estimate_directional_albedo(&self, wo: Vec3) -> Vec3 {
        if !wo.is_in_upper_hemisphere() {
            return Vec3::ZERO;
        }

        let (f0, tint) = self.f0_tint();
        fresnel::metal(wo.cos_theta().abs(), f0, tint)
    }
}
