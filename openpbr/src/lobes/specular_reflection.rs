use std::f32::consts::PI;

use glam::Vec3;

use super::{Lobe, LobeType};
use crate::fresnel;
use crate::lobes::layering::DielectricInterface;
use crate::math::{LocalRotation, SphericalCoordinates};
use crate::microfacet::{self, Microfacet};
use crate::{Sample, Sampler};

/// The specular reflection lobe.
///
/// The lobe is more or less the standard PBR implementation of dielectric materials, although
/// it also accounts the possibility of a coat layer above it.
#[derive(Clone, Copy, Debug)]
pub struct SpecularReflection {
    /// The dielectric interface this lobe reflects off, already accounting for any medium above.
    pub interface: DielectricInterface,
    /// Relative IOR seen by externally incident light. This differs from `interface.ior` (which
    /// governs internally incident light) only where a coat blend or the `specular_weight` remap
    /// has broken the interface's reciprocity.
    pub external_ior: f32,
    /// The color of the specular highlights.
    pub specular_color: Vec3,
    /// The roughness of the micrfacets.
    pub roughness: f32,
    /// The anisoptropy of the microfacets.
    pub roughness_anisotropy: f32,
    /// The rotation of the microfacets in percentage. That is, they are rotated rotated aroud
    /// the normal by angle `2 * PI * rotation`. Only relevant if `roughness_anisotropy > 0`.
    pub rotation: f32,
}

impl SpecularReflection {
    /// Fresnel reflectance at the interface for a ray incident from the given side.
    fn fresnel(&self, from_outside: bool, cos_theta: f32) -> f32 {
        if from_outside {
            fresnel::dielectric(
                self.external_ior,
                self.interface.refracted_cos_theta(cos_theta),
            )
        } else {
            fresnel::dielectric(self.interface.relative_ior(false), cos_theta)
        }
    }

    fn brdf_and_density(
        &self,
        microfacet: &Microfacet,
        wo: Vec3,
        wi: Vec3,
        microfacet_normal: Vec3,
    ) -> (Vec3, f32) {
        let cos_theta = wo.dot(microfacet_normal).abs();
        let fresnel = self.fresnel(wo.is_in_upper_hemisphere(), cos_theta);
        let (brdf, density) = microfacet::torrance_sparrow(
            microfacet,
            wo,
            wi,
            microfacet_normal,
            Vec3::splat(fresnel),
        );
        (brdf * self.specular_color, density)
    }
}

impl Lobe for SpecularReflection {
    fn eval(&self, wo: Vec3, wi: Vec3) -> Vec3 {
        if !wo.is_in_same_hemisphere(&wi) || self.interface.is_degenerate() {
            return Vec3::ZERO;
        }

        let microfacet = Microfacet::new(self.roughness, self.roughness_anisotropy);

        let rotation = LocalRotation::new(2.0 * PI * self.rotation);
        let wo = rotation.rotate(wo);
        let wi = rotation.rotate(wi);

        let microfacet_normal = (wo + wi).normalize();

        if wo.dot(microfacet_normal) * wo.cos_theta() < 0.0
            || wi.dot(microfacet_normal) * wi.cos_theta() < 0.0
        {
            return Vec3::ZERO;
        }

        let (brdf, _) = self.brdf_and_density(&microfacet, wo, wi, microfacet_normal);

        brdf
    }

    fn sample<S: Sampler>(&self, rng: &mut S, wo: Vec3) -> Option<Sample> {
        if self.interface.is_degenerate() {
            return None;
        }

        let microfacet = Microfacet::new(self.roughness, self.roughness_anisotropy);

        let rotation = LocalRotation::new(2.0 * PI * self.rotation);
        let wo = rotation.rotate(wo);

        let microfacet_normal = if wo.is_in_upper_hemisphere() {
            microfacet.sample(wo, rng.next_vec2())
        } else {
            microfacet
                .sample(wo.flip_hemisphere(), rng.next_vec2())
                .flip_hemisphere()
        };

        let wi = -wo.reflect(microfacet_normal);
        if !wo.is_in_same_hemisphere(&wi) {
            return None;
        }

        let (brdf, density) = self.brdf_and_density(&microfacet, wo, wi, microfacet_normal);

        Some(Sample {
            lobe_type: LobeType::SpecularReflection,
            throughput: brdf,
            wi: rotation.inverse_rotate(wi),
            density,
        })
    }

    fn density(&self, wo: Vec3, wi: Vec3) -> f32 {
        if !wo.is_in_same_hemisphere(&wi) || self.interface.is_degenerate() {
            return 0.0;
        }

        let microfacet = Microfacet::new(self.roughness, self.roughness_anisotropy);

        let rotation = LocalRotation::new(2.0 * PI * self.rotation);
        let wo = rotation.rotate(wo);
        let wi = rotation.rotate(wi);

        let (_, density) = self.brdf_and_density(&microfacet, wo, wi, (wo + wi).normalize());

        density
    }

    fn estimate_directional_albedo(&self, wo: Vec3) -> Vec3 {
        if self.interface.is_degenerate() {
            return Vec3::ZERO;
        }

        let cos_theta = wo.cos_theta().abs();
        let fresnel = self.fresnel(wo.is_in_upper_hemisphere(), cos_theta);

        self.specular_color * fresnel
    }
}
