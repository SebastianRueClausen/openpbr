use std::f32::consts::PI;

use glam::Vec3;

use super::{Lobe, LobeType, Sample};
use crate::Sampler;
use crate::consts::DENOM_TOLERANCE;
use crate::fresnel;
use crate::lobes::layering::DielectricInterface;
use crate::math::{LocalRotation, SphericalCoordinates};
use crate::microfacet::Microfacet;

fn tint(transmission_color: Vec3, transmission_depth: f32) -> Vec3 {
    if transmission_depth == 0.0 {
        transmission_color
    } else {
        Vec3::ONE
    }
}

// Recover the generalized half-vector, i.e. the microfacet normal that would have refracted `wo`
// into `wi`. Returns `None` if `wi` could not have come from a valid refraction of `wo` through
// any microfacet.
fn microfacet_normal(wo: Vec3, wi: Vec3, ior: f32) -> Option<Vec3> {
    if wo.cos_theta() == 0.0 || wi.cos_theta() == 0.0 {
        return None;
    }

    let etap = 1.0 / ior;
    let normal = (wi * etap + wo).try_normalize()?;
    let normal = if normal.cos_theta() < 0.0 {
        -normal
    } else {
        normal
    };

    // Discard backfacing microfacets. A half-vector that isn't on the same side as both `wo`
    // and `wi` could not actually have produced this refraction.
    if normal.dot(wi) * wi.cos_theta() < 0.0 || normal.dot(wo) * wo.cos_theta() < 0.0 {
        return None;
    }

    Some(normal)
}

fn bsdf_and_density(
    microfacet: &Microfacet,
    microfacet_normal: Vec3,
    wo: Vec3,
    wi: Vec3,
    ior: f32,
    transmission_color: Vec3,
    transmission_depth: f32,
) -> (Vec3, f32) {
    let wo_dot_normal = wo.dot(microfacet_normal);
    let wi_dot_normal = wi.dot(microfacet_normal);

    let distribution = microfacet.distribution(microfacet_normal);
    let microfacet_density = distribution * microfacet.masking(wo) * wo_dot_normal.max(0.0)
        / wo.cos_theta().abs().max(DENOM_TOLERANCE);

    let denom = (wi_dot_normal + wo_dot_normal * ior)
        .powi(2)
        .max(DENOM_TOLERANCE);
    let density = microfacet_density * wi_dot_normal.abs() / denom;

    let fresnel = fresnel::dielectric(1.0 / ior, wo_dot_normal.abs());
    let transmission = (1.0 - fresnel).clamp(0.0, 1.0);
    let visibility = microfacet.visibility(wo, wi);

    let cos_product = (wi.cos_theta() * wo.cos_theta()).abs().max(DENOM_TOLERANCE);
    let btdf = transmission
        * distribution
        * visibility
        * (wi_dot_normal * wo_dot_normal / (cos_product * denom)).abs();

    (btdf * tint(transmission_color, transmission_depth), density)
}

/// The specular transmission lobe.
///
/// It's a standard specular transmission lobe as described by "Microfacet Models for Refraction
/// through Rough Surfaces" by Bruce Walter, et al. (2007).
///
/// This scatters at the same physical [`DielectricInterface`] as [`super::SpecularReflection`], so
/// when a coat sits above it the interface's index is the coat-adjusted *effective* IOR (OpenPBR
/// Eq. 60) rather than the raw material IOR — keeping refraction consistent with the reflection off
/// the same surface. The coupling is resolved in [`crate::lobes::layering`]; the lobe itself is
/// coat-agnostic.
#[derive(Clone, Copy, Debug)]
pub struct SpecularTransmission {
    /// The dielectric interface this lobe refracts through, shared with the reflection lobe.
    pub interface: DielectricInterface,
    /// The tint of refracted light. Only relevant if `transmission_color != 0.0`.
    pub transmission_color: Vec3,
    /// The depth that white light reaches before refracting. If it's zero, then the refracted
    /// light is untinted. For any other values it's tinted by `transmission_color`.
    pub transmission_depth: f32,
    /// The roughness of the micrfacets.
    pub roughness: f32,
    /// The anisoptropy of the microfacets.
    pub roughness_anisotropy: f32,
    /// The rotation of the microfacets in percentage. That is, they are rotated rotated aroud
    /// the normal by angle `2 * PI * rotation`. Only relevant if `roughness_anisotropy > 0`.
    pub rotation: f32,
}

impl SpecularTransmission {
    // Index of refraction (n_i / n_t) for the refraction routines, depending on whether the ray is
    // entering or leaving the surface.
    fn ior(&self, wo: Vec3) -> f32 {
        1.0 / self.interface.relative_ior(wo.is_in_upper_hemisphere())
    }
}

impl Lobe for SpecularTransmission {
    fn eval(&self, wo: Vec3, wi: Vec3) -> Vec3 {
        if wo.is_in_same_hemisphere(&wi) {
            return Vec3::ZERO;
        }

        let ior = self.ior(wo);

        let rotation = LocalRotation::new(2.0 * PI * self.rotation);
        let wo = rotation.rotate(wo);
        let wi = rotation.rotate(wi);

        let Some(microfacet_normal) = microfacet_normal(wo, wi, ior) else {
            return Vec3::ZERO;
        };

        let microfacet = Microfacet::new(self.roughness, self.roughness_anisotropy);
        let (btdf, _) = bsdf_and_density(
            &microfacet,
            microfacet_normal,
            wo,
            wi,
            ior,
            self.transmission_color,
            self.transmission_depth,
        );

        btdf
    }

    fn sample<S: Sampler>(&self, rng: &mut S, wo: Vec3) -> Option<Sample> {
        let ior = self.ior(wo);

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

        let wi = (-wo).refract(microfacet_normal, ior).try_normalize()?;
        let (btdf, density) = bsdf_and_density(
            &microfacet,
            microfacet_normal,
            wo,
            wi,
            ior,
            self.transmission_color,
            self.transmission_depth,
        );

        Some(Sample {
            lobe_type: LobeType::SpecularTransmission,
            throughput: btdf,
            wi: rotation.inverse_rotate(wi),
            density,
        })
    }

    fn density(&self, wo: Vec3, wi: Vec3) -> f32 {
        if wo.is_in_same_hemisphere(&wi) {
            return 0.0;
        }

        let ior = self.ior(wo);

        let rotation = LocalRotation::new(2.0 * PI * self.rotation);
        let wo = rotation.rotate(wo);
        let wi = rotation.rotate(wi);

        let Some(microfacet_normal) = microfacet_normal(wo, wi, ior) else {
            return 0.0;
        };

        let microfacet = Microfacet::new(self.roughness, self.roughness_anisotropy);
        let (_, density) = bsdf_and_density(
            &microfacet,
            microfacet_normal,
            wo,
            wi,
            ior,
            self.transmission_color,
            self.transmission_depth,
        );

        density
    }

    fn estimate_directional_albedo(&self, wo: Vec3) -> Vec3 {
        let ior = self.ior(wo);
        let cos_theta = wo.cos_theta().abs();
        let transmittance = (1.0 - fresnel::dielectric(1.0 / ior, cos_theta)).clamp(0.0, 1.0);
        tint(self.transmission_color, self.transmission_depth) * transmittance
    }
}
