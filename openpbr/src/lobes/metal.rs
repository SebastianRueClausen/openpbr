#[cfg(not(feature = "std"))]
use num_traits::Float;

use core::f32::consts::PI;

use glam::Vec3;

use super::{Lobe, LobeType, Sample};
use crate::consts::DENSITY_EPSILON;
use crate::math::{LocalRotation, SphericalCoordinates};
use crate::microfacet::{self, Microfacet};
use crate::optics::{Channels, Ior};
use crate::thin_film::ThinFilm;
use crate::{Material, Sampler};

/// F82-tint Schlick model. OpenPBR Eq. (30).
fn reflectance(cos_theta: f32, f0: Vec3, tint: Vec3) -> Vec3 {
    fn schlick(f0: Vec3, cos_theta: f32) -> Vec3 {
        let t = (1.0 - cos_theta).max(0.0);
        f0 + (Vec3::ONE - f0) * t.powi(5)
    }

    const MU_BAR: f32 = 1.0 / 7.0;
    let denom = MU_BAR * (1.0 - MU_BAR).powi(6);
    let fresnel = schlick(f0, cos_theta)
        - cos_theta * (1.0 - cos_theta).powi(6) * (Vec3::ONE - tint) * schlick(f0, MU_BAR) / denom;
    fresnel.clamp(Vec3::ZERO, Vec3::ONE)
}

fn brdf_and_density(
    microfacet: &Microfacet,
    microfacet_normal: Vec3,
    wo: Vec3,
    wi: Vec3,
    f0: Vec3,
    tint: Vec3,
    thin_film: &ThinFilm,
    outer_ior: Ior,
) -> (Vec3, f32) {
    let cos_theta = wo.dot(microfacet_normal).abs();
    let fresnel = thin_film.blend_metal(
        reflectance(cos_theta, f0, tint),
        cos_theta,
        outer_ior,
        f0,
        tint,
    );
    microfacet::torrance_sparrow(microfacet, wo, wi, microfacet_normal, fresnel)
}

/// The metal lobe.
///
/// It's a specular lobe with the F82 fresnel model. It takes `base_color` at normal incidence
/// and `specular_color` at incident angles.
///
/// Like the other base lobes, it may sit below a coat. Rather than model the coat as a separate
/// scattering event, the coat's refraction is folded into `outer_ior`.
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
    /// Thin-film iridescence sitting on top of the metal's own Fresnel reflectance.
    pub thin_film: ThinFilm,
    /// Absolute IOR of the medium above the metal surface: vacuum, or blended towards the coat's
    /// IOR by `coat_weight` if a coat is present.
    pub outer_ior: Ior,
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

        let (brdf, _) = brdf_and_density(
            &microfacet,
            microfacet_normal,
            wo,
            wi,
            f0,
            tint,
            &self.thin_film,
            self.outer_ior,
        );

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
        let (brdf, density) = brdf_and_density(
            &microfacet,
            microfacet_normal,
            wo,
            wi,
            f0,
            tint,
            &self.thin_film,
            self.outer_ior,
        );

        Some(Sample {
            lobe_type: LobeType::Metal,
            throughput: brdf,
            wi: rotation.inverse_rotate(wi),
            density,
            channel_densities: Vec3::splat(density),
            channel: Channels::All,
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
        let (_, density) = brdf_and_density(
            &microfacet,
            microfacet_normal,
            wo,
            wi,
            f0,
            tint,
            &self.thin_film,
            self.outer_ior,
        );

        density
    }

    fn estimate_directional_albedo(&self, wo: Vec3) -> Vec3 {
        if !wo.is_in_upper_hemisphere() {
            return Vec3::ZERO;
        }

        let (f0, tint) = self.f0_tint();
        let cos_theta = wo.cos_theta().abs();
        self.thin_film.blend_metal(
            reflectance(cos_theta, f0, tint),
            cos_theta,
            self.outer_ior,
            f0,
            tint,
        )
    }
}

impl From<&Material> for Metal {
    fn from(material: &Material) -> Self {
        Self {
            base_weight: material.base_weight,
            base_color: material.base_color,
            specular_weight: material.specular_weight,
            specular_color: material.specular_color,
            roughness: material.specular_roughness,
            roughness_anisotropy: material.specular_roughness_anisotropy,
            rotation: material.specular_rotation,
            thin_film: ThinFilm::new(
                material.thin_film_weight,
                material.thin_film_thickness,
                Ior(material.thin_film_ior),
            ),
            outer_ior: Ior::VACUUM.blend(Ior(material.coat_ior), material.coat_weight),
        }
    }
}
