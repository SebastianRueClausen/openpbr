use crate::Material;
use crate::consts::{DENOM_TOLERANCE, IOR_EPSILON};
use crate::fresnel;
use crate::lobes::{Diffuse, Metal, SpecularReflection, SpecularTransmission};

/// A smooth dielectric interface between the base substrate and a dielectric medium above it,
/// for instance a coat or air.
#[derive(Clone, Copy, Debug)]
pub struct DielectricInterface {
    /// Relative IOR (n_t / n_i) across the interface, as seen from outside any medium above it.
    pub ior: f32,
    /// IOR of the medium directly above the interface, or `1.0` if nothing sits above it. Used to
    /// refract the incidence angle before Fresnel is evaluated (OpenPBR Eq. 75).
    pub outer_ior: f32,
}

impl DielectricInterface {
    /// Relative IOR (n_t / n_i) seen by a ray incident from the given side of the interface.
    pub fn relative_ior(&self, from_outside: bool) -> f32 {
        if from_outside {
            self.ior
        } else {
            1.0 / self.ior
        }
    }

    /// Cosine of the incidence angle after the medium above refracts the ray. OpenPBR Eq. (75).
    /// With nothing above (`outer_ior == 1.0`) this is the identity.
    pub fn refracted_cos_theta(&self, cos_theta: f32) -> f32 {
        fresnel::refracted_cos_theta(cos_theta, self.outer_ior)
    }

    pub fn is_degenerate(&self) -> bool {
        (self.ior - 1.0).abs() < IOR_EPSILON
    }
}

/// IOR of the coat medium sitting directly above the base substrate, or `1.0` when there is no
/// coat. The coat's index is blended in by its weight. OpenPBR Eq. (75).
fn effective_coat_ior(material: &Material) -> f32 {
    1.0 + material.coat_weight * (material.coat_ior - 1.0)
}

/// Computes the effective specular IOR as seen from outside the coat layer. OpenPBR Eq. (60).
///
/// The coat sits above the specular interface, so light refracts through it before reaching the
/// specular layer. This makes the specular surface appear less refractive from the outside.
pub(crate) fn effective_specular_ior(specular_ior: f32, coat_ior: f32, coat_weight: f32) -> f32 {
    specular_ior / (1.0 + coat_weight * (coat_ior - 1.0))
}

/// Converts specular weight to an IOR ratio that produces the correct Fresnel at normal
/// incidence. OpenPBR Eq. (26).
///
/// In other words, since `specular_weight` is an artistic property as opposed to a physical
/// property, this finds the IOR ratio that would produce the reflectance corresponding to
/// `specular_weight`.
fn specular_ior_ratio(
    specular_ior: f32,
    coat_ior: f32,
    coat_weight: f32,
    specular_weight: f32,
) -> f32 {
    let ior = effective_specular_ior(specular_ior, coat_ior, coat_weight);
    let f0 = fresnel::f0_from_ior(ior);
    let clamped_weight = specular_weight.clamp(0.0, 1.0 / f0.max(DENOM_TOLERANCE));
    let epsilon = (ior - 1.0).signum() * (clamped_weight * f0).sqrt();
    (1.0 + epsilon) / (1.0 - epsilon).max(DENOM_TOLERANCE)
}

pub(crate) fn specular_reflection(material: &Material) -> SpecularReflection {
    let ior_ratio = specular_ior_ratio(
        material.specular_ior,
        material.coat_ior,
        material.coat_weight,
        material.specular_weight,
    );
    SpecularReflection {
        interface: DielectricInterface {
            ior: ior_ratio,
            outer_ior: effective_coat_ior(material),
        },
        external_ior: material.specular_ior
            + material.coat_weight * (ior_ratio - material.specular_ior),
        specular_color: material.specular_color,
        roughness: material.specular_roughness,
        roughness_anisotropy: material.specular_roughness_anisotropy,
        rotation: material.specular_rotation,
    }
}

pub(crate) fn specular_transmission(material: &Material) -> SpecularTransmission {
    SpecularTransmission {
        interface: DielectricInterface {
            ior: effective_specular_ior(
                material.specular_ior,
                material.coat_ior,
                material.coat_weight,
            ),
            outer_ior: effective_coat_ior(material),
        },
        transmission_color: material.transmission_color,
        transmission_depth: material.transmission_depth,
        roughness: material.specular_roughness,
        roughness_anisotropy: material.specular_roughness_anisotropy,
        rotation: material.specular_rotation,
    }
}

pub(crate) fn metal(material: &Material) -> Metal {
    Metal {
        base_weight: material.base_weight,
        base_color: material.base_color,
        specular_weight: material.specular_weight,
        specular_color: material.specular_color,
        outer_ior: effective_coat_ior(material),
        roughness: material.specular_roughness,
        roughness_anisotropy: material.specular_roughness_anisotropy,
        rotation: material.specular_rotation,
    }
}

pub(crate) fn diffuse(material: &Material) -> Diffuse {
    Diffuse {
        weight: material.base_weight,
        color: material.base_color,
        roughness: material.base_diffuse_roughness,
    }
}
