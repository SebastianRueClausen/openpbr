use crate::Material;
use crate::ior::Ior;
use crate::lobes::{Diffuse, Metal, SpecularReflection, SpecularTransmission};

/// A smooth dielectric interface between the base substrate and a dielectric medium above it,
/// for instance a coat or air.
#[derive(Clone, Copy, Debug)]
pub struct DielectricInterface {
    /// IOR across the whole interface, as seen from the outside.
    pub ior: Ior,
}

impl DielectricInterface {
    fn new(material: &Material) -> Self {
        let weighted_specular = Ior(material.specular_ior).weighted(material.specular_weight);
        let coat = Ior(material.coat_ior);

        let ior = {
            // This is the trick from "Novel aspects of the Adobe Standard Material" by Kutz,
            // et al. (2021). Also given in OpenPBR Eq. (74).
            //
            // It avoids total internal reflections caused by the coat.

            let mut ratio = weighted_specular / coat;
            if ratio.is_degenerate() {
                ratio = ratio.inverse();
            }

            // OpenPBR Eq. (60)
            weighted_specular.blend(ratio, material.coat_weight)
        };

        Self { ior }
    }

    /// IOR seen by a ray incident from the given side of the interface.
    pub fn relative_ior(&self, from_outside: bool) -> Ior {
        self.ior.relative(from_outside)
    }

    pub fn is_degenerate(&self) -> bool {
        self.ior.is_degenerate()
    }
}

/// IOR of the coat medium sitting directly above the base substrate, or `1.0` when there is no
/// coat. The coat's index is blended in by its weight. OpenPBR Eq. (75).
fn effective_coat_ior(material: &Material) -> Ior {
    Ior::VACUUM.blend(Ior(material.coat_ior), material.coat_weight)
}

/// Computes the effective specular IOR as seen from outside the coat layer. OpenPBR Eq. (60).
///
/// The coat sits above the specular interface, so light refracts through it before reaching the
/// specular layer. This makes the specular surface appear less refractive from the outside.
pub(crate) fn effective_specular_ior(specular_ior: Ior, coat_ior: Ior, coat_weight: f32) -> Ior {
    specular_ior / Ior::VACUUM.blend(coat_ior, coat_weight)
}

pub(crate) fn specular_reflection(material: &Material) -> SpecularReflection {
    SpecularReflection {
        interface: DielectricInterface::new(material),
        specular_color: material.specular_color,
        roughness: material.specular_roughness,
        roughness_anisotropy: material.specular_roughness_anisotropy,
        rotation: material.specular_rotation,
    }
}

pub(crate) fn specular_transmission(material: &Material) -> SpecularTransmission {
    let interface = DielectricInterface::new(material);
    SpecularTransmission {
        interface,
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
