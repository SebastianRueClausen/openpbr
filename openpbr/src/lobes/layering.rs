use glam::Vec3;

use crate::Material;
use crate::ior::Ior;
use crate::thin_film::ThinFilm;

/// A smooth dielectric interface between the base substrate and a dielectric medium above it,
/// for instance a coat or air.
#[derive(Clone, Copy, Debug)]
pub struct DielectricInterface {
    /// Relative IOR across the whole interface, as seen from the outside, adjusted to avoid
    /// total internal reflections caused by the coat (see [`Self::new`]).
    pub ior: Ior,
    /// Absolute IOR of the medium above the interface: vacuum, or blended towards the coat's IOR
    /// by `coat_weight` if a coat is present.
    pub outer_ior: Ior,
    /// Absolute (weighted) IOR of the interface itself.
    pub inner_ior: Ior,
}

impl DielectricInterface {
    pub fn new(material: &Material) -> Self {
        let weighted_specular = Ior(material.specular_ior).weighted(material.specular_weight);
        let coat = Ior(material.coat_ior);

        let ior = {
            // This is the trick from "Novel aspects of the Adobe Standard Material" by Kutz,
            // et al. (2021). Also given in OpenPBR Eq. (74).
            //
            // It avoids total internal reflections caused by the coat.

            let mut ratio = weighted_specular / coat;
            if ratio.0 < 1.0 {
                ratio = ratio.inverse();
            }

            // OpenPBR Eq. (60)
            weighted_specular.blend(ratio, material.coat_weight)
        };

        Self {
            ior,
            outer_ior: coat_outer_ior(material),
            inner_ior: weighted_specular,
        }
    }

    /// IOR seen by a ray incident from the given side of the interface.
    pub fn relative_ior(&self, from_outside: bool) -> Ior {
        self.ior.relative(from_outside)
    }

    pub fn is_degenerate(&self) -> bool {
        self.ior.is_degenerate()
    }

    /// Fresnel reflectance at the interface, including any thin-film iridescence sitting on top
    /// of it.
    pub fn reflectance(&self, from_outside: bool, cos_theta: f32, thin_film: &ThinFilm) -> Vec3 {
        let base = Vec3::splat(self.relative_ior(from_outside).reflectance(cos_theta));
        let (outer_ior, inner_ior) = if from_outside {
            (self.outer_ior, self.inner_ior)
        } else {
            (self.inner_ior, self.outer_ior)
        };
        thin_film.blend_dielectric(base, cos_theta, outer_ior, inner_ior)
    }
}

/// Absolute IOR of the medium above a base layer: vacuum, or blended towards the coat's IOR by
/// `coat_weight` if a coat is present. OpenPBR Eq. (75).
pub fn coat_outer_ior(material: &Material) -> Ior {
    Ior::VACUUM.blend(Ior(material.coat_ior), material.coat_weight)
}
