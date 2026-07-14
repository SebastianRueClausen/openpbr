use glam::Vec3;

use crate::Material;
use crate::optics::{Dispersion, Ior, RgbIor};
use crate::thin_film::ThinFilm;

/// A smooth dielectric interface between the base substrate and a dielectric medium above it,
/// for instance a coat or air.
#[derive(Clone, Copy, Debug)]
pub struct DielectricInterface {
    /// Relative IOR across the whole interface, as seen from the outside.
    pub ior: Ior,
    /// Absolute IOR of the medium above the interface: vacuum or coat.
    pub outer_ior: Ior,
    /// Absolute IOR of the interface itself.
    pub inner_ior: Ior,
    /// How the substrate spreads its IOR across the spectrum, if it does so at all.
    pub dispersion: Option<Dispersion>,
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
            dispersion: Dispersion::new(
                material.transmission_dispersion_abbe_number,
                material.transmission_dispersion_scale,
            ),
        }
    }

    /// IOR seen by a ray incident from the given side of the interface, one per RGB channel since
    /// dispersion can spread them apart.
    pub fn relative_ior(&self, from_outside: bool) -> RgbIor {
        self.spread(self.ior.relative(from_outside))
    }

    pub fn is_degenerate(&self) -> bool {
        self.ior.is_degenerate()
    }

    /// Fresnel reflectance at the interface, including any thin-film iridescence sitting on top
    /// of it.
    pub fn reflectance(&self, from_outside: bool, cos_theta: f32, thin_film: &ThinFilm) -> Vec3 {
        let base = self.relative_ior(from_outside).reflectance(cos_theta);

        // Only the medium below the film picks up dispersion, as in the Adobe implementation. So
        // when seen from inside, where the dispersive substrate is the medium above the film,
        // the film doesn't disperse at all. This is not correct.
        let (outer_ior, inner_ior) = if from_outside {
            (self.outer_ior, self.spread(self.inner_ior))
        } else {
            (self.inner_ior, RgbIor::splat(self.outer_ior))
        };

        thin_film.blend_dielectric(base, cos_theta, outer_ior, inner_ior)
    }

    /// Spreads an IOR across the RGB wavelengths, if the substrate disperses light.
    fn spread(&self, ior: Ior) -> RgbIor {
        match self.dispersion {
            Some(dispersion) => dispersion.apply(ior),
            None => RgbIor::splat(ior),
        }
    }
}

/// Absolute IOR of the medium above a base layer: vacuum, or blended towards the coat's IOR by
/// `coat_weight` if a coat is present. OpenPBR Eq. (75).
pub fn coat_outer_ior(material: &Material) -> Ior {
    Ior::VACUUM.blend(Ior(material.coat_ior), material.coat_weight)
}
