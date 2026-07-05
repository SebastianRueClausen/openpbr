use crate::Material;
use crate::ior::Ior;

/// A smooth dielectric interface between the base substrate and a dielectric medium above it,
/// for instance a coat or air.
#[derive(Clone, Copy, Debug)]
pub struct DielectricInterface {
    /// IOR across the whole interface, as seen from the outside.
    pub ior: Ior,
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
