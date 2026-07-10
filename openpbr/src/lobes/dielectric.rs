use std::f32::consts::PI;

use glam::Vec3;

use super::{Lobe, LobeType, Sample};
use crate::consts::DENOM_TOLERANCE;
use crate::ior::Ior;
use crate::lobes::layering::DielectricInterface;
use crate::math::{LocalRotation, SphericalCoordinates};
use crate::microfacet::{self, Microfacet};
use crate::thin_film::ThinFilm;
use crate::{Material, Sampler};

fn tint(transmission_color: Vec3, transmission_depth: f32) -> Vec3 {
    if transmission_depth == 0.0 {
        transmission_color
    } else {
        Vec3::ONE
    }
}

/// Recover the generalized half-vector, i.e. the microfacet normal that would have refracted
/// `wo` into `wi`. Returns `None` if `wi` could not have come from a valid scattering of `wo`
/// through any microfacet.
fn microfacet_normal(wo: Vec3, wi: Vec3, ior: Ior) -> Option<Vec3> {
    if wo.cos_theta() == 0.0 || wi.cos_theta() == 0.0 {
        return None;
    }

    let etap = ior.inverse().0;
    let normal = (wi * etap + wo).try_normalize()?;
    let normal = if normal.cos_theta() < 0.0 {
        -normal
    } else {
        normal
    };

    // Discard backfacing microfacets. A half-vector that isn't on the same side as both `wo`
    // and `wi` could not actually have produced this scattering event.
    if normal.dot(wi) * wi.cos_theta() < 0.0 || normal.dot(wo) * wo.cos_theta() < 0.0 {
        return None;
    }

    Some(normal)
}

fn transmission_bsdf_and_density(
    microfacet: &Microfacet,
    microfacet_normal: Vec3,
    wo: Vec3,
    wi: Vec3,
    ior: Ior,
    fresnel: Vec3,
) -> (Vec3, f32) {
    let wo_dot_normal = wo.dot(microfacet_normal);
    let wi_dot_normal = wi.dot(microfacet_normal);

    let distribution = microfacet.distribution(microfacet_normal);
    let microfacet_density = distribution * microfacet.masking(wo) * wo_dot_normal.max(0.0)
        / wo.cos_theta().abs().max(DENOM_TOLERANCE);

    let denom = (wi_dot_normal + wo_dot_normal * ior.0)
        .powi(2)
        .max(DENOM_TOLERANCE);
    let density = microfacet_density * wi_dot_normal.abs() / denom;

    let transmission = (Vec3::ONE - fresnel).clamp(Vec3::ZERO, Vec3::ONE);
    let visibility = microfacet.visibility(wo, wi);

    let cos_product = (wi.cos_theta() * wo.cos_theta()).abs().max(DENOM_TOLERANCE);
    let btdf = transmission
        * distribution
        * visibility
        * (wi_dot_normal * wo_dot_normal / (cos_product * denom)).abs();

    (btdf, density)
}

/// The dielectric lobe.
///
/// The coat is modelled using `interface`.
#[derive(Clone, Copy, Debug)]
pub struct Dielectric {
    /// The dielectric interface this lobe scatters through, already accounting for any medium
    /// above (e.g. a coat).
    pub interface: DielectricInterface,
    /// The color of the specular highlights.
    pub specular_color: Vec3,
    /// The tint of transmitted light. Only relevant if `transmission_depth != 0.0`.
    pub transmission_color: Vec3,
    /// The depth that white light reaches before refracting. If it's zero, then the refracted
    /// light is untinted. For any other value it's tinted by `transmission_color`.
    pub transmission_depth: f32,
    /// How much of the interface's transmitted energy is kept, as opposed to being reflected
    /// off an opaque substrate. `0.0` means the interface is fully opaque.
    pub transmission_weight: f32,
    /// The roughness of the micrfacets.
    pub roughness: f32,
    /// The anisoptropy of the microfacets.
    pub roughness_anisotropy: f32,
    /// The rotation of the microfacets in percentage. That is, they are rotated rotated aroud
    /// the normal by angle `2 * PI * rotation`. Only relevant if `roughness_anisotropy > 0`.
    pub rotation: f32,
    /// Thin-film iridescence sitting on top of the interface's own Fresnel reflectance.
    pub thin_film: ThinFilm,
    /// Absolute (weighted) IOR of the specular interface itself, used as one side of the thin
    /// film depending on which direction it's hit from.
    pub weighted_specular_ior: f32,
    /// Absolute IOR of the medium on the other side of the specular interface: vacuum, or
    /// blended towards the coat's IOR by `coat_weight` if a coat is present.
    pub thin_film_outer_ior: f32,
}

impl Dielectric {
    /// Fresnel reflectance at the interface for a ray incident from the given side.
    fn fresnel(&self, from_outside: bool, cos_theta: f32) -> Vec3 {
        let standard = Vec3::splat(
            self.interface
                .relative_ior(from_outside)
                .reflectance(cos_theta),
        );

        // The thin film sits right at the specular interface: whichever medium the ray is
        // coming from is "exterior", and the specular interface's own IOR is "base".
        let (eta_exterior, eta_base) = if from_outside {
            (self.thin_film_outer_ior, self.weighted_specular_ior)
        } else {
            (self.weighted_specular_ior, self.thin_film_outer_ior)
        };

        self.thin_film
            .blend_dielectric(standard, cos_theta, eta_exterior, eta_base)
    }

    /// Relative IOR for refraction, depending on which side `wo` is incident from.
    fn refractive_ior(&self, wo: Vec3) -> Ior {
        self.interface
            .relative_ior(wo.is_in_upper_hemisphere())
            .inverse()
    }

    /// Splits `fresnel` into normalized (reflect, transmit) sampling probabilities, weighted by
    /// how much each branch actually contributes.
    fn branch_probabilities(&self, fresnel: Vec3) -> (f32, f32) {
        let reflect = (self.specular_color * fresnel).max_element();
        let transmit = self.transmission_weight
            * (tint(self.transmission_color, self.transmission_depth)
                * (Vec3::ONE - fresnel).clamp(Vec3::ZERO, Vec3::ONE))
            .max_element();
        let total = reflect + transmit;
        if total <= 0.0 {
            (0.0, 0.0)
        } else {
            (reflect / total, transmit / total)
        }
    }

    /// Albedo contributed by the reflections.
    pub(super) fn reflected_albedo(&self, wo: Vec3) -> Vec3 {
        let cos_theta = wo.cos_theta().abs();
        let fresnel = self.fresnel(wo.is_in_upper_hemisphere(), cos_theta);
        self.specular_color * fresnel
    }

    /// Albedo contributed by the transmissions.
    pub(super) fn transmitted_albedo(&self, wo: Vec3) -> Vec3 {
        let cos_theta = wo.cos_theta().abs();
        let fresnel = self.fresnel(wo.is_in_upper_hemisphere(), cos_theta);
        tint(self.transmission_color, self.transmission_depth)
            * self.transmission_weight
            * (Vec3::ONE - fresnel).clamp(Vec3::ZERO, Vec3::ONE)
    }
}

impl Lobe for Dielectric {
    fn eval(&self, wo: Vec3, wi: Vec3) -> Vec3 {
        let microfacet = Microfacet::new(self.roughness, self.roughness_anisotropy);

        let rotation = LocalRotation::new(2.0 * PI * self.rotation);
        let wo = rotation.rotate(wo);
        let wi = rotation.rotate(wi);

        if wo.is_in_same_hemisphere(&wi) {
            if self.interface.is_degenerate() {
                return Vec3::ZERO;
            }

            let microfacet_normal = (wo + wi).normalize();
            if wo.dot(microfacet_normal) * wo.cos_theta() < 0.0
                || wi.dot(microfacet_normal) * wi.cos_theta() < 0.0
            {
                return Vec3::ZERO;
            }

            let fresnel =
                self.fresnel(wo.is_in_upper_hemisphere(), wo.dot(microfacet_normal).abs());
            let (brdf, _) =
                microfacet::torrance_sparrow(&microfacet, wo, wi, microfacet_normal, fresnel);
            brdf * self.specular_color
        } else {
            let ior = self.refractive_ior(wo);
            let Some(microfacet_normal) = microfacet_normal(wo, wi, ior) else {
                return Vec3::ZERO;
            };

            let fresnel =
                self.fresnel(wo.is_in_upper_hemisphere(), wo.dot(microfacet_normal).abs());
            let (btdf, _) =
                transmission_bsdf_and_density(&microfacet, microfacet_normal, wo, wi, ior, fresnel);
            btdf * tint(self.transmission_color, self.transmission_depth) * self.transmission_weight
        }
    }

    fn sample<S: Sampler>(&self, rng: &mut S, wo: Vec3) -> Option<Sample> {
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

        let fresnel = if self.interface.is_degenerate() {
            Vec3::ZERO
        } else {
            self.fresnel(wo.is_in_upper_hemisphere(), wo.dot(microfacet_normal).abs())
        };

        let (p_reflect, p_transmit) = self.branch_probabilities(fresnel);
        if p_reflect + p_transmit <= 0.0 {
            return None;
        }

        if rng.next_f32() < p_reflect {
            let wi = -wo.reflect(microfacet_normal);
            if !wo.is_in_same_hemisphere(&wi) {
                return None;
            }

            let (brdf, density) =
                microfacet::torrance_sparrow(&microfacet, wo, wi, microfacet_normal, fresnel);

            Some(Sample {
                lobe_type: LobeType::Dielectric,
                throughput: brdf * self.specular_color,
                wi: rotation.inverse_rotate(wi),
                density: density * p_reflect,
            })
        } else {
            let ior = self.refractive_ior(wo);
            let wi = ior.refract(wo, microfacet_normal)?;

            let (btdf, density) =
                transmission_bsdf_and_density(&microfacet, microfacet_normal, wo, wi, ior, fresnel);

            Some(Sample {
                lobe_type: LobeType::Dielectric,
                throughput: btdf
                    * tint(self.transmission_color, self.transmission_depth)
                    * self.transmission_weight,
                wi: rotation.inverse_rotate(wi),
                density: density * p_transmit,
            })
        }
    }

    fn density(&self, wo: Vec3, wi: Vec3) -> f32 {
        let microfacet = Microfacet::new(self.roughness, self.roughness_anisotropy);

        let rotation = LocalRotation::new(2.0 * PI * self.rotation);
        let wo = rotation.rotate(wo);
        let wi = rotation.rotate(wi);

        if wo.is_in_same_hemisphere(&wi) {
            if self.interface.is_degenerate() {
                return 0.0;
            }

            let microfacet_normal = (wo + wi).normalize();
            if wo.dot(microfacet_normal) * wo.cos_theta() < 0.0
                || wi.dot(microfacet_normal) * wi.cos_theta() < 0.0
            {
                return 0.0;
            }

            let fresnel =
                self.fresnel(wo.is_in_upper_hemisphere(), wo.dot(microfacet_normal).abs());
            let (p_reflect, _) = self.branch_probabilities(fresnel);
            let (_, density) =
                microfacet::torrance_sparrow(&microfacet, wo, wi, microfacet_normal, fresnel);
            density * p_reflect
        } else {
            let ior = self.refractive_ior(wo);
            let Some(microfacet_normal) = microfacet_normal(wo, wi, ior) else {
                return 0.0;
            };

            let fresnel =
                self.fresnel(wo.is_in_upper_hemisphere(), wo.dot(microfacet_normal).abs());
            let (_, p_transmit) = self.branch_probabilities(fresnel);
            let (_, density) =
                transmission_bsdf_and_density(&microfacet, microfacet_normal, wo, wi, ior, fresnel);
            density * p_transmit
        }
    }

    fn estimate_directional_albedo(&self, wo: Vec3) -> Vec3 {
        self.reflected_albedo(wo) + self.transmitted_albedo(wo)
    }
}

impl From<&Material> for Dielectric {
    fn from(material: &Material) -> Self {
        Dielectric {
            interface: DielectricInterface::new(material),
            specular_color: material.specular_color,
            transmission_color: material.transmission_color,
            transmission_depth: material.transmission_depth,
            transmission_weight: material.transmission_weight,
            roughness: material.specular_roughness,
            roughness_anisotropy: material.specular_roughness_anisotropy,
            rotation: material.specular_rotation,
            thin_film: ThinFilm::new(
                material.thin_film_weight,
                material.thin_film_thickness,
                material.thin_film_ior,
            ),
            weighted_specular_ior: Ior(material.specular_ior)
                .weighted(material.specular_weight)
                .0,
            thin_film_outer_ior: 1.0 + material.coat_weight * (material.coat_ior - 1.0),
        }
    }
}
