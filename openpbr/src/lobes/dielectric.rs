#[cfg(not(feature = "std"))]
use num_traits::Float;

use core::f32::consts::PI;

use glam::Vec3;

use super::{Lobe, LobeType, Sample};
use crate::consts::DENOM_TOLERANCE;
use crate::math::{LocalRotation, SphericalCoordinates};
use crate::microfacet::{self, Microfacet};
use crate::optics::{Channels, Dispersion, Ior, RgbIor};
use crate::thin_film::ThinFilm;
use crate::{Material, Sampler};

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
            outer_ior: Ior::VACUUM.blend(Ior(material.coat_ior), material.coat_weight),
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

fn tint(transmission_color: Vec3, transmission_depth: f32) -> Vec3 {
    if transmission_depth == 0.0 {
        transmission_color
    } else {
        Vec3::ONE
    }
}

fn reflection_microfacet_normal(wo: Vec3, wi: Vec3) -> Option<Vec3> {
    (wo + wi).try_normalize()
}

/// Recover the microfacet normal that would have refracted `wo` into `wi`.
/// Returns `None` if `wi` could not have come from a valid scattering of `wo`
/// through any microfacet.
fn microfacet_normal(wo: Vec3, wi: Vec3, ior: Ior) -> Option<Vec3> {
    if wo.cos_theta() == 0.0 || wi.cos_theta() == 0.0 {
        return None;
    }

    let normal = (wi * ior.inverse().0 + wo).try_normalize()?;
    let normal = if normal.cos_theta() < 0.0 {
        -normal
    } else {
        normal
    };

    // Discard backfacing microfacets.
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
    reflectance: Vec3,
) -> (Vec3, f32) {
    let wo_dot_normal = wo.dot(microfacet_normal);
    let wi_dot_normal = wi.dot(microfacet_normal);

    let distribution = microfacet.distribution(microfacet_normal);
    let microfacet_density = distribution * microfacet.masking(wo) * wo_dot_normal.abs()
        / wo.cos_theta().abs().max(DENOM_TOLERANCE);

    let denom = (wi_dot_normal + wo_dot_normal * ior.0)
        .powi(2)
        .max(DENOM_TOLERANCE);
    let density = microfacet_density * wi_dot_normal.abs() / denom;

    let transmission = (Vec3::ONE - reflectance).clamp(Vec3::ZERO, Vec3::ONE);
    let visibility = microfacet.visibility(wo, wi);

    let cos_product = (wi.cos_theta() * wo.cos_theta()).abs().max(DENOM_TOLERANCE);
    let btdf = transmission
        * distribution
        * visibility
        * (wi_dot_normal * wo_dot_normal / (cos_product * denom)).abs();

    (btdf, density)
}

struct Transmission {
    btdf: Vec3,
    /// The density with which each channel's own sampling would have generated the direction.
    channel_densities: Vec3,
    density: f32,
}

/// The dielectric lobe.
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
    /// The channel the incoming path already follows.
    pub channels: Channels,
}

impl Dielectric {
    fn reflectance(&self, from_outside: bool, cos_theta: f32) -> Vec3 {
        self.interface
            .reflectance(from_outside, cos_theta, &self.thin_film)
    }

    /// Relative IORs for refraction, one per RGB channel, depending on which side `wo` is
    /// incident from.
    fn refractive_iors(&self, wo: Vec3) -> RgbIor {
        self.interface
            .relative_ior(wo.is_in_upper_hemisphere())
            .inverse()
    }

    /// The BTDF for a transmission from `wo` to `wi` through a single channel of the interface, and
    /// the density with which that channel's own sampling would have generated the direction.
    fn channel_transmission(
        &self,
        microfacet: &Microfacet,
        wo: Vec3,
        wi: Vec3,
        channel: Channels,
        ior: Ior,
    ) -> (Vec3, f32) {
        let Some(microfacet_normal) = microfacet_normal(wo, wi, ior) else {
            return (Vec3::ZERO, 0.0);
        };

        let from_outside = wo.is_in_upper_hemisphere();
        let reflectance = self.reflectance(from_outside, wo.dot(microfacet_normal).abs());
        let (btdf, density) =
            transmission_bsdf_and_density(microfacet, microfacet_normal, wo, wi, ior, reflectance);
        let (_, p_transmit) = self.branch_probabilities(reflectance);

        (channel.mask(btdf), p_transmit * density)
    }

    /// The BTDF for a transmission from `wo` to `wi`.
    fn transmission(&self, microfacet: &Microfacet, wo: Vec3, wi: Vec3) -> Transmission {
        let mut btdf = Vec3::ZERO;
        let mut channel_densities = Vec3::ZERO;

        let iors = self.refractive_iors(wo);

        for (channels, ior) in iors.channels().into_iter().flatten() {
            let (channel_btdf, channel_density) =
                self.channel_transmission(microfacet, wo, wi, channels, ior);

            btdf += channel_btdf;

            for index in channels.indices() {
                channel_densities[index] = channel_density;
            }
        }

        let density = self
            .channels
            .indices()
            .into_iter()
            .map(|index| channel_densities[index])
            .sum::<f32>()
            / self.channels.count() as f32;

        Transmission {
            btdf,
            channel_densities,
            density,
        }
    }

    /// Splits `fresnel` into normalized (reflect, transmit) sampling probabilities, weighted by
    /// how much each branch contributes.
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
        let fresnel = self.reflectance(wo.is_in_upper_hemisphere(), cos_theta);
        self.specular_color * fresnel
    }

    /// Albedo contributed by the transmissions.
    pub(super) fn transmitted_albedo(&self, wo: Vec3) -> Vec3 {
        let cos_theta = wo.cos_theta().abs();
        let fresnel = self.reflectance(wo.is_in_upper_hemisphere(), cos_theta);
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

            let Some(microfacet_normal) = reflection_microfacet_normal(wo, wi) else {
                return Vec3::ZERO;
            };

            let fresnel =
                self.reflectance(wo.is_in_upper_hemisphere(), wo.dot(microfacet_normal).abs());
            let (brdf, _) =
                microfacet::torrance_sparrow(&microfacet, wo, wi, microfacet_normal, fresnel);
            brdf * self.specular_color
        } else {
            let Transmission { btdf, .. } = self.transmission(&microfacet, wo, wi);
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

        let reflectance = if self.interface.is_degenerate() {
            Vec3::ZERO
        } else {
            self.reflectance(wo.is_in_upper_hemisphere(), wo.dot(microfacet_normal).abs())
        };

        let (p_reflect, p_transmit) = self.branch_probabilities(reflectance);
        if p_reflect + p_transmit <= 0.0 {
            return None;
        }

        if rng.next_f32() < p_reflect {
            let wi = -wo.reflect(microfacet_normal);
            if !wo.is_in_same_hemisphere(&wi) {
                return None;
            }

            let (brdf, density) =
                microfacet::torrance_sparrow(&microfacet, wo, wi, microfacet_normal, reflectance);

            Some(Sample {
                lobe_type: LobeType::Dielectric,
                throughput: brdf * self.specular_color,
                wi: rotation.inverse_rotate(wi),
                density: density * p_reflect,
                channel_densities: Vec3::splat(density * p_reflect),
                channel: Channels::All,
            })
        } else {
            let iors = self.refractive_iors(wo);

            let channel = if iors.uniform().is_some() {
                Channels::All
            } else {
                // The iors are not uniform across channels. Either choose the current single
                // channel, or sample a new channel.

                match self.channels {
                    Channels::Single(channel) => Channels::Single(channel),
                    Channels::All => {
                        // It would be nice if the sampler could sample integers, but it's fine.
                        Channels::Single(((rng.next_f32() * 3.0) as usize).min(2))
                    }
                }
            };

            let ior = match channel {
                Channels::All => iors.uniform()?,
                Channels::Single(channel) => iors.channel(channel),
            };

            let wi = ior.refract(wo, microfacet_normal)?;

            let Transmission {
                btdf,
                channel_densities,
                density,
            } = self.transmission(&microfacet, wo, wi);

            if density <= 0.0 {
                return None;
            }

            Some(Sample {
                lobe_type: LobeType::Dielectric,
                throughput: btdf
                    * tint(self.transmission_color, self.transmission_depth)
                    * self.transmission_weight,
                wi: rotation.inverse_rotate(wi),
                density,
                channel_densities,
                channel,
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

            let Some(microfacet_normal) = reflection_microfacet_normal(wo, wi) else {
                return 0.0;
            };

            let fresnel =
                self.reflectance(wo.is_in_upper_hemisphere(), wo.dot(microfacet_normal).abs());
            let (p_reflect, _) = self.branch_probabilities(fresnel);
            let (_, density) =
                microfacet::torrance_sparrow(&microfacet, wo, wi, microfacet_normal, fresnel);
            density * p_reflect
        } else {
            self.transmission(&microfacet, wo, wi).density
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
                Ior(material.thin_film_ior),
            ),
            channels: Channels::All,
        }
    }
}
