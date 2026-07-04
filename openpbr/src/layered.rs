//! A Monte Carlo layered BSDF.
//!
//! The idea of this module is to provide an alternative implementation of the OpenPBR model that
//! makes no compromises for the sake of efficiency. There are two main reasons why this could be
//! interesting.
//!
//! Most importantly, it acts as a ground truth to compare against. The OpenPBR standard does not
//! specify exact implementation details. It's up to the implementation to decide how physically
//! correct it should be. The goal of this library is to be as physically correct within a
//! semi-realtime budget. Comparing against other implementations is valuable, but they also make
//! compromises, and it's hard to know what is "correct" and what is not. Furthermore, the
//! approximations are harder to get right. It seems that the more physically correct (and slower)
//! a model is, the simpler it is. That is one use of this implementation.
//!
//! Another could be for cases where quality is weighted higher than performance. For instance in
//! high-quality offline renderes, or for something like neural shading where a neural network is
//! trained on the BSDF. If the cost is offline, you might as well use the best and most physicaly
//! correct model you can.

use std::f32::consts::PI;

use glam::Vec3;

use crate::consts::IOR_EPSILON;
use crate::fresnel;
use crate::lobes::Bsdf;
use crate::math::{LocalRotation, SphericalCoordinates};
use crate::microfacet::Microfacet;
use crate::{Material, Sampler};

/// A dielectric interface that both reflects and transmits, sampled as a single coupled event.
#[derive(Debug, Clone, Copy)]
struct DielectricBoundary {
    /// Relative IOR (n_t / n_i) seen from outside (the upper hemisphere).
    ior: f32,
    roughness: f32,
    roughness_anisotropy: f32,
    rotation: f32,
}

impl DielectricBoundary {
    /// Sample the dielectric boundary. The first output is the direction, the second is G2 / G1,
    /// and the third is true if the ray was transmitted.
    fn sample<S: Sampler>(&self, rng: &mut S, wo: Vec3) -> Option<(Vec3, f32, bool)> {
        let rotation = LocalRotation::new(2.0 * PI * self.rotation);
        let wo = rotation.rotate(wo);

        let relative_ior = if wo.is_in_upper_hemisphere() {
            self.ior
        } else {
            1.0 / self.ior
        };

        let microfacet = Microfacet::new(self.roughness, self.roughness_anisotropy);
        let normal = if wo.is_in_upper_hemisphere() {
            microfacet.sample(wo, rng.next_vec2())
        } else {
            microfacet
                .sample(wo.flip_hemisphere(), rng.next_vec2())
                .flip_hemisphere()
        };

        // Fresnel at this specific microfacet. Under total internal reflection this is 1, so the
        // transmit branch is never taken and no energy is lost.
        let fresnel = fresnel::dielectric(relative_ior, wo.dot(normal).abs());

        let (wi, transmitted) = if rng.next_f32() < fresnel {
            let wi = -wo.reflect(normal);
            if !wo.is_in_same_hemisphere(&wi) {
                return None;
            }
            (wi, false)
        } else {
            let wi = (-wo).refract(normal, 1.0 / relative_ior).try_normalize()?;
            if wo.is_in_same_hemisphere(&wi) {
                return None;
            }
            (wi, true)
        };

        let g2_over_g1 = microfacet.visibility(wo, wi) / microfacet.masking(wo).max(1e-6);

        Some((rotation.inverse_rotate(wi), g2_over_g1, transmitted))
    }
}

const MAX_BOUNCES: usize = 128;
const RR_START: usize = 3;

/// The result of a single random walk through the layered stack.
///
/// Unlike [`crate::Sample`], the cosine and density factors of every internal bounce are already
/// folded into `weight`. The caller applies it directly: `throughput *= weight`.
#[derive(Debug, Clone, Copy)]
pub struct LayeredSample {
    /// The sampled direction in local space. Upper hemisphere for a reflection off the stack, lower
    /// hemisphere for light transmitted through it.
    pub wi: Vec3,
    /// The full Monte Carlo weight of the path (all per-bounce `throughput * cos / density` factors
    /// and coat absorption, already multiplied together).
    pub weight: Vec3,
}

/// A Monte Carlo layered BSDF over the coat/base stack. See the module docs.
#[derive(Debug, Clone)]
pub struct LayeredBsdf {
    /// The base substrate, expressed as a coat-stripped material. Rebuilt into a [`Bsdf`] at each
    /// base interaction (its per-direction weights depend on the incident angle).
    base_material: Material,
    /// The outgoing direction the walk starts from.
    wo: Vec3,
    /// Per-normal-traversal transmittance of the coat medium.
    coat_color: Vec3,
    /// The coat's top interface, reflecting and transmitting as one coupled dielectric event.
    coat: DielectricBoundary,
    /// Whether there is a meaningful coat at all. When there isn't, the walk degenerates to sampling
    /// the base directly.
    has_coat: bool,
}

impl LayeredBsdf {
    pub fn new(material: &Material, wo: Vec3) -> Self {
        // Coat medium IOR, blended by weight (OpenPBR Eq. 75). At `coat_weight == 0` this is 1.0,
        // i.e. no coat.
        let coat_ior = 1.0 + material.coat_weight * (material.coat_ior - 1.0);
        let has_coat = (coat_ior - 1.0).abs() >= IOR_EPSILON;

        // The base as a standalone material: no coat, no fuzz. When a coat is present the base
        // interface's relative IOR becomes `specular_ior / coat_ior`, because the base sits in the
        // coat medium rather than in air. The walk supplies the already-refracted incident angle,
        // so no further angle correction is needed.
        //
        // TODO: We should also use the weighted version of `specular_ior` from Eq. (26).
        let mut base_material = *material;
        base_material.coat_weight = 0.0;
        base_material.fuzz_weight = 0.0;
        if has_coat {
            base_material.specular_ior = material.specular_ior / coat_ior;
        }

        let coat = DielectricBoundary {
            ior: coat_ior,
            roughness: material.coat_roughness,
            roughness_anisotropy: material.coat_roughness_anisotropy,
            rotation: material.coat_rotation,
        };

        Self {
            base_material,
            wo,
            coat_color: material.coat_color,
            coat,
            has_coat,
        }
    }

    /// Traces a single random walk through the layers.
    pub fn sample<S: Sampler>(&self, rng: &mut S) -> Option<LayeredSample> {
        self.walk(rng, |rng, wo| self.sample_base(rng, wo))
    }

    fn walk<S: Sampler>(
        &self,
        rng: &mut S,
        mut sample_base: impl FnMut(&mut S, Vec3) -> Option<(Vec3, Vec3, bool)>,
    ) -> Option<LayeredSample> {
        if !self.has_coat {
            let (wi, weight, _) = sample_base(rng, self.wo)?;
            return Some(LayeredSample { wi, weight });
        }

        let mut throughput = Vec3::ONE;

        // Enter at the top interface, from outside.
        let (mut wi, w, transmitted) = self.coat.sample(rng, self.wo)?;
        throughput *= w;
        if !transmitted {
            // Reflected straight off the coat, back outside.
            return Some(LayeredSample {
                wi,
                weight: throughput,
            });
        }

        // Refracted into the coat.
        throughput *= self.absorption(wi.cos_theta());

        for bounce in 0..MAX_BOUNCES {
            // `wi` points down into the coat, so the base sees it from above.
            let (wi_base, w_base, transmitted) = sample_base(rng, -wi)?;
            throughput *= w_base;

            if transmitted {
                // Refracted through the base and out the bottom.
                return Some(LayeredSample {
                    wi: wi_base,
                    weight: throughput,
                });
            }

            // Reflected back up.
            throughput *= self.absorption(wi_base.cos_theta());

            // At the top interface from below.
            let (wi_top, w_top, exited) = self.coat.sample(rng, -wi_base)?;
            throughput *= w_top;

            if exited {
                // Transmitted out through the top.
                return Some(LayeredSample {
                    wi: wi_top,
                    weight: throughput,
                });
            }

            // Total internal reflection back down toward the base.
            throughput *= self.absorption(wi_top.cos_theta());
            wi = wi_top;

            if bounce >= RR_START {
                let survival = throughput.max_element().clamp(0.05, 1.0);
                if rng.next_f32() > survival {
                    return None;
                }
                throughput /= survival;
            }
        }

        None
    }

    /// Samples the base substrate.
    fn sample_base<S: Sampler>(&self, rng: &mut S, wo: Vec3) -> Option<(Vec3, Vec3, bool)> {
        let bsdf = Bsdf::new(&self.base_material, wo);
        let sample = bsdf.sample(rng)?;
        if !(sample.density > 0.0) || !sample.density.is_finite() {
            return None;
        }
        let weight = sample.throughput * sample.wi.cos_theta().abs() / sample.density;
        let transmitted = !sample.wi.is_in_same_hemisphere(&wo);
        Some((sample.wi, weight, transmitted))
    }

    /// Transmittance of one coat traversal for a ray at cosine `cos_theta`.
    fn absorption(&self, cos_theta: f32) -> Vec3 {
        // This was proposed by Claude. No idea if it's correct.
        self.coat_color.powf(1.0 / cos_theta.abs().max(1e-4))
    }
}

#[cfg(test)]
mod test {
    use rand::SeedableRng;

    use super::*;

    fn view_dir(cos_theta: f32) -> Vec3 {
        Vec3::new((1.0 - cos_theta * cos_theta).sqrt(), 0.0, cos_theta)
    }

    /// Monte Carlo estimate the directional albedo for a given view direction, averaged over many
    /// walks.
    fn directional_albedo(material: &Material, wo: Vec3, samples: usize, seed: u64) -> Vec3 {
        let mut rng = rand::rngs::Xoshiro256PlusPlus::seed_from_u64(seed);
        let bsdf = LayeredBsdf::new(material, wo);
        let mut sum = Vec3::ZERO;
        for _ in 0..samples {
            if let Some(sample) = bsdf.sample(&mut rng) {
                assert!(
                    sample.weight.cmpge(Vec3::ZERO).all() && sample.weight.is_finite(),
                    "weight must be finite and non-negative, got {:?}",
                    sample.weight,
                );
                sum += sample.weight;
            }
        }
        sum / samples as f32
    }

    /// Estimates the directional albedo with the base substrate as an Lambertian.
    fn walk_albedo_ideal_base(material: &Material, wo: Vec3, samples: usize, seed: u64) -> Vec3 {
        let mut rng = rand::rngs::Xoshiro256PlusPlus::seed_from_u64(seed);
        let bsdf = LayeredBsdf::new(material, wo);
        let mut sum = Vec3::ZERO;
        for _ in 0..samples {
            // A cosine-sampled Lambertian with albedo 1: throughput * cos / pdf == 1.
            let sample = bsdf.walk(&mut rng, |rng, _wo| {
                Some((
                    crate::sampling::cosine_hemisphere_sample(rng.next_vec2()),
                    Vec3::ONE,
                    false,
                ))
            });
            if let Some(sample) = sample {
                sum += sample.weight;
            }
        }
        sum / samples as f32
    }

    /// The coat transport must conserve energy exactly. With a perfectly reflective base, every
    /// path must eventually escape carrying unit weight.
    #[test]
    fn walk_conserves_energy_smooth_coat() {
        let material = Material {
            coat_weight: 1.0,
            coat_ior: 1.6,
            coat_color: Vec3::ONE,
            coat_roughness: 0.0,
            ..Material::default()
        };
        for (i, &cos_theta) in [0.1f32, 0.3, 0.5, 0.8, 1.0].iter().enumerate() {
            let albedo =
                walk_albedo_ideal_base(&material, view_dir(cos_theta), 200_000, 1 + i as u64);
            for channel in albedo.to_array() {
                assert!(
                    (channel - 1.0).abs() < 5e-3,
                    "walk must conserve energy at cos_theta={cos_theta}: {albedo:?}",
                );
            }
        }
    }

    #[test]
    fn furnace_no_coat() {
        let material = Material {
            base_color: Vec3::ONE,
            base_weight: 1.0,
            specular_color: Vec3::ONE,
            ..Material::default()
        };
        for (i, &cos_theta) in [0.2f32, 0.5, 0.8, 1.0].iter().enumerate() {
            let albedo =
                directional_albedo(&material, view_dir(cos_theta), 200_000, 100 + i as u64);
            for channel in albedo.to_array() {
                assert!(
                    (0.85..=1.0 + 5e-3).contains(&channel),
                    "bare base energy out of range at cos_theta={cos_theta}: {albedo:?}",
                );
            }
        }
    }

    #[test]
    fn coated_stack_does_not_gain_energy() {
        let material = Material {
            base_color: Vec3::ONE,
            base_weight: 1.0,
            specular_color: Vec3::ONE,
            coat_weight: 1.0,
            coat_ior: 1.6,
            coat_color: Vec3::ONE,
            coat_roughness: 0.4,
            ..Material::default()
        };
        for (i, &cos_theta) in [0.2f32, 0.5, 0.8, 1.0].iter().enumerate() {
            let albedo =
                directional_albedo(&material, view_dir(cos_theta), 200_000, 200 + i as u64);
            for channel in albedo.to_array() {
                assert!(
                    channel <= 1.0 + 5e-3,
                    "stack must not gain energy at cos_theta={cos_theta}: {albedo:?}",
                );
            }
        }
    }

    #[test]
    fn absorbing_coat_darkens() {
        let base = Material {
            base_color: Vec3::ONE,
            specular_color: Vec3::ONE,
            coat_weight: 1.0,
            coat_ior: 1.6,
            coat_roughness: 0.1,
            ..Material::default()
        };
        let clear = Material {
            coat_color: Vec3::ONE,
            ..base
        };
        let tinted = Material {
            coat_color: Vec3::splat(0.5),
            ..base
        };
        let wo = view_dir(0.7);
        let clear_albedo = directional_albedo(&clear, wo, 200_000, 10).x;
        let tinted_albedo = directional_albedo(&tinted, wo, 200_000, 10).x;
        assert!(
            tinted_albedo < clear_albedo,
            "absorbing coat should darken: tinted {tinted_albedo} !< clear {clear_albedo}",
        );
    }
}
