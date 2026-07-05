use glam::Vec3;

use super::{
    Coat, Diffuse, Fuzz, Lobe, LobeType, Metal, PerLobe, Sample, SpecularReflection,
    SpecularTransmission,
};
use crate::consts::DENOM_TOLERANCE;
use crate::ior::Ior;
use crate::lobes::layering::DielectricInterface;
use crate::math::SphericalCoordinates;
use crate::{Material, Sampler};

/// The OpenPBR Bidirectional Scattering Distribution Function (BSDF).
///
/// ## For those who know what a BSDF is
/// The directions are in local space. The cosine factor is not applied. All calculations are done
/// with `f32`s.
///
/// ## For those who want to know what a BSDF is
/// A BSDF describes how light interacts on a surface. There're essentially two things that can
/// happen: (1) the light is absorbed, or (2) the light is reflected or refracted in another
/// direction.
///
/// Let's look at a single ray of light. If you see it, it must have made its way from a light
/// source to your eye. The path it took could be quite complex. It may have entered some surface,
/// bounced around inside, before finally exiting somewhere else. We could simulate this. The
/// individual interactions are simple enough. However, as you might imagine, that is not feasible
/// in practice. It would be way too slow, and we don't represent surfaces and materials with such
/// granularity. Real surfaces have millions of small imperfections that change how light interacts
/// with it. But if we zoom out and squint a bit, the interaction looks much simpler. It looks like
/// the ray entered the surface at some point with some direction, whereafter it exited that same
/// point in another direction. That is what BSDFs model.
///
/// But we should be careful about "rays of light". In path tracing, we don't really model
/// individual rays of light. Rather, we model light paths. This might be a good time to look at
/// something concrete.
///
/// [`Bsdf`] is constructed with two parameters: `material` and `wo`. `material` is the material
/// parameters of the surface at the point of intersection. See [`Material`] for explanations.
/// `wo` is the direction that the light is going. The "o" means outgoing. This might seem
/// backwards, but it represents the backward nature of path tracers. They trace rays from the
/// camera to the light; exactly the opposite direction of the light itself.
///
/// The most fundamental function is [`Bsdf::eval`]. It takes a single parameter `wi`, which is the
/// input direction of the light (or more precisely, a vector pointing towards a direction where
/// light might be coming from). It returns a [`Vec3`] where the entries represent RGB values. The
/// values describe the fraction of red, green, and blue light that is scattered from direction
/// `wi` into direction `wo`, rather than absorbed. For a blue surface this could be something like
/// `[0.0, 1.0, 0.0]`, meaning that all but blue light is absorbed. For a mirror it would be 0 for
/// all channels unless `wi` and `wo` have the same angle to the normal vector. And speaking of
/// normal vector, it's important to note the space of `wi` and `wo`. They're in what's called
/// local space. In this space the normal is always `[0.0, 0.0, 1.0]`. See
/// [`crate::math::SurfaceBasis`] for more info.
///
/// Also note that `eval` returns the BSDF value itself, not the full contribution of a light path.
/// In reality, the distribution of light depends on the angle to the normal. This is exactly
/// described by the factor `wi.z`, which is the cosine of the angle to the normal. This factor
/// must be applied separately.
///
/// In path tracing we chase rays around a scene until it hits a light source. Each time a ray
/// intersects a surface, we must choose some direction `wi` for the ray to go next. We sample
/// this at random. The only requirement for the math to work out is that any direction `wi` where
/// `eval(wi)` is nonzero must be possible to sample. However, for the sake of efficiency, it's
/// preferable to sample directions approximately proportional to `eval(wi)`. That's exactly what
/// [`Bsdf::sample`] does.
///
/// [`Bsdf::density`] returns the probability density of a given sample `wi`, but note that the
/// density is already given by [`Sample`].
///
#[derive(Clone, Copy, Debug)]
pub struct Bsdf {
    fuzz: Fuzz,
    coat: Coat,
    metal: Metal,
    spec_refl: SpecularReflection,
    spec_trans: SpecularTransmission,
    diffuse: Diffuse,
    weights: PerLobe<Vec3>,
    probs: PerLobe<f32>,
    wo: Vec3,
}

impl Bsdf {
    /// Builds the lobes and computes sampling weights from `material` for outgoing direction `wo`.
    pub fn new(material: &Material, wo: Vec3) -> Self {
        let fuzz = Fuzz::from(material);
        let coat = Coat::from(material);
        let metal = Metal::from(material);
        let spec_refl = SpecularReflection::from(material);
        let spec_trans = SpecularTransmission::from(material);
        let diffuse = Diffuse::from(material);

        let (weights, probs) = compute_weights(
            material,
            wo,
            &fuzz,
            &coat,
            &metal,
            &spec_refl,
            &spec_trans,
            &diffuse,
        );

        Self {
            fuzz,
            coat,
            metal,
            spec_refl,
            spec_trans,
            diffuse,
            weights,
            probs,
            wo,
        }
    }

    /// Evaluates all the relevant lobes and returns the weighted sum.
    pub fn eval(&self, wi: Vec3) -> Vec3 {
        let (_, throughput) = self.eval_lobes(self.wo, wi, None);
        throughput
    }

    /// Samples a lobe proportional to its weight and evaluates the full BSDF. `None` is returned
    /// if it produces an invalid sample.
    pub fn sample<S: Sampler>(&self, rng: &mut S) -> Option<Sample> {
        self.sample_directional(self.wo, rng)
    }

    fn sample_directional<S: Sampler>(&self, wo: Vec3, rng: &mut S) -> Option<Sample> {
        let random_lobe = rng.next_f32();
        let mut cumulative = 0.0f32;

        for lobe in &LobeType::ALL {
            cumulative += self.probs[*lobe];
            if random_lobe < cumulative {
                let Sample {
                    wi,
                    density,
                    throughput: lobe_throughput,
                    ..
                } = self.sample_lobe(*lobe, wo, rng)?;

                let (mut densities, throughput) = self.eval_lobes(wo, wi, Some(*lobe));
                densities[*lobe] = density;

                return Some(Sample {
                    throughput: throughput + self.weights[*lobe] * lobe_throughput,
                    density: per_lobe_weighted_sum(&self.probs, &densities),
                    lobe_type: *lobe,
                    wi,
                });
            }
        }

        None
    }

    /// Returns the probability density of `wi`.
    pub fn density(&self, wi: Vec3) -> f32 {
        let (densities, _) = self.eval_lobes(self.wo, wi, None);
        per_lobe_weighted_sum(&self.probs, &densities)
    }

    fn eval_lobes(&self, wo: Vec3, wi: Vec3, skip: Option<LobeType>) -> (PerLobe<f32>, Vec3) {
        let mut throughput = Vec3::ZERO;

        macro_rules! eval {
            ($i:expr, $lobe:expr) => {
                if skip != Some($i) && self.probs[$i] > 0.0 {
                    let t = $lobe.eval(wo, wi);
                    throughput += self.weights[$i] * t;
                    $lobe.density(wo, wi)
                } else {
                    0.0
                }
            };
        }

        let densities = PerLobe::new([
            eval!(LobeType::Fuzz, self.fuzz),
            eval!(LobeType::Coat, self.coat),
            eval!(LobeType::Metal, self.metal),
            eval!(LobeType::SpecularReflection, self.spec_refl),
            eval!(LobeType::SpecularTransmission, self.spec_trans),
            eval!(LobeType::Diffuse, self.diffuse),
        ]);

        (densities, throughput)
    }

    fn sample_lobe<S: Sampler>(&self, lobe: LobeType, wo: Vec3, random: &mut S) -> Option<Sample> {
        match lobe {
            LobeType::Fuzz => self.fuzz.sample(random, wo),
            LobeType::Coat => self.coat.sample(random, wo),
            LobeType::Metal => self.metal.sample(random, wo),
            LobeType::SpecularReflection => self.spec_refl.sample(random, wo),
            LobeType::SpecularTransmission => self.spec_trans.sample(random, wo),
            LobeType::Diffuse => self.diffuse.sample(random, wo),
        }
    }
}

impl Lobe for Bsdf {
    fn eval(&self, wo: Vec3, wi: Vec3) -> Vec3 {
        let (_, throughput) = self.eval_lobes(wo, wi, None);
        throughput
    }

    fn sample<S: Sampler>(&self, random: &mut S, wo: Vec3) -> Option<Sample> {
        self.sample_directional(wo, random)
    }

    fn density(&self, wo: Vec3, wi: Vec3) -> f32 {
        let (densities, _) = self.eval_lobes(wo, wi, None);
        per_lobe_weighted_sum(&self.probs, &densities)
    }

    fn estimate_directional_albedo(&self, wo: Vec3) -> Vec3 {
        let albedos = PerLobe::new([
            self.fuzz.estimate_directional_albedo(wo),
            self.coat.estimate_directional_albedo(wo),
            self.metal.estimate_directional_albedo(wo),
            self.spec_refl.estimate_directional_albedo(wo),
            self.spec_trans.estimate_directional_albedo(wo),
            self.diffuse.estimate_directional_albedo(wo),
        ]);
        albedos
            .values()
            .zip(self.weights.values())
            .map(|(p, d)| p * d)
            .sum()
    }
}

fn per_lobe_weighted_sum(a: &PerLobe<f32>, b: &PerLobe<f32>) -> f32 {
    a.values().zip(b.values()).map(|(p, d)| p * d).sum()
}

fn albedos(
    material: &Material,
    wo: Vec3,
    fuzz: &Fuzz,
    coat: &Coat,
    metal: &Metal,
    spec_refl: &SpecularReflection,
    spec_trans: &SpecularTransmission,
    diffuse: &Diffuse,
) -> PerLobe<Vec3> {
    let fully_metallic = material.base_metalness == 1.0;
    let fully_transmissive = material.transmission_weight == 1.0;

    PerLobe::new([
        if material.fuzz_weight > 0.0 {
            fuzz.estimate_directional_albedo(wo)
        } else {
            Vec3::ZERO
        },
        if material.coat_weight > 0.0 {
            coat.estimate_directional_albedo(wo)
        } else {
            Vec3::ZERO
        },
        if material.base_metalness > 0.0 {
            metal.estimate_directional_albedo(wo)
        } else {
            Vec3::ZERO
        },
        if !fully_metallic {
            spec_refl.estimate_directional_albedo(wo)
        } else {
            Vec3::ZERO
        },
        if !fully_metallic && material.transmission_weight > 0.0 {
            spec_trans.estimate_directional_albedo(wo)
        } else {
            Vec3::ZERO
        },
        if !fully_metallic && !fully_transmissive {
            diffuse.estimate_directional_albedo(wo)
        } else {
            Vec3::ZERO
        },
    ])
}

fn compute_weights(
    material: &Material,
    wo: Vec3,
    fuzz: &Fuzz,
    coat: &Coat,
    metal: &Metal,
    spec_refl: &SpecularReflection,
    spec_trans: &SpecularTransmission,
    diffuse: &Diffuse,
) -> (PerLobe<Vec3>, PerLobe<f32>) {
    let albedos = albedos(
        material, wo, fuzz, coat, metal, spec_refl, spec_trans, diffuse,
    );

    let mut weights: PerLobe<Vec3> = PerLobe::from_fn(|_| Vec3::ZERO);

    // OpenPBR Eq. (81): fuzz attenuates everything below it.
    weights[LobeType::Fuzz] = Vec3::splat(material.fuzz_weight);
    let coated_base_weight =
        Vec3::ONE.lerp(Vec3::ONE - albedos[LobeType::Fuzz], material.fuzz_weight);
    weights[LobeType::Coat] = coated_base_weight * material.coat_weight;

    // OpenPBR Eq. (65–71): coat darkening of the base.
    let mut base_darkening = Vec3::ONE;
    if material.coat_weight > 0.0 && material.coat_darkening > 0.0 {
        let coat_base_interface = DielectricInterface::new(material);
        let coat_ior = Ior(material.coat_ior);

        // OpenPBR Eq. (65).
        // Internal reflections for a rough base.
        let internal_diffuse =
            1.0 - (1.0 - coat_ior.average_reflectance()) / material.coat_ior.powi(2);

        // OpenPBR Eq. (66):
        // Internal reflections for a smooth specular base.
        let internal_specular = coat_ior.reflectance(wo.cos_theta().abs());

        // OpenPBR Eq. (69).
        // Estimate the roughness of the dielectric base.
        let fresnel_weight =
            (material.specular_weight * coat_base_interface.ior.f0()).clamp(0.0, 1.0);
        let dielectric_roughness = lerp(1.0, material.specular_roughness, fresnel_weight);

        let metal_roughness = material.specular_roughness;

        // OpenPBR Eq. (68).
        // An approximation of the roughness of the base substrate.
        let base_roughness = lerp(
            dielectric_roughness,
            metal_roughness,
            material.base_metalness,
        );

        // OpenPBR Eq. (67).
        // Internal reflections, approximated based on roughness.
        let internal = lerp(internal_specular, internal_diffuse, base_roughness);

        // OpenPBR Eq. (64).
        // The darkening factor of the substrate based on the coat.
        let dielectric_base_albedo = albedos[LobeType::Diffuse].lerp(
            albedos[LobeType::SpecularTransmission],
            material.transmission_weight,
        );
        let base_albedo =
            dielectric_base_albedo.lerp(albedos[LobeType::Metal], material.base_metalness);
        let denom = (Vec3::ONE - base_albedo * internal).max(Vec3::splat(DENOM_TOLERANCE));
        let darkening_factor = Vec3::splat(1.0 - internal) / denom;

        // OpenPBR Eq. (70).
        base_darkening = Vec3::ONE.lerp(
            darkening_factor,
            material.coat_weight * material.coat_darkening,
        );
    }

    let base_weight = coated_base_weight
        * Vec3::ONE.lerp(
            base_darkening * material.coat_color * (Vec3::ONE - albedos[LobeType::Coat]),
            material.coat_weight,
        );

    weights[LobeType::Metal] = base_weight * material.base_metalness;

    let dielectric_base_weight = base_weight * (1.0 - material.base_metalness);
    weights[LobeType::SpecularReflection] =
        dielectric_base_weight * material.specular_color * material.specular_weight;
    weights[LobeType::SpecularTransmission] = dielectric_base_weight * material.transmission_weight;

    weights[LobeType::Diffuse] = (dielectric_base_weight * (1.0 - material.transmission_weight))
        * material.base_weight
        * (Vec3::ONE - albedos[LobeType::SpecularReflection]);

    // Normalize weights into sampling probabilities.
    let mut probs = PerLobe::from_fn(|i| (weights[i] * albedos[i]).length());
    let total = probs.values().sum::<f32>().max(DENOM_TOLERANCE);

    for p in probs.values_mut() {
        *p /= total;
    }

    (weights, probs)
}

fn lerp(a: f32, b: f32, v: f32) -> f32 {
    a * (1.0 - v) + b * v
}
