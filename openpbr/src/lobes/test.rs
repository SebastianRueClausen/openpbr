use std::f32::consts::PI;
use std::ops::Range;

use glam::{Vec2, Vec3};
use integrate::romberg::romberg_method;
use rand::{RngExt, SeedableRng};
use statrs::distribution::{ChiSquared, ContinuousCDF};

use super::{Bsdf, Coat, Dielectric, Diffuse, Fuzz, Metal};
use crate::math::SphericalCoordinates;
use crate::optics::{ChannelWeights, Channels};
use crate::{Material, Sample, lobes::Lobe};

/// Test that the given lobe has some desired properties. In particular:
/// - `lobe.sample` correctly samples the distribution of `density`.
/// - `lobe.eval` follows Helmholtz reciprocity. That is, for any pair of vectors `view` and `light`,
///   `lobe.eval(wi, wo) == lobe.eval(wo, wi)`.
/// - `lobe.eval` is energy conserving, meaning that it integrates to at most 1 over the sphere.
/// - There are no NaNs and infinites.
pub struct LobeTest<'a, L> {
    pub lobe: &'a L,
    pub sample_count: usize,
    /// The amount of bins to use for the frequency table on the theta axis.
    pub theta_bin_count: usize,
    /// The amount of bins to use for the frequency table on the phi axis.
    pub phi_bin_count: usize,
    pub theta_integrate_dim: usize,
    pub phi_integrate_dim: usize,
    /// Quadrature resolution used only for the whole-sphere energy-conservation check, kept
    /// separate from `theta_integrate_dim`/`phi_integrate_dim` since those are also used for the
    /// theta_bin_count * phi_bin_count frequency table and get very expensive to bump.
    pub energy_integrate_dim: usize,
    /// The minimum expected frequency for each bin. If the expected frequency in a bin is less
    /// than this, it is pooled into an outlier bin. This is because there will be a lot of
    /// variance in the extremes of the distribution unless `sample_count` is very higher.
    /// Therefore, if it is pooled together, the variance will be averaged out.
    pub min_expected_freq: f32,
    /// The view direction to test, or a random one from the upper hemisphere if `None`. Set it to
    /// a direction below the surface to test a lobe as seen from inside.
    pub wo: Option<Vec3>,
}

impl<'a, B: Lobe + Sync> LobeTest<'a, B> {
    /// Generate a frequency table for the given view direction by sampling `sample` of the lobe.
    fn freq_table(&self, wo: Vec3, rng: &mut impl rand::Rng) -> Vec<f32> {
        let theta_factor = self.theta_bin_count as f32 / PI;
        let phi_factor = self.phi_bin_count as f32 / (2.0 * PI);

        let mut bins = vec![0.0f32; self.theta_bin_count * self.phi_bin_count];

        for _ in 0..self.sample_count {
            let Some(Sample { wi, .. }) = self.lobe.sample(rng, wo) else {
                continue;
            };

            let theta = wi.cos_theta().acos() * theta_factor;

            let mut phi = f32::atan2(wi.y, wi.x) * phi_factor;
            if phi < 0.0 {
                phi += 2.0 * PI * phi_factor;
            }

            let theta_bin = (theta.floor() as usize).min(self.theta_bin_count - 1);
            let phi_bin = (phi.floor() as usize).min(self.phi_bin_count - 1);

            bins[theta_bin * self.phi_bin_count + phi_bin] += 1.0;
        }

        bins
    }

    fn integrated_freq_table(&self, wo: Vec3) -> Vec<f32> {
        let theta_factor = PI / self.theta_bin_count as f32;
        let phi_factor = 2.0 * PI / self.phi_bin_count as f32;
        let mut bins = Vec::with_capacity(self.theta_bin_count * self.phi_bin_count);

        for theta_bin in 0..self.theta_bin_count {
            let theta_range =
                theta_factor * theta_bin as f32..theta_factor * (theta_bin + 1) as f32;

            for phi_bin in 0..self.phi_bin_count {
                let phi_range = phi_factor * phi_bin as f32..phi_factor * (phi_bin + 1) as f32;
                let integral = integrate(
                    theta_range.clone(),
                    phi_range,
                    self.theta_integrate_dim,
                    self.phi_integrate_dim,
                    |theta, phi| {
                        let density = self
                            .lobe
                            .density(wo, Vec3::from_spherical_coordinates(theta, phi));
                        density * theta.sin()
                    },
                );
                bins.push(integral * self.sample_count as f32);
            }
        }

        bins
    }

    fn chi_squared_test(&self, freqs: &[f32], expected_freqs: &[f32]) -> f32 {
        let mut cells: Vec<_> = expected_freqs
            .iter()
            .copied()
            .zip(freqs.iter().copied())
            .collect();
        cells.sort_by(|(a, _), (b, _)| a.partial_cmp(b).unwrap());

        let (mut pooled_freqs, mut pooled_expected_freqs) = (0.0, 0.0);
        let (mut chi_squared, mut dof) = (0.0, 0);

        let mut update = |expected_freq: f32, freq: f32| {
            chi_squared += (freq - expected_freq).powi(2) / expected_freq;
            dof += 1;
        };

        for (expected_freq, freq) in cells.into_iter() {
            if expected_freq == 0.0 {
                assert!(
                    freq <= self.sample_count as f32 * 1e-3,
                    "expected frequency is zero, but observed frequency is {freq}",
                );
            } else if expected_freq < self.min_expected_freq
                || pooled_expected_freqs > 0.0 && pooled_expected_freqs < self.min_expected_freq
            {
                pooled_freqs += freq;
                pooled_expected_freqs += expected_freq;
            } else {
                update(expected_freq, freq);
            }
        }

        if pooled_expected_freqs > 0.0 || pooled_freqs > 0.0 {
            update(pooled_expected_freqs, pooled_freqs);
        }

        1.0 - ChiSquared::new(dof as f64 - 1.0)
            .expect("failed to create distribution")
            .cdf(chi_squared.into()) as f32
    }

    pub fn run(&self, rng: &mut impl rand::Rng) {
        let significance_level: f32 = 0.01;

        let wo = self.wo.unwrap_or_else(|| uniform_hemisphere(rng.random()));

        let expected_freqs = self.integrated_freq_table(wo);

        // `expected_freqs.iter().sum::<f32>()` should be close to `self.sample_count`, but the
        // integration does not seem to accurate enough to reliably test it.

        let freqs = self.freq_table(wo, rng);

        let pval = self.chi_squared_test(&freqs, &expected_freqs);
        assert!(
            pval > significance_level,
            "p-value is too small: {pval} <= {significance_level}, `lobe.sample` does not follow the distribution of `lobe.density`"
        );

        // Test Helmholtz reciprocity.
        for _ in 0..self.sample_count {
            let wo = uniform_hemisphere(rng.random());
            let wi = uniform_hemisphere(rng.random());
            let a = self.lobe.eval(wo, wi);
            let b = self.lobe.eval(wi, wo);
            let error = throughput_error(&a, &b);
            for error in error.to_array().into_iter() {
                assert!(error <= 1e-3, "lobe is not reciprocal: {a:?} != {b:?}");
            }
        }

        // Test energy conservation.
        //
        // Uses |cos_theta| so the integral is correct for both BRDFs (upper hemisphere, where
        // cos_theta is naturally positive) and BTDFs (lower hemisphere, where raw cos_theta would
        // be negative and cancel the positive eval, making the test trivially pass).
        for channel in 0..=2 {
            let energy = integrate(
                0.0..PI,
                0.0..2.0 * PI,
                self.energy_integrate_dim,
                self.energy_integrate_dim,
                |theta, phi| {
                    let wi = Vec3::from_spherical_coordinates(theta, phi);
                    self.lobe.eval(wo, wi)[channel] * wi.cos_theta().abs() * wi.sin_theta()
                },
            );
            assert!(
                energy < 1.0 + 1e-3,
                "lobe does not conserve energy: {energy} (should be less than 1)"
            );
        }
    }
}

/// Relative error between two throughputs. Adds a small epsilon to avoid 0/0 when both sides are
/// exactly zero (which would produce NaN and a spurious assertion failure).
fn throughput_error(a: &Vec3, b: &Vec3) -> Vec3 {
    let denom = a.abs().max(b.abs()) + Vec3::splat(1e-7);
    (*a - *b).abs() / denom
}

fn uniform_hemisphere(random: Vec2) -> Vec3 {
    let cos_theta = random.x;
    let radius = (1.0 - cos_theta.powi(2)).max(0.0).sqrt();
    let phi = random.y * 2.0 * PI;
    Vec3::new(radius * phi.cos(), radius * phi.sin(), cos_theta)
}

fn integrate<F: Fn(f32, f32) -> f32 + Sync + Send + Copy>(
    xs: Range<f32>,
    ys: Range<f32>,
    x_dim: usize,
    y_dim: usize,
    f: F,
) -> f32 {
    let outer = move |y| romberg_method(move |x| f(x, y) as f64, xs.start, xs.end, x_dim);
    romberg_method(outer, ys.start, ys.end, y_dim) as f32
}

fn standard_test<'a, L: Lobe + Sync>(lobe: &'a L) -> LobeTest<'a, L> {
    LobeTest {
        lobe,
        sample_count: 100_000,
        theta_bin_count: 60,
        phi_bin_count: 120,
        theta_integrate_dim: 7,
        phi_integrate_dim: 7,
        energy_integrate_dim: 7,
        min_expected_freq: 2.0,
        wo: None,
    }
}

#[test]
fn diffuse_smooth() {
    let m = Material {
        base_diffuse_roughness: 0.0,
        ..Material::default()
    };
    standard_test(&Diffuse::from(&m)).run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(1));
}

#[test]
fn diffuse_rough() {
    let m = Material {
        base_diffuse_roughness: 0.8,
        ..Material::default()
    };
    standard_test(&Diffuse::from(&m)).run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(2));
}

#[test]
fn diffuse_colored() {
    let m = Material {
        base_color: Vec3::new(0.8, 0.3, 0.1),
        base_diffuse_roughness: 0.4,
        ..Material::default()
    };
    standard_test(&Diffuse::from(&m)).run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(3));
}

#[test]
fn fuzz_low_roughness() {
    let m = Material {
        fuzz_color: Vec3::ONE,
        fuzz_roughness: 0.2,
        ..Material::default()
    };
    standard_test(&Fuzz::from(&m)).run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(10));
}

#[test]
fn fuzz_mid_roughness() {
    let m = Material {
        fuzz_color: Vec3::ONE,
        fuzz_roughness: 0.5,
        ..Material::default()
    };
    standard_test(&Fuzz::from(&m)).run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(11));
}

#[test]
fn fuzz_high_roughness() {
    let m = Material {
        fuzz_color: Vec3::ONE,
        fuzz_roughness: 0.9,
        ..Material::default()
    };
    standard_test(&Fuzz::from(&m)).run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(12));
}

#[test]
fn metal_isotropic() {
    let m = Material {
        specular_roughness: 0.3,
        ..Material::default()
    };
    standard_test(&Metal::from(&m)).run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(20));
}

#[test]
fn metal_rough() {
    let m = Material {
        specular_roughness: 0.7,
        ..Material::default()
    };
    standard_test(&Metal::from(&m)).run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(21));
}

#[test]
fn metal_anisotropic() {
    let m = Material {
        specular_roughness: 0.3,
        specular_roughness_anisotropy: 0.5,
        ..Material::default()
    };
    standard_test(&Metal::from(&m)).run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(22));
}

#[test]
fn metal_anisotropic_rotated() {
    let m = Material {
        specular_roughness: 0.3,
        specular_roughness_anisotropy: 0.5,
        specular_rotation: 0.25,
        ..Material::default()
    };
    standard_test(&Metal::from(&m)).run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(23));
}

#[test]
fn coat_smooth() {
    let m = Material {
        coat_ior: 1.6,
        coat_roughness: 0.2,
        ..Material::default()
    };
    standard_test(&Coat::from(&m)).run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(30));
}

#[test]
fn coat_rough() {
    let m = Material {
        coat_ior: 1.6,
        coat_roughness: 0.7,
        ..Material::default()
    };
    standard_test(&Coat::from(&m)).run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(31));
}

#[test]
fn coat_anisotropic() {
    let m = Material {
        coat_ior: 1.6,
        coat_roughness: 0.3,
        coat_roughness_anisotropy: 0.5,
        ..Material::default()
    };
    standard_test(&Coat::from(&m)).run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(32));
}

#[test]
fn dielectric_reflection_smooth() {
    let m = Material {
        specular_roughness: 0.3,
        ..Material::default()
    };
    standard_test(&Dielectric::from(&m))
        .run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(40));
}

#[test]
fn dielectric_reflection_rough() {
    let m = Material {
        specular_roughness: 0.7,
        ..Material::default()
    };
    standard_test(&Dielectric::from(&m))
        .run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(41));
}

#[test]
fn dielectric_reflection_with_coat() {
    let m = Material {
        specular_roughness: 0.3,
        coat_weight: 0.8,
        coat_ior: 1.6,
        ..Material::default()
    };
    standard_test(&Dielectric::from(&m))
        .run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(43));
}

#[test]
fn dielectric_reflection_anisotropic() {
    let m = Material {
        specular_roughness: 0.3,
        specular_roughness_anisotropy: 0.5,
        ..Material::default()
    };
    standard_test(&Dielectric::from(&m))
        .run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(43));
}

#[test]
fn dielectric_reflection_anisotropic_rotated() {
    let m = Material {
        specular_roughness: 0.3,
        specular_roughness_anisotropy: 0.5,
        specular_rotation: 0.25,
        ..Material::default()
    };
    standard_test(&Dielectric::from(&m))
        .run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(44));
}

#[test]
fn dielectric_transmission_standard() {
    let m = Material {
        specular_roughness: 0.3,
        specular_ior: 1.5,
        transmission_weight: 1.0,
        ..Material::default()
    };
    standard_test(&Dielectric::from(&m))
        .run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(50));
}

#[test]
fn dielectric_transmission_rough() {
    let m = Material {
        specular_roughness: 0.7,
        specular_ior: 1.5,
        transmission_weight: 1.0,
        ..Material::default()
    };
    standard_test(&Dielectric::from(&m))
        .run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(51));
}

#[test]
fn dielectric_transmission_high_ior() {
    let m = Material {
        specular_roughness: 0.3,
        specular_ior: 2.0,
        transmission_weight: 1.0,
        ..Material::default()
    };
    let lobe = Dielectric::from(&m);
    LobeTest {
        energy_integrate_dim: 10,
        ..standard_test(&lobe)
    }
    .run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(52));
}

fn view_dir(cos_theta: f32) -> Vec3 {
    Vec3::new((1.0 - cos_theta * cos_theta).sqrt(), 0.0, cos_theta)
}

#[test]
fn bsdf_diffuse() {
    let m = Material {
        base_color: Vec3::new(0.6, 0.4, 0.2),
        base_diffuse_roughness: 0.3,
        ..Material::default()
    };
    standard_test(&Bsdf::new(&m, view_dir(0.7)))
        .run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(100));
}

#[test]
fn bsdf_metallic() {
    let m = Material {
        base_color: Vec3::new(0.9, 0.7, 0.3),
        base_metalness: 1.0,
        specular_roughness: 0.3,
        ..Material::default()
    };
    standard_test(&Bsdf::new(&m, view_dir(0.7)))
        .run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(101));
}

#[test]
fn bsdf_dielectric_with_coat() {
    let m = Material {
        base_color: Vec3::new(0.8, 0.2, 0.2),
        specular_roughness: 0.2,
        coat_weight: 1.0,
        coat_ior: 1.6,
        coat_roughness: 0.1,
        coat_darkening: 1.0,
        ..Material::default()
    };
    standard_test(&Bsdf::new(&m, view_dir(0.5)))
        .run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(102));
}

#[test]
fn bsdf_glass() {
    let m = Material {
        base_color: Vec3::ONE,
        specular_roughness: 0.1,
        specular_ior: 1.5,
        transmission_weight: 1.0,
        transmission_color: Vec3::new(0.9, 0.95, 1.0),
        ..Material::default()
    };
    standard_test(&Bsdf::new(&m, view_dir(0.7)))
        .run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(103));
}

#[test]
fn bsdf_fuzzy_diffuse() {
    let m = Material {
        base_color: Vec3::new(0.4, 0.4, 0.5),
        base_diffuse_roughness: 0.3,
        fuzz_weight: 0.3,
        fuzz_color: Vec3::new(0.6, 0.6, 0.7),
        fuzz_roughness: 0.5,
        ..Material::default()
    };
    standard_test(&Bsdf::new(&m, view_dir(0.7)))
        .run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(104));
}

#[test]
fn bsdf_complex_layered() {
    // Metallic base under a rough coat with fuzz on top, exercising all layers together.
    let m = Material {
        base_color: Vec3::new(0.7, 0.5, 0.2),
        base_metalness: 0.8,
        specular_roughness: 0.4,
        specular_roughness_anisotropy: 0.3,
        coat_weight: 0.5,
        coat_ior: 1.6,
        coat_roughness: 0.4,
        coat_darkening: 1.0,
        fuzz_weight: 0.2,
        fuzz_color: Vec3::ONE,
        fuzz_roughness: 0.4,
        ..Material::default()
    };
    standard_test(&Bsdf::new(&m, view_dir(0.6)))
        .run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(105));
}

#[test]
fn dielectric_transmission_colored() {
    let m = Material {
        specular_roughness: 0.3,
        specular_ior: 1.5,
        transmission_weight: 1.0,
        transmission_color: Vec3::new(0.5, 0.8, 1.0),
        ..Material::default()
    };
    standard_test(&Dielectric::from(&m))
        .run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(53));
}

#[test]
fn bsdf_glass_with_coat_standard() {
    let m = Material {
        base_color: Vec3::ONE,
        specular_roughness: 0.2,
        specular_ior: 1.5,
        transmission_weight: 1.0,
        transmission_color: Vec3::new(0.9, 0.95, 1.0),
        coat_weight: 1.0,
        coat_ior: 1.6,
        coat_roughness: 0.1,
        coat_darkening: 1.0,
        ..Material::default()
    };
    standard_test(&Bsdf::new(&m, view_dir(0.5)))
        .run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(999));
}

#[test]
fn dielectric_reflection_thin_film() {
    let m = Material {
        specular_roughness: 0.3,
        thin_film_weight: 1.0,
        thin_film_thickness: 0.5,
        thin_film_ior: 1.4,
        ..Material::default()
    };
    standard_test(&Dielectric::from(&m))
        .run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(60));
}

#[test]
fn metal_thin_film() {
    let m = Material {
        base_metalness: 1.0,
        specular_roughness: 0.3,
        thin_film_weight: 1.0,
        thin_film_thickness: 0.3,
        thin_film_ior: 1.3,
        ..Material::default()
    };
    standard_test(&Metal::from(&m)).run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(61));
}

#[test]
fn bsdf_metal_thin_film_with_coat() {
    let m = Material {
        base_color: Vec3::new(0.9, 0.7, 0.3),
        base_metalness: 1.0,
        specular_roughness: 0.3,
        coat_weight: 0.6,
        coat_ior: 1.6,
        coat_roughness: 0.2,
        thin_film_weight: 1.0,
        thin_film_thickness: 0.4,
        thin_film_ior: 1.35,
        ..Material::default()
    };
    standard_test(&Bsdf::new(&m, view_dir(0.6)))
        .run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(62));
}

/// Thin-film reflectance must never exceed 1 or fall below 0, and should reduce back to the
/// bare Fresnel term once the film weight is zero.
#[test]
fn thin_film_reflectance_bounds_and_disable() {
    use crate::optics::{Ior, RgbIor};
    use crate::thin_film::{dielectric_reflectance, metal_reflectance};

    for cos_theta_i in [0.05, 0.3, 0.7, 1.0] {
        let dielectric = dielectric_reflectance(
            cos_theta_i,
            Ior(1.0),
            Ior(1.4),
            RgbIor::splat(Ior(1.5)),
            500.0,
        );
        let metal = metal_reflectance(
            cos_theta_i,
            Ior(1.0),
            Ior(1.4),
            Vec3::new(0.9, 0.7, 0.3),
            Vec3::ONE,
            500.0,
        );

        for channel in 0..3 {
            assert!(
                (0.0..=1.0).contains(&dielectric[channel]),
                "dielectric reflectance out of bounds: {:?}",
                dielectric
            );
            assert!(
                (0.0..=1.0).contains(&metal[channel]),
                "metal reflectance out of bounds: {:?}",
                metal
            );
        }
    }

    let m = Material {
        specular_roughness: 0.3,
        thin_film_weight: 0.0,
        thin_film_thickness: 0.5,
        thin_film_ior: 1.4,
        ..Material::default()
    };
    let with_disabled_thin_film = Dielectric::from(&m);
    let mut m_no_thin_film = m;
    m_no_thin_film.thin_film_thickness = 0.0;
    let without_thin_film_field = Dielectric::from(&m_no_thin_film);

    let wo = view_dir(0.6);
    let wi = view_dir(0.8);
    let a = with_disabled_thin_film.eval(wo, wi);
    let b = without_thin_film_field.eval(wo, wi);
    assert!(
        (a - b).abs().max_element() < 1e-6,
        "zero thin-film weight should match no thin film at all: {a:?} vs {b:?}"
    );
}

/// A dispersive material with `transmission_dispersion_scale` of `0.0` doesn't disperse at all,
/// and must reduce exactly to the non-dispersive lobe.
#[test]
fn dielectric_dispersion_disabled() {
    let m = Material {
        specular_roughness: 0.3,
        specular_ior: 1.5,
        transmission_weight: 1.0,
        transmission_dispersion_scale: 0.0,
        transmission_dispersion_abbe_number: 20.0,
        ..Material::default()
    };
    let dispersive = Dielectric::from(&m);

    let m_plain = Material {
        transmission_dispersion_abbe_number: 0.0,
        ..m
    };
    let plain = Dielectric::from(&m_plain);

    let wo = view_dir(0.6);
    for wi in [view_dir(0.8), -view_dir(0.4), -view_dir(0.9)] {
        let a = dispersive.eval(wo, wi);
        let b = plain.eval(wo, wi);
        assert!(
            (a - b).abs().max_element() < 1e-6,
            "zero dispersion scale should match no dispersion: {a:?} vs {b:?}"
        );
        assert!((dispersive.density(wo, wi) - plain.density(wo, wi)).abs() < 1e-6);
    }
}

/// Dispersion must actually split the channels: blue is refracted more strongly than red, so a
/// given refracted direction can only be reached by one of them.
#[test]
fn dielectric_dispersion_splits_channels() {
    let m = Material {
        // Smooth enough that the channels barely overlap.
        specular_roughness: 0.05,
        specular_ior: 1.5,
        transmission_weight: 1.0,
        transmission_dispersion_scale: 1.0,
        transmission_dispersion_abbe_number: 20.0,
        ..Material::default()
    };
    let lobe = Dielectric::from(&m);

    let interface = lobe.interface.relative_ior(true);
    let (red, blue) = (interface.channel(0), interface.channel(2));
    assert!(
        blue.0 > red.0,
        "blue should see a higher index than red: {blue:?} vs {red:?}"
    );

    // Refract straight through a flat microfacet: each channel comes out at its own angle.
    let wo = view_dir(0.5);
    let normal = Vec3::Z;
    let red_wi = red.inverse().refract(wo, normal).unwrap();
    let blue_wi = blue.inverse().refract(wo, normal).unwrap();
    assert!(
        blue_wi.cos_theta().abs() > red_wi.cos_theta().abs(),
        "blue should bend further towards the normal: {red_wi:?} vs {blue_wi:?}"
    );

    // Along red's refracted direction, red dominates; along blue's, blue does.
    let along_red = lobe.eval(wo, red_wi);
    let along_blue = lobe.eval(wo, blue_wi);
    assert!(
        along_red.x > along_red.z,
        "red should dominate along its own refraction: {along_red:?}"
    );
    assert!(
        along_blue.z > along_blue.x,
        "blue should dominate along its own refraction: {along_blue:?}"
    );
}

#[test]
fn dielectric_transmission_dispersive() {
    let m = Material {
        specular_roughness: 0.3,
        specular_ior: 1.5,
        transmission_weight: 1.0,
        transmission_dispersion_scale: 1.0,
        transmission_dispersion_abbe_number: 20.0,
        ..Material::default()
    };
    standard_test(&Dielectric::from(&m))
        .run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(70));
}

#[test]
fn dielectric_transmission_dispersive_smooth() {
    let m = Material {
        specular_roughness: 0.1,
        specular_ior: 1.5,
        transmission_weight: 1.0,
        transmission_dispersion_scale: 1.0,
        transmission_dispersion_abbe_number: 20.0,
        ..Material::default()
    };
    standard_test(&Dielectric::from(&m))
        .run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(71));
}

#[test]
fn bsdf_glass_dispersive() {
    let m = Material {
        base_color: Vec3::ONE,
        specular_roughness: 0.2,
        specular_ior: 1.5,
        transmission_weight: 1.0,
        transmission_dispersion_scale: 1.0,
        transmission_dispersion_abbe_number: 20.0,
        ..Material::default()
    };
    standard_test(&Bsdf::new(&m, view_dir(0.7)))
        .run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(72));
}

#[test]
fn dielectric_internal_reflection() {
    let m = Material {
        specular_roughness: 0.3,
        specular_ior: 1.5,
        transmission_weight: 1.0,
        ..Material::default()
    };
    let lobe = Dielectric::from(&m);

    // Past the critical angle, everything is reflected back inside.
    let wo = -view_dir(0.3);
    let wi = -view_dir(0.3) * Vec3::new(-1.0, -1.0, 1.0);
    assert!(
        lobe.eval(wo, wi).min_element() > 0.0,
        "total internal reflection should not vanish"
    );
    assert!(lobe.density(wo, wi) > 0.0);

    LobeTest {
        wo: Some(-view_dir(0.4)),
        ..standard_test(&lobe)
    }
    .run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(80));
}

#[test]
fn dielectric_internal_reflection_dispersive() {
    let m = Material {
        specular_roughness: 0.3,
        specular_ior: 1.5,
        transmission_weight: 1.0,
        transmission_dispersion_scale: 1.0,
        transmission_dispersion_abbe_number: 20.0,
        ..Material::default()
    };
    LobeTest {
        wo: Some(-view_dir(0.4)),
        ..standard_test(&Dielectric::from(&m))
    }
    .run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(81));
}

#[test]
fn bsdf_glass_from_inside() {
    let m = Material {
        base_color: Vec3::ONE,
        specular_roughness: 0.2,
        specular_ior: 1.5,
        transmission_weight: 1.0,
        transmission_dispersion_scale: 1.0,
        transmission_dispersion_abbe_number: 20.0,
        ..Material::default()
    };
    let wo = -view_dir(0.4);
    let lobe = Bsdf::new(&m, wo);
    LobeTest {
        wo: Some(wo),
        energy_integrate_dim: 10,
        ..standard_test(&lobe)
    }
    .run(&mut rand::rngs::Xoshiro256PlusPlus::seed_from_u64(82));
}

#[test]
fn dielectric_sample_agrees_with_eval_from_inside() {
    let mut rng = rand::rngs::Xoshiro256PlusPlus::seed_from_u64(90);

    for dispersion_scale in [0.0, 1.0] {
        let m = Material {
            specular_roughness: 0.3,
            specular_ior: 1.5,
            transmission_weight: 1.0,
            transmission_dispersion_scale: dispersion_scale,
            transmission_dispersion_abbe_number: 20.0,
            ..Material::default()
        };
        let lobe = Dielectric::from(&m);

        // Beyond the critical angle, so most of the light is reflected back inside, but the
        // microfacets that are steep enough still let some of it out.
        let wo = -view_dir(0.4);

        let (mut reflected, mut transmitted) = (0, 0);
        for _ in 0..2000 {
            let Some(sample) = lobe.sample(&mut rng, wo) else {
                continue;
            };

            if wo.is_in_same_hemisphere(&sample.wi) {
                reflected += 1;
            } else {
                transmitted += 1;
            }

            let density = lobe.density(wo, sample.wi);
            assert!(
                density > 0.0,
                "sampled a direction that `density` says is impossible: {:?}",
                sample.wi
            );
            assert!(
                (density - sample.density).abs() / density.max(sample.density) < 1e-3,
                "density {density} disagrees with the sample's own {}",
                sample.density
            );

            let eval = lobe.eval(wo, sample.wi);
            let error = throughput_error(&eval, &sample.throughput);
            assert!(
                error.max_element() < 1e-3,
                "eval {eval:?} disagrees with the sample's throughput {:?}",
                sample.throughput
            );
        }

        assert!(
            reflected > 0 && transmitted > 0,
            "expected both branches to be sampled, got {reflected} reflected and {transmitted} transmitted"
        );
    }
}

/// Refracting through a dispersive interface commits the path to a single channel, since each
/// channel leaves in its own direction and a ray can only travel one of them. Nothing else does,
/// and a path that has committed stays where it is.
#[test]
fn dispersive_refraction_commits_to_a_channel() {
    let dispersive = Material {
        specular_roughness: 0.1,
        specular_ior: 1.5,
        transmission_weight: 1.0,
        transmission_dispersion_scale: 1.0,
        transmission_dispersion_abbe_number: 20.0,
        ..Material::default()
    };
    let plain = Material {
        transmission_dispersion_scale: 0.0,
        ..dispersive
    };

    let mut rng = rand::rngs::Xoshiro256PlusPlus::seed_from_u64(73);
    let wo = view_dir(0.8);

    let (mut refracted, mut reflected) = (0, 0);

    for _ in 0..2000 {
        let Some(sample) = Dielectric::from(&dispersive).sample(&mut rng, wo) else {
            continue;
        };

        if wo.is_in_same_hemisphere(&sample.wi) {
            reflected += 1;
            assert_eq!(
                sample.channel,
                Channels::All,
                "a reflection sends every channel the same way, so it commits to none"
            );
            continue;
        }

        refracted += 1;
        let Channels::Single(channel) = sample.channel else {
            panic!("a dispersive refraction has to commit to a channel");
        };

        // A path that already follows a channel refracts along that one and no other, so there is
        // nothing left for the next interface to commit it to.
        let followed = Channels::Single((channel + 1) % 3);
        let committed = Dielectric {
            channels: followed,
            ..Dielectric::from(&dispersive)
        };
        let Some(next) = committed.sample(&mut rng, -sample.wi) else {
            continue;
        };
        assert_eq!(
            followed.commit(next.channel),
            followed,
            "a path that has committed stays on its channel"
        );

        let Some(plain_sample) = Dielectric::from(&plain).sample(&mut rng, wo) else {
            continue;
        };
        assert_eq!(
            plain_sample.channel,
            Channels::All,
            "an interface that doesn't disperse has no channel to pick"
        );
        assert!(
            (plain_sample.channel_densities - Vec3::splat(plain_sample.density))
                .abs()
                .max_element()
                < 1e-3,
            "without dispersion every channel is sampled with the same density"
        );
    }

    assert!(
        refracted > 0 && reflected > 0,
        "expected both branches to be sampled, got {reflected} reflected and {refracted} refracted"
    );
}

/// Walks a path through `refractions` dielectric interfaces, following whichever channel it commits
/// to, and returns the mean and the relative standard deviation of what it carries out.
///
/// This is the estimator the renderer runs: the throughput divided by the density it was sampled
/// with, weighted, once, by how likely the channels it did not follow were to have built the same
/// path.
fn walk_through_glass(
    material: &Material,
    refractions: usize,
    rng: &mut impl rand::Rng,
) -> (Vec3, Vec3) {
    const PATHS: usize = 20_000;

    let lobe = Dielectric::from(material);
    let mut walked: Vec<Vec3> = Vec::new();

    'paths: for _ in 0..PATHS {
        let mut throughput = Vec3::ONE;
        let mut channel = Channels::All;
        let mut weights = ChannelWeights::default();
        let mut wo = view_dir(0.8);

        for _ in 0..refractions {
            let interface = Dielectric {
                channels: channel,
                ..lobe
            };
            let Some(sample) = interface.sample(rng, wo) else {
                continue 'paths;
            };

            // Only follow the paths that refract all the way through.
            if wo.is_in_same_hemisphere(&sample.wi) {
                continue 'paths;
            }

            throughput *= sample.throughput * sample.wi.cos_theta().abs() / sample.density;
            weights.scatter(sample.channel_densities, sample.density);
            channel = channel.commit(sample.channel);
            wo = -sample.wi;
        }

        walked.push(throughput * weights.weight());
    }

    let count = walked.len() as f32;
    assert!(count > 0.0, "no path made it through the glass");

    let mean = walked.iter().copied().sum::<Vec3>() / count;
    let variance = walked
        .iter()
        .map(|value| (*value - mean) * (*value - mean))
        .sum::<Vec3>()
        / count;

    (
        mean,
        Vec3::from_array(variance.to_array().map(f32::sqrt)) / mean,
    )
}

/// Dispersion splits where the light goes, not how much of it there is: the light that makes it
/// through a slab of clear glass is the same with dispersion as without, however many interfaces it
/// crosses on the way.
///
/// This is what breaks if a path drops the channels it didn't follow, or if it is charged for
/// picking one more than once.
#[test]
fn dispersion_conserves_energy_through_glass() {
    let mut rng = rand::rngs::Xoshiro256PlusPlus::seed_from_u64(74);

    for roughness in [0.05, 0.3] {
        let dispersive = Material {
            specular_roughness: roughness,
            specular_ior: 1.5,
            transmission_weight: 1.0,
            transmission_dispersion_scale: 1.0,
            transmission_dispersion_abbe_number: 20.0,
            ..Material::default()
        };
        let plain = Material {
            transmission_dispersion_scale: 0.0,
            ..dispersive
        };

        for refractions in [1, 2, 4] {
            let (dispersive_mean, _) = walk_through_glass(&dispersive, refractions, &mut rng);
            let (plain_mean, _) = walk_through_glass(&plain, refractions, &mut rng);

            let error = throughput_error(&dispersive_mean, &plain_mean);
            assert!(
                error.max_element() < 0.06,
                "dispersion changed how much light got through {refractions} interfaces at \
                 roughness {roughness}: {dispersive_mean:?} vs {plain_mean:?}"
            );
        }
    }
}

/// The cost of following a single channel is paid once, over the whole path, and not again at every
/// interface the path crosses. Paid per interface it compounds, and a path through a solid piece of
/// glass, in one face and out the other, comes back with several times the noise for it.
///
/// Smooth glass is where this bites: the channels refract far enough apart that each interface can
/// only really be crossed by the one channel the path follows.
#[test]
fn dispersion_noise_does_not_compound() {
    let glass = Material {
        specular_roughness: 0.05,
        specular_ior: 1.5,
        transmission_weight: 1.0,
        transmission_dispersion_scale: 1.0,
        transmission_dispersion_abbe_number: 20.0,
        ..Material::default()
    };

    let mut rng = rand::rngs::Xoshiro256PlusPlus::seed_from_u64(75);

    let (_, once) = walk_through_glass(&glass, 1, &mut rng);
    let (_, four_times) = walk_through_glass(&glass, 4, &mut rng);

    // Refracting four times can only be as noisy as refracting once, give or take: every interface
    // after the first sends the path along the channel it already follows, which costs it nothing.
    assert!(
        four_times.max_element() < 1.15 * once.max_element(),
        "noise grew with the number of interfaces crossed: {once:?} then {four_times:?}"
    );
}
