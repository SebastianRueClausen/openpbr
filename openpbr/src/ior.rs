use glam::Vec3;
use num_complex::Complex32 as Complex;

use crate::consts::{DENOM_TOLERANCE, IOR_EPSILON};

/// A relative index of refraction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ior(pub f32);

impl Ior {
    pub const VACUUM: Ior = Ior(1.0);

    pub fn new(ratio: f32) -> Self {
        Self(ratio)
    }

    /// The ratio as seen from the other side of the interface.
    pub fn inverse(self) -> Self {
        Self(1.0 / self.0)
    }

    /// The ratio seen by a ray incident from the given side, where `self` is defined as seen
    /// from outside.
    pub fn relative(self, from_outside: bool) -> Self {
        if from_outside { self } else { self.inverse() }
    }

    /// Refract `wo` for `normal`. `None` if it's a total internal reflection.
    pub fn refract(self, wo: Vec3, normal: Vec3) -> Option<Vec3> {
        (-wo).refract(normal, self.0).try_normalize()
    }

    /// Normal-incidence reflectance, F0. OpenPBR Eq. (25).
    pub fn normal_reflectance(self) -> f32 {
        ((1.0 - self.0) / (1.0 + self.0)).powi(2)
    }

    /// Full unpolarized dielectric Fresnel reflectance at the given angle.
    pub fn reflectance(self, cos_theta: f32) -> f32 {
        let Some(refracted_cos_theta) = self.refracted_cos_theta(cos_theta) else {
            return 1.0;
        };

        let Polarized { s, p } =
            reflection_coefficient(self, Self::VACUUM, cos_theta, refracted_cos_theta);

        0.5 * (s.powi(2) + p.powi(2))
    }

    /// Cosine-weighted hemispherical average of the dielectric Fresnel reflectance.
    pub fn average_reflectance(self) -> f32 {
        fn dielectric_factor(ior: f32) -> f32 {
            // OpenPBR Eq. (102)
            ((10893.0 * ior - 1438.2) / (-774.4 * ior.powi(2) + 10212.0 * ior + 1.0)).ln()
        }

        if self.0 > 1.0 {
            dielectric_factor(self.0)
        } else if self.0 < 1.0 {
            1.0 - self.0.powi(2) * (1.0 - dielectric_factor(1.0 / self.0)) // OpenPBR Eq. (103)
        } else {
            0.0
        }
    }

    /// Cosine of the incidence angle after refracting through a medium with this IOR sitting
    /// above an interface. Returns `None` for total internal reflections.
    pub fn refracted_cos_theta(self, cos_theta: f32) -> Option<f32> {
        let sin_theta_squared = (1.0 - cos_theta.powi(2)) / self.0.powi(2);

        if sin_theta_squared >= 1.0 {
            return None;
        }

        Some((1.0 - sin_theta_squared).sqrt())
    }

    /// Whether this ratio is close enough to `1.0` that the interface it describes can be
    /// treated as absent.
    pub fn is_degenerate(self) -> bool {
        (self.0 - 1.0).abs() < IOR_EPSILON
    }

    /// Blends this ratio towards `other` by `weight` (`[0, 1]`). This is the pattern used to get
    /// an "effective" IOR for a medium that only partially covers a surface, e.g.
    /// `Ior::VACUUM.blend(coat_ior, coat_weight)` for a coat that isn't fully opaque. OpenPBR
    /// Eq. (75).
    pub fn blend(self, other: Ior, weight: f32) -> Ior {
        Ior(self.0 + weight * (other.0 - self.0))
    }

    /// "Weigh" the IOR. This makes it so that `reflectance` is weighted by `weight` at normal
    /// incidence. This is not physically based. OpenPBR Eq. (26)
    pub fn weighted(self, weight: f32) -> Self {
        let f0 = self.normal_reflectance();
        let clamped_weight = weight.clamp(0.0, 1.0 / f0.max(DENOM_TOLERANCE));
        let epsilon = (self.0 - 1.0).signum() * (clamped_weight * f0).sqrt();
        Ior((1.0 + epsilon) / (1.0 - epsilon).max(DENOM_TOLERANCE))
    }
}

impl core::ops::Div for Ior {
    type Output = Ior;

    /// Combines two indices, each expressed relative to vacuum, into the ratio between them,
    /// e.g. `specular_ior / coat_ior` to get the specular interface's ratio as seen through the
    /// coat above it.
    fn div(self, rhs: Ior) -> Ior {
        Ior(self.0 / rhs.0)
    }
}

impl From<f32> for Ior {
    fn from(ratio: f32) -> Self {
        Self(ratio)
    }
}

/// A relative complex index of refraction, `n + ik`, for an absorbing medium (e.g. a metal).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComplexIor(pub Complex);

impl ComplexIor {
    pub const VACUUM: ComplexIor = ComplexIor(Complex::new(1.0, 0.0));

    pub fn new(n: f32, k: f32) -> Self {
        Self(Complex::new(n, k))
    }

    /// Recovers a complex IOR from OpenPBR's metal parameterization, normal-incidence
    /// reflectance `f0` ("reflectivity") and near-grazing tint `f82` ("edge tint"), via Ole
    /// Gulbrandsen's "Artist Friendly Metallic Fresnel" method
    /// (<https://jcgt.org/published/0003/04/03/>).
    pub fn from_metal_reflectance(f0: f32, f82: f32) -> Self {
        let f0 = f0.clamp(0.0, 0.99);

        let n_min = (1.0 - f0) / (1.0 + f0);
        let n_max = (1.0 + f0.sqrt()) / (1.0 - f0.sqrt());
        let n = n_max + f82 * (n_min - n_max);

        let k_sq = ((n + 1.0).powi(2) * f0 - (n - 1.0).powi(2)) / (1.0 - f0);
        let k = k_sq.max(0.0).sqrt();

        Self::new(n, k)
    }

    pub fn is_negligible(self) -> bool {
        self.0.norm_sqr() < 1e-8
    }

    /// Cosine of the refraction angle predicted by Snell's law, for light entering a medium with
    /// this (possibly absorbing) IOR from a medium with `outer_ior`.
    pub fn refracted_cos_theta(self, outer_ior: Ior, cos_theta: f32) -> Complex {
        let ior_ratio = if self.is_negligible() {
            Complex::ONE
        } else {
            outer_ior.0 / self.0
        };

        let sin_theta = (1.0 - cos_theta.powi(2)).max(0.0).sqrt();
        let refracted_sin_theta = ior_ratio * sin_theta;
        let refracted_cos_theta = (Complex::ONE - refracted_sin_theta.powi(2)).sqrt();
        refracted_cos_theta * (self.0 * refracted_cos_theta).im.signum()
    }

    /// Fresnel amplitude reflection coefficients at an interface with a (possibly absorbing)
    /// medium of this IOR, seen from a medium with `outer_ior`. This is the complex analogue of
    /// [`reflection_coefficient`].
    pub fn reflection_coefficient(self, outer_ior: Ior, cos_theta: f32) -> Polarized<Complex> {
        fn amplitude(a: Complex, b: Complex) -> Complex {
            let denom = a + b;
            if denom.norm_sqr() < 1e-8 {
                Complex::ONE
            } else {
                (a - b) / denom
            }
        }

        let refracted_cos_theta = self.refracted_cos_theta(outer_ior, cos_theta);
        Polarized {
            s: amplitude(
                (outer_ior.0 * cos_theta).into(),
                self.0 * refracted_cos_theta,
            ),
            p: amplitude(self.0 * cos_theta, refracted_cos_theta * outer_ior.0),
        }
    }
}

impl From<Ior> for ComplexIor {
    fn from(Ior(ratio): Ior) -> Self {
        Self(Complex::new(ratio, 0.0))
    }
}

pub fn reflection_coefficient(
    Ior(outer_ior): Ior,
    Ior(inner_ior): Ior,
    cos_theta: f32,
    refracted_cos_theta: f32,
) -> Polarized<f32> {
    Polarized {
        s: (outer_ior * cos_theta - inner_ior * refracted_cos_theta)
            / (outer_ior * cos_theta + inner_ior * refracted_cos_theta).max(DENOM_TOLERANCE),
        p: (inner_ior * cos_theta - outer_ior * refracted_cos_theta)
            / (inner_ior * cos_theta + outer_ior * refracted_cos_theta).max(DENOM_TOLERANCE),
    }
}

pub fn transmission_coefficient(
    Ior(outer_ior): Ior,
    Ior(inner_ior): Ior,
    cos_theta: f32,
    refracted_cos_theta: f32,
) -> Polarized<f32> {
    Polarized {
        s: (2.0 * outer_ior * cos_theta)
            / (outer_ior * cos_theta + inner_ior * refracted_cos_theta).max(DENOM_TOLERANCE),
        p: (2.0 * outer_ior * cos_theta)
            / (inner_ior * cos_theta + outer_ior * refracted_cos_theta).max(DENOM_TOLERANCE),
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Polarized<T> {
    pub s: T,
    pub p: T,
}

#[test]
fn weighted_reflectance() {
    for weight in [0.0, 0.1, 0.2, 0.5, 0.8, 1.0] {
        for value in [1.0, 1.2, 1.5, 1.7, 2.0] {
            let ior = Ior(value);

            let fresnel = ior.reflectance(1.0);
            let weighted_fresnel = ior.weighted(weight).reflectance(1.0);

            assert!(
                (fresnel * weight - weighted_fresnel).abs() < 1e-3,
                "{} vs {}",
                fresnel * weight,
                weighted_fresnel
            );
        }
    }
}

#[test]
fn weighted_fresnel_identity() {
    for value in [1.0, 1.2, 1.5, 1.7, 2.0] {
        let ior = Ior(value);

        let fresnel = ior.reflectance(1.0);
        let weighted_fresnel = ior.weighted(1.0).reflectance(1.0);

        assert!(
            (fresnel - weighted_fresnel).abs() < 1e-3,
            "{} vs {}",
            fresnel,
            weighted_fresnel
        );
    }
}
