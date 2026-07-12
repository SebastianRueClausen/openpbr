use glam::Vec3;

use crate::consts::{DENOM_TOLERANCE, IOR_EPSILON};

/// A relative index of refraction, `n_t / n_i` (transmitted side over incident side).
///
/// Most of this crate works with these ratios rather than absolute indices, and the same few
/// operations (flipping direction, refracting through an outer medium, blending in a partially
/// covering layer) show up repeatedly wherever a dielectric interface sits underneath another
/// medium. This bundles that math in one place.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ior(pub f32);

impl Ior {
    /// The identity ratio, as if both sides had the same index of refraction.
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

    /// Normal-incidence Fresnel reflectance, F0. OpenPBR Eq. (25).
    pub fn f0(self) -> f32 {
        ((1.0 - self.0) / (1.0 + self.0)).powi(2)
    }

    /// Full unpolarized dielectric Fresnel reflectance at the given angle.
    pub fn reflectance(self, cos_theta: f32) -> f32 {
        let sin_theta_sq = 1.0 - cos_theta.powi(2);
        let sin_theta_sq = sin_theta_sq / self.0.powi(2);

        if sin_theta_sq >= 1.0 {
            return 1.0;
        }

        let refracted_cos_theta = (1.0 - sin_theta_sq).sqrt();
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
    /// above an interface. OpenPBR Eq. (75). Call this on the IOR of the *outer* medium (e.g. a
    /// coat), not on the interface being shaded.
    pub fn refract_cos_theta(self, cos_theta: f32) -> f32 {
        (1.0 - (1.0 - cos_theta.powi(2)) / self.0.powi(2)).sqrt()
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
        let f0 = self.f0();
        let clamped_weight = weight.clamp(0.0, 1.0 / f0.max(DENOM_TOLERANCE));
        let epsilon = (self.0 - 1.0).signum() * (clamped_weight * f0).sqrt();
        Ior((1.0 + epsilon) / (1.0 - epsilon).max(DENOM_TOLERANCE))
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
