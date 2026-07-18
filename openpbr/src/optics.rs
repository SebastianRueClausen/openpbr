#[cfg(not(feature = "std"))]
use num_traits::Float;

use core::range::Range;

use glam::Vec3;

use crate::complex::Complex;

use crate::consts::{DENOM_TOLERANCE, IOR_EPSILON};

/// The wavelengths, in nanometers, that the RGB channels are taken to stand for. Only matters for
/// the wavelength-dependent effects: dispersion and thin-film interference.
pub const RGB_WAVELENGTHS_NM: Vec3 = Vec3::new(620.0, 540.0, 450.0);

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

/// A relative index of refraction that may differ per RGB channel, as it does when the medium
/// disperses light. See [`Dispersion`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RgbIor([Ior; 3]);

impl RgbIor {
    /// The same ratio for every channel, i.e. a medium that doesn't disperse light.
    pub fn splat(ior: Ior) -> Self {
        Self([ior; 3])
    }

    pub fn channel(self, channel: usize) -> Ior {
        self.0[channel]
    }

    /// The single ratio shared by all three channels, or `None` if dispersion has spread them
    /// apart.
    pub fn uniform(self) -> Option<Ior> {
        (self.0[0] == self.0[1] && self.0[1] == self.0[2]).then_some(self.0[0])
    }

    /// The channels that have to be evaluated separately, along with the ratio each of them sees.
    pub fn channels(self) -> [Option<(Channels, Ior)>; 3] {
        match self.uniform() {
            Some(ior) => [Some((Channels::All, ior)), None, None],
            // Explicit instead of `array::from_fn` due to bug in RustGPU.
            None => [
                Some((Channels::Single(0), self.0[0])),
                Some((Channels::Single(1), self.0[1])),
                Some((Channels::Single(2), self.0[2])),
            ],
        }
    }

    /// The ratio as seen from the other side of the interface.
    pub fn inverse(self) -> Self {
        Self([
            self.0[0].inverse(),
            self.0[1].inverse(),
            self.0[2].inverse(),
        ])
    }

    /// The ratios seen by a ray incident from the given side, where `self` is defined as seen
    /// from outside.
    pub fn relative(self, from_outside: bool) -> Self {
        if from_outside { self } else { self.inverse() }
    }

    pub fn reflectance(self, cos_theta: f32) -> Vec3 {
        // Explicit instead of `array::from_fn` due to bug in RustGPU.
        Vec3::from_array([
            self.0[0].reflectance(cos_theta),
            self.0[1].reflectance(cos_theta),
            self.0[2].reflectance(cos_theta),
        ])
    }
}

/// The RGB channels a value covers.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Channels {
    #[default]
    All,
    Single(usize),
}

impl Channels {
    /// The channel a path follows after a scattering event that committed it to `committed`, given
    /// that it arrived on `self`. A path only ever commits once.
    pub fn commit(self, committed: Channels) -> Channels {
        match committed {
            Channels::All => self,
            single => single,
        }
    }

    /// `value` restricted to the channels this covers, i.e. zeroed in the ones it doesn't.
    pub fn mask(self, value: Vec3) -> Vec3 {
        match self {
            Channels::All => value,
            Channels::Single(channel) => {
                let mut masked = Vec3::ZERO;
                masked[channel] = value[channel];
                masked
            }
        }
    }

    /// All the channel indices this covers.
    pub fn indices(&self) -> Range<usize> {
        match *self {
            Channels::All => (0..3).into(),
            Channels::Single(index) => (index..index + 1).into(),
        }
    }

    /// The number of channels this covers.
    pub fn count(&self) -> usize {
        match self {
            Channels::All => 3,
            Channels::Single(_) => 1,
        }
    }
}

/// The multiple importance sampling weights of a path that follows one channel through a dispersive
/// interface.
///
/// For dispersive materials, a path is built by sampling directions from a single channel. However,
/// we still want to count the other channels. Here we can use importance sampling. Each channel
/// is chosen a third of the time (at the first dispersion), which becomes the channel we use going
/// forward. We can still count the other channels, but we have to weigh the contribution of the
/// path. This weight is a function of the probability density of generating the path for each
/// channel. We have to track these densities, which is what this struct does. Each time the path
/// disperses, the channel weights must be updated using [`ChannelWeights::scatter`].
///
/// At the very end, the contribution of the path must be weighed by [`ChannelWeights::weight`].
///
/// In literature this technique is sometimes referred to as hero path sampling, which is due to
/// in "Hero Wavelength Spectral Sampling" by Wilkie et al. (2014).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChannelWeights {
    /// How likely each channel was to have sampled the path so far, relative to the channel that
    /// actually did.
    relative_density: Vec3,
}

impl Default for ChannelWeights {
    fn default() -> Self {
        Self {
            relative_density: Vec3::ONE,
        }
    }
}

impl ChannelWeights {
    /// Folds in a scattering event that sampled a direction with density `density`, which each
    /// channel would have sampled with density `channel_densities`.
    pub fn scatter(&mut self, channel_densities: Vec3, density: f32) {
        if density > 0.0 {
            self.relative_density *= channel_densities / density;
        }
    }

    /// The balance heuristic weight of the path, to be applied to the radiance it carries.
    pub fn weight(self) -> f32 {
        let total = self.relative_density.element_sum();
        if total > 0.0 { 3.0 / total } else { 0.0 }
    }
}

/// The wavelengths at which the Abbe number is defined.
const FRAUNHOFER_C_NM: f32 = 656.3;
const FRAUNHOFER_D_NM: f32 = 587.6;
const FRAUNHOFER_F_NM: f32 = 486.1;

fn inverse_square(x: f32) -> f32 {
    1.0 / x.powi(2)
}

/// How much a dielectric spreads its index of refraction across the spectrum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dispersion {
    abbe_number: f32,
}

impl Dispersion {
    /// `None` if the material doesn't disperse light, in which case its index of refraction is
    /// the same at every wavelength. OpenPBR Eq. (57).
    pub fn new(abbe_number: f32, scale: f32) -> Option<Self> {
        (scale > 0.0 && abbe_number > 0.0).then_some(Self {
            abbe_number: abbe_number / scale,
        })
    }

    /// Spreads `ior` across the RGB wavelengths.
    pub fn apply(self, ior: Ior) -> RgbIor {
        // Explicit instead of `array::from_fn` due to bug in RustGPU.
        RgbIor([
            self.adjust(ior, RGB_WAVELENGTHS_NM[0]),
            self.adjust(ior, RGB_WAVELENGTHS_NM[1]),
            self.adjust(ior, RGB_WAVELENGTHS_NM[2]),
        ])
    }

    /// `ior` as seen at a single wavelength.
    fn adjust(self, ior: Ior, wavelength_nm: f32) -> Ior {
        // A ratio below one is the same interface seen from the denser side. Dispersion happens in
        // the denser medium, so flip the ratio around, spread it, and flip it back.
        let flipped = ior.0 < 1.0;
        let ratio = if flipped { ior.inverse() } else { ior };

        let (a, b) = self.cauchy_coefficients(ratio);
        let adjusted = Ior(a + b * inverse_square(wavelength_nm));

        if flipped {
            adjusted.inverse()
        } else {
            adjusted
        }
    }

    fn cauchy_coefficients(self, Ior(ratio): Ior) -> (f32, f32) {
        let b = (ratio - 1.0)
            / (self.abbe_number
                * (inverse_square(FRAUNHOFER_F_NM) - inverse_square(FRAUNHOFER_C_NM)));
        let a = ratio - b * inverse_square(FRAUNHOFER_D_NM);
        (a, b)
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
    /// medium of this IOR, seen from a medium with `outer_ior`.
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
fn dispersion_reproduces_abbe_number() {
    for abbe_number in [20.0, 35.0, 64.0, 95.0] {
        let dispersion = Dispersion::new(abbe_number, 1.0).unwrap();

        for ior in [Ior(1.3), Ior(1.5), Ior(2.0), Ior(1.0 / 1.5)] {
            let at = |wavelength| dispersion.adjust(ior, wavelength).0;

            // Flipped ratios describe the same medium seen from the other side, so compare the
            // spread of the medium itself.
            let (c, d, f) = if ior.0 < 1.0 {
                (
                    1.0 / at(FRAUNHOFER_C_NM),
                    1.0 / at(FRAUNHOFER_D_NM),
                    1.0 / at(FRAUNHOFER_F_NM),
                )
            } else {
                (
                    at(FRAUNHOFER_C_NM),
                    at(FRAUNHOFER_D_NM),
                    at(FRAUNHOFER_F_NM),
                )
            };

            let expected_d = if ior.0 < 1.0 { 1.0 / ior.0 } else { ior.0 };
            assert!((d - expected_d).abs() < 1e-4, "{d} vs {expected_d}");
            assert!(f > d && d > c, "index should fall with wavelength");

            let fitted = (d - 1.0) / (f - c);
            assert!(
                (fitted - abbe_number).abs() < 1e-2,
                "{fitted} vs {abbe_number}"
            );
        }
    }
}

/// Without dispersion, or at an index that vacuum can't bend light away from, every channel sees
/// the same interface.
#[test]
fn dispersion_is_uniform_when_it_cannot_spread() {
    assert_eq!(Dispersion::new(20.0, 0.0), None);
    assert_eq!(Dispersion::new(0.0, 1.0), None);

    let dispersion = Dispersion::new(20.0, 1.0).unwrap();
    assert_eq!(dispersion.apply(Ior::VACUUM).uniform(), Some(Ior::VACUUM));
    assert!(dispersion.apply(Ior(1.5)).uniform().is_none());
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
