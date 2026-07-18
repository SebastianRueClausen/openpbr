//! Thin-film interference on top of a base (dielectric or metal).
//!
//! This is modeled as a three-medium stack (outer, film, base) and solved with the
//! "Airy formula":  <https://en.wikipedia.org/wiki/Thin-film_interference>.

#[cfg(not(feature = "std"))]
use num_traits::Float;

use core::f32::consts::PI;

use glam::Vec3;

use crate::complex::Complex;
use crate::consts::DENOM_TOLERANCE;
use crate::optics::{self, ComplexIor, Ior, Polarized, RGB_WAVELENGTHS_NM, RgbIor};

/// Amplitude reflection and transmission coefficients at an interface, for light traveling in one
/// direction.
#[derive(Clone, Copy, Debug)]
struct BeamSplitting<T> {
    r: T,
    t: T,
}

impl<T: Copy> BeamSplitting<Polarized<T>> {
    fn s_component(&self) -> BeamSplitting<T> {
        BeamSplitting {
            r: self.r.s,
            t: self.t.s,
        }
    }

    fn p_component(&self) -> BeamSplitting<T> {
        BeamSplitting {
            r: self.r.p,
            t: self.t.p,
        }
    }
}

/// Extra distance a beam that bounces once inside the film travels, relative to a beam reflected
/// straight off the top surface. This is called the "optical path difference" (OPD). See
/// <https://en.wikipedia.org/wiki/Optical_path_length>.
fn optical_path_difference(film_ior: Ior, thickness_nm: f32, film_cos_theta: f32) -> f32 {
    2.0 * film_ior.0 * thickness_nm * film_cos_theta
}

/// Phase difference in radians between the two beams described by [`optical_path_difference`], at
/// a given wavelength.
fn round_trip_phase(opd_nm: f32, wavelength_nm: f32) -> f32 {
    2.0 * PI * opd_nm / wavelength_nm
}

/// Reflectance of the film for one polarization, found by summing the infinite series of beams
/// that bounce 0, 1, 2, ... times inside the film before escaping back out the top. This is
/// called Airy summation.
///
/// - `entering`: amplitude reflection/transmission coefficients at the outer/film interface,
/// light going in.
/// - `exiting`: same interface, light going the other way.
/// - `base_reflectance`: amplitude reflection at the film/base interface.
/// - `phase`: round-trip phase from [`round_trip_phase`] for one bounce inside the film.
fn airy_summation_reflectance(
    entering: BeamSplitting<f32>,
    exiting: BeamSplitting<f32>,
    base_reflectance: Complex,
    phase: f32,
) -> f32 {
    let round_trip_factor = base_reflectance.scale(1.0) * Complex::from_polar(1.0, phase);
    let denom = Complex::ONE - round_trip_factor.scale(exiting.r);

    let multiply_reflected_term = if denom.norm_sqr() < 1e-8 {
        Complex::ZERO
    } else {
        round_trip_factor.scale(entering.t * exiting.t) / denom
    };

    (Complex::new(entering.r, 0.0) + multiply_reflected_term).norm_sqr()
}

enum FilmEntry {
    /// Total internal reflection at the outer face of the film, so none of the incident light
    /// enters the film and reaches the base underneath.
    TotalInternalReflection,
    Entered {
        entering: BeamSplitting<Polarized<f32>>,
        exiting: BeamSplitting<Polarized<f32>>,
        film_ior: Ior,
        refracted_cos_theta: f32,
        /// Optical path difference for one round trip inside the film.
        opd: f32,
    },
}

impl FilmEntry {
    fn new(cos_theta: f32, outer_ior: Ior, film_ior: Ior, thickness_nm: f32) -> Self {
        let Some(refracted_cos_theta) = (film_ior / outer_ior).refracted_cos_theta(cos_theta)
        else {
            return Self::TotalInternalReflection;
        };

        let entering = BeamSplitting {
            r: optics::reflection_coefficient(outer_ior, film_ior, cos_theta, refracted_cos_theta),
            t: optics::transmission_coefficient(
                outer_ior,
                film_ior,
                cos_theta,
                refracted_cos_theta,
            ),
        };

        let exiting = {
            // The reflection/transmission coefficients going from the thin film to the outer
            // medium. This appears to be what people do here. I believe that the reflectance is
            // from the Stokes relations. The transmission scale is to conserve energy.
            let transmission_scale =
                (film_ior.0 * refracted_cos_theta) / (outer_ior.0 * cos_theta.max(DENOM_TOLERANCE));
            BeamSplitting {
                r: Polarized {
                    s: -entering.r.s,
                    p: -entering.r.p,
                },
                t: Polarized {
                    s: entering.t.s * transmission_scale,
                    p: entering.t.p * transmission_scale,
                },
            }
        };

        Self::Entered {
            entering,
            exiting,
            film_ior,
            refracted_cos_theta,
            opd: optical_path_difference(film_ior, thickness_nm, refracted_cos_theta),
        }
    }

    fn reflectance(&self, wavelengths_nm: Vec3, base_iors: [ComplexIor; 3]) -> Vec3 {
        let Self::Entered {
            entering,
            exiting,
            film_ior,
            refracted_cos_theta: film_cos_theta,
            opd,
        } = *self
        else {
            return Vec3::ONE;
        };

        let channel_reflectance = |channel: usize| -> f32 {
            let base_reflectance =
                base_iors[channel].reflection_coefficient(film_ior, film_cos_theta);
            let phase = round_trip_phase(opd, wavelengths_nm[channel]);

            let s = airy_summation_reflectance(
                entering.s_component(),
                exiting.s_component(),
                base_reflectance.s,
                phase,
            );

            let p = airy_summation_reflectance(
                entering.p_component(),
                exiting.p_component(),
                base_reflectance.p,
                phase,
            );

            0.5 * (s + p)
        };

        // Explicit instead of `array::from_fn` due to bug in RustGPU.
        Vec3::from_array([
            channel_reflectance(0),
            channel_reflectance(1),
            channel_reflectance(2),
        ])
    }
}

pub fn dielectric_reflectance(
    cos_theta: f32,
    outer_ior: Ior,
    film_ior: Ior,
    base_ior: RgbIor,
    thickness_nm: f32,
) -> Vec3 {
    let base_iors = [
        base_ior.channel(0).into(),
        base_ior.channel(1).into(),
        base_ior.channel(2).into(),
    ];
    FilmEntry::new(cos_theta, outer_ior, film_ior, thickness_nm)
        .reflectance(RGB_WAVELENGTHS_NM, base_iors)
}

pub fn metal_reflectance(
    cos_theta: f32,
    outer_ior: Ior,
    film_ior: Ior,
    f0: Vec3,
    tint: Vec3,
    thickness_nm: f32,
) -> Vec3 {
    // Explicit instead of `array::from_fn` due to bug in RustGPU.
    let base_iors = [
        ComplexIor::from_metal_reflectance(f0[0], tint[0]),
        ComplexIor::from_metal_reflectance(f0[1], tint[1]),
        ComplexIor::from_metal_reflectance(f0[2], tint[2]),
    ];
    FilmEntry::new(cos_theta, outer_ior, film_ior, thickness_nm)
        .reflectance(RGB_WAVELENGTHS_NM, base_iors)
}

/// Smoothly fades the film in as `thickness_nm` grows from zero, using a Hermite smoothstep
/// (<https://en.wikipedia.org/wiki/Smoothstep>).
///
/// This is the same as the Adobe implementation.
fn thickness_fade(thickness_nm: f32) -> f32 {
    const FULL_INVISIBILITY_NM: f32 = 1e-6;
    const FULL_VISIBILITY_NM: f32 = 30.0;

    let t = ((thickness_nm - FULL_INVISIBILITY_NM) / (FULL_VISIBILITY_NM - FULL_INVISIBILITY_NM))
        .clamp(0.0, 1.0);
    t.powi(2) * (3.0 - 2.0 * t)
}

#[derive(Clone, Copy, Debug)]
pub struct ThinFilm {
    weight: f32,
    thickness_nm: f32,
    ior: Ior,
}

impl ThinFilm {
    pub fn new(weight: f32, thickness: f32, ior: Ior) -> Self {
        Self {
            weight,
            thickness_nm: thickness * 1000.0,
            ior,
        }
    }

    fn presence(&self) -> f32 {
        if self.weight <= 0.0 || self.thickness_nm <= 0.0 {
            0.0
        } else {
            self.weight * thickness_fade(self.thickness_nm)
        }
    }

    pub fn blend_dielectric(
        &self,
        standard: Vec3,
        cos_theta: f32,
        outer_ior: Ior,
        inner_ior: RgbIor,
    ) -> Vec3 {
        let presence = self.presence();
        if presence <= 0.0 {
            return standard;
        }

        let reflectance = dielectric_reflectance(
            cos_theta.clamp(0.0, 1.0),
            outer_ior,
            self.ior,
            inner_ior,
            self.thickness_nm,
        );

        standard.lerp(reflectance, presence)
    }

    pub fn blend_metal(
        &self,
        standard: Vec3,
        cos_theta: f32,
        outer_ior: Ior,
        f0: Vec3,
        tint: Vec3,
    ) -> Vec3 {
        let presence = self.presence();
        if presence <= 0.0 {
            return standard;
        }

        let reflectance = metal_reflectance(
            cos_theta.clamp(0.0, 1.0),
            outer_ior,
            self.ior,
            f0,
            tint,
            self.thickness_nm,
        );
        standard.lerp(reflectance, presence)
    }
}
