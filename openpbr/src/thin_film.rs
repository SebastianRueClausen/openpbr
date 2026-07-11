//! Thin-film interference on top of a base interface (dielectric or metal).
//!
//! This is modeled as a three-medium stack (outer medium -> film -> base) and solved with the
//! "Airy formula" for multiple-beam interference: <https://en.wikipedia.org/wiki/Thin-film_interference>,
//! see also <https://en.wikipedia.org/wiki/Fabry%E2%80%93P%C3%A9rot_interferometer>.

use std::{array, f32::consts::PI};

use glam::Vec3;
use num_complex::Complex32 as Complex;

use crate::consts::DENOM_TOLERANCE;

pub const RGB_WAVELENGTHS_NM: Vec3 = Vec3::new(620.0, 540.0, 450.0);

#[derive(Clone, Copy, Debug)]
struct Polarized<T> {
    s: T,
    p: T,
}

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

/// Cosine of the refraction angle predicted by Snell's law.
fn refracted_cos_theta(cos_theta: f32, outer_ior: f32, inner_ior: Complex) -> Complex {
    let sin_theta = (1.0 - cos_theta.powi(2)).max(0.0).sqrt();
    let ior_ratio = if inner_ior.norm_sqr() < 1e-8 {
        Complex::ONE
    } else {
        outer_ior / inner_ior
    };

    let refracted_sin_theta = ior_ratio * sin_theta;
    let refracted_cos_theta = (Complex::ONE - refracted_sin_theta.powi(2)).sqrt();
    refracted_cos_theta * (inner_ior * refracted_cos_theta).im.signum()
}

/// The Fresnel amplitude reflection coefficient: `(a - b) / (a + b)`.
fn fresnel_amplitude_ratio(a: Complex, b: Complex) -> Complex {
    let denom = a + b;
    if denom.norm_sqr() < 1e-8 {
        Complex::ONE
    } else {
        (a - b) / denom
    }
}

/// Fresnel reflection coefficients.
fn fresnel_amplitude_coefficients(
    cos_theta: f32,
    outer_ior: f32,
    inner_ior: Complex,
) -> (Polarized<Complex>, Complex) {
    let refracted_cos_theta = refracted_cos_theta(cos_theta, outer_ior, inner_ior);

    let r = Polarized {
        s: fresnel_amplitude_ratio(
            (outer_ior * cos_theta).into(),
            inner_ior * refracted_cos_theta,
        ),
        p: fresnel_amplitude_ratio(inner_ior * cos_theta, refracted_cos_theta * outer_ior),
    };

    (r, refracted_cos_theta)
}

/// Fresnel amplitude reflection and transmission coefficients. Cheaper than
/// [`fresnel_amplitude_coefficients_complex`] since it stays in real arithmetic, but can't
/// represent total internal reflection's phase shift. It just reports full reflectance and zero
/// transmittance in that case, which is enough since we don't propagate further once TIR happens
/// on the outer surface of the film.
fn fresnel_amplitude_coefficients_real(
    cos_theta: f32,
    outer_ior: f32,
    inner_ior: f32,
) -> (BeamSplitting<Polarized<f32>>, f32) {
    let sin_theta = (1.0 - cos_theta.powi(2)).max(0.0).sqrt();
    let refracted_sin_theta = outer_ior / inner_ior * sin_theta;

    if refracted_sin_theta >= 1.0 {
        // Total internal reflection: https://en.wikipedia.org/wiki/Total_internal_reflection
        return (
            BeamSplitting {
                r: Polarized { s: 1.0, p: 1.0 },
                t: Polarized { s: 0.0, p: 0.0 },
            },
            0.0,
        );
    }

    let refracted_cos_theta = (1.0 - refracted_sin_theta.powi(2)).max(0.0).sqrt();

    fn ratio(a: f32, b: f32) -> f32 {
        let denom = a + b;
        if denom < 1e-8 { 1.0 } else { (a - b) / denom }
    }

    let r = Polarized {
        s: ratio(outer_ior * cos_theta, inner_ior * refracted_cos_theta),
        p: ratio(inner_ior * cos_theta, outer_ior * refracted_cos_theta),
    };

    // Fresnel amplitude transmission coefficients:
    // https://en.wikipedia.org/wiki/Fresnel_equations#Amplitude
    let t = Polarized {
        s: (2.0 * outer_ior * cos_theta)
            / (outer_ior * cos_theta + inner_ior * refracted_cos_theta),
        p: (2.0 * outer_ior * cos_theta)
            / (inner_ior * cos_theta + outer_ior * refracted_cos_theta),
    };

    (BeamSplitting { r, t }, refracted_cos_theta)
}

/// Extra distance a beam that bounces once inside the film travels, relative to a beam reflected
/// straight off the top surface. This is called the "optical path difference" (OPD). See
/// <https://en.wikipedia.org/wiki/Optical_path_length>.
fn optical_path_difference(film_ior: f32, thickness_nm: f32, film_cos_theta: f32) -> f32 {
    2.0 * film_ior * thickness_nm * film_cos_theta
}

/// Phase difference in radians between the two beams described by [`optical_path_difference`], at
/// a given wavelength. This is what turns a path-length difference into constructive or destructive
/// interference, and why the effect is wavelength-dependent (iridescent) rather than a plain intensity
/// change.
fn round_trip_phase(opd_nm: f32, wavelength_nm: f32) -> f32 {
    2.0 * PI * opd_nm / wavelength_nm
}

/// Reflectance of the film for one polarization, found by summing the infinite series of beams
/// that bounce 0, 1, 2, ... times inside the film before escaping back out the top ("Airy
/// summation" / multiple-beam interference):
/// <https://en.wikipedia.org/wiki/Fabry%E2%80%93P%C3%A9rot_interferometer#Mathematical_formalism>.
///
/// - `entering`: amplitude reflection/transmission at the outer/film interface, light going in.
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

/// Unpolarized reflectance, or the average of the s- and p-polarized Airy reflectances.
fn unpolarized_reflectance(
    entering: BeamSplitting<Polarized<f32>>,
    exiting: BeamSplitting<Polarized<f32>>,
    base_reflectance: Polarized<Complex>,
    phase: f32,
) -> f32 {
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
}

/// Recovers a complex IOR (`n + ik`) from OpenPBR's metal parameterization, normal-incidence
/// reflectance `f0` ("reflectivity") and near-grazing tint `f82` ("edge tint") via Ole
/// Gulbrandsen's "Artist Friendly Metallic Fresnel" method
/// (<https://jcgt.org/published/0003/04/03/>).
fn metallic_ior(f0: f32, f82: f32) -> Complex {
    let f0 = f0.clamp(0.0, 0.99);

    let n_min = (1.0 - f0) / (1.0 + f0);
    let n_max = (1.0 + f0.sqrt()) / (1.0 - f0.sqrt());
    let n = n_max + f82 * (n_min - n_max);

    let k_sq = ((n + 1.0).powi(2) * f0 - (n - 1.0).powi(2)) / (1.0 - f0);
    let k = k_sq.max(0.0).sqrt();

    Complex::new(n, k)
}

enum FilmEntry {
    /// Total internal reflection at the outer face of the film, so none of the incident light
    /// enters the film and reaches the base underneath.
    TotalInternalReflection,
    Entered {
        entering: BeamSplitting<Polarized<f32>>,
        exiting: BeamSplitting<Polarized<f32>>,
        film_ior: f32,
        film_cos_theta: f32,
        /// Optical path difference for one round trip inside the film.
        opd: f32,
    },
}

impl FilmEntry {
    fn new(cos_theta: f32, outer_ior: f32, film_ior: f32, thickness_nm: f32) -> Self {
        let (entering, film_cos_theta) =
            fresnel_amplitude_coefficients_real(cos_theta, outer_ior, film_ior);

        if film_cos_theta <= 0.0 {
            return Self::TotalInternalReflection;
        }

        let exiting = {
            // This appears to be what people do here.
            //
            // I believe that the reflectance is from the Stokes relations. The transmission
            // scale is to conserve energy.
            let transmission_scale =
                (film_ior * film_cos_theta) / (outer_ior * cos_theta.max(DENOM_TOLERANCE));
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
            film_cos_theta,
            opd: optical_path_difference(film_ior, thickness_nm, film_cos_theta),
        }
    }

    /// Reflectance for each wavelength once the film/base interface's (possibly complex, to allow
    /// an absorbing base) reflection coefficient is known. `base_ior_at(channel)` is called once
    /// per wavelength, since a metal base's IOR is itself wavelength-dependent while a dielectric
    /// base's isn't.
    fn reflectance(&self, wavelengths_nm: Vec3, base_ior_at: impl Fn(usize) -> Complex) -> Vec3 {
        let Self::Entered {
            entering,
            exiting,
            film_ior,
            film_cos_theta,
            opd,
        } = *self
        else {
            return Vec3::ONE;
        };

        Vec3::from_array(array::from_fn(|channel| {
            let (base_reflectance, _) =
                fresnel_amplitude_coefficients(film_cos_theta, film_ior, base_ior_at(channel));
            let phase = round_trip_phase(opd, wavelengths_nm[channel]);
            unpolarized_reflectance(entering, exiting, base_reflectance, phase)
        }))
    }
}

pub fn dielectric_reflectance(
    cos_theta: f32,
    outer_ior: f32,
    film_ior: f32,
    base_ior: f32,
    thickness_nm: f32,
    wavelengths_nm: Vec3,
) -> Vec3 {
    let base_ior = Complex::new(base_ior, 0.0);
    FilmEntry::new(cos_theta, outer_ior, film_ior, thickness_nm)
        .reflectance(wavelengths_nm, |_channel| base_ior)
}

pub fn metal_reflectance(
    cos_theta: f32,
    outer_ior: f32,
    film_ior: f32,
    f0: Vec3,
    tint: Vec3,
    thickness_nm: f32,
    wavelengths_nm: Vec3,
) -> Vec3 {
    FilmEntry::new(cos_theta, outer_ior, film_ior, thickness_nm)
        .reflectance(wavelengths_nm, |channel| {
            metallic_ior(f0[channel], tint[channel])
        })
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
    ior: f32,
}

impl ThinFilm {
    pub fn new(weight: f32, thickness: f32, ior: f32) -> Self {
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
        outer_ior: f32,
        inner_ior: f32,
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
            RGB_WAVELENGTHS_NM,
        );

        standard.lerp(reflectance, presence)
    }

    pub fn blend_metal(
        &self,
        standard: Vec3,
        cos_theta: f32,
        outer_ior: f32,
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
            RGB_WAVELENGTHS_NM,
        );
        standard.lerp(reflectance, presence)
    }
}
