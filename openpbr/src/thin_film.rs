use std::f32::consts::PI;

use glam::Vec3;
use num_complex::Complex32 as Complex;

use crate::consts::DENOM_TOLERANCE;

pub const RGB_WAVELENGTHS_NM: Vec3 = Vec3::new(620.0, 540.0, 450.0);

#[derive(Clone, Copy, Debug)]
struct Polarized<T> {
    s: T,
    p: T,
}

fn refracted_cos_theta(cos_theta: f32, outer_ior: f32, inner_ior: Complex) -> Complex {
    let sin_theta = (1.0 - cos_theta.powi(2)).max(0.0).sqrt();
    let ior_ratio = if inner_ior.norm_sqr() < 1e-8 {
        Complex::ONE
    } else {
        outer_ior / inner_ior
    };

    let refracted_sin_theta = ior_ratio * sin_theta;
    let refracted_cos_theta = (Complex::ONE - (refracted_sin_theta.powi(2))).sqrt();
    refracted_cos_theta * (inner_ior * refracted_cos_theta).im.signum()
}

/// Fresnel amplitude coefficients for a possibly-complex transmitted index (dielectric or
/// conductor). Valid under total internal reflection, unlike the real-valued fast path.
fn fresnel_unified_amplitude(
    incident_cos_theta: f32,
    outer_ior: f32,
    inner_ior: Complex,
) -> (Polarized<Complex>, Complex) {
    fn polarized_reflectence(a: Complex, b: Complex) -> Complex {
        let denom = a + b;
        if denom.norm_sqr() < 1e-8 {
            Complex::ONE
        } else {
            (a - b) / denom
        }
    }

    let refracted_cos_theta = refracted_cos_theta(incident_cos_theta, outer_ior, inner_ior);

    let polarized = Polarized {
        s: polarized_reflectence(
            (outer_ior * incident_cos_theta).into(),
            inner_ior * refracted_cos_theta,
        ),
        p: polarized_reflectence(
            inner_ior * incident_cos_theta,
            refracted_cos_theta * outer_ior,
        ),
    };

    (polarized, refracted_cos_theta)
}

/// Real-valued Fresnel amplitude coefficients for a dielectric/dielectric interface. Faster than
/// [`fresnel_unified_amplitude`], but reports total internal reflection by zeroing transmission
/// rather than preserving phase.
fn fresnel_dielectric_amplitude(
    cos_theta: f32,
    outer_ior: f32,
    inner_ior: f32,
) -> (Polarized<f32>, Polarized<f32>, f32) {
    let sin_theta = (1.0 - cos_theta.powi(2)).max(0.0).sqrt();
    let refracted_sin_theta = outer_ior / inner_ior * sin_theta;

    if refracted_sin_theta >= 1.0 {
        return (
            Polarized { s: 1.0, p: 1.0 },
            Polarized { s: 0.0, p: 0.0 },
            0.0,
        );
    }

    let refracted_cos_theta = (1.0 - refracted_sin_theta.powi(2)).max(0.0).sqrt();

    fn polarized_reflectance(a: f32, b: f32) -> f32 {
        let denom = a + b;
        if denom < 1e-8 { 1.0 } else { (a - b) / denom }
    }

    let r = Polarized {
        s: polarized_reflectance(outer_ior * cos_theta, inner_ior * refracted_cos_theta),
        p: polarized_reflectance(inner_ior * cos_theta, outer_ior * refracted_cos_theta),
    };

    let t = Polarized {
        s: (2.0 * (outer_ior * cos_theta))
            / (outer_ior * cos_theta + inner_ior * refracted_cos_theta),
        p: (2.0 * (outer_ior * cos_theta))
            / (inner_ior * cos_theta + outer_ior * refracted_cos_theta),
    };

    (r, t, refracted_cos_theta)
}

fn airy_reflectance(r12: f32, t12: f32, r21: f32, t21: f32, r23: Complex, delta_phi: f32) -> f32 {
    let phase = Complex::from_polar(1.0, delta_phi);
    let denom = Complex::ONE - (r23 * phase).scale(r21);

    let ratio = if denom.norm_sqr() < 1e-8 {
        Complex::ZERO
    } else {
        (r23 * phase).scale(t12 * t21) / denom
    };

    (Complex::new(r12, 0.0) + ratio).norm_sqr()
}

fn combined_reflectance(
    r12: Polarized<f32>,
    t12: Polarized<f32>,
    r21: Polarized<f32>,
    t21: Polarized<f32>,
    r23: Polarized<Complex>,
    delta_phi: f32,
) -> f32 {
    let s = airy_reflectance(r12.s, t12.s, r21.s, t21.s, r23.s, delta_phi);
    let p = airy_reflectance(r12.p, t12.p, r21.p, t21.p, r23.p, delta_phi);
    0.5 * (s + p)
}

/// Converts Schlick F0/F82-tint parameters into a complex IOR via Gulbrandsen's "Artist Friendly
/// Metallic Fresnel" method, since the Airy summation needs an actual complex index to evaluate
/// the film/metal interface at oblique incidence.
fn gulbrandsen_n_and_k(r: f32, g: f32) -> Complex {
    let r = r.clamp(0.0, 0.99);

    let n_min = (1.0 - r) / (1.0 + r);
    let n_max = (1.0 + r.sqrt()) / (1.0 - r.sqrt());
    let n = n_max + g * (n_min - n_max);

    let k_sq = ((n + 1.0).powi(2) * r - (n - 1.0).powi(2)) / (1.0 - r);
    let k = k_sq.max(0.0).sqrt();

    Complex::new(n, k)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ThinFilmResult {
    pub dielectric: Vec3,
    pub metal: Vec3,
}

#[allow(clippy::too_many_arguments)]
pub fn thin_film_and_base_reflectance(
    cos_theta: f32,
    outer_ior: f32,
    film_ior: f32,
    inner_ior: f32,
    metal_f0: Vec3,
    metal_f82_tint: Vec3,
    enable_dielectric: bool,
    enable_metal: bool,
    thickness_nm: f32,
    wavelengths_nm: Vec3,
) -> ThinFilmResult {
    if !(enable_dielectric || enable_metal) {
        return ThinFilmResult::default();
    }

    let (r12, t12, film_cos_theta) = fresnel_dielectric_amplitude(cos_theta, outer_ior, film_ior);

    if film_cos_theta <= 0.0 {
        // Total internal reflection on the outside of the film.
        return ThinFilmResult {
            dielectric: if enable_dielectric {
                Vec3::ONE
            } else {
                Vec3::ZERO
            },
            metal: if enable_metal { Vec3::ONE } else { Vec3::ZERO },
        };
    }

    let r21 = Polarized {
        s: -r12.s,
        p: -r12.p,
    };

    let t21_scale = (film_ior * film_cos_theta) / (outer_ior * cos_theta.max(DENOM_TOLERANCE));
    let t21 = Polarized {
        s: t12.s * t21_scale,
        p: t12.p * t21_scale,
    };

    let opd = 2.0 * film_ior * thickness_nm * film_cos_theta;
    let delta_phi = wavelengths_nm.map(|wavelength| 2.0 * PI * opd / wavelength);

    let mut result = ThinFilmResult::default();

    if enable_dielectric {
        // No dispersion, so the film/base Fresnel is the same for every channel.
        let (r23, _) =
            fresnel_unified_amplitude(film_cos_theta, film_ior, Complex::new(inner_ior, 0.0));
        result.dielectric = Vec3::new(
            combined_reflectance(r12, t12, r21, t21, r23, delta_phi.x),
            combined_reflectance(r12, t12, r21, t21, r23, delta_phi.y),
            combined_reflectance(r12, t12, r21, t21, r23, delta_phi.z),
        );
    }

    if enable_metal {
        let mut metal = [0.0f32; 3];
        for (channel, m) in metal.iter_mut().enumerate() {
            let n_and_k = gulbrandsen_n_and_k(metal_f0[channel], metal_f82_tint[channel]);
            let (r23, _) = fresnel_unified_amplitude(film_cos_theta, film_ior, n_and_k);
            *m = combined_reflectance(r12, t12, r21, t21, r23, delta_phi[channel]);
        }
        result.metal = Vec3::from_array(metal);
    }

    result
}

/// Below this thickness the film is fully invisible; above it, fully visible. Prevents a
/// discontinuity as `thickness_nm` crosses zero.
fn presence_multiplier(thickness_nm: f32) -> f32 {
    const FULL_INVISIBILITY_NM: f32 = 1e-6;
    const FULL_VISIBILITY_NM: f32 = 30.0;

    let t = ((thickness_nm - FULL_INVISIBILITY_NM) / (FULL_VISIBILITY_NM - FULL_INVISIBILITY_NM))
        .clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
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
            self.weight * presence_multiplier(self.thickness_nm)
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

        let result = thin_film_and_base_reflectance(
            cos_theta.clamp(0.0, 1.0),
            outer_ior,
            self.ior,
            inner_ior,
            Vec3::ZERO,
            Vec3::ZERO,
            true,
            false,
            self.thickness_nm,
            RGB_WAVELENGTHS_NM,
        );

        standard.lerp(result.dielectric, presence)
    }

    pub fn blend_metal(
        &self,
        standard: Vec3,
        cos_theta: f32,
        outer_ior: f32,
        f0: Vec3,
        f82_tint: Vec3,
    ) -> Vec3 {
        let presence = self.presence();
        if presence <= 0.0 {
            return standard;
        }

        let result = thin_film_and_base_reflectance(
            cos_theta.clamp(0.0, 1.0),
            outer_ior,
            self.ior,
            1.0,
            f0,
            f82_tint,
            false,
            true,
            self.thickness_nm,
            RGB_WAVELENGTHS_NM,
        );
        standard.lerp(result.metal, presence)
    }
}
