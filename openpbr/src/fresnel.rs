use glam::Vec3;

/// Full unpolarized Fresnel reflectance for a dielectric interface.
/// `ior` is the ratio n_t/n_i (transmitted over incident index of refraction).
pub fn dielectric(ior: f32, cos_theta_i: f32) -> f32 {
    let sin_theta_i_sq = 1.0 - cos_theta_i.powi(2);
    let sin_theta_t_sq = sin_theta_i_sq / ior.powi(2);
    if sin_theta_t_sq >= 1.0 {
        return 1.0;
    }
    let cos_theta_t = (1.0 - sin_theta_t_sq).sqrt();
    let par = (ior * cos_theta_i - cos_theta_t) / (ior * cos_theta_i + cos_theta_t);
    let per = (cos_theta_i - ior * cos_theta_t) / (cos_theta_i + ior * cos_theta_t);
    0.5 * (per.powi(2) + par.powi(2))
}

/// Normal-incidence reflectance (F0) from an IOR ratio (n_t/n_i). OpenPBR Eq. (25).
pub fn f0_from_ior(ior: f32) -> f32 {
    ((1.0 - ior) / (1.0 + ior)).powi(2)
}

/// Cosine of the angle after refraction through a medium of index `outer_ior` sitting directly
/// above an interface. OpenPBR Eq. (75).
///
/// When a lobe sits below a coat, light must first refract through the coat, so the interface
/// actually sees a shallower angle than the geometric one. Evaluating Fresnel at this corrected
/// cosine accounts for that without modelling the coat as a separate scattering event. With no
/// medium above (`outer_ior == 1.0`) this is the identity.
pub fn refracted_cos_theta(cos_theta: f32, outer_ior: f32) -> f32 {
    (1.0 - (1.0 - cos_theta.powi(2)) / outer_ior.powi(2)).sqrt()
}

/// Cosine-weighted hemispherical average of the dielectric Fresnel reflectance.
pub fn average_dielectric(ior: f32) -> f32 {
    fn dieletric_factor(ior: f32) -> f32 {
        // OpenPBR Eq. (102)
        ((10893.0 * ior - 1438.2) / (-774.4 * ior.powi(2) + 10212.0 * ior + 1.0)).ln()
    }

    if ior > 1.0 {
        dieletric_factor(ior)
    } else if ior < 1.0 {
        1.0 - ior.powi(2) * (1.0 - dieletric_factor(1.0 / ior)) // OpenPBR Eq. (103)
    } else {
        0.0
    }
}

/// F82-tint Schlick model. OpenPBR Eq. (30).
/// `f0` is the normal-incidence reflectance `(base_weight * base_color)`.
/// `tint` is the specular tint `(specular_weight * specular_color)`.
pub fn metal(cos_theta: f32, f0: Vec3, tint: Vec3) -> Vec3 {
    const MU_BAR: f32 = 1.0 / 7.0;
    let denom = MU_BAR * (1.0 - MU_BAR).powi(6);
    let fresnel = schlick(f0, cos_theta)
        - cos_theta * (1.0 - cos_theta).powi(6) * (Vec3::ONE - tint) * schlick(f0, MU_BAR) / denom;
    fresnel.clamp(Vec3::ZERO, Vec3::ONE)
}

fn schlick(f0: Vec3, cos_theta: f32) -> Vec3 {
    let t = (1.0 - cos_theta).max(0.0);
    f0 + (Vec3::ONE - f0) * t.powi(5)
}
