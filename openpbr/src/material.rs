use glam::Vec3;

/// The OpenPBR material.
///
/// An OpenPBR material is built up from layers, stacked from the outside in: `fuzz` sits on top
/// of `coat`, which sits on top of the `base` substrate. The base substrate is itself a mix of a
/// dielectric (with its own specular reflection, transmission, and diffuse response) and a metal,
/// controlled by `base_metalness`. See [`crate::lobes::Bsdf`] for how these layers combine into a
/// single BSDF.
#[derive(Debug, Clone, Copy)]
pub struct Material {
    /// The overall weight of the base substrate, `[0, 1]`. Scales the whole base layer (diffuse,
    /// specular, transmission, and metal) uniformly, e.g. to fade a material to fully transparent
    /// or black.
    pub base_weight: f32,
    /// The color of the base substrate. For the dielectric part this is the diffuse albedo. For
    /// the metal part (see `base_metalness`) this is the reflectance tint (the metal's "color").
    pub base_color: Vec3,
    /// Roughness of the diffuse reflection off the dielectric base, `[0, 1]`. `0.0` is a plain
    /// Lambertian diffuse, while larger values give a flatter, chalkier look at grazing angles.
    pub base_diffuse_roughness: f32,
    /// Blends the base substrate between dielectric (`0.0`) and metal (`1.0`).
    pub base_metalness: f32,
    /// Weight of the dielectric specular reflection lobe on the base, `[0, 1]`. High values tend
    /// to make the surface look like plastic.
    pub specular_weight: f32,
    /// Tint applied to the specular reflection, both dielectric and metal. Physically this
    /// should be white/`1.0`. It exists mainly as an artistic control.
    pub specular_color: Vec3,
    /// Index of refraction of the dielectric base, e.g. `1.5` for typical plastics/glass. Governs
    /// how much light reflects at normal incidence for both the specular reflection and
    /// transmission lobes.
    pub specular_ior: f32,
    /// Microfacet roughness of the dielectric specular reflection, `[0, 1]`. `0.0` is a perfect
    /// mirror. Higher values make the reflection blurrier.
    pub specular_roughness: f32,
    /// How elongated the specular highlight is, `[0, 1]`. `0.0` is isotropic (a round highlight);
    /// `1.0` stretches it maximally along one tangent direction. It's useful for brushed metals.
    pub specular_roughness_anisotropy: f32,
    /// Rotation of the anisotropic highlight's tangent direction around the normal, as a fraction
    /// of a full turn (`0.0`-`1.0` maps to 0-360 degrees). Has no effect when
    /// `specular_roughness_anisotropy` is `0.0`.
    pub specular_rotation: f32,
    /// Weight of light transmitted through the dielectric base rather than reflected diffusely,
    /// `[0, 1]`. `1.0` makes the base fully transmissive (e.g. clear glass).
    pub transmission_weight: f32,
    /// The color light takes on after traveling `transmission_depth` through the medium. In this
    /// implementation it's applied upon refraction unless `transmission_depth` is `0.0`.
    pub transmission_color: Vec3,
    /// The distance light must travel through the medium for its color to reach
    /// `transmission_color`. In this implementation it simply applies the tint
    /// `transmission_color` if it's not `0.0`, otherwise no tint is applied.
    pub transmission_depth: f32,
    /// Weight of the clear coat layer sitting on top of the base, `[0, 1]`. `0.0` means no coat.
    pub coat_weight: f32,
    /// Absorption tint of the coat layer itself, applied to light passing through it (down to the
    /// base and back up). `1.0`/white is a perfectly clear coat.
    pub coat_color: Vec3,
    /// Index of refraction of the coat layer, e.g. `1.6` for a typical clear lacquer. It controls
    /// the strength of the coat's own Fresnel reflection.
    pub coat_ior: f32,
    /// Microfacet roughness of the coat's specular reflection, `[0, 1]`, analogous to
    /// `specular_roughness` but for the coat layer.
    pub coat_roughness: f32,
    /// Anisotropy of the coat's specular highlight, `[0, 1]`, analogous to
    /// `specular_roughness_anisotropy`.
    pub coat_roughness_anisotropy: f32,
    /// Rotation of the coat's anisotropic tangent direction, as a fraction of a full turn,
    /// analogous to `specular_rotation`.
    pub coat_rotation: f32,
    /// How much the coat darkens the base layer beneath it, `[0, 1]`. Light that reflects
    /// internally off the underside of the coat back onto the base gets absorbed rather
    /// than escaping. This controls how strongly that effect is applied. `0.0` disables it, `1.0`
    /// is the fully physical amount.
    pub coat_darkening: f32,
    /// Weight of the fuzz (sheen) layer, `[0, 1]`, modeling the soft, grazing-angle retroreflection
    /// seen on cloth. Sits above everything else, attenuating the layers beneath it.
    pub fuzz_weight: f32,
    /// Tint of the fuzz/sheen reflection.
    pub fuzz_color: Vec3,
    /// Roughness of the fuzz lobe, `[0, 1]`, controlling how tight or broad the sheen highlight
    /// is at grazing angles.
    pub fuzz_roughness: f32,

    pub thin_film_weight: f32,
    pub thin_film_thickness: f32,
    pub thin_film_ior: f32,

    pub transmission_scatter: Vec3,
    pub transmission_scatter_anisotropy: f32,
    pub transmission_dispersion_scale: f32,
    pub transmission_dispersion_abbe_number: f32,
}

impl Default for Material {
    /// This is the default values as specified by the OpenPBR specifications.
    fn default() -> Self {
        Self {
            base_weight: 1.0,
            base_color: Vec3::splat(0.8),
            base_metalness: 0.0,
            base_diffuse_roughness: 0.0,
            specular_weight: 1.0,
            specular_color: Vec3::ONE,
            specular_roughness: 0.3,
            specular_roughness_anisotropy: 0.0,
            specular_ior: 1.5,
            transmission_weight: 0.0,
            transmission_color: Vec3::ONE,
            transmission_depth: 0.0,
            coat_weight: 0.0,
            coat_color: Vec3::ONE,
            coat_roughness: 0.0,
            coat_roughness_anisotropy: 0.0,
            coat_ior: 1.6,
            coat_darkening: 1.0,
            fuzz_weight: 0.0,
            fuzz_color: Vec3::ONE,
            fuzz_roughness: 0.5,
            specular_rotation: 0.0,
            coat_rotation: 0.0,
            thin_film_weight: 0.0,
            thin_film_thickness: 0.5,
            thin_film_ior: 1.4,
            transmission_scatter: Vec3::ZERO,
            transmission_scatter_anisotropy: 0.0,
            transmission_dispersion_scale: 0.0,
            transmission_dispersion_abbe_number: 20.0,
        }
    }
}
