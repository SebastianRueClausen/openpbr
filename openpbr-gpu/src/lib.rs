//! GPU (SPIR-V) entry points for `openpbr`, compiled with rust-gpu.
//!
//! This is intentionally a thin proof-of-concept: one compute kernel that calls into the core
//! library and writes scalar results to a storage buffer. It exercises the complex-arithmetic
//! path (`Complex::sqrt`/mul/div) which is the most likely thing to trip up SPIR-V codegen.

#![no_std]

use openpbr::optics::{ComplexIor, Ior};
use spirv_std::spirv;

/// Evaluates the polarized Fresnel reflection amplitudes for a metal (via OpenPBR's
/// reflectivity/edge-tint parameterization) and writes `[s.re, s.im, p.re, p.im]`.
#[spirv(compute(threads(1)))]
pub fn fresnel_cs(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] output: &mut [f32],
) {
    let ior = ComplexIor::from_metal_reflectance(0.9, 0.85);
    let coefficient = ior.reflection_coefficient(Ior::VACUUM, 0.5);

    output[0] = coefficient.s.re;
    output[1] = coefficient.s.im;
    output[2] = coefficient.p.re;
    output[3] = coefficient.p.im;
}
