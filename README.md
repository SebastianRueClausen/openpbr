# OpenPBR in Rust

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

<img src="media/glass_with_thin_film.png" alt="Glass sphere with a thin-film coating, rendered with this implementation" width="600"/>

A pure-Rust implementation of [OpenPBR](https://github.com/AcademySoftwareFoundation/OpenPBR). It's mainly written for path tracers, but can be used for rasterization as well. The goal is to be as physically correct as possible while maintaining reasonable performance, eventually covering the full specification. At the moment, volumetrics, emissives, and thin-walled mode are still missing.

## What is OpenPBR?

OpenPBR is an open material model from the Academy Software Foundation (ASWF). It's a fixed set of material parameters and rendering guidelines. The standard is flexible about how materials are rendered, but the structure itself is fixed. Unlike MaterialX, there are no arbitrary material graphs; materials are represented as a fixed stack of layers, each with a fixed set of parameters. For the vast majority of materials, this is more than enough.

If you're familiar with glTF, think of it as the glTF material model with every `KHR_materials_*` extension enabled.

| Layer | Description |
| --- | --- |
| **Base substrate** | The bottom-most layer, and the standard PBR model for the most part. A mix of diffuse and specular components (plus a subsurface component, not yet implemented). The specular component may be metallic or dielectric, and the dielectric component may be reflective, transmissive, or a mixture between the two. Roughness can vary per-component and be anisotropic. The base layer may also be emissive. |
| **Thin-film** | A layer directly above the specular base, thinner than the base's roughness scale, that changes the appearance of reflected and refracted light through interference. Visually it produces colored bands. You can see the effect on soap bubbles and oil slicks. |
| **Coat** | A translucent layer above the base and thin-film layers, like the clear coat on car paint. Unlike thin-film, it has its own roughness which can (in principle) dramatically affect how light reaches the base layer; we approximate this. |
| **Fuzz** | A diffuse layer above the coat, modeling fibers such as cloth or dust. |

You can read the [spec](https://academysoftwarefoundation.github.io/OpenPBR) for more information. Otherwise, the docs on the `Material` struct are a good starting point.

## Implementation

There are two other from-scratch implementations worth knowing about: the [reference viewer](https://github.com/portsmouth/OpenPBR-viewer) in WebGL, and [Adobe's implementation](https://github.com/adobe/openpbr-bsdf) in C++/GLSL/CUDA/MSL. Both are fairly complete, but also quite different from each other. This implementation is its own, though it takes inspiration from both. It started as a port of a rudimentary, incomplete GLSL implementation I'd previously used in a path tracer.

The implementation is split into lobes, each as independent as possible. The full output is simply a weighted average of the lobes' outputs. Each lobe can also be used on its own. You'll find them in `openpbr/src/lobes`; see the docs on each lobe for implementation details.

The only mandatory dependencies are [`glam`](https://crates.io/crates/glam) for vector types, [`num-complex`](https://crates.io/crates/num-complex), and [`num-traits`](https://crates.io/crates/num-traits). The crate supports no_std.

Only RGB is supported at the moment, and all computations are done in `f32`. The geometric cosine term is not included in the output.

## Getting started

The main entry points are the `Material` and `Bsdf` structs. If you're unfamiliar with what a BSDF is, start with the docs on `Bsdf`.

A `Bsdf` is built from a `Material` and `wo`, the outgoing light direction. All vectors are in *local space*, with the surface normal along positive Z; use `math::SurfaceBasis` to convert to and from world space.

Once you have a `Bsdf`, you can sample and evaluate it:

- **`Bsdf::eval`**: Given an incoming light direction `wi`, returns the attenuation of the ray.
- **`Bsdf::sample`**: Given a `Sampler`, it produces a `Sample`. This includes a `wi` direction, its probability density, and the evaluation at that direction, plus some extra bookkeeping for dispersion (safe to ignore if dispersion isn't enabled).

See `viewer/src/path_tracer.rs` for a complete path tracer example, including the extra steps needed to handle dispersion.

## Viewer

The `viewer` crate is a small app for testing the implementation interactively. Run it with:

```sh
cargo run --release
```

Then select an OBJ file and an HDR environment map. The left panel lets you render the model with different `Material` configurations, and switch between this implementation and the Adobe implementation (linked in via FFI through `openpbr-oracle`).

## Testing

Every lobe is checked against the same statistical tests in `openpbr/src/lobes/test.rs`:

- **Sampling correctness**: `sample` reproduces the distribution described by `density`, verified with a chi-squared test against numerically integrated bins.
- **Reciprocity**: `eval` obeys Helmholtz reciprocity.
- **Energy conservation**: `eval` never returns more energy than it received, integrated over the sphere.

These run across many material configurations per lobe: rough and smooth, isotropic and anisotropic, with and without coat, dispersive, thin-film, and viewed from both inside and outside the surface. The implementation has also been extensively cross-checked against Adobe's using the viewer. The two implementations aren't identical, so some differences are expected, but they should look very similar in most cases.

## GPU?
Ray tracers are commonly GPUs these days. So does this crate work on GPUs? Not yet, but that remains a goal. In theory it should be possible with [RustGPU](https://github.com/rust-gpu/rust-gpu). It remains to see how difficult it is to port.
