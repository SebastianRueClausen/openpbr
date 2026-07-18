use std::path::PathBuf;

use spirv_builder::SpirvBuilder;

fn main() {
    let shader_crate = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("builder crate has a parent directory")
        .join("openpbr-gpu");

    let result = SpirvBuilder::new(&shader_crate, "spirv-unknown-vulkan1.1")
        .release(true)
        .build()
        .expect("SPIR-V build failed");

    let module = result.module.unwrap_single();
    println!("SPIR-V module: {}", module.display());
}
