fn main() {
    // The ORT Windows static distribution contains its DirectML provider.
    // Resolve those imports from the Windows SDK, including offline builds
    // where ORT_LIB_LOCATION bypasses the distributor's link metadata.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        println!("cargo:rustc-link-lib=dxcore");
        println!("cargo:rustc-link-lib=directml");
    }
    tauri_build::build()
}
