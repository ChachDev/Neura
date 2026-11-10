fn main() {
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_CUDA");
    println!("cargo:rerun-if-env-changed=CARGO_CFG_TARGET_ENV");
    println!("cargo:rerun-if-env-changed=CARGO_CFG_TARGET_FEATURE");
    let cuda = std::env::var_os("CARGO_FEATURE_CUDA").is_some();
    let msvc = std::env::var("CARGO_CFG_TARGET_ENV").is_ok_and(|value| value == "msvc");
    let static_crt = std::env::var("CARGO_CFG_TARGET_FEATURE")
        .unwrap_or_default()
        .split(',')
        .any(|feature| feature == "crt-static");
    if cuda && msvc && !static_crt {
        // CUDA 13's driver-loader C archive requests LIBCMT. Select the
        // dynamic CRT used by Rust and /MD CUDA objects instead of mixing CRTs.
        println!("cargo:rustc-link-arg=/NODEFAULTLIB:LIBCMT");
    }
}
