fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        // Ensure ort-sys links SHGetKnownFolderPath / CoTaskMemFree on x86_64-pc-windows-gnu
        // even when RUSTFLAGS overrides .cargo/config.toml (e.g. in check_deps.py).
        println!("cargo:rustc-link-arg=-lshell32");
        println!("cargo:rustc-link-arg=-lole32");
    }
}
