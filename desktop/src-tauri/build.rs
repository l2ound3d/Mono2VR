fn main() {
    // Rebuild the Windows executable resources when the app icon changes.
    println!("cargo:rerun-if-changed=icons/icon.ico");
    tauri_build::build()
}
