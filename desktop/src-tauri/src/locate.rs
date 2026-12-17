//! Find the Mono2VR checkout and its project-local Python.

use std::path::{Path, PathBuf};

/// Walk parents until a directory contains `mono2vr/bridge.py`.
pub fn project_root_from(start: &Path) -> Option<PathBuf> {
    let mut current = if start.is_file() {
        start.parent().map(Path::to_path_buf)
    } else {
        Some(start.to_path_buf())
    };
    while let Some(dir) = current {
        if dir.join("mono2vr").join("bridge.py").is_file() {
            return Some(dir);
        }
        current = dir.parent().map(Path::to_path_buf);
    }
    None
}

/// `.local/venv/Scripts/python.exe` on Windows, `.local/venv/bin/python` elsewhere.
pub fn python_executable(project: &Path) -> Option<PathBuf> {
    let venv = project.join(".local").join("venv");
    let windows = venv.join("Scripts").join("python.exe");
    if windows.is_file() {
        return Some(windows);
    }
    let unix = venv.join("bin").join("python");
    if unix.is_file() {
        return Some(unix);
    }
    None
}

/// Asset URL the webview can give to `<video>` and `<img>`.
///
/// The path is `encodeURIComponent`-encoded, including slashes. Tauri's asset
/// handler strips one leading slash and then percent-decodes, so an encoded
/// slash is what keeps a Linux absolute path absolute. The file is streamed
/// with HTTP range requests, so 4K scrubbing does not copy the video.
pub fn asset_url(path: &str) -> String {
    let encoded = encode_uri_component(path);
    if cfg!(windows) {
        format!("http://asset.localhost/{encoded}")
    } else {
        format!("asset://localhost/{encoded}")
    }
}

fn encode_uri_component(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    for byte in path.bytes() {
        if is_component_unreserved(byte) {
            out.push(byte as char);
        } else {
            out.push('%');
            out.push(hex(byte >> 4));
            out.push(hex(byte & 0x0f));
        }
    }
    out
}

fn is_component_unreserved(byte: u8) -> bool {
    matches!(
        byte,
        b'A'..=b'Z'
            | b'a'..=b'z'
            | b'0'..=b'9'
            | b'-'
            | b'_'
            | b'.'
            | b'!'
            | b'~'
            | b'*'
            | b'\''
            | b'('
            | b')'
    )
}

fn hex(nibble: u8) -> char {
    char::from(b"0123456789ABCDEF"[nibble as usize])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn walks_up_to_the_repo_and_finds_both_venv_layouts() {
        let root = std::env::temp_dir().join(format!("mono2vr-locate-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("mono2vr")).unwrap();
        fs::write(root.join("mono2vr").join("bridge.py"), b"# bridge\n").unwrap();
        fs::create_dir_all(root.join(".local").join("venv").join("Scripts")).unwrap();
        fs::write(root.join(".local").join("venv").join("Scripts").join("python.exe"), b"").unwrap();
        let nested = root.join(".local").join("cargo-target").join("release");
        fs::create_dir_all(&nested).unwrap();
        assert_eq!(project_root_from(&nested).as_deref(), Some(root.as_path()));
        assert!(python_executable(&root)
            .unwrap()
            .ends_with(Path::new("Scripts").join("python.exe")));

        fs::create_dir_all(root.join(".local").join("venv").join("bin")).unwrap();
        let unix = root.join(".local").join("venv").join("bin").join("python");
        fs::write(&unix, b"").unwrap();
        fs::remove_file(root.join(".local").join("venv").join("Scripts").join("python.exe")).unwrap();
        assert_eq!(python_executable(&root).as_deref(), Some(unix.as_path()));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn asset_url_encodes_slashes_so_the_handler_can_restore_them() {
        let url = asset_url("/videos/my clip.mp4");
        assert!(url.contains("%2Fvideos%2Fmy%20clip.mp4"), "{url}");
        let windows = "D:\\Clips\\a b.mkv";
        let encoded = encode_uri_component(windows);
        assert!(encoded.starts_with("D%3A%5CClips%5Ca%20b.mkv"), "{encoded}");
    }
}
