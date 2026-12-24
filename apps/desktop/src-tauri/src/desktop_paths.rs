use std::path::{Path, PathBuf};

fn local_absolute_directory_path(path: &Path) -> bool {
    if !path.is_absolute() || path.parent().is_none() {
        return false;
    }
    #[cfg(windows)]
    {
        use std::path::{Component, Prefix};
        matches!(
            path.components().next(),
            Some(Component::Prefix(prefix))
                if matches!(prefix.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_))
        )
    }
    #[cfg(not(windows))]
    {
        true
    }
}

fn existing_directory(path: &Path) -> bool {
    local_absolute_directory_path(path)
        && path.is_dir()
        && path
            .canonicalize()
            .is_ok_and(|p| local_absolute_directory_path(&p))
}

pub(crate) fn data_root(default: PathBuf, isolated_path: Option<&Path>) -> Result<PathBuf, String> {
    let Some(path) = isolated_path else {
        return Ok(default);
    };
    if !existing_directory(path) {
        return Err("LOCAVATAR_DATA_ROOT must be an existing absolute local directory".into());
    }
    Ok(path.to_path_buf())
}

#[derive(Debug)]
pub(crate) struct ModelRoot {
    pub path: PathBuf,
    pub can_download: bool,
}

pub(crate) fn model_root(
    managed: PathBuf,
    requested: Option<&Path>,
    isolated: bool,
) -> Result<ModelRoot, String> {
    // Isolated runs use the launcher's selected root; renderer settings may
    // neither redirect the run to the live cache nor write into a test overlay.
    if isolated {
        return Ok(ModelRoot {
            path: managed,
            can_download: false,
        });
    }
    if let Some(path) = requested.filter(|p| *p != managed.as_path()) {
        if !existing_directory(path) {
            return Err("Select an existing absolute local model directory".into());
        }
        // Aliases to the same existing directory still use the managed write
        // path. Canonical paths are for comparison only (Windows model loaders
        // expect ordinary path spellings).
        if !matches!((path.canonicalize(), managed.canonicalize()), (Ok(a), Ok(b)) if a == b) {
            return Ok(ModelRoot {
                path: path.to_path_buf(),
                can_download: false,
            });
        }
    }
    Ok(ModelRoot {
        path: managed,
        can_download: true,
    })
}
pub(crate) fn work_root(normal: PathBuf, isolated_data: Option<&Path>) -> Result<PathBuf, String> {
    let Some(data) = isolated_data else {
        return Ok(normal);
    };
    let work = data.join("work");
    for dir in [&work, &work.join("voices")] {
        match std::fs::symlink_metadata(dir) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Ok(metadata) if is_plain_directory(&metadata) => (),
            _ => return Err(format!("Unsafe isolated directory: {}", dir.display())),
        }
    }
    Ok(work)
}

fn is_plain_directory(metadata: &std::fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
        metadata.is_dir() && metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT == 0
    }
    #[cfg(not(windows))]
    {
        metadata.is_dir()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Sandbox(PathBuf);

    impl Sandbox {
        fn new() -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static NEXT_ID: AtomicU64 = AtomicU64::new(0);
            let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "locavatar-desktop-paths-{}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos(),
                seq,
            ));
            std::fs::create_dir(&root).unwrap();
            Self(root)
        }

        fn create(&self, name: &str) -> PathBuf {
            let dir = self.0.join(name);
            std::fs::create_dir(&dir).unwrap();
            dir
        }
    }

    impl Drop for Sandbox {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn existing_process_override_keeps_writes_out_of_standard_data() {
        let temp = Sandbox::new();
        let standard = temp.0.join("standard");
        let qa = temp.create("isolated");
        let path = data_root(standard.clone(), Some(&qa)).unwrap();
        assert_eq!(path.join("work"), qa.join("work"));
        assert!(!standard.exists());
        assert_eq!(data_root(standard.clone(), None).unwrap(), standard);
    }

    #[test]
    fn invalid_explicit_override_does_not_fall_back_to_live_data() {
        let temp = Sandbox::new();
        let standard = temp.create("standard");
        let file = temp.0.join("file");
        std::fs::write(&file, b"fixture").unwrap();
        for bad in [
            Path::new("relative"),
            &temp.0.join("missing"),
            file.as_path(),
        ] {
            assert!(data_root(standard.clone(), Some(bad)).is_err(), "validated {bad:?}");
        }
        assert!(!standard.join("work").exists());
    }

    #[test]
    fn existing_custom_cache_can_launch_or_scan_but_cannot_download() {
        let temp = Sandbox::new();
        let managed = temp.create("managed");
        let custom = temp.create("custom");
        let picked = model_root(managed.clone(), Some(&custom), false).unwrap();
        assert_eq!(picked.path, custom);
        assert!(!picked.can_download);
        let default = model_root(managed.clone(), Some(&managed), false).unwrap();
        assert_eq!(default.path, managed);
        assert!(default.can_download);
        let absent_default = temp.0.join("unprovisioned");
        assert!(model_root(absent_default, None, false).unwrap().can_download);
    }

    #[test]
    fn invalid_custom_selection_cannot_redirect_io_to_default() {
        let temp = Sandbox::new();
        let managed = temp.create("managed");
        for bad in [Path::new("relative"), &temp.0.join("missing")] {
            assert!(model_root(managed.clone(), Some(bad), false).is_err());
        }
    }

    #[test]
    fn isolated_overlay_cannot_download_or_switch_to_saved_live_root() {
        let temp = Sandbox::new();
        let overlay = temp.create("overlay");
        let saved_live = temp.create("saved-live");
        let selected = model_root(overlay.clone(), Some(&saved_live), true).unwrap();
        assert_eq!(selected.path, overlay);
        assert!(!selected.can_download);
    }
    #[test]
    fn isolated_work_ignores_normal_paths_but_rejects_a_file_at_voices() {
        let temp = Sandbox::new();
        let live = temp.create("live");
        let isolated = temp.create("isolated");
        assert_eq!(work_root(live.clone(), None).unwrap(), live);
        assert_eq!(
            work_root(live.clone(), Some(&isolated)).unwrap(),
            isolated.join("work")
        );
        std::fs::create_dir(isolated.join("work")).unwrap();
        std::fs::write(isolated.join("work/voices"), b"not a directory").unwrap();
        assert!(work_root(live, Some(&isolated)).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn isolated_work_or_voices_junction_cannot_redirect_to_live_data() {
        for relative in ["work", "work/voices"] {
            let temp = Sandbox::new();
            let live = temp.create("live");
            let isolated = temp.create("isolated");
            let child = relative.split('/').fold(isolated.clone(), |p, name| p.join(name));
            if relative != "work" {
                std::fs::create_dir(isolated.join("work")).unwrap();
            }
            let result = std::process::Command::new("cmd.exe")
                .args(["/c", "mklink", "/J"])
                .arg(&child)
                .arg(&live)
                .output()
                .unwrap();
            assert!(result.status.success(), "{:?}", result);
            let rejected = work_root(live.clone(), Some(&isolated)).is_err();
            std::fs::remove_dir(&child).unwrap();
            assert!(live.exists());
            assert!(rejected, "unexpectedly accepted junction at {relative}");
        }
    }
}
