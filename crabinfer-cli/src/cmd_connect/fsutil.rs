//! The only code in `connect` that writes user files (17-08, OPS-07).
//!
//! `backup_then_atomic_write`:
//! - refuses any path outside the write root (`CRABINFER_CONNECT_WRITE_ROOT`)
//!   after canonicalization;
//! - writes nothing when the contents are already identical (idempotent);
//! - backs an existing file up to `<file>.crabinfer-bak-<UTC yyyymmddThhmmss>`
//!   first (a second backup in the same second gets `-1`, `-2`, ...; an earlier
//!   backup is never overwritten);
//! - writes a temp file in the same directory, fsyncs it, keeps the original
//!   file mode, renames it over the target and fsyncs the directory;
//! - writes through a symlinked target to the file it points at, so dotfile
//!   managers keep their links.

use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Mode of a newly created config file.
pub const NEW_FILE_MODE: u32 = 0o644;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriteOutcome {
    pub backup: Option<PathBuf>,
    pub changed: bool,
    /// The file actually written (the symlink target when `path` is a link).
    pub written: PathBuf,
}

/// A path outside the write root (exit code 3), or an I/O failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WriteError {
    OutsideRoot(String),
    Io(String),
}

impl std::fmt::Display for WriteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WriteError::OutsideRoot(m) | WriteError::Io(m) => f.write_str(m),
        }
    }
}

fn io(ctx: &str, p: &Path, e: std::io::Error) -> WriteError {
    WriteError::Io(format!("{ctx} {}: {e}", p.display()))
}

/// Lexically normalize (`.` and `..`) an absolute path.
fn normalize(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Canonicalize a path that may not exist yet: canonicalize its deepest
/// existing ancestor and append the rest (normalized).
pub fn resolve(path: &Path) -> Result<PathBuf, WriteError> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().map_err(|e| io("current dir for", path, e))?.join(path)
    };
    let abs = normalize(&abs);
    let mut existing = abs.as_path();
    let mut rest: Vec<std::ffi::OsString> = Vec::new();
    loop {
        if existing.exists() {
            break;
        }
        match (existing.parent(), existing.file_name()) {
            (Some(parent), Some(name)) => {
                rest.push(name.to_os_string());
                existing = parent;
            }
            _ => break,
        }
    }
    let mut out = fs::canonicalize(existing).map_err(|e| io("canonicalize", existing, e))?;
    for name in rest.iter().rev() {
        out.push(name);
    }
    Ok(out)
}

/// Refuse `path` unless it resolves under `root` (when a root is set).
pub fn check_write_root(path: &Path, root: Option<&Path>) -> Result<PathBuf, WriteError> {
    let resolved = resolve(path)?;
    if let Some(root) = root {
        let root_c = resolve(root)?;
        if !resolved.starts_with(&root_c) {
            return Err(WriteError::OutsideRoot(format!(
                "refusing to write {}: outside CRABINFER_CONNECT_WRITE_ROOT ({})",
                resolved.display(),
                root_c.display()
            )));
        }
    }
    Ok(resolved)
}

/// UTC `yyyymmddThhmmss` for a unix timestamp (civil-from-days, no chrono).
pub fn utc_stamp(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let (h, m, s) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(mo <= 2);
    format!("{y:04}{mo:02}{d:02}T{h:02}{m:02}{s:02}")
}

/// First free `<file>.crabinfer-bak-<stamp>[-N]` next to `path`.
pub fn backup_path(path: &Path, stamp: &str) -> PathBuf {
    let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let base = path.with_file_name(format!("{name}.crabinfer-bak-{stamp}"));
    if !base.exists() {
        return base;
    }
    (1..)
        .map(|n| path.with_file_name(format!("{name}.crabinfer-bak-{stamp}-{n}")))
        .find(|p| !p.exists())
        .expect("unbounded")
}

#[cfg(unix)]
fn file_mode(meta: &fs::Metadata) -> u32 {
    use std::os::unix::fs::PermissionsExt;
    meta.permissions().mode() & 0o7777
}

#[cfg(unix)]
fn set_mode(f: &fs::File, mode: u32) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    f.set_permissions(fs::Permissions::from_mode(mode))
}

#[cfg(not(unix))]
fn file_mode(_: &fs::Metadata) -> u32 {
    NEW_FILE_MODE
}

#[cfg(not(unix))]
fn set_mode(_: &fs::File, _: u32) -> std::io::Result<()> {
    Ok(())
}

/// Write `contents` to a fresh temp file next to `target` (fsynced, `mode`
/// set). The target is not touched; see [`commit`].
pub fn stage(target: &Path, contents: &str, mode: u32) -> Result<PathBuf, WriteError> {
    static N: AtomicU64 = AtomicU64::new(0);
    let dir = target.parent().ok_or_else(|| WriteError::Io(format!("no parent dir for {}", target.display())))?;
    let name = target.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let tmp = dir.join(format!(".{name}.crabinfer-tmp-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    let mut f = fs::OpenOptions::new().write(true).create_new(true).open(&tmp).map_err(|e| io("create", &tmp, e))?;
    let res = f
        .write_all(contents.as_bytes())
        .and_then(|_| set_mode(&f, mode))
        .and_then(|_| f.sync_all());
    if let Err(e) = res {
        let _ = fs::remove_file(&tmp);
        return Err(io("write", &tmp, e));
    }
    Ok(tmp)
}

/// Rename a staged temp file over `target` and fsync the directory.
pub fn commit(tmp: &Path, target: &Path) -> Result<(), WriteError> {
    if let Err(e) = fs::rename(tmp, target) {
        let _ = fs::remove_file(tmp);
        return Err(io("rename onto", target, e));
    }
    if let Some(dir) = target.parent() {
        if let Ok(d) = fs::File::open(dir) {
            let _ = d.sync_all();
        }
    }
    Ok(())
}

/// Back up (if needed) and atomically replace `path` with `contents`.
pub fn backup_then_atomic_write(path: &Path, contents: &str, root: Option<&Path>) -> Result<WriteOutcome, WriteError> {
    let target = check_write_root(path, root)?;
    let existing = match fs::read(&target) {
        Ok(b) => Some(b),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(io("read", &target, e)),
    };
    if existing.as_deref() == Some(contents.as_bytes()) {
        return Ok(WriteOutcome { backup: None, changed: false, written: target });
    }
    let dir = target.parent().ok_or_else(|| WriteError::Io(format!("no parent dir for {}", target.display())))?;
    fs::create_dir_all(dir).map_err(|e| io("create dir", dir, e))?;

    let mut backup = None;
    let mut mode = NEW_FILE_MODE;
    if let Some(old) = existing {
        let meta = fs::metadata(&target).map_err(|e| io("stat", &target, e))?;
        mode = file_mode(&meta);
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or_default();
        let bak = backup_path(&target, &utc_stamp(now));
        // The backup is itself written atomically and never replaces a file.
        let tmp = stage(&bak, &String::from_utf8_lossy(&old), mode)?;
        if bak.exists() {
            let _ = fs::remove_file(&tmp);
            return Err(WriteError::Io(format!("backup {} appeared concurrently", bak.display())));
        }
        if String::from_utf8(old.clone()).is_err() {
            // Non-UTF-8 original: copy the raw bytes instead.
            let _ = fs::remove_file(&tmp);
            fs::write(&bak, &old).map_err(|e| io("write backup", &bak, e))?;
        } else {
            commit(&tmp, &bak)?;
        }
        backup = Some(bak);
    }
    let tmp = stage(&target, contents, mode)?;
    commit(&tmp, &target)?;
    Ok(WriteOutcome { backup, changed: true, written: target })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    fn mode_of(p: &Path) -> u32 {
        file_mode(&fs::metadata(p).unwrap())
    }

    fn backups(dir: &Path) -> Vec<PathBuf> {
        let mut v: Vec<PathBuf> = fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.to_string_lossy().contains(".crabinfer-bak-"))
            .collect();
        v.sort();
        v
    }

    #[test]
    fn utc_stamp_known_values() {
        assert_eq!(utc_stamp(0), "19700101T000000");
        assert_eq!(utc_stamp(951_782_400), "20000229T000000");
        assert_eq!(utc_stamp(1_766_188_799), "20251219T235959");
    }

    #[test]
    fn new_file_no_backup_default_mode() {
        let t = tempfile::tempdir().unwrap();
        let p = t.path().join("a/b/settings.json");
        let out = backup_then_atomic_write(&p, "{}\n", Some(t.path())).unwrap();
        assert!(out.changed);
        assert!(out.backup.is_none());
        assert_eq!(fs::read_to_string(&p).unwrap(), "{}\n");
        #[cfg(unix)]
        assert_eq!(mode_of(&p), NEW_FILE_MODE);
        assert!(backups(p.parent().unwrap()).is_empty());
    }

    #[test]
    fn existing_file_backed_up_mode_kept() {
        let t = tempfile::tempdir().unwrap();
        let p = t.path().join("config.toml");
        fs::write(&p, "old = 1\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&p, fs::Permissions::from_mode(0o600)).unwrap();
        }
        let out = backup_then_atomic_write(&p, "new = 2\n", Some(t.path())).unwrap();
        let bak = out.backup.expect("backup");
        assert!(bak.file_name().unwrap().to_string_lossy().starts_with("config.toml.crabinfer-bak-"));
        assert_eq!(fs::read_to_string(&bak).unwrap(), "old = 1\n");
        assert_eq!(fs::read_to_string(&p).unwrap(), "new = 2\n");
        #[cfg(unix)]
        {
            assert_eq!(mode_of(&p), 0o600);
            assert_eq!(mode_of(&bak), 0o600);
        }
        // No temp files left behind.
        let leftovers: Vec<_> = fs::read_dir(t.path())
            .unwrap()
            .filter(|e| e.as_ref().unwrap().file_name().to_string_lossy().contains("crabinfer-tmp"))
            .collect();
        assert!(leftovers.is_empty());
    }

    #[test]
    fn identical_contents_no_write_no_backup() {
        let t = tempfile::tempdir().unwrap();
        let p = t.path().join("x.json");
        fs::write(&p, "same").unwrap();
        let out = backup_then_atomic_write(&p, "same", Some(t.path())).unwrap();
        assert!(!out.changed);
        assert!(out.backup.is_none());
        assert!(backups(t.path()).is_empty());
    }

    #[test]
    fn same_second_backups_never_overwrite() {
        let t = tempfile::tempdir().unwrap();
        let p = t.path().join("x.json");
        fs::write(&p, "v0").unwrap();
        let mut seen = Vec::new();
        for i in 1..=3 {
            let out = backup_then_atomic_write(&p, &format!("v{i}"), Some(t.path())).unwrap();
            seen.push(out.backup.unwrap());
        }
        let b = backups(t.path());
        assert_eq!(b.len(), 3, "{b:?}");
        let mut contents: Vec<String> = seen.iter().map(|p| fs::read_to_string(p).unwrap()).collect();
        contents.sort();
        assert_eq!(contents, vec!["v0", "v1", "v2"]);
        // Explicit suffix rule.
        let stamp = "20260101T000000";
        let first = backup_path(&p, stamp);
        fs::write(&first, "").unwrap();
        assert!(backup_path(&p, stamp).to_string_lossy().ends_with(&format!("{stamp}-1")));
    }

    #[test]
    fn outside_root_refused() {
        let t = tempfile::tempdir().unwrap();
        let root = t.path().join("root");
        fs::create_dir_all(&root).unwrap();
        let outside = t.path().join("elsewhere/settings.json");
        let err = backup_then_atomic_write(&outside, "{}", Some(&root)).unwrap_err();
        assert!(matches!(err, WriteError::OutsideRoot(_)), "{err:?}");
        assert!(!outside.exists());
        // `..` tricks are normalized before the check.
        let sneaky = root.join("../elsewhere/x.json");
        assert!(matches!(backup_then_atomic_write(&sneaky, "{}", Some(&root)), Err(WriteError::OutsideRoot(_))));
    }

    #[cfg(unix)]
    #[test]
    fn symlink_escaping_root_refused_and_inside_written_through() {
        let t = tempfile::tempdir().unwrap();
        let root = t.path().join("root");
        let outside = t.path().join("outside.json");
        fs::create_dir_all(&root).unwrap();
        fs::write(&outside, "orig").unwrap();
        let link = root.join("link.json");
        std::os::unix::fs::symlink(&outside, &link).unwrap();
        assert!(matches!(backup_then_atomic_write(&link, "new", Some(&root)), Err(WriteError::OutsideRoot(_))));
        assert_eq!(fs::read_to_string(&outside).unwrap(), "orig");
        // A link inside the root is written through (the link survives).
        let real = root.join("real.json");
        fs::write(&real, "a").unwrap();
        let link2 = root.join("link2.json");
        std::os::unix::fs::symlink(&real, &link2).unwrap();
        let out = backup_then_atomic_write(&link2, "b", Some(&root)).unwrap();
        assert_eq!(out.written, fs::canonicalize(&real).unwrap());
        assert!(fs::symlink_metadata(&link2).unwrap().file_type().is_symlink());
        assert_eq!(fs::read_to_string(&real).unwrap(), "b");
    }

    #[test]
    fn crash_before_rename_leaves_original() {
        let t = tempfile::tempdir().unwrap();
        let p = t.path().join("settings.json");
        fs::write(&p, "original").unwrap();
        let tmp = stage(&p, "half-written", NEW_FILE_MODE).unwrap();
        // Simulated crash: no commit.
        assert_eq!(fs::read_to_string(&p).unwrap(), "original");
        assert_eq!(fs::read_to_string(&tmp).unwrap(), "half-written");
        assert_ne!(tmp, p);
        assert_eq!(tmp.parent(), p.parent(), "temp file lives in the same directory");
    }
}
