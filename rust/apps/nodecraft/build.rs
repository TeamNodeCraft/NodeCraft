use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
    let repo_root = PathBuf::from(&manifest).join("../../..");
    let dot_git = repo_root.join(".git");
    if dot_git.is_dir() {
        println!("cargo:rerun-if-changed={}", dot_git.join("HEAD").display());
        println!("cargo:rerun-if-changed={}", dot_git.join("refs/heads").display());
    } else if dot_git.is_file() {
        // Git worktree: `.git` is a file containing `gitdir: <path>`.
        if let Ok(content) = std::fs::read_to_string(&dot_git)
            && let Some(dir) = content.trim().strip_prefix("gitdir:")
        {
            let git_dir = PathBuf::from(dir.trim());
            println!("cargo:rerun-if-changed={}", git_dir.join("HEAD").display());
        }
    }
    println!("cargo:rerun-if-changed=../../Cargo.lock");
    println!("cargo:rerun-if-env-changed=NODECRAFT_GIT_HASH");

    let hash = std::env::var("NODECRAFT_GIT_HASH")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            Command::new("git")
                .args(["rev-parse", "--short", "HEAD"])
                .current_dir(&manifest)
                .output()
                .ok()
                .filter(|output| output.status.success())
                .and_then(|output| String::from_utf8(output.stdout).ok())
                .map(|hash| hash.trim().to_owned())
                .filter(|hash| !hash.is_empty())
        })
        .unwrap_or_else(|| "unknown".to_owned());
    println!("cargo:rustc-env=NODECRAFT_GIT_HASH={hash}");
    let lock = std::fs::read_to_string(format!("{manifest}/../../Cargo.lock")).unwrap_or_default();
    let mut in_kernel = false;
    let mut solidcore = "unknown".to_owned();
    for line in lock.lines() {
        let trimmed = line.trim();
        if trimmed == "name = \"scx-brep\"" || trimmed == "name = \"solidcore\"" {
            in_kernel = true;
        } else if in_kernel && trimmed.starts_with("source = \"git+") {
            if let Some(rev) = line.split('#').nth(1) {
                solidcore = rev.trim_end_matches('"').chars().take(7).collect();
            }
            break;
        }
    }
    println!("cargo:rustc-env=SOLIDCORE_GIT_HASH={solidcore}");

    #[cfg(windows)]
    {
        let icon = format!("{manifest}/../../../windows/nodecraft.ico");
        println!("cargo:rerun-if-changed={icon}");
        let mut res = winresource::WindowsResource::new();
        res.set("ProductName", "NodeCraft");
        res.set("FileDescription", "NodeCraft — Procedural CAD");
        if std::path::Path::new(&icon).is_file() {
            res.set_icon(&icon);
        }
        if let Err(err) = res.compile() {
            panic!("failed to compile Windows icon/version resource: {err}");
        }
    }
}
