use std::{env, path::Path, process::Command};

const CAPABILITIES: &[&str] = &[
    "feat4",
    "trans28.v1",
    "endgame_snapshot",
    "exact_mcts",
    "viewer_public_projection",
];

fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn watch_git_path(name: &str) {
    // git-path handles both ordinary clones and linked worktrees.
    if let Some(path) = git(&["rev-parse", "--git-path", name]) {
        let path = Path::new(&path);
        if path.exists() {
            println!("cargo:rerun-if-changed={}", path.display());
        } else if name.starts_with("refs/") {
            // A packed branch may gain a loose ref on the next commit.
            if let Some(parent) = path.ancestors().find(|p| p.is_dir()) {
                println!("cargo:rerun-if-changed={}", parent.display());
            }
        }
    }
}

fn main() {
    println!("cargo:rerun-if-env-changed=BRIDGE_GIT_SHA");
    let head = git(&["rev-parse", "--verify", "HEAD"]);
    if head.is_some() {
        watch_git_path("HEAD");
        if let Some(branch) = git(&["symbolic-ref", "-q", "HEAD"]) {
            watch_git_path(&branch);
            watch_git_path("packed-refs");
        }
    }

    let sha = head
        .or_else(|| env::var("BRIDGE_GIT_SHA").ok())
        .expect("cannot read git HEAD; set BRIDGE_GIT_SHA when building from a source archive");
    assert!(
        matches!(sha.len(), 40 | 64) && sha.bytes().all(|b| b.is_ascii_hexdigit()),
        "BRIDGE_GIT_SHA must be a full Git object ID"
    );
    println!(
        "cargo:rustc-env=BRIDGE_GIT_SHA={}",
        sha.to_ascii_lowercase()
    );
    println!(
        "cargo:rustc-env=BRIDGE_CAPABILITIES={}",
        CAPABILITIES.join(",")
    );
}
