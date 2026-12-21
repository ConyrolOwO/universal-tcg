use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
    process::{Command, Output},
};

use serde::Deserialize;

const KERNEL_CRATES: [&str; 3] = ["tcg-core", "tcg-ir", "tcg-pack"];
const HOST_CRATES: [&str; 3] = ["tcg-mtg", "tcg-ptcg", "tcg-riftbound"];
const DIALECT_TERMS: &[&str] = &[
    "might",
    "rune",
    "runes",
    "battlefield",
    "battlefields",
    "mana",
    "prize",
    "prizes",
    "don",
    "dons",
    "riftbound",
    "ptcg",
    "mtg",
    "ygo",
    "opcg",
];

#[derive(Deserialize)]
struct Metadata {
    packages: Vec<Package>,
    workspace_members: BTreeSet<String>,
    resolve: Resolve,
}

#[derive(Deserialize)]
struct Package {
    id: String,
    name: String,
}

#[derive(Deserialize)]
struct Resolve {
    nodes: Vec<Node>,
}

#[derive(Deserialize)]
struct Node {
    id: String,
    dependencies: Vec<String>,
}

fn checked_crates() -> impl Iterator<Item = &'static str> {
    KERNEL_CRATES
        .into_iter()
        .chain(HOST_CRATES)
        .chain(["tcg-db"])
}

#[test]
fn kernel_and_database_dependencies_respect_module_boundaries() {
    // Both commands resolve a graph without starting a nested Cargo build.
    let output = cargo(&[
        "metadata",
        "--format-version",
        "1",
        "--locked",
        "--offline",
        "--all-features",
    ]);
    let violations = if output.status.success() {
        let metadata: Metadata =
            serde_json::from_slice(&output.stdout).expect("valid Cargo metadata");
        dependencies_from_metadata(&metadata)
    } else {
        dependencies_from_trees(&String::from_utf8_lossy(&output.stderr))
    };
    assert!(
        violations.is_empty(),
        "forbidden crate dependencies: {violations:#?}"
    );
}

fn dependencies_from_metadata(metadata: &Metadata) -> BTreeSet<(&'static str, String)> {
    let packages: BTreeMap<_, _> = metadata
        .packages
        .iter()
        .map(|p| (p.id.as_str(), p))
        .collect();
    let nodes: BTreeMap<_, _> = metadata
        .resolve
        .nodes
        .iter()
        .map(|n| (n.id.as_str(), n))
        .collect();
    let mut violations = BTreeSet::new();
    for root in checked_crates() {
        let package = metadata
            .packages
            .iter()
            .find(|p| p.name == root && metadata.workspace_members.contains(&p.id))
            .unwrap_or_else(|| panic!("missing workspace crate {root}"));
        let mut stack = vec![package.id.as_str()];
        let mut seen = BTreeSet::new();
        while let Some(id) = stack.pop() {
            if seen.insert(id) {
                let name = &packages[id].name;
                if forbidden_edge(root, name) {
                    violations.insert((root, name.clone()));
                }
                stack.extend(nodes[id].dependencies.iter().map(String::as_str));
            }
        }
    }
    violations
}

fn dependencies_from_trees(metadata_error: &str) -> BTreeSet<(&'static str, String)> {
    let mut violations = BTreeSet::new();
    for root in checked_crates() {
        // On an offline runner, unrelated workspace crates can prevent metadata from resolving.
        let output = cargo(&[
            "tree",
            "--locked",
            "--offline",
            "--all-features",
            "--target",
            "all",
            "--package",
            root,
            "--edges",
            "normal,build,dev",
            "--prefix",
            "none",
            "--format",
            "{p}",
        ]);
        assert!(
            output.status.success(),
            "could not inspect {root}; cargo metadata: {metadata_error}; cargo tree: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let tree = String::from_utf8(output.stdout).expect("Cargo tree is UTF-8");
        let mut names = tree
            .lines()
            .filter_map(|line| line.split_ascii_whitespace().next());
        assert_eq!(names.next(), Some(root), "missing Cargo tree root");
        violations.extend(
            names
                .filter(|name| forbidden_edge(root, name))
                .map(|name| (root, name.to_owned())),
        );
    }
    violations
}

// Check every reachable package, including build and test dependencies. Hosts
// may depend on shared runtime crates but never on a different game or the DB.
fn forbidden_edge(root: &str, dependency: &str) -> bool {
    if root == dependency {
        return false;
    }
    if KERNEL_CRATES.contains(&root) && forbidden_dependency(dependency) {
        return true;
    }
    if dependency.starts_with("tcg-") || dependency.starts_with("tcg_") {
        return match root {
            "tcg-pack" => true,
            "tcg-db" | "tcg-core" => dependency != "tcg-pack",
            _ => !KERNEL_CRATES.contains(&dependency),
        };
    }
    dependency
        .split(['-', '_'])
        .any(|word| matches!(word, "riftbound" | "ptcg" | "mtg" | "ygo" | "opcg"))
}

fn forbidden_dependency(name: &str) -> bool {
    let name = name.replace('-', "_");
    matches!(
        name.as_str(),
        "tcg_db"
            | "rusqlite"
            | "libsql"
            | "json"
            | "json5"
            | "tinyjson"
            | "yaml"
            | "saphyr"
            | "serde_yml"
    ) || [
        "sqlite",
        "libsqlite",
        "serde_json",
        "simd_json",
        "jsonc_parser",
        "serde_yaml",
        "yaml_rust",
        "saphyr",
        "libyaml",
    ]
    .iter()
    .any(|prefix| name.starts_with(prefix) || name.contains(&format!("_{prefix}")))
        || name
            .split('_')
            .any(|word| matches!(word, "riftbound" | "ptcg" | "mtg" | "ygo" | "opcg"))
        || (name.starts_with("tcg_") && forbidden_term(&name).is_some())
}

#[test]
fn kernel_rust_sources_exclude_dialect_terms() {
    let mut violations = Vec::new();
    for name in KERNEL_CRATES {
        let crate_dir = workspace().join("tcg_core/common").join(name);
        let build_dir = crate_dir.join("target");
        assert!(
            check_sources(&crate_dir, &build_dir, &mut violations) > 0,
            "missing Rust sources in {name}"
        );
    }
    violations.sort();
    assert!(
        violations.is_empty(),
        "forbidden dialect terms:\n{}",
        violations.join("\n")
    );
}

fn check_sources(path: &Path, build_dir: &Path, violations: &mut Vec<String>) -> usize {
    let entries =
        fs::read_dir(path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let mut files = 0;
    for entry in entries {
        let entry = entry.expect("read directory entry");
        let kind = entry.file_type().expect("read directory entry type");
        let path = entry.path();
        if kind.is_dir() && path != build_dir {
            files += check_sources(&path, build_dir, violations);
        } else if kind.is_file() && path.extension().is_some_and(|ext| ext == "rs") {
            files += 1;
            let source = fs::read_to_string(&path)
                .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
            for (line, text) in source.lines().enumerate() {
                if let Some(term) = forbidden_term(text) {
                    violations.push(format!("{}:{} {term}", path.display(), line + 1));
                }
            }
        }
    }
    files
}

fn forbidden_term(text: &str) -> Option<&str> {
    text.split(|c: char| !c.is_ascii_alphanumeric() && !matches!(c, '\'' | '’'))
        .filter(|word| {
            let word = word.trim_matches(['\'', '’']);
            !word.eq_ignore_ascii_case("don't") && !word.eq_ignore_ascii_case("don’t")
        })
        .flat_map(|word| word.split(|c: char| !c.is_ascii_alphanumeric()))
        .find_map(identifier_term)
}

fn identifier_term(identifier: &str) -> Option<&str> {
    let is_dialect = |word: &str| {
        DIALECT_TERMS
            .iter()
            .any(|term| word.eq_ignore_ascii_case(term))
    };
    if is_dialect(identifier) {
        return Some(identifier);
    }
    let bytes = identifier.as_bytes();
    let mut start = 0;
    let mut previous_start = None;
    let boundaries = (1..bytes.len()).filter(|&end| {
        let previous = bytes[end - 1];
        let current = bytes[end];
        let acronym_end =
            previous.is_ascii_uppercase() && bytes.get(end + 1).is_some_and(u8::is_ascii_lowercase);
        (current.is_ascii_uppercase() && (previous.is_ascii_lowercase() || acronym_end))
            || (current.is_ascii_digit() != previous.is_ascii_digit())
    });
    for end in boundaries.chain(std::iter::once(bytes.len())) {
        if is_dialect(&identifier[start..end]) {
            return Some(&identifier[start..end]);
        }
        if let Some(previous_start) = previous_start
            && is_dialect(&identifier[previous_start..end])
        {
            return Some(&identifier[previous_start..end]);
        }
        previous_start = Some(start);
        start = end;
    }
    None
}

#[test]
fn term_scan_checks_word_and_identifier_boundaries() {
    for value in [
        "Move a unit to a battlefield.",
        "rune_count",
        "staticManaCost",
        "collectPrizes",
        "MAX_DON",
        "MTGDeck",
        "TcgYgoRuntime",
        "rune2",
        "ptcg:example",
        "OpCG::default()",
        "loadOpCGDeck",
        "RiftBoundGame",
        "chooseDONs",
    ] {
        assert!(forbidden_term(value).is_some(), "missed {value}");
    }
    for value in [
        "trait Metadata",
        "normal_runtime",
        "abandon",
        "donation",
        "don't advance",
        "don’t advance",
    ] {
        assert_eq!(forbidden_term(value), None, "misclassified {value}");
    }
}

#[test]
fn dependency_scan_checks_catalog_and_parser_crate_names() {
    for name in [
        "tcg-db",
        "tcg-riftbound",
        "ptcg-rules",
        "libsqlite3-sys",
        "serde_json",
        "serde-saphyr",
        "yaml-rust2",
    ] {
        assert!(forbidden_dependency(name), "missed {name}");
    }
    for name in ["tcg-core", "tcg-ir", "tcg-pack", "serde", "rkyv"] {
        assert!(!forbidden_dependency(name), "misclassified {name}");
    }
}

#[test]
fn engine_hosts_and_compiler_share_only_their_declared_contracts() {
    for host in HOST_CRATES {
        for other in HOST_CRATES {
            assert_eq!(forbidden_edge(host, other), host != other);
        }
        for common in KERNEL_CRATES {
            assert!(forbidden_edge(common, host));
            assert!(!forbidden_edge(host, common));
        }
        assert!(forbidden_edge("tcg-db", host));
        assert!(forbidden_edge(host, "tcg-db"));
    }
    for root in checked_crates() {
        assert!(forbidden_edge(root, "tcg-ai-bridge"));
        assert!(forbidden_edge(root, "tcg-ui"));
    }
    assert!(!forbidden_edge("tcg-db", "tcg-pack"));
    assert!(!forbidden_edge("tcg-db", "rusqlite"));
    assert!(forbidden_edge("tcg-db", "tcg-core"));
    assert!(forbidden_edge("tcg-db", "tcg-ir"));
    assert!(forbidden_edge("tcg-pack", "tcg-core"));
}

fn workspace() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .expect("workspace root")
}

fn cargo(args: &[&str]) -> Output {
    Command::new(env!("CARGO"))
        .current_dir(workspace())
        .args(args)
        .output()
        .expect("launch Cargo")
}
