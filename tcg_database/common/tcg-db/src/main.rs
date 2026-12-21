use std::{env, fs, path::Path, process::ExitCode, time::Instant};

#[cfg(windows)]
use tcg_db::mapped_pack::MappedPack;
#[cfg(not(windows))]
use tcg_pack::game_pack::{PackBytes, read_header, read_pack};

use tcg_db::{
    catalog::create_catalog,
    embeddings::migrate_embeddings,
    ir::{
        card_behavior_schema, parse_card_behavior,
        validation::{parse_schema_dict, validate_card_ir},
    },
    migration::migrate_catalog,
    pack_compiler::{build_pack, source_paths, write_pack},
    reference_decks::build_reference_decks,
    releases::publish_release,
    rule_blobs::migrate_rule_blobs,
    snapshots::build_snapshots,
    synergy::export::{export_synergy_from_files, write_synergy_outputs},
    v136::{
        EditorialAuditInputs, MigrationInputs, YamlAuditInputs, audit_v136_editorial,
        audit_v136_yaml, describe_v136_yaml_cards, export_v136_yaml_ledger, migrate_v136,
    },
};

const USAGE: &str = "用法:
  tcg-db init-catalog <catalog.sqlite3>
  tcg-db migrate-rule-blobs <legacy.sqlite3> <rule_blobs>
  tcg-db migrate-embeddings <legacy.sqlite3> <embeddings>
  tcg-db migrate-catalog <legacy.sqlite3> <new-catalog.sqlite3>
  tcg-db build-snapshots <catalog.sqlite3> <new-catalog.sqlite3> <rule_blobs> <manifest.json>...
  tcg-db build-reference-decks <catalog.sqlite3> <new-catalog.sqlite3> <deck.json|directory>...
  tcg-db export-ir-schema <schema.json>
  tcg-db validate-ir <schema-dict.yaml> <card.yaml|directory>...
  tcg-db build-pack <catalog.sqlite3> <snapshot-id> <schema-dict.yaml> <output.tcgpak> [card.yaml|directory]...
  tcg-db inspect-pack <frozen.tcgpak>
  tcg-db publish-release <catalog.sqlite3> <snapshot-id> <schema-dict.yaml> <pack-directory> <compiler-git-commit> <ruleset-git-commit> [card.yaml|directory]...
  tcg-db audit-v136-yaml <legacy.sqlite3> <legacy-release-id> <catalog.sqlite3> <snapshot-id> <schema-dict.yaml> <cards-directory> <historical-coverage.json> <attested-coverage-sha256> <attested-pack-sha256>
  tcg-db audit-v136-yaml --reviewed <legacy.sqlite3> <legacy-release-id> <catalog.sqlite3> <snapshot-id> <schema-dict.yaml> <cards-directory> <reviewed-manifest.yaml> <reviewed-manifest-sha256> <witness-root> [<historical-ledger.json> <attested-ledger-sha256>] [--dialect-capabilities <native-capabilities.yaml> <attested-capabilities-sha256>]
  tcg-db export-v136-yaml-ledger <legacy.sqlite3> <legacy-release-id> <catalog.sqlite3> <snapshot-id> <schema-dict.yaml> <cards-directory> <historical-coverage.json> <attested-coverage-sha256> <attested-pack-sha256>
  tcg-db describe-v136-yaml <catalog.sqlite3> <snapshot-id> <schema-dict.yaml> <cards-directory> <card-id>...
  tcg-db audit-v136-editorial <legacy.sqlite3> <legacy-release-id> <catalog.sqlite3> <snapshot-id> <schema-dict.yaml> <cards-directory> <reviewed-manifest.yaml> <reviewed-manifest-sha256> <witness-root> [<historical-ledger.json> <attested-ledger-sha256>] [--dialect-capabilities <native-capabilities.yaml> <attested-capabilities-sha256>]
  tcg-db migrate-v136 <legacy.sqlite3> <legacy-release-id> <legacy-project> <catalog.sqlite3> <snapshot-id> <schema-dict.yaml> <output-directory>
  tcg-db export-synergy <frozen.tcgpak> <schema-dict.yaml> <intent-events.yaml> <dialect-op-signatures.yaml> <cards-directory> <output.synergy.bin> [<summary.json>] [<signatures.json>]";

fn main() -> ExitCode {
    let mut args: Vec<_> = env::args_os().skip(1).collect();
    if matches!(args.as_slice(), [command, mode, ..] if command == "audit-v136-yaml" && mode == "--reviewed")
    {
        args[0] = "audit-v136-editorial".into();
        args.remove(1);
    }
    match args.as_slice() {
        [command, path] if command == "export-ir-schema" => {
            let result = (|| -> Result<(), Box<dyn std::error::Error>> {
                let mut bytes = serde_json::to_vec_pretty(&card_behavior_schema())?;
                bytes.push(b'\n');
                fs::write(path, bytes)?;
                Ok(())
            })();
            match result {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    eprintln!("{error}");
                    ExitCode::FAILURE
                }
            }
        }
        [command, dictionary, cards @ ..] if command == "validate-ir" && !cards.is_empty() => {
            let result = (|| -> Result<usize, Box<dyn std::error::Error>> {
                let mut dict = parse_schema_dict(&fs::read_to_string(dictionary)?)?;
                let inputs: Vec<_> = cards.iter().map(Path::new).collect();
                let paths = source_paths(&inputs)?;
                if paths.is_empty() {
                    return Err("no YAML sources found".into());
                }
                let mut sources = Vec::with_capacity(paths.len());
                for path in paths {
                    let ir = parse_card_behavior(&fs::read_to_string(&path)?)
                        .map_err(|error| format!("{}: {error}", path.display()))?;
                    sources.push((path, ir));
                }
                // In directory mode a catalog-free dictionary resolves references
                // against the complete input set, never against arbitrary names.
                if dict.cards.is_empty() && inputs.iter().any(|path| path.is_dir()) {
                    dict.cards
                        .extend(sources.iter().map(|(_, ir)| ir.card.clone()));
                }
                for (path, ir) in &sources {
                    validate_card_ir(&dict, ir)
                        .map_err(|error| format!("{}: {error}", path.display()))?;
                }
                Ok(sources.len())
            })();
            match result {
                Ok(count) => {
                    println!("已通过 {count} 份牌效的静态语义校验");
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("{error}");
                    ExitCode::FAILURE
                }
            }
        }
        [command, catalog, snapshot, dictionary, output, inputs @ ..]
            if command == "build-pack" =>
        {
            cli_result((|| {
                let inputs: Vec<_> = inputs.iter().map(Path::new).collect();
                let compiled = build_pack(
                    Path::new(catalog),
                    snapshot.to_str().ok_or("snapshot ID must be UTF-8")?,
                    Path::new(dictionary),
                    &inputs,
                )?;
                write_pack(Path::new(output), &compiled.bytes)?;
                println!(
                    "{} · {} 张卡 · {} 个槽位 · {} 字节 · SHA-256 {}",
                    compiled.identity.snapshot_id,
                    compiled.card_count,
                    compiled.slots.len(),
                    compiled.bytes.len(),
                    compiled.sha256,
                );
                Ok(())
            })())
        }
        [command, path] if command == "inspect-pack" => cli_result(inspect_pack(Path::new(path))),
        [
            command,
            pack_path,
            schema_dict,
            intent_events,
            dialect_ops,
            cards_dir,
            output_sidecar,
            optional @ ..,
        ] if command == "export-synergy" && optional.len() <= 2 => cli_result((|| {
            let started = Instant::now();
            let bundle = export_synergy_from_files(
                Path::new(pack_path),
                Path::new(schema_dict),
                Path::new(intent_events),
                Path::new(dialect_ops),
                Path::new(cards_dir),
            )?;
            let summary_path = optional.first().map(Path::new);
            let signatures_path = optional.get(1).map(Path::new);
            write_synergy_outputs(
                &bundle,
                Path::new(output_sidecar),
                summary_path,
                signatures_path,
            )?;
            println!(
                "{} · {} 张卡（卡池可打出 {} 张）· 非零协同单元 {} ({:.2}%) · SPECIFIC 单元 {} · LOOP 边 {} · 逃生舱卡 {} 张 · {} 字节 · SHA-256 {} · {:.1} ms",
                bundle.meta.game_id,
                bundle.meta.card_count,
                bundle.report.summary.playable_pool_cards,
                bundle.report.summary.non_zero_cells,
                bundle.report.summary.overall_non_zero_density * 100.0,
                bundle.report.summary.specific_cells,
                bundle.report.summary.loop_directed_edges,
                bundle.report.summary.escape_hatch_cards,
                bundle.sidecar_bytes.len(),
                bundle.meta.pack_sha256,
                started.elapsed().as_secs_f64() * 1000.0,
            );
            Ok(())
        })()),
        [
            command,
            source,
            release,
            catalog,
            snapshot,
            dictionary,
            cards,
            coverage,
            coverage_sha,
            pack_sha,
        ] if command == "audit-v136-yaml" || command == "export-v136-yaml-ledger" => {
            let result = (|| -> Result<bool, Box<dyn std::error::Error>> {
                let inputs = YamlAuditInputs {
                    legacy_db: Path::new(source),
                    legacy_release: release.to_str().ok_or("release ID must be UTF-8")?,
                    catalog: Path::new(catalog),
                    snapshot: snapshot.to_str().ok_or("snapshot ID must be UTF-8")?,
                    dictionary: Path::new(dictionary),
                    cards: Path::new(cards),
                    coverage: Path::new(coverage),
                    attested_coverage_sha256: coverage_sha
                        .to_str()
                        .ok_or("coverage SHA-256 must be UTF-8")?,
                    attested_pack_sha256: pack_sha.to_str().ok_or("pack SHA-256 must be UTF-8")?,
                };
                if command == "export-v136-yaml-ledger" {
                    println!("{}", export_v136_yaml_ledger(&inputs)?);
                    return Ok(true);
                }
                let report = audit_v136_yaml(&inputs)?;
                println!("{}", serde_json::to_string_pretty(&report)?);
                Ok(report.meets_coverage_gate)
            })();
            match result {
                Ok(true) => ExitCode::SUCCESS,
                Ok(false) => ExitCode::from(3),
                Err(error) => cli_result(Err(error)),
            }
        }
        [command, catalog, snapshot, dictionary, cards, card_ids @ ..]
            if command == "describe-v136-yaml" && !card_ids.is_empty() =>
        {
            cli_result((|| {
                let card_ids = card_ids
                    .iter()
                    .map(|card| card.to_str().ok_or("card ID must be UTF-8"))
                    .collect::<Result<Vec<_>, _>>()?;
                println!(
                    "{}",
                    describe_v136_yaml_cards(
                        Path::new(catalog),
                        snapshot.to_str().ok_or("snapshot ID must be UTF-8")?,
                        Path::new(dictionary),
                        Path::new(cards),
                        &card_ids,
                    )?
                );
                Ok(())
            })())
        }
        [
            command,
            source,
            release,
            catalog,
            snapshot,
            dictionary,
            cards,
            manifest,
            manifest_sha,
            witness_root,
            optional @ ..,
        ] if command == "audit-v136-editorial" => {
            let result = (|| -> Result<bool, Box<dyn std::error::Error>> {
                let separator = optional
                    .iter()
                    .position(|arg| arg == "--dialect-capabilities")
                    .unwrap_or(optional.len());
                let (history, capability) = optional.split_at(separator);
                let historical_ledger = match history {
                    [] => None,
                    [ledger, digest] => Some((
                        Path::new(ledger),
                        digest
                            .to_str()
                            .ok_or("historical ledger SHA-256 must be UTF-8")?,
                    )),
                    _ => return Err("specify a historical ledger with its attested SHA-256".into()),
                };
                let dialect_capabilities = match capability {
                    [] => None,
                    [_, ledger, digest] => Some((
                        Path::new(ledger),
                        digest
                            .to_str()
                            .ok_or("native capability SHA-256 must be UTF-8")?,
                    )),
                    _ => {
                        return Err(
                            "specify a native capability ledger with its attested SHA-256".into(),
                        );
                    }
                };
                let report = audit_v136_editorial(&EditorialAuditInputs {
                    legacy_db: Path::new(source),
                    legacy_release: release.to_str().ok_or("release ID must be UTF-8")?,
                    catalog: Path::new(catalog),
                    snapshot: snapshot.to_str().ok_or("snapshot ID must be UTF-8")?,
                    dictionary: Path::new(dictionary),
                    cards: Path::new(cards),
                    manifest: Path::new(manifest),
                    reviewed_manifest_sha256: manifest_sha
                        .to_str()
                        .ok_or("reviewed manifest SHA-256 must be UTF-8")?,
                    witness_root: Path::new(witness_root),
                    historical_ledger,
                    dialect_capabilities,
                })?;
                println!("{}", serde_json::to_string_pretty(&report)?);
                Ok(report.meets_coverage_gate)
            })();
            match result {
                Ok(true) => ExitCode::SUCCESS,
                Ok(false) => ExitCode::from(3),
                Err(error) => cli_result(Err(error)),
            }
        }
        [
            command,
            source,
            release,
            project,
            catalog,
            snapshot,
            dictionary,
            output,
        ] if command == "migrate-v136" => {
            let result = (|| -> Result<bool, Box<dyn std::error::Error>> {
                let migration = MigrationInputs {
                    legacy_db: Path::new(source),
                    legacy_release: release.to_str().ok_or("release ID must be UTF-8")?,
                    legacy_project: Path::new(project),
                    catalog: Path::new(catalog),
                    snapshot: snapshot.to_str().ok_or("snapshot ID must be UTF-8")?,
                    dictionary: Path::new(dictionary),
                    output: Path::new(output),
                };
                let report = migrate_v136(&migration)?;
                println!(
                    "V136 · {} / {} 张卡可生成 YAML（{} 张含牌效，{} 张基础规则卡） · {} / {} 个槽位通过模板转译 · {} 个已使用方言算子",
                    report.exported_cards,
                    report.cards,
                    report.exported_executable_cards,
                    report.exported_base_only_cards,
                    report.lowered_slots,
                    report.slots,
                    report.exported_dialect_ops,
                );
                println!("报告 {}", migration.output.join("coverage.json").display());
                Ok(report.meets_coverage_gate)
            })();
            match result {
                Ok(true) => ExitCode::SUCCESS,
                Ok(false) => ExitCode::from(3),
                Err(error) => cli_result(Err(error)),
            }
        }
        [
            command,
            catalog,
            snapshot,
            dictionary,
            pack_dir,
            compiler,
            ruleset,
            inputs @ ..,
        ] if command == "publish-release" => cli_result((|| {
            let inputs: Vec<_> = inputs.iter().map(Path::new).collect();
            let release = publish_release(
                Path::new(catalog),
                snapshot.to_str().ok_or("snapshot ID must be UTF-8")?,
                Path::new(dictionary),
                Path::new(pack_dir),
                compiler
                    .to_str()
                    .ok_or("compiler Git commit must be UTF-8")?,
                ruleset.to_str().ok_or("ruleset Git commit must be UTF-8")?,
                &inputs,
            )?;
            println!(
                "发行 {} · {} · {} 个槽位 · 新增 {} 个内容对象\n运行包 SHA-256 {} · {}",
                release.release_id,
                if release.inserted_release {
                    "已发布"
                } else {
                    "已复用"
                },
                release.slot_count,
                release.new_blobs,
                release.pack_sha256,
                release.pack_path.display(),
            );
            Ok(())
        })()),
        [flag] if flag == "--help" || flag == "-h" => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        [command, path] if command == "init-catalog" => match create_catalog(Path::new(path)) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("{error}");
                ExitCode::FAILURE
            }
        },
        [command, source, destination] if command == "migrate-rule-blobs" => {
            match migrate_rule_blobs(Path::new(source), Path::new(destination)) {
                Ok(stats) => {
                    println!(
                        "已校验 {} 份规则原件，共 {} 字节（新建 {} 份，复用 {} 份）",
                        stats.documents, stats.bytes, stats.written, stats.reused
                    );
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("{error}");
                    ExitCode::FAILURE
                }
            }
        }
        [command, source, destination] if command == "migrate-embeddings" => {
            match migrate_embeddings(Path::new(source), Path::new(destination)) {
                Ok(stats) => {
                    println!(
                        "已迁出 {} 条源向量，{} 个矩阵的有效行共 {} 条，缺失 {} 条",
                        stats.source_vectors,
                        stats.scopes,
                        stats.aligned_vectors,
                        stats.missing_vectors
                    );
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("{error}");
                    ExitCode::FAILURE
                }
            }
        }
        [command, source, destination] if command == "migrate-catalog" => {
            match migrate_catalog(Path::new(source), Path::new(destination)) {
                Ok(stats) => {
                    println!(
                        "{} 张玩法卡，{} 个逻辑面，{} 个印刷版，{} 个印刷面，{} 条图源",
                        stats.cards,
                        stats.logical_faces,
                        stats.printings,
                        stats.printing_faces,
                        stats.printing_images,
                    );
                    println!(
                        "{} 条规则条目修订，{} 条源卡牌修订，{} 条玩法修订，{} 条编审修订",
                        stats.rule_entries,
                        stats.legacy_revisions,
                        stats.gameplay_revisions,
                        stats.editorial_revisions
                    );
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("{error}");
                    ExitCode::FAILURE
                }
            }
        }
        [command, source, destination, rule_blobs, manifests @ ..]
            if command == "build-snapshots" =>
        {
            let manifests: Vec<_> = manifests.iter().map(Path::new).collect();
            match build_snapshots(
                Path::new(source),
                Path::new(destination),
                Path::new(rule_blobs),
                &manifests,
            ) {
                Ok(reports) => {
                    for report in reports {
                        println!(
                            "{} {} · {} 张卡 · {} 项规则来源 · {:?}",
                            report.game_id,
                            report.snapshot_id,
                            report.cards,
                            report.source_editions,
                            report.counts
                        );
                    }
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("{error}");
                    ExitCode::FAILURE
                }
            }
        }
        [command, source, destination, inputs @ ..] if command == "build-reference-decks" => {
            let inputs: Vec<_> = inputs.iter().map(Path::new).collect();
            match build_reference_decks(Path::new(source), Path::new(destination), &inputs) {
                Ok(report) => {
                    println!(
                        "{} 套参考卡组 · {} 条卡组条目 · {:?}",
                        report.decks, report.entries, report.by_origin
                    );
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("{error}");
                    ExitCode::FAILURE
                }
            }
        }
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn cli_result(result: Result<(), Box<dyn std::error::Error>>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn inspect_pack(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();
    #[cfg(windows)]
    let mapped = MappedPack::open(path)?;
    #[cfg(windows)]
    let (method, header_duration, view) = ("mmap", start.elapsed(), mapped.view()?);
    #[cfg(not(windows))]
    let bytes = {
        let source = fs::read(path)?;
        let mut bytes = PackBytes::with_capacity(source.len());
        bytes.extend_from_slice(&source);
        bytes
    };
    #[cfg(not(windows))]
    let (method, header_duration, view) = {
        read_header(&bytes)?;
        ("read", start.elapsed(), read_pack(&bytes)?)
    };
    let total_duration = start.elapsed();
    println!(
        "{} 张卡 · {} 个槽位 · {method}+header {:.3} ms · {method}+full validation {:.3} ms",
        view.body.cards.len(),
        view.body.bytecode.slots.len(),
        header_duration.as_secs_f64() * 1000.0,
        total_duration.as_secs_f64() * 1000.0,
    );
    Ok(())
}
