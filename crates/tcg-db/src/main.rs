use std::{env, fs, path::Path, process::ExitCode, time::Instant};

use tcg_db::{
    catalog::create_catalog,
    embeddings::migrate_embeddings,
    ir::{
        card_behavior_schema, parse_card_behavior,
        validation::{parse_schema_dict, validate_card_ir},
    },
    mapped_pack::MappedPack,
    migration::migrate_catalog,
    pack_compiler::{build_pack, write_pack},
    reference_decks::build_reference_decks,
    rule_blobs::migrate_rule_blobs,
    snapshots::build_snapshots,
};

const USAGE: &str = "用法:
  tcg-db init-catalog <catalog.sqlite3>
  tcg-db migrate-rule-blobs <legacy.sqlite3> <rule_blobs>
  tcg-db migrate-embeddings <legacy.sqlite3> <embeddings>
  tcg-db migrate-catalog <legacy.sqlite3> <new-catalog.sqlite3>
  tcg-db build-snapshots <catalog.sqlite3> <new-catalog.sqlite3> <rule_blobs> <manifest.json>...
  tcg-db build-reference-decks <catalog.sqlite3> <new-catalog.sqlite3> <deck.json|directory>...
  tcg-db export-ir-schema <schema.json>
  tcg-db validate-ir <schema-dict.yaml> <card.yaml>...
  tcg-db build-pack <catalog.sqlite3> <snapshot-id> <schema-dict.yaml> <output.tcgpak> [card.yaml|directory]...
  tcg-db inspect-pack <frozen.tcgpak>";

fn main() -> ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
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
            let result = (|| -> Result<(), Box<dyn std::error::Error>> {
                let dict = parse_schema_dict(&fs::read_to_string(dictionary)?)?;
                for card in cards {
                    let path = Path::new(card);
                    let result = (|| -> Result<(), Box<dyn std::error::Error>> {
                        let ir = parse_card_behavior(&fs::read_to_string(path)?)?;
                        validate_card_ir(&dict, &ir)?;
                        Ok(())
                    })();
                    result.map_err(|error| format!("{}: {error}", path.display()))?;
                }
                Ok(())
            })();
            match result {
                Ok(()) => {
                    println!("已通过 {} 份牌效的静态语义校验", cards.len());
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
    #[cfg(not(windows))]
    // `inspect-pack` accepts a frozen artifact published by `build-pack` or
    // `publish-release`, which write a new inode and never mutate one in place.
    let mapped = unsafe { MappedPack::open_stable(path)? };
    let header_duration = start.elapsed();
    let view = mapped.view()?;
    let total_duration = start.elapsed();
    println!(
        "{} 张卡 · {} 个槽位 · mmap+header {:.3} ms · mmap+full validation {:.3} ms",
        view.body.cards.len(),
        view.body.bytecode.slots.len(),
        header_duration.as_secs_f64() * 1000.0,
        total_duration.as_secs_f64() * 1000.0,
    );
    Ok(())
}
