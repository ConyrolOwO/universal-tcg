use serde_json::Value;
use std::{env, error::Error, fs, path::PathBuf};
use tcg_core::{
    deck_validator::{DeckValidator, DeckViolation, LegalityPolicy},
    random::ScriptedRng,
};
use tcg_pack::{DeckEntry, DeckSpec, LegalityStatus, PackView, read_pack};
use tcg_riftbound::{
    deck::{validate_constructed, validate_constructed_with_policy},
    setup::{Opening, OpeningError, PreparedOpening},
};

fn replace(deck: &mut DeckSpec, section: &str, count: u8, card_id: &str) {
    let lines = deck.sections.get_mut(section).unwrap();
    let mut remaining = count;
    for line in lines.iter_mut() {
        let delta = line.count.min(remaining);
        line.count -= delta;
        remaining -= delta;
        if remaining == 0 {
            break;
        }
    }
    assert_eq!(remaining, 0);
    lines.retain(|entry| entry.count > 0);
    lines.push(DeckEntry {
        card_id: card_id.into(),
        count,
        preferred_printing_id: None,
    });
}

fn check_banlist_waiver(pack: &PackView<'_>, ornn: &DeckSpec) {
    let policy = LegalityPolicy::AllowBanned;
    let mut waived = ornn.clone();
    let banned = "riftbound:zhonya-s-hourglass";
    replace(&mut waived, "main", 3, banned);
    let decks = [ornn, &waived];
    assert!(matches!(
        PreparedOpening::new(pack, decks),
        Err(OpeningError::IllegalDeck { .. })
    ));
    assert!(matches!(
        Opening::new(pack, decks, None, ScriptedRng::new(&[])),
        Err(OpeningError::IllegalDeck { .. })
    ));
    PreparedOpening::new_with_policy(pack, decks, policy).unwrap();
    let validate = |deck: &DeckSpec| validate_constructed_with_policy(pack, deck, policy);
    validate(&waived).unwrap();

    // The chosen champion consumes one of the forty slots in V136.
    let mut short = waived.clone();
    let main = short.sections.get_mut("main").unwrap();
    main.last_mut().unwrap().count -= 1;
    assert!(matches!(
        validate(&short).unwrap_err().as_slice(),
        [DeckViolation::SectionCount { section, count: 38, min: 39, .. }] if section == "main"
    ));
    let mut missing = waived.clone();
    missing.sections.remove("legend");
    assert!(matches!(
        validate(&missing).unwrap_err().as_slice(),
        [DeckViolation::SectionCount { section, count: 0, .. }] if section == "legend"
    ));
    let mut excess = waived.clone();
    replace(&mut excess, "sideboard", 1, banned);
    assert!(matches!(
        validate(&excess).unwrap_err().as_slice(),
        [DeckViolation::CopyLimitExceeded {
            count: 4,
            limit: 3,
            ..
        }]
    ));
    for (section, card, expected) in [
        ("runes", "riftbound:fury-rune", "domains"),
        ("chosen_champion", "riftbound:irelia-fervent", "champion"),
        ("main", "riftbound:lilting-lullaby", "signature_identity"),
    ] {
        let mut invalid = waived.clone();
        replace(&mut invalid, section, 1, card);
        assert!(matches!(
            validate(&invalid).unwrap_err().as_slice(),
            [DeckViolation::ConstraintViolation { code, .. }] if code == expected
        ));
    }
}

#[test]
#[ignore = "requires the actual frozen Standard candidate at TCG_RIFTBOUND_PACK"]
fn frozen_tournament_constructed_rules() -> Result<(), Box<dyn Error>> {
    let pack_path = env::var_os("TCG_RIFTBOUND_PACK").expect("set TCG_RIFTBOUND_PACK");
    let pack_bytes = fs::read(pack_path)?;
    let deck_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../tcg_database/games/riftbound/decks/tournament");
    let pack = read_pack(&pack_bytes)?;
    let mut decks = Vec::new();
    for entry in fs::read_dir(deck_dir)? {
        let path = entry?.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let raw: Value = serde_json::from_slice(&fs::read(path)?)?;
        let deck: DeckSpec = serde_json::from_value(raw["deck"].clone())?;
        decks.push((raw["deck_id"].as_str().unwrap().to_owned(), deck));
    }
    decks.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(decks.len(), 36);
    let mut failed = false;
    for (id, deck) in &decks {
        match validate_constructed(&pack, deck) {
            Ok(resolved) => {
                assert_eq!(resolved.sections["chosen_champion"][0].count, 1);
                assert_eq!(
                    resolved.sections["main"]
                        .iter()
                        .map(|e| e.count)
                        .sum::<u16>(),
                    39
                );
                assert_eq!(
                    resolved.sections["runes"]
                        .iter()
                        .map(|e| e.count)
                        .sum::<u16>(),
                    12
                );
                assert_eq!(
                    resolved.sections["battlefields"]
                        .iter()
                        .map(|e| e.count)
                        .sum::<u16>(),
                    3
                );
            }
            Err(violations) => {
                eprintln!("{id}: {violations:?}");
                failed = true;
            }
        }
    }
    assert!(!failed);
    let (_, ornn) = decks.iter().find(|(id, _)| id == "budapest-ornn").unwrap();
    check_banlist_waiver(&pack, ornn);
    assert!(matches!(
        DeckValidator::new(&pack)
            .unwrap()
            .validate(ornn)
            .unwrap_err()
            .as_slice(),
        [DeckViolation::UnsupportedConstraint(_)]
    ));
    let chosen = ornn.sections["chosen_champion"][0].card_id.as_str();
    let mut invalid = ornn.clone();
    replace(&mut invalid, "sideboard", 3, chosen);
    assert!(validate_constructed(&pack, &invalid).unwrap_err().iter().any(|error| matches!(error,
        DeckViolation::CopyLimitExceeded { count, limit: 3, card_ids, .. } if *count >= 4 && card_ids.iter().any(|card| card == chosen))));
    let mut invalid = ornn.clone();
    replace(&mut invalid, "runes", 1, "riftbound:fury-rune");
    assert!(
        validate_constructed(&pack, &invalid)
            .unwrap_err()
            .iter()
            .any(|error| matches!(error,
        DeckViolation::ConstraintViolation { code, .. } if code == "domains"))
    );
    let mut invalid = ornn.clone();
    replace(
        &mut invalid,
        "chosen_champion",
        1,
        "riftbound:irelia-fervent",
    );
    assert!(
        validate_constructed(&pack, &invalid)
            .unwrap_err()
            .iter()
            .any(|error| matches!(error,
        DeckViolation::ConstraintViolation { code, .. } if code == "champion"))
    );
    let mut invalid = ornn.clone();
    let field = &ornn.sections["battlefields"][2].card_id;
    replace(&mut invalid, "battlefields", 1, field);
    assert!(validate_constructed(&pack, &invalid).is_err());
    let mut invalid = ornn.clone();
    let banned = pack
        .body
        .cards
        .iter()
        .zip(pack.body.legality.cards.iter())
        .find(|(_, rules)| matches!(rules.status, tcg_pack::ArchivedLegalityStatus::Banned))
        .unwrap()
        .0;
    let banned = pack.body.strings[banned.card_id.to_native() as usize].as_str();
    replace(&mut invalid, "main", 1, banned);
    assert!(
        validate_constructed(&pack, &invalid)
            .unwrap_err()
            .iter()
            .any(|error| matches!(
                error,
                DeckViolation::CardNotLegal {
                    status: LegalityStatus::Banned,
                    ..
                }
            ))
    );
    let mut valid = ornn.clone();
    let extra = DeckEntry {
        card_id: "riftbound:blade-dancer".into(),
        count: 1,
        preferred_printing_id: None,
    };
    valid
        .sections
        .insert("extra_legends".into(), vec![extra.clone()]);
    assert!(
        validate_constructed(&pack, &valid)
            .unwrap_err()
            .iter()
            .any(|error| matches!(error,
        DeckViolation::ConstraintViolation { code, .. } if code == "extra_legend"))
    );
    let mut main_neeko = valid.clone();
    replace(&mut main_neeko, "main", 1, "riftbound:neeko-blending-in");
    validate_constructed(&pack, &main_neeko).unwrap();
    replace(&mut valid, "sideboard", 1, "riftbound:neeko-blending-in");
    validate_constructed(&pack, &valid).unwrap();
    valid.sections.get_mut("extra_legends").unwrap()[0].card_id =
        ornn.sections["legend"][0].card_id.clone();
    assert!(validate_constructed(&pack, &valid).is_err());
    let mut valid = ornn.clone();
    valid.sections.get_mut("runes").unwrap().clear();
    valid.sections.get_mut("runes").unwrap().push(DeckEntry {
        card_id: "riftbound:calm-rune".into(),
        count: 12,
        preferred_printing_id: None,
    });
    validate_constructed(&pack, &valid).unwrap();
    println!(
        "36 frozen tournament DeckSpecs accepted; constructed negative mutations and Neeko main/side allowances passed"
    );
    Ok(())
}
