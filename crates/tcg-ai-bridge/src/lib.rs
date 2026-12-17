//! High-throughput Rust AI acceleration bridge for `omni-tcg`.

pub mod analysis;
pub mod common;
pub mod mcts;
pub mod riftbound;
pub mod synergy;
pub mod tactical_bot;
pub mod v4;

#[cfg(feature = "python")]
mod py_bindings;

#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg(feature = "python")]
#[pymodule]
fn _tcg_ai_bridge(m: &Bound<'_, PyModule>) -> PyResult<()> {
    py_bindings::register_module(m)
}

#[cfg(test)]
mod raw_trace_tests;

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

    use tcg_core::{
        CardDefId, EntityId, EntityState, IncarnationChange, Location, SeatId, WorldState, ZoneId,
        choice::ChoiceSchema,
        observation::{ActionSpec, Ballot},
        random::{Xoshiro256PlusPlus, shuffle},
    };
    use tcg_riftbound::{
        ballots::{PriorityActionKind, REVEALED_UNIT},
        duel::{Duel, RiftboundSession},
        setup::{DuelEntry, OpeningProgress, PreparedOpening, SeatZone},
    };

    use crate::{
        common::{
            folding::FoldingConfig,
            schema::{
                BridgeAction, CARD_ID_OFFSET, DECK_TRACKER_FEAT_DIM, ENTITY_FEAT_DIM,
                HIDDEN_BACK_CARD_ID, HISTORY_FEAT_DIM, MAX_ENTITIES, OPP_BELIEF_SLOTS, PAD_CARD_ID,
                PublicObsFrame,
            },
        },
        riftbound::{
            adapter::{PublicMatchContext, RiftboundEnvPoolCore, RiftboundEnvSlot, encode_public},
            pack_store::{LoadedDeck, LoadedPack, load_pack_and_decks},
        },
        tactical_bot::PersonaSuite,
    };

    pub(crate) fn real_pack_and_decks() -> Option<(PathBuf, PathBuf)> {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let rel_pack = "packs/stage4-validation/riftbound_2026-11-29_standard_v136_tournament-validation.tcgpak";
        let pack = std::env::var("TCG_PACK_PATH")
            .ok()
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var("TCG_DATA_DIR")
                    .ok()
                    .map(|dir| PathBuf::from(dir).join(rel_pack))
            })
            .or_else(|| {
                let in_repo = manifest_dir.join("../../assets").join(rel_pack);
                in_repo.exists().then_some(in_repo)
            })
            .unwrap_or_else(|| manifest_dir.join("../../../tcg_database_v2").join(rel_pack));
        let decks = manifest_dir.join("../../decks/reference/tournament");
        (pack.exists() && decks.exists()).then_some((pack, decks))
    }

    #[test]
    fn stage1_personas_yaml_round_trip() {
        let yaml = r#"
personas:
  - name: tempo_aggro
    unit_weight: 1.45
    move_weight: 1.55
    use_clone_lookahead: false
  - name: balanced_lookahead
    use_clone_lookahead: true
    lookahead_weight: 1.2
    mulligan_max_cost: 3
"#;
        let suite = PersonaSuite::from_yaml(yaml).expect("valid personas YAML");
        assert_eq!(suite.personas.len(), 2);
        assert_eq!(suite.personas[0].name, "tempo_aggro");
        assert!(suite.personas[1].use_clone_lookahead);
    }

    #[test]
    fn all_tournament_deck_counts_match_main_and_chosen_champion_without_truncation() {
        let Some((pack_path, decks_dir)) = real_pack_and_decks() else {
            return;
        };
        let (pack, decks) = load_pack_and_decks(&pack_path, &decks_dir).unwrap();
        assert_eq!(decks.len(), 36);
        let mut max_main_types = 0;
        let mut max_tracker_types = 0;
        for deck in decks {
            let mut expected = BTreeMap::new();
            for entry in &deck.spec.sections["main"] {
                let definition = pack.id_to_def[&entry.card_id];
                *expected.entry(definition).or_insert(0) += u16::from(entry.count);
                assert!(
                    pack.quick_meta(definition).has_printed_cost,
                    "{}",
                    entry.card_id
                );
            }
            assert_eq!(expected.values().sum::<u16>(), 39, "{}", deck.deck_id);
            max_main_types = max_main_types.max(expected.len());
            for entry in &deck.spec.sections["chosen_champion"] {
                *expected.entry(pack.id_to_def[&entry.card_id]).or_insert(0) +=
                    u16::from(entry.count);
            }
            assert_eq!(expected.values().sum::<u16>(), 40, "{}", deck.deck_id);
            assert_eq!(deck.main_counts, expected, "{}", deck.deck_id);
            max_tracker_types = max_tracker_types.max(expected.len());
        }
        assert_eq!(max_main_types, 22);
        assert_eq!(max_tracker_types, 22);
        assert!(max_tracker_types <= OPP_BELIEF_SLOTS);
        let calm = pack.quick_meta(pack.id_to_def["riftbound:calm-rune"]);
        assert!(calm.is_rune);
        assert_eq!(calm.rune_domain_mask, 1 << 1);
        let guardian_angel = pack.quick_meta(pack.id_to_def["riftbound:guardian-angel"]);
        assert!(guardian_angel.is_gear && guardian_angel.has_printed_cost);
        assert_eq!(guardian_angel.rune_domain_mask, 0);
    }

    fn tracker_opening(
        pack: &LoadedPack,
        decks: [&LoadedDeck; 2],
    ) -> DuelEntry<Xoshiro256PlusPlus> {
        let prepared = PreparedOpening::new(&pack.view, [&decks[0].spec, &decks[1].spec]).unwrap();
        let mut opening = prepared
            .start(
                Some(SeatId::new(0).unwrap()),
                Xoshiro256PlusPlus::from_seed(42),
            )
            .unwrap();
        for _ in 0..2 {
            let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
                panic!("prepared opening should request two mulligans");
            };
            opening.submit_mulligan(actor, request_id, &[]).unwrap();
        }
        opening.into_beginning().unwrap()
    }

    fn tracker_frame(
        pack: &LoadedPack,
        decks: [&LoadedDeck; 2],
        entry: DuelEntry<Xoshiro256PlusPlus>,
        viewer: SeatId,
    ) -> PublicObsFrame {
        let starting_seat = Some(entry.first);
        let mut duel =
            Duel::from_prepared(&pack.view, entry, Arc::clone(&pack.default_rules)).unwrap();
        duel.project(None).unwrap();
        let mut frame = PublicObsFrame::default();
        let alignment = encode_public(
            &RiftboundSession::new(duel),
            pack,
            viewer,
            None,
            PublicMatchContext {
                starting_seat,
                decks,
            },
            &[],
            &mut frame,
        );
        for (index, definition) in alignment.into_iter().enumerate() {
            let slot = OPP_BELIEF_SLOTS + index;
            assert_eq!(frame.deck_tracker_mask[slot], definition.is_some());
            if let Some(definition) = definition {
                assert_eq!(
                    frame.deck_tracker_card_id[slot],
                    CARD_ID_OFFSET + definition.0 as u16
                );
            }
        }
        frame
    }

    fn tracker_slot_counts(frame: &PublicObsFrame, side: usize) -> BTreeMap<CardDefId, u16> {
        (side * OPP_BELIEF_SLOTS..(side + 1) * OPP_BELIEF_SLOTS)
            .filter(|&slot| frame.deck_tracker_mask[slot])
            .map(|slot| {
                (
                    CardDefId(u32::from(frame.deck_tracker_card_id[slot] - CARD_ID_OFFSET)),
                    (frame.deck_tracker_feat[slot * DECK_TRACKER_FEAT_DIM + 1] * 4.0) as u16,
                )
            })
            .collect()
    }

    #[test]
    fn real_opening_tracker_spends_slots_only_on_unknown_main_and_champion_copies() {
        let Some((pack_path, decks_dir)) = real_pack_and_decks() else {
            return;
        };
        let (pack, decks) = load_pack_and_decks(&pack_path, &decks_dir).unwrap();
        let deck = |name| decks.iter().find(|deck| deck.deck_id == name).unwrap();
        let decks = [deck("manila-07"), deck("budapest-09")];
        let viewer = SeatId::new(0).unwrap();
        let entry = tracker_opening(pack, decks);
        let mut expected_own = decks[0].main_counts.clone();
        for role in [SeatZone::Hand, SeatZone::Champion] {
            for &card in entry
                .world
                .members(entry.zones.owned(viewer, role).unwrap())
                .unwrap()
            {
                let def = entry.world.entity(card).unwrap().definition;
                *expected_own.get_mut(&def).unwrap() -= 1;
            }
        }
        expected_own.retain(|_, copies| *copies > 0);
        let mut expected_opponent = decks[1].main_counts.clone();
        let champion = pack.id_to_def["riftbound:akali-deadly-weapon"];
        assert_eq!(expected_opponent.remove(&champion), Some(1));
        assert_eq!(expected_opponent.len(), 19);
        let frame = tracker_frame(pack, decks, entry, viewer);
        assert_eq!(tracker_slot_counts(&frame, 0), expected_own);
        assert_eq!(tracker_slot_counts(&frame, 1), expected_opponent);
        for id in [
            "riftbound:calm-rune",
            "riftbound:rogue-assassin",
            "riftbound:packed-amphitheater",
        ] {
            assert!(!expected_opponent.contains_key(&pack.id_to_def[id]), "{id}");
        }
    }

    #[test]
    fn chosen_champion_counts_follow_public_visibility_after_changing_zones() {
        let Some((pack_path, decks_dir)) = real_pack_and_decks() else {
            return;
        };
        let (pack, decks) = load_pack_and_decks(&pack_path, &decks_dir).unwrap();
        let deck = |name| decks.iter().find(|deck| deck.deck_id == name).unwrap();
        for (chosen_deck, printed_count) in [("manila-07", 1), ("manila-11", 2)] {
            let decks = [deck(chosen_deck), deck("budapest-09")];
            let owner = SeatId::new(0).unwrap();
            let opponent = SeatId::new(1).unwrap();
            let mut entry = tracker_opening(pack, decks);
            let chosen_def = pack.id_to_def["riftbound:vex-apathetic"];
            assert_eq!(decks[0].main_counts[&chosen_def], printed_count);
            let zone = |role| entry.zones.owned(owner, role).unwrap();
            let chosen = entry.world.members(zone(SeatZone::Champion)).unwrap()[0];
            // Preserve the extra main-deck copy as unknown even if it was dealt to the opening hand.
            for card in entry.world.members(zone(SeatZone::Hand)).unwrap().to_vec() {
                if entry.world.entity(card).unwrap().definition == chosen_def {
                    let destination = zone(SeatZone::Deck);
                    let slot =
                        u16::try_from(entry.world.members(destination).unwrap().len()).unwrap();
                    entry
                        .world
                        .move_entity(
                            card,
                            Location {
                                zone: destination,
                                slot,
                            },
                            IncarnationChange::Advance,
                        )
                        .unwrap();
                }
            }
            for (location, visible_to_owner, visible_to_opponent) in [
                (zone(SeatZone::Champion), true, true),
                (entry.zones.fields[0], true, true),
                (zone(SeatZone::Hand), true, false),
                (zone(SeatZone::Deck), false, false),
            ] {
                if entry.world.locate(chosen).unwrap().zone != location {
                    let slot = u16::try_from(entry.world.members(location).unwrap().len()).unwrap();
                    entry
                        .world
                        .move_entity(
                            chosen,
                            Location {
                                zone: location,
                                slot,
                            },
                            IncarnationChange::Advance,
                        )
                        .unwrap();
                }
                for (viewer, side, visible) in [
                    (owner, 0, visible_to_owner),
                    (opponent, 1, visible_to_opponent),
                ] {
                    let frame = tracker_frame(pack, decks, entry.clone(), viewer);
                    let counts = tracker_slot_counts(&frame, side);
                    assert_eq!(
                        counts.get(&chosen_def).copied().unwrap_or(0),
                        printed_count - u16::from(visible),
                        "{chosen_deck}, location={location:?}, viewer={viewer:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn entity_overflow_preserves_deep_candidate_pins_and_full_deck_tally() {
        let Some((pack_path, decks_dir)) = real_pack_and_decks() else {
            return;
        };
        let (pack, decks) = load_pack_and_decks(&pack_path, &decks_dir).expect("load pack+decks");
        let viewer = SeatId::new(0).unwrap();
        let opponent = SeatId::new(1).unwrap();
        let viewer_deck = decks
            .iter()
            .find(|deck| deck.deck_id == "manila-07")
            .unwrap();
        let opponent_deck = decks
            .iter()
            .find(|deck| deck.deck_id == "budapest-09")
            .unwrap();
        let prepared =
            PreparedOpening::new(&pack.view, [&viewer_deck.spec, &opponent_deck.spec]).unwrap();
        let mut opening = prepared
            .start(Some(viewer), Xoshiro256PlusPlus::from_seed(42))
            .unwrap();
        for _ in 0..2 {
            let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
                panic!("prepared opening should request two mulligans");
            };
            opening.submit_mulligan(actor, request_id, &[]).unwrap();
        }
        let mut entry = opening.into_beginning().unwrap();
        let zones = entry.zones;
        let owned = |seat, role| zones.owned(seat, role).unwrap();
        let target_trash = owned(viewer, SeatZone::Trash);
        let target_banish = owned(opponent, SeatZone::Banish);
        let other_trash = owned(opponent, SeatZone::Trash);
        let other_banish = owned(viewer, SeatZone::Banish);
        let base = owned(viewer, SeatZone::Base);
        let site = zones.fields[0];
        let definition = |name: &str| pack.id_to_def[name];
        let entity_id = |def: CardDefId| CARD_ID_OFFSET + u16::try_from(def.0).unwrap();
        let append = |world: &mut WorldState, seat, def, zone: ZoneId| {
            let slot = u16::try_from(world.members(zone).unwrap().len()).unwrap();
            let entity = world
                .add_entity(
                    EntityState {
                        definition: def,
                        owner: seat,
                        controller: seat,
                        ..EntityState::default()
                    },
                    Location { zone, slot },
                )
                .unwrap();
            world.bind_entity(entity).unwrap()
        };

        let trash_def = definition("riftbound:pyke-returned");
        let banish_def = definition("riftbound:scuttle-crab");
        let trash_pin = append(&mut entry.world, viewer, trash_def, target_trash);
        let banish_pin = append(&mut entry.world, opponent, banish_def, target_banish);
        let field_def = definition("riftbound:watchful-sentry");
        append(&mut entry.world, viewer, field_def, site);

        // Two physical opponent deck copies are public, but both will be too deep to encode.
        let tally_def = definition("riftbound:long-sword");
        assert_eq!(opponent_deck.main_counts[&tally_def], 3);
        let tally_cards: Vec<EntityId> = [SeatZone::Deck, SeatZone::Hand]
            .into_iter()
            .flat_map(|role| entry.world.members(owned(opponent, role)).unwrap())
            .copied()
            .filter(|&entity| entry.world.entity(entity).unwrap().definition == tally_def)
            .collect();
        assert_eq!(tally_cards.len(), 3);
        for (card, zone) in tally_cards
            .iter()
            .copied()
            .zip([other_trash, target_banish])
        {
            let slot = u16::try_from(entry.world.members(zone).unwrap().len()).unwrap();
            entry
                .world
                .move_entity(card, Location { zone, slot }, IncarnationChange::Advance)
                .unwrap();
        }

        let filler_def = definition("riftbound:reflection");
        for (seat, zone) in [
            (viewer, target_trash),
            (viewer, other_banish),
            (opponent, other_trash),
            (opponent, target_banish),
        ] {
            for _ in 0..18 {
                append(&mut entry.world, seat, filler_def, zone);
            }
        }
        for _ in 0..54 {
            append(&mut entry.world, viewer, filler_def, base);
        }

        let mut duel = Duel::from_prepared(
            &pack.view,
            entry,
            std::sync::Arc::clone(&pack.default_rules),
        )
        .unwrap();
        let actions = [
            ActionSpec {
                kind: 0x220,
                subject: Some(trash_pin),
                target: Some(banish_pin),
                ..ActionSpec::default()
            },
            ActionSpec {
                kind: 0x220,
                subject: Some(banish_pin),
                target: Some(trash_pin),
                ..ActionSpec::default()
            },
        ];
        duel.project(Some(Ballot {
            active: viewer,
            schema: ChoiceSchema::Option,
            actions: &actions,
        }))
        .unwrap();
        let projection = duel.observe(viewer).unwrap();
        assert!(projection.cards_in(target_trash).unwrap().len() > 12);
        assert!(projection.cards_in(target_banish).unwrap().len() > 12);
        assert_eq!(projection.candidates().unwrap().len(), 2);
        let session = RiftboundSession::new(duel);
        let mut frame = PublicObsFrame::default();
        encode_public(
            &session,
            pack,
            viewer,
            None,
            PublicMatchContext {
                starting_seat: Some(viewer),
                decks: [viewer_deck, opponent_deck],
            },
            &[],
            &mut frame,
        );

        assert_eq!(
            frame.entity_mask.iter().filter(|&&active| active).count(),
            MAX_ENTITIES
        );
        assert_eq!(frame.choice_meta.candidate_count, 2);
        assert_eq!(&frame.cand_mask[..2], &[true, true]);
        let trash_slot =
            usize::try_from(frame.cand_src_ptr[0]).expect("pin the deep Trash subject");
        let banish_slot =
            usize::try_from(frame.cand_dst_ptr[0]).expect("pin the deep Banish target");
        assert_ne!(trash_slot, banish_slot);
        assert_eq!(frame.cand_src_ptr[1], frame.cand_dst_ptr[0]);
        assert_eq!(frame.cand_dst_ptr[1], frame.cand_src_ptr[0]);
        assert_eq!(
            &frame.cand_card_id[..2],
            &[entity_id(trash_def), entity_id(banish_def)]
        );
        assert_eq!(frame.entity_card_id[trash_slot], entity_id(trash_def));
        assert_eq!(frame.entity_card_id[banish_slot], entity_id(banish_def));
        assert_eq!(
            frame.entity_num_feat[trash_slot * ENTITY_FEAT_DIM + 2 + 5],
            1.0
        );
        assert_eq!(
            frame.entity_num_feat[banish_slot * ENTITY_FEAT_DIM + 2 + 6],
            1.0
        );
        let active_site_unit = frame
            .entity_card_id
            .iter()
            .position(|&card| card == entity_id(field_def))
            .expect("preserve the unpinned battlefield unit");
        assert!(trash_slot < active_site_unit && banish_slot < active_site_unit);

        let mut filler_counts = [[0_usize; 2]; 2];
        for (card, features) in frame
            .entity_card_id
            .iter()
            .zip(frame.entity_num_feat.as_chunks::<ENTITY_FEAT_DIM>().0)
        {
            if *card == entity_id(filler_def) {
                let seat = usize::from(features[0] == 0.0);
                if features[2 + 5] == 1.0 {
                    filler_counts[seat][0] += 1;
                }
                if features[2 + 6] == 1.0 {
                    filler_counts[seat][1] += 1;
                }
            }
        }
        let lowest = *filler_counts.iter().flatten().min().unwrap();
        let highest = *filler_counts.iter().flatten().max().unwrap();
        assert!(lowest > 0 && highest - lowest <= 1, "{filler_counts:?}");

        assert!(!frame.entity_card_id.contains(&entity_id(tally_def)));
        let tracker_slot = (OPP_BELIEF_SLOTS..frame.deck_tracker_mask.len())
            .find(|&slot| {
                frame.deck_tracker_mask[slot]
                    && frame.deck_tracker_card_id[slot] == entity_id(tally_def)
            })
            .expect("one copy of Long Sword remains unknown");
        let remaining_copies = frame.deck_tracker_feat[tracker_slot * DECK_TRACKER_FEAT_DIM + 1];
        assert_eq!(remaining_copies, 0.25, "count both omitted public copies");
    }

    #[test]
    fn public_encoder_is_byte_identical_under_36_hidden_zone_perturbations() {
        let Some((pack_path, decks_dir)) = real_pack_and_decks() else {
            return;
        };
        let (pack, decks) = load_pack_and_decks(&pack_path, &decks_dir).expect("load pack+decks");
        assert_eq!(decks.len(), 36);
        let start_session = |decks: [&LoadedDeck; 2], seed, viewer: SeatId, permute_opp_hidden| {
            let prepared = PreparedOpening::new(&pack.view, [&decks[0].spec, &decks[1].spec])
                .expect("prepare");
            let mut opening = prepared
                .start(None, Xoshiro256PlusPlus::from_seed(seed))
                .expect("start");
            for _ in 0..2 {
                if let OpeningProgress::Mulligan { actor, request_id } = opening.advance() {
                    opening
                        .submit_mulligan(actor, request_id, &[])
                        .expect("mulligan");
                }
            }
            let mut entry = opening.into_beginning().expect("beginning");
            let starting_seat = entry.first;
            if permute_opp_hidden {
                let opponent = SeatId::new(1 - viewer.index()).unwrap();
                let entities: Vec<_> = [SeatZone::Hand, SeatZone::Deck]
                    .into_iter()
                    .flat_map(|role| {
                        entry
                            .world
                            .members(entry.zones.owned(opponent, role).unwrap())
                            .unwrap()
                    })
                    .copied()
                    .collect();
                let original: Vec<_> = entities
                    .iter()
                    .map(|&entity| entry.world.entity(entity).unwrap().definition)
                    .collect();
                let mut permuted = original.clone();
                shuffle(
                    &mut permuted,
                    &mut Xoshiro256PlusPlus::from_seed(seed + 100),
                )
                .unwrap();
                assert_ne!(permuted, original);
                for (entity, definition) in entities.into_iter().zip(permuted) {
                    entry.world.set_definition(entity, definition).unwrap();
                }
            }
            let duel = Duel::from_prepared(
                &pack.view,
                entry,
                std::sync::Arc::clone(&pack.default_rules),
            )
            .expect("duel");
            let mut session = RiftboundSession::new(duel);
            let progress = session.advance().expect("advance");
            let req = match progress {
                tcg_riftbound::duel::SessionProgress::Choice(r) => r,
                tcg_riftbound::duel::SessionProgress::Finished { .. } => {
                    panic!("unexpected finish")
                }
            };
            let mut frame = PublicObsFrame::default();
            encode_public(
                &session,
                pack,
                viewer,
                (req.actor == viewer).then_some(req),
                PublicMatchContext {
                    starting_seat: Some(starting_seat),
                    decks,
                },
                &[],
                &mut frame,
            );
            assert_eq!(frame.global_feat[3], f32::from(viewer == starting_seat));
            (frame.to_audit_bytes(), starting_seat)
        };

        let mut starters = [false; 2];
        for (index, deck) in decks.iter().enumerate() {
            let pair = [deck, &decks[(index + 1) % decks.len()]];
            let seed = (index + 1) as u64;
            for viewer in [SeatId::new(0).unwrap(), SeatId::new(1).unwrap()] {
                let (baseline, starting_seat) = start_session(pair, seed, viewer, false);
                let (perturbed, _) = start_session(pair, seed, viewer, true);
                starters[usize::from(starting_seat.index())] = true;
                assert!(
                    baseline == perturbed,
                    "public bytes differ for deck {}, seed {seed}, viewer {viewer:?}",
                    deck.deck_id,
                );
            }
        }
        assert_eq!(starters, [true, true]);
    }

    #[test]
    fn public_history_redacts_a_real_hide_until_a_separate_reveal() {
        let Some((pack_path, decks_dir)) = real_pack_and_decks() else {
            return;
        };
        let mut pool = RiftboundEnvPoolCore::new(
            &pack_path,
            &decks_dir,
            1,
            false,
            FoldingConfig {
                fold_equivalent_runes: false,
                ..FoldingConfig::default()
            },
        )
        .expect("pool init");
        let deck_ids = pool.deck_ids();
        let deck = |id| deck_ids.iter().position(|name| name == id).unwrap();
        let personas = include_str!("../../../ai/configs/stage1_personas.yaml");
        let persona = pool
            .load_personas_yaml(personas)
            .unwrap()
            .iter()
            .position(|name| name == "ability_hidden")
            .unwrap();
        pool.reset_slots(&[(
            0,
            deck("manila-07"),
            deck("budapest-09"),
            20261210,
            persona,
            persona,
        )])
        .unwrap();

        let pyke_index = pool
            .card_ids()
            .iter()
            .position(|id| id == "riftbound:pyke-returned")
            .unwrap();
        let pyke_def = CardDefId(pyke_index.try_into().unwrap());
        let pyke_id = u16::try_from(pyke_index).unwrap() + CARD_ID_OFFSET;
        let hider = SeatId::new(0).unwrap();
        let opponent = SeatId::new(1).unwrap();
        let mut hide_event = None;
        let mut reveal_event = None;
        let mut checked_frames = 0;
        let mut checked_hider = false;

        for step in 0..256 {
            // Keep this seeded history fixture independent of changes to the tactical teacher.
            let slot = &mut pool.slots[0];
            let mut actions = [crate::tactical_bot::baseline::select_tactical_action(
                slot.session.as_ref().unwrap(),
                pool.pack,
                slot.pending.expect("duel still active"),
                &pool.personas[persona],
                0.4,
                0.15,
                &mut slot.bot_rng,
            )];
            let slot = &pool.slots[0];
            let req = slot.pending.expect("duel still active");
            let session = slot.session.as_ref().unwrap();
            let duel = session.duel();
            let view = session.observe(req.actor).unwrap();
            let Some(candidates) = view.candidates() else {
                let result = pool.step_all(&actions).unwrap().remove(0);
                assert!(result.error.is_none(), "step {step}: {result:?}");
                continue;
            };
            let is_pyke = |definition| definition == pyke_def;
            let pyke_action = |kind, flags| {
                candidates.iter().position(|candidate| {
                    candidate.kind == kind
                        && candidate.flags & flags == flags
                        && candidate
                            .subject
                            .and_then(|handle| duel.visible_choice_entity(req.actor, handle))
                            .and_then(|entity| duel.world().resolve_entity(entity))
                            .is_some_and(|state| is_pyke(state.definition))
                })
            };

            if let Some(index) = reveal_event {
                if req.actor == opponent {
                    assert_history_card(slot, index, pyke_id, false);
                    assert_history_card(slot, hide_event.unwrap(), PAD_CARD_ID, false);
                    assert!(slot.public_frame.entity_card_id.contains(&pyke_id));
                    assert!(checked_hider, "exercise the hider's own concealed slot");
                    return;
                }
            } else if let Some(index) = hide_event {
                let mass = slot
                    .public_frame
                    .deck_tracker_feat
                    .as_chunks::<DECK_TRACKER_FEAT_DIM>()
                    .0[OPP_BELIEF_SLOTS..]
                    .iter()
                    .map(|row| row[2])
                    .sum::<f32>();
                assert!((0.0..=1.0 + 1e-6).contains(&mass), "{req:?}: {mass}");
                let hidden_back = view
                    .hidden_cards_with_faces()
                    .find(|hidden| hidden.back.actor == hider);
                if req.actor == opponent && view.priority_request().is_some() {
                    let hidden = hidden_back.as_ref().expect("unrevealed face down card");
                    assert_eq!(hidden.face, None);
                    assert_history_card(slot, index, PAD_CARD_ID, false);
                    let site_slot = duel
                        .battlefield_control()
                        .iter()
                        .position(|field| field.site == hidden.back.site)
                        .expect("hidden back belongs to an active battlefield");
                    assert!(
                        slot.public_frame
                            .entity_card_id
                            .iter()
                            .zip(slot.public_frame.entity_mask)
                            .zip(
                                slot.public_frame
                                    .entity_num_feat
                                    .as_chunks::<ENTITY_FEAT_DIM>()
                                    .0
                            )
                            .any(|((&card, present), features)| {
                                present
                                    && card == HIDDEN_BACK_CARD_ID
                                    && features[0] == 0.0
                                    && features[2 + 9] == 1.0
                                    && features[16 + site_slot] == 1.0
                            }),
                        "retain an anonymous opponent back at the correct battlefield"
                    );
                    assert!(!slot.public_frame.entity_card_id.contains(&pyke_id));
                    assert_eq!(
                        slot.public_frame.global_feat[135],
                        view.hidden_backs().count().min(4) as f32 / 4.0
                    );
                    let description: serde_json::Value =
                        serde_json::from_str(&pool.describe_public_slot(0).unwrap()).unwrap();
                    let matching: Vec<_> = description["board"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter(|row| {
                            row["hidden_back"] == true
                                && row["owner"] == hider.index()
                                && row["zone_id"] == hidden.back.site.0
                        })
                        .collect();
                    assert_eq!(
                        matching.len(),
                        1,
                        "one opponent back in the public description"
                    );
                    assert!(matching[0].get("card_id").is_none());
                    assert_hidden_permutation_invariance(
                        slot,
                        &pool,
                        hidden.back.private_zone,
                        index,
                        u64::try_from(step).unwrap(),
                    );
                    checked_frames += 1;
                }
                if req.actor == hider {
                    assert_history_card(slot, index, pyke_id, true);
                    let zones = duel.zones();
                    let extra = zones
                        .additional_battlefield(duel.world())
                        .map(|site| (site, ZoneId(site.0 + 1)));
                    let own_concealed = zones
                        .fields
                        .into_iter()
                        .zip(zones.concealed)
                        .chain(extra)
                        .find(|&(_, concealed)| {
                            view.cards_in(concealed)
                                .into_iter()
                                .flatten()
                                .any(|card| card.controller == hider && is_pyke(card.definition))
                        });
                    if let Some((site, _)) = own_concealed {
                        let own_count = zones
                            .concealed
                            .into_iter()
                            .chain(extra.map(|(_, zone)| zone))
                            .flat_map(|zone| view.cards_in(zone).into_iter().flatten())
                            .filter(|card| card.controller == hider)
                            .count();
                        assert_eq!(
                            slot.public_frame.global_feat[129],
                            own_count.min(4) as f32 / 4.0
                        );
                        let site_slot = duel
                            .battlefield_control()
                            .iter()
                            .position(|field| field.site == site)
                            .unwrap();
                        let concealed_count = slot
                            .public_frame
                            .entity_card_id
                            .iter()
                            .zip(
                                slot.public_frame
                                    .entity_num_feat
                                    .as_chunks::<ENTITY_FEAT_DIM>()
                                    .0,
                            )
                            .filter(|&(&card, features)| {
                                card == pyke_id
                                    && features[13] == 1.0
                                    && features[16 + site_slot] == 1.0
                            })
                            .count();
                        assert_eq!(concealed_count, 1, "one own concealed card token");
                        let description: serde_json::Value =
                            serde_json::from_str(&pool.describe_public_slot(0).unwrap()).unwrap();
                        let board_backs = description["board"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .filter(|row| {
                                row["hidden_back"] == true
                                    && row["owner"] == hider.index()
                                    && row["zone_id"] == site.0
                            })
                            .count();
                        assert_eq!(
                            board_backs, 1,
                            "one own concealed card in the public description"
                        );
                        checked_hider = true;
                    }
                    if let Some(option) =
                        pyke_action(PriorityActionKind::PlayUnit as u16, REVEALED_UNIT)
                    {
                        if checked_frames >= 3 {
                            reveal_event = Some(slot.history.len());
                            actions[0] = BridgeAction::Option(option.try_into().unwrap());
                        } else if matches!(actions[0], BridgeAction::Option(picked) if usize::from(picked) == option)
                        {
                            let pass = candidates
                                .iter()
                                .position(|candidate| {
                                    matches!(candidate.kind, kind if kind == PriorityActionKind::EndTurn as u16 || kind == PriorityActionKind::Pass as u16)
                                })
                                .expect("priority can pass without revealing Pyke");
                            actions[0] = BridgeAction::Option(pass.try_into().unwrap());
                        }
                    }
                }
            } else if let Some(option) = pyke_action(PriorityActionKind::Hide as u16, 0) {
                assert_eq!(req.actor, hider);
                assert_eq!(step, 12);
                hide_event = Some(slot.history.len());
                actions[0] = BridgeAction::Option(option.try_into().unwrap());
            }

            let result = pool.step_all(&actions).unwrap().remove(0);
            assert!(result.error.is_none(), "step {step}: {result:?}");
        }
        panic!("did not see the public reveal after {checked_frames} hidden permutations");
    }

    fn assert_history_card(slot: &RiftboundEnvSlot, index: usize, expected: u16, own: bool) {
        let offset = slot.history.len() - index - 1;
        let frame = &slot.public_frame;
        assert!(frame.history_mask[offset]);
        assert_eq!(frame.history_card_id[offset], expected);
        assert_eq!(
            frame.history_feat[offset * HISTORY_FEAT_DIM],
            f32::from(u8::from(own))
        );
        if slot.history[index].action_kind == PriorityActionKind::Hide as u16 {
            assert_eq!(
                frame.history_action_kind[offset],
                PriorityActionKind::Hide as u16
            );
            let row = &frame.history_feat[offset * HISTORY_FEAT_DIM..][..HISTORY_FEAT_DIM];
            assert_eq!(
                &row[3..5],
                &[0.0, 0.0],
                "Hide fees stay out of public history"
            );
        }
    }

    fn assert_hidden_permutation_invariance(
        slot: &RiftboundEnvSlot,
        pool: &RiftboundEnvPoolCore,
        concealed_zone: tcg_core::ZoneId,
        hide_event: usize,
        seed: u64,
    ) {
        let req = slot.pending.unwrap();
        let session = slot.session.as_ref().unwrap();
        let duel = session.duel();
        let hider = SeatId::new(1 - req.actor.index()).unwrap();
        let world = duel.world();
        let zones = duel.zones();
        let hand = zones.owned(hider, SeatZone::Hand).unwrap();
        let deck = zones.owned(hider, SeatZone::Deck).unwrap();
        let entities: Vec<_> = [concealed_zone, hand, deck]
            .into_iter()
            .flat_map(|zone| {
                let view = session.observe(req.actor).unwrap();
                assert!(view.cards_in(zone).unwrap_or_default().is_empty());
                assert!(
                    !view
                        .known_deck_positions()
                        .iter()
                        .any(|known| known.zone == zone)
                );
                world.members(zone).unwrap().iter().copied()
            })
            .collect();
        let mut definitions: Vec<_> = entities
            .iter()
            .map(|&id| world.entity(id).unwrap().definition)
            .collect();
        let original_face = definitions[0];
        let mut rng = Xoshiro256PlusPlus::from_seed(seed);
        shuffle(&mut definitions, &mut rng).unwrap();
        if definitions[0] == original_face {
            let different = definitions
                .iter()
                .position(|&definition| definition != original_face)
                .unwrap();
            definitions.swap(0, different);
        }
        let altered_face_id = u16::try_from(definitions[0].0).unwrap() + CARD_ID_OFFSET;
        let replacements: Vec<_> = entities.into_iter().zip(definitions).collect();
        let perturbed = RiftboundSession::new(
            duel.privacy_test_fork_with_definitions(&replacements)
                .unwrap(),
        );
        let mut history = slot.history.clone();
        history[hide_event].actor_card_def_idx = altered_face_id;
        let mut frame = PublicObsFrame::default();
        encode_public(
            &perturbed,
            pool.pack,
            req.actor,
            Some(req),
            PublicMatchContext {
                starting_seat: slot.starting_seat,
                decks: slot.deck_indices.map(|index| &pool.decks[index]),
            },
            &history,
            &mut frame,
        );
        assert_eq!(slot.public_frame.to_audit_bytes(), frame.to_audit_bytes());

        let persona = crate::tactical_bot::TacticalPersona {
            use_clone_lookahead: true,
            lookahead_weight: 1.0,
            ..pool.personas[slot.seat_personas[usize::from(req.actor.index())]].clone()
        };
        let choose = |position| {
            crate::tactical_bot::select_tactical_action_with_policy(
                position,
                pool.pack,
                req,
                &persona,
                0.6,
                0.0,
                &mut Xoshiro256PlusPlus::from_seed(seed),
                &slot.cand_to_native,
            )
        };
        let before = choose(session);
        let after = choose(&perturbed);
        assert_eq!(before.action, after.action);
        assert_eq!(before.policy_probs, after.policy_probs);
    }

    #[test]
    fn rayon_env_pool_runs_parallel_tactical_steps_and_blocks_priv_when_disabled() {
        let Some((pack_path, decks_dir)) = real_pack_and_decks() else {
            return;
        };
        let mut pool = RiftboundEnvPoolCore::new(
            &pack_path,
            &decks_dir,
            8,
            false,
            FoldingConfig {
                fold_forced_single: true,
                record_trace: true,
                max_consecutive_folds: 32,
                ..FoldingConfig::default()
            },
        )
        .expect("pool init");

        // Privacy guard must refuse privileged observations when `enable_privileged = false`.
        assert!(pool.observe_privileged_batch().is_err());

        let matchups: Vec<_> = (0..8).map(|i| (i, (i + 1) % 36, 100 + i as u64)).collect();
        pool.reset_all(&matchups).expect("reset");
        let obs0 = pool.observe_public_batch();
        assert_eq!(obs0.batch_size, 8);
        assert!(
            obs0.choice_meta
                .iter()
                .any(|m| !m.done && m.candidate_count > 0)
        );

        // Step 10 parallel turns with the universal Rust tactical engine (stochastic & lookahead).
        let assigns: Vec<_> = (0..8).map(|i| (i % 4, (i + 1) % 4)).collect();
        pool.set_slot_personas(&assigns).expect("set personas");
        for _ in 0..10 {
            let acts = pool.select_tactical_actions(0.85, 0.10);
            assert_eq!(acts.len(), 8);
            let _ = pool.step_all(&acts).expect("step");
        }
        // Verify at least one slot accumulated native trace records.
        assert!(pool.slots.iter().any(|s| !s.trace.is_empty()));
        // Verify stepping a valid BridgeAction::Option(0) compiles & works.
        let dummy = vec![BridgeAction::Option(0); 8];
        let _ = pool.step_all(&dummy).expect("step");
    }
}
