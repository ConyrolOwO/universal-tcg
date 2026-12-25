use std::path::{Path, PathBuf};

use tcg_core::{
    EntityRef, EntityState, IncarnationChange, Location,
    choice::ChoiceSchema,
    observation::{ActionSpec, Ballot},
    random::Xoshiro256PlusPlus,
};
use tcg_ir::vm::{Origin, VmHost, VmIntent};
use tcg_riftbound::{
    ballots::PriorityActionKind,
    duel::{
        PriorityPrompt, RiftboundSession, SessionInput, SessionPhase, SessionProgress,
        SessionRequest,
    },
    movement::{MoveCommand, MoveCommit, RouteRule},
    priority::Window,
    resources::RuneActionKind,
    setup::{DuelEntry, OpeningProgress, PreparedOpening},
    turn::EXHAUSTED,
};

use super::*;
use crate::riftbound::{
    adapter::{PublicMatchContext, encode_public},
    pack_store::load_pack_and_decks,
};

use super::super::{
    BridgeAction, FoldingConfig, RiftboundEnvSlot, advance_and_fold, candidate_native_indices,
    step_single_slot, to_session_input,
};
use crate::tactical_bot::{TacticalPersona, select_tactical_action};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();

#[test]
fn tracker_retains_singleton_interactions_and_breaks_ties_deterministically() {
    let main: BTreeMap<_, _> = (0..30)
        .rev()
        .map(|id| (CardDefId(id), 3))
        .chain((30..34).map(|id| (CardDefId(id), 1)))
        .collect();
    let seen = BTreeMap::from([(CardDefId(33), 1)]);
    let rank = || {
        let (rows, total) = rank_tracker_cards(
            &main,
            &seen,
            |def| CardQuickMeta {
                energy: u8::from(def == CardDefId(0)) * 2,
                is_reaction: def == CardDefId(30),
                is_hidden: def == CardDefId(31),
                is_spell: matches!(def.0, 30 | 32 | 33),
                ..CardQuickMeta::default()
            },
            |card| card.energy <= 1,
        );
        assert_eq!(total, 93);
        rows.into_iter()
            .map(|row| (row.def, row.rem))
            .collect::<Vec<_>>()
    };
    let rows = rank();
    assert_eq!(rows.len(), OPP_BELIEF_SLOTS);
    assert_eq!(
        &rows[..3],
        &[(CardDefId(30), 1), (CardDefId(31), 1), (CardDefId(32), 1)]
    );
    assert_eq!(rows[3], (CardDefId(1), 3));
    assert_eq!(rows[OPP_BELIEF_SLOTS - 1], (CardDefId(21), 3));
    assert_eq!(rows, rank());
}

#[test]
fn public_printed_affordability_uses_energy_and_compatible_power() {
    let body = RuneDomain::Body as usize;
    let calm = RuneDomain::Calm as usize;
    let mut resources = PublicResourceSummary {
        energy: 1,
        wild_power: 1,
        total_ready_runes: 2,
        rune_masks: vec![1 << body, 1 << body, 1 << calm],
        ..PublicResourceSummary::default()
    };
    resources.power[body] = 1;
    let can_pay = |energy, power, power_domains| {
        resources.can_afford_card(
            CardQuickMeta {
                has_printed_cost: true,
                energy,
                power,
                power_domains,
                ..CardQuickMeta::default()
            },
            false,
        )
    };
    assert!(can_pay(3, 4, 1 << body));
    assert!(can_pay(3, 5, (1 << body) | (1 << calm)));
    assert!(!can_pay(4, 0, 0));
    assert!(!can_pay(3, 3, 1 << calm));
    assert!(!can_pay(0, 1, 0));
}

fn assets() -> Option<(&'static LoadedPack, Vec<LoadedDeck>)> {
    let path = std::env::var_os("TCG_RIFTBOUND_V136_PACK")
        .or_else(|| std::env::var_os("TCG_PACK_PATH"))
        .map(PathBuf::from)
        .or_else(|| crate::riftbound::tests::real_pack_and_decks().map(|(pack, _)| pack))?;
    let decks = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tcg_database/games/riftbound/decks/tournament");
    Some(load_pack_and_decks(&path, &decks).unwrap())
}

fn opening(
    pack: &'static LoadedPack,
    deck: &LoadedDeck,
    first: Option<SeatId>,
    seed: u64,
) -> DuelEntry<Xoshiro256PlusPlus> {
    let prepared = PreparedOpening::new(&pack.view, [&deck.spec, &deck.spec]).unwrap();
    let mut opening = prepared
        .start(first, Xoshiro256PlusPlus::from_seed(seed))
        .unwrap();
    for _ in 0..2 {
        let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
            panic!("expected two opening mulligans");
        };
        opening.submit_mulligan(actor, request_id, &[]).unwrap();
    }
    opening.finish_empty_beginning().unwrap();
    opening.into_first_main().unwrap()
}

fn add(
    entry: &mut DuelEntry<Xoshiro256PlusPlus>,
    def: CardDefId,
    owner: SeatId,
    zone: ZoneId,
) -> EntityRef {
    let slot = entry.world.members(zone).unwrap().len() as u16;
    let id = entry
        .world
        .add_entity(
            EntityState {
                definition: def,
                owner,
                controller: owner,
                orientation: READY,
                ..EntityState::default()
            },
            Location { zone, slot },
        )
        .unwrap();
    entry.world.bind_entity(id).unwrap()
}

fn coalesce(entry: &mut DuelEntry<Xoshiro256PlusPlus>, seat: SeatId, from: SeatZone, to: SeatZone) {
    let source = entry.zones.owned(seat, from).unwrap();
    let destination = entry.zones.owned(seat, to).unwrap();
    for entity in entry.world.members(source).unwrap().to_vec() {
        let slot = entry.world.members(destination).unwrap().len() as u16;
        entry
            .world
            .move_entity(
                entity,
                Location {
                    zone: destination,
                    slot,
                },
                IncarnationChange::Advance,
            )
            .unwrap();
    }
}

fn next_request(session: &mut RiftboundSession<'_, Xoshiro256PlusPlus>) -> SessionRequest {
    let SessionProgress::Choice(request) = session.advance().unwrap() else {
        panic!("fixture must have another decision");
    };
    request
}

fn rune_options(
    session: &RiftboundSession<'_, Xoshiro256PlusPlus>,
    actor: SeatId,
    kind: RuneActionKind,
    runes: [EntityRef; 2],
) -> Vec<u16> {
    let view = session.observe(actor).unwrap();
    view.candidates()
        .unwrap()
        .iter()
        .enumerate()
        .filter_map(|(index, candidate)| {
            let source = session
                .duel()
                .visible_choice_entity(actor, candidate.subject?)?;
            (candidate.kind == kind as u16 && runes.contains(&source)).then_some(index as u16)
        })
        .collect()
}

fn submit_kind(
    session: &mut RiftboundSession<'_, Xoshiro256PlusPlus>,
    req: SessionRequest,
    kind: PriorityActionKind,
) {
    let view = session.observe(req.actor).unwrap();
    let index = view
        .candidates()
        .unwrap()
        .iter()
        .position(|candidate| candidate.kind == kind as u16)
        .unwrap();
    session
        .submit(req.actor, req.request, &SessionInput::Option(index as u16))
        .unwrap();
}

#[test]
fn v136_rune_folding_preserves_public_actions_and_native_trace_across_symmetric_forks() {
    let Some((pack, decks)) = assets() else {
        return;
    };
    let mut entry = opening(pack, &decks[0], Some(A), 83);
    coalesce(&mut entry, A, SeatZone::Runes, SeatZone::RuneDeck);
    let zone = entry.zones.owned(A, SeatZone::Runes).unwrap();
    let definition = pack.id_to_def["riftbound:order-rune"];
    let runes = std::array::from_fn(|_| add(&mut entry, definition, A, zone));
    let duel = Duel::from_opening(&pack.view, entry).unwrap();
    let mut slot = RiftboundEnvSlot::new_empty(0);
    slot.done = false;
    slot.starting_seat = Some(A);
    slot.session = Some(RiftboundSession::new(duel));
    let folding = FoldingConfig {
        fold_forced_single: false,
        record_trace: true,
        ..FoldingConfig::default()
    };
    assert!(
        advance_and_fold(&mut slot, pack, &decks, folding, false, 100)
            .error
            .is_none()
    );
    let req = slot.pending.unwrap();
    let session = slot.session.as_ref().unwrap();
    let pair = rune_options(session, A, RuneActionKind::Exhaust, runes);
    assert_eq!(pair.len(), 2);
    let native = candidate_native_indices(
        session,
        pack,
        req,
        FoldingConfig {
            fold_equivalent_runes: false,
            ..folding
        },
    );
    assert!(native.contains(&pair[0]) && native.contains(&pair[1]));
    assert!(slot.cand_to_native.contains(&pair[0]) && !slot.cand_to_native.contains(&pair[1]));
    assert_eq!(
        usize::from(slot.public_frame.choice_meta.candidate_count),
        native.len() - 2
    );
    let public_index = |slot: &RiftboundEnvSlot, native: u16| {
        slot.cand_to_native
            .iter()
            .position(|&index| index == native)
            .unwrap() as u16
    };
    let exhaust = public_index(&slot, pair[0]);
    assert_eq!(
        slot.public_frame.cand_card_id[usize::from(exhaust)],
        encode_card_id(definition)
    );
    let last = *slot.cand_to_native.last().unwrap();
    assert_ne!(public_index(&slot, last), last);
    let mut traced = slot.clone();
    let action = BridgeAction::Option(public_index(&traced, last));
    let status = step_single_slot(
        &mut traced,
        pack,
        &pack.default_rules,
        &decks,
        &action,
        folding,
        false,
        100,
    );
    assert!(status.error.is_none(), "{status:?}");
    assert_eq!(traced.trace[0].action, BridgeAction::Option(last));

    let native_branch = |index, other| {
        let mut branch = session.clone();
        branch
            .submit(A, req.request, &SessionInput::Option(index))
            .unwrap();
        let req = next_request(&mut branch);
        let view = branch.observe(A).unwrap();
        let key = |candidate: &tcg_core::observation::CandidateAction| {
            let mut bytes = candidate.to_le_bytes();
            for (field, handle) in [(0, candidate.subject), (4, candidate.target)] {
                if let Some(card) = handle.and_then(|handle| {
                    view.cards_in(zone)
                        .unwrap()
                        .iter()
                        .find(|card| card.handle == handle)
                }) {
                    bytes[field..field + 4].copy_from_slice(&[1, card.orientation, 0, 0]);
                }
            }
            bytes
        };
        let mut replies: Vec<_> = view.candidates().unwrap().iter().map(key).collect();
        replies.sort_unstable();
        let remain = view
            .candidates()
            .unwrap()
            .iter()
            .position(|candidate| {
                candidate.kind == RuneActionKind::Exhaust as u16
                    && candidate
                        .subject
                        .and_then(|handle| branch.duel().visible_choice_entity(A, handle))
                        == Some(other)
            })
            .unwrap();
        branch
            .submit(A, req.request, &SessionInput::Option(remain as u16))
            .unwrap();
        let req = next_request(&mut branch);
        let before = encode(&branch, pack, [&decks[0], &decks[0]], A, A);
        submit_kind(&mut branch, req, PriorityActionKind::EndTurn);
        let req = next_request(&mut branch);
        let after = encode(&branch, pack, [&decks[0], &decks[0]], A, req.actor);
        let mut bot_rng = Xoshiro256PlusPlus::from_seed(83);
        let persona = TacticalPersona::default();
        for _ in 0..1024 {
            match branch.advance().unwrap() {
                SessionProgress::Choice(req) => {
                    let action = select_tactical_action(
                        &branch,
                        pack,
                        req,
                        &persona,
                        0.0,
                        0.0,
                        &mut bot_rng,
                    );
                    let input = to_session_input(&branch, req, &action);
                    branch.submit(req.actor, req.request, &input).unwrap();
                }
                SessionProgress::Finished { winner } => {
                    let turn = branch.duel().turn();
                    let outcome = (
                        winner,
                        turn.turn(),
                        [A, B].map(|seat| turn.scores().points(seat)),
                    );
                    return (replies, before, after, outcome);
                }
            }
        }
        panic!("rune symmetry fixture did not reach a native result");
    };
    let (left_replies, left_before, left_after, left_result) = native_branch(pair[0], runes[1]);
    let (right_replies, right_before, right_after, right_result) = native_branch(pair[1], runes[0]);
    assert_eq!(left_replies, right_replies);
    assert_eq!(left_before.to_audit_bytes(), right_before.to_audit_bytes());
    assert_eq!(left_after.to_audit_bytes(), right_after.to_audit_bytes());
    assert_eq!(left_result, right_result);
}

#[test]
fn v136_targon_delayed_trigger_keeps_individual_rune_options() {
    let Some((pack, decks)) = assets() else {
        return;
    };
    let peak = pack.id_to_def["riftbound:targon-s-peak"];
    let mut deck = decks
        .iter()
        .find(|deck| deck.deck_id == "manila-08")
        .unwrap()
        .clone();
    let (mut entry, site) = (0..3)
        .find_map(|_| {
            let entry = opening(pack, &deck, Some(A), 1);
            deck.spec
                .sections
                .get_mut("battlefields")
                .unwrap()
                .rotate_left(1);
            let site = entry
                .battlefields
                .iter()
                .find(|field| field.definition == peak)?
                .site;
            Some((entry, site))
        })
        .expect("Targon's Peak is selected in one battlefield ordering");
    coalesce(&mut entry, A, SeatZone::Runes, SeatZone::RuneDeck);
    let rune_zone = entry.zones.owned(A, SeatZone::Runes).unwrap();
    let definition = pack.id_to_def["riftbound:order-rune"];
    let runes = std::array::from_fn(|_| {
        let rune = add(&mut entry, definition, A, rune_zone);
        entry.world.set_orientation(rune.entity, EXHAUSTED).unwrap();
        rune
    });
    let base = entry.zones.owned(A, SeatZone::Base).unwrap();
    add(
        &mut entry,
        pack.id_to_def["riftbound:veteran-poro"],
        A,
        base,
    );
    let duel = Duel::from_opening(&pack.view, entry).unwrap();
    let mut session = RiftboundSession::new(duel);
    let req = next_request(&mut session);
    let pair = rune_options(&session, A, RuneActionKind::Recycle, runes);
    assert_eq!(pair.len(), 2);
    let folding = FoldingConfig::default();
    let unbound = candidate_native_indices(&session, pack, req, folding);
    assert!(unbound.contains(&pair[0]) && !unbound.contains(&pair[1]));
    let view = session.observe(A).unwrap();
    let movement = view
        .candidates()
        .unwrap()
        .iter()
        .position(|candidate| {
            candidate.kind == PriorityActionKind::Move as u16 && candidate.aux == u16::from(site.0)
        })
        .unwrap();
    session
        .submit(A, req.request, &SessionInput::Option(movement as u16))
        .unwrap();
    let req = next_request(&mut session);
    assert_eq!(req.phase, SessionPhase::Move);
    session
        .submit(A, req.request, &SessionInput::Set(vec![0]))
        .unwrap();
    let mut saw_peak = false;
    let main = (0..12)
        .find_map(|_| {
            let req = next_request(&mut session);
            let view = session.observe(req.actor).unwrap();
            saw_peak |= view
                .public_chain_items()
                .iter()
                .any(|item| item.declared_card_def == Some(peak));
            if session.duel().turn().priority().window() == Window::Main(A) {
                return Some(req);
            }
            submit_kind(&mut session, req, PriorityActionKind::Pass);
            None
        })
        .expect("the completed conquest returns to main priority");
    assert!(saw_peak);
    assert!(session.observe(A).unwrap().public_chain_items().is_empty());
    let pair = rune_options(&session, A, RuneActionKind::Recycle, runes);
    assert_eq!(pair.len(), 2);
    let scheduled = candidate_native_indices(&session, pack, main, folding);
    assert!(pair.iter().all(|index| scheduled.contains(index)));

    submit_kind(&mut session, main, PriorityActionKind::EndTurn);
    let req = next_request(&mut session);
    assert!(matches!(
        req.phase,
        SessionPhase::Priority(PriorityPrompt::TriggerTarget(_))
    ));
    let view = session.observe(A).unwrap();
    let pick = view
        .candidates()
        .unwrap()
        .iter()
        .position(|candidate| {
            candidate
                .subject
                .and_then(|handle| session.duel().visible_choice_entity(A, handle))
                == Some(runes[0])
        })
        .unwrap();
    session
        .submit(A, req.request, &SessionInput::Set(vec![pick as u16]))
        .unwrap();
    let req = next_request(&mut session);
    let view = session.observe(req.actor).unwrap();
    let item = view
        .public_chain_items()
        .into_iter()
        .find(|item| item.declared_card_def == Some(peak))
        .unwrap();
    assert_eq!(item.target_handles.len(), 1);
    assert_eq!(
        session
            .duel()
            .visible_choice_entity(req.actor, item.target_handles[0]),
        Some(runes[0])
    );
    let pair = rune_options(&session, req.actor, RuneActionKind::Recycle, runes);
    assert_eq!(pair.len(), 2);
    let bound = candidate_native_indices(&session, pack, req, folding);
    assert!(pair.iter().all(|index| bound.contains(index)));
}

fn encode(
    session: &RiftboundSession<'_, Xoshiro256PlusPlus>,
    pack: &LoadedPack,
    decks: [&LoadedDeck; 2],
    first: SeatId,
    viewer: SeatId,
) -> PublicObsFrame {
    let mut frame = PublicObsFrame::default();
    encode_public(
        session,
        pack,
        viewer,
        session.request(viewer),
        PublicMatchContext {
            starting_seat: Some(first),
            decks,
        },
        &[],
        &mut frame,
    );
    frame
}

fn tracker_row(frame: &PublicObsFrame, definition: CardDefId, own: bool) -> &[f32] {
    let offset = if own { 0 } else { OPP_BELIEF_SLOTS };
    let slot = offset
        + frame.deck_tracker_card_id[offset..][..OPP_BELIEF_SLOTS]
            .iter()
            .position(|&id| id == encode_card_id(definition))
            .unwrap();
    assert!(frame.deck_tracker_mask[slot]);
    &frame.deck_tracker_feat[slot * DECK_TRACKER_FEAT_DIM..][..DECK_TRACKER_FEAT_DIM]
}

#[test]
fn v136_scoped_floating_resources_are_symmetric_and_pay_only_matching_card_types() {
    let Some((pack, decks)) = assets() else {
        return;
    };
    let mut entry = opening(pack, &decks[0], Some(A), 81);
    let mut cards = decks[0].clone();
    let [unit, spell, gear] = [
        "riftbound:veteran-poro",
        "riftbound:defy",
        "riftbound:poro-snax",
    ]
    .map(|id| pack.id_to_def[id]);
    cards.main_counts = [unit, spell, gear]
        .into_iter()
        .map(|def| (def, 16))
        .collect();
    for seat in [A, B] {
        coalesce(&mut entry, seat, SeatZone::Runes, SeatZone::RuneDeck);
    }
    let base = entry.zones.owned(A, SeatZone::Base).unwrap();
    let field = entry.zones.fields[0];
    let mover = add(
        &mut entry,
        pack.id_to_def["riftbound:watchful-sentry"],
        A,
        base,
    );
    add(
        &mut entry,
        pack.id_to_def["riftbound:navori-scout"],
        B,
        field,
    );
    let mut duel = Duel::from_opening(&pack.view, entry).unwrap();

    let ids = [
        pack.power_spell_resource,
        pack.power_gear_resource,
        pack.energy_showdown_resource,
    ];
    for (seat, amounts) in [(A, [1, 0, 1]), (B, [0, 2, 3])] {
        for (id, count) in ids.into_iter().zip(amounts) {
            VmHost::emit(
                &mut duel,
                Origin {
                    actor: seat,
                    source: mover,
                    chain_item: None,
                },
                VmIntent::AddResource {
                    player: seat,
                    resource: id.unwrap(),
                    count,
                },
            )
            .unwrap();
        }
    }
    duel.project(None).unwrap();
    let outer = RiftboundSession::new(duel.clone());
    let amounts = [[1.0 / 6.0, 0.0, 1.0 / 12.0], [0.0, 2.0 / 6.0, 3.0 / 12.0]];
    for (i, viewer) in [A, B].into_iter().enumerate() {
        let frame = encode(&outer, pack, [&cards, &cards], A, viewer);
        assert_eq!(&frame.global_feat[95..98], &amounts[i]);
        assert_eq!(&frame.global_feat[121..124], &amounts[1 - i]);
        for def in [unit, spell, gear] {
            assert_eq!(tracker_row(&frame, def, false)[14], 0.0);
        }
    }

    let route = |_: &_, _| RouteRule::default();
    let mut movement = duel
        .prepare_move(
            MoveCommand {
                actor: A,
                destination: field,
            },
            route,
        )
        .unwrap();
    let index = movement
        .candidates()
        .iter()
        .position(|option| option.unit == mover)
        .unwrap() as u16;
    let MoveCommit::Applied(moved) = duel.commit_move(&mut movement, &[index], route).unwrap()
    else {
        panic!("fixture unit must make a Standard Move");
    };
    assert!(duel.open_move_showdown(moved, false).unwrap());
    duel.project(None).unwrap();
    let inner = RiftboundSession::new(duel);
    for (viewer, expected) in [(A, [1.0, 0.0, 1.0]), (B, [0.0, 1.0, 0.0])] {
        let frame = encode(&inner, pack, [&cards, &cards], A, viewer);
        for (definition, flag) in [unit, spell, gear].into_iter().zip(expected) {
            assert_eq!(
                tracker_row(&frame, definition, false)[14],
                flag,
                "viewer {viewer:?}"
            );
        }
    }
}

#[test]
fn v136_tracker_normalizes_against_untruncated_pool_and_masks_empty_pool() {
    let Some((pack, decks)) = assets() else {
        return;
    };
    let mut entry = opening(pack, &decks[0], Some(A), 13);
    let owned: std::collections::BTreeSet<_> = entry
        .world
        .entities()
        .map(|(_, state)| state.definition)
        .collect();
    let mut deck = decks[0].clone();
    deck.main_counts = (0..pack.card_ids.len() as u32)
        .map(CardDefId)
        .filter(|def| !owned.contains(def) && pack.quick_meta(*def).is_unit)
        .take(30)
        .map(|def| (def, 1))
        .collect();
    assert_eq!(deck.main_counts.len(), 30);
    let sum = |frame: &PublicObsFrame| {
        (OPP_BELIEF_SLOTS..2 * OPP_BELIEF_SLOTS)
            .map(|slot| frame.deck_tracker_feat[slot * DECK_TRACKER_FEAT_DIM + 2])
            .sum::<f32>()
    };
    let mut duel = Duel::from_opening(&pack.view, entry.clone()).unwrap();
    duel.project(None).unwrap();
    let session = RiftboundSession::new(duel);
    for viewer in [A, B] {
        let frame = encode(&session, pack, [&deck, &deck], A, viewer);
        assert!(
            frame.deck_tracker_mask[OPP_BELIEF_SLOTS..]
                .iter()
                .all(|&mask| mask)
        );
        assert!((sum(&frame) - 24.0 / 30.0).abs() < 1e-6);
    }
    coalesce(&mut entry, B, SeatZone::Hand, SeatZone::Trash);
    coalesce(&mut entry, B, SeatZone::Deck, SeatZone::Trash);
    let mut duel = Duel::from_opening(&pack.view, entry).unwrap();
    duel.project(None).unwrap();
    let frame = encode(&RiftboundSession::new(duel), pack, [&deck, &deck], A, A);
    assert_eq!(sum(&frame), 0.0);
    assert!(
        frame.deck_tracker_mask[OPP_BELIEF_SLOTS..]
            .iter()
            .all(|&mask| !mask)
    );
}

#[test]
fn v136_candidate_overflow_retains_native_prefix_and_random_start_is_seat_relative() {
    let Some((pack, decks)) = assets() else {
        return;
    };
    let mut starters = [false; 2];
    for seed in 0..8 {
        let entry = opening(pack, &decks[0], None, seed);
        let first = entry.first;
        starters[usize::from(first.index())] = true;
        let mut duel = Duel::from_opening(&pack.view, entry).unwrap();
        let actions = (0..65)
            .map(|index| ActionSpec {
                kind: if index == 2 { 0x1020 } else { 0x300 + index },
                ..ActionSpec::default()
            })
            .collect::<Vec<_>>();
        duel.project(Some(Ballot {
            active: first,
            schema: ChoiceSchema::Option,
            actions: &actions,
        }))
        .unwrap();
        assert_eq!(duel.observe(first).unwrap().candidates().unwrap().len(), 65);
        let session = RiftboundSession::new(duel);
        let actor = encode(&session, pack, [&decks[0], &decks[0]], first, first);
        let other = encode(
            &session,
            pack,
            [&decks[0], &decks[0]],
            first,
            other_seat(first),
        );
        assert_eq!([actor.global_feat[3], other.global_feat[3]], [1.0, 0.0]);
        assert_eq!(actor.choice_meta.candidate_count, 64);
        assert!(actor.cand_mask.iter().all(|&mask| mask));
        for (i, action) in actions[..64].iter().enumerate() {
            assert_eq!(actor.cand_action_kind[i], encode_action_kind(action.kind));
        }
        assert_eq!(actor.cand_action_kind[2], UNKNOWN_ACTION);
        assert_eq!(actor.cand_feat[63 * CAND_FEAT_DIM + 30], 63.0 / 64.0);
    }
    assert_eq!(starters, [true, true]);
}

#[test]
fn v136_public_history_backfills_announced_card_and_paid_energy_across_viewers() {
    let Some((pack, decks)) = assets() else {
        return;
    };
    let mut entry = opening(pack, &decks[0], Some(A), 131);
    let hand = entry.zones.owned(A, SeatZone::Hand).unwrap();
    let base = entry.zones.owned(A, SeatZone::Base).unwrap();
    let definition = pack.id_to_def["riftbound:buhru-captain"];
    let source = add(&mut entry, definition, A, hand);
    let mut duel = Duel::from_opening(&pack.view, entry).unwrap();
    VmHost::emit(
        &mut duel,
        Origin {
            actor: A,
            source,
            chain_item: None,
        },
        VmIntent::AddResource {
            player: A,
            resource: pack.energy_resource,
            count: 3,
        },
    )
    .unwrap();
    VmHost::emit(
        &mut duel,
        Origin {
            actor: A,
            source,
            chain_item: None,
        },
        VmIntent::AddResource {
            player: A,
            resource: pack.power_resources[RuneDomain::Body as usize],
            count: 1,
        },
    )
    .unwrap();
    let mut session = RiftboundSession::new(duel);
    let tcg_riftbound::duel::SessionProgress::Choice(req) = session.advance().unwrap() else {
        panic!("expected main priority");
    };
    let view = session.observe(A).unwrap();
    let index = view
        .candidates()
        .unwrap()
        .iter()
        .position(|candidate| {
            candidate.kind == PriorityActionKind::PlayUnit as u16
                && candidate.aux == u16::from(base.0)
                && candidate
                    .subject
                    .and_then(|handle| session.duel().visible_choice_entity(A, handle))
                    == Some(source)
        })
        .unwrap_or_else(|| {
            panic!(
                "deployment absent in {req:?}, source {source:?}: {:?}",
                view.candidates()
            )
        });
    let before = encode(&session, pack, [&decks[0], &decks[0]], A, A);
    let row = &before.cand_feat[index * CAND_FEAT_DIM..][..CAND_FEAT_DIM];
    assert_eq!(row[5], 1.0);
    assert_eq!(row[18], 3.0 / 12.0);
    assert_eq!(before.choice_meta_feat[13], 0.0);
    let mut slot = RiftboundEnvSlot::new_empty(0);
    slot.done = false;
    slot.starting_seat = Some(A);
    slot.pending = Some(req);
    let folding = FoldingConfig {
        fold_forced_single: false,
        fold_equivalent_runes: false,
        ..FoldingConfig::default()
    };
    slot.cand_to_native = candidate_native_indices(&session, pack, req, folding);
    slot.session = Some(session);
    let status = step_single_slot(
        &mut slot,
        pack,
        &pack.default_rules,
        &decks,
        &BridgeAction::Option(index as u16),
        folding,
        false,
        100,
    );
    assert!(status.error.is_none(), "{status:?}");
    assert_eq!(
        slot.history[0].public_card_def_idx,
        encode_card_id(definition)
    );
    let session = slot.session.as_ref().unwrap();
    let mut frame = PublicObsFrame::default();
    encode_public(
        session,
        pack,
        B,
        session.request(B),
        PublicMatchContext {
            starting_seat: Some(A),
            decks: [&decks[0], &decks[0]],
        },
        &slot.history,
        &mut frame,
    );
    assert_eq!(frame.history_card_id[0], encode_card_id(definition));
    assert_eq!(
        frame.history_action_kind[0],
        PriorityActionKind::PlayUnit as u16
    );
    assert_eq!(frame.history_feat[3], 3.0 / 12.0);
    assert_eq!(frame.history_feat[4], 1.0 / 6.0);
    assert_eq!(frame.history_feat[11], 1.0);
    assert_eq!(frame.history_feat[15], 1.0 / 8.0);
}
