use super::batch2_archive as archive;

use super::*;
use crate::{resources::RuneDomain, spells::ORDERED_DEFLECT_COMPONENT, turn::EXHAUSTED};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/major/baltimore-10k-08-nasus.json"
);
const ILLAOI: &str = "riftbound:illaoi-prophet-of-the-great-kraken";
type Session<'p> = RiftboundSession<'p, Xoshiro256PlusPlus>;

fn fixture<'p>(pack: &PackView<'p>, controller: Option<SeatId>) -> Duel<'p, Xoshiro256PlusPlus> {
    let slot = setup_duel(pack, DECK).entry.battlefields[0].definition;
    let id = pack.body.cards[slot.0 as usize].card_id.to_native();
    let deck = DECK.replace(
        pack.body.strings[id as usize].as_str(),
        "riftbound:heisho-shell-of-the-world",
    );
    let mut duel = setup_duel(pack, &deck);
    duel.fields[0].controller = controller;
    duel.sync_site_controllers();
    let runes = duel.zones().owned(A, SeatZone::Runes).unwrap();
    let deck = duel.zones().owned(A, SeatZone::RuneDeck).unwrap();
    for id in duel.world().members(runes).unwrap().to_vec() {
        let slot = duel.world().members(deck).unwrap().len() as u16;
        duel.entry
            .world
            .move_entity(
                id,
                Location { zone: deck, slot },
                IncarnationChange::Advance,
            )
            .unwrap();
    }
    duel.resources
        .set(A, duel.rules.runes.energy(), 12)
        .unwrap();
    duel
}

fn next(session: &mut Session<'_>) -> SessionRequest {
    let SessionProgress::Choice(request) = session.advance().unwrap() else {
        panic!("expected a decision");
    };
    request
}

fn choose(
    session: &mut Session<'_>,
    request: SessionRequest,
    kind: PriorityActionKind,
    source: Option<EntityRef>,
) {
    let view = session.observe(request.actor).unwrap();
    let index = view
        .candidates()
        .unwrap()
        .iter()
        .position(|choice| {
            choice.kind == kind as u16
                && source.is_none_or(|source| {
                    choice.subject.and_then(|handle| {
                        session.duel().visible_choice_entity(request.actor, handle)
                    }) == Some(source)
                })
        })
        .unwrap();
    session
        .submit(
            request.actor,
            request.request,
            &SessionInput::Option(index as u16),
        )
        .unwrap();
}

fn settle(session: &mut Session<'_>) -> SessionRequest {
    for _ in 0..8 {
        let request = next(session);
        if !matches!(
            session.duel().turn.priority().window(),
            Window::SpellPriority(_)
        ) {
            return request;
        }
        choose(session, request, PriorityActionKind::Pass, None);
    }
    panic!("trigger did not settle")
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn heisho_waives_the_joint_group_only_when_a_local_target_is_chosen() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for controller in [None, Some(A), Some(B)] {
        let mut duel = fixture(&pack, controller);
        let zones = duel.zones();
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let base = zones.owned(B, SeatZone::Base).unwrap();
        let source = place(&mut duel, "riftbound:singularity", A, hand);
        let reserve = place(&mut duel, "riftbound:pouty-poro", B, base);
        let local = place(&mut duel, "riftbound:pouty-poro", B, zones.fields[0]);
        let mind = duel.rules.runes.power(RuneDomain::Mind);
        duel.resources.set(A, mind, 2).unwrap();
        let mut session = Session::new(duel);
        let play = next(&mut session);
        choose(
            &mut session,
            play,
            PriorityActionKind::PlaySpell,
            Some(source),
        );
        let target = next(&mut session);
        assert!(matches!(
            target.phase,
            SessionPhase::Priority(PriorityPrompt::SpellTarget { .. })
        ));
        let view = session.observe(A).unwrap();
        let choices: Vec<_> = view
            .candidates()
            .unwrap()
            .iter()
            .map(|action| {
                (
                    session
                        .duel()
                        .visible_choice_entity(A, action.subject.unwrap())
                        .unwrap(),
                    action.cost_ref,
                )
            })
            .collect();
        assert_eq!(choices, [(reserve, 1), (local, 0)]);
        assert_eq!(
            session.set_prefix_legality(target, &[0], 2),
            (vec![false, true], false)
        );
        assert!(
            session
                .submit(A, target.request, &SessionInput::Set(vec![0]))
                .is_err()
        );
        assert_eq!(session.duel().resources.amount(A, mind), Some(2));
        session
            .submit(A, target.request, &SessionInput::Set(vec![0, 1]))
            .unwrap();
        assert_eq!(session.duel().resources.amount(A, mind), Some(0));
        let Item::Spell(spell) = &session.duel().turn.priority().chain()[0].payload else {
            panic!("joint spell was not committed");
        };
        assert!(!spell.paid.receipt.paid_component(ORDERED_DEFLECT_COMPONENT));
        settle(&mut session);
        let trash = zones.owned(B, SeatZone::Trash).unwrap();
        for unit in [reserve, local] {
            assert_eq!(
                session.duel().world().locate(unit.entity).unwrap().zone,
                trash
            );
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn heisho_removes_the_trigger_surcharge_without_removing_deflect() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = fixture(&pack, Some(B));
    let zones = duel.zones();
    let site = zones.fields[0];
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let vi = place(&mut duel, "riftbound:vi-peacekeeper", A, base);
    let defender = place(&mut duel, "riftbound:navori-scout", B, site);
    let deflect = pack_symbol(pack.body, "keyword", "Deflect").unwrap();
    let mut moves = duel
        .prepare_move(
            MoveCommand {
                actor: A,
                destination: site,
            },
            session::standard_route,
        )
        .unwrap();
    let index = moves
        .candidates()
        .iter()
        .position(|candidate| candidate.unit == vi)
        .unwrap();
    let MoveCommit::Applied(moved) = duel
        .commit_move(&mut moves, &[index as u16], session::standard_route)
        .unwrap()
    else {
        panic!("attack was not committed");
    };
    duel.capture_moved(moved).unwrap();
    assert!(duel.open_move_showdown(moved, false).unwrap());
    let mut session = Session::new(duel);
    let choice = next(&mut session);
    assert!(matches!(
        choice.phase,
        SessionPhase::Priority(PriorityPrompt::TriggerTarget(_))
    ));
    session
        .submit(A, choice.request, &SessionInput::Option(0))
        .unwrap();
    assert_eq!(session.duel().turn.priority().chain().len(), 1);
    assert_eq!(
        session.duel().view().has_keyword(defender, deflect),
        Some(true)
    );
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn heisho_applies_to_all_six_strikes_even_if_the_last_pick_is_local() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = fixture(&pack, Some(A));
    let zones = duel.zones();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let spell = place(&mut duel, "riftbound:icathian-rain", A, hand);
    let reserve = place(
        &mut duel,
        "riftbound:pouty-poro",
        B,
        zones.owned(B, SeatZone::Base).unwrap(),
    );
    let local = place(&mut duel, "riftbound:recruit", A, zones.fields[0]);
    let mind = duel.rules.runes.power(RuneDomain::Mind);
    duel.resources.set(A, mind, 3).unwrap();
    let mut session = Session::new(duel);
    let play = next(&mut session);
    choose(
        &mut session,
        play,
        PriorityActionKind::PlaySpell,
        Some(spell),
    );
    for pick in 0..6 {
        let request = next(&mut session);
        assert!(
            matches!(
                request.phase,
                SessionPhase::Priority(PriorityPrompt::OrderedStrike { .. })
            ),
            "{request:?}"
        );
        let view = session.observe(A).unwrap();
        let options = view.candidates().unwrap();
        let wanted = if pick < 5 { reserve } else { local };
        let index = options
            .iter()
            .position(|action| {
                action
                    .subject
                    .and_then(|handle| session.duel().visible_choice_entity(A, handle))
                    == Some(wanted)
            })
            .unwrap();
        if pick == 5 {
            assert_eq!(options.len(), 1);
        }
        let input = match view.choice_schema().unwrap() {
            ChoiceSchema::Option => SessionInput::Option(index as u16),
            ChoiceSchema::Set { .. } => SessionInput::Set(vec![index as u16]),
            other => panic!("unexpected target selection {other:?}"),
        };
        session.submit(A, request.request, &input).unwrap();
    }
    let Item::Spell(spell) = &session.duel().turn.priority().chain()[0].payload else {
        panic!("ordered spell was not committed");
    };
    assert!(!spell.paid.receipt.paid_component(ORDERED_DEFLECT_COMPONENT));
    assert_eq!(session.duel().resources.amount(A, mind), Some(0));
}

fn check_tentacle(session: &mut Session<'_>, source: EntityRef, before: i32) {
    let base = session.duel().zones().owned(A, SeatZone::Base).unwrap();
    let might = pack_symbol(session.duel().pack, "stat", "might").unwrap();
    let request = settle(session);
    assert!(
        matches!(
            request.phase,
            SessionPhase::Priority(PriorityPrompt::TokenDestination { .. })
        ),
        "{request:?}"
    );
    let duel = session.duel();
    let current = duel.world().bind_entity(source.entity).unwrap();
    assert_eq!(duel.derived_stat(current, might), Some(before));
    let (_, destinations) = session.observe(A).unwrap().token_destination().unwrap();
    let index = destinations.iter().position(|&zone| zone == base).unwrap();
    session
        .submit(A, request.request, &SessionInput::Option(index as u16))
        .unwrap();
    next(session);
    let duel = session.duel();
    let token = *duel.world().members(base).unwrap().last().unwrap();
    let token = duel.world().bind_entity(token).unwrap();
    let state = duel.world().resolve_entity(token).unwrap();
    let name = duel.pack.cards[state.definition.0 as usize]
        .card_id
        .to_native();
    assert_eq!(
        duel.pack.strings[name as usize].as_str(),
        "riftbound:tentacle"
    );
    assert_eq!(state.orientation, EXHAUSTED);
    assert_eq!(duel.derived_stat(token, might), Some(1));
    assert_eq!(duel.derived_stat(current, might), Some(before + 1));
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn illaoi_plays_a_tentacle_and_counts_only_controlled_token_units_in_play() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = fixture(&pack, Some(A));
    let zones = duel.zones();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let source = place(&mut duel, ILLAOI, A, hand);
    place(&mut duel, "riftbound:gold", A, base);
    place(
        &mut duel,
        "riftbound:tentacle",
        B,
        zones.owned(B, SeatZone::Base).unwrap(),
    );
    place(
        &mut duel,
        "riftbound:tentacle",
        A,
        zones.owned(A, SeatZone::Trash).unwrap(),
    );
    place(&mut duel, "riftbound:recruit", A, zones.fields[0]);
    let copy = place(&mut duel, "riftbound:veteran-poro", A, base);
    duel.facts.mark_copied_token(copy);
    let mut session = Session::new(duel);
    let request = next(&mut session);
    choose(
        &mut session,
        request,
        PriorityActionKind::PlayUnit,
        Some(source),
    );
    check_tentacle(&mut session, source, 6);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn illaoi_triggers_on_both_scoring_events_only_at_her_own_site() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for kind in [UnitScoringKind::Hold, UnitScoringKind::Conquer] {
        let mut duel = fixture(&pack, Some(A));
        let site = duel.zones().fields[0];
        let base = duel.zones().owned(A, SeatZone::Base).unwrap();
        let source = place(&mut duel, ILLAOI, A, site);
        place(&mut duel, ILLAOI, A, base);
        if kind == UnitScoringKind::Hold {
            duel.begin_ending(A).unwrap();
            assert_eq!(duel.finish_ending().unwrap(), B);
            duel.awaken(false).unwrap();
            duel.finish_beginning().unwrap();
            duel.channel(duel.turn().base_channel_limit(), 0).unwrap();
            duel.draw_for_turn().unwrap();
            duel.finish_draw().unwrap();
            duel.begin_ending(B).unwrap();
            assert_eq!(duel.finish_ending().unwrap(), A);
        } else {
            let policy = session::score_policy(&duel);
            duel.score(
                BattlefieldScore {
                    actor: A,
                    site,
                    kind,
                },
                policy,
            )
            .unwrap();
            assert_eq!(duel.pending_triggers().len(), 1);
            assert_eq!(duel.pending_triggers()[0].origin.source, source);
        }
        check_tentacle(&mut Session::new(duel), source, 4);
    }
}

fn tomb_with_repeat<'p>(pack: &PackView<'p>) -> Duel<'p, Xoshiro256PlusPlus> {
    let slot = setup_duel(pack, DECK).entry.battlefields[0].definition;
    let id = pack.body.cards[slot.0 as usize].card_id.to_native();
    let deck = DECK.replace(
        pack.body.strings[id as usize].as_str(),
        "riftbound:sandswept-tomb",
    );
    let mut duel = setup_duel(pack, &deck);
    duel.fields[0].controller = Some(A);
    duel.sync_site_controllers();
    let zones = duel.zones();
    let runes = zones.owned(A, SeatZone::Runes).unwrap();
    let deck = zones.owned(A, SeatZone::RuneDeck).unwrap();
    for id in duel.world().members(runes).unwrap().to_vec() {
        let slot = duel.world().members(deck).unwrap().len() as u16;
        duel.entry
            .world
            .move_entity(
                id,
                Location { zone: deck, slot },
                IncarnationChange::Advance,
            )
            .unwrap();
    }
    duel.facts.next_spell_repeats = [1, 0];
    duel
}

fn choose_paid_repeat(session: &mut Session<'_>, source: EntityRef) {
    let play = next(session);
    choose(session, play, PriorityActionKind::PlaySpell, Some(source));
    let repeat = next(session);
    let (_, options) = session.observe(A).unwrap().spell_repeat().unwrap();
    let pay = options
        .iter()
        .position(|choice| matches!(choice, RepeatDecision::Pay { .. }))
        .unwrap() as u16;
    session
        .submit(A, repeat.request, &SessionInput::Option(pay))
        .unwrap();
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn the_academy_can_defer_the_sandswept_tomb_target_until_the_last_execution() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = tomb_with_repeat(&pack);
    let zones = duel.zones();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let gate = place(&mut duel, "riftbound:acceleration-gate", A, hand);
    let remote = place(&mut duel, "riftbound:veteran-poro", A, base);
    let local = place(&mut duel, "riftbound:veteran-poro", A, zones.fields[0]);
    for unit in [remote, local] {
        duel.entry
            .world
            .set_orientation(unit.entity, EXHAUSTED)
            .unwrap();
    }
    // Two printed costs need 6 Energy and 2 Power. Only the Tomb can cover
    // the missing Power, and its friendly target may be in either group.
    let energy = duel.rules.runes.energy();
    let mind = duel.rules.runes.power(RuneDomain::Mind);
    duel.resources.set(A, energy, 6).unwrap();
    duel.resources.set(A, mind, 1).unwrap();
    let mut session = Session::new(duel);
    choose_paid_repeat(&mut session, gate);

    let first = next(&mut session);
    session
        .submit(A, first.request, &SessionInput::Set(vec![]))
        .unwrap();
    let last = next(&mut session);
    let view = session.observe(A).unwrap();
    let choices = view.candidates().unwrap();
    let index = |object| {
        choices
            .iter()
            .position(|choice| {
                choice
                    .subject
                    .and_then(|handle| session.duel().visible_choice_entity(A, handle))
                    == Some(object)
            })
            .unwrap() as u16
    };
    let (away, here) = (index(remote), index(local));
    assert!(!session.set_prefix_legality(last, &[], choices.len()).1);
    for invalid in [vec![], vec![away]] {
        assert!(
            session
                .submit(A, last.request, &SessionInput::Set(invalid))
                .is_err()
        );
        assert_eq!(session.request(A), Some(last));
        assert!(session.duel().turn.priority().chain().is_empty());
        assert_eq!(session.duel().resources.amount(A, energy), Some(6));
        assert_eq!(session.duel().resources.amount(A, mind), Some(1));
    }
    session
        .submit(A, last.request, &SessionInput::Set(vec![here]))
        .unwrap();
    assert_eq!(session.duel().resources.amount(A, energy), Some(0));
    assert_eq!(session.duel().resources.amount(A, mind), Some(0));
    let Item::Spell(spell) = &session.duel().turn.priority().chain()[0].payload else {
        panic!("expected one repeated spell");
    };
    assert_eq!(spell.execution_count(), 2);
    assert!(spell.paid.targets[0].objects.is_empty());
    assert_eq!(spell.paid.targets[1].objects, [local]);
    settle(&mut session);
    let world = session.duel().world();
    assert_eq!(world.resolve_entity(local).unwrap().orientation, READY);
    assert_eq!(world.resolve_entity(remote).unwrap().orientation, EXHAUSTED);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn the_academy_applies_one_tomb_rebate_across_all_ordered_strikes() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for local_pick in [0, 3] {
        let mut duel = tomb_with_repeat(&pack);
        let zones = duel.zones();
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let base = zones.owned(B, SeatZone::Base).unwrap();
        let star = place(&mut duel, "riftbound:falling-star", A, hand);
        let remote = place(&mut duel, "riftbound:veteran-poro", B, base);
        let local = place(&mut duel, "riftbound:veteran-poro", A, zones.fields[0]);
        let energy = duel.rules.runes.energy();
        let fury = duel.rules.runes.power(RuneDomain::Fury);
        duel.resources.set(A, energy, 4).unwrap();
        duel.resources.set(A, fury, 3).unwrap();
        let mut session = Session::new(duel);
        choose_paid_repeat(&mut session, star);
        let mut wanted = [remote; 4];
        wanted[local_pick] = local;
        for (position, target) in wanted.into_iter().enumerate() {
            let request = next(&mut session);
            let view = session.observe(A).unwrap();
            let choices = view.candidates().unwrap();
            if position == 3 && local_pick == 3 {
                assert_eq!(
                    choices.len(),
                    1,
                    "only the Tomb target can pay for this play"
                );
            }
            let index = choices
                .iter()
                .position(|choice| {
                    choice
                        .subject
                        .and_then(|handle| session.duel().visible_choice_entity(A, handle))
                        == Some(target)
                })
                .unwrap_or_else(|| panic!("missing strike {position} with local pick {local_pick}"))
                as u16;
            session
                .submit(A, request.request, &SessionInput::Option(index))
                .unwrap();
        }
        let Item::Spell(spell) = &session.duel().turn.priority().chain()[0].payload else {
            panic!("expected one repeated spell");
        };
        assert_eq!(spell.execution_count(), 2);
        assert_eq!(spell.paid.targets.len(), 4);
        for (group, target) in spell.paid.targets.iter().zip(wanted) {
            assert_eq!(group.objects, [target]);
        }
        assert_eq!(session.duel().resources.amount(A, energy), Some(0));
        assert_eq!(session.duel().resources.amount(A, fury), Some(0));
        settle(&mut session);
        for (target, seat) in [(local, A), (remote, B)] {
            assert_eq!(
                session.duel().world().locate(target.entity).unwrap().zone,
                zones.owned(seat, SeatZone::Trash).unwrap()
            );
        }
    }
}
