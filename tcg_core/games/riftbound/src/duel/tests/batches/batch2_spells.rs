use super::batch2_archive as archive;
use super::*;
use crate::turn::EXHAUSTED;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/major/baltimore-10k-08-nasus.json"
);
type Session<'p> = RiftboundSession<'p, Xoshiro256PlusPlus>;

fn next(session: &mut Session<'_>) -> SessionRequest {
    let SessionProgress::Choice(request) = session.advance().unwrap() else {
        panic!("expected a live request")
    };
    request
}

fn choose(session: &mut Session<'_>, request: SessionRequest, target: Option<EntityRef>) {
    let actor = request.actor;
    let view = session.observe(actor).unwrap();
    let option = view
        .candidates()
        .unwrap()
        .iter()
        .position(|action| match target {
            Some(target) => {
                action
                    .subject
                    .and_then(|handle| session.duel().visible_choice_entity(actor, handle))
                    == Some(target)
            }
            None => action.kind == PriorityActionKind::Pass as u16,
        })
        .expect("expected a legal subject or pass") as u16;
    let input = match view.choice_schema().unwrap() {
        ChoiceSchema::Option => SessionInput::Option(option),
        ChoiceSchema::Set { .. } => SessionInput::Set(vec![option]),
        other => panic!("unexpected ballot {other:?}"),
    };
    session.submit(actor, request.request, &input).unwrap();
}

fn cast(session: &mut Session<'_>, actor: SeatId, spell: EntityRef, target: Option<EntityRef>) {
    let request = next(session);
    assert_eq!(request.actor, actor);
    choose(session, request, Some(spell));
    if let Some(unit) = target {
        let request = next(session);
        assert!(matches!(
            request.phase,
            SessionPhase::Priority(PriorityPrompt::SpellTarget { .. })
        ));
        choose(session, request, Some(unit));
    }
}

fn resolve(session: &mut Session<'_>) -> SessionRequest {
    for _ in 0..8 {
        let request = next(session);
        if !matches!(
            session.duel().turn().priority().window(),
            Window::SpellPriority(_)
        ) {
            return request;
        }
        choose(session, request, None);
    }
    panic!("expected spell and any death trigger to finish");
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn acceptable_losses_resolves_each_players_own_gear_in_turn_order() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for (caster, has_a, has_b) in [(A, false, true), (A, false, false), (B, true, true)] {
        let mut duel = setup_duel(&pack, DECK);
        let zones = duel.zones();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let hand = zones.owned(caster, SeatZone::Hand).unwrap();
        let spell = place(&mut duel, "riftbound:acceptable-losses", caster, hand);
        let outside = place(&mut duel, "riftbound:cloth-armor", caster, hand);
        let first = has_a.then(|| place(&mut duel, "riftbound:cloth-armor", A, base));
        let second = has_b.then(|| place(&mut duel, "riftbound:cloth-armor", B, zones.fields[1]));
        let spared = has_b.then(|| {
            place(
                &mut duel,
                "riftbound:cloth-armor",
                B,
                zones.owned(B, SeatZone::Base).unwrap(),
            )
        });
        if caster == B {
            // B casts the Action during A's turn. The turn player still chooses first.
            place(&mut duel, "riftbound:veteran-poro", A, base);
            let command = MoveCommand {
                actor: A,
                destination: zones.fields[0],
            };
            let mut move_order = duel.prepare_move(command, session::standard_route).unwrap();
            let MoveCommit::Applied(moved) = duel
                .commit_move(&mut move_order, &[0], session::standard_route)
                .unwrap()
            else {
                panic!("expected showdown");
            };
            duel.capture_moved(moved).unwrap();
            assert!(duel.open_move_showdown(moved, false).unwrap());
            assert_eq!(submit_pass(&mut duel, A), Window::ShowdownFocus(B));
        }
        duel.resources
            .set(caster, duel.rules.runes.energy(), 1)
            .unwrap();
        let mut session = Session::new(duel);
        cast(&mut session, caster, spell, None);
        let mut request = resolve(&mut session);
        for (actor, victim, count) in [(A, first, 1), (B, second, 2)] {
            let Some(victim) = victim else {
                continue;
            };
            assert_eq!(request.actor, actor);
            assert_eq!(request.phase, SessionPhase::Effect);
            let other = if actor == A { B } else { A };
            assert!(session.observe(other).unwrap().candidates().is_none());
            let view = session.observe(actor).unwrap();
            assert_eq!(view.candidates().unwrap().len(), count);
            assert_eq!(
                view.choice_schema(),
                Some(ChoiceSchema::Set { min: 1, max: 1 })
            );
            assert!(
                session
                    .submit(other, request.request, &SessionInput::Set(vec![0]))
                    .is_err()
            );
            assert!(
                session
                    .submit(actor, request.request, &SessionInput::Set(vec![]))
                    .is_err()
            );
            choose(&mut session, request, Some(victim));
            request = next(&mut session);
            assert_eq!(
                session.duel().world().locate(victim.entity).unwrap().zone,
                zones.owned(actor, SeatZone::Trash).unwrap()
            );
        }
        assert!(session.duel().is_live(outside));
        assert!(spared.is_none_or(|gear| session.duel().is_live(gear)));
        assert_eq!(
            session.duel().world().locate(spell.entity).unwrap().zone,
            zones.owned(caster, SeatZone::Trash).unwrap()
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn siphoning_strike_counts_controlled_runes_and_channels_once_on_real_death() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for (count, immediate) in [(6, false), (7, false), (6, true)] {
        let mut duel = setup_duel(&pack, DECK);
        let zones = duel.zones();
        let runes = zones.owned(A, SeatZone::Runes).unwrap();
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let deck = zones.owned(A, SeatZone::RuneDeck).unwrap();
        let top = duel.world().members(deck).unwrap()[0];
        for _ in duel.world().members(runes).unwrap().len()..count {
            place(&mut duel, "riftbound:calm-rune", A, runes);
        }
        let spell = place(&mut duel, "riftbound:siphoning-strike", A, hand);
        let (unit, owner) = if immediate {
            ("riftbound:veteran-poro", A)
        } else {
            ("riftbound:tryndamere-barbarian", B)
        };
        let target = place(&mut duel, unit, owner, zones.fields[0]);
        duel.resources.set(A, duel.rules.runes.energy(), 4).unwrap();
        let mut session = Session::new(duel);
        cast(&mut session, A, spell, Some(target));
        resolve(&mut session);
        let duel = session.duel();
        if !immediate {
            let damage = duel.rules.combat.damage_counter();
            assert_eq!(
                duel.counter(target, damage),
                Some(if count == 7 { 7 } else { 4 })
            );
            assert_eq!(duel.world().members(runes).unwrap().len(), count);
            assert_eq!(duel.reflexive_play.queue.delayed_len(), 1);
            let mut later = duel.clone();
            let origin = Origin {
                actor: B,
                source: target,
                chain_item: None,
            };
            tcg_ir::vm::VmHost::emit(
                &mut later,
                origin,
                VmIntent::Destroy {
                    cards: vec![target],
                },
            )
            .unwrap();
            assert_eq!(later.pending_triggers().len(), 1);
            session = Session::new(later);
            resolve(&mut session);
        }
        let duel = session.duel();
        assert_eq!(duel.reflexive_play.queue.delayed_len(), 0);
        assert_eq!(
            duel.world().locate(target.entity).unwrap().zone,
            zones.owned(owner, SeatZone::Trash).unwrap()
        );
        assert_eq!(duel.world().members(runes).unwrap().len(), count + 1);
        assert_eq!(duel.world().members(runes).unwrap().last(), Some(&top));
        assert_eq!(
            duel.world()
                .resolve_entity(duel.world().bind_entity(top).unwrap())
                .unwrap()
                .orientation,
            EXHAUSTED
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn siphoning_strike_ignores_invalid_targets_reentry_and_later_turns() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, DECK);
    let zones = duel.zones();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let spell = place(&mut duel, "riftbound:siphoning-strike", A, hand);
    let target = place(
        &mut duel,
        "riftbound:tryndamere-barbarian",
        B,
        zones.fields[0],
    );
    let base = zones.owned(B, SeatZone::Base).unwrap();
    duel.resources.set(A, duel.rules.runes.energy(), 4).unwrap();
    let mut session = Session::new(duel);
    cast(&mut session, A, spell, Some(target));

    let mut invalid = session.duel().clone();
    invalid
        .relocate_units(
            B,
            [VmMoveRoute {
                entity: target,
                destination: base,
            }],
        )
        .unwrap();
    let mut invalid = Session::new(invalid);
    resolve(&mut invalid);
    assert_eq!(invalid.duel().reflexive_play.queue.delayed_len(), 0);
    assert_eq!(
        invalid
            .duel()
            .counter(target, invalid.duel().rules.combat.damage_counter()),
        Some(0)
    );

    resolve(&mut session);
    let mut later = session.duel().clone();
    later.begin_ending(A).unwrap();
    later.finish_ending().unwrap();
    assert_eq!(later.reflexive_play.queue.delayed_len(), 0);

    let mut reentry = session.duel().clone();
    let hand_kind = pack_symbol(reentry.pack, "zone", "hand").unwrap();
    reentry.return_to_owners(B, &[target], hand_kind).unwrap();
    reentry
        .entry
        .world
        .move_entity(
            target.entity,
            Location {
                zone: base,
                slot: 0,
            },
            IncarnationChange::Advance,
        )
        .unwrap();
    let returned = reentry.world().bind_entity(target.entity).unwrap();
    assert_ne!(returned, target);
    let origin = Origin {
        actor: B,
        source: returned,
        chain_item: None,
    };
    tcg_ir::vm::VmHost::emit(
        &mut reentry,
        origin,
        VmIntent::Destroy {
            cards: vec![returned],
        },
    )
    .unwrap();
    assert!(reentry.pending_triggers().is_empty());
}
