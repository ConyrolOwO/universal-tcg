//! Wave 3 real-pack regression tests driven through the public session ballot.
use super::tests::public_projection_tests;
use super::*;
use crate::{
    ballots::PriorityActionKind,
    resources::RuneDomain,
    setup::{Opening, OpeningProgress, READY},
};
use std::fs;
use tcg_core::{EntityState, random::Xoshiro256PlusPlus};
use tcg_pack::{DeckSpec, read_pack};

const A: SeatId = SeatId::new(0).unwrap();
fn candidate_archive() -> tcg_pack::game_pack::PackBytes {
    let path = std::env::var_os("TCG_RIFTBOUND_V136_PACK").expect("V136 candidate pack path");
    let bytes = fs::read(path).expect("read the V136 candidate pack");
    let mut pack = tcg_pack::game_pack::PackBytes::with_capacity(bytes.len());
    pack.extend_from_slice(&bytes);
    pack
}

fn place(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    key: &str,
    owner: SeatId,
    zone: ZoneId,
) -> EntityRef {
    let index = duel
        .pack
        .cards
        .iter()
        .position(|card| duel.pack.strings[card.card_id.to_native() as usize].as_str() == key)
        .unwrap();
    let definition = CardDefId(index as u32);
    let slot = duel.entry.world.members(zone).unwrap().len() as u16;
    let id = duel
        .entry
        .world
        .add_entity(
            EntityState {
                definition,
                owner,
                controller: owner,
                orientation: READY,
                keywords: duel.board.printed_keywords(definition).unwrap(),
                ..EntityState::default()
            },
            Location { zone, slot },
        )
        .unwrap();
    duel.entry.world.bind_entity(id).unwrap()
}

fn setup_duel<'p>(pack: &PackView<'p>, fixture: &str) -> Duel<'p, Xoshiro256PlusPlus> {
    let source: serde_json::Value = serde_json::from_str(fixture).unwrap();
    let deck: DeckSpec = serde_json::from_value(source["deck"].clone()).unwrap();
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let mut setup = Opening::new(
        pack,
        [&deck, &deck],
        Some(a),
        Xoshiro256PlusPlus::from_seed(1),
    )
    .unwrap();
    for seat in [a, b] {
        let OpeningProgress::Mulligan { actor, request_id } = setup.advance() else {
            panic!("expected mulligan")
        };
        assert_eq!(actor, seat);
        setup.submit_mulligan(seat, request_id, &[]).unwrap();
    }
    setup.finish_empty_beginning().unwrap();
    Duel::from_opening(pack, setup.into_first_main().unwrap()).unwrap()
}

type Game<'p> = Duel<'p, Xoshiro256PlusPlus>;
type Session<'p> = RiftboundSession<'p, Xoshiro256PlusPlus>;

fn zone(duel: &Game<'_>, kind: SeatZone) -> ZoneId {
    duel.zones().owned(A, kind).unwrap()
}

fn next(session: &mut Session<'_>) -> SessionRequest {
    let SessionProgress::Choice(request) = session.advance().unwrap() else {
        panic!("expected a live match")
    };
    request
}

const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/major/baltimore-10k-08-nasus.json"
);

fn funded<'p>(pack: &PackView<'p>) -> Game<'p> {
    let mut duel = setup_duel(
        pack,
        &DECK.replace("riftbound:sigil-of-the-storm", "riftbound:kinkou-temple"),
    );
    fund(&mut duel);
    duel
}

fn fund(duel: &mut Game<'_>) {
    for player in [A, B] {
        duel.resources
            .set(player, duel.rules.runes.energy(), 20)
            .unwrap();
        for color in RuneDomain::ALL {
            duel.resources
                .set(player, duel.rules.runes.power(color), 4)
                .unwrap();
        }
    }
}

fn choose(session: &mut Session<'_>, test: impl Fn(&CandidateAction) -> bool) {
    let request = next(session);
    let view = session.observe(request.actor).unwrap();
    let choices = view.candidates().unwrap();
    let index = choices
        .iter()
        .position(test)
        .unwrap_or_else(|| panic!("missing action at {request:?}: {choices:?}"))
        as u16;
    let answer = match view.choice_schema().unwrap() {
        ChoiceSchema::Option => SessionInput::Option(index),
        ChoiceSchema::Set { .. } => SessionInput::Set(vec![index]),
        other => panic!("unexpected choice {other:?}"),
    };
    session
        .submit(request.actor, request.request, &answer)
        .unwrap();
}

fn select(session: &mut Session<'_>, object: EntityRef) {
    let request = next(session);
    let handle = public_projection_tests::handle(session.duel(), request.actor, object);
    choose(session, |choice| choice.subject == Some(handle));
}

fn act(
    session: &mut Session<'_>,
    object: EntityRef,
    kind: PriorityActionKind,
    destination: Option<ZoneId>,
) {
    let request = next(session);
    let handle = public_projection_tests::handle(session.duel(), request.actor, object);
    choose(session, |choice| {
        choice.kind == kind as u16
            && choice.subject == Some(handle)
            && destination.is_none_or(|zone| choice.aux == u16::from(zone.0))
    });
}

fn pass(session: &mut Session<'_>) {
    choose(session, |choice| {
        choice.kind == PriorityActionKind::Pass as u16
    });
}

fn settle(session: &mut Session<'_>) -> SessionRequest {
    for _ in 0..24 {
        let request = next(session);
        match request.phase {
            SessionPhase::TriggerOrder => choose(session, |_| true),
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
                if matches!(
                    session.duel().turn.priority().window(),
                    Window::SpellPriority(_)
                ) =>
            {
                pass(session)
            }
            _ => return request,
        }
    }
    panic!("chain did not settle")
}

fn might(duel: &Game<'_>, source: EntityRef) -> i32 {
    duel.derived_stat(source, pack_symbol(duel.pack, "stat", "might").unwrap())
        .unwrap()
}

fn put(game: &mut Game<'_>, card: &str, seat: SeatId, location: SeatZone) -> EntityRef {
    let zone = game.zones().owned(seat, location).unwrap();
    place(game, &format!("riftbound:{card}"), seat, zone)
}

fn submit(session: &mut Session<'_>, answer: SessionInput) {
    let request = next(session);
    session
        .submit(request.actor, request.request, &answer)
        .unwrap_or_else(|err| panic!("unexpected {request:?} {answer:?}: {err}"));
}

fn candidates(session: &mut Session<'_>) -> Vec<EntityRef> {
    let actor = next(session).actor;
    session
        .observe(actor)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .filter_map(|c| c.subject)
        .map(|handle| session.duel().visible_choice_entity(actor, handle).unwrap())
        .collect()
}

fn advance_turn(game: &mut Game<'_>, player: SeatId) {
    game.begin_ending(player).unwrap();
    game.finish_ending().unwrap();
    game.awaken(false).unwrap();
    game.finish_beginning().unwrap();
    game.channel(game.turn.base_channel_limit(), 0).unwrap();
    game.draw_for_turn().unwrap();
    game.finish_draw().unwrap();
}

mod combat {
    use super::*;
    use crate::turn::EXHAUSTED;
    use tcg_ir::vm::{VmHost, VmMoveRoute};

    fn fight(g: &mut Game<'_>, attacker: SeatId) {
        let defender = if attacker == A { B } else { A };
        g.fields[0].controller = Some(defender);
        g.sync_site_controllers();
        g.open_showdown_members(
            ShowdownStart {
                battlefield: g.zones().fields[0],
                attacker,
                previous_controller: Some(defender),
                combat: true,
            },
            false,
        )
        .unwrap();
    }

    fn count(g: &Game<'_>, seat: SeatId, location: SeatZone) -> usize {
        g.world()
            .members(g.zones().owned(seat, location).unwrap())
            .unwrap()
            .len()
    }

    fn kill(g: &mut Game<'_>, cards: &[EntityRef]) {
        g.emit(
            Origin {
                chain_item: None,
                source: cards[0],
                actor: A,
            },
            VmIntent::Destroy {
                cards: cards.to_vec(),
            },
        )
        .unwrap();
    }

    fn cast(s: &mut Session<'_>, card: EntityRef, target: EntityRef) {
        act(s, card, PriorityActionKind::PlaySpell, None);
        select(s, target);
        settle(s);
    }

    #[test]
    #[ignore = "requires V136 candidate pack"]
    fn nine_tailed_fox_locks_each_attacker_when_the_role_is_assigned() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let field = g.zones().fields[0];
        put(&mut g, "nine-tailed-fox", B, SeatZone::Legend);
        let first = place(&mut g, "riftbound:combat-chef", A, field);
        let second = place(&mut g, "riftbound:veteran-poro", A, field);
        place(&mut g, "riftbound:mountain-drake", B, field);
        fight(&mut g, A);
        assert_eq!(g.pending_triggers.len(), 2);
        g.fields[0].controller = None;
        g.sync_site_controllers();
        let mut s = Session::new(g);
        settle(&mut s);
        assert_eq!(might(s.duel(), first), 4);
        assert_eq!(might(s.duel(), second), 1);
    }

    #[test]
    #[ignore = "requires V136 candidate pack"]
    fn jinx_readies_once_per_discard_group_and_does_not_observe_the_opponent() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let jinx = put(&mut g, "jinx-rebel", A, SeatZone::Base);
        g.entry
            .world
            .set_orientation(jinx.entity, EXHAUSTED)
            .unwrap();
        for seat in [B, A] {
            let one = put(&mut g, "veteran-poro", seat, SeatZone::Hand);
            let two = put(&mut g, "veteran-poro", seat, SeatZone::Hand);
            let trash = g.zones().owned(seat, SeatZone::Trash).unwrap();
            g.discard_hand_cards(seat, &[one, two], trash).unwrap();
            assert_eq!(g.pending_triggers.len(), usize::from(seat == A));
        }
        let mut s = Session::new(g);
        settle(&mut s);
        assert_eq!(
            s.duel().world().resolve_entity(jinx).unwrap().orientation,
            READY
        );
        assert_eq!(might(s.duel(), jinx), 6);
    }

    #[test]
    #[ignore = "requires V136 candidate pack"]
    fn mask_mother_only_the_discarded_copy_can_pay_for_a_friendly_target() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for pay in [false, true] {
            let mut g = funded(&pack);
            let donor = put(&mut g, "mask-mother", A, SeatZone::Hand);
            put(&mut g, "mask-mother", A, SeatZone::Trash);
            let unit = put(&mut g, "veteran-poro", A, SeatZone::Base);
            put(&mut g, "veteran-poro", B, SeatZone::Base);
            let trash = zone(&g, SeatZone::Trash);
            g.discard_hand_cards(A, &[donor], trash).unwrap();
            assert_eq!(g.pending_triggers.len(), 1);
            let mut s = Session::new(g);
            settle(&mut s);
            choose(&mut s, |choice| {
                choice.kind
                    == if pay {
                        PAY_TRIGGER_FEE
                    } else {
                        SKIP_TRIGGER_FEE
                    }
            });
            if pay {
                assert_eq!(candidates(&mut s), [unit]);
                select(&mut s, unit);
            }
            settle(&mut s);
            assert_eq!(might(s.duel(), unit), if pay { 4 } else { 2 });
            assert_eq!(
                s.duel().resources.amount(A, s.duel().rules.runes.energy()),
                Some(20 - u32::from(pay))
            );
        }
    }

    #[test]
    #[ignore = "requires V136 candidate pack"]
    fn disintegrate_only_draws_for_its_own_lethal_damage() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for (target, lethal) in [
            ("riftbound:veteran-poro", true),
            ("riftbound:combat-chef", false),
        ] {
            let mut g = funded(&pack);
            let field = g.zones().fields[0];
            let unit = place(&mut g, target, B, field);
            let spell = put(&mut g, "disintegrate", A, SeatZone::Hand);
            let other = put(&mut g, "disintegrate", A, SeatZone::Hand);
            let before = count(&g, A, SeatZone::Hand);
            let mut s = Session::new(g);
            cast(&mut s, spell, unit);
            assert_eq!(
                count(s.duel(), A, SeatZone::Hand),
                before - 1 + usize::from(lethal)
            );
            if !lethal {
                assert_eq!(
                    s.duel()
                        .counter(unit, s.duel().rules.combat.damage_counter()),
                    Some(3)
                );
                cast(&mut s, other, unit);
                assert_eq!(count(s.duel(), A, SeatZone::Hand), before - 1);
            }
            assert!(!s.duel().is_live(unit));
        }
    }

    #[test]
    #[ignore = "requires V136 candidate pack"]
    fn noxian_guillotine_waits_for_real_damage_unless_legion_is_active() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for legion in [true, false] {
            let mut g = funded(&pack);
            let field = g.zones().fields[0];
            let victim = place(&mut g, "riftbound:mountain-drake", B, field);
            let other = place(&mut g, "riftbound:mountain-drake", B, field);
            let kill = put(&mut g, "noxian-guillotine", A, SeatZone::Hand);
            let hit = put(&mut g, "disintegrate", A, SeatZone::Hand);
            let unrelated = put(&mut g, "disintegrate", A, SeatZone::Hand);
            let mut s = Session::new(g);
            if legion {
                cast(&mut s, unrelated, other);
            }
            cast(&mut s, kill, victim);
            assert_eq!(s.duel().is_live(victim), !legion);
            if !legion {
                cast(&mut s, unrelated, other);
                assert!(s.duel().is_live(victim));
                cast(&mut s, hit, victim);
                assert!(!s.duel().is_live(victim));
            }
            assert!(s.duel().is_live(other));
        }
    }

    #[test]
    #[ignore = "requires V136 candidate pack"]
    fn detonation_amplifier_observes_only_allied_deathknells_at_its_own_site() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for (same, seat, expected) in [(true, A, 2), (false, A, 1), (true, B, 1)] {
            let mut g = funded(&pack);
            let [field, other] = g.zones().fields;
            let gear = place(
                &mut g,
                "riftbound:detonation-amplifier",
                A,
                if same { field } else { other },
            );
            let bomb = place(&mut g, "riftbound:bomb", seat, field);
            let victim = place(
                &mut g,
                "riftbound:mountain-drake",
                if seat == A { B } else { A },
                field,
            );
            kill(&mut g, &[gear, bomb]);
            assert_eq!(g.pending_triggers.len(), expected);
            let mut s = Session::new(g);
            for _ in 0..expected {
                settle(&mut s);
                select(&mut s, victim);
            }
            settle(&mut s);
            assert_eq!(
                s.duel()
                    .counter(victim, s.duel().rules.combat.damage_counter()),
                Some(2 * expected as i32)
            );
        }
    }

    #[test]
    #[ignore = "requires V136 candidate pack"]
    fn detonation_amplifier_cannot_pay_with_itself_and_draws_only_on_resolution() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let field = g.zones().fields[0];
        let gear = put(&mut g, "detonation-amplifier", A, SeatZone::Hand);
        let donor = put(&mut g, "veteran-poro", A, SeatZone::Base);
        put(&mut g, "veteran-poro", B, SeatZone::Base);
        let before = count(&g, A, SeatZone::Hand);
        let mut s = Session::new(g);
        act(&mut s, gear, PriorityActionKind::PlayGear, Some(field));
        settle(&mut s);
        choose(&mut s, |a| a.kind == PAY_TRIGGER_FEE);
        assert_eq!(candidates(&mut s), [donor]);
        select(&mut s, donor);
        assert!(!s.duel().is_live(donor));
        assert_eq!(count(s.duel(), A, SeatZone::Hand), before - 1);
        settle(&mut s);
        assert_eq!(count(s.duel(), A, SeatZone::Hand), before);
    }

    #[test]
    #[ignore = "requires V136 candidate pack"]
    fn storm_raptor_reads_stun_and_location_before_death() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for (stun, seat, same, expected) in [
            (true, B, true, 1),
            (false, B, true, 0),
            (true, A, true, 0),
            (true, B, false, 0),
        ] {
            let mut g = funded(&pack);
            let [field, other] = g.zones().fields;
            place(&mut g, "riftbound:storm-raptor", A, field);
            let victim = place(
                &mut g,
                "riftbound:veteran-poro",
                seat,
                if same { field } else { other },
            );
            if stun {
                let spell = put(&mut g, "rune-prison", A, SeatZone::Hand);
                let mut s = Session::new(g);
                cast(&mut s, spell, victim);
                g = s.duel().clone();
                g.invalidate_priority_ballot();
                assert_eq!(g.can_assign_combat_damage(victim), Some(false));
            }
            let before = count(&g, A, SeatZone::Hand);
            kill(&mut g, &[victim]);
            assert_eq!(g.pending_triggers.len(), expected);
            let mut s = Session::new(g);
            settle(&mut s);
            assert_eq!(count(s.duel(), A, SeatZone::Hand), before + expected);
        }
    }

    #[test]
    #[ignore = "requires V136 candidate pack"]
    fn radiant_dawn_observes_one_stun_and_mistfall_readies_the_buffed_ally_after_payment() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let field = g.zones().fields[0];
        put(&mut g, "radiant-dawn", A, SeatZone::Legend);
        let gear = put(&mut g, "mistfall", A, SeatZone::Base);
        let ally = put(&mut g, "veteran-poro", A, SeatZone::Base);
        let enemy = place(&mut g, "riftbound:veteran-poro", B, field);
        g.entry
            .world
            .set_orientation(ally.entity, EXHAUSTED)
            .unwrap();
        let spell = put(&mut g, "zenith-blade", A, SeatZone::Hand);
        let mut s = Session::new(g);
        act(&mut s, spell, PriorityActionKind::PlaySpell, None);
        select(&mut s, enemy);
        choose(&mut s, |c| c.subject.is_none());
        settle(&mut s);
        assert_eq!(candidates(&mut s), [ally]);
        select(&mut s, ally);
        settle(&mut s);
        assert_eq!(might(s.duel(), ally), 3);
        assert_eq!(
            s.duel().world().resolve_entity(ally).unwrap().orientation,
            EXHAUSTED
        );
        choose(&mut s, |c| c.kind == PAY_TRIGGER_FEE);
        settle(&mut s);
        assert_eq!(
            s.duel().world().resolve_entity(gear).unwrap().orientation,
            EXHAUSTED
        );
        assert_eq!(
            s.duel().world().resolve_entity(ally).unwrap().orientation,
            READY
        );
        assert!(s.duel().pending_triggers.is_empty());
    }

    #[test]
    #[ignore = "requires V136 candidate pack"]
    fn vex_follows_only_enemy_stuns_at_battlefields_and_can_decline() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for (at_site, accept) in [(true, true), (true, false), (false, false)] {
            let mut g = funded(&pack);
            let field = g.zones().fields[0];
            let base = zone(&g, SeatZone::Base);
            let vex = put(&mut g, "vex-mocking", A, SeatZone::Base);
            let enemy = if at_site {
                place(&mut g, "riftbound:veteran-poro", B, field)
            } else {
                put(&mut g, "veteran-poro", B, SeatZone::Base)
            };
            let spell = put(&mut g, "rune-prison", A, SeatZone::Hand);
            let mut s = Session::new(g);
            cast(&mut s, spell, enemy);
            if at_site {
                submit(&mut s, SessionInput::Option(u16::from(!accept)));
                settle(&mut s);
            }
            assert_eq!(
                s.duel().entity_zone(vex),
                Some(if accept { field } else { base })
            );
        }
    }

    #[test]
    #[ignore = "requires V136 candidate pack"]
    fn volibear_checks_actor_not_mover_controller_and_draws_once_per_group() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for (actor, same, expected) in [(B, false, 1), (B, true, 0), (A, false, 0)] {
            let mut g = funded(&pack);
            let [field, other] = g.zones().fields;
            place(&mut g, "riftbound:volibear-imposing", A, field);
            let one = put(&mut g, "veteran-poro", A, SeatZone::Base);
            let two = put(&mut g, "veteran-poro", A, SeatZone::Base);
            let before = count(&g, A, SeatZone::Hand);
            g.relocate_units(
                actor,
                [one, two].map(|entity| VmMoveRoute {
                    entity,
                    destination: if same { field } else { other },
                }),
            )
            .unwrap();
            assert_eq!(g.pending_triggers.len(), expected);
            let mut s = Session::new(g);
            settle(&mut s);
            assert_eq!(count(s.duel(), A, SeatZone::Hand), before + expected);
        }
    }

    #[test]
    #[ignore = "requires V136 candidate pack"]
    fn blade_twirler_burns_for_the_chosen_player_only_on_the_first_move() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for player in [A, B] {
            let mut g = funded(&pack);
            let field = g.zones().fields[0];
            let base = zone(&g, SeatZone::Base);
            let mover = put(&mut g, "blade-twirler", A, SeatZone::Base);
            let before = count(&g, player, SeatZone::Trash);
            g.relocate_units(
                A,
                [VmMoveRoute {
                    entity: mover,
                    destination: field,
                }],
            )
            .unwrap();
            assert_eq!(g.pending_triggers.len(), 1);
            g.relocate_units(
                A,
                [VmMoveRoute {
                    entity: mover,
                    destination: base,
                }],
            )
            .unwrap();
            assert_eq!(g.pending_triggers.len(), 1);
            let mut s = Session::new(g);
            settle(&mut s);
            choose(&mut s, |c| c.aux == u16::from(player.index()));
            settle(&mut s);
            assert_eq!(count(s.duel(), player, SeatZone::Trash), before + 1);
        }
    }

    #[test]
    #[ignore = "requires V136 candidate pack"]
    fn karma_triggers_for_vision_recycle_but_not_keep() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for recycle in [false, true] {
            let mut g = funded(&pack);
            let base = zone(&g, SeatZone::Base);
            let karma = put(&mut g, "karma-channeler", A, SeatZone::Hand);
            let ally = put(&mut g, "veteran-poro", A, SeatZone::Base);
            let mut s = Session::new(g);
            act(&mut s, karma, PriorityActionKind::PlayUnit, Some(base));
            settle(&mut s);
            choose(&mut s, |c| {
                c.kind
                    == if recycle {
                        crate::predict::PredictActionKind::Recycle as u16
                    } else {
                        crate::predict::PredictActionKind::Keep as u16
                    }
            });
            settle(&mut s);
            if recycle {
                select(&mut s, ally);
                settle(&mut s);
            }
            assert_eq!(might(s.duel(), ally), 2 + i32::from(recycle));
        }
    }

    #[test]
    #[ignore = "requires V136 candidate pack"]
    fn karma_counts_each_owners_recycled_cards_as_a_single_group() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let karma = put(&mut g, "karma-channeler", A, SeatZone::Base);
        let deck = pack_symbol(g.pack, "zone", "deck").unwrap();
        for seat in [B, A] {
            let one = put(&mut g, "veteran-poro", seat, SeatZone::Trash);
            let two = put(&mut g, "veteran-poro", seat, SeatZone::Trash);
            g.return_to_owners(B, &[one, two], deck).unwrap();
            assert_eq!(g.pending_triggers.len(), usize::from(seat == A));
        }
        let mut s = Session::new(g);
        select(&mut s, karma);
        settle(&mut s);
        assert_eq!(might(s.duel(), karma), 7);
    }

    #[test]
    #[ignore = "requires V136 candidate pack"]
    fn trapping_grounds_requires_three_excess_and_allows_a_legal_bird_destination() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for (foe, eligible) in [
            ("riftbound:apprentice-mage", false),
            ("riftbound:veteran-poro", true),
        ] {
            let mut entry = funded(&pack).entry;
            let selected = &mut entry.battlefields[0];
            selected.definition = CardDefId(
                pack.body
                    .cards
                    .iter()
                    .position(|c| {
                        pack.body.strings[c.card_id.to_native() as usize].as_str()
                            == "riftbound:trapping-grounds"
                    })
                    .unwrap() as u32,
            );
            entry
                .world
                .set_definition(selected.card.entity, selected.definition)
                .unwrap();
            let mut g = Duel::from_opening(&pack, entry).unwrap();
            fund(&mut g);
            let field = g.zones().fields[0];
            let base = zone(&g, SeatZone::Base);
            place(&mut g, "riftbound:combat-chef", A, field);
            place(&mut g, foe, B, field);
            fight(&mut g, A);
            let mut s = Session::new(g);
            pass(&mut s);
            pass(&mut s);
            let phase = settle(&mut s).phase;
            assert_eq!(
                matches!(
                    phase,
                    SessionPhase::Priority(PriorityPrompt::TokenDestination { .. })
                ),
                eligible
            );
            if eligible {
                choose(&mut s, |a| a.aux == u16::from(base.0));
                settle(&mut s);
                let g = s.duel();
                let bird = g.zone_members(base).unwrap()[0];
                assert_eq!(might(g, bird), 1);
                assert_eq!(
                    g.has_keyword(bird, pack_symbol(g.pack, "keyword", "Deflect").unwrap()),
                    Some(true)
                );
            }
        }
    }

    #[test]
    #[ignore = "requires V136 candidate pack"]
    fn sivir_preserves_assigned_excess_after_the_attack_ends() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for (foe, eligible) in [
            ("riftbound:apprentice-mage", false),
            ("riftbound:veteran-poro", true),
        ] {
            let mut g = funded(&pack);
            let field = g.zones().fields[0];
            place(&mut g, "riftbound:sivir-ambitious", A, field);
            place(&mut g, foe, B, field);
            let target = put(&mut g, "mountain-drake", B, SeatZone::Base);
            fight(&mut g, A);
            let mut s = Session::new(g);
            pass(&mut s);
            pass(&mut s);
            let phase = settle(&mut s).phase;
            assert_eq!(
                matches!(
                    phase,
                    SessionPhase::Priority(PriorityPrompt::TriggerTarget(_))
                ),
                eligible
            );
            if eligible {
                submit(&mut s, SessionInput::Option(0));
                select(&mut s, target);
                settle(&mut s);
            }
            assert_eq!(
                s.duel()
                    .counter(target, s.duel().rules.combat.damage_counter()),
                Some(if eligible { 5 } else { 0 })
            );
        }
    }

    #[test]
    #[ignore = "requires V136 candidate pack"]
    fn minefield_redeploys_only_the_destroyed_bombs_to_one_battlefield_at_ending() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let [field, other] = g.zones().fields;
        let one = place(&mut g, "riftbound:bomb", A, field);
        let two = place(&mut g, "riftbound:bomb", A, other);
        let enemy = place(&mut g, "riftbound:bomb", B, field);
        let spell = put(&mut g, "hexplosive-minefield", A, SeatZone::Hand);
        let mut s = Session::new(g);
        act(&mut s, spell, PriorityActionKind::PlaySpell, None);
        let offered = candidates(&mut s);
        assert_eq!(offered.len(), 2);
        assert!(offered.contains(&one) && offered.contains(&two));
        submit(&mut s, SessionInput::Set(vec![0, 1]));
        settle(&mut s);
        let mut g = s.duel().clone();
        g.invalidate_priority_ballot();
        assert!(!g.is_live(one) && !g.is_live(two) && g.is_live(enemy));
        g.begin_ending(A).unwrap();
        let mut s = Session::new(g);
        settle(&mut s);
        choose(&mut s, |c| c.aux == u16::from(other.0));
        settle(&mut s);
        let placed = s.duel().zone_members(other).unwrap();
        assert_eq!(placed.len(), 2);
        assert!(
            placed
                .iter()
                .all(|&card| s.duel().is_token(card) == Some(true)
                    && s.duel().controller(card) == Some(A))
        );
    }
}

mod abilities {
    use super::*;
    use crate::turn::EXHAUSTED;
    use tcg_ir::vm::VmHost;
    fn counter(g: &Game<'_>, unit: EntityRef, name: &str) -> i32 {
        g.counter(unit, pack_symbol(g.pack, "counter", name).unwrap())
            .unwrap()
    }
    fn pose(g: &Game<'_>, unit: EntityRef) -> u8 {
        g.world().resolve_entity(unit).unwrap().orientation
    }
    fn kill(g: &mut Game<'_>, source: EntityRef, target: EntityRef) -> HostStep<VmOutcome> {
        g.emit(
            Origin {
                actor: A,
                source,
                chain_item: None,
            },
            VmIntent::Destroy {
                cards: vec![target],
            },
        )
        .unwrap()
    }
    fn fight(g: &mut Game<'_>, attacker: SeatId) {
        let defender = if attacker == A { B } else { A };
        g.fields[0].controller = Some(defender);
        g.sync_site_controllers();
        g.open_showdown_members(
            ShowdownStart {
                battlefield: g.zones().fields[0],
                attacker,
                previous_controller: Some(defender),
                combat: true,
            },
            false,
        )
        .unwrap();
    }
    fn site<'p>(pack: &PackView<'p>, name: &str) -> Game<'p> {
        let mut entry = setup_duel(pack, DECK).entry;
        let site = &mut entry.battlefields[0];
        site.definition = CardDefId(
            pack.body
                .cards
                .iter()
                .position(|c| pack.body.strings[c.card_id.to_native() as usize].as_str() == name)
                .unwrap() as u32,
        );
        entry
            .world
            .set_definition(site.card.entity, site.definition)
            .unwrap();
        let mut g = Duel::from_opening(pack, entry).unwrap();
        fund(&mut g);
        g
    }
    fn buff(g: &mut Game<'_>, target: EntityRef) {
        g.add_counters(
            Origin {
                actor: A,
                source: target,
                chain_item: None,
            },
            &[target],
            pack_symbol(g.pack, "counter", "buff").unwrap(),
            1,
        )
        .unwrap();
    }
    fn spell(s: &mut Session<'_>, card: EntityRef, target: EntityRef) {
        act(s, card, PriorityActionKind::PlaySpell, None);
        select(s, target);
        settle(s);
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn inventor_rebinds_exhaust_and_self_effects_without_copying_other_costs() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let recipient = put(&mut g, "heimerdinger-inventor", A, SeatZone::Base);
        let donor = put(&mut g, "lee-sin-ascetic", A, SeatZone::Base);
        put(&mut g, "vi-hotheaded", A, SeatZone::Base);
        put(&mut g, "ravenborn-tome", B, SeatZone::Base);
        g.entry
            .world
            .set_orientation(donor.entity, EXHAUSTED)
            .unwrap();
        assert_eq!(
            g.discover_gear_activations(A)
                .unwrap()
                .iter()
                .filter(|opt| opt.source == recipient)
                .count(),
            1
        );
        let mut s = Session::new(g);
        act(&mut s, recipient, PriorityActionKind::ActivateGear, None);
        settle(&mut s);
        assert_eq!(pose(s.duel(), recipient), EXHAUSTED);
        assert_eq!(counter(s.duel(), recipient, "buff"), 1);
        assert_eq!(counter(s.duel(), donor, "buff"), 0);
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn inventor_uses_the_chosen_gear_or_legend_immediate_credit() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for (slug, location, resource) in [
            ("energy-conduit", SeatZone::Base, "energy"),
            ("daughter-of-the-void", SeatZone::Legend, "power_spell"),
        ] {
            let mut g = funded(&pack);
            let recipient = put(&mut g, "heimerdinger-inventor", A, SeatZone::Base);
            let donor = put(&mut g, slug, A, location);
            let id = tcg_core::play::ResourceId(
                pack_symbol(g.pack, "resource", resource).unwrap() as u8
            );
            let before = g.resources.amount(A, id).unwrap();
            g.entry
                .world
                .set_orientation(donor.entity, EXHAUSTED)
                .unwrap();
            let mut s = Session::new(g);
            let actor = next(&mut s).actor;
            let source = public_projection_tests::handle(s.duel(), actor, recipient);
            let provider = public_projection_tests::handle(s.duel(), actor, donor);
            choose(&mut s, |choice| {
                choice.kind == crate::legend_resources::LEGEND_RESOURCE_ACTION
                    && choice.subject == Some(source)
                    && choice.target == Some(provider)
            });
            assert_eq!(pose(s.duel(), recipient), EXHAUSTED);
            assert_eq!(s.duel().resources.amount(A, id), Some(before + 1));
        }
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn highlander_recalls_once_and_preserves_the_incarnation() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let field = g.zones().fields[0];
        let unit = place(&mut g, "riftbound:mountain-drake", A, field);
        let card = put(&mut g, "highlander", A, SeatZone::Hand);
        let mut s = Session::new(g);
        spell(&mut s, card, unit);
        let mut g = s.duel().clone();
        g.facts
            .set_counter(unit, pack_symbol(g.pack, "counter", "damage").unwrap(), 1);
        kill(&mut g, unit, unit);
        assert_eq!(g.entity_zone(unit), Some(zone(&g, SeatZone::Base)));
        assert_eq!(counter(&g, unit, "damage"), 0);
        assert_eq!(pose(&g, unit), EXHAUSTED);
        kill(&mut g, unit, unit);
        assert!(!g.is_live(unit));
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn soraka_saves_only_other_weaker_neighbors_and_is_last() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let field = g.zones().fields[0];
        let healer = place(&mut g, "riftbound:soraka-wanderer", A, field);
        let weak = place(&mut g, "riftbound:daring-poro", A, field);
        let strong = place(&mut g, "riftbound:mountain-drake", A, field);
        let enemy = place(&mut g, "riftbound:daring-poro", B, field);
        assert_eq!(
            g.has_keyword(healer, pack_symbol(g.pack, "keyword", "Backline").unwrap()),
            Some(true)
        );
        kill(&mut g, healer, weak);
        assert_eq!(g.entity_zone(weak), Some(zone(&g, SeatZone::Base)));
        assert_eq!(pose(&g, weak), EXHAUSTED);
        kill(&mut g, healer, strong);
        kill(&mut g, healer, enemy);
        assert!(!g.is_live(strong));
        assert!(!g.is_live(enemy));
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn altar_offers_paid_recall_only_during_local_combat() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = site(&pack, "riftbound:altar-of-blood");
        let field = g.zones().fields[0];
        let ally = place(&mut g, "riftbound:daring-poro", A, field);
        let enemy = place(&mut g, "riftbound:mountain-drake", B, field);
        let mut before = g.clone();
        kill(&mut before, enemy, ally);
        assert!(!before.is_live(ally));
        fight(&mut g, A);
        assert!(matches!(
            kill(&mut g, enemy, ally),
            HostStep::NeedChoice { .. }
        ));
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn piltovan_forge_counts_free_gear_activations_before_the_next_quote() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = site(&pack, "riftbound:piltovan-forge");
        g.fields[0].controller = Some(A);
        g.sync_site_controllers();
        let tome = put(&mut g, "ravenborn-tome", A, SeatZone::Base);
        let gear = put(&mut g, "baited-hook", A, SeatZone::Base);
        put(&mut g, "daring-poro", A, SeatZone::Base);
        let quote = |g: &Game<'_>| {
            g.discover_gear_activations(A)
                .unwrap()
                .into_iter()
                .find(|o| o.source == gear)
                .unwrap()
                .energy
        };
        assert_eq!(quote(&g), 0);
        let mut s = Session::new(g);
        act(&mut s, tome, PriorityActionKind::ActivateGear, None);
        settle(&mut s);
        assert_eq!(quote(s.duel()), 1);
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn purifier_grants_one_assault_per_attached_equipment() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        put(&mut g, "purifier", A, SeatZone::Legend);
        let unit = put(&mut g, "daring-poro", A, SeatZone::Base);
        let relation = pack_symbol(g.pack, "relation", "attached").unwrap();
        let assault = pack_symbol(g.pack, "keyword", "Assault").unwrap();
        let gear = put(&mut g, "b-f-sword", A, SeatZone::Base);
        let other = put(&mut g, "cloth-armor", A, SeatZone::Base);
        g.facts.set_relation(relation, gear, unit, true);
        g.facts.set_relation(relation, other, unit, true);
        assert_eq!(g.view().extra_keyword_amount(unit, assault), Some(2));
        g.facts.set_relation(relation, gear, unit, false);
        assert_eq!(g.view().extra_keyword_amount(unit, assault), Some(1));
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn annie_adds_to_effect_damage_only_for_her_controller() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for owner in [A, B] {
            let mut g = funded(&pack);
            put(&mut g, "annie-fiery", owner, SeatZone::Base);
            let field = g.zones().fields[0];
            let victim = place(&mut g, "riftbound:mountain-drake", B, field);
            let card = put(&mut g, "void-seeker", A, SeatZone::Hand);
            let mut s = Session::new(g);
            spell(&mut s, card, victim);
            assert_eq!(
                counter(s.duel(), victim, "damage"),
                4 + i32::from(owner == A)
            );
        }
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn soul_shepherd_restricts_its_aura_to_friendly_tokens() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let token = put(&mut g, "recruit", A, SeatZone::Base);
        let other = put(&mut g, "recruit", B, SeatZone::Base);
        let card = put(&mut g, "daring-poro", A, SeatZone::Base);
        let before = [token, other, card].map(|u| might(&g, u));
        put(&mut g, "soul-shepherd", A, SeatZone::Base);
        assert_eq!(
            [token, other, card].map(|u| might(&g, u)),
            [before[0] + 1, before[1], before[2]]
        );
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn alpha_wildclaw_rechecks_neighbors_on_each_target_query() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let wolf = put(&mut g, "alpha-wildclaw", A, SeatZone::Base);
        let other = put(&mut g, "daring-poro", A, SeatZone::Base);
        let source = put(&mut g, "void-seeker", B, SeatZone::Hand);
        assert!(g.view().allows_target(B, source, wolf));
        assert!(!g.view().allows_target(B, source, other));
        assert!(g.view().allows_target(A, source, other));
        kill(&mut g, other, wolf);
        assert!(g.view().allows_target(B, source, other));
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn lee_sin_stacks_buffs_and_spends_only_one_at_a_time() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let lee = put(&mut g, "lee-sin-ascetic", A, SeatZone::Base);
        let initial = might(&g, lee);
        buff(&mut g, lee);
        let mut s = Session::new(g);
        act(&mut s, lee, PriorityActionKind::ActivateGear, None);
        settle(&mut s);
        let mut g = s.duel().clone();
        assert_eq!(counter(&g, lee, "buff"), 2);
        assert_eq!(might(&g, lee), initial + 2);
        g.spend_unit_buff(lee).unwrap();
        assert_eq!(counter(&g, lee, "buff"), 1);
        assert_eq!(might(&g, lee), initial + 1);
        g.spend_unit_buff(lee).unwrap();
        assert_eq!(might(&g, lee), initial);
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn spirit_refuge_buffs_one_and_preserves_existing_deflect() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let unit = put(&mut g, "daring-poro", A, SeatZone::Base);
        let deflected = put(&mut g, "vi-hotheaded", A, SeatZone::Base);
        buff(&mut g, deflected);
        let card = put(&mut g, "spirit-s-refuge", A, SeatZone::Hand);
        let mut s = Session::new(g);
        act(&mut s, card, PriorityActionKind::PlayGear, None);
        settle(&mut s);
        select(&mut s, unit);
        settle(&mut s);
        let g = s.duel();
        assert_eq!(counter(g, unit, "buff"), 1);
        let deflect = pack_symbol(g.pack, "keyword", "Deflect").unwrap();
        assert_eq!(g.view().effective_deflect(unit, deflect), Some(1));
        assert_eq!(g.has_keyword(deflected, deflect), Some(true));
        assert_eq!(g.view().extra_keyword_amount(deflected, deflect), Some(0));
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn vi_doubles_current_might_as_a_fixed_delta() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let vi = put(&mut g, "vi-hotheaded", A, SeatZone::Base);
        let initial = might(&g, vi);
        let mut s = Session::new(g);
        act(&mut s, vi, PriorityActionKind::ActivateGear, None);
        settle(&mut s);
        let mut g = s.duel().clone();
        assert_eq!(might(&g, vi), initial * 2);
        buff(&mut g, vi);
        assert_eq!(might(&g, vi), initial * 2 + 1);
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn dominus_grants_a_payable_ready_ability_until_end_of_turn() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let card = put(&mut g, "dominus", A, SeatZone::Hand);
        let target = put(&mut g, "daring-poro", A, SeatZone::Base);
        let initial = might(&g, target);
        g.entry
            .world
            .set_orientation(target.entity, EXHAUSTED)
            .unwrap();
        let mut s = Session::new(g);
        spell(&mut s, card, target);
        assert_eq!(might(s.duel(), target), initial * 2);
        act(&mut s, target, PriorityActionKind::ActivateGear, None);
        settle(&mut s);
        assert_eq!(pose(s.duel(), target), READY);
        let mut g = s.duel().clone();
        advance_turn(&mut g, A);
        assert!(g.facts.granted_activations.is_empty());
        assert_eq!(might(&g, target), initial);
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn gangplank_only_substitutes_a_chosen_effect_while_empowered() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for powered in [false, true] {
            let mut g = funded(&pack);
            let unit = put(&mut g, "gangplank-naval", A, SeatZone::Base);
            let amount = might(&g, unit);
            let card = put(&mut g, "rune-prison", A, SeatZone::Hand);
            let mut s = Session::new(g);
            if powered {
                act(&mut s, unit, PriorityActionKind::ActivateGear, None);
                settle(&mut s);
            }
            spell(&mut s, card, unit);
            assert_eq!(s.duel().can_assign_combat_damage(unit), Some(powered));
            assert_eq!(might(s.duel(), unit), amount + 3 * i32::from(powered));
        }
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn a_replaced_return_compares_against_current_might() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let source = put(&mut g, "transpositionist", A, SeatZone::Base);
        let unit = put(&mut g, "gangplank-naval", A, SeatZone::Base);
        let equal = put(&mut g, "gangplank-naval", A, SeatZone::Hand);
        let larger = put(&mut g, "mountain-drake", A, SeatZone::Hand);
        let mut s = Session::new(g);
        act(&mut s, unit, PriorityActionKind::ActivateGear, None);
        settle(&mut s);
        act(&mut s, source, PriorityActionKind::ActivateGear, None);
        select(&mut s, unit);
        settle(&mut s);
        assert_eq!(might(s.duel(), unit), 9);
        let options = candidates(&mut s);
        assert!(options.contains(&equal));
        assert!(!options.contains(&larger));
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn warwick_enters_ready_and_kills_only_damaged_local_enemies() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let unit = put(&mut g, "warwick-hunter", A, SeatZone::Hand);
        let base = zone(&g, SeatZone::Base);
        let mut s = Session::new(g);
        act(&mut s, unit, PriorityActionKind::PlayUnit, Some(base));
        settle(&mut s);
        let g = s.duel();
        assert_eq!(pose(g, g.world().bind_entity(unit.entity).unwrap()), READY);
        let mut g = funded(&pack);
        let field = g.zones().fields[0];
        place(&mut g, "riftbound:warwick-hunter", A, field);
        let weak = place(&mut g, "riftbound:mountain-drake", B, field);
        let strong = place(&mut g, "riftbound:mountain-drake", B, field);
        g.facts
            .set_counter(weak, pack_symbol(g.pack, "counter", "damage").unwrap(), 1);
        fight(&mut g, A);
        let mut s = Session::new(g);
        settle(&mut s);
        assert!(!s.duel().is_live(weak));
        assert!(s.duel().is_live(strong));
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn kha_zix_pays_experience_before_striking() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let xp = tcg_core::play::ResourceId(
            pack_symbol(g.pack, "resource", "experience").unwrap() as u8
        );
        g.resources.set(A, xp, 3).unwrap();
        let field = g.zones().fields[0];
        let unit = place(&mut g, "riftbound:kha-zix-evolving-hunter", A, field);
        let enemy = place(&mut g, "riftbound:mountain-drake", B, field);
        let amount = might(&g, unit);
        fight(&mut g, A);
        let mut s = Session::new(g);
        settle(&mut s);
        choose(&mut s, |a| a.kind == trigger_fee::PAY_TRIGGER_FEE);
        select(&mut s, enemy);
        settle(&mut s);
        assert_eq!(s.duel().resources.amount(A, xp), Some(0));
        assert_eq!(counter(s.duel(), enemy, "damage"), amount);
    }
}

mod play_cards {
    use super::*;
    fn damage(g: &Game<'_>, target: EntityRef) -> i32 {
        g.counter(target, g.rules.combat.damage_counter()).unwrap()
    }
    fn prefix(game: &mut Game<'_>, seat: SeatId, cards: &[&str]) -> Vec<EntityRef> {
        let deck = game.zones().owned(seat, SeatZone::Deck).unwrap();
        for card in game.zone_members(deck).unwrap() {
            game.entry.world.retire_entity(card).unwrap();
        }
        cards
            .iter()
            .map(|&name| put(game, name, seat, SeatZone::Deck))
            .collect()
    }
    fn at(game: &Game<'_>, card: EntityRef) -> ZoneId {
        game.world().locate(card.entity).unwrap().zone
    }

    fn decide(s: &mut Session<'_>, yes: bool) {
        submit(s, SessionInput::Set(if yes { vec![0] } else { vec![] }));
        settle(s);
    }
    fn destination(s: &mut Session<'_>) {
        let base = zone(s.duel(), SeatZone::Base);
        choose(s, |a| {
            a.kind == SELECT_INSTRUCTED_UNIT_DESTINATION && a.aux == u16::from(base.0)
        });
        settle(s);
    }

    fn fight(g: &mut Game<'_>, attacker: SeatId) {
        let defender = if attacker == A { B } else { A };
        g.fields[0].controller = Some(defender);
        g.sync_site_controllers();
        g.open_showdown_members(
            ShowdownStart {
                battlefield: g.zones().fields[0],
                attacker,
                previous_controller: Some(defender),
                combat: true,
            },
            false,
        )
        .unwrap();
    }

    #[test]
    #[ignore = "requires Phase B pack"]
    fn keeper_chooses_return_position_as_owner() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for bottom in [false, true] {
            let mut g = funded(&pack);
            let site = g.zones().fields[0];
            let spell = put(&mut g, "keeper-s-verdict", A, SeatZone::Hand);
            let victim = place(&mut g, "riftbound:daring-poro", B, site);
            let deck = g.zones().owned(B, SeatZone::Deck).unwrap();
            let mut s = Session::new(g);
            select(&mut s, spell);
            select(&mut s, victim);
            assert_eq!(settle(&mut s).actor, B);
            submit(&mut s, SessionInput::Option(u16::from(bottom)));
            settle(&mut s);
            let cards = s.duel().world().members(deck).unwrap();
            assert_eq!(
                if bottom { cards.last() } else { cards.first() },
                Some(&victim.entity)
            );
        }
    }

    #[test]
    #[ignore = "requires Phase B pack"]
    fn portal_rescue_returns_to_owners_base_for_free() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let site = g.zones().fields[0];
        let spell = put(&mut g, "portal-rescue", A, SeatZone::Hand);
        let unit = place(&mut g, "riftbound:mountain-drake", B, site);
        g.entry.world.set_controller(unit.entity, A).unwrap();
        g.resources.set(B, g.rules.runes.energy(), 0).unwrap();
        let mut s = Session::new(g);
        select(&mut s, spell);
        select(&mut s, unit);
        assert_eq!(settle(&mut s).actor, B);
        choose(&mut s, |c| c.kind == SELECT_INSTRUCTED_UNIT_DESTINATION);
        settle(&mut s);
        assert_eq!(
            at(s.duel(), unit),
            s.duel().zones().owned(B, SeatZone::Base).unwrap()
        );
    }

    #[test]
    #[ignore = "requires Phase B pack"]
    fn rally_recruits_only_at_occupied_enemy_field() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let site = g.zones().fields[0];
        g.fields[0].controller = Some(B);
        g.fields[1].controller = Some(B);
        g.sync_site_controllers();
        let spell = put(&mut g, "rally-for-war", A, SeatZone::Hand);
        place(&mut g, "riftbound:daring-poro", B, site);
        let mut s = Session::new(g);
        select(&mut s, spell);
        assert_eq!(candidates(&mut s).len(), 1);
        choose(&mut s, |_| true);
        settle(&mut s);
        assert_eq!(s.duel().zone_members(site).unwrap().len(), 4);
    }

    #[test]
    #[ignore = "requires Phase B pack"]
    fn projectile_preserves_gear_and_uses_printed_cost() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let site = g.zones().fields[0];
        let spell = put(&mut g, "improvised-projectile", A, SeatZone::Hand);
        let gear = put(&mut g, "b-f-sword", A, SeatZone::Base);
        let cost = g
            .view()
            .printed_stat(gear, pack_symbol(g.pack, "stat", "energy").unwrap())
            .unwrap();
        let victim = place(&mut g, "riftbound:mountain-drake", B, site);
        let mut s = Session::new(g);
        select(&mut s, spell);
        select(&mut s, gear);
        select(&mut s, victim);
        settle(&mut s);
        assert!(s.duel().is_live(gear));
        assert_eq!(damage(s.duel(), victim), cost);
    }

    #[test]
    #[ignore = "requires Phase B pack"]
    fn primordial_roar_snapshots_disclosure() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let spell = put(&mut g, "primordial-roar", A, SeatZone::Hand);
        let ally = put(&mut g, "daring-poro", A, SeatZone::Base);
        let victim = put(&mut g, "mountain-drake", B, SeatZone::Base);
        let expected = might(&g, ally);
        let mut s = Session::new(g);
        select(&mut s, spell);
        select(&mut s, ally);
        select(&mut s, victim);
        let mut g = s.duel().clone();
        g.entry.world.retire_entity(ally).unwrap();
        let mut s = Session::new(g);
        settle(&mut s);
        assert_eq!(damage(s.duel(), victim), expected);
    }
    #[test]
    #[ignore = "requires Phase B pack"]
    fn scorched_earth_splits_one_total_after_responses() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for bonus in [0, 2] {
            let mut g = funded(&pack);
            let site = g.zones().fields[0];
            g.facts.next_spell_damage[0] = bonus;
            let spell = put(&mut g, "scorched-earth", A, SeatZone::Hand);
            for _ in 0..7 {
                place(&mut g, "riftbound:mountain-drake", B, site);
            }
            let mut s = Session::new(g);
            select(&mut s, spell);
            let targets = candidates(&mut s);
            assert_eq!(
                s.observe(A).unwrap().choice_schema(),
                Some(ChoiceSchema::Set {
                    min: 0,
                    max: 5 + bonus as u16
                })
            );
            submit(&mut s, SessionInput::Set(vec![0, 1]));
            settle(&mut s);
            submit(
                &mut s,
                SessionInput::Vm(ChoiceAnswer::Allocation(vec![
                    (targets[0], 2),
                    (targets[1], 3 + bonus as i32),
                ])),
            );
            settle(&mut s);
            assert_eq!(damage(s.duel(), targets[0]), 2);
            assert_eq!(damage(s.duel(), targets[1]), 3 + bonus as i32);
        }
    }

    #[test]
    #[ignore = "requires Phase B pack"]
    fn undying_loyalty_discounts_only_a_chosen_animal() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for energy in [0, 2] {
            let mut g = funded(&pack);
            let spell = put(&mut g, "undying-loyalty", A, SeatZone::Hand);
            let unit = put(&mut g, "daring-poro", A, SeatZone::Trash);
            let other = put(&mut g, "legion-rearguard", A, SeatZone::Trash);
            put(&mut g, "mountain-drake", A, SeatZone::Trash);
            for rune in g.zone_members(zone(&g, SeatZone::Runes)).unwrap() {
                g.entry
                    .world
                    .set_orientation(rune.entity, crate::turn::EXHAUSTED)
                    .unwrap();
            }
            g.resources.set(A, g.rules.runes.energy(), energy).unwrap();
            let mut s = Session::new(g);
            select(&mut s, spell);
            assert_eq!(
                candidates(&mut s),
                if energy == 0 {
                    vec![unit]
                } else {
                    vec![unit, other]
                }
            );
            let chosen = if energy == 0 { unit } else { other };
            select(&mut s, chosen);
            settle(&mut s);
            destination(&mut s);
            assert_eq!(at(s.duel(), chosen), zone(s.duel(), SeatZone::Base));
            assert_eq!(
                s.duel().resources.amount(A, s.duel().rules.runes.energy()),
                Some(0)
            );
        }
    }

    #[test]
    #[ignore = "requires Phase B pack"]
    fn remember_the_fallen_queues_mixed_permanents() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let spell = put(&mut g, "remember-the-fallen", A, SeatZone::Hand);
        let cards = ["daring-poro", "long-sword", "daring-poro"]
            .map(|name| put(&mut g, name, A, SeatZone::Trash));
        put(&mut g, "mountain-drake", A, SeatZone::Trash);
        let mut s = Session::new(g);
        select(&mut s, spell);
        assert_eq!(candidates(&mut s), cards);
        submit(&mut s, SessionInput::Set(vec![0, 1, 2]));
        settle(&mut s);
        for card in cards {
            destination(&mut s);
            assert_eq!(at(s.duel(), card), zone(s.duel(), SeatZone::Base));
        }
    }

    #[test]
    #[ignore = "requires Phase B pack"]
    fn reinforce_looks_at_five_and_recycles_only_remainder() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let top = prefix(
            &mut g,
            A,
            &[
                "daring-poro",
                "discipline",
                "discipline",
                "discipline",
                "discipline",
                "mountain-drake",
            ],
        );
        let spell = put(&mut g, "reinforce", A, SeatZone::Hand);
        let mut s = Session::new(g);
        select(&mut s, spell);
        settle(&mut s);
        assert_eq!(candidates(&mut s), [top[0]]);
        decide(&mut s, true);
        destination(&mut s);
        assert_eq!(at(s.duel(), top[0]), zone(s.duel(), SeatZone::Base));
        assert_eq!(
            s.duel()
                .world()
                .members(zone(s.duel(), SeatZone::Deck))
                .unwrap()[0],
            top[5].entity
        );
        assert_eq!(
            s.duel().resources.amount(A, s.duel().rules.runes.energy()),
            Some(15)
        );
    }

    #[test]
    #[ignore = "requires Phase B pack"]
    fn mystic_reversal_takes_control_without_counter_or_fee() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let old = put(&mut g, "daring-poro", A, SeatZone::Base);
        let new = put(&mut g, "daring-poro", B, SeatZone::Base);
        let before = might(&g, new);
        let spell = put(&mut g, "discipline", A, SeatZone::Hand);
        let reply = put(&mut g, "mystic-reversal", B, SeatZone::Hand);
        let mut s = Session::new(g);
        select(&mut s, spell);
        select(&mut s, old);
        pass(&mut s);
        select(&mut s, reply);
        choose(&mut s, |a| a.kind == crate::spells::SELECT_CHAIN_SPELL);
        assert_eq!(settle(&mut s).actor, B);
        assert_eq!(s.duel().turn.priority().chain()[0].controller, B);
        submit(&mut s, SessionInput::Option(1));
        select(&mut s, new);
        settle(&mut s);
        assert_eq!(might(s.duel(), new), before + 2);
        assert_eq!(at(s.duel(), spell), zone(s.duel(), SeatZone::Trash));
    }

    #[test]
    #[ignore = "requires Phase B pack"]
    fn last_caress_extra_site_and_delayed_buff_apply_once() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let site = g.zones().fields[0];
        let spell = put(&mut g, "last-caress", A, SeatZone::Hand);
        let unit = put(&mut g, "daring-poro", A, SeatZone::Hand);
        let mut s = Session::new(g);
        select(&mut s, spell);
        settle(&mut s);
        act(&mut s, unit, PriorityActionKind::PlayUnit, Some(site));
        settle(&mut s);
        let g = s.duel();
        assert_eq!(at(g, unit), site);
        assert!(!g.facts.next_unit_any_site[0]);
        assert_eq!(
            g.counter(
                g.world().bind_entity(unit.entity).unwrap(),
                pack_symbol(g.pack, "counter", "buff").unwrap()
            ),
            Some(1)
        );
    }

    #[test]
    #[ignore = "requires Phase B pack"]
    fn satchel_moves_then_offers_an_independent_bomb_location() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let [here, there] = g.zones().fields;
        let spell = put(&mut g, "satchel-charge", A, SeatZone::Hand);
        let mover = put(&mut g, "daring-poro", A, SeatZone::Base);
        let mut s = Session::new(g);
        select(&mut s, spell);
        select(&mut s, mover);
        choose(&mut s, |a| a.aux == u16::from(here.0));
        settle(&mut s);
        assert_eq!(at(s.duel(), mover), here);
        choose(&mut s, |a| a.aux == u16::from(there.0));
        settle(&mut s);
        assert_eq!(s.duel().zone_members(there).unwrap().len(), 1);
    }

    #[test]
    #[ignore = "requires Phase B pack"]
    fn wolf_remembers_the_site_of_the_last_sacrificed_animal() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let here = g.zones().fields[0];
        let unit = put(&mut g, "stalking-wolf", A, SeatZone::Hand);
        let ally = place(&mut g, "riftbound:daring-poro", A, here);
        put(&mut g, "legion-rearguard", A, SeatZone::Base);
        let mut s = Session::new(g);
        act(&mut s, unit, PriorityActionKind::PlayUnit, Some(here));
        assert_eq!(candidates(&mut s), [ally]);
        select(&mut s, ally);
        settle(&mut s);
        assert_eq!(at(s.duel(), ally), zone(s.duel(), SeatZone::Trash));
        assert_eq!(at(s.duel(), unit), here);
    }

    #[test]
    #[ignore = "requires Phase B pack"]
    fn queen_reveals_and_offers_origin_in_addition_to_base() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let here = g.zones().fields[0];
        place(&mut g, "riftbound:rek-sai-swarm-queen", A, here);
        let top = prefix(
            &mut g,
            A,
            &["daring-poro", "discipline", "legion-rearguard"],
        );
        fight(&mut g, A);
        let mut s = Session::new(g);
        settle(&mut s);
        submit(&mut s, SessionInput::Option(1));
        settle(&mut s);
        select(&mut s, top[0]);
        settle(&mut s);
        choose(&mut s, |a| a.kind == SELECT_INSTRUCTED_UNIT);
        settle(&mut s);
        let base = zone(s.duel(), SeatZone::Base);
        assert!(
            s.observe(A)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .any(|a| a.aux == u16::from(base.0))
        );
        choose(&mut s, |a| {
            a.kind == SELECT_INSTRUCTED_UNIT_DESTINATION && a.aux == u16::from(here.0)
        });
        settle(&mut s);
        assert_eq!(at(s.duel(), top[0]), here);
        assert_eq!(
            s.duel()
                .world()
                .members(zone(s.duel(), SeatZone::Deck))
                .unwrap(),
            [top[2].entity, top[1].entity]
        );
    }

    #[test]
    #[ignore = "requires Phase B pack"]
    fn songstress_exhausts_source_and_three_units_as_one_optional_payment() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for pay in [false, true] {
            let mut g = funded(&pack);
            let source = put(&mut g, "starry-eyed-songstress", A, SeatZone::Legend);
            let allies = [(); 3].map(|_| put(&mut g, "daring-poro", A, SeatZone::Base));
            put(&mut g, "daring-poro", B, SeatZone::Base);
            let spell = put(&mut g, "last-caress", A, SeatZone::Hand);
            g.resources
                .set(A, g.rules.runes.energy(), if pay { 0 } else { 2 })
                .unwrap();
            let mut s = Session::new(g);
            select(&mut s, spell);
            assert_eq!(candidates(&mut s), [source]);
            if pay {
                select(&mut s, source);
                assert_eq!(candidates(&mut s), allies);
                submit(&mut s, SessionInput::Set(vec![0, 1, 2]));
            } else {
                submit(&mut s, SessionInput::Set(vec![]));
            }
            settle(&mut s);
            for object in allies.into_iter().chain([source]) {
                assert_eq!(
                    s.duel().world().resolve_entity(object).unwrap().orientation,
                    if pay { crate::turn::EXHAUSTED } else { READY }
                );
            }
            assert_eq!(
                s.duel().resources.amount(A, s.duel().rules.runes.energy()),
                Some(0)
            );
        }
    }
}

mod economy {
    use super::*;
    use crate::turn::EXHAUSTED;
    use tcg_ir::vm::{AttachmentEligibility, VmHost};

    fn at(g: &Game<'_>, card: EntityRef) -> ZoneId {
        g.world().locate(card.entity).unwrap().zone
    }
    fn count(g: &Game<'_>, seat: SeatId, location: SeatZone) -> usize {
        g.world()
            .members(g.zones().owned(seat, location).unwrap())
            .unwrap()
            .len()
    }
    fn deploy(s: &mut Session<'_>, source: EntityRef) -> EntityRef {
        let base = zone(s.duel(), SeatZone::Base);
        act(s, source, PriorityActionKind::PlayUnit, Some(base));
        settle(s);
        s.duel().world().bind_entity(source.entity).unwrap()
    }
    fn top(g: &mut Game<'_>, slug: &str) -> EntityRef {
        let deck = zone(g, SeatZone::Deck);
        for card in g.zone_members(deck).unwrap() {
            g.entry.world.retire_entity(card).unwrap();
        }
        put(g, slug, A, SeatZone::Deck)
    }
    fn options(s: &mut Session<'_>, card: EntityRef, kind: PriorityActionKind) -> Vec<u16> {
        let actor = next(s).actor;
        let handle = public_projection_tests::handle(s.duel(), actor, card);
        s.observe(actor)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .filter(|c| c.kind == kind as u16 && c.subject == Some(handle))
            .map(|c| c.aux)
            .collect()
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn right_of_conquest_counts_only_controlled_battlefields() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for n in 0..=2 {
            let mut g = funded(&pack);
            for i in 0..2 {
                g.fields[i].controller = if i < n {
                    Some(A)
                } else if i == 1 {
                    Some(B)
                } else {
                    None
                };
                if let Some(owner) = g.fields[i].controller {
                    let field = g.fields[i].site;
                    place(&mut g, "riftbound:daring-poro", owner, field);
                }
            }
            g.sync_site_controllers();
            let before = count(&g, A, SeatZone::Hand);
            let spell = put(&mut g, "right-of-conquest", A, SeatZone::Hand);
            let mut s = Session::new(g);
            act(&mut s, spell, PriorityActionKind::PlaySpell, None);
            settle(&mut s);
            assert_eq!(count(s.duel(), A, SeatZone::Hand), before + 1 + n);
        }
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn possession_changes_controller_not_owner_and_preserves_orientation() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let field = g.zones().fields[0];
        let unit = place(&mut g, "riftbound:daring-poro", B, field);
        let spell = put(&mut g, "possession", A, SeatZone::Hand);
        let mut s = Session::new(g);
        act(&mut s, spell, PriorityActionKind::PlaySpell, None);
        select(&mut s, unit);
        settle(&mut s);
        assert_eq!(s.duel().owner(unit), Some(B));
        assert_eq!(s.duel().controller(unit), Some(A));
        assert_eq!(at(s.duel(), unit), zone(s.duel(), SeatZone::Base));
        assert_eq!(
            s.duel().world().resolve_entity(unit).unwrap().orientation,
            READY
        );
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn friendship_counts_each_tag_once_and_starhound_only_retrieves_own_companion() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let dog = put(&mut g, "starhound", A, SeatZone::Hand);
        let poro = put(&mut g, "daring-poro", A, SeatZone::Trash);
        put(&mut g, "daring-poro", B, SeatZone::Trash);
        put(&mut g, "apprentice-mage", A, SeatZone::Trash);
        let ally = put(&mut g, "daring-poro", A, SeatZone::Base);
        put(&mut g, "daring-poro", A, SeatZone::Base);
        let spell = put(&mut g, "friendship", A, SeatZone::Hand);
        let mut s = Session::new(g);
        deploy(&mut s, dog);
        assert_eq!(candidates(&mut s), [poro]);
        select(&mut s, poro);
        settle(&mut s);
        assert_eq!(at(s.duel(), poro), zone(s.duel(), SeatZone::Hand));
        let initial = might(s.duel(), ally);
        act(&mut s, spell, PriorityActionKind::PlaySpell, None);
        select(&mut s, ally);
        settle(&mut s);
        assert_eq!(might(s.duel(), ally), initial + 2);
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn cataclysmic_duel_collects_both_choices_before_a_single_destruction() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let spell = put(&mut g, "cataclysmic-duel", A, SeatZone::Hand);
        let [a, b] =
            [A, B].map(|seat| [0, 1].map(|_| put(&mut g, "daring-poro", seat, SeatZone::Base)));
        let mut s = Session::new(g);
        act(&mut s, spell, PriorityActionKind::PlaySpell, None);
        assert_eq!(settle(&mut s).actor, A);
        select(&mut s, a[1]);
        assert_eq!(next(&mut s).actor, B);
        assert!(s.duel().is_live(a[0]));
        select(&mut s, b[0]);
        settle(&mut s);
        for (seat, keep, lose) in [(A, a[1], a[0]), (B, b[0], b[1])] {
            assert!(s.duel().is_live(keep));
            assert_eq!(
                at(s.duel(), lose),
                s.duel().zones().owned(seat, SeatZone::Trash).unwrap()
            );
        }
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn tianna_prevents_gain_but_keeps_conquer_and_its_last_point_draw() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for near in [false, true] {
            let mut g = funded(&pack);
            let [site, other] = g.zones().fields;
            place(&mut g, "riftbound:daring-poro", A, site);
            place(&mut g, "riftbound:tianna-crownguard", B, other);
            g.fields[0].controller = Some(A);
            g.sync_site_controllers();
            if near {
                g.turn
                    .scores_mut()
                    .gain_points(
                        crate::points::PointAward {
                            actor: A,
                            amount: 7,
                            reason: crate::points::PointReason::CardEffect,
                            site: None,
                        },
                        false,
                        false,
                    )
                    .unwrap();
            }
            let before = count(&g, A, SeatZone::Hand);
            let score = BattlefieldScore {
                actor: A,
                site,
                kind: UnitScoringKind::Conquer,
            };
            let policy = ScorePolicy {
                threshold: g.threshold,
                battlefield_prevented: false,
                point_gain_prevented: false,
                replace_point_with_draw: None,
            };
            let outcome = g.score(score, policy).unwrap();
            assert!(matches!(outcome, BattlefieldOutcome::Scored { .. }));
            assert_eq!(g.turn.scores().points(A).unwrap(), if near { 7 } else { 0 });
            assert_eq!(count(&g, A, SeatZone::Hand), before + usize::from(near));
            assert_eq!(
                g.score(score, policy).unwrap(),
                BattlefieldOutcome::AlreadyScored
            );
        }
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn mundo_recycles_as_many_as_possible_and_recomputes_might() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for n in [2, 4] {
            let mut g = funded(&pack);
            let unit = put(&mut g, "dr-mundo-expert", A, SeatZone::Base);
            for _ in 0..n {
                put(&mut g, "discipline", A, SeatZone::Trash);
            }
            assert_eq!(might(&g, unit), 6 + n);
            g.capture_event(
                &board_event(g.event_kind("beginning_phase_start").unwrap(), A, None),
                |_, _| 0,
            )
            .unwrap();
            let mut s = Session::new(g);
            settle(&mut s);
            if n > 3 {
                submit(&mut s, SessionInput::Set(vec![0, 2, 3]));
                settle(&mut s);
            }
            assert_eq!(might(s.duel(), unit), 6 + (n - 3).max(0));
        }
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn zero_point_uses_other_cards_before_the_batch_and_scores_the_opponent() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for old in [8, 9] {
            let mut g = funded(&pack);
            let gear = put(&mut g, "zero-point-inflection", A, SeatZone::Base);
            while count(&g, A, SeatZone::Hand) < old {
                put(&mut g, "discipline", A, SeatZone::Hand);
            }
            g.take_cards(A, DeckAction::Draw, 2).unwrap();
            let mut s = Session::new(g);
            settle(&mut s);
            if old == 9 && s.duel().is_live(gear) {
                choose(&mut s, |_| true);
                settle(&mut s);
            }
            assert_eq!(s.duel().is_live(gear), old == 8);
            assert_eq!(
                count(s.duel(), A, SeatZone::Hand),
                if old == 9 { 0 } else { 10 }
            );
            assert_eq!(
                s.duel().turn.scores().points(B).unwrap(),
                u32::from(old == 9)
            );
        }
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn forgotten_relic_links_only_the_burner_and_only_a_burned_unit() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for unit in [true, false] {
            let mut g = funded(&pack);
            let gear = put(&mut g, "forgotten-relic", A, SeatZone::Hand);
            put(&mut g, "forgotten-relic", A, SeatZone::Base);
            let ally = put(&mut g, "daring-poro", A, SeatZone::Base);
            let initial = might(&g, ally);
            let first = top(&mut g, if unit { "starhound" } else { "discipline" });
            let mut s = Session::new(g);
            act(&mut s, gear, PriorityActionKind::PlayGear, None);
            settle(&mut s);
            assert_eq!(at(s.duel(), first), zone(s.duel(), SeatZone::Trash));
            if unit {
                select(&mut s, ally);
                settle(&mut s);
            }
            assert_eq!(might(s.duel(), ally), initial + if unit { 6 } else { 0 });
            assert!(s.duel().pending_triggers.is_empty());
        }
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn fallen_feline_names_on_resolution_and_only_blocks_an_opposing_new_play() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let cat = put(&mut g, "fallen-feline", A, SeatZone::Hand);
        let spell = put(&mut g, "right-of-conquest", B, SeatZone::Hand);
        let mine = put(&mut g, "right-of-conquest", A, SeatZone::Hand);
        let id = g.card_definition(spell).unwrap();
        let field = g.zones().fields[0];
        place(&mut g, "riftbound:daring-poro", A, field);
        g.fields[0].controller = Some(A);
        g.sync_site_controllers();
        let mut s = Session::new(g);
        act(&mut s, cat, PriorityActionKind::PlayUnit, Some(field));
        assert!(s.duel().facts.named_plays.is_empty());
        assert_eq!(settle(&mut s).phase, SessionPhase::Effect);
        choose(&mut s, |c| c.aux == id.0 as u16);
        settle(&mut s);
        let source = s.duel().world().bind_entity(cat.entity).unwrap();
        assert!(s.duel().view().permits_name(A, mine));
        assert!(!s.duel().view().permits_name(B, spell));
        let mut branch = s.duel().clone();
        branch
            .recall_controlled_units(A, &[source], zone(&branch, SeatZone::Base))
            .unwrap();
        assert!(branch.view().permits_name(B, spell));
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn endless_riches_exiles_then_burns_and_grants_regular_plays_from_trash() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let old = put(&mut g, "discipline", A, SeatZone::Trash);
        let hand = put(&mut g, "starhound", A, SeatZone::Hand);
        let gear = put(&mut g, "endless-riches", A, SeatZone::Hand);
        let spell = top(&mut g, "right-of-conquest");
        let ally = put(&mut g, "daring-poro", A, SeatZone::Deck);
        let item = put(&mut g, "b-f-sword", A, SeatZone::Deck);
        for _ in 0..8 {
            put(&mut g, "discipline", A, SeatZone::Deck);
        }
        let mut s = Session::new(g);
        act(&mut s, gear, PriorityActionKind::PlayGear, None);
        settle(&mut s);
        for card in [old, hand] {
            assert_eq!(at(s.duel(), card), zone(s.duel(), SeatZone::Banish));
        }
        assert_eq!(count(s.duel(), A, SeatZone::Trash), 7);
        let [ally, item, spell] =
            [ally, item, spell].map(|c| s.duel().world().bind_entity(c.entity).unwrap());
        assert!(!options(&mut s, ally, PriorityActionKind::PlayUnit).is_empty());
        assert!(!options(&mut s, item, PriorityActionKind::PlayGear).is_empty());
        act(&mut s, spell, PriorityActionKind::PlaySpell, None);
        settle(&mut s);
        assert_eq!(at(s.duel(), spell), zone(s.duel(), SeatZone::Banish));
        assert_eq!(count(s.duel(), A, SeatZone::Hand), 1);
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn endless_riches_skips_turn_draw_and_redirects_only_own_non_deck_arrivals() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let source = put(&mut g, "endless-riches", B, SeatZone::Base);
        let before = count(&g, B, SeatZone::Hand);
        advance_turn(&mut g, A);
        assert_eq!(count(&g, B, SeatZone::Hand), before);
        let a = put(&mut g, "daring-poro", A, SeatZone::Base);
        let b = put(&mut g, "daring-poro", B, SeatZone::Base);
        g.emit(
            Origin {
                actor: A,
                source,
                chain_item: None,
            },
            VmIntent::Destroy { cards: vec![a, b] },
        )
        .unwrap();
        assert_eq!(at(&g, a), zone(&g, SeatZone::Trash));
        assert_eq!(at(&g, b), g.zones().owned(B, SeatZone::Banish).unwrap());
        g.take_cards(B, DeckAction::Burn, 1).unwrap();
        assert_eq!(count(&g, B, SeatZone::Trash), 1);
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn fading_memories_expires_on_the_current_controllers_beginning() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for is_unit in [true, false] {
            let mut g = funded(&pack);
            let field = g.zones().fields[0];
            let subject = if is_unit {
                place(&mut g, "riftbound:daring-poro", B, field)
            } else {
                put(&mut g, "b-f-sword", B, SeatZone::Base)
            };
            let spell = put(&mut g, "fading-memories", A, SeatZone::Hand);
            let base_unit = put(&mut g, "daring-poro", B, SeatZone::Base);
            let mut s = Session::new(g);
            act(&mut s, spell, PriorityActionKind::PlaySpell, None);
            assert!(!candidates(&mut s).contains(&base_unit));
            select(&mut s, subject);
            settle(&mut s);
            let mut branch = s.duel().clone();
            branch.begin_ending(A).unwrap();
            branch.finish_ending().unwrap();
            branch.awaken(false).unwrap();
            branch.capture_beginning().unwrap();
            let mut s = Session::new(branch);
            settle(&mut s);
            assert_eq!(
                at(s.duel(), subject),
                s.duel().zones().owned(B, SeatZone::Trash).unwrap()
            );
        }
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn insightful_investigator_pays_after_reveal_before_selecting_a_card() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for pay in [false, true] {
            let mut g = funded(&pack);
            let xp = ResourceId(pack_symbol(g.pack, "resource", "experience").unwrap() as u8);
            g.resources.set(A, xp, 2).unwrap();
            let unit = put(&mut g, "insightful-investigator", A, SeatZone::Hand);
            let victim = put(&mut g, "discipline", B, SeatZone::Hand);
            let hand = count(&g, B, SeatZone::Hand);
            let mut s = Session::new(g);
            deploy(&mut s, unit);
            if next(&mut s).phase != SessionPhase::Effect {
                choose(&mut s, |_| true);
                settle(&mut s);
            }
            assert_eq!(next(&mut s).phase, SessionPhase::Effect);
            assert_eq!(s.duel().resources.amount(A, xp), Some(2));
            submit(&mut s, SessionInput::Option(u16::from(!pay)));
            if pay {
                let _ = next(&mut s);
                assert_eq!(s.duel().resources.amount(A, xp), Some(0));
                select(&mut s, victim);
            }
            settle(&mut s);
            assert_eq!(
                s.duel().resources.amount(A, xp),
                Some(if pay { 0 } else { 2 })
            );
            assert_eq!(count(s.duel(), B, SeatZone::Hand), hand);
            assert_eq!(s.duel().is_live(victim), !pay);
        }
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn aphelios_attaching_equipment_consumes_each_mode_only_once() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let host = put(&mut g, "aphelios-exalted", A, SeatZone::Base);
        let relation = pack_symbol(g.pack, "relation", "attached").unwrap();
        let runes = count(&g, A, SeatZone::Runes);
        for i in 0..2 {
            let gear = put(&mut g, "b-f-sword", A, SeatZone::Base);
            g.apply_attachment(A, relation, gear, host, AttachmentEligibility::Eligible)
                .unwrap();
            let mut s = Session::new(g);
            let req = next(&mut s);
            assert_eq!(
                s.observe(req.actor).unwrap().candidates().unwrap().len(),
                3 - i
            );
            submit(&mut s, SessionInput::Option(1));
            settle(&mut s);
            if i == 1 {
                select(&mut s, host);
                settle(&mut s);
            }
            g = s.duel().clone();
            assert_eq!(count(&g, A, SeatZone::Runes), runes + 1);
        }
        assert_eq!(
            g.counter(host, pack_symbol(g.pack, "counter", "buff").unwrap()),
            Some(1)
        );
    }
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn glowstone_locks_recipient_on_activation_and_damages_the_new_controllers_units() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let gear = put(&mut g, "glowstone", A, SeatZone::Base);
        let lethal_b = put(&mut g, "warwick-hunter", B, SeatZone::Base);
        let surviving_b = put(&mut g, "starhound", B, SeatZone::Base);
        let fragile_a = put(&mut g, "daring-poro", A, SeatZone::Base);
        let mut s = Session::new(g);
        act(&mut s, gear, PriorityActionKind::ActivateGear, None);
        settle(&mut s);
        let grants = options(&mut s, gear, PriorityActionKind::ActivateGear);
        assert_eq!(grants.len(), 2);
        let handle = public_projection_tests::handle(s.duel(), A, gear);
        choose(&mut s, |c| {
            c.kind == PriorityActionKind::ActivateGear as u16
                && c.subject == Some(handle)
                && c.aux == grants[1]
        });
        settle(&mut s);
        assert_eq!(s.duel().controller(gear), Some(B));
        assert_eq!(
            s.duel().world().resolve_entity(gear).unwrap().orientation,
            EXHAUSTED
        );
        assert_eq!(
            at(s.duel(), gear),
            s.duel().zones().owned(B, SeatZone::Base).unwrap()
        );
        let mut g = s.duel().clone();
        advance_turn(&mut g, A);
        g.begin_ending(B).unwrap();
        let mut s = Session::new(g);
        settle(&mut s);
        assert!(!s.duel().is_live(gear));
        assert!(!s.duel().is_live(lethal_b));
        assert!(s.duel().is_live(surviving_b));
        assert!(s.duel().is_live(fragile_a));
    }
}
