//! Wave 4 real-pack regression tests driven through the public session ballot.
use super::tests::public_projection_tests;
use super::*;
use crate::{
    ballots::PriorityActionKind,
    resources::RuneDomain,
    setup::{Opening, OpeningProgress, READY},
    turn::EXHAUSTED,
};
use std::fs;
use tcg_core::{EntityState, play::ResourceId, random::Xoshiro256PlusPlus};
use tcg_ir::vm::{VmHost, VmMoveRoute};
use tcg_pack::{DeckSpec, read_pack};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/major/baltimore-10k-08-nasus.json"
);

type Game<'p> = Duel<'p, Xoshiro256PlusPlus>;
type Session<'p> = RiftboundSession<'p, Xoshiro256PlusPlus>;

fn candidate_archive() -> tcg_pack::game_pack::PackBytes {
    let path = std::env::var_os("TCG_RIFTBOUND_V136_PACK").expect("V136 candidate pack path");
    let bytes = fs::read(path).expect("read the V136 candidate pack");
    let mut pack = tcg_pack::game_pack::PackBytes::with_capacity(bytes.len());
    pack.extend_from_slice(&bytes);
    pack
}

fn card_def_id(pack: &ArchivedGamePack, key: &str) -> CardDefId {
    let index = pack
        .cards
        .iter()
        .position(|card| pack.strings[card.card_id.to_native() as usize].as_str() == key)
        .unwrap_or_else(|| panic!("missing card {key}"));
    CardDefId(index as u32)
}

fn place(duel: &mut Game<'_>, key: &str, owner: SeatId, zone: ZoneId) -> EntityRef {
    let definition = card_def_id(duel.pack, key);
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

fn put(game: &mut Game<'_>, card: &str, seat: SeatId, location: SeatZone) -> EntityRef {
    let zone = game.zones().owned(seat, location).unwrap();
    place(game, &format!("riftbound:{card}"), seat, zone)
}

fn setup_duel<'p>(pack: &PackView<'p>, fixture: &str) -> Game<'p> {
    let source: serde_json::Value = serde_json::from_str(fixture).unwrap();
    let deck: DeckSpec = serde_json::from_value(source["deck"].clone()).unwrap();
    let mut setup = Opening::new(
        pack,
        [&deck, &deck],
        Some(A),
        Xoshiro256PlusPlus::from_seed(1),
    )
    .unwrap();
    for seat in [A, B] {
        let OpeningProgress::Mulligan { actor, request_id } = setup.advance() else {
            panic!("expected mulligan")
        };
        assert_eq!(actor, seat);
        setup.submit_mulligan(seat, request_id, &[]).unwrap();
    }
    setup.finish_empty_beginning().unwrap();
    Duel::from_opening(pack, setup.into_first_main().unwrap()).unwrap()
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

fn funded<'p>(pack: &PackView<'p>) -> Game<'p> {
    let mut duel = setup_duel(
        pack,
        &DECK.replace("riftbound:sigil-of-the-storm", "riftbound:kinkou-temple"),
    );
    fund(&mut duel);
    duel
}

fn with_battlefield<'p>(pack: &PackView<'p>, slug: &str) -> Game<'p> {
    let mut entry = setup_duel(pack, DECK).entry;
    let site = &mut entry.battlefields[0];
    site.definition = card_def_id(pack.body, &format!("riftbound:{slug}"));
    entry
        .world
        .set_definition(site.card.entity, site.definition)
        .unwrap();
    let mut game = Duel::from_opening(pack, entry).unwrap();
    fund(&mut game);
    game
}

fn zone(duel: &Game<'_>, kind: SeatZone) -> ZoneId {
    duel.zones().owned(A, kind).unwrap()
}

fn count(g: &Game<'_>, seat: SeatId, location: SeatZone) -> usize {
    g.world()
        .members(g.zones().owned(seat, location).unwrap())
        .unwrap()
        .len()
}

fn at(game: &Game<'_>, card: EntityRef) -> ZoneId {
    game.world().locate(card.entity).unwrap().zone
}

fn pose(g: &Game<'_>, unit: EntityRef) -> u8 {
    g.world().resolve_entity(unit).unwrap().orientation
}

fn might(duel: &Game<'_>, source: EntityRef) -> i32 {
    duel.derived_stat(source, pack_symbol(duel.pack, "stat", "might").unwrap())
        .unwrap()
}

fn counter(g: &Game<'_>, object: EntityRef, name: &str) -> i32 {
    g.counter(object, pack_symbol(g.pack, "counter", name).unwrap())
        .unwrap()
}

fn buff(g: &mut Game<'_>, actor: SeatId, target: EntityRef) {
    g.add_counters(
        Origin {
            actor,
            source: target,
            chain_item: None,
        },
        &[target],
        pack_symbol(g.pack, "counter", "buff").unwrap(),
        1,
    )
    .unwrap();
}

fn destroy(g: &mut Game<'_>, actor: SeatId, cards: &[EntityRef]) -> HostStep<VmOutcome> {
    g.emit(
        Origin {
            actor,
            source: cards[0],
            chain_item: None,
        },
        VmIntent::Destroy {
            cards: cards.to_vec(),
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

fn next(session: &mut Session<'_>) -> SessionRequest {
    let SessionProgress::Choice(request) = session.advance().unwrap() else {
        panic!("expected a live match")
    };
    request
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

fn submit(session: &mut Session<'_>, answer: SessionInput) {
    let request = next(session);
    session
        .submit(request.actor, request.request, &answer)
        .unwrap_or_else(|err| panic!("unexpected {request:?} {answer:?}: {err}"));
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
    for _ in 0..32 {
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

fn cast(s: &mut Session<'_>, card: EntityRef, target: EntityRef) {
    act(s, card, PriorityActionKind::PlaySpell, None);
    select(s, target);
    settle(s);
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

fn fork<'p>(session: &Session<'p>) -> Game<'p> {
    let mut game = session.duel().clone();
    game.invalidate_priority_ballot();
    game
}

fn advance_turn(game: &mut Game<'_>, player: SeatId) {
    game.begin_ending(player).unwrap();
    game.finish_ending().unwrap();
    game.awaken(false).unwrap();
    game.capture_beginning().unwrap();
    game.finish_beginning().unwrap();
    game.channel(game.turn.base_channel_limit(), 0).unwrap();
    game.draw_for_turn().unwrap();
    game.finish_draw().unwrap();
}

mod combat {
    use super::*;

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn dune_surfer_ignores_opposing_tank_during_local_combat_assignment() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for use_surfer in [false, true] {
            let mut g = funded(&pack);
            let field = g.zones().fields[0];
            let attacker_slug = if use_surfer {
                "riftbound:dune-surfer"
            } else {
                "riftbound:albus-ferros"
            };
            place(&mut g, attacker_slug, A, field);
            let tank = place(&mut g, "riftbound:vex-mocking", B, field);
            let fragile = place(&mut g, "riftbound:veteran-poro", B, field);
            fight(&mut g, A);
            let mut s = Session::new(g);
            pass(&mut s);
            pass(&mut s);
            if use_surfer {
                assert_eq!(next(&mut s).phase, SessionPhase::Combat);
                let offered = candidates(&mut s);
                assert!(offered.contains(&fragile) && offered.contains(&tank));
                select(&mut s, fragile);
            }
            while settle(&mut s).phase == SessionPhase::Combat {
                choose(&mut s, |_| true);
            }
            assert_eq!(s.duel().is_live(fragile), !use_surfer);
        }
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn sacred_protector_deals_combat_damage_only_with_exactly_one_other_friendly_unit_here() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for (other_allies, deals_damage) in [(0usize, false), (1usize, true), (2usize, false)] {
            let mut g = funded(&pack);
            let field = g.zones().fields[0];
            let protector = place(&mut g, "riftbound:sacred-protector", A, field);
            for _ in 0..other_allies {
                place(&mut g, "riftbound:sacred-protector", A, field);
            }
            place(&mut g, "riftbound:mountain-drake", B, field);
            fight(&mut g, A);
            assert_eq!(g.can_assign_combat_damage(protector), Some(deals_damage));
        }
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn symbol_of_the_solari_recalls_all_units_only_when_controller_is_attacking_in_a_tie() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for attacker in [A, B] {
            let mut g = funded(&pack);
            let field = g.zones().fields[0];
            put(&mut g, "symbol-of-the-solari", A, SeatZone::Base);
            let unit_a = place(&mut g, "riftbound:sacred-protector", A, field);
            let unit_b = place(&mut g, "riftbound:sacred-protector", B, field);
            fight(&mut g, attacker);
            let mut s = Session::new(g);
            pass(&mut s);
            pass(&mut s);
            settle(&mut s);
            let base_a = s.duel().zones().owned(A, SeatZone::Base).unwrap();
            let base_b = s.duel().zones().owned(B, SeatZone::Base).unwrap();
            if attacker == A {
                assert_eq!(at(s.duel(), unit_a), base_a);
                assert_eq!(at(s.duel(), unit_b), base_b);
            } else {
                assert_eq!(at(s.duel(), unit_b), base_b);
                assert_eq!(at(s.duel(), unit_a), field);
            }
        }
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn yeti_brawler_plays_two_exhausted_gold_tokens_only_with_three_or_more_excess_on_conquer() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for (foe, eligible) in [
            ("riftbound:combat-chef", false),
            ("riftbound:veteran-poro", true),
        ] {
            let mut g = funded(&pack);
            let field = g.zones().fields[0];
            place(&mut g, "riftbound:yeti-brawler", A, field);
            place(&mut g, foe, B, field);
            let base_before = count(&g, A, SeatZone::Base);
            fight(&mut g, A);
            let mut s = Session::new(g);
            pass(&mut s);
            pass(&mut s);
            settle(&mut s);
            let base = zone(s.duel(), SeatZone::Base);
            let members = s.duel().zone_members(base).unwrap();
            assert_eq!(members.len(), base_before + if eligible { 2 } else { 0 });
            if eligible {
                for &gold in &members[base_before..] {
                    assert_eq!(s.duel().is_token(gold), Some(true));
                    assert_eq!(pose(s.duel(), gold), EXHAUSTED);
                }
            }
        }
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn draven_vanquisher_pays_fury_on_role_and_creates_exhausted_gold_on_combat_win() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for pay in [false, true] {
            let mut g = funded(&pack);
            let field = g.zones().fields[0];
            let fighter = place(&mut g, "riftbound:draven-vanquisher", A, field);
            let bench = put(&mut g, "draven-vanquisher", A, SeatZone::Base);
            place(&mut g, "riftbound:combat-chef", B, field);
            let fury = g.rules.runes.power(RuneDomain::Fury);
            fight(&mut g, A);
            let mut s = Session::new(g);
            settle(&mut s);
            choose(&mut s, |c| {
                c.kind
                    == if pay {
                        PAY_TRIGGER_FEE
                    } else {
                        SKIP_TRIGGER_FEE
                    }
            });
            settle(&mut s);
            assert_eq!(might(s.duel(), fighter), if pay { 6 } else { 4 });
            assert_eq!(might(s.duel(), bench), 4);
            assert_eq!(s.duel().resources.amount(A, fury), Some(4 - u32::from(pay)));
            pass(&mut s);
            pass(&mut s);
            settle(&mut s);
            let base = zone(s.duel(), SeatZone::Base);
            let members = s.duel().zone_members(base).unwrap();
            let golds: Vec<_> = members
                .iter()
                .copied()
                .filter(|&e| s.duel().is_token(e) == Some(true))
                .collect();
            assert_eq!(golds.len(), usize::from(pay));
            if pay {
                assert_eq!(pose(s.duel(), golds[0]), EXHAUSTED);
            }
        }
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn ava_achiever_pays_mind_power_to_play_hidden_unit_here_or_decline() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for pay in [false, true] {
            let mut g = funded(&pack);
            let field = g.zones().fields[0];
            place(&mut g, "riftbound:ava-achiever", A, field);
            place(&mut g, "riftbound:mountain-drake", B, field);
            let hidden_unit = put(&mut g, "blastcone-fae", A, SeatZone::Hand);
            let plain_unit = put(&mut g, "veteran-poro", A, SeatZone::Hand);
            let mind = g.rules.runes.power(RuneDomain::Mind);
            let energy = g.rules.runes.energy();
            fight(&mut g, A);
            let mut s = Session::new(g);
            settle(&mut s);
            choose(&mut s, |c| {
                c.kind
                    == if pay {
                        PAY_TRIGGER_FEE
                    } else {
                        SKIP_TRIGGER_FEE
                    }
            });
            if pay {
                settle(&mut s);
                let shown = candidates(&mut s);
                assert!(shown.contains(&hidden_unit));
                assert!(!shown.contains(&plain_unit));
                select(&mut s, hidden_unit);
                choose(&mut s, |c| {
                    c.kind == SELECT_INSTRUCTED_UNIT_DESTINATION && c.aux == u16::from(field.0)
                });
            }
            settle(&mut s);
            assert_eq!(s.duel().resources.amount(A, mind), Some(4 - u32::from(pay)));
            assert_eq!(s.duel().resources.amount(A, energy), Some(20));
            if pay {
                let played = s.duel().world().bind_entity(hidden_unit.entity).unwrap();
                assert_eq!(at(s.duel(), played), field);
            } else {
                assert_eq!(at(s.duel(), hidden_unit), zone(s.duel(), SeatZone::Hand));
            }
        }
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn kai_sa_replays_trash_spell_strictly_cheaper_than_points_without_energy_then_recycles() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let [field, other] = g.zones().fields;
        let kaisa = place(&mut g, "riftbound:kai-sa-evolutionary", A, field);
        assert_eq!(
            g.has_keyword(kaisa, pack_symbol(g.pack, "keyword", "Ganking").unwrap()),
            Some(true)
        );
        place(&mut g, "riftbound:veteran-poro", B, field);
        let victim = place(&mut g, "riftbound:mountain-drake", B, other);
        let cheap = put(&mut g, "consuming-curse", A, SeatZone::Trash);
        let equal = put(&mut g, "call-to-battle", A, SeatZone::Trash);
        g.turn
            .scores_mut()
            .gain_points(
                crate::points::PointAward {
                    actor: A,
                    amount: 2,
                    reason: crate::points::PointReason::CardEffect,
                    site: None,
                },
                false,
                false,
            )
            .unwrap();
        g.resources.set(A, g.rules.runes.energy(), 0).unwrap();
        fight(&mut g, A);
        let mut s = Session::new(g);
        pass(&mut s);
        pass(&mut s);
        settle(&mut s);
        assert_eq!(s.duel().turn.scores().points(A).unwrap(), 3);
        let offered = candidates(&mut s);
        assert_eq!(offered, vec![cheap]);
        assert!(!offered.contains(&equal));
        select(&mut s, cheap);
        select(&mut s, victim);
        settle(&mut s);
        assert_eq!(counter(s.duel(), victim, "damage"), 2);
        let recycled = s.duel().world().bind_entity(cheap.entity).unwrap();
        assert_eq!(at(s.duel(), recycled), zone(s.duel(), SeatZone::Deck));
        assert_eq!(at(s.duel(), equal), zone(s.duel(), SeatZone::Trash));
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn lucian_gunslinger_deals_current_assault_value_on_attack() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for equipped in [false, true] {
            let mut g = funded(&pack);
            let field = g.zones().fields[0];
            let lucian = place(&mut g, "riftbound:lucian-gunslinger", A, field);
            let enemy = place(&mut g, "riftbound:mountain-drake", B, field);
            let far_enemy = put(&mut g, "mountain-drake", B, SeatZone::Base);
            if equipped {
                put(&mut g, "purifier", A, SeatZone::Legend);
                let sword = put(&mut g, "b-f-sword", A, SeatZone::Base);
                let rel = pack_symbol(g.pack, "relation", "attached").unwrap();
                g.facts.set_relation(rel, sword, lucian, true);
            }
            fight(&mut g, A);
            let mut s = Session::new(g);
            let offered = candidates(&mut s);
            assert!(offered.contains(&enemy));
            assert!(!offered.contains(&far_enemy));
            select(&mut s, enemy);
            settle(&mut s);
            assert_eq!(counter(s.duel(), enemy, "damage"), 1 + i32::from(equipped));
        }
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn dame_the_despoiler_matches_stronger_local_unit_plus_one_only_when_empowered() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut unempowered = funded(&pack);
        let field = unempowered.zones().fields[0];
        let plain = place(&mut unempowered, "riftbound:dame-the-despoiler", A, field);
        place(&mut unempowered, "riftbound:mountain-drake", B, field);
        assert_eq!(might(&unempowered, plain), 5);
        fight(&mut unempowered, A);
        assert!(unempowered.pending_triggers.is_empty());

        for (target_slug, expected_might) in [
            ("riftbound:mountain-drake", 11),
            ("riftbound:veteran-poro", 6),
        ] {
            let mut g = funded(&pack);
            let field = g.zones().fields[0];
            let dame = place(&mut g, "riftbound:dame-the-despoiler", A, field);
            let foe = place(&mut g, target_slug, B, field);
            let mut s = Session::new(g);
            act(&mut s, dame, PriorityActionKind::ActivateGear, None);
            settle(&mut s);
            assert_eq!(counter(s.duel(), dame, "empowered"), 1);
            assert_eq!(might(s.duel(), dame), 5);
            let mut g = fork(&s);
            fight(&mut g, A);
            let mut s = Session::new(g);
            select(&mut s, foe);
            settle(&mut s);
            assert_eq!(might(s.duel(), dame), expected_might);
        }
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn twisted_fate_reveals_and_recycles_top_rune_then_resolves_domain_reflexive_mode() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for (rune_slug, mode) in [
            ("fury-rune", "fury"),
            ("mind-rune", "mind"),
            ("order-rune", "order"),
            ("calm-rune", "none"),
        ] {
            let mut g = funded(&pack);
            let [field, other] = g.zones().fields;
            let rune_deck = g.zones().owned(A, SeatZone::RuneDeck).unwrap();
            for existing in g.zone_members(rune_deck).unwrap() {
                g.entry.world.retire_entity(existing).unwrap();
            }
            let top_rune = put(&mut g, rune_slug, A, SeatZone::RuneDeck);
            put(&mut g, "calm-rune", A, SeatZone::RuneDeck);
            place(&mut g, "riftbound:twisted-fate-gambler", A, field);
            let primary = place(&mut g, "riftbound:mountain-drake", B, field);
            let splash = place(&mut g, "riftbound:combat-chef", B, field);
            let elsewhere = place(&mut g, "riftbound:combat-chef", B, other);
            let hand_before = count(&g, A, SeatZone::Hand);
            fight(&mut g, A);
            let mut s = Session::new(g);
            settle(&mut s);
            match mode {
                "fury" => {
                    select(&mut s, primary);
                    settle(&mut s);
                    assert_eq!(counter(s.duel(), primary, "damage"), 2);
                    assert_eq!(counter(s.duel(), splash, "damage"), 1);
                    assert_eq!(counter(s.duel(), elsewhere, "damage"), 0);
                }
                "mind" => {
                    assert_eq!(count(s.duel(), A, SeatZone::Hand), hand_before + 1);
                }
                "order" => {
                    select(&mut s, elsewhere);
                    settle(&mut s);
                    assert_eq!(s.duel().can_assign_combat_damage(elsewhere), Some(false));
                }
                _ => {
                    assert_eq!(count(s.duel(), A, SeatZone::Hand), hand_before);
                    assert_eq!(counter(s.duel(), primary, "damage"), 0);
                }
            }
            let deck_members = s.duel().world().members(rune_deck).unwrap();
            assert_eq!(deck_members.last(), Some(&top_rune.entity));
        }
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn counter_strike_prevents_only_the_next_damage_instance_and_draws_one() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let field = g.zones().fields[0];
        let ally = place(&mut g, "riftbound:mountain-drake", A, field);
        let shield = put(&mut g, "counter-strike", A, SeatZone::Hand);
        let hit_one = put(&mut g, "disintegrate", A, SeatZone::Hand);
        let hit_two = put(&mut g, "disintegrate", A, SeatZone::Hand);
        let hand_before = count(&g, A, SeatZone::Hand);
        let mut s = Session::new(g);
        cast(&mut s, shield, ally);
        assert_eq!(count(s.duel(), A, SeatZone::Hand), hand_before);
        cast(&mut s, hit_one, ally);
        assert_eq!(counter(s.duel(), ally, "damage"), 0);
        cast(&mut s, hit_two, ally);
        assert_eq!(counter(s.duel(), ally, "damage"), 3);
    }
}

mod abilities {
    use super::*;

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn dramatic_visionary_triggers_deathknell_predict_two() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let deck = zone(&g, SeatZone::Deck);
        for old in g.zone_members(deck).unwrap() {
            g.entry.world.retire_entity(old).unwrap();
        }
        let first = put(&mut g, "discipline", A, SeatZone::Deck);
        let second = put(&mut g, "veteran-poro", A, SeatZone::Deck);
        let third = put(&mut g, "mountain-drake", A, SeatZone::Deck);
        let visionary = put(&mut g, "dramatic-visionary", A, SeatZone::Base);
        destroy(&mut g, A, &[visionary]);
        assert_eq!(g.pending_triggers.len(), 1);
        let mut s = Session::new(g);
        settle(&mut s);
        submit(&mut s, SessionInput::Set(vec![0]));
        settle(&mut s);
        let order = s.duel().world().members(deck).unwrap();
        assert_eq!(order[0], second.entity);
        assert_eq!(order[1], third.entity);
        assert_eq!(order[2], first.entity);
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn eclipse_herald_readies_and_gains_might_only_when_controller_stuns_enemy() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let herald = put(&mut g, "eclipse-herald", A, SeatZone::Base);
        let own_victim = put(&mut g, "veteran-poro", A, SeatZone::Base);
        let enemy_victim = put(&mut g, "veteran-poro", B, SeatZone::Base);
        g.entry
            .world
            .set_orientation(herald.entity, EXHAUSTED)
            .unwrap();
        let self_stun = put(&mut g, "rune-prison", A, SeatZone::Hand);
        let enemy_stun = put(&mut g, "rune-prison", A, SeatZone::Hand);
        let mut s = Session::new(g);
        cast(&mut s, self_stun, own_victim);
        assert_eq!(pose(s.duel(), herald), EXHAUSTED);
        assert_eq!(might(s.duel(), herald), 7);
        cast(&mut s, enemy_stun, enemy_victim);
        assert_eq!(pose(s.duel(), herald), READY);
        assert_eq!(might(s.duel(), herald), 8);
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn jae_medarda_draws_when_controller_targets_him_with_spell_not_opponent() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let jae = put(&mut g, "jae-medarda", A, SeatZone::Base);
        let own_spell = put(&mut g, "rune-prison", A, SeatZone::Hand);
        let opp_spell = put(&mut g, "rune-prison", B, SeatZone::Hand);
        let hand_before = count(&g, A, SeatZone::Hand);
        let mut s = Session::new(g);
        act(&mut s, own_spell, PriorityActionKind::PlaySpell, None);
        select(&mut s, jae);
        settle(&mut s);
        assert_eq!(count(s.duel(), A, SeatZone::Hand), hand_before);
        let mut g = fork(&s);
        advance_turn(&mut g, A);
        fund(&mut g);
        let hand_after_own = count(&g, A, SeatZone::Hand);
        let mut s = Session::new(g);
        act(&mut s, opp_spell, PriorityActionKind::PlaySpell, None);
        select(&mut s, jae);
        settle(&mut s);
        assert_eq!(count(s.duel(), A, SeatZone::Hand), hand_after_own);
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn kato_the_arm_shares_current_might_and_keywords_with_another_ally_on_battlefield_move() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let field = g.zones().fields[0];
        let base = zone(&g, SeatZone::Base);
        let kato = put(&mut g, "kato-the-arm", A, SeatZone::Base);
        let ally = put(&mut g, "veteran-poro", A, SeatZone::Base);
        buff(&mut g, A, kato);
        assert_eq!(might(&g, kato), 4);
        g.relocate_units(
            A,
            [VmMoveRoute {
                entity: kato,
                destination: field,
            }],
        )
        .unwrap();
        assert_eq!(g.pending_triggers.len(), 1);
        let mut s = Session::new(g);
        assert_eq!(candidates(&mut s), vec![ally]);
        select(&mut s, ally);
        settle(&mut s);
        assert_eq!(might(s.duel(), ally), 6);
        let deflect = pack_symbol(s.duel().pack, "keyword", "Deflect").unwrap();
        assert_eq!(s.duel().has_keyword(ally, deflect), Some(true));
        let mut g = s.duel().clone();
        g.relocate_units(
            A,
            [VmMoveRoute {
                entity: kato,
                destination: base,
            }],
        )
        .unwrap();
        assert!(g.pending_triggers.is_empty());
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn maduli_cannot_be_readied_and_breaches_only_weaker_occupied_enemy_battlefield() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let [strong_field, weak_field] = g.zones().fields;
        let maduli = put(&mut g, "maduli-the-gatekeeper", A, SeatZone::Base);
        g.entry
            .world
            .set_orientation(maduli.entity, EXHAUSTED)
            .unwrap();
        advance_turn(&mut g, A);
        advance_turn(&mut g, B);
        fund(&mut g);
        assert_eq!(pose(&g, maduli), EXHAUSTED);
        buff(&mut g, A, maduli);
        let overt = put(&mut g, "overt-operation", A, SeatZone::Hand);
        let mut s = Session::new(g);
        act(&mut s, overt, PriorityActionKind::PlaySpell, None);
        settle(&mut s);
        submit(&mut s, SessionInput::Set(vec![0]));
        settle(&mut s);
        assert_eq!(pose(s.duel(), maduli), EXHAUSTED);

        let mut g = s.duel().clone();
        g.invalidate_priority_ballot();
        g.fields[0].controller = Some(B);
        g.fields[1].controller = Some(B);
        g.sync_site_controllers();
        place(&mut g, "riftbound:mountain-drake", B, strong_field);
        place(&mut g, "riftbound:combat-chef", B, weak_field);
        let weak_card = g.entry.battlefields[1].card;
        let mut s = Session::new(g);
        act(&mut s, maduli, PriorityActionKind::ActivateGear, None);
        assert_eq!(candidates(&mut s), vec![weak_card]);
        select(&mut s, weak_card);
        settle(&mut s);
        assert_eq!(at(s.duel(), maduli), weak_field);
        assert_eq!(pose(s.duel(), maduli), EXHAUSTED);
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn profiteer_declares_target_before_disempowering_controlled_object_to_empower_target() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut no_donor = funded(&pack);
        let plain_profiteer = put(&mut no_donor, "profiteer", A, SeatZone::Hand);
        put(&mut no_donor, "veteran-poro", A, SeatZone::Base);
        let base = zone(&no_donor, SeatZone::Base);
        let mut s = Session::new(no_donor);
        act(
            &mut s,
            plain_profiteer,
            PriorityActionKind::PlayUnit,
            Some(base),
        );
        let req = settle(&mut s);
        let kinds: Vec<_> = s
            .observe(req.actor)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .map(|c| c.kind)
            .collect();
        assert_eq!(kinds, vec![SKIP_TRIGGER_FEE]);
        choose(&mut s, |c| c.kind == SKIP_TRIGGER_FEE);
        assert!(s.duel().pending_triggers.is_empty());

        let mut g = funded(&pack);
        let donor = put(&mut g, "dame-the-despoiler", A, SeatZone::Base);
        let recipient = put(&mut g, "b-f-sword", A, SeatZone::Base);
        let profiteer = put(&mut g, "profiteer", A, SeatZone::Hand);
        let base = zone(&g, SeatZone::Base);
        let mut s = Session::new(g);
        act(&mut s, donor, PriorityActionKind::ActivateGear, None);
        settle(&mut s);
        assert_eq!(counter(s.duel(), donor, "empowered"), 1);
        act(&mut s, profiteer, PriorityActionKind::PlayUnit, Some(base));
        settle(&mut s);
        choose(&mut s, |c| c.kind == PAY_TRIGGER_FEE);
        assert!(candidates(&mut s).contains(&recipient));
        select(&mut s, recipient);
        assert_eq!(candidates(&mut s), vec![donor]);
        select(&mut s, donor);
        assert_eq!(counter(s.duel(), donor, "empowered"), 0);
        settle(&mut s);
        assert_eq!(counter(s.duel(), recipient, "empowered"), 1);
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn raging_soul_gains_assault_and_ganking_only_after_own_discard_this_turn() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let soul = put(&mut g, "raging-soul", A, SeatZone::Base);
        let assault = pack_symbol(g.pack, "keyword", "Assault").unwrap();
        let ganking = pack_symbol(g.pack, "keyword", "Ganking").unwrap();
        assert_eq!(g.has_keyword(soul, assault), Some(false));
        assert_eq!(g.has_keyword(soul, ganking), Some(false));
        let opp_card = put(&mut g, "discipline", B, SeatZone::Hand);
        let opp_trash = g.zones().owned(B, SeatZone::Trash).unwrap();
        g.discard_hand_cards(B, &[opp_card], opp_trash).unwrap();
        assert_eq!(g.has_keyword(soul, ganking), Some(false));
        let own_card = put(&mut g, "discipline", A, SeatZone::Hand);
        let own_trash = zone(&g, SeatZone::Trash);
        g.discard_hand_cards(A, &[own_card], own_trash).unwrap();
        assert_eq!(g.has_keyword(soul, assault), Some(true));
        assert_eq!(g.has_keyword(soul, ganking), Some(true));
        advance_turn(&mut g, A);
        assert_eq!(g.has_keyword(soul, ganking), Some(false));
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn scrapheap_draws_when_played_discarded_or_killed() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let first = put(&mut g, "scrapheap", A, SeatZone::Hand);
        let second = put(&mut g, "scrapheap", A, SeatZone::Hand);
        put(&mut g, "scrapheap", A, SeatZone::Trash);
        let before = count(&g, A, SeatZone::Hand);
        let mut s = Session::new(g);
        act(&mut s, first, PriorityActionKind::PlayGear, None);
        settle(&mut s);
        assert_eq!(count(s.duel(), A, SeatZone::Hand), before);
        let live_first = s.duel().world().bind_entity(first.entity).unwrap();
        let mut g = fork(&s);
        destroy(&mut g, A, &[live_first]);
        let mut s = Session::new(g);
        settle(&mut s);
        assert_eq!(count(s.duel(), A, SeatZone::Hand), before + 1);
        let mut g = fork(&s);
        let trash = zone(&g, SeatZone::Trash);
        g.discard_hand_cards(A, &[second], trash).unwrap();
        assert_eq!(g.pending_triggers.len(), 1);
        let mut s = Session::new(g);
        settle(&mut s);
        assert_eq!(count(s.duel(), A, SeatZone::Hand), before + 1);
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn scrutinizing_scope_recycles_on_correct_opponent_type_guess_and_draws_on_wrong_guess() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for (guess_option, should_draw) in [(0u16, false), (2u16, true)] {
            let mut g = funded(&pack);
            let deck = zone(&g, SeatZone::Deck);
            for old in g.zone_members(deck).unwrap() {
                g.entry.world.retire_entity(old).unwrap();
            }
            let top = put(&mut g, "veteran-poro", A, SeatZone::Deck);
            put(&mut g, "discipline", A, SeatZone::Deck);
            let scope = put(&mut g, "scrutinizing-scope", A, SeatZone::Base);
            let hand_before = count(&g, A, SeatZone::Hand);
            let mut s = Session::new(g);
            act(&mut s, scope, PriorityActionKind::ActivateGear, None);
            let prompt = settle(&mut s);
            assert_eq!(prompt.actor, B);
            submit(&mut s, SessionInput::Option(guess_option));
            settle(&mut s);
            assert_eq!(pose(s.duel(), scope), EXHAUSTED);
            assert_eq!(
                count(s.duel(), A, SeatZone::Hand),
                hand_before + usize::from(should_draw)
            );
            if !should_draw {
                assert_eq!(
                    s.duel().world().members(deck).unwrap().last(),
                    Some(&top.entity)
                );
            }
        }
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn shard_of_undoing_forces_opponent_sacrifice_only_on_first_own_beginning_death() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        put(&mut g, "shard-of-undoing", A, SeatZone::Base);
        let main_casualty = put(&mut g, "veteran-poro", A, SeatZone::Base);
        let beg_one = put(&mut g, "veteran-poro", A, SeatZone::Base);
        let beg_two = put(&mut g, "veteran-poro", A, SeatZone::Base);
        let after_beg = put(&mut g, "veteran-poro", A, SeatZone::Base);
        let opp_one = put(&mut g, "veteran-poro", B, SeatZone::Base);
        let opp_two = put(&mut g, "mountain-drake", B, SeatZone::Base);
        destroy(&mut g, A, &[main_casualty]);
        assert!(g.pending_triggers.is_empty());

        advance_turn(&mut g, A);
        g.begin_ending(B).unwrap();
        g.finish_ending().unwrap();
        g.awaken(false).unwrap();
        g.capture_beginning().unwrap();
        destroy(&mut g, A, &[beg_one, beg_two]);
        assert_eq!(g.pending_triggers.len(), 1);
        let mut s = Session::new(g);
        let prompt = settle(&mut s);
        assert_eq!(prompt.actor, B);
        select(&mut s, opp_one);
        settle(&mut s);
        assert!(!s.duel().is_live(opp_one));
        assert!(s.duel().is_live(opp_two));
        let mut g = fork(&s);
        assert_eq!(g.turn.phase(), crate::turn::TurnPhase::Main);
        destroy(&mut g, A, &[after_beg]);
        assert!(g.pending_triggers.is_empty());
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn simian_ancestor_and_wizened_elder_react_to_buff_state() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let simian = put(&mut g, "simian-ancestor", A, SeatZone::Base);
        let elder = put(&mut g, "wizened-elder", A, SeatZone::Base);
        assert_eq!(might(&g, elder), 4);
        g.entry
            .world
            .set_orientation(simian.entity, EXHAUSTED)
            .unwrap();
        buff(&mut g, A, elder);
        assert!(g.pending_triggers.is_empty());
        assert_eq!(might(&g, elder), 6);
        assert_eq!(pose(&g, simian), EXHAUSTED);
        buff(&mut g, A, simian);
        assert_eq!(g.pending_triggers.len(), 1);
        let mut s = Session::new(g);
        settle(&mut s);
        assert_eq!(pose(s.duel(), simian), READY);
        let mut g = s.duel().clone();
        g.spend_unit_buff(elder).unwrap();
        assert_eq!(might(&g, elder), 4);
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn solari_shrine_exhausts_to_draw_only_when_controller_kills_stunned_enemy() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let field = g.zones().fields[0];
        let shrine = put(&mut g, "solari-shrine", A, SeatZone::Base);
        let plain_enemy = place(&mut g, "riftbound:veteran-poro", B, field);
        let stunned_enemy = place(&mut g, "riftbound:veteran-poro", B, field);
        let stun_spell = put(&mut g, "rune-prison", A, SeatZone::Hand);
        let kill_one = put(&mut g, "consuming-curse", A, SeatZone::Hand);
        let kill_two = put(&mut g, "consuming-curse", A, SeatZone::Hand);
        let mut s = Session::new(g);
        cast(&mut s, kill_one, plain_enemy);
        assert_eq!(pose(s.duel(), shrine), READY);
        cast(&mut s, stun_spell, stunned_enemy);
        let hand_before = count(s.duel(), A, SeatZone::Hand);
        act(&mut s, kill_two, PriorityActionKind::PlaySpell, None);
        select(&mut s, stunned_enemy);
        settle(&mut s);
        choose(&mut s, |c| c.kind == PAY_TRIGGER_FEE);
        settle(&mut s);
        assert_eq!(pose(s.duel(), shrine), EXHAUSTED);
        assert_eq!(count(s.duel(), A, SeatZone::Hand), hand_before);
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn stealthy_pursuer_optionally_follows_another_friendly_unit_moving_from_same_zone() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for accept in [false, true] {
            let mut g = funded(&pack);
            let [field, other] = g.zones().fields;
            let base = zone(&g, SeatZone::Base);
            let pursuer = put(&mut g, "stealthy-pursuer", A, SeatZone::Base);
            let local_ally = put(&mut g, "veteran-poro", A, SeatZone::Base);
            let remote_ally = place(&mut g, "riftbound:veteran-poro", A, field);
            g.relocate_units(
                A,
                [VmMoveRoute {
                    entity: remote_ally,
                    destination: other,
                }],
            )
            .unwrap();
            assert!(g.pending_triggers.is_empty());
            g.relocate_units(
                A,
                [VmMoveRoute {
                    entity: local_ally,
                    destination: field,
                }],
            )
            .unwrap();
            assert_eq!(g.pending_triggers.len(), 1);
            let mut s = Session::new(g);
            submit(&mut s, SessionInput::Option(u16::from(!accept)));
            settle(&mut s);
            assert_eq!(at(s.duel(), pursuer), if accept { field } else { base });
        }
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn udyr_wildman_spends_own_buff_and_tracks_each_mode_once_per_turn_per_incarnation() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let field = g.zones().fields[0];
        let udyr = put(&mut g, "udyr-wildman", A, SeatZone::Base);
        let foe = place(&mut g, "riftbound:mountain-drake", B, field);
        assert_eq!(
            g.discover_gear_activations(A)
                .unwrap()
                .iter()
                .filter(|o| o.source == udyr)
                .count(),
            0
        );
        g.entry
            .world
            .set_orientation(udyr.entity, EXHAUSTED)
            .unwrap();
        for expected_remaining in (1..=4).rev() {
            buff(&mut g, A, udyr);
            let opts: Vec<_> = g
                .discover_gear_activations(A)
                .unwrap()
                .into_iter()
                .filter(|o| o.source == udyr)
                .collect();
            assert_eq!(opts.len(), expected_remaining);
            let slot = opts[0].slot;
            let mut s = Session::new(g);
            let _ = next(&mut s);
            let handle = public_projection_tests::handle(s.duel(), A, udyr);
            choose(&mut s, |c| {
                c.kind == PriorityActionKind::ActivateGear as u16
                    && c.subject == Some(handle)
                    && c.aux == slot
            });
            if !matches!(s.duel().turn.priority().window(), Window::SpellPriority(_)) {
                select(&mut s, foe);
            }
            settle(&mut s);
            g = s.duel().clone();
            g.invalidate_priority_ballot();
            assert_eq!(counter(&g, udyr, "buff"), 0);
        }
        assert_eq!(counter(&g, foe, "damage"), 2);
        assert_eq!(g.can_assign_combat_damage(foe), Some(false));
        assert_eq!(pose(&g, udyr), READY);
        assert_eq!(
            g.has_keyword(udyr, pack_symbol(g.pack, "keyword", "Ganking").unwrap()),
            Some(true)
        );
        buff(&mut g, A, udyr);
        assert_eq!(
            g.discover_gear_activations(A)
                .unwrap()
                .iter()
                .filter(|o| o.source == udyr)
                .count(),
            0
        );
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn unlicensed_armory_registers_one_shot_paid_fury_death_recall_for_chosen_ally() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let field = g.zones().fields[0];
        let armory = put(&mut g, "unlicensed-armory", A, SeatZone::Base);
        let discard_fodder = put(&mut g, "discipline", A, SeatZone::Hand);
        let ally = place(&mut g, "riftbound:mountain-drake", A, field);
        let kill_spell = put(&mut g, "vengeance", A, SeatZone::Hand);
        let second_kill = put(&mut g, "vengeance", A, SeatZone::Hand);
        let fury = g.rules.runes.power(RuneDomain::Fury);
        let mut s = Session::new(g);
        act(&mut s, armory, PriorityActionKind::ActivateGear, None);
        select(&mut s, ally);
        select(&mut s, discard_fodder);
        settle(&mut s);
        assert_eq!(pose(s.duel(), armory), EXHAUSTED);
        let mut g = s.duel().clone();
        g.invalidate_priority_ballot();
        g.facts
            .set_counter(ally, pack_symbol(g.pack, "counter", "damage").unwrap(), 2);
        let mut s = Session::new(g);
        act(&mut s, kill_spell, PriorityActionKind::PlaySpell, None);
        select(&mut s, ally);
        settle(&mut s);
        choose(&mut s, |c| {
            c.kind == session::SELECT_DEATH_REPLACEMENT && c.aux == 10
        });
        settle(&mut s);
        assert_eq!(at(s.duel(), ally), zone(s.duel(), SeatZone::Base));
        assert_eq!(counter(s.duel(), ally, "damage"), 0);
        assert_eq!(pose(s.duel(), ally), EXHAUSTED);
        assert_eq!(s.duel().resources.amount(A, fury), Some(3));
        let mut g = s.duel().clone();
        g.invalidate_priority_ballot();
        fund(&mut g);
        let mut s = Session::new(g);
        cast(&mut s, second_kill, ally);
        assert!(!s.duel().is_live(ally));
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn vanguard_helm_buffs_another_ally_only_when_a_buffed_friendly_unit_dies() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        put(&mut g, "vanguard-helm", A, SeatZone::Base);
        let unbuffed = put(&mut g, "veteran-poro", A, SeatZone::Base);
        let buffed_casualty = put(&mut g, "veteran-poro", A, SeatZone::Base);
        let survivor = put(&mut g, "veteran-poro", A, SeatZone::Base);
        buff(&mut g, A, buffed_casualty);
        destroy(&mut g, A, &[unbuffed]);
        assert!(g.pending_triggers.is_empty());
        destroy(&mut g, A, &[buffed_casualty]);
        assert_eq!(g.pending_triggers.len(), 1);
        let mut s = Session::new(g);
        assert_eq!(candidates(&mut s), vec![survivor]);
        select(&mut s, survivor);
        settle(&mut s);
        assert_eq!(counter(s.duel(), survivor, "buff"), 1);
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn wraith_of_echoes_draws_only_on_the_first_friendly_unit_death_each_turn() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        put(&mut g, "wraith-of-echoes", A, SeatZone::Base);
        let enemy = put(&mut g, "veteran-poro", B, SeatZone::Base);
        let ally_one = put(&mut g, "veteran-poro", A, SeatZone::Base);
        let ally_two = put(&mut g, "veteran-poro", A, SeatZone::Base);
        let before = count(&g, A, SeatZone::Hand);
        destroy(&mut g, A, &[enemy]);
        assert!(g.pending_triggers.is_empty());
        destroy(&mut g, A, &[ally_one]);
        assert_eq!(g.pending_triggers.len(), 1);
        let mut s = Session::new(g);
        settle(&mut s);
        assert_eq!(count(s.duel(), A, SeatZone::Hand), before + 1);
        let mut g = s.duel().clone();
        destroy(&mut g, A, &[ally_two]);
        assert!(g.pending_triggers.is_empty());

        let mut own = funded(&pack);
        let wraith = put(&mut own, "wraith-of-echoes", A, SeatZone::Base);
        let hand_before = count(&own, A, SeatZone::Hand);
        destroy(&mut own, A, &[wraith]);
        assert_eq!(own.pending_triggers.len(), 1);
        let mut s = Session::new(own);
        settle(&mut s);
        assert_eq!(count(s.duel(), A, SeatZone::Hand), hand_before + 1);
    }
}

mod play_cards {
    use super::*;

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn call_to_battle_moves_ally_to_friendly_field_then_delegates_enemy_move() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let [friendly_field, enemy_field] = g.zones().fields;
        g.fields[0].controller = Some(A);
        g.fields[1].controller = Some(B);
        g.sync_site_controllers();
        let friendly_site_card = g.entry.battlefields[0].card;
        let mover = put(&mut g, "veteran-poro", A, SeatZone::Base);
        let opp_mover = place(&mut g, "riftbound:combat-chef", B, enemy_field);
        let spell = put(&mut g, "call-to-battle", A, SeatZone::Hand);
        let mut s = Session::new(g);
        act(&mut s, spell, PriorityActionKind::PlaySpell, None);
        select(&mut s, mover);
        assert_eq!(candidates(&mut s), vec![friendly_site_card]);
        select(&mut s, friendly_site_card);
        let prompt = settle(&mut s);
        assert_eq!(prompt.actor, B);
        select(&mut s, opp_mover);
        settle(&mut s);
        assert_eq!(at(s.duel(), mover), friendly_field);
        assert_eq!(at(s.duel(), opp_mover), friendly_field);
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn consuming_curse_adds_one_bonus_damage_per_same_name_in_caster_trash() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let field = g.zones().fields[0];
        let victim = place(&mut g, "riftbound:mountain-drake", B, field);
        put(&mut g, "consuming-curse", B, SeatZone::Trash);
        let first = put(&mut g, "consuming-curse", A, SeatZone::Hand);
        let second = put(&mut g, "consuming-curse", A, SeatZone::Hand);
        let mut s = Session::new(g);
        cast(&mut s, first, victim);
        assert_eq!(counter(s.duel(), victim, "damage"), 2);
        cast(&mut s, second, victim);
        assert_eq!(counter(s.duel(), victim, "damage"), 5);
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn dancing_grenade_offers_victim_controller_rainbow_replay_with_cumulative_bonus() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let victim_b = put(&mut g, "mountain-drake", B, SeatZone::Base);
        let victim_a = put(&mut g, "mountain-drake", A, SeatZone::Base);
        let grenade = put(&mut g, "dancing-grenade", A, SeatZone::Hand);
        let mut s = Session::new(g);
        act(&mut s, grenade, PriorityActionKind::PlaySpell, None);
        select(&mut s, victim_b);
        let prompt_b = settle(&mut s);
        assert_eq!(counter(s.duel(), victim_b, "damage"), 2);
        assert_eq!(prompt_b.actor, B);
        select(&mut s, victim_a);
        let prompt_a = settle(&mut s);
        assert_eq!(counter(s.duel(), victim_a, "damage"), 3);
        assert_eq!(prompt_a.actor, A);
        choose(&mut s, |c| c.subject.is_none());
        settle(&mut s);
        let final_grenade = s.duel().world().bind_entity(grenade.entity).unwrap();
        assert_eq!(at(s.duel(), final_grenade), zone(s.duel(), SeatZone::Trash));
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn king_s_edict_forces_opponent_to_choose_and_kill_non_caster_unit() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let own_unit = put(&mut g, "veteran-poro", A, SeatZone::Base);
        let opp_keep = put(&mut g, "mountain-drake", B, SeatZone::Base);
        let opp_lose = put(&mut g, "veteran-poro", B, SeatZone::Base);
        let edict = put(&mut g, "king-s-edict", A, SeatZone::Hand);
        let mut s = Session::new(g);
        act(&mut s, edict, PriorityActionKind::PlaySpell, None);
        let prompt = settle(&mut s);
        assert_eq!(prompt.actor, B);
        let offered = candidates(&mut s);
        assert!(!offered.contains(&own_unit));
        assert!(offered.contains(&opp_keep) && offered.contains(&opp_lose));
        select(&mut s, opp_lose);
        settle(&mut s);
        assert!(!s.duel().is_live(opp_lose));
        assert!(s.duel().is_live(opp_keep));
        assert!(s.duel().is_live(own_unit));
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn last_stand_doubles_friendly_unit_might_and_destroys_it_at_next_beginning() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let chef = put(&mut g, "combat-chef", A, SeatZone::Base);
        let spell = put(&mut g, "last-stand", A, SeatZone::Hand);
        let mut s = Session::new(g);
        cast(&mut s, spell, chef);
        assert_eq!(might(s.duel(), chef), 10);
        let mut g = s.duel().clone();
        advance_turn(&mut g, A);
        assert!(g.is_live(chef));
        assert_eq!(might(&g, chef), 5);
        g.begin_ending(B).unwrap();
        g.finish_ending().unwrap();
        g.awaken(false).unwrap();
        g.capture_beginning().unwrap();
        let mut s = Session::new(g);
        settle(&mut s);
        assert!(!s.duel().is_live(chef));
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn overt_operation_spends_chosen_buffs_to_ready_then_buffs_all_friendly_units() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let buffed_ally = put(&mut g, "veteran-poro", A, SeatZone::Base);
        let plain_ally = put(&mut g, "veteran-poro", A, SeatZone::Base);
        buff(&mut g, A, buffed_ally);
        for unit in [buffed_ally, plain_ally] {
            g.entry
                .world
                .set_orientation(unit.entity, EXHAUSTED)
                .unwrap();
        }
        let spell = put(&mut g, "overt-operation", A, SeatZone::Hand);
        let mut s = Session::new(g);
        act(&mut s, spell, PriorityActionKind::PlaySpell, None);
        settle(&mut s);
        assert_eq!(candidates(&mut s), vec![buffed_ally]);
        submit(&mut s, SessionInput::Set(vec![0]));
        settle(&mut s);
        assert_eq!(pose(s.duel(), buffed_ally), READY);
        assert_eq!(pose(s.duel(), plain_ally), EXHAUSTED);
        assert_eq!(counter(s.duel(), buffed_ally, "buff"), 1);
        assert_eq!(counter(s.duel(), plain_ally, "buff"), 1);
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn party_favors_lets_opponent_choose_cards_or_exhausted_runes_for_both_players() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for choose_runes in [false, true] {
            let mut g = funded(&pack);
            let spell = put(&mut g, "party-favors", A, SeatZone::Hand);
            let hand_a = count(&g, A, SeatZone::Hand);
            let hand_b = count(&g, B, SeatZone::Hand);
            let runes_a = count(&g, A, SeatZone::Runes);
            let runes_b = count(&g, B, SeatZone::Runes);
            let mut s = Session::new(g);
            act(&mut s, spell, PriorityActionKind::PlaySpell, None);
            let prompt = settle(&mut s);
            assert_eq!(prompt.actor, B);
            submit(&mut s, SessionInput::Option(u16::from(choose_runes)));
            settle(&mut s);
            if choose_runes {
                assert_eq!(count(s.duel(), A, SeatZone::Runes), runes_a + 1);
                assert_eq!(count(s.duel(), B, SeatZone::Runes), runes_b + 1);
                let last_a = *s
                    .duel()
                    .zone_members(zone(s.duel(), SeatZone::Runes))
                    .unwrap()
                    .last()
                    .unwrap();
                assert_eq!(pose(s.duel(), last_a), EXHAUSTED);
            } else {
                assert_eq!(count(s.duel(), A, SeatZone::Hand), hand_a);
                assert_eq!(count(s.duel(), B, SeatZone::Hand), hand_b + 1);
            }
        }
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn wild_claw_banishes_top_five_hit_plays_at_five_discount_recycles_rest_and_empowers() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for empower in [true, false] {
            let mut g = funded(&pack);
            let deck = zone(&g, SeatZone::Deck);
            for old in g.zone_members(deck).unwrap() {
                g.entry.world.retire_entity(old).unwrap();
            }
            let s1 = put(&mut g, "discipline", A, SeatZone::Deck);
            let hit = put(&mut g, "yeti-brawler", A, SeatZone::Deck);
            let s2 = put(&mut g, "discipline", A, SeatZone::Deck);
            let s3 = put(&mut g, "discipline", A, SeatZone::Deck);
            let s4 = put(&mut g, "discipline", A, SeatZone::Deck);
            let claw = put(&mut g, "wild-claw", A, SeatZone::Hand);
            let energy = g.rules.runes.energy();
            g.resources.set(A, energy, 8).unwrap();
            let base = zone(&g, SeatZone::Base);
            let mut s = Session::new(g);
            act(&mut s, claw, PriorityActionKind::PlaySpell, None);
            settle(&mut s);
            assert_eq!(candidates(&mut s), vec![hit]);
            submit(&mut s, SessionInput::Set(vec![0]));
            choose(&mut s, |c| c.subject.is_some());
            choose(&mut s, |c| {
                c.kind == SELECT_INSTRUCTED_UNIT_DESTINATION && c.aux == u16::from(base.0)
            });
            settle(&mut s);
            let entered = s.duel().world().bind_entity(hit.entity).unwrap();
            if empower {
                select(&mut s, entered);
            } else {
                submit(&mut s, SessionInput::Set(vec![]));
            }
            settle(&mut s);
            assert_eq!(s.duel().resources.amount(A, energy), Some(0));
            assert_eq!(at(s.duel(), entered), base);
            assert_eq!(counter(s.duel(), entered, "empowered"), i32::from(empower));
            for rest in [s1, s2, s3, s4] {
                let rebound = s.duel().world().bind_entity(rest.entity).unwrap();
                assert_eq!(at(s.duel(), rebound), deck);
            }
        }
    }
}

mod economy {
    use super::*;

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn albus_ferros_spends_selected_buffs_to_channel_exhausted_runes() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let u1 = put(&mut g, "veteran-poro", A, SeatZone::Base);
        let u2 = put(&mut g, "veteran-poro", A, SeatZone::Base);
        let u3 = put(&mut g, "veteran-poro", A, SeatZone::Base);
        buff(&mut g, A, u1);
        buff(&mut g, A, u2);
        let albus = put(&mut g, "albus-ferros", A, SeatZone::Hand);
        let runes_before = count(&g, A, SeatZone::Runes);
        let base = zone(&g, SeatZone::Base);
        let mut s = Session::new(g);
        act(&mut s, albus, PriorityActionKind::PlayUnit, Some(base));
        settle(&mut s);
        let offered = candidates(&mut s);
        assert!(offered.contains(&u1) && offered.contains(&u2) && !offered.contains(&u3));
        submit(&mut s, SessionInput::Set(vec![0, 1]));
        settle(&mut s);
        assert_eq!(counter(s.duel(), u1, "buff"), 0);
        assert_eq!(counter(s.duel(), u2, "buff"), 0);
        assert_eq!(count(s.duel(), A, SeatZone::Runes), runes_before + 2);
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn bandle_soldier_and_scorchclaw_check_level_three_and_hunt_two() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for xp_amount in [2u32, 3u32] {
            let mut g = funded(&pack);
            let xp = ResourceId(pack_symbol(g.pack, "resource", "experience").unwrap() as u8);
            g.resources.set(A, xp, xp_amount).unwrap();
            let soldier = put(&mut g, "bandle-soldier", A, SeatZone::Hand);
            let claw = put(&mut g, "scorchclaw", A, SeatZone::Hand);
            let base = zone(&g, SeatZone::Base);
            let mut s = Session::new(g);
            act(&mut s, soldier, PriorityActionKind::PlayUnit, Some(base));
            settle(&mut s);
            act(&mut s, claw, PriorityActionKind::PlayUnit, Some(base));
            settle(&mut s);
            let live_soldier = s.duel().world().bind_entity(soldier.entity).unwrap();
            let live_claw = s.duel().world().bind_entity(claw.entity).unwrap();
            let expected_pose = if xp_amount >= 3 { READY } else { EXHAUSTED };
            assert_eq!(pose(s.duel(), live_soldier), expected_pose);
            assert_eq!(pose(s.duel(), live_claw), expected_pose);
            assert_eq!(might(s.duel(), live_claw), 3 + i32::from(xp_amount >= 3));
        }

        let mut hunt_game = funded(&pack);
        let xp = ResourceId(pack_symbol(hunt_game.pack, "resource", "experience").unwrap() as u8);
        let field = hunt_game.zones().fields[0];
        place(&mut hunt_game, "riftbound:scorchclaw", A, field);
        place(&mut hunt_game, "riftbound:veteran-poro", B, field);
        fight(&mut hunt_game, A);
        let mut s = Session::new(hunt_game);
        pass(&mut s);
        pass(&mut s);
        settle(&mut s);
        assert_eq!(s.duel().resources.amount(A, xp), Some(2));
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn bottled_constellation_sacrifices_three_other_permanents_at_main_start_to_score() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut too_few = funded(&pack);
        put(&mut too_few, "bottled-constellation", A, SeatZone::Base);
        put(&mut too_few, "veteran-poro", A, SeatZone::Base);
        put(&mut too_few, "b-f-sword", A, SeatZone::Base);
        too_few
            .capture_event(
                &board_event(too_few.event_kind("main_phase_start").unwrap(), A, None),
                |_, _| 0,
            )
            .unwrap();
        let mut s = Session::new(too_few);
        let _ = next(&mut s);
        assert_eq!(s.duel().turn.scores().points(A).unwrap(), 0);

        let mut g = funded(&pack);
        let bottle = put(&mut g, "bottled-constellation", A, SeatZone::Base);
        let d1 = put(&mut g, "veteran-poro", A, SeatZone::Base);
        let d2 = put(&mut g, "veteran-poro", A, SeatZone::Base);
        let d3 = put(&mut g, "b-f-sword", A, SeatZone::Base);
        g.capture_event(
            &board_event(g.event_kind("main_phase_start").unwrap(), A, None),
            |_, _| 0,
        )
        .unwrap();
        let mut s = Session::new(g);
        choose(&mut s, |c| c.kind == PAY_TRIGGER_FEE);
        let offered = candidates(&mut s);
        assert_eq!(offered.len(), 3);
        assert!(!offered.contains(&bottle));
        submit(&mut s, SessionInput::Set(vec![0, 1, 2]));
        settle(&mut s);
        assert!(!s.duel().is_live(d1) && !s.duel().is_live(d2) && !s.duel().is_live(d3));
        assert!(s.duel().is_live(bottle));
        assert_eq!(s.duel().turn.scores().points(A).unwrap(), 1);
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn commander_ledros_reduces_order_power_per_sacrificed_friendly_unit() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let order = g.rules.runes.power(RuneDomain::Order);
        for domain in RuneDomain::ALL {
            g.resources.set(A, g.rules.runes.power(domain), 0).unwrap();
        }
        g.resources.set(A, order, 2).unwrap();
        let ledros = put(&mut g, "commander-ledros", A, SeatZone::Hand);
        let sac_one = put(&mut g, "veteran-poro", A, SeatZone::Base);
        let sac_two = put(&mut g, "veteran-poro", A, SeatZone::Base);
        let base = zone(&g, SeatZone::Base);
        let mut s = Session::new(g);
        act(&mut s, ledros, PriorityActionKind::PlayUnit, Some(base));
        submit(&mut s, SessionInput::Set(vec![0, 1]));
        settle(&mut s);
        assert!(!s.duel().is_live(sac_one) && !s.duel().is_live(sac_two));
        assert_eq!(s.duel().resources.amount(A, order), Some(0));
        let entered = s.duel().world().bind_entity(ledros.entity).unwrap();
        assert_eq!(at(s.duel(), entered), base);
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn marai_spire_discounts_repeat_energy_by_one_only_while_controlled() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for controller in [Some(B), Some(A)] {
            let mut g = with_battlefield(&pack, "marai-spire");
            g.fields[0].controller = controller;
            g.sync_site_controllers();
            let field = g.zones().fields[0];
            let ally = place(&mut g, "riftbound:veteran-poro", A, field);
            let spell = put(&mut g, "blood-rush", A, SeatZone::Hand);
            let energy = g.rules.runes.energy();
            let before = g.resources.amount(A, energy).unwrap();
            let mut s = Session::new(g);
            act(&mut s, spell, PriorityActionKind::PlaySpell, None);
            choose(&mut s, |c| c.kind == crate::spells::SPELL_REPEAT_PAY_ACTION);
            select(&mut s, ally);
            select(&mut s, ally);
            settle(&mut s);
            let base_cost = s
                .duel()
                .view()
                .printed_stat(
                    s.duel().world().bind_entity(spell.entity).unwrap(),
                    pack_symbol(s.duel().pack, "stat", "energy").unwrap(),
                )
                .unwrap() as u32;
            let repeat_paid = u32::from(controller != Some(A));
            assert_eq!(
                s.duel().resources.amount(A, energy),
                Some(before - base_cost - repeat_paid)
            );
        }
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn ol_poro_is_blocked_on_own_first_three_turns_until_turn_four() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let poro = put(&mut g, "ol-poro", A, SeatZone::Hand);
        let can_play = |s: &mut Session<'_>, card: EntityRef| {
            let req = next(s);
            let handle = public_projection_tests::handle(s.duel(), req.actor, card);
            s.observe(req.actor)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .any(|c| c.kind == PriorityActionKind::PlayUnit as u16 && c.subject == Some(handle))
        };
        for turn in 1..=3 {
            let mut s = Session::new(g.clone());
            assert!(
                !can_play(&mut s, poro),
                "unexpectedly playable on turn {turn}"
            );
            advance_turn(&mut g, A);
            advance_turn(&mut g, B);
        }
        let base = zone(&g, SeatZone::Base);
        let mut s = Session::new(g);
        assert!(can_play(&mut s, poro));
        act(&mut s, poro, PriorityActionKind::PlayUnit, Some(base));
        settle(&mut s);
        let entered = s.duel().world().bind_entity(poro.entity).unwrap();
        assert_eq!(at(s.duel(), entered), base);
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn prepared_neophyte_and_raging_firebrand_track_spell_energy_and_discount() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let field = g.zones().fields[0];
        let neophyte = put(&mut g, "prepared-neophyte", A, SeatZone::Base);
        let drake = place(&mut g, "riftbound:mountain-drake", B, field);
        assert_eq!(might(&g, neophyte), 1);
        let cheap_spell = put(&mut g, "consuming-curse", A, SeatZone::Hand);
        let costly_spell = put(&mut g, "king-s-edict", A, SeatZone::Hand);
        let firebrand = put(&mut g, "raging-firebrand", A, SeatZone::Hand);
        let second_costly = put(&mut g, "king-s-edict", A, SeatZone::Hand);
        let base = zone(&g, SeatZone::Base);
        let opp_first_victim = put(&mut g, "veteran-poro", B, SeatZone::Base);
        let mut s = Session::new(g);
        cast(&mut s, cheap_spell, drake);
        assert_eq!(might(s.duel(), neophyte), 1);
        act(&mut s, costly_spell, PriorityActionKind::PlaySpell, None);
        settle(&mut s);
        select(&mut s, opp_first_victim);
        settle(&mut s);
        assert_eq!(might(s.duel(), neophyte), 5);

        let mut g = fork(&s);
        let energy = g.rules.runes.energy();
        g.resources.set(A, energy, 20).unwrap();
        let opp_victim = put(&mut g, "veteran-poro", B, SeatZone::Base);
        let mut s = Session::new(g);
        act(&mut s, firebrand, PriorityActionKind::PlayUnit, Some(base));
        settle(&mut s);
        let after_firebrand = s.duel().resources.amount(A, energy).unwrap();
        act(&mut s, second_costly, PriorityActionKind::PlaySpell, None);
        settle(&mut s);
        select(&mut s, opp_victim);
        settle(&mut s);
        assert_eq!(
            s.duel().resources.amount(A, energy),
            Some(after_firebrand - 1)
        );
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn sandstone_chimera_caps_phase_channel_to_one_only_while_at_a_battlefield() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let field = g.zones().fields[0];
        let chimera = put(&mut g, "sandstone-chimera", A, SeatZone::Base);
        advance_turn(&mut g, A);
        let runes_a = count(&g, A, SeatZone::Runes);
        advance_turn(&mut g, B);
        assert_eq!(count(&g, A, SeatZone::Runes), runes_a + 2);
        g.relocate_units(
            A,
            [VmMoveRoute {
                entity: chimera,
                destination: field,
            }],
        )
        .unwrap();
        let runes_b_field = count(&g, B, SeatZone::Runes);
        advance_turn(&mut g, A);
        assert_eq!(count(&g, B, SeatZone::Runes), runes_b_field + 1);
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn the_dreaming_tree_draws_once_per_turn_per_player_choosing_friendly_unit_here_with_spell() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = with_battlefield(&pack, "the-dreaming-tree");
        let field = g.zones().fields[0];
        let ally_here = place(&mut g, "riftbound:mountain-drake", A, field);
        let ally_base = put(&mut g, "mountain-drake", A, SeatZone::Base);
        let enemy_here = place(&mut g, "riftbound:mountain-drake", B, field);
        let a_base_spell = put(&mut g, "rune-prison", A, SeatZone::Hand);
        let a_enemy_spell = put(&mut g, "rune-prison", A, SeatZone::Hand);
        let a_first = put(&mut g, "rune-prison", A, SeatZone::Hand);
        let a_second = put(&mut g, "rune-prison", A, SeatZone::Hand);
        let b_first = put(&mut g, "rune-prison", B, SeatZone::Hand);
        let mut s = Session::new(g);
        let hand_a0 = count(s.duel(), A, SeatZone::Hand);
        cast(&mut s, a_base_spell, ally_base);
        assert_eq!(count(s.duel(), A, SeatZone::Hand), hand_a0 - 1);
        cast(&mut s, a_enemy_spell, enemy_here);
        assert_eq!(count(s.duel(), A, SeatZone::Hand), hand_a0 - 2);
        cast(&mut s, a_first, ally_here);
        assert_eq!(count(s.duel(), A, SeatZone::Hand), hand_a0 - 2);
        cast(&mut s, a_second, ally_here);
        assert_eq!(count(s.duel(), A, SeatZone::Hand), hand_a0 - 3);
        let mut g = fork(&s);
        advance_turn(&mut g, A);
        fund(&mut g);
        let hand_b0 = count(&g, B, SeatZone::Hand);
        let mut s = Session::new(g);
        act(&mut s, b_first, PriorityActionKind::PlaySpell, None);
        select(&mut s, enemy_here);
        settle(&mut s);
        assert_eq!(count(s.duel(), B, SeatZone::Hand), hand_b0);
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn zilean_time_mage_optionally_duplicates_one_unit_token_per_turn_while_at_battlefield() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = with_battlefield(&pack, "trapping-grounds");
        let [field, other] = g.zones().fields;
        let base = zone(&g, SeatZone::Base);
        let zilean = put(&mut g, "zilean-time-mage", A, SeatZone::Base);
        assert!(g.view().unused_unit_token_duplicators(A).is_empty());
        g.relocate_units(
            A,
            [VmMoveRoute {
                entity: zilean,
                destination: other,
            }],
        )
        .unwrap();
        assert_eq!(g.view().unused_unit_token_duplicators(A), vec![zilean]);
        place(&mut g, "riftbound:combat-chef", A, field);
        place(&mut g, "riftbound:veteran-poro", B, field);
        fight(&mut g, A);
        let mut s = Session::new(g);
        pass(&mut s);
        pass(&mut s);
        settle(&mut s);
        choose(&mut s, |c| {
            c.aux == u16::from(base.0) && (c.flags & token_play::TOKEN_DUPLICATE) != 0
        });
        choose(&mut s, |c| c.aux == u16::from(base.0));
        settle(&mut s);
        let birds: Vec<_> = s
            .duel()
            .zone_members(base)
            .unwrap()
            .into_iter()
            .filter(|&e| s.duel().is_token(e) == Some(true))
            .collect();
        assert_eq!(birds.len(), 2);
        assert!(s.duel().view().unused_unit_token_duplicators(A).is_empty());
    }

    #[test]
    #[ignore = "requires Phase B Wave 4 pack at TCG_RIFTBOUND_V136_PACK"]
    fn auxiliary_tracking_cards_have_zero_runtime_slots_and_reject_deck_inclusion() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let other_type = pack_symbol(pack.body, "card_type", "other").unwrap();
        for key in ["riftbound:empowered", "riftbound:xp-tracker"] {
            let def = card_def_id(pack.body, key);
            let card = &pack.body.cards[def.0 as usize];
            let start = card.slots.start.to_native();
            let len = card.slots.len.to_native();
            for slot in start..start + len {
                assert!(
                    !matches!(
                        pack.body.bytecode.slots[slot as usize].status,
                        tcg_pack::game_pack::ArchivedSlotStatus::Unimplemented
                    ),
                    "{key} must have zero unimplemented slots"
                );
            }
            assert!(crate::has_type(card, other_type));
            let bad_fixture = DECK.replace("riftbound:hush", key);
            let source: serde_json::Value = serde_json::from_str(&bad_fixture).unwrap();
            let bad_deck: DeckSpec = serde_json::from_value(source["deck"].clone()).unwrap();
            assert!(
                Opening::new(
                    &pack,
                    [&bad_deck, &bad_deck],
                    Some(A),
                    Xoshiro256PlusPlus::from_seed(1),
                )
                .is_err(),
                "{key} must not be legal in constructed decks"
            );
        }
    }
}
