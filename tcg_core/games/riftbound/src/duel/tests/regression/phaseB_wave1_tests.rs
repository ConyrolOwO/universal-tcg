//! Wave 1 real-pack regression tests driven through the public session ballot.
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
        .map(|c| {
            session
                .duel()
                .visible_choice_entity(actor, c.subject.unwrap())
                .unwrap()
        })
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
    use crate::triggers::target_ballot::TriggerActionKind;
    use tcg_ir::vm::{AttachmentEligibility, DamageTarget, VmHost};

    fn energy(g: &Game<'_>) -> u32 {
        g.resources.amount(A, g.rules.runes.energy()).unwrap()
    }

    fn damage(g: &Game<'_>, unit: EntityRef) -> i32 {
        g.counter(unit, g.rules.combat.damage_counter()).unwrap()
    }

    fn hand(g: &Game<'_>) -> usize {
        g.zone_members(zone(g, SeatZone::Hand)).unwrap().len()
    }

    fn assert_deflect_two(g: &Game<'_>, unit: EntityRef) {
        let board = g.view();
        let funds = crate::triggers::zone_ballot::deflect::DeflectFunds {
            runes: &g.rules.runes,
            pools: &g.resources,
            effective_amount: &|_, object| {
                board.effective_deflect(object, pack_symbol(g.pack, "keyword", "Deflect")?)
            },
        };
        assert_eq!(funds.amount(&g.rules.triggers, &board, A, unit).unwrap(), 0);
        assert_eq!(funds.amount(&g.rules.triggers, &board, B, unit).unwrap(), 2);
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

    fn choose_bombs(s: &mut Session<'_>, field: ZoneId, count: usize) {
        assert!(matches!(
            settle(s).phase,
            SessionPhase::Priority(PriorityPrompt::TokenDestination { .. })
        ));
        let options: Vec<_> = s
            .observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .map(|a| a.aux)
            .collect();
        assert_eq!(options, s.duel().zones().fields.map(|f| u16::from(f.0)));
        choose(s, |a| a.aux == u16::from(field.0));
        assert!(!matches!(
            settle(s).phase,
            SessionPhase::Priority(PriorityPrompt::TokenDestination { .. })
        ));
        let g = s.duel();
        let bombs = g.zone_members(field).unwrap();
        assert_eq!(bombs.len(), count);
        for bomb in bombs {
            assert_eq!(g.is_token(bomb), Some(true));
            assert_eq!(g.controller(bomb), Some(A));
            assert_eq!(
                g.has_keyword(bomb, pack_symbol(g.pack, "keyword", "Deploy").unwrap()),
                Some(true)
            );
            assert_eq!(g.orientation(bomb), Some(tcg_ir::vm::Orientation::Ready));
        }
    }

    // Printed play costs. No attack, defense, combat-end or hold ability fires on entry.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn combat_units_pay_the_printed_energy_and_power_from_hand() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for (name, cost, domain, power) in [
            ("ahri-confident", 4, RuneDomain::Calm, 1),
            ("k-sante-dauntless", 4, RuneDomain::Calm, 1),
            ("volibear-furious", 10, RuneDomain::Fury, 2),
            ("affectionate-poro", 3, RuneDomain::Calm, 0),
            ("explosimian", 6, RuneDomain::Chaos, 0),
        ] {
            let mut g = funded(&pack);
            let source = put(&mut g, name, A, SeatZone::Hand);
            let base = zone(&g, SeatZone::Base);
            let mut s = Session::new(g);
            act(&mut s, source, PriorityActionKind::PlayUnit, Some(base));
            settle(&mut s);
            let g = s.duel();
            assert_eq!(
                g.world().locate(source.entity).unwrap().zone,
                base,
                "{name}"
            );
            assert_eq!(energy(g), 20 - cost, "{name}");
            assert_eq!(
                g.resources.amount(A, g.rules.runes.power(domain)).unwrap(),
                4 - power,
                "{name}"
            );
        }
    }

    // Deploy placement: an opponent-controlled field is legal, never a base.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn amateur_demolitionist_costs_two_and_plays_one_deployed_bomb() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let site = g.zones().fields[0];
        g.fields[0].controller = Some(B);
        g.sync_site_controllers();
        let card = put(&mut g, "amateur-demolitionist", A, SeatZone::Hand);
        let base = zone(&g, SeatZone::Base);
        let mut s = Session::new(g);
        act(&mut s, card, PriorityActionKind::PlayUnit, Some(base));
        choose_bombs(&mut s, site, 1);
        assert_eq!(energy(s.duel()), 18);
        let unit = s.duel().world().bind_entity(card.entity).unwrap();
        assert_eq!(
            s.duel()
                .has_keyword(unit, pack_symbol(pack.body, "keyword", "Deploy").unwrap()),
            Some(false)
        );
    }

    // Explosimian: the three Deploy tokens must all use the same elected battlefield.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn explosimian_hold_plays_three_bombs_with_one_choice() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let [site, other] = g.zones().fields;
        let unit = place(&mut g, "riftbound:explosimian", A, site);
        g.fields[0].controller = Some(A);
        g.fields[1].controller = None;
        g.sync_site_controllers();
        advance_turn(&mut g, A);
        g.begin_ending(B).unwrap();
        g.finish_ending().unwrap();
        let mut s = Session::new(g);
        choose_bombs(&mut s, other, 3);
        assert_eq!(s.duel().zone_members(site).unwrap(), [unit]);
    }

    // CR 355.3 selects one mode before responses, and the AoE never targets.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn the_ball_deploys_only_to_fields_and_announces_exactly_one_mode() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for mode in 0..2 {
            let mut g = funded(&pack);
            let [site, other] = g.zones().fields;
            let ball = put(&mut g, "the-ball", A, SeatZone::Hand);
            let local = place(&mut g, "riftbound:mountain-drake", B, site);
            let remote = place(&mut g, "riftbound:mountain-drake", B, other);
            let ally = place(&mut g, "riftbound:mountain-drake", A, site);
            let before = hand(&g);
            let mut s = Session::new(g);
            next(&mut s);
            let handle = public_projection_tests::handle(s.duel(), A, ball);
            let destinations: Vec<_> = s
                .observe(A)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .filter(|a| {
                    a.subject == Some(handle) && a.kind == PriorityActionKind::PlayGear as u16
                })
                .map(|a| a.aux)
                .collect();
            assert_eq!(destinations, [site, other].map(|z| u16::from(z.0)));
            act(&mut s, ball, PriorityActionKind::PlayGear, Some(site));
            for _ in 0..2 {
                if next(&mut s).phase != SessionPhase::TriggerOrder {
                    pass(&mut s);
                }
            }
            assert_eq!(next(&mut s).phase, SessionPhase::TriggerOrder);
            assert_eq!(s.observe(A).unwrap().candidates().unwrap().len(), 2);
            submit(&mut s, SessionInput::Option(mode));
            settle(&mut s);
            let g = s.duel();
            assert_eq!(energy(g), 15);
            assert_eq!(hand(g), before - usize::from(mode == 1));
            assert_eq!(damage(g, local), 2 * i32::from(mode == 1));
            assert_eq!(damage(g, remote) + damage(g, ally), 0);
        }
    }

    // CR 355.3. Turning The Ball into a unit lets it move and announce a fresh mode.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn the_ball_moves_as_a_unit_and_dies_on_an_opponent_hold() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        put(&mut g, "lady-of-clockwork", A, SeatZone::Legend);
        let [site, other] = g.zones().fields;
        let ball = place(&mut g, "riftbound:the-ball", A, site);
        let mut held = g.clone();
        place(&mut held, "riftbound:daring-poro", B, site);
        held.fields[0].controller = Some(B);
        held.sync_site_controllers();
        held.begin_ending(A).unwrap();
        held.finish_ending().unwrap();
        let mut s = Session::new(held);
        settle(&mut s);
        assert_eq!(
            s.duel().world().locate(ball.entity).unwrap().zone,
            zone(s.duel(), SeatZone::Trash)
        );

        place(&mut g, "riftbound:daring-poro", A, site);
        place(&mut g, "riftbound:daring-poro", A, other);
        g.fields[0].controller = Some(A);
        g.fields[1].controller = Some(A);
        g.sync_site_controllers();
        advance_turn(&mut g, A);
        advance_turn(&mut g, B);
        fund(&mut g);
        let mut s = Session::new(g);
        choose(&mut s, |a| a.kind == trigger_fee::PAY_TRIGGER_FEE);
        select(&mut s, ball);
        settle(&mut s);
        assert_eq!(might(s.duel(), ball), 5);
        let before = hand(s.duel());
        choose(&mut s, |a| {
            a.kind == PriorityActionKind::Move as u16 && a.aux == u16::from(other.0)
        });
        select(&mut s, ball);
        assert_eq!(next(&mut s).phase, SessionPhase::TriggerOrder);
        assert_eq!(s.observe(A).unwrap().candidates().unwrap().len(), 2);
        submit(&mut s, SessionInput::Option(0));
        settle(&mut s);
        assert_eq!(s.duel().world().locate(ball.entity).unwrap().zone, other);
        assert_eq!(hand(s.duel()), before + 1);
    }

    // Ruling ahri-leona-might-reduction. Discipline (+2) is fully absorbed at the floor.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn ahri_confident_triggers_even_when_leona_keeps_the_enemy_at_one() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let site = g.zones().fields[0];
        let ahri = place(&mut g, "riftbound:ahri-confident", A, site);
        place(&mut g, "riftbound:leona-zealot", A, site);
        let enemy = place(&mut g, "riftbound:amateur-demolitionist", B, site);
        let stun = put(&mut g, "rune-prison", A, SeatZone::Hand);
        let discipline = put(&mut g, "discipline", A, SeatZone::Hand);
        g.mighty = mighty::Mighty::read(&g.rules.symbols, g.world(), &g.rules.triggers);
        let mut s = Session::new(g);
        for (spell, expected) in [(stun, 4), (discipline, 5)] {
            act(&mut s, spell, PriorityActionKind::PlaySpell, None);
            select(&mut s, enemy);
            settle(&mut s);
            assert_eq!(might(s.duel(), enemy), 1);
            assert_eq!(might(s.duel(), ahri), expected);
        }
    }

    // Ahri/Leona FAQ: the penalty event belongs to its effect controller.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn ahri_confident_disarms_and_gains_only_for_a_local_enemy() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let [site, other] = g.zones().fields;
        let ahri = place(&mut g, "riftbound:ahri-confident", A, site);
        let remote = place(&mut g, "riftbound:ahri-confident", A, other);
        let enemy = place(&mut g, "riftbound:mountain-drake", B, site);
        place(&mut g, "riftbound:mountain-drake", B, other);
        fight(&mut g, A);
        let mut s = Session::new(g);
        assert_eq!(candidates(&mut s), [enemy]);
        select(&mut s, enemy);
        settle(&mut s);
        assert_eq!(might(s.duel(), enemy), 9);
        assert_eq!(might(s.duel(), ahri), 5);
        assert_eq!(might(s.duel(), remote), 4);
    }

    // Combat end is after cleanup. Prior damage remains a turn fact even after healing.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn affectionate_poro_uses_damage_history_not_remaining_marks() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for hit in [false, true] {
            let mut g = funded(&pack);
            let site = g.zones().fields[0];
            let poro = place(&mut g, "riftbound:affectionate-poro", A, site);
            let other = put(&mut g, "affectionate-poro", A, SeatZone::Base);
            let victim = if hit { poro } else { other };
            let origin = Origin {
                actor: B,
                source: other,
                chain_item: None,
            };
            g.emit(
                origin,
                VmIntent::DealDamage {
                    target: DamageTarget::Entity(victim),
                    amount: 1,
                    source: None,
                },
            )
            .unwrap();
            assert_eq!(damage(&g, victim), 1);
            g.facts
                .set_counter(victim, g.rules.combat.damage_counter(), 0);
            assert_eq!(damage(&g, poro), 0);
            let kind = g.event_kind("combat_member_end").unwrap();
            let n = g
                .capture_event(&board_event(kind, A, Some(poro)), |_, _| 0)
                .unwrap();
            assert_eq!(n, usize::from(!hit));
            let before = hand(&g);
            let mut s = Session::new(g);
            settle(&mut s);
            assert_eq!(hand(s.duel()), before + usize::from(!hit));
        }
    }

    // Ornn: Deflect 2, Weaponmaster on already attached Equipment and live gear count.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn ornn_forge_god_counts_friendly_board_gear_and_transfers_equipment() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let site = g.zones().fields[0];
        let old = put(&mut g, "daring-poro", A, SeatZone::Base);
        let cape = put(&mut g, "forgefire-cape", A, SeatZone::Base);
        let relation = g.rules.action_observers.attached.unwrap();
        g.apply_attachment(A, relation, cape, old, AttachmentEligibility::Eligible)
            .unwrap();
        let borrowed = put(&mut g, "forgefire-cape", B, SeatZone::Base);
        put(&mut g, "forgefire-cape", A, SeatZone::Trash);
        let bomb = place(&mut g, "riftbound:bomb", A, site);
        let card = put(&mut g, "ornn-forge-god", A, SeatZone::Hand);
        let base = zone(&g, SeatZone::Base);
        let mut s = Session::new(g);
        act(&mut s, card, PriorityActionKind::PlayUnit, Some(base));
        settle(&mut s);
        choose(&mut s, |a| a.kind == TriggerActionKind::Accept as u16);
        select(&mut s, cape);
        settle(&mut s);
        let mut g = s.duel().clone();
        let ornn = g.world().bind_entity(card.entity).unwrap();
        assert_eq!(energy(&g), 14);
        assert_eq!(g.facts.relation_target(relation, cape), Some(ornn));
        assert_eq!(might(&g, ornn), 4 + 2 + 3);
        assert_deflect_two(&g, ornn);
        g.entry.world.retire_entity(bomb).unwrap();
        assert_eq!(might(&g, ornn), 4 + 1 + 3);
        g.entry.world.set_controller(borrowed.entity, A).unwrap();
        assert_eq!(might(&g, ornn), 4 + 2 + 3);
    }

    fn shield(g: &Game<'_>, unit: EntityRef) -> i32 {
        g.counter(
            unit,
            pack_symbol(g.pack, "counter", "shield_value").unwrap(),
        )
        .unwrap()
    }

    // Doubling snapshots the value at resolution, including the printed Shield itself.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn k_sante_dauntless_doubles_one_local_allied_shield_on_attack_or_defense() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for attacker in [A, B] {
            let mut g = funded(&pack);
            let site = g.zones().fields[0];
            let ksante = place(&mut g, "riftbound:k-sante-dauntless", A, site);
            place(&mut g, "riftbound:mountain-drake", B, site);
            put(&mut g, "daring-poro", A, SeatZone::Base);
            assert_eq!(shield(&g, ksante), 1);
            fight(&mut g, attacker);
            let mut s = Session::new(g);
            assert_eq!(candidates(&mut s), [ksante]);
            select(&mut s, ksante);
            settle(&mut s);
            assert_eq!(shield(s.duel(), ksante), 2);
        }
    }

    // The granted Assault tracks subsequent Shield changes until turn end.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn pride_of_nazumah_pays_exhaust_and_tracks_later_shield_grants() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let legend = g.zone_members(zone(&g, SeatZone::Legend)).unwrap()[0];
        g.entry.world.retire_entity(legend).unwrap();
        let source = put(&mut g, "pride-of-nazumah", A, SeatZone::Legend);
        let site = g.zones().fields[0];
        let ally = place(&mut g, "riftbound:k-sante-dauntless", A, site);
        place(&mut g, "riftbound:mountain-drake", B, site);
        let assault = pack_symbol(pack.body, "keyword", "Assault").unwrap();
        let mut s = Session::new(g);
        act(&mut s, source, PriorityActionKind::ActivateGear, None);
        assert_eq!(candidates(&mut s), [ally]);
        select(&mut s, ally);
        settle(&mut s);
        assert_eq!(energy(s.duel()), 19);
        assert_eq!(
            s.duel().orientation(source),
            Some(tcg_ir::vm::Orientation::Exhausted)
        );
        assert_eq!(s.duel().view().extra_keyword_amount(ally, assault), Some(1));
        let mut g = s.duel().clone();
        g.invalidate_priority_ballot();
        fight(&mut g, A);
        let mut s = Session::new(g);
        select(&mut s, ally);
        settle(&mut s);
        assert_eq!(s.duel().view().extra_keyword_amount(ally, assault), Some(2));
    }

    // CR 355.13–14 and 715.3. Lock the enemies now, assign later and add Bonus Damage once.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn volibear_furious_splits_one_budget_among_declared_local_enemies() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for (bonus, n) in [(false, 0), (false, 2), (true, 2)] {
            let mut g = funded(&pack);
            let [site, other] = g.zones().fields;
            let source = place(&mut g, "riftbound:volibear-furious", A, site);
            if bonus {
                let gear = put(&mut g, "rabadon-s-deathcrown", A, SeatZone::Base);
                let relation = g.rules.action_observers.attached.unwrap();
                g.apply_attachment(A, relation, gear, source, AttachmentEligibility::Eligible)
                    .unwrap();
            }
            let targets = [(); 8].map(|_| place(&mut g, "riftbound:mountain-drake", B, site));
            let remote = place(&mut g, "riftbound:mountain-drake", B, other);
            assert_deflect_two(&g, source);
            fight(&mut g, A);
            let mut s = Session::new(g);
            let available = candidates(&mut s);
            assert_eq!(available.len(), 8);
            assert!(available.iter().all(|t| targets.contains(t)));
            let budget = if bonus { 8 } else { 5 };
            assert_eq!(
                s.observe(A).unwrap().choice_schema(),
                Some(ChoiceSchema::Set {
                    min: 0,
                    max: budget as u16
                })
            );
            submit(&mut s, SessionInput::Set((0..n).collect()));
            let request = settle(&mut s);
            if n != 0 {
                assert_eq!(request.phase, SessionPhase::Effect);
                assert_eq!(
                    s.observe(A).unwrap().choice_schema(),
                    Some(ChoiceSchema::Allocate {
                        budget,
                        min_each: 1,
                        max_each: budget,
                        allow_unused: false
                    })
                );
                submit(
                    &mut s,
                    SessionInput::Vm(ChoiceAnswer::Allocation(vec![
                        (available[0], 2),
                        (available[1], budget - 2),
                    ])),
                );
                settle(&mut s);
                assert_eq!(damage(s.duel(), available[0]), 2);
                assert_eq!(damage(s.duel(), available[1]), budget - 2);
            }
            assert_eq!(damage(s.duel(), remote), 0);
            assert_eq!(
                targets.iter().map(|&e| damage(s.duel(), e)).sum::<i32>(),
                if n == 0 { 0 } else { budget }
            );
        }
    }
}
mod resources {
    use super::*;
    use crate::legend_resources::{
        LEGEND_RESOURCE_ACTION, SpendContext, SpendPurpose, SpendingScope,
    };
    use crate::resources::{BoxCost, PowerRequirement};

    fn can_add(session: &mut Session<'_>, source: EntityRef) -> bool {
        let actor = next(session).actor;
        let handle = public_projection_tests::handle(session.duel(), actor, source);
        session
            .observe(actor)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .any(|choice| choice.kind == LEGEND_RESOURCE_ACTION && choice.subject == Some(handle))
    }

    fn add(session: &mut Session<'_>, source: EntityRef) {
        let actor = next(session).actor;
        let handle = public_projection_tests::handle(session.duel(), actor, source);
        choose(session, |choice| {
            choice.kind == LEGEND_RESOURCE_ACTION && choice.subject == Some(handle)
        });
        assert!(session.duel().turn.priority().chain().is_empty());
        assert_eq!(session.duel().turn.priority().window(), Window::Main(actor));
        assert!(!can_add(session, source));
    }

    // add-resource-ability-immediate-resolution. The ready unit must be under our control.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn dragonsoul_sage_exhausts_for_unrestricted_energy_without_passing_priority() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut game = funded(&pack);
        let energy = game.rules.runes.energy();
        let enemy = put(&mut game, "dragonsoul-sage", B, SeatZone::Base);
        let sage = put(&mut game, "dragonsoul-sage", A, SeatZone::Base);
        let mut session = Session::new(game);
        assert!(!can_add(&mut session, enemy));
        add(&mut session, sage);
        assert_eq!(session.duel().resources.amount(A, energy), Some(21));
    }

    fn empty_pool<'p>(pack: &PackView<'p>, order: u32, fury: u32) -> Game<'p> {
        let mut game = funded(pack);
        let destination = zone(&game, SeatZone::RuneDeck);
        for id in game
            .world()
            .members(zone(&game, SeatZone::Runes))
            .unwrap()
            .to_vec()
        {
            let slot = game.world().members(destination).unwrap().len() as u16;
            game.entry
                .world
                .move_entity(
                    id,
                    Location {
                        zone: destination,
                        slot,
                    },
                    IncarnationChange::Advance,
                )
                .unwrap();
        }
        game.resources = Default::default();
        for (domain, n) in [(RuneDomain::Order, order), (RuneDomain::Fury, fury)] {
            game.resources
                .set(A, game.rules.runes.power(domain), n)
                .unwrap();
        }
        game
    }

    fn scoped_quotes(game: &Game<'_>, allowed: &[SpendPurpose]) {
        let legends = game.rules.deployment.legend_resources();
        let cost = BoxCost {
            energy: 2,
            power: PowerRequirement::None,
        };
        for purpose in [
            SpendPurpose::UnitPlay,
            SpendPurpose::UnitAbility,
            SpendPurpose::Spell,
            SpendPurpose::GearAbility,
            SpendPurpose::GearPlay,
            SpendPurpose::Other,
        ] {
            let quote = legends.quote_box(
                &game.rules.runes,
                game.world(),
                &game.resources,
                A,
                &cost,
                SpendContext {
                    purpose,
                    during_showdown: true,
                },
            );
            assert_eq!(quote.is_some(), allowed.contains(&purpose), "{purpose:?}");
        }
    }

    // rune-pool-emptying-and-pay-removal. Spell-only energy is lost even if unused.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn lux_crownguard_adds_two_spell_energy_and_loses_it_at_turn_end() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut game = empty_pool(&pack, 0, 0);
        let site = game.zones().fields[0];
        let lux = place(&mut game, "riftbound:lux-crownguard", A, site);
        let mut session = Session::new(game);
        add(&mut session, lux);
        let mut game = session.duel().clone();
        let pool = game
            .rules
            .deployment
            .legend_resources()
            .resource_id(SpendingScope::SpellEnergy)
            .unwrap();
        assert_eq!(game.resources.amount(A, pool), Some(2));
        scoped_quotes(&game, &[SpendPurpose::Spell]);
        advance_turn(&mut game, A);
        assert_eq!(game.resources.amount(A, pool), Some(0));
    }

    // add-reactions-can-pay-a-resource-instruction-during-resolution. A failed quote must not tap.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn butcher_of_the_sands_needs_two_power_and_only_funds_units() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for fury in [0, 1] {
            let mut game = empty_pool(&pack, 1, fury);
            let butcher = put(&mut game, "butcher-of-the-sands", A, SeatZone::Legend);
            let mut session = Session::new(game);
            assert_eq!(can_add(&mut session, butcher), fury == 1);
            if fury == 1 {
                add(&mut session, butcher);
                let game = session.duel();
                for domain in [RuneDomain::Order, RuneDomain::Fury] {
                    assert_eq!(
                        game.resources.amount(A, game.rules.runes.power(domain)),
                        Some(0)
                    );
                }
                scoped_quotes(game, &[SpendPurpose::UnitPlay, SpendPurpose::UnitAbility]);
            }
        }
    }

    // Official text "opponents can't play cards this turn". Reactions are legal before resolution.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn brynhir_thundersong_locks_all_opposing_cards_only_after_resolution() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut game = funded(&pack);
        let unit = put(&mut game, "brynhir-thundersong", A, SeatZone::Hand);
        let base = zone(&game, SeatZone::Base);
        let mut session = Session::new(game);
        act(&mut session, unit, PriorityActionKind::PlayUnit, Some(base));
        assert_eq!(session.duel().facts.spell_locks, [false; 2]);
        settle(&mut session);
        let mut game = session.duel().clone();
        assert_eq!(game.facts.spell_locks, [false, true]);
        for kind in [DeploymentKind::Unit, DeploymentKind::Gear] {
            assert!(game.facts.permits_permanent(A, kind));
            assert!(!game.facts.permits_permanent(B, kind));
        }
        advance_turn(&mut game, A);
        assert_eq!(game.facts.spell_locks, [false; 2]);
        assert!(game.facts.permits_permanent(B, DeploymentKind::Gear));
        assert!(game.facts.permits_permanent(B, DeploymentKind::Unit));
    }

    // next-unit-discount-and-ending-ability-identity. The discount is reserved before reactions.
    // boy-ending-kill-does-not-recur-after-replacement. Never rebind a returned incarnation.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn boy_who_shattered_time_grants_only_the_next_unit_a_single_ending_trigger() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut game = funded(&pack);
        let energy = game.rules.runes.energy();
        let boy = put(&mut game, "boy-who-shattered-time", A, SeatZone::Legend);
        let sage = put(&mut game, "dragonsoul-sage", A, SeatZone::Hand);
        let base = zone(&game, SeatZone::Base);
        let marker = game.rules.showdown_members.empowered_counter();
        let mut session = Session::new(game);
        act(&mut session, boy, PriorityActionKind::ActivateGear, None);
        settle(&mut session);
        let mut game = session.duel().clone();
        assert_eq!(game.resources.amount(A, energy), Some(19));
        assert_eq!(game.counter(boy, marker), Some(1));
        game.invalidate_priority_ballot();
        game.entry.world.set_orientation(boy.entity, READY).unwrap();
        session = Session::new(game);
        act(&mut session, boy, PriorityActionKind::ActivateGear, None);
        assert_eq!(session.duel().counter(boy, marker), Some(0));
        settle(&mut session);
        assert_eq!(session.duel().facts.next_unit_discounts[0], [(boy, 2, 1)]);
        act(&mut session, sage, PriorityActionKind::PlayUnit, Some(base));
        settle(&mut session);
        let mut game = session.duel().clone();
        assert_eq!(game.resources.amount(A, energy), Some(19));
        assert!(game.facts.next_unit_discounts[0].is_empty());
        let entered = game.world().bind_entity(sage.entity).unwrap();
        let mut bounced = game.clone();
        let hand = zone(&game, SeatZone::Hand);
        let slot = bounced.world().members(hand).unwrap().len() as u16;
        bounced
            .entry
            .world
            .move_entity(
                entered.entity,
                Location { zone: hand, slot },
                IncarnationChange::Advance,
            )
            .unwrap();
        bounced.begin_ending(A).unwrap();
        assert!(bounced.pending_triggers.is_empty());
        game.begin_ending(A).unwrap();
        assert_eq!(game.pending_triggers.len(), 1);
        assert_eq!(game.pending_triggers[0].origin.source, entered);
        session = Session::new(game);
        settle(&mut session);
        assert_eq!(
            session.duel().world().locate(sage.entity).unwrap().zone,
            zone(session.duel(), SeatZone::Trash)
        );
    }

    // jhin-countered-spell-payment-qualifies. Printed four reduced to three does not qualify.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn jhin_meticulous_killer_reads_actual_payment_before_a_counter_and_offers_vision() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for discount in [1, 0] {
            let mut game = funded(&pack);
            let spell = put(&mut game, "consult-the-past", A, SeatZone::Hand);
            let counter = put(&mut game, "defy", B, SeatZone::Hand);
            let jhin = put(&mut game, "jhin-meticulous-killer", A, SeatZone::Hand);
            let energy = game.rules.runes.energy();
            let mind = game.rules.runes.power(RuneDomain::Mind);
            game.facts.grant_next_card_discount(A, discount, 0);
            let mut session = Session::new(game);
            select(&mut session, spell);
            pass(&mut session);
            let mut game = session.duel().clone();
            let lower = game.turn.priority().chain().last().unwrap().id;
            game.cast(SpellChoice {
                actor: B,
                source: counter,
                targets: &[],
                chain_target: Some(lower),
            })
            .unwrap();
            session = Session::new(game);
            settle(&mut session);
            let handle = public_projection_tests::handle(session.duel(), A, jhin);
            let options = session
                .observe(A)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .filter(|action| action.subject == Some(handle))
                .map(|action| action.flags)
                .collect::<Vec<_>>();
            let alternate = crate::deployment::DeploymentAcceleration::Alternate as u16;
            assert!(options.contains(&0));
            assert_eq!(options.contains(&alternate), discount == 0);
            if discount == 0 {
                choose(&mut session, |action| {
                    action.subject == Some(handle) && action.flags == alternate
                });
                assert_eq!(session.duel().resources.amount(A, energy), Some(16));
                assert_eq!(session.duel().resources.amount(A, mind), Some(3));
                assert!(matches!(
                    settle(&mut session).phase,
                    SessionPhase::Priority(PriorityPrompt::Predict { actor: A, .. })
                ));
            }
        }
    }

    // alternate-hide-price-retains-location-and-source-permissions. owned-unit-recovery-can-select-another-controllers-unit.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn swift_scout_retains_normal_price_and_returns_only_owned_teemo() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut game = funded(&pack);
        let scout = put(&mut game, "swift-scout", A, SeatZone::Legend);
        let hidden = put(&mut game, "consult-the-past", A, SeatZone::Hand);
        let champion = put(&mut game, "teemo-strategist", A, SeatZone::Champion);
        let stolen = put(&mut game, "teemo-strategist", A, SeatZone::Base);
        put(&mut game, "teemo-strategist", B, SeatZone::Base);
        game.entry.world.set_controller(stolen.entity, B).unwrap();
        game.fields[0].controller = Some(A);
        game.sync_site_controllers();
        let site = game.fields[0].site;
        let energy = game.rules.runes.energy();
        let mut session = Session::new(game);
        next(&mut session);
        let handle = public_projection_tests::handle(session.duel(), A, hidden);
        let hides = session
            .observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .filter(|a| a.kind == PriorityActionKind::Hide as u16 && a.subject == Some(handle))
            .cloned()
            .collect::<Vec<_>>();
        assert_eq!(hides.len(), 2);
        assert!(hides.iter().all(|a| a.aux == u16::from(site.0)));
        assert_eq!([hides[0].flags, hides[1].flags], [0, 1]);
        choose(&mut session, |a| a == &hides[1]);
        assert_eq!(session.duel().resources.amount(A, energy), Some(19));
        for target in [champion, stolen] {
            let mut session = Session::new(session.duel().clone());
            act(&mut session, scout, PriorityActionKind::ActivateGear, None);
            let options = candidates(&mut session);
            assert_eq!(options.len(), 2);
            assert!(options.contains(&target));
            select(&mut session, target);
            settle(&mut session);
            let game = session.duel();
            assert_eq!(game.resources.amount(A, energy), Some(18));
            assert_eq!(
                game.world().locate(target.entity).unwrap().zone,
                zone(game, SeatZone::Hand)
            );
        }
    }

    // deployment-location-and-live-source-discounts. Each live battlefield copy offers its own election.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn orianna_mechanical_marvel_offers_one_discount_per_battlefield_copy() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut game = funded(&pack);
        let energy = game.rules.runes.energy();
        let site = game.zones().fields[0];
        let first = place(&mut game, "riftbound:orianna-mechanical-marvel", A, site);
        let second = place(&mut game, "riftbound:orianna-mechanical-marvel", A, site);
        put(&mut game, "orianna-mechanical-marvel", A, SeatZone::Base);
        place(&mut game, "riftbound:orianna-mechanical-marvel", B, site);
        let gear = put(&mut game, "heart-of-dark-ice", A, SeatZone::Hand);
        let mut session = Session::new(game);
        next(&mut session);
        let handle = public_projection_tests::handle(session.duel(), A, gear);
        let choices = session
            .observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .filter(|a| a.subject == Some(handle) && a.kind == PriorityActionKind::PlayGear as u16)
            .map(|a| a.flags)
            .collect::<Vec<_>>();
        assert_eq!(choices, [0, 16, 32, 48]);
        choose(&mut session, |a| a.subject == Some(handle) && a.flags == 16);
        settle(&mut session);
        let game = session.duel();
        assert_eq!(game.resources.amount(A, energy), Some(18));
        for domain in RuneDomain::ALL {
            assert_eq!(
                game.resources.amount(A, game.rules.runes.power(domain)),
                Some(4)
            );
        }
        assert!(game.facts.used_gear_discounts.contains(&first));
        assert_eq!(game.view().gear_discount_sources(A), [second]);
    }

    // Alternate cost replaces only the printed box. Firelight's Hideout grants an independent entry cost.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn jhin_alternate_price_can_pay_accelerate_in_addition() {
        use crate::deployment::DeploymentAcceleration;
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut game = funded(&pack);
        let jhin = put(&mut game, "jhin-meticulous-killer", A, SeatZone::Hand);
        game.facts.max_spell_energy[0] = 4;
        game.facts.next_unit_accelerate[0] = true;
        let energy = game.rules.runes.energy();
        let mind = game.rules.runes.power(RuneDomain::Mind);
        let mut session = Session::new(game);
        next(&mut session);
        let handle = public_projection_tests::handle(session.duel(), A, jhin);
        let flags = DeploymentAcceleration::Alternate as u16 | crate::ballots::ACCELERATE;
        assert_eq!(
            DeploymentAcceleration::from_flags(flags),
            Some(DeploymentAcceleration::AlternatePrinted)
        );
        choose(&mut session, |action| {
            action.subject == Some(handle) && action.flags == flags
        });
        assert_eq!(session.duel().resources.amount(A, energy), Some(19));
        assert_eq!(session.duel().resources.amount(A, mind), Some(2));
        assert!(matches!(
            settle(&mut session).phase,
            SessionPhase::Priority(PriorityPrompt::Predict { actor: A, .. })
        ));
        assert_eq!(
            session
                .duel()
                .world()
                .entity(jhin.entity)
                .unwrap()
                .orientation,
            READY
        );
    }

    // next-unit-discount-and-ending-ability-identity. Free reveal still pays a granted Accelerate component.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn boy_discounts_the_accelerated_hidden_price_and_payment_together() {
        use crate::ballots::{ACCELERATE, REVEALED_UNIT};
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut game = funded(&pack);
        let site = game.zones().fields[0];
        place(&mut game, "riftbound:watchful-sentry", A, site);
        game.fields[0].controller = Some(A);
        game.sync_site_controllers();
        let source = put(&mut game, "momentary-companion", A, SeatZone::Hand);
        let hidden = game
            .hide(crate::hidden::HideChoice {
                actor: A,
                source,
                site,
            })
            .unwrap()
            .record
            .source;
        advance_turn(&mut game, A);
        advance_turn(&mut game, B);
        put(&mut game, "rek-sai-breacher", A, SeatZone::Base);
        let boy = put(&mut game, "boy-who-shattered-time", A, SeatZone::Legend);
        game.facts.next_unit_discounts[0].push((boy, 2, 1));
        let quote = game
            .discover_revealed_units(A)
            .into_iter()
            .find(|o| o.choice.source == hidden && o.acceleration.elected())
            .unwrap();
        assert_eq!((quote.energy, quote.power), (0, 0));
        let mut session = Session::new(game);
        next(&mut session);
        let handle = public_projection_tests::handle(session.duel(), A, hidden);
        choose(&mut session, |a| {
            a.subject == Some(handle) && a.flags == REVEALED_UNIT | ACCELERATE
        });
        settle(&mut session);
        let game = session.duel();
        let entered = game.world().bind_entity(hidden.entity).unwrap();
        assert_eq!(game.entity_zone(entered), Some(site));
        assert_eq!(
            game.world().resolve_entity(entered).unwrap().orientation,
            READY
        );
        assert_eq!(game.turn_effects.ending_units, [(boy, entered)]);
    }

    // rune-pool-emptying-and-pay-removal also applies between Draw and Main, to both seats.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn main_phase_empties_scoped_and_ordinary_pools_before_triggers() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        g.begin_ending(A).unwrap();
        g.finish_ending().unwrap();
        g.awaken(false).unwrap();
        g.finish_beginning().unwrap();
        g.channel(g.turn.base_channel_limit(), 0).unwrap();
        g.draw_for_turn().unwrap();
        fund(&mut g);
        let pool = g
            .rules
            .deployment
            .legend_resources()
            .resource_id(SpendingScope::SpellEnergy)
            .unwrap();
        for seat in [A, B] {
            g.resources.set(seat, pool, 2).unwrap();
        }
        g.finish_draw().unwrap();
        for seat in [A, B] {
            for resource in [
                pool,
                g.rules.runes.energy(),
                g.rules.runes.power(RuneDomain::Order),
            ] {
                assert_eq!(g.resources.amount(seat, resource), Some(0));
            }
        }
    }
}
mod inspection {
    use super::*;
    use tcg_ir::vm::VmHost;

    fn prefix(game: &mut Game<'_>, seat: SeatId, cards: &[&str]) -> Vec<EntityRef> {
        let deck = game.zones().owned(seat, SeatZone::Deck).unwrap();
        for card in game.zone_members(deck).unwrap() {
            game.entry.world.retire_entity(card).unwrap();
        }
        cards
            .iter()
            .map(|key| put(game, key, seat, SeatZone::Deck))
            .collect()
    }

    fn location(game: &Game<'_>, card: EntityRef) -> ZoneId {
        game.world().locate(card.entity).unwrap().zone
    }

    fn energy(game: &Game<'_>) -> u32 {
        game.resources.amount(A, game.rules.runes.energy()).unwrap()
    }

    // Catalog: Predict 5 finishes before drawing two (showdown-opening-predict-and-deck-reveal).
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn clairvoyance_reorders_only_the_private_five_then_draws_in_that_order() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut game = funded(&pack);
        let spell = put(&mut game, "clairvoyance", A, SeatZone::Hand);
        let deck = prefix(&mut game, A, &["discipline"; 6]);
        let deck_zone = zone(&game, SeatZone::Deck);
        for viewer in [A, B] {
            game.predict
                .mark_private_deck_card(viewer, deck[1], deck_zone);
        }
        let mut session = Session::new(game);
        act(&mut session, spell, PriorityActionKind::PlaySpell, None);
        settle(&mut session);
        assert_eq!(energy(session.duel()), 13);
        assert_eq!(candidates(&mut session), &deck[..5]);
        assert!(session.observe(B).unwrap().candidates().is_none());
        submit(&mut session, SessionInput::Set(vec![1, 2, 3]));
        select(&mut session, deck[4]);
        settle(&mut session);
        for viewer in [A, B] {
            assert!(
                session
                    .observe(viewer)
                    .unwrap()
                    .known_deck_positions()
                    .is_empty()
            );
        }
        let g = session.duel();
        let hand = g.world().members(zone(g, SeatZone::Hand)).unwrap();
        assert!(hand.ends_with(&[deck[4].entity, deck[0].entity]));
        assert_eq!(
            g.world().members(zone(g, SeatZone::Deck)).unwrap()[0],
            deck[5].entity
        );
    }

    // Empower 2. Only the transition to Empowered creates a Predict trigger.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn apprentice_mage_empowers_once_and_looks_at_two() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut game = funded(&pack);
        let mage = put(&mut game, "apprentice-mage", A, SeatZone::Base);
        let top = prefix(&mut game, A, &["discipline"; 3]);
        let mut s = Session::new(game);
        assert_eq!(might(s.duel(), mage), 3);
        act(&mut s, mage, PriorityActionKind::ActivateGear, None);
        settle(&mut s);
        assert_eq!(energy(s.duel()), 18);
        assert_eq!(might(s.duel(), mage), 4);
        assert_eq!(candidates(&mut s), &top[..2]);
        submit(&mut s, SessionInput::Set(vec![0]));
        settle(&mut s);
        let positions = s.observe(A).unwrap().known_deck_positions();
        assert_eq!(positions.iter().map(|p| p.slot).collect::<Vec<_>>(), [0, 2]);
        assert!(s.observe(B).unwrap().known_deck_positions().is_empty());
        let handle = public_projection_tests::handle(s.duel(), A, mage);
        assert!(
            !s.observe(A)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .any(|a| a.subject == Some(handle)
                    && a.kind == PriorityActionKind::ActivateGear as u16)
        );
        assert_eq!(
            s.duel()
                .zone_members(zone(s.duel(), SeatZone::Deck))
                .unwrap()[0],
            top[1]
        );
    }

    // OGN erratum: reveal through the first unit, banish before playing free, recycle only misses.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn dazzling_aurora_stops_at_first_unit_and_recycles_the_prefix_without_drawing() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut game = funded(&pack);
        put(&mut game, "dazzling-aurora", A, SeatZone::Base);
        let deck = prefix(
            &mut game,
            A,
            &["discipline", "apprentice-mage", "dragonsoul-sage"],
        );
        game.begin_ending(A).unwrap();
        assert_eq!(game.pending_triggers().len(), 1);
        let mut s = Session::new(game);
        settle(&mut s);
        let g = s.duel();
        assert_eq!(location(g, deck[1]), zone(g, SeatZone::Chain));
        assert_eq!(
            g.world().members(zone(g, SeatZone::Deck)).unwrap(),
            &[deck[2].entity, deck[0].entity]
        );
        let base = zone(g, SeatZone::Base);
        choose(&mut s, |a| {
            a.kind == instructed_units::SELECT_INSTRUCTED_UNIT_DESTINATION
                && a.aux == u16::from(base.0)
        });
        settle(&mut s);
        assert_eq!(location(s.duel(), deck[1]), base);
    }

    // OGN erratum: the ability kills, then checks the victim's last board Might (+1).
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn baited_hook_pays_and_exhausts_then_privately_picks_only_a_legal_unit() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for take in [true, false] {
            let mut game = funded(&pack);
            let gear = put(&mut game, "baited-hook", A, SeatZone::Base);
            let victim = put(&mut game, "apprentice-mage", A, SeatZone::Base);
            put(&mut game, "apprentice-mage", B, SeatZone::Base);
            let deck = prefix(
                &mut game,
                A,
                &[
                    "discipline",
                    "clocktower-guardian",
                    "apprentice-mage",
                    "baited-hook",
                    "discipline",
                    "apprentice-mage",
                ],
            );
            let order = game.rules.runes.power(RuneDomain::Order);
            let mut s = Session::new(game);
            act(&mut s, gear, PriorityActionKind::ActivateGear, None);
            assert_eq!(candidates(&mut s), [victim]);
            select(&mut s, victim);
            assert_eq!(s.duel().resources.amount(A, order), Some(3));
            assert_eq!(energy(s.duel()), 19);
            assert_eq!(
                s.duel().world().resolve_entity(gear).unwrap().orientation,
                crate::turn::EXHAUSTED
            );
            settle(&mut s);
            assert_eq!(location(s.duel(), victim), zone(s.duel(), SeatZone::Trash));
            assert_eq!(candidates(&mut s), [deck[2]]);
            assert_eq!(s.observe(A).unwrap().known_deck_positions().len(), 5);
            assert!(s.observe(B).unwrap().known_deck_positions().is_empty());
            submit(
                &mut s,
                SessionInput::Set(if take { vec![0] } else { vec![] }),
            );
            settle(&mut s);
            let base = zone(s.duel(), SeatZone::Base);
            if take {
                choose(&mut s, |a| {
                    a.kind == instructed_units::SELECT_INSTRUCTED_UNIT_DESTINATION
                        && a.aux == u16::from(base.0)
                });
                settle(&mut s);
                assert_eq!(location(s.duel(), deck[2]), base);
            }
            assert_eq!(energy(s.duel()), 19);
            assert_eq!(
                s.duel()
                    .world()
                    .members(zone(s.duel(), SeatZone::Deck))
                    .unwrap()[0],
                deck[5].entity
            );
        }
    }

    // Spiritforged erratum: choose banishment even before a payable quote exists.
    // A discount applies to the whole cost. Unchosen, revealed cards are drawn.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn void_rush_may_draw_both_or_offer_a_discounted_unit_and_draw_the_other() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for banish in [false, true] {
            let mut game = funded(&pack);
            let spell = put(&mut game, "void-rush", A, SeatZone::Hand);
            let deck = prefix(
                &mut game,
                A,
                &["apprentice-mage", "discipline", "daring-poro"],
            );
            let mut s = Session::new(game);
            act(&mut s, spell, PriorityActionKind::PlaySpell, None);
            settle(&mut s);
            assert_eq!(energy(s.duel()), 18);
            assert_eq!(s.observe(B).unwrap().known_deck_positions().len(), 2);
            if banish {
                select(&mut s, deck[0]);
            } else {
                submit(&mut s, SessionInput::Set(vec![]));
            }
            settle(&mut s);
            let hand = zone(s.duel(), SeatZone::Hand);
            assert_eq!(location(s.duel(), deck[1]), hand);
            assert_eq!(location(s.duel(), deck[2]), zone(s.duel(), SeatZone::Deck));
            if banish {
                assert_eq!(
                    location(s.duel(), deck[0]),
                    zone(s.duel(), SeatZone::Banish)
                );
                choose(&mut s, |a| {
                    a.kind == instructed_units::SELECT_INSTRUCTED_UNIT
                });
                settle(&mut s);
                let base = zone(s.duel(), SeatZone::Base);
                choose(&mut s, |a| {
                    a.kind == instructed_units::SELECT_INSTRUCTED_UNIT_DESTINATION
                        && a.aux == u16::from(base.0)
                });
                settle(&mut s);
                assert_eq!(energy(s.duel()), 17);
                assert_eq!(location(s.duel(), deck[0]), base);
            } else {
                assert_eq!(location(s.duel(), deck[0]), hand);
            }
        }
    }

    // OGN erratum: both inspections precede the opponent's play, then the caster's.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn promising_future_inspects_in_turn_order_and_plays_in_reverse() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut game = funded(&pack);
        let spell = put(&mut game, "promising-future", A, SeatZone::Hand);
        let ours = prefix(&mut game, A, &["apprentice-mage"; 6]);
        let theirs = prefix(&mut game, B, &["apprentice-mage"; 2]);
        let mut s = Session::new(game);
        act(&mut s, spell, PriorityActionKind::PlaySpell, None);
        assert_eq!(settle(&mut s).actor, A);
        assert_eq!(candidates(&mut s).len(), 5);
        assert!(s.observe(B).unwrap().known_deck_positions().is_empty());
        select(&mut s, ours[3]);
        assert_eq!(settle(&mut s).actor, B);
        assert_eq!(candidates(&mut s).len(), 2);
        assert_eq!(
            location(s.duel(), ours[3]),
            zone(s.duel(), SeatZone::Banish)
        );
        select(&mut s, theirs[1]);
        for (actor, card) in [(B, theirs[1]), (A, ours[3])] {
            assert_eq!(settle(&mut s).actor, actor);
            let base = s.duel().zones().owned(actor, SeatZone::Base).unwrap();
            choose(&mut s, |a| {
                a.kind == instructed_units::SELECT_INSTRUCTED_UNIT_DESTINATION
                    && a.aux == u16::from(base.0)
            });
            settle(&mut s);
            assert_eq!(location(s.duel(), card), base);
        }
        assert_eq!(energy(s.duel()), 15);
        assert_eq!(
            s.duel().resources.amount(B, s.duel().rules.runes.energy()),
            Some(20)
        );
    }

    // Each player inspects first. Even an optional object cost must finish before
    // the other player's selected card is announced (each-player-inspects-before-inspected-cards-finalize-in-order).
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn promising_future_continues_after_the_first_player_declines_a_sacrifice() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut game = funded(&pack);
        let spell = put(&mut game, "promising-future", A, SeatZone::Hand);
        let ally = put(&mut game, "veteran-poro", B, SeatZone::Base);
        let ours = prefix(&mut game, A, &["apprentice-mage"; 2])[0];
        let theirs = prefix(&mut game, B, &["shimmering-swimmer"; 2])[0];
        let mut s = Session::new(game);
        act(&mut s, spell, PriorityActionKind::PlaySpell, None);
        settle(&mut s);
        select(&mut s, ours);
        settle(&mut s);
        select(&mut s, theirs);
        for (seat, card) in [(B, theirs), (A, ours)] {
            assert_eq!(settle(&mut s).actor, seat);
            let base = s.duel().zones().owned(seat, SeatZone::Base).unwrap();
            choose(&mut s, |a| {
                a.kind == instructed_units::SELECT_INSTRUCTED_UNIT_DESTINATION
                    && a.aux == u16::from(base.0)
            });
            if seat == B {
                assert!(matches!(
                    next(&mut s).phase,
                    SessionPhase::Priority(PriorityPrompt::DeploymentObject { .. })
                ));
                choose(&mut s, |a| {
                    a.kind == crate::deployment::DEPLOYMENT_OBJECT_COST_ACTION
                        && a.subject.is_none()
                });
                assert_eq!(location(s.duel(), ally), base);
            }
            settle(&mut s);
            assert_eq!(location(s.duel(), card), base);
        }
    }

    // Deathknell requires an actual death. The selected card stays banished on decline.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn clocktower_guardian_predicts_on_play_and_waives_only_energy_on_death() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for take in [false, true] {
            let mut game = funded(&pack);
            let guardian = put(&mut game, "clocktower-guardian", A, SeatZone::Hand);
            let deck = prefix(
                &mut game,
                A,
                &[
                    "discipline",
                    "discipline",
                    "clocktower-guardian",
                    "discipline",
                ],
            );
            let base = zone(&game, SeatZone::Base);
            let mut s = Session::new(game);
            act(&mut s, guardian, PriorityActionKind::PlayUnit, Some(base));
            settle(&mut s);
            choose(&mut s, |a| a.kind == trigger_fee::SKIP_TRIGGER_FEE); // Curator of the Sands
            settle(&mut s);
            assert_eq!(candidates(&mut s), &deck[..3]);
            submit(&mut s, SessionInput::Set(vec![0, 1]));
            settle(&mut s);
            let mut game = s.duel().clone();
            game.invalidate_priority_ballot();
            let guardian = game.world().bind_entity(guardian.entity).unwrap();
            let source = put(&mut game, "apprentice-mage", B, SeatZone::Base);
            let mind = game.rules.runes.power(RuneDomain::Mind);
            assert_eq!(game.resources.amount(A, mind), Some(2));
            game.emit(
                Origin {
                    actor: B,
                    source,
                    chain_item: None,
                },
                VmIntent::Destroy {
                    cards: vec![guardian],
                },
            )
            .unwrap();
            let mut s = Session::new(game);
            settle(&mut s);
            assert_eq!(
                location(s.duel(), deck[2]),
                zone(s.duel(), SeatZone::Banish)
            );
            choose(&mut s, |a| {
                a.kind
                    == if take {
                        instructed_units::SELECT_INSTRUCTED_UNIT
                    } else {
                        instructed_units::DECLINE_INSTRUCTED_UNIT
                    }
            });
            settle(&mut s);
            if take {
                choose(&mut s, |a| {
                    a.kind == instructed_units::SELECT_INSTRUCTED_UNIT_DESTINATION
                        && a.aux == u16::from(base.0)
                });
                settle(&mut s);
                choose(&mut s, |a| a.kind == trigger_fee::SKIP_TRIGGER_FEE);
                settle(&mut s);
                assert_eq!(location(s.duel(), deck[2]), base);
                assert_eq!(s.duel().resources.amount(A, mind), Some(0));
                assert_eq!(candidates(&mut s).len(), 3);
            } else {
                assert_eq!(
                    location(s.duel(), deck[2]),
                    zone(s.duel(), SeatZone::Banish)
                );
                assert_eq!(s.duel().resources.amount(A, mind), Some(2));
            }
            assert_eq!(energy(s.duel()), 12);
        }
    }

    // CR 420.3.b. The next player's spell must finish targeting, but it must not
    // resolve before the caster has finalized their own instructed play.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn promising_future_retains_the_opponents_spell_until_both_plays_are_finalized() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut game = funded(&pack);
        let spell = put(&mut game, "promising-future", A, SeatZone::Hand);
        let target = put(&mut game, "apprentice-mage", B, SeatZone::Base);
        let ours = prefix(&mut game, A, &["apprentice-mage", "discipline"]);
        let theirs = prefix(&mut game, B, &["discipline", "discipline"]);
        let mut s = Session::new(game);
        act(&mut s, spell, PriorityActionKind::PlaySpell, None);
        settle(&mut s);
        select(&mut s, ours[0]);
        settle(&mut s);
        select(&mut s, theirs[0]);
        assert_eq!(settle(&mut s).actor, B);
        select(&mut s, target);
        let base = zone(s.duel(), SeatZone::Base);
        assert_eq!(next(&mut s).actor, A);
        assert_eq!(
            location(s.duel(), theirs[0]),
            s.duel().zones().owned(B, SeatZone::Chain).unwrap()
        );
        assert_eq!(might(s.duel(), target), 3);
        choose(&mut s, |a| {
            a.kind == instructed_units::SELECT_INSTRUCTED_UNIT_DESTINATION
                && a.aux == u16::from(base.0)
        });
        settle(&mut s);
        assert_eq!(location(s.duel(), ours[0]), base);
        assert_eq!(
            location(s.duel(), theirs[0]),
            s.duel().zones().owned(B, SeatZone::Trash).unwrap()
        );
        assert_eq!(might(s.duel(), target), 5);
        assert_eq!(
            s.duel().resources.amount(B, s.duel().rules.runes.energy()),
            Some(20)
        );
    }
}
mod rules {
    use super::*;

    fn len(g: &Game<'_>, player: SeatId, kind: SeatZone) -> usize {
        g.world()
            .members(g.zones().owned(player, kind).unwrap())
            .unwrap()
            .len()
    }

    fn cast(s: &mut Session<'_>, spell: EntityRef) {
        act(s, spell, PriorityActionKind::PlaySpell, None);
    }

    fn march(s: &mut Session<'_>, unit: EntityRef, site: ZoneId) {
        choose(s, |c| {
            c.kind == PriorityActionKind::Move as u16 && c.aux == u16::from(site.0)
        });
        select(s, unit);
    }

    // 血戮先解除一次强化，再以当前战力判定。流转改费并替代离链去向。
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn lacerate_rechecks_might_after_disempower_and_exiles_only_flow() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for (flow, unit, dies) in [
            (false, "apprentice-mage", true),
            (true, "veteran-poro", true),
            (false, "seraphic-wyvern", false),
        ] {
            let mut g = funded(&pack);
            let target = put(&mut g, unit, B, SeatZone::Base);
            if unit == "apprentice-mage" {
                g.rules
                    .showdown_members
                    .set_empowered(&mut g.entry.world, &mut g.facts, B, target, 1)
                    .unwrap();
                assert!(might(&g, target) > 3);
            }
            let gear = put(&mut g, "cloth-armor", B, SeatZone::Base);
            let card = put(
                &mut g,
                "lacerate",
                A,
                if flow {
                    SeatZone::Trash
                } else {
                    SeatZone::Hand
                },
            );
            let energy = g.rules.runes.energy();
            let order = g.rules.runes.power(RuneDomain::Order);
            let mut s = Session::new(g);
            cast(&mut s, card);
            assert!(!candidates(&mut s).contains(&gear));
            select(&mut s, target);
            next(&mut s);
            let Item::Spell(played) = &s.duel().turn.priority().chain()[0].payload else {
                panic!()
            };
            assert_eq!(
                played.paid.receipt.spent_amount(A, energy),
                if flow { 4 } else { 2 }
            );
            assert_eq!(
                played.paid.receipt.spent_amount(A, order),
                if flow { 2 } else { 1 }
            );
            settle(&mut s);
            let g = s.duel();
            assert_eq!(
                g.world().locate(card.entity).unwrap().zone,
                zone(
                    g,
                    if flow {
                        SeatZone::Banish
                    } else {
                        SeatZone::Trash
                    }
                )
            );
            assert_eq!(
                g.world().locate(target.entity).unwrap().zone,
                g.zones()
                    .owned(
                        B,
                        if dies {
                            SeatZone::Trash
                        } else {
                            SeatZone::Base
                        }
                    )
                    .unwrap()
            );
        }
    }

    // 影流弟子（burn-payment-and-effect-receipts）在定案时付费，结算才加战力。
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn shadow_order_disciple_burns_on_finalization_or_declines() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for pay in [false, true] {
            let mut g = funded(&pack);
            let site = g.zones().fields[0];
            g.fields[0].controller = Some(A);
            g.sync_site_controllers();
            place(&mut g, "riftbound:daring-poro", A, site);
            let unit = put(&mut g, "shadow-order-disciple", A, SeatZone::Base);
            let before = might(&g, unit);
            let top = g.world().members(zone(&g, SeatZone::Deck)).unwrap()[0];
            let mut s = Session::new(g);
            march(&mut s, unit, site);
            settle(&mut s);
            choose(&mut s, |c| {
                c.kind
                    == if pay {
                        PAY_TRIGGER_FEE
                    } else {
                        SKIP_TRIGGER_FEE
                    }
            });
            next(&mut s);
            assert_eq!(
                s.duel().world().locate(top).unwrap().zone,
                zone(s.duel(), if pay { SeatZone::Trash } else { SeatZone::Deck })
            );
            assert_eq!(might(s.duel(), unit), before);
            settle(&mut s);
            assert_eq!(might(s.duel(), unit), before + i32::from(pay));
        }
    }

    // 阿卡丽的第二次移动（banished-play-permission-follows-the-card-until-its-cutoff）只授权该实例。
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn akali_brash_first_add_is_immediate_second_banish_expires_at_ending() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for count in 1..=3 {
            let mut g = funded(&pack);
            let unit = put(&mut g, "akali-brash", A, SeatZone::Base);
            let site = g.zones().fields[0];
            g.fields[0].controller = Some(A);
            g.sync_site_controllers();
            place(&mut g, "riftbound:daring-poro", A, site);
            for _ in 1..count {
                g.turn.history_mut().record_unit_move(unit);
            }
            let energy = g.rules.runes.energy();
            let top = g.world().members(zone(&g, SeatZone::Deck)).unwrap()[0];
            let mut s = Session::new(g);
            march(&mut s, unit, site);
            assert_eq!(
                s.duel().resources.amount(A, energy),
                Some(20 + u32::from(count == 1))
            );
            settle(&mut s);
            let mut g = s.duel().clone();
            let banished = g.world().bind_entity(top).unwrap();
            assert_eq!(
                g.facts.play_permissions.contains(&(A, banished)),
                count == 2
            );
            g.begin_ending(A).unwrap();
            assert!(g.facts.play_permissions.is_empty());
        }
    }

    // 天界双足龙 FAQ wyvern-channel-original-objects，额外耗竭符文不回填原指令结果。
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn seraphic_wyvern_stacks_but_never_counts_bonus_as_original() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        for owner in [A, A, B] {
            put(&mut g, "seraphic-wyvern", owner, SeatZone::Base);
        }
        let from = zone(&g, SeatZone::RuneDeck);
        let to = zone(&g, SeatZone::Runes);
        let n = len(&g, A, SeatZone::Runes);
        let out = g
            .channel_from_effect(A, from, to, 1, tcg_ir::vm::Orientation::Ready)
            .unwrap();
        assert_eq!(out.actual_count, 1);
        assert_eq!(len(&g, A, SeatZone::Runes), n + 3);
        for (i, id) in g.world().members(to).unwrap()[n..].iter().enumerate() {
            let rune = g.world().bind_entity(*id).unwrap();
            assert_eq!(
                g.world().resolve_entity(rune).unwrap().orientation,
                if i == 0 {
                    READY
                } else {
                    crate::turn::EXHAUSTED
                }
            );
        }
        g.begin_ending(A).unwrap();
        g.finish_ending().unwrap();
        g.awaken(false).unwrap();
        g.finish_beginning().unwrap();
        let ch = g.channel(1, 0).unwrap();
        assert_eq!((ch.ready.len(), ch.exhausted.len()), (1, 1));
    }

    // 反转时间线，双方手牌整批弃置，随后各抽四张，空手也抽。
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn invert_timelines_discards_both_hands_before_drawing_four() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for empty in [false, true] {
            let mut g = funded(&pack);
            if empty {
                let hand = g.zones().owned(B, SeatZone::Hand).unwrap();
                let trash = g.zones().owned(B, SeatZone::Trash).unwrap();
                let cards = g.zone_members(hand).unwrap();
                g.discard_hand_cards(B, &cards, trash).unwrap();
            }
            let before =
                [A, B].map(|seat| len(&g, seat, SeatZone::Hand) + len(&g, seat, SeatZone::Trash));
            let card = put(&mut g, "invert-timelines", A, SeatZone::Hand);
            let mut s = Session::new(g);
            cast(&mut s, card);
            settle(&mut s);
            for (i, seat) in [A, B].into_iter().enumerate() {
                assert_eq!(len(s.duel(), seat, SeatZone::Hand), 4);
                assert_eq!(
                    len(s.duel(), seat, SeatZone::Trash),
                    before[i] + usize::from(seat == A)
                );
            }
        }
    }

    fn mode(s: &mut Session<'_>, index: u16) {
        choose(s, |c| {
            c.kind == crate::spells::SPELL_MODE_ACTION && c.aux == index
        });
    }

    // 处置命令：在对手废牌堆中取 0 至 3 个目标，另一模式只抽牌。
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn disposal_order_distinguishes_zero_to_three_enemy_cards_from_draw() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for n in [0, 3, 4] {
            let mut g = funded(&pack);
            let mine = put(&mut g, "veteran-poro", A, SeatZone::Trash);
            for _ in 0..4 {
                put(&mut g, "daring-poro", B, SeatZone::Trash);
            }
            let hand = len(&g, A, SeatZone::Hand);
            let deck = len(&g, B, SeatZone::Deck);
            let card = put(&mut g, "disposal-order", A, SeatZone::Hand);
            let mut s = Session::new(g);
            cast(&mut s, card);
            mode(&mut s, u16::from(n == 4));
            if n < 4 {
                assert!(!candidates(&mut s).contains(&mine));
                assert_eq!(
                    s.observe(A).unwrap().choice_schema(),
                    Some(ChoiceSchema::Set { min: 0, max: 3 })
                );
                submit(&mut s, SessionInput::Set((0..n).collect()));
            }
            settle(&mut s);
            assert_eq!(
                len(s.duel(), B, SeatZone::Deck),
                deck + if n == 4 { 0 } else { usize::from(n) }
            );
            assert_eq!(len(s.duel(), A, SeatZone::Hand), hand + usize::from(n == 4));
        }
    }

    // 炫音返场：两个不同模式，目标分开绑定，战力修正随回合结束。
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn encore_locks_two_distinct_modes_and_independent_targets() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let enemy = put(&mut g, "seraphic-wyvern", B, SeatZone::Base);
        let ally = put(&mut g, "veteran-poro", A, SeatZone::Base);
        let before = might(&g, ally);
        let card = put(&mut g, "encore", A, SeatZone::Hand);
        let mut s = Session::new(g);
        cast(&mut s, card);
        mode(&mut s, 0);
        select(&mut s, enemy);
        next(&mut s);
        assert!(
            !s.observe(A)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .any(|c| c.aux == 0)
        );
        mode(&mut s, 2);
        assert_eq!(candidates(&mut s).len(), 2);
        submit(&mut s, SessionInput::Set(vec![0, 1]));
        settle(&mut s);
        assert_eq!(might(s.duel(), ally), before + 1);
        assert_eq!(
            s.duel()
                .counter(enemy, pack_symbol(pack.body, "counter", "damage").unwrap()),
            Some(2)
        );
        let mut g = s.duel().clone();
        advance_turn(&mut g, A);
        assert_eq!(might(&g, ally), before);
    }

    // 安全检查员（optional-additional-cost-election-and-payment），结算时各自选择，支付者免杀。
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn safety_inspector_charges_three_xp_and_skips_only_its_controllers_choice() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for pay in [true, false] {
            let mut g = funded(&pack);
            let xp = ResourceId(pack_symbol(g.pack, "resource", "experience").unwrap() as u8);
            g.resources.set(A, xp, 3).unwrap();
            let ally = put(&mut g, "daring-poro", A, SeatZone::Base);
            let enemy = put(&mut g, "veteran-poro", B, SeatZone::Base);
            let card = put(&mut g, "safety-inspector", A, SeatZone::Hand);
            let base = zone(&g, SeatZone::Base);
            let mut s = Session::new(g);
            act(&mut s, card, PriorityActionKind::PlayUnit, Some(base));
            submit(&mut s, SessionInput::Option(u16::from(!pay)));
            settle(&mut s);
            if !pay {
                assert_eq!(next(&mut s).actor, A);
                select(&mut s, ally);
            }
            assert_eq!(next(&mut s).actor, B);
            select(&mut s, enemy);
            settle(&mut s);
            assert_eq!(
                s.duel().resources.amount(A, xp),
                Some(if pay { 0 } else { 3 })
            );
            assert_eq!(s.duel().entity_zone(ally) == Some(base), pay);
            assert_eq!(
                s.duel().world().locate(enemy.entity).unwrap().zone,
                s.duel().zones().owned(B, SeatZone::Trash).unwrap()
            );
        }
    }

    // CR 383.2.c.1、383.3.b 和 429.5，包含凤凰自身刚刚入废牌堆和清理时致命伤害。
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn immortal_phoenix_pays_on_spell_kill_and_returns_the_same_trash_object() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for lethal in [false, true] {
            let mut g = funded(&pack);
            let phoenix = put(
                &mut g,
                "immortal-phoenix",
                A,
                if lethal {
                    SeatZone::Trash
                } else {
                    SeatZone::Base
                },
            );
            let target = if lethal {
                put(&mut g, "daring-poro", B, SeatZone::Base)
            } else {
                phoenix
            };
            let spell = put(
                &mut g,
                if lethal { "final-spark" } else { "lacerate" },
                A,
                SeatZone::Hand,
            );
            let base = zone(&g, SeatZone::Base);
            let energy = g.rules.runes.energy();
            let fury = g.rules.runes.power(RuneDomain::Fury);
            let mut s = Session::new(g);
            cast(&mut s, spell);
            select(&mut s, target);
            settle(&mut s);
            let before =
                [energy, fury].map(|resource| s.duel().resources.amount(A, resource).unwrap());
            choose(&mut s, |c| c.kind == PAY_TRIGGER_FEE);
            next(&mut s);
            for (i, resource) in [energy, fury].into_iter().enumerate() {
                assert_eq!(s.duel().resources.amount(A, resource), Some(before[i] - 1));
            }
            settle(&mut s);
            choose(&mut s, |c| c.kind == SELECT_INSTRUCTED_UNIT);
            settle(&mut s);
            choose(&mut s, |c| {
                c.kind == SELECT_INSTRUCTED_UNIT_DESTINATION && c.aux == u16::from(base.0)
            });
            settle(&mut s);
            assert_eq!(s.duel().world().locate(phoenix.entity).unwrap().zone, base);
        }
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn archived_constructed_standard_rejects_all_four_and_waiver_only_relaxes_bans() {
        use crate::deck::{validate_constructed, validate_constructed_with_policy};
        use tcg_core::deck_validator::{DeckViolation, LegalityPolicy};
        use tcg_pack::{DeckEntry, LegalityStatus};

        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let fury = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../tcg_database/games/riftbound/decks/tournament/budapest-08.json"
        ));
        let chaos = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../tcg_database/games/riftbound/decks/tournament/manila-riven.json"
        ));
        let order_body = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../tcg_database/games/riftbound/decks/tournament/shanghai-fiora.json"
        ));
        for (card, fixture) in [
            ("brynhir-thundersong", fury),
            ("baited-hook", order_body),
            ("dazzling-aurora", order_body),
            ("nocturne-horrifying", chaos),
        ] {
            let source: serde_json::Value = serde_json::from_str(fixture).unwrap();
            let mut deck: DeckSpec = serde_json::from_value(source["deck"].clone()).unwrap();
            let main = deck.sections.get_mut("main").unwrap();
            main[0].count -= 1;
            main.retain(|e| e.count != 0);
            main.push(DeckEntry {
                card_id: format!("riftbound:{card}"),
                count: 1,
                preferred_printing_id: None,
            });
            let violations = validate_constructed(&pack, &deck).unwrap_err();
            assert!(
                matches!(
                    violations.as_slice(),
                    [DeckViolation::CardNotLegal {
                        status: LegalityStatus::Banned,
                        ..
                    }]
                ),
                "{card} {violations:?}"
            );
            validate_constructed_with_policy(&pack, &deck, LegalityPolicy::AllowBanned).unwrap();
            deck.sections.get_mut("main").unwrap().pop();
            assert!(matches!(
                validate_constructed_with_policy(&pack, &deck, LegalityPolicy::AllowBanned)
                    .unwrap_err()
                    .as_slice(),
                [DeckViolation::SectionCount { count: 38, .. }]
            ));
        }
    }

    // 炫音返场的另两种模式。先查看两张抽取一张，再独立打出两个新兵。
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn encore_draws_the_selected_card_and_plays_two_recruits() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let card = put(&mut g, "encore", A, SeatZone::Hand);
        let base = zone(&g, SeatZone::Base);
        let top = g.world().members(zone(&g, SeatZone::Deck)).unwrap()[..2].to_vec();
        let n = len(&g, A, SeatZone::Base);
        let mut s = Session::new(g);
        cast(&mut s, card);
        mode(&mut s, 3);
        mode(&mut s, 1);
        let mut inspected = false;
        for _ in 0..8 {
            match settle(&mut s).phase {
                SessionPhase::Priority(PriorityPrompt::TriggerFee { .. }) => {
                    choose(&mut s, |a| a.kind == trigger_fee::SKIP_TRIGGER_FEE);
                }
                SessionPhase::Priority(PriorityPrompt::DeckInspection { .. }) => {
                    assert!(!inspected);
                    inspected = true;
                    choose(&mut s, |_| true);
                }
                SessionPhase::Priority(PriorityPrompt::TokenDestination { .. }) => {
                    choose(&mut s, |c| c.aux == u16::from(base.0));
                }
                other => {
                    assert!(
                        matches!(other, SessionPhase::Priority(PriorityPrompt::Choice { .. })),
                        "{other:?}"
                    );
                    break;
                }
            }
        }
        assert!(inspected);
        let g = s.duel();
        assert!(
            g.world()
                .members(zone(g, SeatZone::Hand))
                .unwrap()
                .contains(&top[0])
        );
        assert_eq!(
            g.world().members(zone(g, SeatZone::Deck)).unwrap().last(),
            Some(&top[1])
        );
        assert_eq!(len(g, A, SeatZone::Base), n + 2);
    }
}
