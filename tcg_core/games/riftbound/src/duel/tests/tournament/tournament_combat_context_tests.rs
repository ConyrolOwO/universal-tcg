use std::num::NonZeroU32;

use tcg_pack::game_pack::PackBytes;

use crate::{
    combat::{AssignmentRules, Combat, CombatProgress, CombatUnit},
    combat_apply::{CombatInput, OrdinaryCombat},
    resources::RuneDomain,
};

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
);
const WUJU_DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-master-yi.json"
);

fn archive() -> PackBytes {
    let bytes =
        fs::read(std::env::var_os("TCG_RIFTBOUND_TOURNAMENT_CONTEXT_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

fn site_fixture<'p>(pack: &PackView<'p>, deck: &str, field: &str) -> Duel<'p, Xoshiro256PlusPlus> {
    let original = setup_duel(pack, deck);
    let selected = original.entry.battlefields[0].definition;
    let original_id = pack.body.cards[selected.0 as usize].card_id.to_native();
    let old_card = pack.body.strings[original_id as usize].as_str();
    let customized = deck.replace(old_card, field);
    let duel = setup_duel(pack, &customized);
    let selected = duel.entry.battlefields[0].definition;
    assert_eq!(
        pack.body.strings[pack.body.cards[selected.0 as usize].card_id.to_native() as usize]
            .as_str(),
        field
    );
    duel
}

fn enter_showdown(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    unit: EntityRef,
    site: ZoneId,
    defender: Option<SeatId>,
) {
    duel.fields[0].controller = defender;
    duel.sync_site_controllers();
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let mut choice = duel
        .prepare_move(
            MoveCommand {
                actor: A,
                destination: site,
            },
            routes,
        )
        .unwrap();
    let index = choice
        .candidates()
        .iter()
        .position(|candidate| candidate.unit == unit)
        .unwrap();
    let MoveCommit::Applied(receipt) = duel
        .commit_move(&mut choice, &[index.try_into().unwrap()], routes)
        .unwrap()
    else {
        panic!("the unit should move through the ordinary movement reducer")
    };
    duel.capture_moved(receipt).unwrap();
    assert!(duel.open_move_showdown(receipt, false).unwrap());
}

fn combatant(duel: &Duel<'_, Xoshiro256PlusPlus>, card: EntityRef) -> CombatUnit {
    duel.combat_roster()
        .unwrap()
        .into_iter()
        .find(|unit| unit.unit == card)
        .unwrap()
}

fn resolve_plain_trigger(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    name: &str,
    actor: SeatId,
    donor: EntityRef,
) {
    let [capture] = duel.pending_triggers() else {
        panic!("expected one trigger from {name}")
    };
    assert_eq!(
        (Some(capture.event), capture.origin.actor, capture.donor),
        (duel.event_kind(name), actor, donor)
    );
    duel.begin_trigger_placement().unwrap();
    let id = duel
        .place_trigger(
            actor,
            0,
            Announcement {
                accepted: true,
                targets: TargetBindings::new(),
                payment: None,
            },
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        duel.finish_trigger_placement().unwrap(),
        Window::SpellPriority(actor)
    );
    let opponent = SeatId::new(actor.index() ^ 1).unwrap();
    assert_eq!(submit_pass(duel, actor), Window::SpellPriority(opponent));
    assert_eq!(submit_pass(duel, opponent), Window::ReadyToResolve(id));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert_eq!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    duel.finish_chain_cleanup(id).unwrap();
}

fn open_combat_fixture<'a>(
    pack: &PackView<'a>,
    deck: &str,
    field: &str,
    defender_card: &str,
    friendly_gear: bool,
    peers: bool,
) -> (Duel<'a, Xoshiro256PlusPlus>, EntityRef, EntityRef) {
    let mut duel = site_fixture(pack, deck, field);
    let zones = duel.zones();
    let site = zones.fields[0];
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let attacker = place(&mut duel, "riftbound:veteran-poro", A, base);
    let defender = place(&mut duel, defender_card, B, site);
    if peers {
        place(&mut duel, "riftbound:veteran-poro", B, site);
    }
    if friendly_gear {
        place(&mut duel, "riftbound:b-f-sword", B, site);
    }
    enter_showdown(&mut duel, attacker, site, Some(B));
    (duel, attacker, defender)
}

#[test]
#[ignore = "requires signed V136 Forbidding Waste and Wuju Bladesman"]
fn v136_combat_might_auras_only_apply_to_lone_defenders() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for (deck, field, peers, expected) in [
        (DECK, "riftbound:forbidding-waste", false, 0),
        (DECK, "riftbound:forbidding-waste", true, 2),
        (WUJU_DECK, "riftbound:windswept-hillock", false, 4),
        (WUJU_DECK, "riftbound:windswept-hillock", true, 2),
        (WUJU_DECK, "riftbound:forbidding-waste", false, 2),
    ] {
        let (duel, attacker, defender) =
            open_combat_fixture(&pack, deck, field, "riftbound:veteran-poro", false, peers);
        assert_eq!(combatant(&duel, attacker).might, 2);
        assert_eq!(combatant(&duel, defender).might, expected);
    }
}

#[test]
#[ignore = "requires signed V136 Orianna, Exquisite"]
fn v136_orianna_keeps_shield_when_friendly_gear_is_absent() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for friendly_gear in [false, true] {
        let (duel, _, orianna) = open_combat_fixture(
            &pack,
            DECK,
            "riftbound:windswept-hillock",
            "riftbound:orianna-exquisite",
            friendly_gear,
            false,
        );
        let orianna = combatant(&duel, orianna);
        assert_eq!(orianna.might, 5);
        assert_eq!(orianna.contributes, friendly_gear);
    }
}

#[test]
#[ignore = "requires signed V136 Vilemaw and an ordinary ambush window"]
fn v136_vilemaw_ambush_compares_live_might_and_leaves_equal_foes_eligible() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let (mut duel, attacker, defender) = open_combat_fixture(
        &pack,
        DECK,
        "riftbound:windswept-hillock",
        "riftbound:harnessed-dragon",
        false,
        false,
    );
    let zones = duel.zones();
    let site = zones.fields[0];
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let vilemaw = place(&mut duel, "riftbound:vilemaw", A, hand);
    duel.resources.set(A, duel.rules.runes.energy(), 8).unwrap();
    duel.resources
        .set(A, duel.rules.runes.power(RuneDomain::Calm), 2)
        .unwrap();
    let id = duel
        .deploy(DeploymentChoice {
            actor: A,
            source: vilemaw,
            destination: site,
            accelerate: false,
        })
        .unwrap();
    let ChainProgress::CleaningUp {
        entered: Some(entry),
        ..
    } = duel
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap()
    else {
        panic!("Vilemaw enters through Ambush during its own Showdown")
    };
    assert_eq!(entry.destination, site);
    assert_eq!(
        duel.finish_chain_cleanup(id).unwrap(),
        Window::ShowdownFocus(B)
    );
    assert!(combatant(&duel, attacker).contributes);
    assert!(!combatant(&duel, defender).contributes);
    let discipline = place(
        &mut duel,
        "riftbound:discipline",
        B,
        zones.owned(B, SeatZone::Hand).unwrap(),
    );
    duel.resources.set(B, duel.rules.runes.energy(), 2).unwrap();
    let id = duel
        .cast(SpellChoice {
            actor: B,
            source: discipline,
            targets: &[vec![defender]],
            chain_target: None,
        })
        .unwrap();
    assert_eq!(submit_pass(&mut duel, B), Window::SpellPriority(A));
    assert_eq!(submit_pass(&mut duel, A), Window::ReadyToResolve(id));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert_eq!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    duel.finish_chain_cleanup(id).unwrap();
    assert_eq!(
        combatant(&duel, defender).might,
        combatant(&duel, entry.object).might
    );
    assert!(combatant(&duel, defender).contributes);
}

#[test]
#[ignore = "requires signed V136 Vilemaw and a normal Hold"]
fn v136_vilemaw_draws_from_the_hold_chain() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = site_fixture(&pack, DECK, "riftbound:windswept-hillock");
    let zones = duel.zones();
    let site = zones.fields[0];
    let vilemaw = place(&mut duel, "riftbound:vilemaw", A, site);
    duel.fields[0].controller = Some(A);
    duel.sync_site_controllers();
    duel.begin_ending(A).unwrap();
    assert_eq!(duel.finish_ending().unwrap(), B);
    duel.awaken(false).unwrap();
    duel.finish_beginning().unwrap();
    duel.channel(1, 0).unwrap();
    duel.draw_for_turn().unwrap();
    duel.finish_draw().unwrap();
    duel.begin_ending(B).unwrap();
    assert_eq!(duel.finish_ending().unwrap(), A);
    duel.awaken(false).unwrap();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let before = duel.world().members(hand).unwrap().len();
    duel.score(
        BattlefieldScore {
            actor: A,
            site,
            kind: UnitScoringKind::Hold,
        },
        ScorePolicy {
            threshold: NonZeroU32::new(8).unwrap(),
            battlefield_prevented: false,
            point_gain_prevented: false,
            replace_point_with_draw: None,
        },
    )
    .unwrap();
    resolve_plain_trigger(&mut duel, "hold", A, vilemaw);
    assert_eq!(duel.world().members(hand).unwrap().len(), before + 1);
}

#[test]
#[ignore = "requires signed V136 Threshold of the Gray"]
fn v136_threshold_adds_only_at_real_combat_start_and_once() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let field = "riftbound:threshold-of-the-gray";
    let mut uncontested = site_fixture(&pack, DECK, field);
    let zones = uncontested.zones();
    let site = zones.fields[0];
    let attacker = place(
        &mut uncontested,
        "riftbound:veteran-poro",
        A,
        zones.owned(A, SeatZone::Base).unwrap(),
    );
    enter_showdown(&mut uncontested, attacker, site, None);
    assert!(uncontested.pending_triggers().is_empty());

    let (mut contested, _, _) =
        open_combat_fixture(&pack, DECK, field, "riftbound:veteran-poro", false, false);
    let source = contested.entry.battlefields[0].card;
    let energy = contested.rules.runes.energy();
    assert_eq!(
        [A, B].map(|seat| contested.resources.amount(seat, energy)),
        [Some(0); 2]
    );
    resolve_plain_trigger(&mut contested, "combat_started_here", A, source);
    assert_eq!(
        [A, B].map(|seat| contested.resources.amount(seat, energy)),
        [Some(1); 2]
    );
    assert!(!contested.capture_showdown_role_gains().unwrap());
}

#[test]
#[ignore = "requires signed V136 Tryndamere, Barbarian"]
fn v136_tryndamere_counts_assigned_excess_from_the_combat_that_conquered() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for (enemy_card, excess, should_trigger) in [
        ("riftbound:veteran-poro", 6, true),
        ("riftbound:harnessed-dragon", 2, false),
    ] {
        let mut duel = site_fixture(&pack, DECK, "riftbound:windswept-hillock");
        let zones = duel.zones();
        let site = zones.fields[0];
        let attacker = place(
            &mut duel,
            "riftbound:tryndamere-barbarian",
            A,
            zones.owned(A, SeatZone::Base).unwrap(),
        );
        place(&mut duel, enemy_card, B, site);
        enter_showdown(&mut duel, attacker, site, Some(B));
        assert_eq!(submit_pass(&mut duel, A), Window::ShowdownFocus(B));
        assert_eq!(submit_pass(&mut duel, B), Window::FinishShowdown);
        let roster = duel.combat_roster().unwrap();
        let rules = AssignmentRules::default();
        let mut combat = Combat::new(A, Some(B), true, roster.clone(), rules).unwrap();
        let CombatProgress::Resolved(outcome) = combat.advance().unwrap() else {
            panic!("the two-unit combat's assignments are forced")
        };
        let receipt = duel
            .apply_combat(
                CombatInput {
                    showdown: ShowdownStart {
                        battlefield: site,
                        attacker: A,
                        previous_controller: Some(B),
                        combat: true,
                    },
                    roster: &roster,
                    outcome,
                    rules,
                },
                &OrdinaryCombat,
            )
            .unwrap();
        assert_eq!(receipt.attack_excess, excess);
        duel.capture_combat_deaths(&receipt).unwrap();
        assert_eq!(
            duel.combat_victory(&receipt).unwrap().unwrap().winner,
            Some(A)
        );
        let conquer = duel.update_showdown_control().unwrap().conquer.unwrap();
        duel.score(
            conquer,
            ScorePolicy {
                threshold: NonZeroU32::new(8).unwrap(),
                battlefield_prevented: false,
                point_gain_prevented: false,
                replace_point_with_draw: None,
            },
        )
        .unwrap();
        if should_trigger {
            resolve_plain_trigger(&mut duel, "attacking_combat_conquer", A, attacker);
        }
        assert!(duel.pending_triggers().is_empty());
        assert_eq!(
            duel.turn.scores().points(A).unwrap(),
            1 + u32::from(should_trigger)
        );
        duel.finish_showdown().unwrap();
    }
}
