use crate::{
    combat::{AssignmentRules, Combat, CombatProgress},
    combat_apply::{CombatInput, OrdinaryCombat},
    resources::RuneDomain,
    triggers::target_ballot::TriggerTargetResponse,
};
use tcg_ir::vm::{Duration, VmModifier};
use tcg_pack::game_pack::PackBytes;

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
);

// RB-OURS-004 · CR 357.1.a, 400, 405.1. Exact sources are authenticated before
// the ordinary trigger declaration is finalized. The default ballot stays frozen.
#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_COMBAT_PACK"]
fn rb_ours_004_explicit_deflect_keeps_the_default_pair_and_charges_the_chosen_source() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    for mode in 0..5 {
        let mut duel = setup_duel(&pack, DECK);
        let zones = duel.zones();
        let site = zones.fields[0];
        duel.fields[0].controller = Some(B);
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let runes = zones.owned(A, SeatZone::Runes).unwrap();
        let vi = place(&mut duel, "riftbound:vi-peacekeeper", A, base);
        let gold = place(&mut duel, "riftbound:gold", A, base);
        let physical = *duel.world().members(runes).unwrap().last().unwrap();
        place(&mut duel, "riftbound:navori-scout", B, site);
        attack(&mut duel, vi, site);
        duel.begin_trigger_placement().unwrap();
        let mut session = RiftboundSession::new(duel);
        if mode != 0 {
            session.enable_explicit_deflect().unwrap();
        }
        let SessionProgress::Choice(target) = session.advance().unwrap() else {
            panic!("target");
        };
        session
            .submit(A, target.request, &SessionInput::Option(0))
            .unwrap();
        let SessionProgress::Choice(fee) = session.advance().unwrap() else {
            panic!("fee");
        };
        let choices = session.observe(A).unwrap().candidates().unwrap();
        assert_eq!([choices[0].kind, choices[1].kind], [0x278, 0x279]);
        if mode == 0 {
            assert_eq!(choices.len(), 2);
            continue;
        }
        if mode >= 3 {
            let decline = mode == 4;
            let count = session.duel().world().members(runes).unwrap().len();
            session
                .submit(A, fee.request, &SessionInput::Option(u16::from(decline)))
                .unwrap();
            let paid = session.duel();
            assert_eq!(paid.turn().priority().chain().is_empty(), decline);
            assert_eq!(
                paid.world().members(runes).unwrap().len(),
                count - usize::from(!decline)
            );
            assert!(paid.world().members(base).unwrap().contains(&gold.entity));
            continue;
        }
        assert!(session.observe(B).unwrap().candidates().is_none());
        let expected = if mode == 1 { physical } else { gold.entity };
        let option = choices
            .iter()
            .position(|c| {
                c.kind == if mode == 1 { 0x2d8 } else { 0x2d9 }
                    && c.subject
                        .and_then(|h| session.duel().visible_choice_entity(A, h))
                        .is_some_and(|v| v.entity == expected)
                    && c.flags == u16::from(mode == 1)
            })
            .unwrap() as u16;
        assert!(
            session
                .submit(A, fee.request, &SessionInput::Option(u16::MAX))
                .is_err()
        );
        assert!(
            session
                .submit(B, fee.request, &SessionInput::Option(option))
                .is_err()
        );
        assert!(session.duel().turn().priority().chain().is_empty());
        session
            .submit(A, fee.request, &SessionInput::Option(option))
            .unwrap();
        let paid = session.duel();
        assert!(!paid.turn().priority().chain().is_empty());
        assert_eq!(
            paid.world().members(runes).unwrap().contains(&physical),
            mode == 2
        );
        assert_eq!(
            paid.world().members(base).unwrap().contains(&gold.entity),
            mode == 1
        );
        assert_eq!(
            paid.resources.amount(A, paid.rules.runes.energy()),
            Some(u32::from(mode == 1))
        );
        assert_eq!(paid.resources.amount(A, paid.rules.runes.wild()), Some(0));
    }
}

fn pack_bytes() -> PackBytes {
    let raw = fs::read(std::env::var_os("TCG_RIFTBOUND_TOURNAMENT_COMBAT_PACK").unwrap()).unwrap();
    let mut bytes = PackBytes::with_capacity(raw.len());
    bytes.extend_from_slice(&raw);
    bytes
}

fn routes(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

fn fund(duel: &mut Duel<'_, Xoshiro256PlusPlus>, actor: SeatId, domain: RuneDomain) {
    duel.resources
        .set(actor, duel.rules.runes.energy(), 10)
        .unwrap();
    duel.resources
        .set(actor, duel.rules.runes.power(domain), 4)
        .unwrap();
}

fn enter(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    actor: SeatId,
    source: EntityRef,
    destination: ZoneId,
) -> (ChainId, EntityRef) {
    let announced = duel
        .deploy(DeploymentChoice {
            actor,
            source,
            destination,
            accelerate: false,
        })
        .unwrap();
    let ChainProgress::CleaningUp {
        id,
        entered: Some(entered),
    } = duel
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap()
    else {
        panic!("the announced Unit enters the selected site");
    };
    assert_eq!(id, announced);
    assert_eq!(entered.destination, destination);
    assert_eq!(entered.orientation, crate::turn::EXHAUSTED);
    (id, entered.object)
}

fn attack(duel: &mut Duel<'_, Xoshiro256PlusPlus>, unit: EntityRef, site: ZoneId) {
    let mut request = duel
        .prepare_move(
            MoveCommand {
                actor: A,
                destination: site,
            },
            routes,
        )
        .unwrap();
    let option = request
        .candidates()
        .iter()
        .position(|candidate| candidate.unit == unit)
        .unwrap();
    let MoveCommit::Applied(moved) = duel
        .commit_move(&mut request, &[option.try_into().unwrap()], routes)
        .unwrap()
    else {
        panic!("the attacker must move in a committed group");
    };
    duel.capture_moved(moved).unwrap();
    assert!(duel.open_move_showdown(moved, false).unwrap());
}

fn resolve_trigger(duel: &mut Duel<'_, Xoshiro256PlusPlus>, actor: SeatId, id: ChainId) {
    let other = SeatId::new(actor.index() ^ 1).unwrap();
    assert_eq!(submit_pass(duel, actor), Window::SpellPriority(other));
    assert_eq!(submit_pass(duel, other), Window::ReadyToResolve(id));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert_eq!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    duel.finish_chain_cleanup(id).unwrap();
}

fn put_plain_trigger(duel: &mut Duel<'_, Xoshiro256PlusPlus>, actor: SeatId) -> ChainId {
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
    id
}

fn target_trigger(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    actor: SeatId,
    target: EntityRef,
) -> ChainId {
    duel.begin_trigger_placement().unwrap();
    let Some(PriorityPrompt::TriggerTarget(prompt)) = duel.open_trigger_targets(actor, 0).unwrap()
    else {
        panic!("the trigger offers its ordinary target");
    };
    let view = duel.observe(actor).unwrap();
    let cache = &duel.entry.observers[usize::from(actor.index())];
    let option = view
        .candidates()
        .unwrap()
        .iter()
        .position(|candidate| {
            candidate
                .subject
                .and_then(|handle| cache.resolve_handle(duel.world(), handle))
                == Some(target)
        })
        .unwrap();
    let choice = TriggerTargetResponse {
        request: prompt.request,
        option: option.try_into().unwrap(),
    };
    let TriggerTargetSubmission::Finished {
        chain: Some(chain),
        window: Window::SpellPriority(_),
    } = duel.submit_trigger_target(actor, choice).unwrap()
    else {
        panic!("the legal untaxed target announces the trigger");
    };
    chain
}

#[test]
#[ignore = "requires the signed V136 candidate at TCG_RIFTBOUND_TOURNAMENT_COMBAT_PACK"]
fn v136_tournament_chakram_grants_only_its_other_local_units_shield_until_turn_end() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, DECK);
    let zones = duel.zones();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let site = zones.fields[0];
    duel.fields[0].controller = Some(A);
    let friend = place(&mut duel, "riftbound:veteran-poro", A, site);
    let other_site = place(&mut duel, "riftbound:veteran-poro", A, zones.fields[1]);
    let chakram = place(&mut duel, "riftbound:chakram-dancer", A, hand);
    fund(&mut duel, A, RuneDomain::Mind);
    let (_, dancer) = enter(&mut duel, A, chakram, site);
    let trigger = put_plain_trigger(&mut duel, A);
    resolve_trigger(&mut duel, A, trigger);
    let shield = pack_symbol(pack.body, "keyword", "Shield").unwrap();
    assert_eq!(duel.view().extra_keyword_amount(friend, shield), Some(1));
    assert_eq!(duel.has_keyword(friend, shield), Some(true));
    assert_eq!(duel.has_keyword(dancer, shield), Some(false));
    assert_eq!(duel.has_keyword(other_site, shield), Some(false));
    duel.begin_ending(A).unwrap();
    duel.finish_ending().unwrap();
    assert_eq!(duel.has_keyword(friend, shield), Some(false));
}

#[test]
#[ignore = "requires the signed V136 candidate at TCG_RIFTBOUND_TOURNAMENT_COMBAT_PACK"]
fn v136_tournament_nidalee_winning_survivor_draws_after_combat_death_observers() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, DECK);
    let zones = duel.zones();
    let site = zones.fields[0];
    duel.fields[0].controller = Some(B);
    let nidalee = place(
        &mut duel,
        "riftbound:nidalee-cat-form",
        A,
        zones.owned(A, SeatZone::Base).unwrap(),
    );
    let defender = place(&mut duel, "riftbound:soaring-scout", B, site);
    attack(&mut duel, nidalee, site);
    assert_eq!(submit_pass(&mut duel, A), Window::ShowdownFocus(B));
    assert_eq!(submit_pass(&mut duel, B), Window::FinishShowdown);
    let roster = duel.combat_roster().unwrap();
    let rules = AssignmentRules::default();
    let mut combat = Combat::new(A, Some(B), true, roster.iter().copied(), rules).unwrap();
    let CombatProgress::Resolved(outcome) = combat.advance().unwrap() else {
        panic!("one Unit per side has a single forced combat allocation");
    };
    let showdown = ShowdownStart {
        battlefield: site,
        attacker: A,
        previous_controller: Some(B),
        combat: true,
    };
    let receipt = duel
        .apply_combat(
            CombatInput {
                showdown,
                roster: &roster,
                outcome,
                rules,
            },
            &OrdinaryCombat,
        )
        .unwrap();
    assert_eq!(receipt.deaths[0].before.lki.entity, defender);
    duel.capture_combat_deaths(&receipt).unwrap();
    assert!(duel.combat_victory(&receipt).is_err());
    assert_eq!(duel.pending_triggers()[0].origin.source, defender);
    let death = put_plain_trigger(&mut duel, B);
    resolve_trigger(&mut duel, B, death);
    assert_eq!(
        duel.combat_victory(&receipt).unwrap().unwrap().winner,
        Some(A)
    );
    assert_eq!(duel.pending_triggers()[0].origin.source, nidalee);
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let hand_count = duel.world().members(hand).unwrap().len();
    let win = put_plain_trigger(&mut duel, A);
    resolve_trigger(&mut duel, A, win);
    assert_eq!(duel.world().members(hand).unwrap().len(), hand_count + 1);
}

#[test]
#[ignore = "requires the signed V136 candidate at TCG_RIFTBOUND_TOURNAMENT_COMBAT_PACK"]
fn v136_tournament_vi_targets_one_enemy_from_the_physical_attack_and_stuns_it() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, DECK);
    let zones = duel.zones();
    let site = zones.fields[0];
    duel.fields[0].controller = Some(B);
    let vi = place(
        &mut duel,
        "riftbound:vi-peacekeeper",
        A,
        zones.owned(A, SeatZone::Base).unwrap(),
    );
    let defender = place(&mut duel, "riftbound:veteran-poro", B, site);
    let far_away = place(&mut duel, "riftbound:veteran-poro", B, zones.fields[1]);
    attack(&mut duel, vi, site);
    assert_eq!(duel.pending_triggers()[0].origin.source, vi);
    let id = target_trigger(&mut duel, A, defender);
    resolve_trigger(&mut duel, A, id);
    let stun = pack_symbol(pack.body, "keyword", "Stun").unwrap();
    assert_eq!(duel.has_keyword(defender, stun), Some(true));
    assert_eq!(duel.has_keyword(vi, stun), Some(false));
    assert_eq!(duel.can_assign_combat_damage(defender), Some(false));
    assert_eq!(duel.can_assign_combat_damage(far_away), Some(true));
}

#[test]
#[ignore = "requires the signed V136 candidate at TCG_RIFTBOUND_TOURNAMENT_COMBAT_PACK"]
fn v136_tournament_vi_deflect_declines_or_spends_one_power_before_arbitration() {
    use crate::triggers::target_ballot::TriggerTargetStage;

    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    for pay in [false, true] {
        let mut duel = setup_duel(&pack, DECK);
        let zones = duel.zones();
        let site = zones.fields[0];
        duel.fields[0].controller = Some(B);
        let vi = place(
            &mut duel,
            "riftbound:vi-peacekeeper",
            A,
            zones.owned(A, SeatZone::Base).unwrap(),
        );
        let defender = place(&mut duel, "riftbound:navori-scout", B, site);
        let resource = duel.rules.runes.power(RuneDomain::Order);
        duel.resources.set(A, resource, 1).unwrap();
        attack(&mut duel, vi, site);
        duel.begin_trigger_placement().unwrap();
        let Some(PriorityPrompt::TriggerTarget(target)) = duel.open_trigger_targets(A, 0).unwrap()
        else {
            panic!("Vi declares the defending target before requesting Deflect");
        };
        let TriggerTargetSubmission::Choice(PriorityPrompt::TriggerTarget(payment)) = duel
            .submit_trigger_target(
                A,
                TriggerTargetResponse {
                    request: target.request,
                    option: 0,
                },
            )
            .unwrap()
        else {
            panic!("the enemy Deflect keyword opens a distinct payment request");
        };
        assert_eq!(payment.stage, TriggerTargetStage::Deflect);
        assert_eq!(duel.resources.amount(A, resource), Some(1));
        assert!(duel.turn.priority().chain().is_empty());
        assert!(duel.observe(B).unwrap().candidates().is_none());
        let response = TriggerTargetResponse {
            request: payment.request,
            option: u16::from(!pay),
        };
        assert!(duel.submit_trigger_target(B, response).is_err());
        let TriggerTargetSubmission::Finished { chain, .. } =
            duel.submit_trigger_target(A, response).unwrap()
        else {
            panic!("payment or decline completes the trigger declaration");
        };
        assert_eq!(duel.resources.amount(A, resource), Some(u32::from(!pay)));
        assert_eq!(chain.is_some(), pay);
        if let Some(id) = chain {
            resolve_trigger(&mut duel, A, id);
        }
        assert_eq!(duel.can_assign_combat_damage(defender), Some(!pay));
    }
}

#[test]
#[ignore = "requires the signed V136 candidate at TCG_RIFTBOUND_TOURNAMENT_COMBAT_PACK"]
fn v136_tournament_fiora_reads_live_might_for_ganking_deflect_and_shield() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, DECK);
    let [site, other] = duel.zones().fields;
    duel.fields[0].controller = Some(A);
    let fiora = place(&mut duel, "riftbound:fiora-victorious", A, site);
    let command = MoveCommand {
        actor: A,
        destination: other,
    };
    let might = pack_symbol(pack.body, "stat", "might").unwrap();
    let layer = pack_symbol(pack.body, "layer", "add_might").unwrap();
    let shield = pack_symbol(pack.body, "keyword", "Shield").unwrap();
    let deflect = pack_symbol(pack.body, "keyword", "Deflect").unwrap();
    assert_eq!(duel.derived_stat(fiora, might), Some(4));
    assert_eq!(duel.has_keyword(fiora, shield), Some(false));
    assert!(
        !duel
            .prepare_move(command, routes)
            .is_ok_and(|mv| mv.candidates().iter().any(|option| option.unit == fiora))
    );
    duel.add_board_modifiers(
        &[fiora],
        layer,
        VmModifier::AddStat {
            stat: might,
            amount: 1,
        },
        Duration::Static,
    )
    .unwrap();
    assert_eq!(duel.view().extra_keyword_amount(fiora, shield), Some(1));
    assert_eq!(duel.view().effective_deflect(fiora, deflect), Some(1));
    assert!(
        duel.prepare_move(command, routes)
            .unwrap()
            .candidates()
            .iter()
            .any(|option| option.unit == fiora)
    );
    duel.add_board_modifiers(
        &[fiora],
        layer,
        VmModifier::AddStat {
            stat: might,
            amount: -1,
        },
        Duration::Static,
    )
    .unwrap();
    assert_eq!(duel.view().extra_keyword_amount(fiora, shield), Some(0));
    assert_eq!(duel.has_keyword(fiora, deflect), Some(false));
}

#[test]
#[ignore = "requires the signed V136 candidate at TCG_RIFTBOUND_TOURNAMENT_COMBAT_PACK"]
fn v136_tournament_sett_counts_current_buffed_friendly_units_at_his_field() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, DECK);
    let zones = duel.zones();
    let [site, other] = zones.fields;
    let sett = place(&mut duel, "riftbound:sett-kingpin", A, site);
    let friend = place(&mut duel, "riftbound:veteran-poro", A, site);
    let far_away = place(&mut duel, "riftbound:veteran-poro", A, other);
    let enemy = place(&mut duel, "riftbound:veteran-poro", B, site);
    let might = pack_symbol(pack.body, "stat", "might").unwrap();
    let buff = pack_symbol(pack.body, "counter", "buff").unwrap();
    assert_eq!(duel.derived_stat(sett, might), Some(5));
    for target in [friend, far_away, enemy] {
        duel.facts.set_counter(target, buff, 1);
    }
    assert_eq!(duel.derived_stat(sett, might), Some(6));
    duel.facts.set_counter(friend, buff, 0);
    assert_eq!(duel.derived_stat(sett, might), Some(5));
}

#[test]
#[ignore = "requires the signed V136 candidate at TCG_RIFTBOUND_TOURNAMENT_COMBAT_PACK"]
fn v136_tournament_barbara_checks_seven_runes_and_branches_on_the_chosen_gear() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    for (runes, empowered) in [(6, false), (7, false), (7, true)] {
        let mut duel = setup_duel(&pack, DECK);
        let zones = duel.zones();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let runes_zone = zones.owned(A, SeatZone::Runes).unwrap();
        let enemy_base = zones.owned(B, SeatZone::Base).unwrap();
        let enemy_trash = zones.owned(B, SeatZone::Trash).unwrap();
        let barbara = place(&mut duel, "riftbound:tomb-raider-barbara", A, hand);
        let gear = place(&mut duel, "riftbound:rage-amplifier", B, enemy_base);
        let counter = pack_symbol(pack.body, "counter", "empowered").unwrap();
        if empowered {
            duel.set_board_counter(B, gear, counter, 1).unwrap();
        }
        let already = duel.world().members(runes_zone).unwrap().len();
        for _ in already..runes {
            place(&mut duel, "riftbound:calm-rune", A, runes_zone);
        }
        fund(&mut duel, A, RuneDomain::Calm);
        let (id, _) = enter(&mut duel, A, barbara, base);
        if runes == 6 {
            duel.finish_chain_cleanup(id).unwrap();
            assert!(duel.pending_triggers().is_empty());
            continue;
        }
        let trigger = target_trigger(&mut duel, A, gear);
        resolve_trigger(&mut duel, A, trigger);
        assert_eq!(
            duel.world().locate(gear.entity).unwrap().zone,
            if empowered { enemy_base } else { enemy_trash }
        );
        if empowered {
            assert_eq!(duel.counter(gear, counter), Some(0));
        }
    }
}

#[test]
#[ignore = "requires the signed V136 candidate at TCG_RIFTBOUND_TOURNAMENT_COMBAT_PACK"]
fn v136_tournament_rengar_ambushes_to_an_enemy_occupied_site_over_a_lower_spell() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, DECK);
    let zones = duel.zones();
    let [site, empty] = zones.fields;
    duel.fields[0].controller = Some(A);
    place(&mut duel, "riftbound:veteran-poro", A, site);
    place(&mut duel, "riftbound:cloth-armor", A, empty);
    let grand = place(
        &mut duel,
        "riftbound:grand-strategem",
        A,
        zones.owned(A, SeatZone::Hand).unwrap(),
    );
    let rengar = place(
        &mut duel,
        "riftbound:rengar-trophy-hunter",
        B,
        zones.owned(B, SeatZone::Hand).unwrap(),
    );
    fund(&mut duel, A, RuneDomain::Order);
    fund(&mut duel, B, RuneDomain::Body);
    let lower = duel
        .cast(SpellChoice {
            actor: A,
            source: grand,
            targets: &[],
            chain_target: None,
        })
        .unwrap();
    assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
    let PriorityPrompt::Choice { request, actor: B } = duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("Rengar can act before the opposing spell resolves");
    };
    let cache = &duel.entry.observers[1];
    let view = duel.observe(B).unwrap();
    let offered: Vec<_> = view
        .candidates()
        .unwrap()
        .iter()
        .enumerate()
        .filter(|(_, option)| {
            option.kind == PriorityActionKind::PlayUnit as u16
                && option
                    .subject
                    .and_then(|handle| cache.resolve_handle(duel.world(), handle))
                    == Some(rengar)
        })
        .collect();
    assert_eq!(offered.len(), 1);
    let [(index, option)] = offered.as_slice() else {
        unreachable!()
    };
    assert_eq!(option.aux, u16::from(site.0));
    let PrioritySubmission::Deployment(id) = duel
        .submit_priority(
            B,
            PriorityResponse {
                request,
                option: (*index).try_into().unwrap(),
            },
            routes,
        )
        .unwrap()
    else {
        panic!("the enemy-occupied site is a normal Ambush choice");
    };
    let ChainProgress::CleaningUp {
        entered: Some(placed),
        ..
    } = duel
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap()
    else {
        panic!("Ambush enters on top of the existing spell");
    };
    assert_eq!(placed.destination, site);
    duel.finish_chain_cleanup(id).unwrap();
    assert_eq!(duel.turn.priority().chain()[0].id, lower);
}
