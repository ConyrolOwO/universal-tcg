use tcg_pack::game_pack::PackBytes;

use super::*;
use crate::{
    ballots::GEAR_REACTION,
    resources::RuneDomain,
    triggers::{
        opponent_ballot::{CHOOSE_OPPONENT, OpponentResponse},
        target_ballot::TriggerTargetResponse,
    },
    turn::EXHAUSTED,
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
);
const FIZZLE: FizzlePolicy = FizzlePolicy::KeepIndependentEffects;

fn archive() -> PackBytes {
    let path = std::env::var_os("TCG_RIFTBOUND_V136_PACK")
        .or_else(|| std::env::var_os("TCG_RIFTBOUND_BATCH1_PACK"))
        .expect("set TCG_RIFTBOUND_V136_PACK");
    let bytes = fs::read(path).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

fn routes(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

fn fund(duel: &mut Duel<'_, Xoshiro256PlusPlus>, actor: SeatId) {
    duel.resources
        .set(actor, duel.rules.runes.energy(), 12)
        .unwrap();
    for domain in RuneDomain::ALL {
        duel.resources
            .set(actor, duel.rules.runes.power(domain), 3)
            .unwrap();
    }
}

fn announce_spell(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    code: &str,
    actor: SeatId,
    unit: EntityRef,
) -> ChainId {
    let hand = duel.zones().owned(actor, SeatZone::Hand).unwrap();
    let source = place(duel, code, actor, hand);
    duel.cast(SpellChoice {
        actor,
        source,
        targets: &[vec![unit]],
        chain_target: None,
    })
    .unwrap()
}

fn resolve_effect(duel: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) {
    while let Window::SpellPriority(seat) = duel.turn.priority().window() {
        submit_pass(duel, seat);
    }
    assert_eq!(duel.turn.priority().window(), Window::ReadyToResolve(id));
    duel.begin_chain_resolution(FIZZLE).unwrap();
    if duel.turn.priority().window() != Window::CleaningUp(id) {
        assert_eq!(
            duel.advance_effect(64).unwrap(),
            ChainProgress::CleaningUp { id, entered: None }
        );
    }
    duel.finish_chain_cleanup(id).unwrap();
}

fn announce_plain_trigger(duel: &mut Duel<'_, Xoshiro256PlusPlus>, actor: SeatId) -> ChainId {
    duel.begin_trigger_placement().unwrap();
    let chain = duel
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
    duel.finish_trigger_placement().unwrap();
    chain
}

#[test]
#[ignore = "requires the Batch 1 candidate at TCG_RIFTBOUND_V136_PACK"]
fn batch1_spirit_wheel_authenticates_optional_energy_and_exhaust_to_draw() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let zones = duel.zones();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let wheel = place(&mut duel, "riftbound:spirit-wheel", A, base);
    let ally = place(&mut duel, "riftbound:veteran-poro", A, base);
    let enemy = place(
        &mut duel,
        "riftbound:veteran-poro",
        B,
        zones.owned(B, SeatZone::Base).unwrap(),
    );
    fund(&mut duel, A);

    let unrelated = announce_spell(&mut duel, "riftbound:ki-barrier", A, enemy);
    assert!(duel.pending_triggers().is_empty());
    resolve_effect(&mut duel, unrelated);

    let guard = announce_spell(&mut duel, "riftbound:ki-barrier", A, ally);
    assert_eq!(duel.pending_triggers().len(), 1);
    assert_eq!(duel.pending_triggers()[0].origin.source, wheel);
    duel.begin_trigger_placement().unwrap();

    for pay in [false, true] {
        let mut branch = duel.clone();
        let PriorityPrompt::TriggerFee { request, actor: A } =
            branch.open_priority(routes, &[]).unwrap()
        else {
            panic!("Spirit Wheel must offer its optional fee");
        };
        assert!(branch.observe(B).unwrap().candidates().is_none());
        let kind = if pay {
            PAY_TRIGGER_FEE
        } else {
            SKIP_TRIGGER_FEE
        };
        let option = branch
            .observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|candidate| candidate.kind == kind)
            .unwrap()
            .try_into()
            .unwrap();
        let hand_count = branch.world().members(hand).unwrap().len();
        let energy = branch.rules.runes.energy();
        let initial_energy = branch.resources.amount(A, energy).unwrap();
        let answer = PriorityResponse { request, option };
        assert!(branch.submit_trigger_fee(B, answer).is_err());
        let TriggerTargetSubmission::Finished { chain, .. } =
            branch.submit_trigger_fee(A, answer).unwrap()
        else {
            panic!("a known Energy and source exhaust cost commits without another choice");
        };
        assert!(branch.submit_trigger_fee(A, answer).is_err());
        assert_eq!(chain.is_some(), pay);
        if let Some(id) = chain {
            resolve_effect(&mut branch, id);
        }
        assert_eq!(
            branch.resources.amount(A, energy),
            Some(initial_energy - u32::from(pay))
        );
        assert_eq!(
            branch.world().resolve_entity(wheel).unwrap().orientation,
            if pay { EXHAUSTED } else { READY }
        );
        assert_eq!(
            branch.world().members(hand).unwrap().len(),
            hand_count + usize::from(pay)
        );
        resolve_effect(&mut branch, guard);
    }
}

fn start_combat(duel: &mut Duel<'_, Xoshiro256PlusPlus>, attacker: EntityRef, site: ZoneId) {
    duel.fields[0].controller = Some(B);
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
        .position(|candidate| candidate.unit == attacker)
        .unwrap()
        .try_into()
        .unwrap();
    let MoveCommit::Applied(moved) = duel.commit_move(&mut request, &[option], routes).unwrap()
    else {
        panic!("the attacker must move into the occupied battlefield");
    };
    duel.capture_moved(moved).unwrap();
    assert!(duel.open_move_showdown(moved, false).unwrap());
}

fn first_combat(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    attacker: EntityRef,
    site: ZoneId,
) -> CombatReceipt {
    start_combat(duel, attacker, site);
    assert_eq!(submit_pass(duel, A), Window::ShowdownFocus(B));
    assert_eq!(submit_pass(duel, B), Window::FinishShowdown);
    let roster = duel.combat_roster().unwrap();
    let rules = AssignmentRules::default();
    let mut combat = Combat::new(A, Some(B), true, roster.iter().copied(), rules).unwrap();
    let CombatProgress::Resolved(outcome) = combat.advance().unwrap() else {
        panic!("one unit per side gives a forced combat assignment");
    };
    duel.apply_combat(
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
    .unwrap()
}

#[test]
#[ignore = "requires the Batch 1 candidate at TCG_RIFTBOUND_V136_PACK"]
fn batch1_draven_scores_from_live_combat_wins_and_only_real_combat_deaths() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for defender in ["riftbound:veteran-poro", "riftbound:elder-dragon"] {
        let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
        let zones = duel.zones();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let site = zones.fields[0];
        let draven = place(&mut duel, "riftbound:draven-audacious", A, base);
        place(&mut duel, defender, B, site);
        let outcome = first_combat(&mut duel, draven, site);
        duel.capture_combat_deaths(&outcome).unwrap();
        if defender == "riftbound:veteran-poro" {
            assert!(duel.pending_triggers().is_empty());
            assert_eq!(
                duel.combat_victory(&outcome).unwrap().unwrap().winner,
                Some(A)
            );
            assert_eq!(duel.pending_triggers().len(), 1);
            assert_eq!(duel.pending_triggers()[0].origin.source, draven);
            let chain = announce_plain_trigger(&mut duel, A);
            resolve_effect(&mut duel, chain);
            assert_eq!(duel.turn.scores().points(A).unwrap(), 1);
            duel.combat_victory(&outcome).unwrap();
            assert!(duel.pending_triggers().is_empty());
        } else {
            assert_eq!(duel.pending_triggers().len(), 1);
            assert_eq!(duel.pending_triggers()[0].origin.source, draven);
            duel.begin_trigger_placement().unwrap();
            let PriorityPrompt::TriggerOpponent { request, actor: A } =
                duel.open_priority(routes, &[]).unwrap()
            else {
                panic!("Draven's combat death must ask its last controller for an opponent");
            };
            assert!(duel.observe(B).unwrap().candidates().is_none());
            let candidates = duel.observe(A).unwrap();
            let [choice] = candidates.candidates().unwrap() else {
                panic!("a duel has one opponent");
            };
            assert_eq!(
                (choice.kind, choice.aux),
                (CHOOSE_OPPONENT, u16::from(B.index()))
            );
            let answer = OpponentResponse { request, option: 0 };
            assert!(duel.submit_opponent_trigger(B, answer).is_err());
            let chain = duel.submit_opponent_trigger(A, answer).unwrap();
            resolve_effect(&mut duel, chain);
            assert_eq!(duel.turn.scores().points(B).unwrap(), 1);
        }
    }

    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let base = duel.zones().owned(A, SeatZone::Base).unwrap();
    let draven = place(&mut duel, "riftbound:draven-audacious", A, base);
    fund(&mut duel, A);
    let kill = announce_spell(&mut duel, "riftbound:vengeance", A, draven);
    resolve_effect(&mut duel, kill);
    assert!(duel.pending_triggers().is_empty());
    assert_eq!(duel.turn.scores().points(B).unwrap(), 0);
}

fn next_beginning(duel: &mut Duel<'_, Xoshiro256PlusPlus>, ending: SeatId) {
    duel.begin_ending(ending).unwrap();
    duel.finish_ending().unwrap();
    duel.awaken(false).unwrap();
    duel.capture_beginning().unwrap();
}

#[test]
#[ignore = "requires the Batch 1 candidate at TCG_RIFTBOUND_V136_PACK"]
fn batch1_spinning_axe_uses_quick_draw_and_expires_only_if_unattached() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let zones = duel.zones();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let host = place(&mut duel, "riftbound:veteran-poro", A, base);
    place(
        &mut duel,
        "riftbound:veteran-poro",
        B,
        zones.owned(B, SeatZone::Base).unwrap(),
    );
    let from_hand = place(&mut duel, "riftbound:spinning-axe", A, hand);
    let energy = duel.rules.runes.energy();
    let fury = duel.rules.runes.power(RuneDomain::Fury);
    let legend = zones.owned(A, SeatZone::Legend).unwrap();
    let legend = duel.world().members(legend).unwrap()[0];
    duel.entry.world.set_orientation(legend, EXHAUSTED).unwrap();
    duel.resources.set(A, energy, 12).unwrap();
    duel.resources.set(A, fury, 3).unwrap();
    let PriorityPrompt::Choice { request, actor: A } = duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("Quick-Draw must be offered as a reaction gear play");
    };
    let view = duel.observe(A).unwrap();
    let option = view
        .candidates()
        .unwrap()
        .iter()
        .position(|candidate| {
            candidate.kind == PriorityActionKind::PlayGear as u16
                && candidate.flags == GEAR_REACTION
                && candidate
                    .subject
                    .and_then(|handle| view.observer.resolve_handle(duel.world(), handle))
                    == Some(from_hand)
        })
        .unwrap()
        .try_into()
        .unwrap();
    let PrioritySubmission::Deployment(id) = duel
        .submit_priority(A, PriorityResponse { request, option }, routes)
        .unwrap()
    else {
        panic!("the ballot must announce the equipment");
    };
    let ChainProgress::CleaningUp {
        entered: Some(entered),
        ..
    } = duel.begin_chain_resolution(FIZZLE).unwrap()
    else {
        panic!("the equipment enters before the Quick-Draw trigger picks a host");
    };
    assert_eq!(duel.resources.amount(A, energy), Some(10));
    assert_eq!(duel.resources.amount(A, fury), Some(2));
    assert!(duel.finish_chain_cleanup(id).is_err());
    let axe = entered.object;
    duel.begin_trigger_placement().unwrap();
    let Some(PriorityPrompt::TriggerTarget(prompt)) = duel.open_trigger_targets(A, 0).unwrap()
    else {
        panic!("Quick-Draw must offer a friendly unit after the equipment enters");
    };
    let view = duel.observe(A).unwrap();
    let [target] = view.candidates().unwrap() else {
        panic!("the enemy base unit must never appear as a host");
    };
    assert_eq!(
        view.observer
            .resolve_handle(duel.world(), target.subject.unwrap()),
        Some(host)
    );
    let response = TriggerTargetResponse {
        request: prompt.request,
        option: 0,
    };
    assert!(duel.submit_trigger_target(B, response).is_err());
    let TriggerTargetSubmission::Finished {
        chain: Some(attach),
        ..
    } = duel.submit_trigger_target(A, response).unwrap()
    else {
        panic!("the authenticated friendly host announces Quick-Draw");
    };

    let mut moved_host = duel.clone();
    let retreat = announce_spell(&mut moved_host, "riftbound:retreat", A, host);
    resolve_effect(&mut moved_host, retreat);
    resolve_effect(&mut moved_host, attach);
    let relation = pack_symbol(pack.body, "relation", "attached").unwrap();
    assert!(moved_host.facts.relation_target(relation, axe).is_none());

    let might = pack_symbol(pack.body, "stat", "might").unwrap();
    let previous = duel.derived_stat(host, might).unwrap();
    resolve_effect(&mut duel, attach);
    assert_eq!(duel.facts.relation_target(relation, axe), Some(host));
    assert_eq!(duel.derived_stat(host, might), Some(previous + 3));
    let temporary = pack_symbol(pack.body, "keyword", "Temporary").unwrap();
    assert_eq!(duel.has_keyword(axe, temporary), Some(true));

    for (mut branch, attached) in [(duel, true), (moved_host, false)] {
        next_beginning(&mut branch, A);
        assert!(branch.pending_triggers().is_empty());
        branch.finish_beginning().unwrap();
        branch.channel(branch.turn.base_channel_limit(), 0).unwrap();
        branch.draw_for_turn().unwrap();
        branch.finish_draw().unwrap();
        next_beginning(&mut branch, B);
        assert_eq!(branch.pending_triggers().len(), usize::from(!attached));
        if !attached {
            assert_eq!(branch.pending_triggers()[0].origin.source, axe);
            let expiry = announce_plain_trigger(&mut branch, A);
            resolve_effect(&mut branch, expiry);
        }
        let expected = if attached {
            base
        } else {
            zones.owned(A, SeatZone::Trash).unwrap()
        };
        assert_eq!(branch.world().locate(axe.entity).unwrap().zone, expected);
    }
}

#[test]
#[ignore = "requires the Batch 1 candidate at TCG_RIFTBOUND_V136_PACK"]
fn batch1_overzealous_fan_pays_its_own_death_before_relocating_an_attacker() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let zones = duel.zones();
    let site = zones.fields[0];
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let attacker = place(&mut duel, "riftbound:veteran-poro", A, base);
    place(&mut duel, "riftbound:veteran-poro", A, zones.fields[1]);
    let fan = place(&mut duel, "riftbound:overzealous-fan", B, site);
    start_combat(&mut duel, attacker, site);
    assert_eq!(duel.pending_triggers().len(), 1);
    assert_eq!(duel.pending_triggers()[0].origin.source, fan);
    duel.begin_trigger_placement().unwrap();
    let PriorityPrompt::TriggerFee { request, actor: B } = duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("the Fan's controller must elect whether to pay");
    };
    assert!(duel.observe(A).unwrap().candidates().is_none());
    let fee_option = |duel: &Duel<'_, Xoshiro256PlusPlus>, kind| {
        duel.observe(B)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|candidate| candidate.kind == kind)
            .unwrap()
            .try_into()
            .unwrap()
    };
    let mut declined = duel.clone();
    let skip = fee_option(&declined, SKIP_TRIGGER_FEE);
    let TriggerTargetSubmission::Finished { chain: None, .. } = declined
        .submit_trigger_fee(
            B,
            PriorityResponse {
                request,
                option: skip,
            },
        )
        .unwrap()
    else {
        panic!("declining does not announce or pay for the ability");
    };
    assert_eq!(declined.entity_zone(fan), Some(site));
    assert_eq!(declined.entity_zone(attacker), Some(site));

    let pay = fee_option(&duel, PAY_TRIGGER_FEE);
    let TriggerTargetSubmission::Choice(PriorityPrompt::TriggerTarget(target)) = duel
        .submit_trigger_fee(
            B,
            PriorityResponse {
                request,
                option: pay,
            },
        )
        .unwrap()
    else {
        panic!("paying first chooses the attacking unit");
    };
    let defender = duel.observe(B).unwrap();
    let [candidate] = defender.candidates().unwrap() else {
        panic!("only the unit at the contested site is attacking");
    };
    assert_eq!(
        defender
            .observer
            .resolve_handle(duel.world(), candidate.subject.unwrap()),
        Some(attacker)
    );
    let TriggerTargetSubmission::Choice(PriorityPrompt::TriggerObjectFee { request, actor: B }) =
        duel.submit_trigger_target(
            B,
            TriggerTargetResponse {
                request: target.request,
                option: 0,
            },
        )
        .unwrap()
    else {
        panic!("announcing the target is followed by the destroy cost");
    };
    let destroy = fee_option(&duel, DESTROY_TRIGGER_FEE);
    let answer = PriorityResponse {
        request,
        option: destroy,
    };
    assert!(duel.submit_trigger_object_fee(A, answer).is_err());
    let TriggerTargetSubmission::Finished {
        chain: Some(id), ..
    } = duel.submit_trigger_object_fee(B, answer).unwrap()
    else {
        panic!("paying the cost finalizes the relocation");
    };
    assert_eq!(
        duel.world().locate(fan.entity).unwrap().zone,
        zones.owned(B, SeatZone::Trash).unwrap()
    );
    assert_eq!(duel.entity_zone(attacker), Some(site));
    resolve_effect(&mut duel, id);
    assert_eq!(duel.entity_zone(attacker), Some(base));
    assert_eq!(
        duel.world().resolve_entity(attacker).unwrap().orientation,
        EXHAUSTED
    );
}
