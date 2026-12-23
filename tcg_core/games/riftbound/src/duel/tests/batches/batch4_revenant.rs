//! Immediate resource choices, object payments and the resulting triggered abilities.

use super::*;
use crate::{
    deployment::DEPLOYMENT_OBJECT_COST_ACTION,
    legend_resources::{LEGEND_RESOURCE_ACTION, SpendingScope},
    resources::RuneDomain,
    triggers::target_ballot::{TriggerActionKind, TriggerTargetStage},
    turn::EXHAUSTED,
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/major/budapest-lunar-05-mordekaiser.json"
);
const SWIMMER: &str = "riftbound:shimmering-swimmer";
type Session<'p> = RiftboundSession<'p, Xoshiro256PlusPlus>;
type Game<'p> = Duel<'p, Xoshiro256PlusPlus>;

fn setup<'p>(pack: &PackView<'p>, energy: u32) -> Game<'p> {
    let mut duel = setup_duel(pack, DECK);
    let zones = duel.zones();
    let runes = zones.owned(A, SeatZone::Runes).unwrap();
    let deck = zones.owned(A, SeatZone::RuneDeck).unwrap();
    for rune in duel.world().members(runes).unwrap().to_vec() {
        let slot = duel.world().members(deck).unwrap().len() as u16;
        duel.entry
            .world
            .move_entity(
                rune,
                Location { zone: deck, slot },
                IncarnationChange::Advance,
            )
            .unwrap();
    }
    duel.resources
        .set(A, duel.rules.runes.energy(), energy)
        .unwrap();
    duel
}

fn next(session: &mut Session<'_>) -> SessionRequest {
    let SessionProgress::Choice(request) = session.advance().unwrap() else {
        panic!("expected a decision")
    };
    request
}

fn actions(session: &Session<'_>, actor: SeatId) -> Vec<CandidateAction> {
    session
        .observe(actor)
        .unwrap()
        .candidates()
        .unwrap()
        .to_vec()
}

fn offered(session: &Session<'_>, kind: u16, source: EntityRef) -> bool {
    let handle = public_projection_tests::handle(session.duel(), A, source);
    actions(session, A)
        .iter()
        .any(|a| a.kind == kind && a.subject == Some(handle))
}

fn submit(session: &mut Session<'_>, request: SessionRequest, index: usize) {
    session
        .submit(
            request.actor,
            request.request,
            &SessionInput::Option(index as u16),
        )
        .unwrap();
}

fn choose(session: &mut Session<'_>, kind: u16, subject: Option<EntityRef>) {
    let request = next(session);
    let handle = subject
        .map(|entity| public_projection_tests::handle(session.duel(), request.actor, entity));
    let choices = actions(session, request.actor);
    let index = choices
        .iter()
        .position(|action| action.kind == kind && action.subject == handle)
        .unwrap_or_else(|| panic!("missing {kind:#x} {subject:?} at {request:?} in {choices:?}"));
    submit(session, request, index);
}

fn settle(session: &mut Session<'_>) -> SessionRequest {
    for _ in 0..16 {
        let request = next(session);
        if !matches!(
            request.phase,
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
        ) || !matches!(
            session.duel().turn.priority().window(),
            Window::SpellPriority(_)
        ) {
            return request;
        }
        choose(session, PriorityActionKind::Pass as u16, None);
    }
    panic!("chain did not settle")
}

fn resource(session: &Session<'_>) -> u32 {
    let duel = session.duel();
    let id = duel
        .rules
        .deployment
        .legend_resources()
        .resource_id(SpendingScope::UnitOrGear)
        .unwrap();
    duel.resources.amount(A, id).unwrap()
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn iron_revenant_only_banishes_own_unit_or_gear_and_pays_for_one_permanent() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (card, kind) in [
        ("riftbound:karthus-eternal", PriorityActionKind::PlayUnit),
        ("riftbound:heart-of-dark-ice", PriorityActionKind::PlayGear),
    ] {
        let mut duel = setup(&pack, 10);
        let zones = duel.zones();
        let trash = zones.owned(A, SeatZone::Trash).unwrap();
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let legend = zones.owned(A, SeatZone::Legend).unwrap();
        let legend = duel
            .world()
            .bind_entity(duel.world().members(legend).unwrap()[0])
            .unwrap();
        let source = place(&mut duel, card, A, hand);
        let expensive = place(&mut duel, "riftbound:tryndamere-barbarian", A, hand);
        place(&mut duel, "riftbound:smite", A, trash);
        place(
            &mut duel,
            SWIMMER,
            B,
            zones.owned(B, SeatZone::Trash).unwrap(),
        );
        let mut invalid = Session::new(duel.clone());
        next(&mut invalid);
        assert!(!offered(&invalid, LEGEND_RESOURCE_ACTION, legend));
        assert!(!offered(&invalid, kind as u16, source));

        let unit = place(&mut duel, SWIMMER, A, trash);
        let gear = place(&mut duel, "riftbound:b-f-sword", A, trash);
        let mut session = Session::new(duel);
        next(&mut session);
        // Two eligible payments are alternatives for a single exhaust.
        assert!(!offered(
            &session,
            PriorityActionKind::PlayUnit as u16,
            expensive
        ));
        choose(&mut session, kind as u16, Some(source));
        let request = next(&mut session);
        assert!(matches!(
            request.phase,
            SessionPhase::Priority(PriorityPrompt::DeploymentResources { .. })
        ));
        let choices = actions(&session, A);
        assert_eq!(choices.len(), 2);
        let card_to_pay = if kind == PriorityActionKind::PlayUnit {
            gear
        } else {
            unit
        };
        let target = public_projection_tests::handle(session.duel(), A, card_to_pay);
        let index = choices
            .iter()
            .position(|a| a.kind == LEGEND_RESOURCE_ACTION && a.target == Some(target))
            .unwrap();
        submit(&mut session, request, index);
        let duel = session.duel();
        assert_eq!(
            duel.world().locate(card_to_pay.entity).unwrap().zone,
            zones.owned(A, SeatZone::Banish).unwrap()
        );
        assert_eq!(
            duel.world().resolve_entity(legend).unwrap().orientation,
            EXHAUSTED
        );
        assert!(duel.turn.priority().chain().is_empty());
        assert_eq!(resource(&session), 1);
        choose(&mut session, CONTINUE_DEPLOYMENT_PAYMENT, None);
        settle(&mut session);
        assert_eq!(
            session.duel().world().locate(source.entity).unwrap().zone,
            base
        );
        assert_eq!(resource(&session), 0);
        assert!(!offered(&session, LEGEND_RESOURCE_ACTION, legend));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn iron_revenant_floating_power_cannot_pay_a_spell_or_an_equip_ability() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for ordinary in [false, true] {
        let mut duel = setup(&pack, 6);
        let zones = duel.zones();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let trash = zones.owned(A, SeatZone::Trash).unwrap();
        let legend = zones.owned(A, SeatZone::Legend).unwrap();
        let legend = duel
            .world()
            .bind_entity(duel.world().members(legend).unwrap()[0])
            .unwrap();
        place(&mut duel, SWIMMER, A, trash);
        place(&mut duel, SWIMMER, A, base);
        place(&mut duel, SWIMMER, B, zones.fields[0]);
        let spell = place(&mut duel, "riftbound:smite", A, hand);
        let sword = place(&mut duel, "riftbound:b-f-sword", A, base);
        let unit = place(&mut duel, "riftbound:karthus-eternal", A, hand);
        duel.resources
            .set(A, duel.rules.runes.wild(), u32::from(ordinary))
            .unwrap();
        let mut session = Session::new(duel);
        choose(&mut session, LEGEND_RESOURCE_ACTION, Some(legend));
        next(&mut session);
        assert_eq!(resource(&session), 1);
        assert!(offered(&session, PriorityActionKind::PlayUnit as u16, unit));
        assert_eq!(
            offered(&session, PriorityActionKind::PlaySpell as u16, spell),
            ordinary
        );
        assert_eq!(
            offered(&session, PriorityActionKind::ActivateGear as u16, sword),
            ordinary
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn iron_revenant_pays_for_an_adjusted_multidomain_accelerate_price() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup(&pack, 9);
    let zones = duel.zones();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    place(&mut duel, "riftbound:rek-sai-breacher", A, base);
    // Use the non-hand deployment path to isolate Breacher's Rainbow fee.
    let unit = place(
        &mut duel,
        "riftbound:tibbers",
        A,
        zones.owned(A, SeatZone::Champion).unwrap(),
    );
    let fury = duel.rules.runes.power(RuneDomain::Fury);
    duel.resources.set(A, fury, 2).unwrap();
    place(
        &mut duel,
        SWIMMER,
        A,
        zones.owned(A, SeatZone::Trash).unwrap(),
    );
    let mut session = Session::new(duel);
    let request = next(&mut session);
    let handle = public_projection_tests::handle(session.duel(), A, unit);
    let index = actions(&session, A)
        .iter()
        .position(|a| {
            a.kind == PriorityActionKind::PlayUnit as u16
                && a.subject == Some(handle)
                && a.flags & crate::ballots::ACCELERATE != 0
        })
        .expect("two stored Power plus the immediate restricted Power");
    submit(&mut session, request, index);
    let funding = next(&mut session);
    let choices = actions(&session, A);
    assert_eq!(choices.len(), 1);
    assert_eq!(choices[0].kind, LEGEND_RESOURCE_ACTION);
    submit(&mut session, funding, 0);
    choose(&mut session, CONTINUE_DEPLOYMENT_PAYMENT, None);
    settle(&mut session);
    let game = session.duel();
    assert_eq!(game.world().locate(unit.entity).unwrap().zone, base);
    assert_eq!(game.world().entity(unit.entity).unwrap().orientation, READY);
    assert_eq!(game.resources.amount(A, fury), Some(0));
    assert_eq!(resource(&session), 0);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn iron_revenant_cannot_fund_atakhan_from_the_pending_sacrifice() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (power, prior_death) in [(2, false), (3, false), (2, true)] {
        let mut duel = setup(&pack, 7);
        let zones = duel.zones();
        let source = place(
            &mut duel,
            "riftbound:atakhan",
            A,
            zones.owned(A, SeatZone::Hand).unwrap(),
        );
        let donor = place(
            &mut duel,
            SWIMMER,
            A,
            zones.owned(A, SeatZone::Base).unwrap(),
        );
        let order = duel.rules.runes.power(RuneDomain::Order);
        duel.resources.set(A, order, power).unwrap();
        let trash = zones.owned(A, SeatZone::Trash).unwrap();
        let prior = prior_death.then(|| place(&mut duel, SWIMMER, A, trash));
        let mut session = Session::new(duel);
        next(&mut session);
        assert_eq!(
            offered(&session, PriorityActionKind::PlayUnit as u16, source),
            power == 3 || prior_death
        );
        if power == 3 || prior_death {
            choose(
                &mut session,
                PriorityActionKind::PlayUnit as u16,
                Some(source),
            );
            if let Some(prior) = prior {
                let funding = next(&mut session);
                let choices = actions(&session, A);
                assert_eq!(choices.len(), 1);
                assert_eq!(choices[0].kind, LEGEND_RESOURCE_ACTION);
                assert_eq!(
                    choices[0].target,
                    Some(public_projection_tests::handle(session.duel(), A, prior))
                );
                submit(&mut session, funding, 0);
                assert_eq!(resource(&session), 1);
                assert_eq!(
                    session.duel().world().locate(prior.entity).unwrap().zone,
                    zones.owned(A, SeatZone::Banish).unwrap()
                );
                assert!(session.duel().world().resolve_entity(donor).is_some());
                choose(&mut session, CONTINUE_DEPLOYMENT_PAYMENT, None);
            }
            choose(&mut session, DEPLOYMENT_OBJECT_COST_ACTION, Some(donor));
            assert_eq!(session.duel().resources.amount(A, order), Some(0));
            assert_eq!(resource(&session), 0);
            assert_eq!(
                session.duel().world().locate(donor.entity).unwrap().zone,
                trash
            );
            settle(&mut session);
            assert_eq!(
                actions(&session, A)
                    .iter()
                    .any(|a| a.kind == LEGEND_RESOURCE_ACTION),
                !prior_death
            );
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn shimmering_swimmer_charges_only_an_opposing_deflect_target_after_the_optional_kill() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for pay in [None, Some(false), Some(true)] {
        let mut duel = setup(&pack, 3);
        let zones = duel.zones();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let trash = zones.owned(A, SeatZone::Trash).unwrap();
        let source = place(&mut duel, SWIMMER, A, hand);
        let ally = place(&mut duel, "riftbound:navori-scout", A, base);
        let gear = place(
            &mut duel,
            "riftbound:banner-of-conquest",
            A,
            zones.fields[0],
        );
        let enemy = place(
            &mut duel,
            "riftbound:navori-scout",
            B,
            zones.owned(B, SeatZone::Base).unwrap(),
        );
        let power = duel.rules.runes.power(RuneDomain::Fury);
        duel.resources.set(A, power, 1).unwrap();
        let mut session = Session::new(duel);
        choose(
            &mut session,
            PriorityActionKind::PlayUnit as u16,
            Some(source),
        );
        next(&mut session);
        assert_eq!(actions(&session, A).len(), 3);
        assert!(!offered(&session, DEPLOYMENT_OBJECT_COST_ACTION, enemy));
        choose(
            &mut session,
            DEPLOYMENT_OBJECT_COST_ACTION,
            pay.map(|_| gear),
        );
        let request = settle(&mut session);
        assert_eq!(session.duel().resources.amount(A, power), Some(1));
        assert_eq!(session.duel().entity_zone(ally), Some(base));
        if let Some(accept) = pay {
            assert_eq!(
                session.duel().world().locate(gear.entity).unwrap().zone,
                trash
            );
            assert!(matches!(
                request.phase,
                SessionPhase::Priority(PriorityPrompt::TriggerTarget(_))
            ));
            choose(&mut session, TriggerActionKind::Target as u16, Some(enemy));
            let fee = next(&mut session);
            assert!(
                matches!(fee.phase, SessionPhase::Priority(PriorityPrompt::TriggerTarget(prompt)) if prompt.stage == TriggerTargetStage::Deflect)
            );
            submit(&mut session, fee, usize::from(!accept));
            settle(&mut session);
            assert_eq!(
                session.duel().resources.amount(A, power),
                Some(u32::from(!accept))
            );
        } else {
            assert_eq!(session.duel().entity_zone(gear), Some(zones.fields[0]));
            assert!(matches!(
                request.phase,
                SessionPhase::Priority(PriorityPrompt::Choice { .. })
            ));
        }
        let game = session.duel();
        assert_eq!(
            game.counter(enemy, game.rules.combat.damage_counter()),
            Some(if pay == Some(true) { 2 } else { 0 })
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn shimmering_swimmer_resolves_both_a_paid_unit_deathknell_and_the_entry_damage() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup(&pack, 3);
    let zones = duel.zones();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let source = place(&mut duel, SWIMMER, A, hand);
    let donor = place(&mut duel, "riftbound:soaring-scout", A, base);
    let victim = place(
        &mut duel,
        SWIMMER,
        B,
        zones.owned(B, SeatZone::Base).unwrap(),
    );
    let mut session = Session::new(duel);
    choose(
        &mut session,
        PriorityActionKind::PlayUnit as u16,
        Some(source),
    );
    choose(&mut session, DEPLOYMENT_OBJECT_COST_ACTION, Some(donor));
    let prompt = settle(&mut session);
    if prompt.phase == SessionPhase::TriggerOrder {
        submit(&mut session, prompt, 0);
        settle(&mut session);
    }
    choose(&mut session, TriggerActionKind::Target as u16, Some(victim));
    settle(&mut session);
    let game = session.duel();
    let runes = zones.owned(A, SeatZone::Runes).unwrap();
    assert_eq!(game.world().members(runes).unwrap().len(), 1);
    assert_eq!(
        game.counter(victim, game.rules.combat.damage_counter()),
        Some(2)
    );
    assert_eq!(
        game.world().locate(donor.entity).unwrap().zone,
        zones.owned(A, SeatZone::Trash).unwrap()
    );
}
