//! Equipment play history and dynamically granted Weaponmaster in a real duel.

use super::*;
use crate::{resources::RuneDomain, triggers::target_ballot::TriggerActionKind, turn::EXHAUSTED};
use tcg_ir::vm::AttachmentEligibility;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/major/budapest-lunar-06-azir.json"
);
type Session<'p> = RiftboundSession<'p, Xoshiro256PlusPlus>;

fn funded<'p>(pack: &PackView<'p>) -> Duel<'p, Xoshiro256PlusPlus> {
    let mut duel = setup_duel(pack, DECK);
    let energy = duel.rules.runes.energy();
    duel.resources.set(A, energy, 10).unwrap();
    duel
}

fn next(session: &mut Session<'_>) -> SessionRequest {
    let SessionProgress::Choice(request) = session.advance().unwrap() else {
        panic!("expected a decision")
    };
    request
}

fn index(
    session: &Session<'_>,
    actor: SeatId,
    kind: Option<u16>,
    source: Option<EntityRef>,
    zone: Option<ZoneId>,
) -> Option<u16> {
    session
        .observe(actor)
        .unwrap()
        .candidates()?
        .iter()
        .position(|action| {
            kind.is_none_or(|kind| action.kind == kind)
                && source.is_none_or(|source| {
                    action
                        .subject
                        .and_then(|handle| session.duel().visible_choice_entity(actor, handle))
                        == Some(source)
                })
                && zone.is_none_or(|zone| action.aux == u16::from(zone.0))
        })
        .map(|index| index as u16)
}

fn choose(
    session: &mut Session<'_>,
    request: SessionRequest,
    kind: Option<u16>,
    source: Option<EntityRef>,
    zone: Option<ZoneId>,
) {
    let option = index(session, request.actor, kind, source, zone)
        .unwrap_or_else(|| panic!("missing {kind:?} {source:?} {zone:?} for {request:?}"));
    session
        .submit(
            request.actor,
            request.request,
            &SessionInput::Option(option),
        )
        .unwrap();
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
        choose(
            session,
            request,
            Some(PriorityActionKind::Pass as u16),
            None,
            None,
        );
    }
    panic!("the chain must settle")
}

fn legend(duel: &Duel<'_, Xoshiro256PlusPlus>) -> EntityRef {
    let zone = duel.zones().owned(A, SeatZone::Legend).unwrap();
    duel.world()
        .bind_entity(duel.world().members(zone).unwrap()[0])
        .unwrap()
}

fn can_summon(session: &Session<'_>) -> bool {
    index(
        session,
        A,
        Some(PriorityActionKind::ActivateGear as u16),
        Some(legend(session.duel())),
        None,
    )
    .is_some()
}

fn soldier_offer(session: &mut Session<'_>, site: ZoneId) -> (SessionRequest, EntityRef) {
    let offer = settle(session);
    assert!(
        matches!(
            offer.phase,
            SessionPhase::Priority(PriorityPrompt::TriggerTarget(_))
        ),
        "{offer:?}"
    );
    let duel = session.duel();
    assert_eq!(duel.pending_triggers().len(), 1);
    let token = duel.pending_triggers()[0].origin.source;
    let state = duel.world().resolve_entity(token).unwrap();
    let name = duel.pack.cards[state.definition.0 as usize]
        .card_id
        .to_native();
    assert_eq!(
        duel.pack.strings[name as usize].as_str(),
        "riftbound:sand-soldier"
    );
    assert_eq!(duel.entity_zone(token), Some(site));
    assert_eq!(state.orientation, EXHAUSTED);
    let keyword = pack_symbol(duel.pack, "keyword", "Weaponmaster").unwrap();
    let might = pack_symbol(duel.pack, "stat", "might").unwrap();
    assert_eq!(duel.view().has_keyword(token, keyword), Some(true));
    assert_eq!(duel.derived_stat(token, might), Some(2));
    (offer, token)
}

fn accept_gear(session: &mut Session<'_>, offer: SessionRequest, gear: EntityRef) {
    choose(
        session,
        offer,
        Some(TriggerActionKind::Accept as u16),
        None,
        None,
    );
    let target = next(session);
    assert_eq!(session.observe(A).unwrap().candidates().unwrap().len(), 1);
    choose(
        session,
        target,
        Some(TriggerActionKind::Target as u16),
        Some(gear),
        None,
    );
}

fn weaponmaster(session: &mut Session<'_>, site: ZoneId, gear: EntityRef) {
    let (offer, token) = soldier_offer(session, site);
    let runes = session.duel().zones().owned(A, SeatZone::Runes).unwrap();
    let before = session.duel().world().members(runes).unwrap().to_vec();
    accept_gear(session, offer, gear);
    let done = settle(session);
    assert!(
        matches!(
            done.phase,
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
        ),
        "{done:?}"
    );
    let duel = session.duel();
    let might = pack_symbol(duel.pack, "stat", "might").unwrap();
    let relation = duel.rules.action_observers.attached.unwrap();
    assert_eq!(duel.facts.relation_target(relation, gear), Some(token));
    assert_eq!(duel.entity_zone(gear), Some(site));
    assert_eq!(duel.derived_stat(token, might), Some(5));
    assert_eq!(duel.world().members(runes).unwrap(), before);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn emperor_pays_one_energy_and_exhausts_to_play_a_weaponmaster_at_base() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = funded(&pack);
    let zones = duel.zones();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let emperor = legend(&duel);
    let gear = place(&mut duel, "riftbound:forgefire-cape", A, hand);
    let energy = duel.rules.runes.energy();
    let wild = duel.rules.runes.wild();
    duel.resources.set(A, wild, 2).unwrap();
    let mut session = Session::new(duel);
    let start = next(&mut session);
    assert!(!can_summon(&session));
    choose(
        &mut session,
        start,
        Some(PriorityActionKind::PlayGear as u16),
        Some(gear),
        None,
    );
    let main = settle(&mut session);
    let gear = session.duel().world().bind_entity(gear.entity).unwrap();
    assert!(can_summon(&session));
    assert_eq!(session.duel().resources.amount(A, wild), Some(0));
    assert_eq!(session.duel().resources.amount(A, energy), Some(6));
    choose(
        &mut session,
        main,
        Some(PriorityActionKind::ActivateGear as u16),
        Some(emperor),
        None,
    );
    assert_eq!(session.duel().resources.amount(A, energy), Some(5));
    assert_eq!(
        session
            .duel()
            .world()
            .resolve_entity(emperor)
            .unwrap()
            .orientation,
        EXHAUSTED
    );
    weaponmaster(&mut session, base, gear);
    assert_eq!(session.duel().resources.amount(A, energy), Some(5));
    assert!(!can_summon(&session));
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn emperor_grants_royal_guard_soldier_a_free_reequip_across_zones() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = funded(&pack);
    let zones = duel.zones();
    let site = zones.fields[0];
    duel.fields[0].controller = Some(A);
    duel.sync_site_controllers();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let guard = place(&mut duel, "riftbound:royal-guard", A, hand);
    let previous = place(&mut duel, "riftbound:veteran-poro", A, base);
    let gear = place(&mut duel, "riftbound:forgefire-cape", A, base);
    let relation = duel.rules.action_observers.attached.unwrap();
    duel.apply_attachment(A, relation, gear, previous, AttachmentEligibility::Eligible)
        .unwrap();
    place(&mut duel, "riftbound:treasure-trove", A, base);
    place(
        &mut duel,
        "riftbound:b-f-sword",
        B,
        zones.owned(B, SeatZone::Base).unwrap(),
    );
    let other = place(&mut duel, "riftbound:tentacle", A, site);
    let keyword = pack_symbol(duel.pack, "keyword", "Weaponmaster").unwrap();
    assert_eq!(duel.view().has_keyword(other, keyword), Some(false));
    // The mirror opponent only benefits while their own legend is active.
    let enemy = place(
        &mut duel,
        "riftbound:sand-soldier",
        B,
        zones.owned(B, SeatZone::Base).unwrap(),
    );
    assert_eq!(duel.view().has_keyword(enemy, keyword), Some(true));
    let enemy_zone = zones.owned(B, SeatZone::Legend).unwrap();
    let enemy_legend = duel
        .world()
        .bind_entity(duel.world().members(enemy_zone).unwrap()[0])
        .unwrap();
    crate::combat_apply::move_to(
        &mut duel.entry.world,
        enemy_legend,
        zones.owned(B, SeatZone::Banish).unwrap(),
        IncarnationChange::Advance,
    )
    .unwrap();
    assert_eq!(duel.view().has_keyword(enemy, keyword), Some(false));
    let mut session = Session::new(duel);
    let start = next(&mut session);
    assert!(!can_summon(&session));
    choose(
        &mut session,
        start,
        Some(PriorityActionKind::PlayUnit as u16),
        Some(guard),
        Some(site),
    );
    weaponmaster(&mut session, site, gear);
    assert!(!can_summon(&session));
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn emperor_keeps_colored_equip_costs_and_preserves_the_old_host_on_failure_or_decline() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (power, accept) in [(1, true), (0, true), (1, false)] {
        let mut duel = funded(&pack);
        let zones = duel.zones();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let runes = zones.owned(A, SeatZone::Runes).unwrap();
        for id in duel.world().members(runes).unwrap().to_vec() {
            let rune = duel.world().bind_entity(id).unwrap();
            crate::combat_apply::move_to(
                &mut duel.entry.world,
                rune,
                zones.owned(A, SeatZone::RuneDeck).unwrap(),
                IncarnationChange::Advance,
            )
            .unwrap();
        }
        let order = duel.rules.runes.power(RuneDomain::Order);
        duel.resources.set(A, order, power).unwrap();
        let host = place(&mut duel, "riftbound:veteran-poro", A, base);
        let gear = place(&mut duel, "riftbound:b-f-sword", A, base);
        let guard = place(&mut duel, "riftbound:royal-guard", A, hand);
        let relation = duel.rules.action_observers.attached.unwrap();
        duel.apply_attachment(A, relation, gear, host, AttachmentEligibility::Eligible)
            .unwrap();
        let mut session = Session::new(duel);
        let start = next(&mut session);
        choose(
            &mut session,
            start,
            Some(PriorityActionKind::PlayUnit as u16),
            Some(guard),
            Some(base),
        );
        let (offer, token) = soldier_offer(&mut session, base);
        if accept {
            accept_gear(&mut session, offer, gear);
        } else {
            choose(
                &mut session,
                offer,
                Some(TriggerActionKind::Decline as u16),
                None,
                None,
            );
        }
        settle(&mut session);
        let duel = session.duel();
        let moved = accept && power != 0;
        assert_eq!(
            duel.resources.amount(A, order),
            Some(power - u32::from(moved))
        );
        assert_eq!(
            duel.facts.relation_target(relation, gear),
            Some(if moved { token } else { host })
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn emperor_ignores_equip_and_other_gear_and_resets_play_history_each_turn() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = funded(&pack);
    let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
    let base = duel.zones().owned(A, SeatZone::Base).unwrap();
    let plain = place(&mut duel, "riftbound:treasure-trove", A, hand);
    let equipment = place(&mut duel, "riftbound:b-f-sword", A, hand);
    let old = place(&mut duel, "riftbound:shurelya-s-requiem", A, base);
    let host = place(&mut duel, "riftbound:veteran-poro", A, base);
    duel.resources
        .set(A, duel.rules.runes.power(RuneDomain::Calm), 1)
        .unwrap();
    let mut session = Session::new(duel);
    let start = next(&mut session);
    choose(
        &mut session,
        start,
        Some(PriorityActionKind::ActivateGear as u16),
        Some(old),
        None,
    );
    let target = next(&mut session);
    choose(&mut session, target, None, Some(host), None);
    let main = settle(&mut session);
    assert!(!can_summon(&session));
    let duel = session.duel();
    assert_eq!(
        duel.resources
            .amount(A, duel.rules.runes.power(RuneDomain::Calm)),
        Some(0)
    );
    assert_eq!(
        duel.facts
            .relation_target(duel.rules.action_observers.attached.unwrap(), old),
        Some(host)
    );
    choose(
        &mut session,
        main,
        Some(PriorityActionKind::PlayGear as u16),
        Some(plain),
        None,
    );
    let main = settle(&mut session);
    assert!(!can_summon(&session));
    choose(
        &mut session,
        main,
        Some(PriorityActionKind::PlayGear as u16),
        Some(equipment),
        None,
    );
    let mut main = settle(&mut session);
    assert!(can_summon(&session));
    for actor in [A, B] {
        assert_eq!(main.actor, actor);
        choose(
            &mut session,
            main,
            Some(PriorityActionKind::EndTurn as u16),
            None,
            None,
        );
        main = settle(&mut session);
    }
    assert_eq!(main.actor, A);
    let metric = pack_symbol(pack.body, "metric", "turn_played_equipment").unwrap();
    assert_eq!(session.duel().view().player_metric(A, metric), Some(0));
    assert!(!can_summon(&session));
}
