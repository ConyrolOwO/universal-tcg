//! The first Conquer is tracked per unit incarnation, not per player.

use super::batch4_burrow::{A, Game, Session, choose, funded, settle, zone};
use super::*;
use crate::{triggers::target_ballot::TriggerActionKind, turn::EXHAUSTED};
use tcg_ir::vm::AttachmentEligibility;

const LUCIAN: &str = "riftbound:lucian-merciless";
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/major/baltimore-10k-08-nasus.json"
);

fn score(duel: &mut Game<'_>, index: usize) {
    let site = duel.zones().fields[index];
    duel.fields[index].controller = Some(A);
    duel.sync_site_controllers();
    let score = BattlefieldScore {
        actor: A,
        site,
        kind: UnitScoringKind::Conquer,
    };
    let policy = session::score_policy(duel);
    assert!(matches!(
        duel.score(score, policy).unwrap(),
        BattlefieldOutcome::Scored { .. }
    ));
}

fn ready(duel: &mut Game<'_>, lucian: EntityRef) {
    let [capture] = duel.pending_triggers() else {
        panic!("one first Conquer")
    };
    assert_eq!(capture.origin.source, lucian);
    let mut session = Session::new(duel.clone());
    settle(&mut session);
    *duel = session.duel().clone();
    assert_eq!(
        duel.world().resolve_entity(lucian).unwrap().orientation,
        READY
    );
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn lucian_counts_only_his_first_personal_conquer_each_turn() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(
        &pack,
        &DECK.replace("riftbound:sigil-of-the-storm", "riftbound:kinkou-temple"),
    );
    let fields = duel.zones().fields;
    let lucian = place(&mut duel, LUCIAN, A, fields[0]);
    place(&mut duel, "riftbound:veteran-poro", A, fields[1]);
    duel.entry
        .world
        .set_orientation(lucian.entity, EXHAUSTED)
        .unwrap();

    let mut elsewhere = duel.clone();
    score(&mut elsewhere, 1);
    assert!(elsewhere.pending_triggers().is_empty());
    assert_eq!(
        elsewhere
            .world()
            .resolve_entity(lucian)
            .unwrap()
            .orientation,
        EXHAUSTED
    );
    score(&mut elsewhere, 0);
    ready(&mut elsewhere, lucian);

    score(&mut duel, 0);
    ready(&mut duel, lucian);
    crate::combat_apply::move_to(
        &mut duel.entry.world,
        lucian,
        fields[1],
        IncarnationChange::Preserve,
    )
    .unwrap();
    duel.entry
        .world
        .set_orientation(lucian.entity, EXHAUSTED)
        .unwrap();
    score(&mut duel, 1);
    assert!(duel.pending_triggers().is_empty());
    assert_eq!(
        duel.world().resolve_entity(lucian).unwrap().orientation,
        EXHAUSTED
    );

    duel.begin_ending(A).unwrap();
    duel.finish_ending().unwrap();
    duel.awaken(false).unwrap();
    duel.finish_beginning().unwrap();
    duel.channel(duel.turn.base_channel_limit(), 0).unwrap();
    duel.draw_for_turn().unwrap();
    duel.finish_draw().unwrap();
    assert_eq!(
        duel.world().resolve_entity(lucian).unwrap().orientation,
        EXHAUSTED
    );
    score(&mut duel, 1);
    ready(&mut duel, lucian);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn lucian_reassigns_equipment_with_a_one_rainbow_discount() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = funded(&pack, 3, 0, 0);
    let base = zone(&duel, SeatZone::Base);
    let hand = zone(&duel, SeatZone::Hand);
    let old = place(&mut duel, "riftbound:veteran-poro", A, base);
    let gear = place(&mut duel, "riftbound:forgefire-cape", A, base);
    let relation = duel.rules.action_observers.attached.unwrap();
    duel.apply_attachment(A, relation, gear, old, AttachmentEligibility::Eligible)
        .unwrap();
    let lucian = place(&mut duel, LUCIAN, A, hand);
    let mut session = Session::new(duel);
    settle(&mut session);
    let handle = session.duel().entry.observers[0]
        .projected_handle(session.duel().world(), lucian)
        .unwrap();
    choose(&mut session, |a| {
        a.kind == PriorityActionKind::PlayUnit as u16
            && a.subject == Some(handle)
            && a.aux == u16::from(base.0)
    });
    settle(&mut session);
    choose(&mut session, |a| a.kind == TriggerActionKind::Accept as u16);
    choose(&mut session, |a| a.kind == TriggerActionKind::Target as u16);
    settle(&mut session);
    let duel = session.duel();
    let entered = duel.world().bind_entity(lucian.entity).unwrap();
    assert_eq!(duel.facts.relation_target(relation, gear), Some(entered));
    let might = pack_symbol(duel.pack, "stat", "might").unwrap();
    assert_eq!(duel.derived_stat(entered, might), Some(6));
    assert_eq!(duel.resources.amount(A, duel.rules.runes.energy()), Some(0));
}
