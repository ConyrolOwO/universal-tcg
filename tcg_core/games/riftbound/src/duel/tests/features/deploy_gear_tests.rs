use std::fs;

use tcg_core::{EntityState, random::Xoshiro256PlusPlus};
use tcg_ir::vm::TargetBindings;
use tcg_pack::{
    DeckSpec,
    game_pack::{PackBytes, read_pack},
};

use crate::setup::{Opening, READY};

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DREAMROOT: &str = "riftbound:blossoming-dreamroot";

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
    let world = &mut duel.entry.world;
    let slot = world.members(zone).unwrap().len() as u16;
    let id = world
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
    world.bind_entity(id).unwrap()
}

#[test]
#[ignore = "requires the signed V136 502+ candidate at TCG_RIFTBOUND_DEPLOY_GEAR_PACK"]
fn actual_dreamroot_deploy_and_only_the_local_opposing_hold_kills_it() {
    let path = std::env::var_os("TCG_RIFTBOUND_DEPLOY_GEAR_PACK")
        .expect("set TCG_RIFTBOUND_DEPLOY_GEAR_PACK to the signed candidate");
    let bytes = fs::read(path).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    let pack = read_pack(&aligned).unwrap();
    let raw: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
    ))
    .unwrap();
    let deck: DeckSpec = serde_json::from_value(raw["deck"].clone()).unwrap();
    let mut opening = Opening::new(
        &pack,
        [&deck, &deck],
        Some(A),
        Xoshiro256PlusPlus::from_seed(1),
    )
    .unwrap();
    for player in [A, B] {
        let request = opening.observe(player).unwrap().request_id.unwrap();
        opening.submit_mulligan(player, request, &[]).unwrap();
    }
    opening.finish_empty_beginning().unwrap();
    let mut duel = Duel::from_opening(&pack, opening.into_first_main().unwrap()).unwrap();
    let zones = duel.zones();
    let [other, site] = zones.fields;
    let a_hand = zones.owned(A, SeatZone::Hand).unwrap();
    let a_trash = zones.owned(A, SeatZone::Trash).unwrap();
    let a_runes = zones.owned(A, SeatZone::Runes).unwrap();
    let dreamroot = place(&mut duel, DREAMROOT, A, a_hand);
    for field in [other, site] {
        place(&mut duel, "riftbound:veteran-poro", B, field);
    }
    duel.fields[0].controller = Some(B);
    duel.fields[1].controller = Some(B);
    for _ in 0..2 {
        place(&mut duel, "riftbound:mind-rune", A, a_runes);
    }

    let rule = FizzlePolicy::KeepIndependentEffects;
    let played = duel
        .deploy(DeploymentChoice {
            actor: A,
            source: dreamroot,
            destination: site,
            accelerate: false,
        })
        .unwrap();
    let ChainProgress::CleaningUp {
        id,
        entered: Some(entered),
    } = duel.begin_chain_resolution(rule).unwrap()
    else {
        panic!("the deployed Gear should enter in its own resolution")
    };
    assert_eq!(
        (id, entered.object.entity, entered.destination),
        (played, dreamroot.entity, site)
    );
    assert_eq!(duel.finish_chain_cleanup(played).unwrap(), Window::Main(A));
    assert!(duel.turn().priority().showdown().is_none());
    assert_eq!(duel.battlefield_control()[1].controller, Some(B));
    assert!(duel.pending_triggers().is_empty());

    duel.begin_ending(A).unwrap();
    assert_eq!(duel.finish_ending().unwrap(), B);
    duel.awaken(false).unwrap();
    let hold = |site| BattlefieldScore {
        actor: B,
        site,
        kind: UnitScoringKind::Hold,
    };
    let policy = ScorePolicy {
        threshold: NonZeroU32::new(8).unwrap(),
        battlefield_prevented: false,
        point_gain_prevented: false,
        replace_point_with_draw: None,
    };
    assert!(matches!(
        duel.score(hold(other), policy).unwrap(),
        BattlefieldOutcome::Scored { .. }
    ));
    assert!(duel.pending_triggers().is_empty());
    assert!(matches!(
        duel.score(hold(site), policy).unwrap(),
        BattlefieldOutcome::Scored { .. }
    ));
    assert_eq!(
        duel.score(hold(site), policy).unwrap(),
        BattlefieldOutcome::AlreadyScored
    );
    let [trigger] = duel.pending_triggers() else {
        panic!("only the local Hold can capture Dreamroot")
    };
    assert_eq!(
        (trigger.donor, trigger.origin.source, trigger.chooser),
        (entered.object, entered.object, A)
    );
    assert_eq!(
        trigger.event,
        duel.event_kind("local_battlefield_hold").unwrap()
    );
    assert_eq!(duel.world().locate(dreamroot.entity).unwrap().zone, site);

    duel.begin_trigger_placement().unwrap();
    let effect = duel
        .place_trigger(
            A,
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
        Window::SpellPriority(A)
    );
    assert_eq!(duel.pass(A).unwrap(), Window::SpellPriority(B));
    assert_eq!(duel.pass(B).unwrap(), Window::ReadyToResolve(effect));
    assert_eq!(
        duel.begin_chain_resolution(rule).unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
    assert_eq!(
        duel.advance_effect(32).unwrap(),
        ChainProgress::CleaningUp {
            id: effect,
            entered: None
        }
    );
    assert_eq!(duel.world().locate(dreamroot.entity).unwrap().zone, a_trash);
    assert!(duel.world().resolve_entity(entered.object).is_none());
    assert_eq!(
        duel.finish_chain_cleanup(effect).unwrap(),
        Window::BetweenTurns
    );
    assert!(duel.pending_triggers().is_empty());
}
