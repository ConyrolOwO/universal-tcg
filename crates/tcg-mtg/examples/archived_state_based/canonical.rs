//! Exercise the canonical layered Aura in the presence of Humility.

use super::{A, B, BALOTH, DISENCHANT, PLEDGE, add, add_zone, effects};
use tcg_core::{EntityRef, WorldState};
use tcg_ir::ArchivedGamePack;
use tcg_mtg::{
    layers::Layers,
    state_based::{BattleState, Resolution},
};
use tcg_pack::game_pack::ArchivedSlotKind;

const HUMILITY: &str = "mtg:ed7bdb3e-5c51-4547-9266-76a791e0b2b0";
const WARDEN: &str = "mtg:f3fad295-1af2-4ecc-8546-b121ad6be27b";

pub(super) fn humility_and_pledge(pack: &ArchivedGamePack) {
    let mut world = WorldState::new(2).unwrap();
    let field = add_zone(&mut world, pack, "battlefield", None);
    let _ = add_zone(&mut world, pack, "stack", None);
    let _ = add_zone(&mut world, pack, "graveyard", Some(A));
    let b_grave = add_zone(&mut world, pack, "graveyard", Some(B));
    let a_hand = add_zone(&mut world, pack, "hand", Some(A));
    let b_hand = add_zone(&mut world, pack, "hand", Some(B));
    let baloth = add(&mut world, pack, BALOTH, A, field);
    let warden = add(&mut world, pack, WARDEN, A, field);
    let humility = add(&mut world, pack, HUMILITY, B, field);
    let pledge = add(&mut world, pack, PLEDGE, A, a_hand);
    let disenchant = add(&mut world, pack, DISENCHANT, B, b_hand);

    let warden_slots = slots(pack, &world, warden, ArchivedSlotKind::Effect);
    assert_eq!(warden_slots.len(), 1);
    let warden_slot = warden_slots[0];
    let humility_slots = slots(pack, &world, humility, ArchivedSlotKind::StaticAbility);
    assert_eq!(humility_slots.len(), 2);
    let layers = Layers::from_pack(pack).unwrap();
    let continuous = [layers
        .static_effect(
            humility,
            world.resolve_entity(humility).unwrap().definition,
            0,
            &humility_slots,
        )
        .unwrap()];
    let effects = effects(&continuous);
    let mut battle = BattleState::new(pack, world).unwrap();
    let initial = battle.view(effects).unwrap();
    assert_eq!(
        initial.object(baloth).map(|c| (c.power, c.toughness)),
        Some((Some(1), Some(1))),
    );
    assert_eq!(
        initial.object(warden).map(|c| (c.power, c.toughness)),
        Some((Some(1), Some(1))),
    );
    assert!(!initial.object(warden).unwrap().has_ability(warden_slot));

    let aura = battle.put_on_stack(A, pledge, baloth, effects).unwrap();
    let Resolution::AuraEntered { aura, attached_to } = battle.resolve(aura, 1, effects).unwrap()
    else {
        panic!("Knight's Pledge should enter attached");
    };
    assert_eq!(attached_to, baloth);
    assert_eq!(battle.attachment(aura.current), Some(baloth));
    let attached = battle.view(effects).unwrap();
    assert_eq!(
        attached.object(baloth).map(|c| (c.power, c.toughness)),
        Some((Some(3), Some(3))),
    );
    assert!(!attached.object(warden).unwrap().has_ability(warden_slot));
    assert!(
        battle
            .check_state_based_actions(effects)
            .unwrap()
            .is_empty()
    );

    let removal = battle
        .put_on_stack(B, disenchant, humility, effects)
        .unwrap();
    let Resolution::Destroyed { destroyed, .. } = battle.resolve(removal, 2, effects).unwrap()
    else {
        panic!("Disenchant should remove Humility");
    };
    assert_eq!(destroyed.to, b_grave);
    let final_view = battle.view(effects).unwrap();
    assert_eq!(
        final_view.object(baloth).map(|c| (c.power, c.toughness)),
        Some((Some(6), Some(6))),
    );
    assert!(final_view.object(warden).unwrap().has_ability(warden_slot));
    println!(
        "Actual Humility set Baloth to 1/1 and removed Soul Warden's ability. Knight's Pledge made Baloth 3/3; after Humility left, Baloth became 6/6 and Warden's ability returned."
    );
}

fn slots(
    pack: &ArchivedGamePack,
    world: &WorldState,
    object: EntityRef,
    kind: ArchivedSlotKind,
) -> Vec<u32> {
    let definition = world.resolve_entity(object).unwrap().definition;
    let span = &pack.cards[definition.0 as usize].slots;
    let start = span.start.to_native();
    (start..start + span.len.to_native())
        .filter(|&slot| {
            std::mem::discriminant(&pack.bytecode.slots[slot as usize].kind)
                == std::mem::discriminant(&kind)
        })
        .collect()
}
