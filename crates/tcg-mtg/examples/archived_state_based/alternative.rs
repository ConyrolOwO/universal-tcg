//! Quote and commit the archived Rushwood Legate alternate cost.

use super::{A, B, add, add_zone};
use tcg_core::{
    EntityRef, SeatId, WorldState, ZoneId,
    play::{
        CostBundle, Delivery, PlayError, PlayGrant, PlayPolicy, PlayRequest, ResourcePools, play,
        quote_play,
    },
};
use tcg_ir::{
    ArchivedGamePack, RuleProgram,
    eval::{EvalContext, ExprHost},
    play_spec::{CostOverrideRef, TimingRef, read_play_spec},
};
use tcg_mtg::layers::{LayerView, Layers};

const LEGATE: &str = "mtg:f3623759-bf3a-4846-9ef7-1b732ad4355f";
const FOREST: &str = "mtg:b34bb2dc-c1af-4d77-b0b3-a0fb342a5fc6";
const ISLAND: &str = "mtg:b2c6aa39-2d2a-459c-a555-fb48ba993373";

pub(super) fn free_legate(pack: &ArchivedGamePack) {
    let mut world = WorldState::new(2).unwrap();
    let field = add_zone(&mut world, pack, "battlefield", None);
    let hand = add_zone(&mut world, pack, "hand", Some(A));
    let stack = add_zone(&mut world, pack, "stack", None);
    let forest = add(&mut world, pack, FOREST, A, field);
    let island = add(&mut world, pack, ISLAND, B, field);
    let source = add(&mut world, pack, LEGATE, A, hand);
    let spec = read_play_spec(pack, world.resolve_entity(source).unwrap().definition)
        .unwrap()
        .unwrap();
    assert!(matches!(
        spec.default.as_ref().unwrap().cost_override,
        CostOverrideRef::Base,
    ));
    let [route] = spec.alt_routes.as_slice() else {
        panic!("expected a single printed alternative");
    };
    assert!(matches!(route.cost_override, CostOverrideRef::Free));
    let TimingRef::Named(timing) = route.timing else {
        panic!("expected ordinary creature timing");
    };
    assert_eq!(timing.name, "sorcery");
    let policy = Policy {
        pack,
        layers: Layers::from_pack(pack).unwrap(),
        program: spec.program(),
        condition: route.condition.unwrap().index,
        timing: u16::try_from(timing.id).unwrap(),
    };
    let request = PlayRequest {
        actor: A,
        source,
        grant: PlayGrant {
            origin_kinds: route
                .origin_zones
                .iter()
                .map(|zone| u8::try_from(zone.id).unwrap())
                .collect(),
            timing: policy.timing,
            delivery: Delivery::Queued { zone: stack },
        },
        modes: Vec::new(),
        targets: Vec::new(),
        costs: CostBundle::default(),
    };
    let mut pools = ResourcePools::default();
    for (land, wrong, correct) in [(forest, B, A), (island, A, B)] {
        world.set_controller(land.entity, wrong).unwrap();
        assert_eq!(
            quote_play(&mut world, &mut pools, &policy, &request),
            Err(PlayError::Timing),
        );
        world.set_controller(land.entity, correct).unwrap();
    }
    let quote = quote_play(&mut world, &mut pools, &policy, &request).unwrap();
    assert!(quote.stages.is_empty());
    assert_eq!(world.locate(source.entity).unwrap().zone, hand);
    assert!(world.resolve_entity(source).is_some());
    assert!(world.members(stack).unwrap().is_empty());
    let paid = play(&mut world, &mut pools, &policy, &request).unwrap();
    assert_eq!(paid.receipt, quote);
    assert_eq!(pools, ResourcePools::default());
    assert_eq!(world.members(stack).unwrap(), &[source.entity]);
    assert!(world.resolve_entity(source).is_none());
    assert!(world.resolve_entity(paid.source).is_some());
    println!("Actual Rushwood Legate quoted and reached the stack with zero mana.");
}

struct Policy<'p> {
    pack: &'p ArchivedGamePack,
    layers: Layers<'p>,
    program: RuleProgram<'p>,
    condition: u32,
    timing: u16,
}

impl PlayPolicy for Policy<'_> {
    fn timing_allows(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        timing: u16,
    ) -> bool {
        if actor != A || timing != self.timing || world.seat_count() != 2 {
            return false;
        }
        let view = self.layers.calculate(world, &[], &[], 0).unwrap();
        let host = Duel(view);
        EvalContext {
            pack: self.pack,
            program: self.program,
            host: &host,
            registers: &Default::default(),
            inputs: &Default::default(),
            targets: &Default::default(),
            actor,
            source,
        }
        .bool(self.condition)
        .unwrap()
    }

    fn modes_allow(&self, _: &WorldState, _: SeatId, _: EntityRef, modes: &[u16]) -> bool {
        modes.is_empty()
    }

    fn matches_target(
        &self,
        _: &WorldState,
        _: SeatId,
        _: EntityRef,
        _: u32,
        _: EntityRef,
    ) -> bool {
        false
    }

    fn matches_group(
        &self,
        _: &WorldState,
        _: SeatId,
        _: EntityRef,
        _: u32,
        _: &[EntityRef],
    ) -> bool {
        false
    }
}

struct Duel<'a>(LayerView<'a>);

impl ExprHost for Duel<'_> {
    fn entities(&self) -> Vec<EntityRef> {
        self.0.entities()
    }

    fn entity_zone(&self, entity: EntityRef) -> Option<ZoneId> {
        self.0.entity_zone(entity)
    }

    fn zone_kind(&self, zone: ZoneId) -> Option<u32> {
        self.0.zone_kind(zone)
    }

    fn controller(&self, entity: EntityRef) -> Option<SeatId> {
        self.0.controller(entity)
    }

    fn has_card_type(&self, entity: EntityRef, card_type: u32) -> Option<bool> {
        self.0.has_card_type(entity, card_type)
    }

    fn has_trait(&self, entity: EntityRef, trait_id: u32) -> Option<bool> {
        self.0.has_trait(entity, trait_id)
    }

    fn opponent(&self, actor: SeatId) -> Option<SeatId> {
        match actor {
            A => Some(B),
            B => Some(A),
            _ => None,
        }
    }
}
