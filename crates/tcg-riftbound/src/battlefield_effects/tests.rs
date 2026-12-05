use std::fs;

use tcg_core::{CardDefId, EntityState, Location, WorldState, random::Xoshiro256PlusPlus};
use tcg_ir::{
    RuleProgram,
    play_spec::read_play_spec,
    vm::{HostStep, Origin, Progress, TargetBindings, Vm, VmError, VmHost},
};
use tcg_pack::{
    ArchivedSlotKind, DeckSpec, PackView,
    game_pack::{PackBytes, read_pack, symbol_tag},
};

use super::*;
use crate::{
    board_view::{BoardFacts, BoardModel},
    history::TurnHistory,
    setup::Opening,
    turn::EXHAUSTED,
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const SNAPSHOT: &str = "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f";

fn archive() -> PackBytes {
    let file = std::env::var_os("TCG_RIFTBOUND_BOARD_EFFECTS_PACK")
        .expect("set TCG_RIFTBOUND_BOARD_EFFECTS_PACK to the real V136 candidate");
    let bytes = fs::read(file).unwrap();
    let mut archive = PackBytes::with_capacity(bytes.len());
    archive.extend_from_slice(&bytes);
    archive
}

fn layout(pack: &PackView<'_>) -> (WorldState, Zones) {
    let raw: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../decks/reference/tournament/budapest-ornn.json"
    ))
    .unwrap();
    let deck: DeckSpec = serde_json::from_value(raw["deck"].clone()).unwrap();
    let mut opening = Opening::new(
        pack,
        [&deck, &deck],
        Some(A),
        Xoshiro256PlusPlus::from_seed(17),
    )
    .unwrap();
    for player in [A, B] {
        let id = opening.observe(player).unwrap().request_id.unwrap();
        opening.submit_mulligan(player, id, &[]).unwrap();
    }
    let opened = opening.into_beginning().unwrap();
    let mut world = WorldState::new(2).unwrap();
    for id in 0..opened.world.zone_count() {
        world
            .add_zone(opened.world.zone(ZoneId(id)).unwrap())
            .unwrap();
    }
    (world, opened.zones)
}

fn card(pack: &ArchivedGamePack, slug: &str) -> CardDefId {
    let key = format!("riftbound:{slug}");
    CardDefId(
        pack.cards
            .iter()
            .position(|card| pack.strings[card.card_id.to_native() as usize].as_str() == key)
            .unwrap() as u32,
    )
}

fn put(
    pack: &ArchivedGamePack,
    world: &mut WorldState,
    slug: &str,
    zone: ZoneId,
    owner: SeatId,
    controller: SeatId,
) -> EntityRef {
    let definition = card(pack, slug);
    let slot = world.members(zone).unwrap().len() as u16;
    let id = world
        .add_entity(
            EntityState {
                definition,
                owner,
                controller,
                orientation: EXHAUSTED,
                ..EntityState::default()
            },
            Location { zone, slot },
        )
        .unwrap();
    world.bind_entity(id).unwrap()
}

struct Host<'a, 'p> {
    board: &'a BattlefieldEffects<'p>,
    state: CombatState<'a, 'p>,
    zones: Zones,
    results: Vec<BoardEffectReceipt>,
    draws: Vec<(SeatId, i32)>,
}

impl ExprHost for Host<'_, '_> {
    fn entities(&self) -> Vec<EntityRef> {
        self.state.view().entities()
    }
    fn is_live(&self, entity: EntityRef) -> bool {
        self.state.view().is_live(entity)
    }
    fn same_allocation(&self, candidate: EntityRef, earlier: EntityRef) -> bool {
        self.state.view().same_allocation(candidate, earlier)
    }
    fn entity_zone(&self, entity: EntityRef) -> Option<ZoneId> {
        self.state.view().entity_zone(entity)
    }
    fn zone_kind(&self, zone: ZoneId) -> Option<u32> {
        self.state.view().zone_kind(zone)
    }
    fn has_card_type(&self, entity: EntityRef, kind: u32) -> Option<bool> {
        self.state.view().has_card_type(entity, kind)
    }
    fn derived_stat(&self, entity: EntityRef, stat: u32) -> Option<i32> {
        self.state.view().derived_stat(entity, stat)
    }
    fn controller(&self, entity: EntityRef) -> Option<SeatId> {
        self.state.view().controller(entity)
    }
    fn owner(&self, entity: EntityRef) -> Option<SeatId> {
        self.state.view().owner(entity)
    }
    fn opponent(&self, seat: SeatId) -> Option<SeatId> {
        self.state.view().opponent(seat)
    }
}

impl VmHost for Host<'_, '_> {
    fn emit(&mut self, origin: Origin, intent: VmIntent) -> Result<HostStep<VmOutcome>, VmError> {
        if BattlefieldEffects::handles(&intent) {
            let receipt = self
                .board
                .apply(
                    &mut self.state,
                    origin.actor,
                    &intent,
                    &OrdinaryBattlefieldEffects,
                )
                .unwrap();
            let outcome = receipt.vm_outcome();
            self.results.push(receipt);
            return Ok(HostStep::Complete(outcome));
        }
        if let VmIntent::Draw { player, count } = intent {
            let deck = self.zones.owned(player, SeatZone::Deck).unwrap();
            let hand = self.zones.owned(player, SeatZone::Hand).unwrap();
            for _ in 0..count {
                let id = self.state.world.members(deck).unwrap()[0];
                let source = self.state.world.bind_entity(id).unwrap();
                move_to(self.state.world, source, hand, IncarnationChange::Advance).unwrap();
            }
            self.draws.push((player, count));
            return Ok(HostStep::Complete(VmOutcome {
                status: OutcomeStatus::Applied,
                actual_count: count,
                excess: 0,
                destination: Some(hand),
                lki: None,
            }));
        }
        panic!("unexpected physically tested intent {intent:?}");
    }
}

fn resolve<'p>(
    pack: &'p ArchivedGamePack,
    host: &mut Host<'_, 'p>,
    slug: &str,
    targets: &[EntityRef],
) {
    let definition = card(pack, slug);
    let chain = host.zones.owned(A, SeatZone::Chain).unwrap();
    let source = put(pack, host.state.world, slug, chain, A, A);
    let spec = read_play_spec(pack, definition).unwrap().unwrap();
    assert_eq!(spec.targets.len(), targets.len());
    let announced = spec
        .targets
        .iter()
        .zip(targets)
        .map(|(spec, target)| (spec.bind.index, vec![*target]))
        .collect::<TargetBindings>();
    let span = &pack.cards[definition.0 as usize].slots;
    let slot = (span.start.to_native()..span.start.to_native() + span.len.to_native())
        .find(|&index| {
            let program = RuleProgram::new(pack, index).unwrap();
            matches!(program.slot().kind, ArchivedSlotKind::Effect)
                && program
                    .root()
                    .is_some_and(|root| root.tag.to_native() == symbol_tag("resolve"))
        })
        .unwrap();
    let mut vm = Vm::new(
        pack,
        definition,
        slot,
        Origin {
            actor: A,
            source,
            chain_item: Some(1),
        },
        announced,
        Vec::new(),
    )
    .unwrap();
    assert!(matches!(
        vm.advance(host, 100).unwrap(),
        Progress::Complete(_)
    ));
}

// Frozen V136 release 6fe85e10…: Gust fact digest 98d18e4b…,
// Hidden Blade 150e9178…, Hextech Ray b4318e89… . Clash uses the
// oracle's paired-target 4/6 Might exchange, including the surviving mark.
#[test]
#[ignore = "requires the real V136 candidate at TCG_RIFTBOUND_BOARD_EFFECTS_PACK"]
fn actual_archive_vm_returns_kills_and_marks_before_cleanup() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    assert_eq!(pack.header.snapshot_id, SNAPSHOT);
    let model = BoardModel::from_archive(pack.body).unwrap();
    let history = TurnHistory::from_pack(pack.body, 2).unwrap();
    for slug in ["gust", "hidden-blade", "hextech-ray", "clash-of-giants"] {
        let (mut world, zones) = layout(&pack);
        let board = BattlefieldEffects::from_archive(pack.body, zones).unwrap();
        let site = zones.fields[0];
        let mut facts = BoardFacts::default();
        let mut targets = Vec::new();
        if slug == "clash-of-giants" {
            targets.push(put(pack.body, &mut world, "navori-scout", site, A, A));
            targets.push(put(pack.body, &mut world, "harnessed-dragon", site, A, A));
        } else {
            targets.push(put(
                pack.body,
                &mut world,
                "laurent-bladekeeper",
                site,
                A,
                B,
            ));
        }
        for _ in 0..2 {
            put(
                pack.body,
                &mut world,
                "veteran-poro",
                zones.owned(B, SeatZone::Deck).unwrap(),
                B,
                B,
            );
        }
        let mut host = Host {
            board: &board,
            state: CombatState {
                world: &mut world,
                facts: &mut facts,
                model: &model,
                history: &history,
                pools: None,
            },
            zones,
            results: Vec::new(),
            draws: Vec::new(),
        };
        resolve(pack.body, &mut host, slug, &targets);
        assert_eq!(host.results.len(), 1, "{slug}");
        let result = &host.results[0];
        let target = targets[0];
        match slug {
            "clash-of-giants" => {
                assert!(result.departures.is_empty());
                assert_eq!(
                    result
                        .marks
                        .iter()
                        .map(|hit| (
                            hit.draft.source.unwrap(),
                            hit.draft.target.lki.entity,
                            hit.placed
                        ))
                        .collect::<Vec<_>>(),
                    vec![(target, targets[1], 4), (targets[1], target, 6)]
                );
                assert!(
                    result.marks.iter().all(
                        |hit| hit.draft.target.marked == 0 && hit.draft.source_before.is_some()
                    )
                );
                assert!(host.state.world.resolve_entity(target).is_some());
                let kills = board
                    .settle_lethal(&mut host.state, A, &OrdinaryBattlefieldEffects)
                    .unwrap();
                assert_eq!(kills.departures.len(), 1);
                assert_eq!(kills.departures[0].draft.before.lki.entity, target);
                assert_eq!(kills.departures[0].draft.before.marked, 6);
                assert_eq!(
                    host.state
                        .view()
                        .counter(targets[1], board.board.damage_counter()),
                    Some(4)
                );
            }
            "hextech-ray" => {
                assert_eq!(result.marks[0].placed, 3);
                assert_eq!(result.marks[0].draft.actor, A);
                assert!(host.state.world.resolve_entity(target).is_some());
                let kills = board
                    .settle_lethal(&mut host.state, A, &OrdinaryBattlefieldEffects)
                    .unwrap();
                let victim = kills.departures[0];
                assert_eq!(
                    (victim.draft.before.marked, victim.draft.destination),
                    (3, zones.owned(A, SeatZone::Trash).unwrap())
                );
            }
            "hidden-blade" => {
                assert_eq!(
                    result.departures[0].draft.destination,
                    zones.owned(A, SeatZone::Trash).unwrap()
                );
                assert_eq!(result.vm_outcome().lki.unwrap().controller, B);
                assert_eq!(host.draws, [(B, 2)]);
                assert_eq!(result.death_events().next().unwrap().lki[0].entity, target);
            }
            "gust" => {
                let departure = &result.departures[0];
                assert_eq!(
                    departure.draft.destination,
                    zones.owned(A, SeatZone::Hand).unwrap()
                );
                assert_eq!(departure.draft.before.controller(), B);
                assert_eq!(result.death_events().count(), 0);
                assert!(host.state.world.resolve_entity(target).is_none());
                let current = host
                    .state
                    .world
                    .resolve_entity(departure.arrived.unwrap())
                    .unwrap();
                assert_eq!((current.controller, current.orientation), (A, READY));
            }
            _ => unreachable!(),
        }
    }
}

struct DeferExit;
impl BattlefieldPolicy for DeferExit {
    fn departures(&self, _: &BoardView<'_, '_>, _: &[DepartureDraft]) -> Option<Vec<bool>> {
        None
    }
}

struct DeferDamage;

impl BattlefieldPolicy for DeferDamage {
    fn damage(&self, _: &BoardView<'_, '_>, batch: &[DamageDraft]) -> Option<Vec<u32>> {
        assert_eq!(batch.len(), 2);
        assert!(batch.iter().all(|hit| hit.target.marked == 4));
        None
    }
}

#[test]
#[ignore = "requires the real V136 candidate at TCG_RIFTBOUND_BOARD_EFFECTS_PACK"]
fn departure_preview_replacement_rollback_token_and_global_lethal_order() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let (mut world, zones) = layout(&pack);
    let board = BattlefieldEffects::from_archive(pack.body, zones).unwrap();
    let mut facts = BoardFacts::default();
    let model = BoardModel::from_archive(pack.body).unwrap();
    let history = TurnHistory::from_pack(pack.body, 2).unwrap();
    let a = zones.owned(A, SeatZone::Base).unwrap();
    let b = zones.owned(B, SeatZone::Base).unwrap();
    let first = zones.fields[0];
    let second = zones.fields[1];
    let added = [(first, B), (b, B), (a, A), (second, A)].map(|(zone, seat)| {
        put(
            pack.body,
            &mut world,
            "laurent-bladekeeper",
            zone,
            seat,
            seat,
        )
    });
    let token = put(pack.body, &mut world, "gold", first, A, A);
    for unit in added {
        facts.set_counter(unit, board.board.damage_counter(), 4);
    }
    let before = facts.clone();
    let mut state = CombatState {
        world: &mut world,
        facts: &mut facts,
        model: &model,
        history: &history,
        pools: None,
    };
    let damage = VmIntent::DealAllocatedDamage {
        allocation: vec![(added[0], 1), (added[2], 3)],
        source: None,
    };
    assert!(matches!(
        board.apply(&mut state, A, &damage, &DeferDamage),
        Err(BattlefieldEffectError::NeedsHost(BattlefieldStage::Damage))
    ));
    assert_eq!(*state.facts, before);
    let overflow = VmIntent::DealAllocatedDamage {
        allocation: vec![(added[0], 1), (added[2], i32::MAX)],
        source: None,
    };
    assert!(
        matches!(board.apply(&mut state, A, &overflow, &OrdinaryBattlefieldEffects), Err(BattlefieldEffectError::Board(CombatApplyError::InvalidDamage(unit))) if unit == added[2])
    );
    assert_eq!(*state.facts, before);
    assert!(matches!(
        board.settle_lethal(&mut state, A, &DeferExit),
        Err(BattlefieldEffectError::NeedsHost(
            BattlefieldStage::Departure
        ))
    ));
    assert_eq!(*state.facts, before);
    assert!(
        added
            .iter()
            .all(|&unit| state.world.resolve_entity(unit).is_some())
    );
    let outcome = board
        .settle_lethal(&mut state, A, &OrdinaryBattlefieldEffects)
        .unwrap();
    // Frozen oracle global order: A.base, B.base, battlefield.1, battlefield.2.
    assert_eq!(
        outcome
            .departures
            .iter()
            .map(|exit| exit.draft.before.lki.entity)
            .collect::<Vec<_>>(),
        vec![added[2], added[1], added[0], added[3]]
    );
    let destroy = VmIntent::Destroy {
        cards: vec![token, added[3], token],
    };
    let preview = board
        .preview(&mut state, A, &destroy, &OrdinaryBattlefieldEffects)
        .unwrap();
    assert!(state.world.resolve_entity(token).is_some());
    let committed = board
        .apply(&mut state, A, &destroy, &OrdinaryBattlefieldEffects)
        .unwrap();
    assert_eq!(preview, committed);
    assert_eq!(committed.departures.len(), 1);
    assert_eq!(committed.departures[0].draft.kind, PermanentKind::Gear);
    assert!(committed.departures[0].arrived.is_none());
    assert!(state.world.entity(token.entity).is_none());
}
