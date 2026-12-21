use std::fs;

use tcg_core::{CardDefId, EntityState, Location, WorldState, random::Xoshiro256PlusPlus};
use tcg_ir::{
    RuleProgram,
    play_spec::read_play_spec,
    replacement_spec::TurnReplacement,
    vm::{
        ChoiceAnswer, ChoiceKind, ChoiceRequest, HostStep, Origin, Progress, ResumePayload,
        TargetBindings, Vm, VmError, VmHost,
    },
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
        "../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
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
    death: Option<DeathHost>,
}

#[derive(Default)]
struct DeathHost {
    registrations: Vec<TurnReplacement>,
    pending: Option<PendingDeaths>,
    receipts: Vec<DeathReceipt>,
}

impl DeathHost {
    const TURN: u64 = 7;

    fn turn(&self) -> DeathTurn<'_> {
        DeathTurn {
            active: A,
            turn: Self::TURN,
            registrations: &self.registrations,
            hourglass_order: &[],
        }
    }

    fn finish(&mut self, progress: DeathProgress) -> HostStep<VmOutcome> {
        match progress {
            DeathProgress::Applied(receipt) => {
                self.pending = None;
                self.registrations
                    .retain(|entry| !receipt.consumed_registrations.contains(entry));
                let outcome = receipt.vm_outcome();
                self.receipts.push(receipt);
                HostStep::Complete(outcome)
            }
            DeathProgress::Awaiting(pending) => {
                let player = pending.chooser();
                let count = pending.options_for(player).len() as u32;
                self.pending = Some(pending);
                HostStep::NeedChoice {
                    request: ChoiceRequest {
                        player,
                        kind: ChoiceKind::Modes {
                            candidates: (0..count).collect(),
                        },
                    },
                    payload: ResumePayload([0; 64]),
                }
            }
        }
    }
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
        if let Some(death) = self.death.as_mut() {
            if let VmIntent::RegisterTurnReplacement(registration) = intent {
                death
                    .registrations
                    .push(registration.bind(origin, DeathHost::TURN));
                return Ok(HostStep::Complete(VmOutcome {
                    status: OutcomeStatus::Applied,
                    actual_count: 1,
                    excess: 0,
                    destination: None,
                    lki: None,
                }));
            }
            if let VmIntent::Destroy { cards } = &intent {
                let progress = self
                    .board
                    .begin_deaths(
                        &mut self.state,
                        DeathBatch::Destroy {
                            actor: origin.actor,
                            source: Some(origin.source),
                            cards,
                        },
                        death.turn(),
                        &OrdinaryBattlefieldEffects,
                    )
                    .unwrap();
                return Ok(death.finish(progress));
            }
        }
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

    fn resume_intent(
        &mut self,
        _: Origin,
        _: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> Result<HostStep<VmOutcome>, VmError> {
        let ChoiceAnswer::Mode(index) = *answer else {
            return Err(VmError::InvalidChoice);
        };
        let death = self.death.as_mut().unwrap();
        let pending = death.pending.as_ref().unwrap();
        let seat = pending.chooser();
        let choice = pending.options_for(seat)[index as usize];
        let progress = self
            .board
            .resume_deaths(
                &mut self.state,
                death.turn(),
                &OrdinaryBattlefieldEffects,
                pending,
                seat,
                choice,
            )
            .unwrap();
        Ok(death.finish(progress))
    }
}

fn spell_vm<'p>(
    pack: &'p ArchivedGamePack,
    host: &mut Host<'_, 'p>,
    slug: &str,
    targets: &[EntityRef],
) -> Vm<'p> {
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
    Vm::new(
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
    .unwrap()
}

fn resolve<'p>(
    pack: &'p ArchivedGamePack,
    host: &mut Host<'_, 'p>,
    slug: &str,
    targets: &[EntityRef],
) {
    let mut vm = spell_vm(pack, host, slug, targets);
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
            death: None,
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

#[test]
#[ignore = "requires the real V136 candidate at TCG_RIFTBOUND_BOARD_EFFECTS_PACK"]
fn actual_hidden_blade_links_draw_to_the_killed_or_hourglass_saved_controller() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    assert_eq!(pack.header.snapshot_id, SNAPSHOT);
    let model = BoardModel::from_archive(pack.body).unwrap();
    let history = TurnHistory::from_pack(pack.body, 2).unwrap();
    for (hourglass, smite, chosen) in [
        (false, false, None),
        (true, false, Some(ReplacementKind::Hourglass)),
        (true, true, Some(ReplacementKind::Hourglass)),
        (true, true, Some(ReplacementKind::Banish)),
    ] {
        let (mut world, zones) = layout(&pack);
        let board = BattlefieldEffects::from_archive(pack.body, zones).unwrap();
        let field = zones.fields[0];
        let a_base = zones.owned(A, SeatZone::Base).unwrap();
        let b_base = zones.owned(B, SeatZone::Base).unwrap();
        let a_trash = zones.owned(A, SeatZone::Trash).unwrap();
        let target = put(pack.body, &mut world, "ruined-rex", field, A, B);
        world.set_orientation(target.entity, READY).unwrap();
        let ineligible = [
            put(
                pack.body,
                &mut world,
                "zhonya-s-hourglass",
                zones.concealed[0],
                B,
                B,
            ),
            put(pack.body, &mut world, "zhonya-s-hourglass", a_base, A, A),
        ];
        let gear =
            hourglass.then(|| put(pack.body, &mut world, "zhonya-s-hourglass", b_base, A, B));
        let deck = zones.owned(B, SeatZone::Deck).unwrap();
        for _ in 0..2 {
            put(pack.body, &mut world, "veteran-poro", deck, B, B);
        }
        let mut facts = BoardFacts::default();
        facts.set_counter(target, board.board.damage_counter(), 2);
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
            death: Some(DeathHost::default()),
        };
        if smite {
            host.state
                .facts
                .set_counter(target, board.board.damage_counter(), 0);
            resolve(pack.body, &mut host, "smite", &[target]);
            assert_eq!(host.results[0].marks[0].placed, 3);
            let death = host.death.as_ref().unwrap();
            let [entry] = death.registrations.as_slice() else {
                panic!("signed Smite did not register")
            };
            let source = entry.origin.source;
            move_to(
                host.state.world,
                source,
                a_trash,
                IncarnationChange::Advance,
            )
            .unwrap();
            assert!(!host.state.view().is_live(source));
        }

        let mut vm = spell_vm(pack.body, &mut host, "hidden-blade", &[target]);
        let progress = vm.advance(&mut host, 100).unwrap();
        if smite {
            let Progress::NeedChoice(ballot) = progress else {
                panic!("{progress:?}")
            };
            let pending = host.death.as_ref().unwrap().pending.as_ref().unwrap();
            assert_eq!(pending.chooser(), B);
            assert!(pending.options_for(A).is_empty());
            assert_eq!(
                pending
                    .options_for(B)
                    .iter()
                    .map(|choice| choice.kind)
                    .collect::<Vec<_>>(),
                [ReplacementKind::Banish, ReplacementKind::Hourglass],
            );
            assert_eq!(host.state.view().entity_zone(target), Some(field));
            assert_eq!(host.state.view().entity_zone(gear.unwrap()), Some(b_base));
            assert!(host.draws.is_empty());
            let index = pending
                .options_for(B)
                .iter()
                .position(|option| Some(option.kind) == chosen)
                .unwrap();
            let answer = ChoiceAnswer::Mode(index as u32);
            assert!(matches!(
                vm.resume(&mut host, ballot.ticket, A, &answer),
                Err(VmError::InvalidChoice)
            ));
            vm.resume(&mut host, ballot.ticket, B, &answer).unwrap();
            assert!(matches!(
                vm.advance(&mut host, 100).unwrap(),
                Progress::Complete(_)
            ));
        } else {
            assert!(matches!(progress, Progress::Complete(_)));
        }

        let death = host.death.as_ref().unwrap();
        let [receipt] = death.receipts.as_slice() else {
            panic!("expected one destroy receipt")
        };
        assert!(
            ineligible
                .iter()
                .all(|&card| host.state.view().is_live(card))
        );
        match chosen {
            None => {
                let lki = receipt.vm_outcome().lki.unwrap();
                assert_eq!((lki.owner, lki.controller, lki.zone), (A, B, field));
                assert_eq!(receipt.vm_outcome().actual_count, 1);
                assert_eq!(receipt.original.departures[0].draft.destination, a_trash);
                assert!(receipt.replacements.is_empty());
            }
            Some(ReplacementKind::Hourglass | ReplacementKind::AttachedRecall) => {
                assert_eq!(
                    (
                        receipt.vm_outcome().status,
                        receipt.vm_outcome().actual_count
                    ),
                    (OutcomeStatus::Replaced, 0),
                );
                assert!(receipt.original.departures.is_empty());
                let [replacement] = receipt.replacements.as_slice() else {
                    panic!("expected one save")
                };
                assert_eq!(
                    (replacement.choice.target, replacement.arrived),
                    (target, Some(target))
                );
                assert_eq!(
                    (
                        replacement.before.lki.state.owner,
                        replacement.before.controller()
                    ),
                    (A, B)
                );
                assert_eq!(
                    (replacement.before.marked, replacement.exhausted),
                    (if smite { 3 } else { 2 }, true)
                );
                assert_eq!(host.state.view().entity_zone(target), Some(b_base));
                assert_eq!(
                    host.state
                        .view()
                        .counter(target, board.board.damage_counter()),
                    Some(0)
                );
                assert_eq!(
                    host.state.world.resolve_entity(target).unwrap().orientation,
                    EXHAUSTED
                );
                let consumed = replacement.gear_death.unwrap();
                assert_eq!(consumed.draft.before.lki.entity, gear.unwrap());
                assert_eq!(
                    (
                        consumed.draft.before.controller(),
                        consumed.draft.destination
                    ),
                    (B, a_trash)
                );
                assert_eq!(
                    host.state
                        .world
                        .resolve_entity(consumed.arrived.unwrap())
                        .unwrap()
                        .controller,
                    A
                );
                assert_eq!(death.registrations.len(), usize::from(smite));
            }
            Some(ReplacementKind::Banish) => {
                assert_eq!(receipt.vm_outcome().actual_count, 0);
                assert!(receipt.original.departures.is_empty());
                let [replacement] = receipt.replacements.as_slice() else {
                    panic!("expected a banish")
                };
                let banish = zones.owned(A, SeatZone::Banish).unwrap();
                assert_eq!(replacement.destination, banish);
                assert!(!host.state.view().is_live(target));
                assert_eq!(
                    host.state.view().entity_zone(replacement.arrived.unwrap()),
                    Some(banish)
                );
                assert_eq!(host.state.view().entity_zone(gear.unwrap()), Some(b_base));
                assert_eq!(receipt.consumed_registrations.len(), 1);
                assert!(death.registrations.is_empty());
            }
            Some(_) => panic!("fixture has no elective legend replacement"),
        }
        let used_banish = chosen == Some(ReplacementKind::Banish);
        assert_eq!(
            host.state.world.members(deck).unwrap().len(),
            if used_banish { 2 } else { 0 }
        );
        if used_banish {
            assert!(host.draws.is_empty());
        } else {
            assert_eq!(host.draws, [(B, 2)]);
        }
    }
}

#[test]
#[ignore = "requires the real V136 candidate at TCG_RIFTBOUND_BOARD_EFFECTS_PACK"]
fn actual_hourglass_reserves_one_simultaneous_casualty_and_rolls_back_stale_answers() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let model = BoardModel::from_archive(pack.body).unwrap();
    let history = TurnHistory::from_pack(pack.body, 2).unwrap();
    let (mut world, zones) = layout(&pack);
    let board = BattlefieldEffects::from_archive(pack.body, zones).unwrap();
    let a_base = zones.owned(A, SeatZone::Base).unwrap();
    let b_base = zones.owned(B, SeatZone::Base).unwrap();
    let b_trash = zones.owned(B, SeatZone::Trash).unwrap();
    let own = put(pack.body, &mut world, "veteran-poro", a_base, A, A);
    let first = put(pack.body, &mut world, "veteran-poro", b_base, B, B);
    let second = put(pack.body, &mut world, "veteran-poro", b_base, B, B);
    let gear = put(pack.body, &mut world, "zhonya-s-hourglass", b_base, B, B);
    let mut facts = BoardFacts::default();
    let damage = board.board.damage_counter();
    for unit in [own, first, second] {
        facts.set_counter(unit, damage, 6);
    }
    let before = facts.clone();
    let mut state = CombatState {
        world: &mut world,
        facts: &mut facts,
        model: &model,
        history: &history,
        pools: None,
    };
    let turn = DeathHost::default();
    let turn = turn.turn();
    let DeathProgress::Awaiting(pending) = board
        .begin_deaths(
            &mut state,
            DeathBatch::Cleanup { actor: A },
            turn,
            &OrdinaryBattlefieldEffects,
        )
        .unwrap()
    else {
        panic!("one gear protecting two casualties requires a choice")
    };
    assert_eq!(pending.chooser(), B);
    let options = pending.options_for(B);
    assert_eq!(
        options
            .iter()
            .map(|choice| (choice.target, choice.source))
            .collect::<Vec<_>>(),
        [(first, gear), (second, gear)],
    );
    assert!(pending.options_for(A).is_empty());
    let choice = options[1];
    assert!(matches!(
        board.resume_deaths(
            &mut state,
            turn,
            &OrdinaryBattlefieldEffects,
            &pending,
            A,
            choice
        ),
        Err(BattlefieldEffectError::InvalidDeathChoice)
    ));
    state.facts.set_counter(first, damage, 5);
    assert!(matches!(
        board.resume_deaths(
            &mut state,
            turn,
            &OrdinaryBattlefieldEffects,
            &pending,
            B,
            choice
        ),
        Err(BattlefieldEffectError::StaleDeathChoice)
    ));
    state.facts.set_counter(first, damage, 6);
    assert!(matches!(
        board.resume_deaths(&mut state, turn, &DeferExit, &pending, B, choice),
        Err(BattlefieldEffectError::NeedsHost(
            BattlefieldStage::Departure
        ))
    ));
    assert_eq!(*state.facts, before);
    assert_eq!(state.view().entity_zone(gear), Some(b_base));
    let DeathProgress::Applied(receipt) = board
        .resume_deaths(
            &mut state,
            turn,
            &OrdinaryBattlefieldEffects,
            &pending,
            B,
            choice,
        )
        .unwrap()
    else {
        panic!("one consumed source cannot protect a second casualty")
    };
    let [replacement] = receipt.replacements.as_slice() else {
        panic!("one replacement required")
    };
    assert_eq!(
        (
            replacement.arrived,
            replacement.destination,
            replacement.exhausted
        ),
        (Some(second), b_base, false)
    );
    assert_eq!(replacement.gear_death.unwrap().draft.destination, b_trash);
    assert_eq!(
        receipt
            .original
            .departures
            .iter()
            .map(|exit| exit.draft.before.lki.entity)
            .collect::<Vec<_>>(),
        [own, first],
    );
    assert_eq!(receipt.vm_outcome().actual_count, 2);
    assert_eq!(state.view().counter(second, damage), Some(0));
    assert!(matches!(
        board.resume_deaths(
            &mut state,
            turn,
            &OrdinaryBattlefieldEffects,
            &pending,
            B,
            choice
        ),
        Err(BattlefieldEffectError::StaleDeathChoice)
    ));
}

#[test]
#[ignore = "requires the real V136 candidate at TCG_RIFTBOUND_BOARD_EFFECTS_PACK"]
fn actual_replacement_execution_uses_sources_turn_order_after_the_controller_choice() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let model = BoardModel::from_archive(pack.body).unwrap();
    let history = TurnHistory::from_pack(pack.body, 2).unwrap();
    let (mut world, zones) = layout(&pack);
    let board = BattlefieldEffects::from_archive(pack.body, zones).unwrap();
    let field = zones.fields[0];
    let base = zones.owned(B, SeatZone::Base).unwrap();
    let marked = put(pack.body, &mut world, "navori-scout", field, A, B);
    let friendly = put(pack.body, &mut world, "veteran-poro", field, B, B);
    let gear = put(pack.body, &mut world, "zhonya-s-hourglass", base, B, B);
    let mut facts = BoardFacts::default();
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
        death: Some(DeathHost::default()),
    };
    resolve(pack.body, &mut host, "smite", &[marked]);
    let damage = board.board.damage_counter();
    for casualty in [marked, friendly] {
        host.state.facts.set_counter(casualty, damage, 6);
    }
    let turn = host.death.as_ref().unwrap().turn();
    let DeathProgress::Awaiting(pending) = board
        .begin_deaths(
            &mut host.state,
            DeathBatch::Cleanup { actor: A },
            turn,
            &OrdinaryBattlefieldEffects,
        )
        .unwrap()
    else {
        panic!("the nonactive controller must choose the replacement pair")
    };
    let options = pending.options_for(B);
    assert_eq!(
        options
            .iter()
            .map(|choice| (choice.target, choice.kind))
            .collect::<Vec<_>>(),
        [
            (marked, ReplacementKind::Banish),
            (marked, ReplacementKind::Hourglass),
            (friendly, ReplacementKind::Hourglass),
        ]
    );
    let DeathProgress::Applied(receipt) = board
        .resume_deaths(
            &mut host.state,
            turn,
            &OrdinaryBattlefieldEffects,
            &pending,
            B,
            options[2],
        )
        .unwrap()
    else {
        panic!("the sole remaining Smite is automatic")
    };
    let [banished, recalled] = receipt.replacements.as_slice() else {
        panic!("expected two replacements")
    };
    assert_eq!(
        (banished.choice.kind, banished.choice.target),
        (ReplacementKind::Banish, marked)
    );
    assert_eq!(
        (recalled.choice.kind, recalled.choice.target),
        (ReplacementKind::Hourglass, friendly)
    );
    assert_eq!(banished.before.lki.location.slot, 0);
    assert_eq!(recalled.before.lki.location.slot, 1);
    assert_eq!(recalled.gear_death.unwrap().draft.before.lki.entity, gear);
    assert_eq!(host.state.view().entity_zone(friendly), Some(base));
    assert_eq!(receipt.original.departures.len(), 0);
}
