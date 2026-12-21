use std::{fs, num::NonZeroU16};

use tcg_core::{
    CardDefId, EntityState, IncarnationChange, SeatMask,
    events::{Event, EventKind, IntentKind, TimingFlag},
    play::{FizzlePolicy, ResourcePools},
    random::Xoshiro256PlusPlus,
};
use tcg_ir::{
    play_spec::completed_play::CompletedPlay,
    vm::{HostStep, Origin, OutcomeStatus, Progress, VmError, VmHost, VmIntent, VmOutcome},
};
use tcg_pack::{
    ArchivedGamePack, DeckSpec, PackView,
    game_pack::{PackBytes, read_pack},
};

use crate::{
    battlefield_effects::{BattlefieldEffects, OrdinaryBattlefieldEffects},
    board_view::{BoardFacts, BoardModel, BoardServices, BoardView},
    combat_apply::CombatState,
    deployment::{
        AnnouncedDeployment, DeploymentChoice, DeploymentContext, DeploymentState, Deployments,
    },
    hidden::{
        HiddenCards, HiddenSite, HiddenUnitChoice, HiddenUnitWindow, HideChoice, HideContext,
        HideWindow,
    },
    history::TurnHistory,
    movement::BattlefieldControl,
    pack_symbol,
    priority::{ChainId, Priority, Window},
    resources::{RuneDomain, RuneRules},
    setup::{Opening, READY, SeatZone},
    triggers::{Committed, Completed, PreparedTrigger, TriggerSubject},
    turn::EXHAUSTED,
};

use super::{deflect::*, return_choice::*, *};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const CARD: &str = "bedeviling-stranger";

fn archive() -> PackBytes {
    let data = fs::read(std::env::var_os("TCG_RIFTBOUND_ZONE_TRIGGER_PACK").unwrap()).unwrap();
    let mut bytes = PackBytes::with_capacity(data.len());
    bytes.extend_from_slice(&data);
    bytes
}

struct Fixture<'p> {
    world: WorldState,
    zones: Zones,
    fields: [SelectedBattlefield; 2],
    model: BoardModel<'p>,
    history: TurnHistory,
    facts: BoardFacts,
}

struct EntryBoard<'a, 'p> {
    model: &'a BoardModel<'p>,
    services: BoardServices<'a>,
}

impl DeploymentState for EntryBoard<'_, '_> {
    fn expressions<'s>(&'s self, world: &'s WorldState) -> impl ExprHost + 's {
        self.model.view(world, self.services)
    }

    fn battlefield_controller(&self, _: &WorldState, _: ZoneId) -> Option<SeatId> {
        None
    }
}

impl<'p> Fixture<'p> {
    fn new(pack: &PackView<'p>) -> Self {
        assert_eq!(
            pack.header.snapshot_id,
            "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f"
        );
        let raw: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../../tcg_database/games/riftbound/decks/tournament/manila-05.json"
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
        for seat in [A, B] {
            let request = opening.observe(seat).unwrap().request_id.unwrap();
            opening.submit_mulligan(seat, request, &[]).unwrap();
        }
        opening.finish_empty_beginning().unwrap();
        let entry = opening.into_first_main().unwrap();
        let mut facts = BoardFacts::default();
        let relation = pack_symbol(pack.body, "relation", "site").unwrap();
        for field in entry.battlefields {
            facts.set_associated_zone(field.card, relation, Some(field.site));
        }
        Self {
            world: entry.world,
            zones: entry.zones,
            fields: entry.battlefields,
            model: BoardModel::from_archive(pack.body).unwrap(),
            history: TurnHistory::from_pack(pack.body, 2).unwrap(),
            facts,
        }
    }

    fn view(&self) -> BoardView<'_, 'p> {
        self.model.view(
            &self.world,
            BoardServices {
                history: &self.history,
                facts: &self.facts,
                resources: None,
            },
        )
    }

    fn put(
        &mut self,
        pack: &ArchivedGamePack,
        card: &str,
        owner: SeatId,
        controller: SeatId,
        zone: ZoneId,
        orientation: u8,
    ) -> EntityRef {
        let key = format!("riftbound:{card}");
        let definition = CardDefId(
            pack.cards
                .iter()
                .position(|card| pack.strings[card.card_id.to_native() as usize].as_str() == key)
                .unwrap() as u32,
        );
        let object = self
            .world
            .add_entity(
                EntityState {
                    definition,
                    owner,
                    controller,
                    orientation,
                    keywords: self.model.printed_keywords(definition).unwrap(),
                    ..Default::default()
                },
                Location {
                    zone,
                    slot: self.world.members(zone).unwrap().len() as u16,
                },
            )
            .unwrap();
        self.world.bind_entity(object).unwrap()
    }

    fn relocate(
        &mut self,
        entity: EntityRef,
        to: ZoneId,
        identity: IncarnationChange,
    ) -> EntityRef {
        self.world
            .move_entity(
                entity.entity,
                Location {
                    zone: to,
                    slot: self.world.members(to).unwrap().len() as u16,
                },
                identity,
            )
            .unwrap();
        self.world.bind_entity(entity.entity).unwrap()
    }

    fn enter(
        &mut self,
        pack: &PackView<'p>,
        original_hide: Option<ZoneId>,
        entered_at: ZoneId,
    ) -> (EntityRef, Vec<CapturedTrigger>) {
        let hand = self.zones.owned(A, SeatZone::Hand).unwrap();
        let rune_row = self.zones.owned(A, SeatZone::Runes).unwrap();
        let source = self.put(pack.body, CARD, A, A, hand, READY);
        for orientation in [READY, READY, EXHAUSTED] {
            self.put(pack.body, "chaos-rune", A, A, rune_row, orientation);
        }
        let runes = RuneRules::read(pack, self.zones).unwrap();
        let deployment = Deployments::from_pack(pack.body, self.zones).unwrap();
        let mut pools = ResourcePools::default();
        let mut priority = Priority::<AnnouncedDeployment>::new(A).unwrap();
        let chain = if let Some(site) = original_hide {
            let mut hidden = HiddenCards::from_pack(pack.body, self.zones).unwrap();
            let sites = self.zones.fields.map(|site| {
                HiddenSite::from(BattlefieldControl {
                    site,
                    controller: Some(A),
                })
            });
            let receipt = hidden
                .commit(
                    &mut HideContext {
                        world: &mut self.world,
                        pools: &mut pools,
                        runes: &runes,
                    },
                    &HideWindow {
                        priority: &priority,
                        turn: 17,
                        sites: &sites,
                    },
                    HideChoice {
                        actor: A,
                        source,
                        site,
                    },
                    None,
                )
                .unwrap();
            priority.finish_main(A).unwrap();
            priority.begin_turn(A).unwrap();
            priority.enter_main().unwrap();
            hidden
                .announce_unit(
                    &mut self.world,
                    &mut pools,
                    &mut priority,
                    &HiddenUnitWindow {
                        turn: 18,
                        sites: &sites,
                        allows_unit: &|_, _| true,
                    },
                    HiddenUnitChoice {
                        actor: A,
                        source: receipt.record.source,
                        destination: site,
                    },
                )
                .unwrap()
                .chain
        } else {
            let board = EntryBoard {
                model: &self.model,
                services: BoardServices {
                    history: &self.history,
                    facts: &self.facts,
                    resources: None,
                },
            };
            deployment
                .announce(
                    &mut DeploymentContext {
                        world: &mut self.world,
                        pools: &mut pools,
                        runes: &runes,
                        board: &board,
                    },
                    &mut priority,
                    DeploymentChoice {
                        actor: A,
                        source,
                        destination: entered_at,
                        accelerate: false,
                    },
                )
                .unwrap()
        };
        begin_resolution(&mut priority, chain);
        let mut item = priority.chain().last().unwrap().payload.clone();
        // Model a resolved destination override at the existing entry seam.
        // The archived capture must use physical entry rather than hide site.
        item.destination = entered_at;
        let board = EntryBoard {
            model: &self.model,
            services: BoardServices {
                history: &self.history,
                facts: &self.facts,
                resources: None,
            },
        };
        let entered = deployment
            .finish_entry(
                &mut DeploymentContext {
                    world: &mut self.world,
                    pools: &mut pools,
                    runes: &runes,
                    board: &board,
                },
                &priority,
                chain,
                &item,
            )
            .unwrap();
        let triggers = Triggers::from_archive(pack.body).unwrap();
        let mut captured = Vec::new();
        for event in [
            "completed_play_before_observers",
            "play_card",
            "completed_play",
            "completed_play_after_observers",
        ] {
            let kind = EventKind(pack_symbol(pack.body, "event", event).unwrap() as u16);
            captured.extend(
                triggers
                    .capture(
                        &self.world,
                        &self.view(),
                        &Event {
                            kind,
                            intent_kind: IntentKind(kind.0),
                            actor: Some(A),
                            cause: None,
                            audience: SeatMask::from_bits(3),
                            timing: TimingFlag::Last,
                            payload: Committed {
                                subject: Some(TriggerSubject {
                                    object: entered.object,
                                    controller: A,
                                }),
                                from: Some(item.placement.origin),
                                to: Some(entered.destination),
                                completed: Some(Completed {
                                    play: CompletedPlay {
                                        object: entered.object,
                                        ..item.completed_play(NonZeroU16::MIN)
                                    },
                                    placement: Some(item.placement),
                                    facts: Default::default(),
                                    route_card_type: None,
                                }),
                                amount: None,
                            },
                            lki: vec![],
                        },
                        A,
                        |_, _| 0,
                    )
                    .unwrap(),
            );
        }
        assert_eq!(captured.len(), 1);
        (entered.object, captured)
    }
}

fn begin_resolution<T>(priority: &mut Priority<T>, chain: ChainId) {
    while let Some(actor) = priority.window().seat() {
        priority.pass(actor).unwrap();
    }
    priority.begin_resolution(chain).unwrap();
}

fn request(value: u32) -> NonZeroU32 {
    NonZeroU32::new(value).unwrap()
}

fn response(value: u32, option: u16) -> TriggerTargetResponse {
    TriggerTargetResponse {
        request: request(value),
        option,
    }
}

fn declare(
    fixture: &Fixture<'_>,
    pack: &PackView<'_>,
    rules: &Triggers<'_>,
    captured: &[CapturedTrigger],
    expected_fields: &[ZoneId],
    expected_units: &[EntityRef],
) -> PreparedTrigger {
    let runes = RuneRules::read(pack, fixture.zones).unwrap();
    let pools = ResourcePools::default();
    let funds = DeflectFunds {
        runes: &runes,
        pools: &pools,
        effective_amount: &|_, _| None,
    };
    let (selection, price) = choose(
        fixture,
        rules,
        captured,
        expected_fields,
        expected_units,
        &funds,
    );
    assert_eq!((price.cost_ref, price.flags), (0, TARGET_TAX_PAYABLE));
    rules
        .prepare_zone_selection(captured[0].clone(), &fixture.view(), selection)
        .unwrap()
        .unwrap()
}

fn choose(
    fixture: &Fixture<'_>,
    rules: &Triggers<'_>,
    captured: &[CapturedTrigger],
    expected_fields: &[ZoneId],
    expected_units: &[EntityRef],
    funds: &DeflectFunds<'_>,
) -> (ZoneTargetSelection, ActionSpec) {
    let view = fixture.view();
    let world = &fixture.world;
    let context = ZoneTriggerContext {
        world,
        host: &view,
        placement: TriggerPlacementWindow {
            pending: captured,
            active: A,
            window: Window::PlacingTriggers,
        },
        zones: fixture.zones,
        fields: &fixture.fields,
    };
    let site = ZoneTriggerBallot::offer(
        rules,
        &context,
        TriggerTargetRequest {
            request: request(10),
            index: 0,
            chooser: A,
        },
        |_, _, _, _| None,
    )
    .unwrap()
    .unwrap();
    assert_eq!(site.stage(), ZoneTargetStage::Zone);
    assert_eq!(
        site.projection()
            .actions
            .iter()
            .map(|action| ZoneId(action.aux as u8))
            .collect::<Vec<_>>(),
        expected_fields
    );
    let mut a = ObservationCache::new(A);
    let mut b = ObservationCache::new(B);
    for observer in [&mut a, &mut b] {
        observer
            .rebuild(world, Some(site.projection()), |_, _, _, _| None)
            .unwrap();
    }
    assert!(b.observe_view().candidates.is_none());
    assert!(matches!(
        site.bind(rules, &context, &b, B, response(10, 0), |_, _, _, _| None),
        Err(TriggerTargetError::WrongSeat)
    ));
    let ZoneTriggerAnswer::Field(selected) = site
        .bind(rules, &context, &a, A, response(10, 0), |_, _, _, _| None)
        .unwrap()
    else {
        panic!("expected a mandatory field choice")
    };
    let ballot = selected
        .into_unit_ballot(request(11), rules, &context, funds)
        .unwrap();
    assert_eq!(ballot.stage(), ZoneTargetStage::Unit);
    assert_eq!(
        ballot
            .projection()
            .actions
            .iter()
            .filter_map(|action| action.subject)
            .collect::<Vec<_>>(),
        expected_units
    );
    assert!(matches!(
        ballot.bind(rules, &context, &a, A, response(11, 0), |_, _, _, _| None),
        Err(TriggerTargetError::StaleProjection)
    ));
    a.rebuild(world, Some(ballot.projection()), |_, _, _, _| None)
        .unwrap();
    assert!(matches!(
        ballot.bind(rules, &context, &a, A, response(10, 0), |_, _, _, _| None),
        Err(TriggerTargetError::StaleRequest)
    ));
    let ZoneTriggerAnswer::Unit(selection) = ballot
        .bind(rules, &context, &a, A, response(11, 0), |_, _, _, _| None)
        .unwrap()
    else {
        panic!("expected one legal unit")
    };
    assert_eq!(
        (selection.field.zone, selection.target),
        (expected_fields[0], expected_units[0])
    );
    (selection, ballot.projection().actions[0])
}

struct RunModes<'a, 'p> {
    view: BoardView<'a, 'p>,
    emitted: Vec<VmIntent>,
}

impl ExprHost for RunModes<'_, '_> {
    fn entities(&self) -> Vec<EntityRef> {
        self.view.entities()
    }
    fn is_live(&self, entity: EntityRef) -> bool {
        self.view.is_live(entity)
    }
    fn entity_zone(&self, entity: EntityRef) -> Option<ZoneId> {
        self.view.entity_zone(entity)
    }
    fn zone_members(&self, zone: ZoneId) -> Option<Vec<EntityRef>> {
        self.view.zone_members(zone)
    }
    fn has_card_type(&self, entity: EntityRef, kind: u32) -> Option<bool> {
        self.view.has_card_type(entity, kind)
    }
}

impl VmHost for RunModes<'_, '_> {
    fn emit(&mut self, _: Origin, intent: VmIntent) -> Result<HostStep<VmOutcome>, VmError> {
        self.emitted.push(intent);
        Ok(HostStep::Complete(VmOutcome {
            status: OutcomeStatus::Applied,
            actual_count: 1,
            excess: 0,
            destination: None,
            lki: None,
        }))
    }
}

fn trigger_priority(prepared: PreparedTrigger) -> (Priority<PreparedTrigger>, ChainId) {
    let mut priority = Priority::new(A).unwrap();
    priority.begin_trigger_placement().unwrap();
    let item = priority.place_trigger(A, prepared).unwrap();
    priority.finish_trigger_placement().unwrap();
    begin_resolution(&mut priority, item);
    (priority, item)
}

#[test]
#[ignore = "requires signed Bedeviling Stranger from TCG_RIFTBOUND_ZONE_TRIGGER_PACK"]
fn v136_normal_trigger_declares_when_below_four_and_rechecks_count_after_source_leaves() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut fixture = Fixture::new(&pack);
    let rules = Triggers::from_archive(pack.body).unwrap();
    let [local, remote] = fixture.zones.fields;
    let chosen = fixture.put(pack.body, "veteran-poro", A, B, local, READY);
    fixture.put(pack.body, "veteran-poro", A, A, local, READY);
    fixture.put(pack.body, "veteran-poro", B, B, remote, READY);
    let base = fixture.zones.owned(A, SeatZone::Base).unwrap();
    let hand = fixture.zones.owned(A, SeatZone::Hand).unwrap();
    let (source, captures) = fixture.enter(&pack, None, base);
    let prepared = declare(
        &fixture,
        &pack,
        &rules,
        &captures,
        &[local, remote],
        &[chosen],
    );
    let (priority, item) = trigger_priority(prepared.clone());
    {
        let prepared = rules
            .revalidate(
                prepared.clone(),
                &fixture.view(),
                FizzlePolicy::KeepIndependentEffects,
            )
            .unwrap()
            .unwrap();
        let mut vm = prepared.start(pack.body, item.get()).unwrap();
        let mut host = RunModes {
            view: fixture.view(),
            emitted: vec![],
        };
        assert!(matches!(
            vm.advance(&mut host, 50).unwrap(),
            Progress::Complete(_)
        ));
        assert!(host.emitted.is_empty());
    }
    fixture.relocate(source, hand, IncarnationChange::Advance);
    fixture.put(pack.body, "veteran-poro", A, A, local, READY);
    fixture.put(pack.body, "veteran-poro", B, B, local, READY);
    assert!(
        rules
            .declared_field_valid(&prepared, &fixture.view())
            .unwrap()
    );
    let prepared = rules
        .revalidate(
            prepared,
            &fixture.view(),
            FizzlePolicy::KeepIndependentEffects,
        )
        .unwrap()
        .unwrap();
    let context = ReturnChoiceContext {
        item,
        actor: A,
        field: prepared.declared_field().unwrap(),
        unit: chosen,
    };
    let intent = for_each_return_choice(&fixture, &pack, prepared, priority.window(), context);
    let board = BattlefieldEffects::from_archive(pack.body, fixture.zones).unwrap();
    let mut state = CombatState {
        world: &mut fixture.world,
        facts: &mut fixture.facts,
        model: &fixture.model,
        history: &fixture.history,
        pools: None,
    };
    let receipt = board
        .apply(&mut state, A, &intent, &OrdinaryBattlefieldEffects)
        .unwrap();
    assert_eq!(receipt.vm_outcome().actual_count, 1);
    let arrived = receipt.departures[0].arrived.unwrap();
    assert_ne!(arrived.incarnation, chosen.incarnation);
    assert_eq!(state.world.locate(arrived.entity).unwrap().zone, hand);
    assert_eq!(state.world.resolve_entity(arrived).unwrap().controller, A);
}

fn for_each_return_choice(
    fixture: &Fixture<'_>,
    pack: &PackView<'_>,
    prepared: PreparedTrigger,
    window: Window,
    context: ReturnChoiceContext,
) -> VmIntent {
    let mut accept = None;
    for option in [0, 1] {
        let mut vm = prepared
            .clone()
            .start(pack.body, context.item.get())
            .unwrap();
        let mut host = RunModes {
            view: fixture.view(),
            emitted: vec![],
        };
        let Progress::NeedChoice(choice) = vm.advance(&mut host, 50).unwrap() else {
            panic!("signed threshold should open return or decline")
        };
        let ballot = ReturnUnitBallot::offer(
            pack.body,
            &fixture.world,
            window,
            context,
            &choice,
            request(12),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            ballot
                .projection()
                .actions
                .iter()
                .map(|action| action.subject)
                .collect::<Vec<_>>(),
            [Some(context.unit), None]
        );
        let mut owner = ObservationCache::new(A);
        let mut other = ObservationCache::new(B);
        for observer in [&mut owner, &mut other] {
            observer
                .rebuild(&fixture.world, Some(ballot.projection()), |_, _, _, _| None)
                .unwrap();
        }
        assert!(other.observe_view().candidates.is_none());
        assert!(matches!(
            ballot.bind(&fixture.world, window, &other, B, response(12, option)),
            Err(TriggerTargetError::WrongSeat)
        ));
        let (ticket, answer) = ballot
            .bind(&fixture.world, window, &owner, A, response(12, option))
            .unwrap();
        vm.resume(&mut host, ticket, A, &answer).unwrap();
        assert!(matches!(
            vm.advance(&mut host, 50).unwrap(),
            Progress::Complete(_)
        ));
        if option == 0 {
            assert_eq!(host.emitted.len(), 1);
            assert!(
                matches!(&host.emitted[0], VmIntent::ReturnToOwner { cards, .. } if cards == &[context.unit])
            );
            accept = host.emitted.pop();
        } else {
            assert!(host.emitted.is_empty());
        }
    }
    accept.unwrap()
}

#[test]
#[ignore = "requires signed Bedeviling Stranger from TCG_RIFTBOUND_ZONE_TRIGGER_PACK"]
fn v136_hidden_uses_actual_landing_site_and_rejects_replaced_source_lineage() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut fixture = Fixture::new(&pack);
    let rules = Triggers::from_archive(pack.body).unwrap();
    let [original, actual] = fixture.zones.fields;
    fixture.put(pack.body, "veteran-poro", B, B, original, READY);
    let (source, captures) = fixture.enter(&pack, Some(original), actual);
    {
        let view = fixture.view();
        let context = ZoneTriggerContext {
            world: &fixture.world,
            host: &view,
            placement: TriggerPlacementWindow {
                pending: &captures,
                active: A,
                window: Window::PlacingTriggers,
            },
            zones: fixture.zones,
            fields: &fixture.fields,
        };
        let offered = ZoneTriggerBallot::offer(
            &rules,
            &context,
            TriggerTargetRequest {
                request: request(8),
                index: 0,
                chooser: A,
            },
            |_, _, _, _| None,
        )
        .unwrap();
        assert!(
            offered.is_none(),
            "an enemy only in the original hide site cannot finalize the trigger"
        );
    }
    let target = fixture.put(pack.body, "veteran-poro", B, B, actual, READY);
    let prepared = declare(&fixture, &pack, &rules, &captures, &[actual], &[target]);
    let hand = fixture.zones.owned(A, SeatZone::Hand).unwrap();
    fixture.relocate(source, original, IncarnationChange::Preserve);
    assert!(
        rules
            .declared_field_valid(&prepared, &fixture.view())
            .unwrap()
    );
    let moved = fixture.relocate(source, hand, IncarnationChange::Advance);
    fixture.relocate(moved, actual, IncarnationChange::Advance);
    assert!(
        !rules
            .declared_field_valid(&prepared, &fixture.view())
            .unwrap()
    );
    let prepared = rules
        .revalidate(
            prepared,
            &fixture.view(),
            FizzlePolicy::KeepIndependentEffects,
        )
        .unwrap()
        .unwrap();
    assert!(prepared.targets.values().all(Vec::is_empty));
    let (priority, item) = trigger_priority(prepared.clone());
    let mut vm = prepared.start(pack.body, item.get()).unwrap();
    let mut host = RunModes {
        view: fixture.view(),
        emitted: vec![],
    };
    assert_eq!(priority.window(), Window::Resolving(item));
    assert!(matches!(
        vm.advance(&mut host, 50).unwrap(),
        Progress::Complete(_)
    ));
    assert!(host.emitted.is_empty());
}

#[test]
#[ignore = "requires signed Bedeviling Stranger and Navori Scout at TCG_RIFTBOUND_ZONE_TRIGGER_PACK"]
fn v136_deflect_follows_legal_unit_and_charges_only_on_authenticated_pay() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for case in ["decline", "unaffordable", "pay"] {
        let mut fixture = Fixture::new(&pack);
        let rules = Triggers::from_archive(pack.body).unwrap();
        let local = fixture.zones.fields[0];
        let scout = fixture.put(pack.body, "navori-scout", B, B, local, READY);
        let base = fixture.zones.owned(A, SeatZone::Base).unwrap();
        let (_, pending) = fixture.enter(&pack, None, base);
        let rune_deck = fixture.zones.owned(A, SeatZone::RuneDeck).unwrap();
        let rune_row = fixture.zones.owned(A, SeatZone::Runes).unwrap();
        if case == "unaffordable" {
            while let Some(&rune) = fixture.world.members(rune_row).unwrap().first() {
                fixture.relocate(
                    fixture.world.bind_entity(rune).unwrap(),
                    rune_deck,
                    IncarnationChange::Advance,
                );
            }
        }
        let listed_runes = fixture.world.members(rune_row).unwrap();
        let first_rune = listed_runes
            .iter()
            .copied()
            .find(|&rune| fixture.world.entity(rune).unwrap().orientation == EXHAUSTED)
            .or_else(|| listed_runes.first().copied());
        let rune_count = fixture.world.members(rune_row).unwrap().len();
        let runes = RuneRules::read(&pack, fixture.zones).unwrap();
        let mut pools = ResourcePools::default();
        let mut priority = Priority::<PreparedTrigger>::new(A).unwrap();
        priority.begin_trigger_placement().unwrap();
        let mut observer = ObservationCache::new(A);
        let prepare_payment = {
            let view = fixture.view();
            let context = ZoneTriggerContext {
                world: &fixture.world,
                host: &view,
                placement: TriggerPlacementWindow {
                    pending: &pending,
                    active: A,
                    window: priority.window(),
                },
                zones: fixture.zones,
                fields: &fixture.fields,
            };
            let funds = DeflectFunds {
                runes: &runes,
                pools: &pools,
                effective_amount: &|_, _| None,
            };
            let (selection, price) = choose(&fixture, &rules, &pending, &[local], &[scout], &funds);
            assert_eq!(price.cost_ref, 1);
            assert_eq!(
                price.flags,
                u16::from(case != "unaffordable") * TARGET_TAX_PAYABLE
            );
            let fee = DeflectBallot::offer(
                &rules,
                &context,
                &funds,
                TriggerTargetRequest {
                    request: request(12),
                    index: 0,
                    chooser: A,
                },
                selection,
            )
            .unwrap();
            match fee {
                DeflectOffer::Unaffordable if case == "unaffordable" => None,
                DeflectOffer::Choice(ballot) => {
                    assert_eq!(
                        ballot
                            .projection()
                            .actions
                            .iter()
                            .map(|action| (action.kind, action.cost_ref))
                            .collect::<Vec<_>>(),
                        [(PAY_LOCAL_DEFLECT, 1), (DECLINE_LOCAL_DEFLECT, 1)]
                    );
                    observer
                        .rebuild(&fixture.world, Some(ballot.projection()), |_, _, _, _| None)
                        .unwrap();
                    assert!(matches!(
                        ballot.bind(&rules, &context, &funds, &observer, A, response(11, 0)),
                        Err(ZoneDeflectError::Choice(TriggerTargetError::StaleRequest))
                    ));
                    let response = response(12, u16::from(case == "decline"));
                    match ballot
                        .bind(&rules, &context, &funds, &observer, A, response)
                        .unwrap()
                    {
                        DeflectAnswer::Declined if case == "decline" => None,
                        DeflectAnswer::Pay(payment) if case == "pay" => Some(payment),
                        _ => panic!("unexpected authenticated Deflect response"),
                    }
                }
                _ => panic!("unexpected Deflect choice"),
            }
        };
        assert!(priority.chain().is_empty());
        assert_eq!(fixture.world.members(rune_row).unwrap().len(), rune_count);
        if let Some(payment) = prepare_payment {
            let selected = first_rune.unwrap();
            let domain = runes
                .domain(fixture.world.entity(selected).unwrap().definition)
                .unwrap();
            let paid = payment
                .commit(&mut fixture.world, &mut pools, &runes, &observer, &priority)
                .unwrap();
            assert_eq!(paid.charge, 1);
            assert_eq!(paid.receipt.spent_amount(A, runes.power(domain)), 1);
            assert_eq!(
                fixture.world.members(rune_row).unwrap().len(),
                rune_count - 1
            );
            assert_eq!(fixture.world.locate(selected).unwrap().zone, rune_deck);
            assert!(priority.chain().is_empty());
            priority.place_trigger(A, paid.prepared).unwrap();
            assert_eq!(
                priority.chain()[0]
                    .payload
                    .targets
                    .values()
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>(),
                [scout]
            );
        } else {
            assert!(priority.chain().is_empty());
            assert_eq!(pools.amount(A, runes.power(RuneDomain::Chaos)), Some(0));
        }
    }
}
