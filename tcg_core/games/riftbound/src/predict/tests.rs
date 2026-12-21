use std::{fs, num::NonZeroU16};

use tcg_core::{
    EntityId, EntityState, SeatMask,
    events::{Event, EventKind, IntentKind, TimingFlag},
    play::ResourcePools,
    random::Xoshiro256PlusPlus,
};
use tcg_ir::{
    eval::ExprHost,
    play_spec::completed_play::CompletedPlay,
    vm::{Progress, VmError, VmHost, VmIntent},
};
use tcg_pack::{
    ArchivedGamePack, DeckSpec, PackView,
    game_pack::{PackBytes, read_pack},
};

use super::*;
use crate::{
    board_view::{BoardFacts, BoardModel, BoardServices, BoardView},
    deployment::{
        AnnouncedDeployment, DeploymentChoice, DeploymentContext, DeploymentState, Deployments,
    },
    history::TurnHistory,
    pack_symbol,
    priority::{Priority, Window},
    resources::{RuneDomain, RuneRules},
    setup::{Opening, READY},
    triggers::{Announcement, Committed, Completed, PreparedTrigger, TriggerSubject, Triggers},
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const SNAPSHOT: &str = "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f";

fn archive() -> PackBytes {
    let file = std::env::var_os("TCG_RIFTBOUND_PREDICT_PACK")
        .expect("set TCG_RIFTBOUND_PREDICT_PACK to the real signed V136 candidate");
    let bytes = fs::read(file).unwrap();
    let mut archive = PackBytes::with_capacity(bytes.len());
    archive.extend_from_slice(&bytes);
    archive
}

struct EntryView<'a, 'p> {
    model: &'a BoardModel<'p>,
    services: BoardServices<'a>,
}

impl DeploymentState for EntryView<'_, '_> {
    fn expressions<'s>(&'s self, world: &'s WorldState) -> impl ExprHost + 's {
        self.model.view(world, self.services)
    }
    fn battlefield_controller(&self, _: &WorldState, _: ZoneId) -> Option<SeatId> {
        None
    }
}

struct Fixture<'p> {
    world: WorldState,
    zones: Zones,
    predict: Predict,
    model: BoardModel<'p>,
    history: TurnHistory,
    facts: BoardFacts,
}

impl<'p> Fixture<'p> {
    fn new(pack: &PackView<'p>) -> Self {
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
        for actor in [A, B] {
            let request = opening.observe(actor).unwrap().request_id.unwrap();
            opening.submit_mulligan(actor, request, &[]).unwrap();
        }
        let opened = opening.into_beginning().unwrap();
        let mut world = WorldState::new(2).unwrap();
        for id in 0..opened.world.zone_count() {
            world
                .add_zone(opened.world.zone(ZoneId(id)).unwrap())
                .unwrap();
        }
        let zones = opened.zones;
        Self {
            world,
            zones,
            predict: Predict::new(zones),
            model: BoardModel::from_archive(pack.body).unwrap(),
            history: TurnHistory::from_pack(pack.body, 2).unwrap(),
            facts: BoardFacts::default(),
        }
    }

    fn owned(&self, role: SeatZone) -> ZoneId {
        self.zones.owned(A, role).unwrap()
    }

    fn services(&self) -> BoardServices<'_> {
        BoardServices {
            history: &self.history,
            resources: None,
            facts: &self.facts,
        }
    }

    fn view(&self) -> BoardView<'_, 'p> {
        self.model.view(&self.world, self.services())
    }

    fn put(&mut self, pack: &ArchivedGamePack, key: &str, zone: ZoneId) -> EntityRef {
        let definition = CardDefId(
            pack.cards
                .iter()
                .position(|card| pack.strings[card.card_id.to_native() as usize].as_str() == key)
                .unwrap() as u32,
        );
        let id = self
            .world
            .add_entity(
                EntityState {
                    definition,
                    owner: A,
                    controller: A,
                    orientation: READY,
                    keywords: self.model.printed_keywords(definition).unwrap(),
                    ..EntityState::default()
                },
                Location {
                    zone,
                    slot: self.world.members(zone).unwrap().len() as u16,
                },
            )
            .unwrap();
        self.world.bind_entity(id).unwrap()
    }

    fn enqueue_forecaster(&mut self, pack: &PackView<'p>) -> PreparedTrigger {
        let source = self.put(
            pack.body,
            "riftbound:forecaster",
            self.owned(SeatZone::Hand),
        );
        let runes = RuneRules::read(pack, self.zones).unwrap();
        for _ in 0..7 {
            self.put(
                pack.body,
                "riftbound:mind-rune",
                self.owned(SeatZone::Runes),
            );
        }
        let deployment = Deployments::from_pack(pack.body, self.zones).unwrap();
        let triggers = Triggers::from_archive(pack.body).unwrap();
        let choice = DeploymentChoice {
            actor: A,
            source,
            destination: self.owned(SeatZone::Base),
            accelerate: false,
        };
        let board = EntryView {
            model: &self.model,
            services: BoardServices {
                history: &self.history,
                facts: &self.facts,
                resources: None,
            },
        };
        let mut pools = ResourcePools::default();
        let mut context = DeploymentContext {
            world: &mut self.world,
            pools: &mut pools,
            runes: &runes,
            board: &board,
        };
        let mut priority = Priority::<AnnouncedDeployment>::new(A).unwrap();
        let chain = deployment
            .announce(&mut context, &mut priority, choice)
            .unwrap();
        assert_eq!(priority.window(), Window::ReadyToResolve(chain));
        priority.begin_resolution(chain).unwrap();
        let item = &priority.chain()[0].payload;
        let entered = deployment
            .finish_entry(&mut context, &priority, chain, item)
            .unwrap();
        assert_eq!(item.paid.receipt.spent_amount(A, runes.energy()), 2);
        assert_eq!(
            item.paid
                .receipt
                .spent_amount(A, runes.power(RuneDomain::Mind)),
            0
        );
        let kind = EventKind(
            pack_symbol(pack.body, "event", "completed_play_after_observers").unwrap() as u16,
        );
        let event = Event {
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
                from: Some(entered.from),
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
            lki: Vec::new(),
        };
        let [capture] = triggers
            .capture(&self.world, &self.view(), &event, A, |_, _| 0)
            .unwrap()
            .try_into()
            .unwrap();
        assert_eq!(
            (capture.donor, capture.origin.source),
            (entered.object, entered.object)
        );
        assert!(!capture.optional);
        triggers
            .prepare(
                capture,
                &self.view(),
                Announcement {
                    accepted: true,
                    targets: Default::default(),
                    payment: None,
                },
            )
            .unwrap()
            .unwrap()
    }

    fn rebuild(&self, observers: &mut [ObservationCache; 2]) {
        let ballot = self
            .predict
            .pending_player()
            .and_then(|player| self.predict.ballot_for(player));
        for observer in observers {
            observer
                .rebuild(&self.world, ballot, |viewer, card, location, spec| {
                    self.predict.visibility(viewer, card, location, spec)
                })
                .unwrap();
        }
    }

    fn deck_ids(&self) -> Vec<EntityId> {
        self.world
            .members(self.owned(SeatZone::Deck))
            .unwrap()
            .to_vec()
    }
}

impl ExprHost for Fixture<'_> {
    fn entities(&self) -> Vec<EntityRef> {
        self.view().entities()
    }
    fn is_live(&self, object: EntityRef) -> bool {
        self.view().is_live(object)
    }
    fn zone(&self, kind: u32, owner: Option<SeatId>) -> Option<ZoneId> {
        self.view().zone(kind, owner)
    }
}

impl VmHost for Fixture<'_> {
    fn emit(&mut self, origin: Origin, intent: VmIntent) -> Result<HostStep<VmOutcome>, VmError> {
        let VmIntent::InspectTop { player, zone } = intent else {
            panic!("unexpected Forecaster intent {intent:?}");
        };
        self.predict
            .begin(&self.world, origin, player, zone)
            .map_err(|error| VmError::HostFailure(error.to_string()))
    }

    fn resume_intent(
        &mut self,
        origin: Origin,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> Result<HostStep<VmOutcome>, VmError> {
        self.predict
            .resume(&mut self.world, origin, payload, answer)
            .map_err(|error| VmError::HostFailure(error.to_string()))
    }
}

#[test]
#[ignore = "requires the real V136 candidate at TCG_RIFTBOUND_PREDICT_PACK"]
fn actual_forecaster_preserves_private_top_or_moves_the_same_known_card_to_bottom() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    assert_eq!(pack.header.snapshot_id, SNAPSHOT);

    for decision in PredictDecision::ALL {
        let mut fixture = Fixture::new(&pack);
        let deck = fixture.owned(SeatZone::Deck);
        let top = fixture.put(pack.body, "riftbound:veteran-poro", deck);
        for slug in ["laurent-bladekeeper", "harnessed-dragon", "veteran-poro"] {
            fixture.put(pack.body, &format!("riftbound:{slug}"), deck);
        }
        let before = fixture.deck_ids();
        let definition = fixture.world.resolve_entity(top).unwrap().definition;
        let prepared = fixture.enqueue_forecaster(&pack);
        let mut vm = prepared.start(pack.body, 7).unwrap();
        let mut observers = [ObservationCache::new(A), ObservationCache::new(B)];
        fixture.rebuild(&mut observers);
        let opposing_view = observers[1].observe_dto(pack.body).unwrap();

        let Progress::NeedChoice(ballot) = vm.advance(&mut fixture, 64).unwrap() else {
            panic!("Forecaster must pause for its private Predict");
        };
        assert_eq!(ballot.request.player, A);
        assert_eq!(
            ballot.request.kind,
            ChoiceKind::Modes {
                candidates: vec![0, 1]
            }
        );
        assert!(fixture.predict.ballot_for(B).is_none());
        assert!(fixture.predict.answer_for(B, 0).is_err());
        fixture.rebuild(&mut observers);
        assert_eq!(opposing_view, observers[1].observe_dto(pack.body).unwrap());
        let chooser = observers[0].observe_view();
        let [known] = chooser.cards_in(deck).unwrap() else {
            panic!("only the inspected top is known")
        };
        let handle = known.handle;
        assert_eq!(known.definition, definition);
        let by_mode = chooser.candidates.unwrap();
        assert_eq!(
            by_mode
                .iter()
                .map(|option| (option.kind, option.subject))
                .collect::<Vec<_>>(),
            [
                (PredictActionKind::Keep as u16, Some(handle)),
                (PredictActionKind::Recycle as u16, Some(handle)),
            ]
        );
        assert_eq!(
            fixture
                .predict
                .known_positions(&fixture.world, &observers[0]),
            [KnownDeckPosition {
                handle,
                zone: deck,
                slot: 0
            },]
        );
        let answer = fixture.predict.answer_for(A, decision as u16).unwrap();
        assert!(matches!(
            vm.resume(&mut fixture, ballot.ticket, B, &answer),
            Err(VmError::InvalidChoice)
        ));
        assert_eq!(fixture.deck_ids(), before);
        vm.resume(&mut fixture, ballot.ticket, A, &answer).unwrap();
        assert!(matches!(
            vm.advance(&mut fixture, 64).unwrap(),
            Progress::Complete(_)
        ));
        assert!(fixture.predict.pending_player().is_none());
        let slot = match decision {
            PredictDecision::Keep => {
                assert_eq!(fixture.deck_ids(), before);
                0
            }
            PredictDecision::Recycle => {
                assert_eq!(fixture.deck_ids(), [&before[1..], &before[..1]].concat());
                3
            }
        };
        fixture.rebuild(&mut observers);
        assert_eq!(fixture.world.bind_entity(top.entity), Some(top));
        assert_eq!(
            fixture
                .predict
                .known_positions(&fixture.world, &observers[0]),
            [KnownDeckPosition {
                handle,
                zone: deck,
                slot
            },]
        );
        assert!(
            fixture
                .predict
                .known_positions(&fixture.world, &observers[1])
                .is_empty()
        );
        assert_eq!(opposing_view, observers[1].observe_dto(pack.body).unwrap());
        let kinds = fixture
            .predict
            .events_for(A)
            .map(|event| event.kind)
            .collect::<Vec<_>>();
        let mut expected = vec![
            PredictEventKind::Looked,
            PredictEventKind::Resolved(decision),
        ];
        if decision == PredictDecision::Recycle {
            expected.push(PredictEventKind::Recycled);
        }
        assert_eq!(kinds, expected);
        assert_eq!(fixture.predict.events_for(B).count(), 0);
    }
}

#[test]
#[ignore = "requires the real V136 candidate at TCG_RIFTBOUND_PREDICT_PACK"]
fn pending_predict_revalidates_the_exact_top_and_private_knowledge_expires_on_shuffle() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut fixture = Fixture::new(&pack);
    let deck = fixture.owned(SeatZone::Deck);
    let hand = fixture.owned(SeatZone::Hand);
    let source = fixture.put(
        pack.body,
        "riftbound:forecaster",
        fixture.owned(SeatZone::Base),
    );
    let origin = Origin {
        actor: A,
        source,
        chain_item: Some(5),
    };
    assert!(matches!(
        fixture.predict.begin(&fixture.world, origin, B, deck),
        Err(PredictError::WrongPlayer)
    ));
    assert!(matches!(
        fixture.predict.begin(&fixture.world, origin, A, hand),
        Err(PredictError::WrongDeck)
    ));
    assert!(matches!(
        fixture.predict.begin(&fixture.world, origin, A, deck),
        Ok(HostStep::Complete(VmOutcome {
            status: OutcomeStatus::Fizzled,
            ..
        }))
    ));
    assert!(fixture.predict.events_for(A).next().is_none());

    let top = fixture.put(pack.body, "riftbound:veteran-poro", deck);
    let bottom = fixture.put(pack.body, "riftbound:laurent-bladekeeper", deck);
    let HostStep::NeedChoice { payload, .. } = fixture
        .predict
        .begin(&fixture.world, origin, A, deck)
        .unwrap()
    else {
        panic!("Predict must expose a ballot")
    };
    let saved = fixture.predict.clone();
    assert!(matches!(
        fixture.predict.resume(
            &mut fixture.world,
            Origin {
                chain_item: Some(6),
                ..origin
            },
            payload,
            &PredictDecision::Keep.answer()
        ),
        Err(PredictError::InvalidChoice)
    ));
    assert_eq!(fixture.predict, saved);

    let trial = fixture.world.begin().unwrap();
    assert!(matches!(
        fixture.predict.resume(
            &mut fixture.world,
            origin,
            payload,
            &PredictDecision::Keep.answer()
        ),
        Err(PredictError::OpenSavepoint)
    ));
    fixture.world.rollback(trial).unwrap();
    fixture
        .world
        .move_entity(
            top.entity,
            Location {
                zone: hand,
                slot: 0,
            },
            IncarnationChange::Advance,
        )
        .unwrap();
    fixture
        .world
        .move_entity(
            top.entity,
            Location {
                zone: deck,
                slot: 0,
            },
            IncarnationChange::Advance,
        )
        .unwrap();
    assert_ne!(fixture.world.bind_entity(top.entity), Some(top));
    assert!(matches!(
        fixture.predict.resume(
            &mut fixture.world,
            origin,
            payload,
            &PredictDecision::Recycle.answer()
        ),
        Err(PredictError::StaleChoice)
    ));
    assert_eq!(fixture.predict, saved);
    assert_eq!(fixture.deck_ids(), [top.entity, bottom.entity]);
    fixture.predict.retain_live(&fixture.world);
    let mut observers = [ObservationCache::new(A), ObservationCache::new(B)];
    fixture.predict.forget_zone(deck);
    assert!(fixture.predict.pending_player().is_none());
    assert!(matches!(
        fixture.predict.resume(
            &mut fixture.world,
            origin,
            payload,
            &PredictDecision::Keep.answer()
        ),
        Err(PredictError::InvalidChoice)
    ));
    fixture.rebuild(&mut observers);
    assert!(
        observers[0]
            .observe_view()
            .cards_in(deck)
            .unwrap()
            .is_empty()
    );

    let HostStep::NeedChoice { payload, .. } = fixture
        .predict
        .begin(&fixture.world, origin, A, deck)
        .unwrap()
    else {
        panic!("second Predict must see a fresh incarnation")
    };
    fixture
        .predict
        .resume(
            &mut fixture.world,
            origin,
            payload,
            &PredictDecision::Recycle.answer(),
        )
        .unwrap();
    fixture.rebuild(&mut observers);
    let known = fixture
        .predict
        .known_positions(&fixture.world, &observers[0]);
    assert_eq!(known[0].slot, 1);
    let stable_handle = known[0].handle;
    fixture
        .world
        .move_entity(
            bottom.entity,
            Location {
                zone: hand,
                slot: 0,
            },
            IncarnationChange::Advance,
        )
        .unwrap();
    fixture.predict.retain_live(&fixture.world);
    fixture.rebuild(&mut observers);
    let known = fixture
        .predict
        .known_positions(&fixture.world, &observers[0]);
    assert_eq!((known[0].handle, known[0].slot), (stable_handle, 0));
    fixture.predict.forget_zone(deck);
    fixture.rebuild(&mut observers);
    assert!(
        fixture
            .predict
            .known_positions(&fixture.world, &observers[0])
            .is_empty()
    );
    assert!(
        observers[0]
            .observe_view()
            .cards_in(deck)
            .unwrap()
            .is_empty()
    );
    assert_eq!(fixture.deck_ids(), [top.entity]);
}
