use std::fs;

use tcg_core::{
    CardDefId, EntityState, IncarnationChange, SeatMask, ZoneId,
    events::{Event, EventKind, IntentKind, TimingFlag},
    play::FizzlePolicy,
};
use tcg_pack::{
    ArchivedGamePack,
    game_pack::{PackBytes, read_pack},
};

use crate::{
    board_view::{BoardFacts, BoardModel, BoardServices, BoardView},
    history::TurnHistory,
    pack_symbol,
    triggers::{Committed, TriggerSubject},
};

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const BOTH: SeatMask = SeatMask::from_bits(3);
const REQUEST: NonZeroU32 = NonZeroU32::new(41).unwrap();
const TARGET_REQUEST: NonZeroU32 = NonZeroU32::new(42).unwrap();

fn archive() -> PackBytes {
    let file = fs::read(std::env::var_os("TCG_RIFTBOUND_TRIGGER_BALLOT_PACK").unwrap()).unwrap();
    let mut bytes = PackBytes::with_capacity(file.len());
    bytes.extend_from_slice(&file);
    bytes
}

struct Fixture<'p> {
    pack: &'p ArchivedGamePack,
    world: WorldState,
    model: BoardModel<'p>,
    triggers: Triggers<'p>,
    facts: BoardFacts,
    history: TurnHistory,
    field: ZoneId,
    base: ZoneId,
    remote: ZoneId,
    trash: ZoneId,
}

impl<'p> Fixture<'p> {
    fn new(pack: &'p ArchivedGamePack) -> Self {
        let mut world = WorldState::new(2).unwrap();
        let mut zone = |name, owner| {
            world
                .add_zone(ZoneSpec {
                    kind: pack_symbol(pack, "zone", name).unwrap() as u8,
                    owner,
                    visible_to: BOTH,
                })
                .unwrap()
        };
        let field = zone("battlefield", None);
        let base = zone("base", Some(A));
        let remote = zone("base", Some(B));
        let trash = zone("trash", Some(A));
        Self {
            pack,
            world,
            model: BoardModel::from_archive(pack).unwrap(),
            triggers: Triggers::from_archive(pack).unwrap(),
            facts: BoardFacts::default(),
            history: TurnHistory::from_pack(pack, 2).unwrap(),
            field,
            base,
            remote,
            trash,
        }
    }

    fn put(&mut self, name: &str, owner: SeatId, zone: ZoneId) -> EntityRef {
        let key = format!("riftbound:{name}");
        let definition = self
            .pack
            .cards
            .iter()
            .position(|def| self.pack.strings[def.card_id.to_native() as usize].as_str() == key)
            .map(|index| CardDefId(index as u32))
            .unwrap();
        let slot = self.world.members(zone).unwrap().len() as u16;
        let id = self
            .world
            .add_entity(
                EntityState {
                    definition,
                    owner,
                    controller: owner,
                    keywords: self.model.printed_keywords(definition).unwrap(),
                    ..EntityState::default()
                },
                Location { zone, slot },
            )
            .unwrap();
        self.world.bind_entity(id).unwrap()
    }

    fn view(&self) -> BoardView<'_, 'p> {
        self.model.view(
            &self.world,
            BoardServices {
                history: &self.history,
                resources: None,
                facts: &self.facts,
            },
        )
    }

    fn capture(
        &self,
        name: &str,
        actor: SeatId,
        source: EntityRef,
        from: Option<ZoneId>,
        to: ZoneId,
    ) -> Vec<CapturedTrigger> {
        let event = Event {
            kind: EventKind(pack_symbol(self.pack, "event", name).unwrap() as u16),
            intent_kind: IntentKind(0),
            actor: Some(actor),
            cause: None,
            audience: BOTH,
            timing: TimingFlag::Last,
            payload: Committed {
                subject: Some(TriggerSubject {
                    object: source,
                    controller: actor,
                }),
                from,
                to: Some(to),
                ..Committed::default()
            },
            lki: Vec::new(),
        };
        self.triggers
            .capture(&self.world, &self.view(), &event, actor, |_, _| 0)
            .unwrap()
    }

    fn optional(&mut self, owner: SeatId, origin: ZoneId) -> CapturedTrigger {
        let source = self.put("irresistible-faefolk", owner, origin);
        let slot = self.world.members(self.field).unwrap().len() as u16;
        self.world
            .move_entity(
                source.entity,
                Location {
                    zone: self.field,
                    slot,
                },
                IncarnationChange::Preserve,
            )
            .unwrap();
        let mut captures = self.capture("move", owner, source, Some(origin), self.field);
        assert_eq!(captures.len(), 1);
        captures.pop().unwrap()
    }

    fn project(&self, chooser: SeatId, ballot: &TriggerTargetBallot) -> ObservationCache {
        let mut cache = ObservationCache::new(chooser);
        cache
            .rebuild(&self.world, Some(ballot.projection()), |_, _, _, _| None)
            .unwrap();
        cache
    }
}

fn request(chooser: SeatId, index: usize) -> TriggerTargetRequest {
    TriggerTargetRequest {
        request: REQUEST,
        chooser,
        index,
    }
}

fn placement(pending: &[CapturedTrigger]) -> TriggerPlacementWindow<'_> {
    TriggerPlacementWindow {
        pending,
        active: A,
        window: Window::PlacingTriggers,
    }
}

fn choose(option: u16) -> TriggerTargetResponse {
    TriggerTargetResponse {
        request: REQUEST,
        option,
    }
}

#[test]
#[ignore = "requires a signed V136 candidate at TCG_RIFTBOUND_TRIGGER_BALLOT_PACK"]
fn recurve_bow_target_ballot_authenticates_the_actor_and_rejects_replaced_targets() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    assert_eq!(
        pack.header.snapshot_id,
        "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f"
    );
    let mut fixture = Fixture::new(pack.body);
    let attack = fixture.put("veteran-poro", A, fixture.field);
    let bow = fixture.put("recurve-bow", A, fixture.field);
    let target = fixture.put("veteran-poro", B, fixture.field);
    fixture.put("veteran-poro", B, fixture.remote);
    fixture.facts.set_relation(
        pack_symbol(pack.body, "relation", "attached").unwrap(),
        bow,
        attack,
        true,
    );
    let pending = fixture.capture("attack", A, attack, None, fixture.field);
    assert_eq!(pending.len(), 1);
    assert!(!pending[0].optional);
    let view = fixture.view();
    let context = TriggerTargetContext {
        world: &fixture.world,
        host: &view,
        placement: placement(&pending),
    };
    let ballot =
        TriggerTargetBallot::offer(&fixture.triggers, &context, request(A, 0), |_, _, _, _| {
            None
        })
        .unwrap()
        .unwrap();
    assert_eq!(ballot.stage(), TriggerTargetStage::Target);
    let owner = fixture.project(A, &ballot);
    let opponent = fixture.project(B, &ballot);
    assert!(opponent.observe_view().candidates.is_none());
    let [choice] = owner.observe_view().candidates.unwrap() else {
        panic!("the bow has one enemy in its field")
    };
    assert_eq!(choice.kind, TriggerActionKind::Target as u16);
    assert_eq!(
        owner.resolve_handle(&fixture.world, choice.subject.unwrap()),
        Some(target)
    );
    assert!(matches!(
        ballot.bind(&fixture.triggers, &context, &opponent, B, choose(0)),
        Err(TriggerTargetError::WrongSeat)
    ));
    assert!(matches!(
        ballot.bind(&fixture.triggers, &context, &owner, A, choose(1)),
        Err(TriggerTargetError::InvalidOption)
    ));
    let TriggerTargetChoice::Announce(announced) = ballot
        .bind(&fixture.triggers, &context, &owner, A, choose(0))
        .unwrap()
    else {
        panic!("mandatory choice must announce")
    };
    let prepared = fixture
        .triggers
        .prepare(pending[0].clone(), &view, announced)
        .unwrap()
        .unwrap();
    assert!(
        TriggerTargetBallot::offer(&fixture.triggers, &context, request(A, 0), |_, _, _, _| {
            Some(false)
        })
        .unwrap()
        .is_none()
    );

    fixture.world.retire_entity(target).unwrap();
    let replacement = fixture.put("veteran-poro", B, fixture.field);
    assert_eq!(replacement.entity, target.entity);
    assert_ne!(replacement.incarnation, target.incarnation);
    let view = fixture.view();
    let context = TriggerTargetContext {
        world: &fixture.world,
        host: &view,
        placement: placement(&pending),
    };
    assert!(matches!(
        ballot.bind(&fixture.triggers, &context, &owner, A, choose(0)),
        Err(TriggerTargetError::StaleProjection)
    ));
    assert!(
        fixture
            .triggers
            .revalidate(prepared, &view, FizzlePolicy::LoseItemIfAllTargetsFail)
            .unwrap()
            .is_none()
    );
    let refreshed = TriggerTargetBallot::offer(
        &fixture.triggers,
        &context,
        TriggerTargetRequest {
            request: TARGET_REQUEST,
            ..request(A, 0)
        },
        |_, _, _, _| None,
    )
    .unwrap()
    .unwrap();
    let owner = fixture.project(A, &refreshed);
    assert!(matches!(
        refreshed.bind(&fixture.triggers, &context, &owner, A, choose(0)),
        Err(TriggerTargetError::StaleRequest)
    ));
}

#[test]
#[ignore = "requires a signed V136 candidate at TCG_RIFTBOUND_TRIGGER_BALLOT_PACK"]
fn faefolk_optional_decline_and_accept_are_separate_from_the_target_ballot() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut fixture = Fixture::new(pack.body);
    let enemy = fixture.put("veteran-poro", B, fixture.remote);
    let opposing = fixture.optional(B, fixture.remote);
    let original = fixture.optional(A, fixture.base);
    let pending = [opposing, original.clone()];
    let view = fixture.view();
    let context = TriggerTargetContext {
        world: &fixture.world,
        host: &view,
        placement: placement(&pending),
    };
    assert!(matches!(
        TriggerTargetBallot::offer(&fixture.triggers, &context, request(B, 0), |_, _, _, _| {
            None
        }),
        Err(TriggerTargetError::Ineligible)
    ));
    assert!(matches!(
        TriggerTargetBallot::offer(&fixture.triggers, &context, request(B, 1), |_, _, _, _| {
            None
        }),
        Err(TriggerTargetError::WrongSeat)
    ));
    assert!(
        TriggerTargetBallot::offer(&fixture.triggers, &context, request(A, 1), |_, _, _, _| {
            Some(false)
        })
        .unwrap()
        .is_none()
    );
    let ballot =
        TriggerTargetBallot::offer(&fixture.triggers, &context, request(A, 1), |_, _, _, _| {
            None
        })
        .unwrap()
        .unwrap();
    assert_eq!(ballot.stage(), TriggerTargetStage::Optional);
    let owner = fixture.project(A, &ballot);
    assert_eq!(
        owner
            .observe_view()
            .candidates
            .unwrap()
            .iter()
            .map(|action| (action.kind, action.subject))
            .collect::<Vec<_>>(),
        [
            (TriggerActionKind::Accept as u16, None),
            (TriggerActionKind::Decline as u16, None),
        ]
    );
    let TriggerTargetChoice::Announce(declined) = ballot
        .bind(&fixture.triggers, &context, &owner, A, choose(1))
        .unwrap()
    else {
        panic!("decline removes the unannounced trigger")
    };
    assert!(!declined.accepted && declined.targets.is_empty() && declined.payment.is_none());
    let TriggerTargetChoice::Accepted(accepted) = ballot
        .bind(&fixture.triggers, &context, &owner, A, choose(0))
        .unwrap()
    else {
        panic!("accept must proceed to a different request")
    };
    let mut empty_projection = ObservationCache::new(A);
    empty_projection
        .rebuild(&fixture.world, Some(ballot.projection()), |_, _, _, _| {
            Some(false)
        })
        .unwrap();
    assert!(empty_projection.observe_view().cards.is_empty());

    // The captured destination survives a change to the donor's incarnation.
    fixture
        .world
        .move_entity(
            original.donor.entity,
            Location {
                zone: fixture.trash,
                slot: 0,
            },
            IncarnationChange::Advance,
        )
        .unwrap();
    assert!(fixture.world.resolve_entity(original.donor).is_none());
    let view = fixture.view();
    let context = TriggerTargetContext {
        world: &fixture.world,
        host: &view,
        placement: placement(&pending),
    };
    assert!(matches!(
        ballot.bind(&fixture.triggers, &context, &empty_projection, A, choose(1)),
        Err(TriggerTargetError::StaleProjection)
    ));
    let targets = accepted
        .target_ballot(&fixture.triggers, &context, TARGET_REQUEST, |_, _, _, _| {
            None
        })
        .unwrap()
        .unwrap();
    assert_eq!(targets.stage(), TriggerTargetStage::Target);
    let cache = fixture.project(A, &targets);
    let options = cache.observe_view().candidates.unwrap();
    assert!(
        options
            .iter()
            .all(|action| action.kind == TriggerActionKind::Target as u16)
    );
    let index = options
        .iter()
        .position(|action| {
            cache.resolve_handle(&fixture.world, action.subject.unwrap()) == Some(enemy)
        })
        .unwrap() as u16;
    let TriggerTargetChoice::Announce(announced) = targets
        .bind(
            &fixture.triggers,
            &context,
            &cache,
            A,
            TriggerTargetResponse {
                request: TARGET_REQUEST,
                option: index,
            },
        )
        .unwrap()
    else {
        panic!("the selected singleton is announced")
    };
    let bind = fixture.triggers.declaration(&original).unwrap().targets[0]
        .bind
        .index;
    assert_eq!(announced.targets.get(&bind).unwrap(), &[enemy]);

    let departed = fixture.world.bind_entity(original.donor.entity).unwrap();
    fixture.world.retire_entity(departed).unwrap();
    let replacement = fixture.optional(A, fixture.base);
    assert_eq!(replacement.donor.entity, original.donor.entity);
    assert_ne!(replacement.donor.incarnation, original.donor.incarnation);
    let updated = [pending[0].clone(), replacement];
    let stale = fixture.project(A, &ballot);
    let view = fixture.view();
    let context = TriggerTargetContext {
        world: &fixture.world,
        host: &view,
        placement: placement(&updated),
    };
    assert!(matches!(
        ballot.bind(&fixture.triggers, &context, &stale, A, choose(1)),
        Err(TriggerTargetError::StaleRequest)
    ));
}

#[test]
#[ignore = "requires a signed V136 candidate at TCG_RIFTBOUND_TRIGGER_BALLOT_PACK"]
fn signed_group_trigger_is_routed_to_its_own_declaration_flow() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut fixture = Fixture::new(pack.body);
    let monk = fixture.put("kinkou-monk", A, fixture.base);
    let pending = fixture.capture("play_card", A, monk, None, fixture.base);
    assert_eq!(pending.len(), 1);
    let view = fixture.view();
    let context = TriggerTargetContext {
        world: &fixture.world,
        host: &view,
        placement: placement(&pending),
    };
    assert_eq!(
        fixture
            .triggers
            .target_offers(&pending[0], &view, &TargetBindings::new())
            .unwrap()[0]
            .count,
        [0, 2]
    );
    assert!(matches!(
        TriggerTargetBallot::offer(&fixture.triggers, &context, request(A, 0), |_, _, _, _| {
            None
        }),
        Err(TriggerTargetError::Unsupported)
    ));
}
