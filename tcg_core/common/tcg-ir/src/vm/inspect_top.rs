use tcg_core::{EntityId, EntityRef, Incarnation, SeatId, WorldState, ZoneId};

use super::{ChoiceAnswer, ChoiceKind, ChoiceRequest, ResumePayload, SelectionVisibility, VmError};

const INSPECTION_TAG: &[u8; 4] = b"TOP1";
const INSPECTION_SIZE: usize = 12;

/// The top object viewed by one player. The host applies private knowledge and
/// event projection. This value only constructs and revalidates the choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TopInspection {
    player: SeatId,
    zone: ZoneId,
    top: EntityRef,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopInspectionDecision {
    Keep,
    MoveToBottom,
}

impl TopInspection {
    /// Capture the current top of a player-owned zone, or skip an empty zone.
    pub fn begin(
        world: &WorldState,
        player: SeatId,
        zone: ZoneId,
    ) -> Result<Option<Self>, VmError> {
        if world.zone(zone).and_then(|spec| spec.owner) != Some(player) {
            return Err(VmError::HostFailure(
                "top inspection requires a zone owned by the viewing player".into(),
            ));
        }
        let Some(&entity) = world.members(zone).and_then(|members| members.first()) else {
            return Ok(None);
        };
        let top = world
            .bind_entity(entity)
            .ok_or_else(|| VmError::HostFailure("top inspection object is unavailable".into()))?;
        Ok(Some(Self { player, zone, top }))
    }

    pub const fn card(self) -> EntityRef {
        self.top
    }

    pub const fn player(self) -> SeatId {
        self.player
    }

    pub const fn zone(self) -> ZoneId {
        self.zone
    }

    /// Select the viewed object to move it to the bottom, or select none to keep it.
    pub fn request(self) -> ChoiceRequest {
        ChoiceRequest {
            player: self.player,
            kind: ChoiceKind::Entities {
                candidates: vec![self.top],
                min: 0,
                max: 1,
                visibility: SelectionVisibility::PrivateSearch,
            },
        }
    }

    pub fn payload(self) -> ResumePayload {
        let mut bytes = [0; 64];
        bytes[..4].copy_from_slice(INSPECTION_TAG);
        bytes[4] = self.player.index();
        bytes[5] = self.zone.0;
        bytes[6..8].copy_from_slice(&self.top.entity.0.to_le_bytes());
        bytes[8..INSPECTION_SIZE].copy_from_slice(&self.top.incarnation.0.to_le_bytes());
        ResumePayload(bytes)
    }

    pub fn from_payload(payload: ResumePayload) -> Option<Self> {
        let bytes = payload.0;
        if &bytes[..4] != INSPECTION_TAG || bytes[INSPECTION_SIZE..].iter().any(|&byte| byte != 0) {
            return None;
        }
        Some(Self {
            player: SeatId::new(bytes[4])?,
            zone: ZoneId(bytes[5]),
            top: EntityRef {
                entity: EntityId(u16::from_le_bytes([bytes[6], bytes[7]])),
                incarnation: Incarnation(u32::from_le_bytes([
                    bytes[8], bytes[9], bytes[10], bytes[11],
                ])),
            },
        })
    }

    /// Revalidate even when keeping the card. Unrelated changes elsewhere in
    /// the world leave a still-current choice valid.
    pub fn choose(
        self,
        world: &WorldState,
        answer: &ChoiceAnswer,
    ) -> Result<TopInspectionDecision, VmError> {
        if Self::begin(world, self.player, self.zone)? != Some(self) {
            return Err(VmError::InvalidChoice);
        }
        match answer {
            ChoiceAnswer::Entities(items) => match items.as_slice() {
                [] => Ok(TopInspectionDecision::Keep),
                [entity] if *entity == self.top => Ok(TopInspectionDecision::MoveToBottom),
                _ => Err(VmError::InvalidChoice),
            },
            _ => Err(VmError::InvalidChoice),
        }
    }
}

#[cfg(test)]
mod tests {
    use tcg_core::{CardDefId, EntityState, IncarnationChange, Location, ZoneSpec};
    use tcg_pack::game_pack::{CellValue, PackBytes, SchemaSymbol, SlotKind, read_pack};

    use crate::{
        Opcode,
        eval::ExprHost,
        vm::{
            HostStep, Origin, OutcomeStatus, Progress, TargetBindings, Vm, VmHost, VmIntent,
            VmOutcome,
            tests::{Body, packed},
        },
    };

    use super::*;

    const ZONE_KIND: u8 = 4;

    struct Host {
        world: WorldState,
        inspected_zone: ZoneId,
        looked: Vec<(SeatId, EntityRef)>,
        following_instructions: usize,
    }

    impl Host {
        fn new() -> Self {
            let mut world = WorldState::new(2).unwrap();
            let inspected_zone = world
                .add_zone(ZoneSpec {
                    kind: ZONE_KIND,
                    owner: Some(SeatId::default()),
                    ..ZoneSpec::default()
                })
                .unwrap();
            Self {
                world,
                inspected_zone,
                looked: Vec::new(),
                following_instructions: 0,
            }
        }

        fn add(&mut self) -> EntityRef {
            let zone = self.inspected_zone;
            let slot = self.world.members(zone).unwrap().len() as u16;
            let entity = self
                .world
                .add_entity(EntityState::default(), Location { zone, slot })
                .unwrap();
            self.world.bind_entity(entity).unwrap()
        }

        fn members(&self) -> &[EntityId] {
            self.world.members(self.inspected_zone).unwrap()
        }
    }

    impl ExprHost for Host {
        fn entities(&self) -> Vec<EntityRef> {
            self.world
                .entities()
                .map(|(entity, state)| EntityRef {
                    entity,
                    incarnation: state.incarnation,
                })
                .collect()
        }

        fn zone(&self, kind: u32, owner: Option<SeatId>) -> Option<ZoneId> {
            let zone = self.world.zone(self.inspected_zone)?;
            (u32::from(zone.kind) == kind && zone.owner == owner).then_some(self.inspected_zone)
        }
    }

    impl VmHost for Host {
        fn emit(
            &mut self,
            _origin: Origin,
            intent: VmIntent,
        ) -> Result<HostStep<VmOutcome>, VmError> {
            match intent {
                VmIntent::InspectTop { player, zone } => {
                    let Some(inspected) = TopInspection::begin(&self.world, player, zone)? else {
                        return Ok(done(None));
                    };
                    self.looked.push((inspected.player(), inspected.card()));
                    Ok(HostStep::NeedChoice {
                        request: inspected.request(),
                        payload: inspected.payload(),
                    })
                }
                VmIntent::Draw { count: 1, .. } => {
                    self.following_instructions += 1;
                    Ok(done(None))
                }
                _ => unreachable!(),
            }
        }

        fn resume_intent(
            &mut self,
            _origin: Origin,
            payload: ResumePayload,
            answer: &ChoiceAnswer,
        ) -> Result<HostStep<VmOutcome>, VmError> {
            let inspected = TopInspection::from_payload(payload).ok_or(VmError::InvalidChoice)?;
            match inspected.choose(&self.world, answer)? {
                TopInspectionDecision::Keep => Ok(done(None)),
                TopInspectionDecision::MoveToBottom => {
                    let zone = inspected.zone();
                    let slot = (self.members().len() - 1) as u16;
                    self.world
                        .move_entity(
                            inspected.card().entity,
                            Location { zone, slot },
                            IncarnationChange::Preserve,
                        )
                        .unwrap();
                    Ok(done(Some(zone)))
                }
            }
        }
    }

    fn done(destination: Option<ZoneId>) -> HostStep<VmOutcome> {
        HostStep::Complete(VmOutcome {
            status: OutcomeStatus::Applied,
            actual_count: i32::from(destination.is_some()),
            excess: 0,
            destination,
            lki: None,
        })
    }

    fn program() -> PackBytes {
        let mut body = Body::default();
        let actor = body.node("actor", &[]);
        let zone = body.node("owned", &[("zone", CellValue::Symbol(0)), ("owner", actor)]);
        let inspect = body.node("inspect_top", &[("player", actor), ("zone", zone)]);
        let inspect = body.instruction(
            Opcode::EmitIntent,
            &[("intent", inspect), ("bind", CellValue::Null)],
        );
        let count = body.constant(1);
        let draw = body.node("draw", &[("player", actor), ("count", count)]);
        let draw = body.instruction(
            Opcode::EmitIntent,
            &[("intent", draw), ("bind", CellValue::Null)],
        );
        let root = body.root([inspect, draw]);
        packed(
            vec![(body, root, SlotKind::Effect, None)],
            &["fixture", "zone", "ordered_zone"],
            vec![SchemaSymbol {
                id: u32::from(ZONE_KIND),
                kind: 1,
                name: 2,
                arg_kinds: Vec::new(),
            }],
        )
    }

    fn origin() -> Origin {
        Origin {
            actor: SeatId::default(),
            source: EntityRef {
                entity: EntityId(0),
                incarnation: Incarnation(0),
            },
            chain_item: None,
        }
    }

    #[test]
    fn archived_inspection_can_keep_or_move_after_snapshot() {
        let bytes = program();
        let view = read_pack(&bytes).unwrap();
        for move_to_bottom in [false, true] {
            let mut host = Host::new();
            let first = host.add();
            let second = host.add();
            let third = host.add();
            let mut vm = Vm::new(
                view.body,
                CardDefId(0),
                0,
                origin(),
                TargetBindings::new(),
                Vec::new(),
            )
            .unwrap();
            let Progress::NeedChoice(ballot) = vm.advance(&mut host, 100).unwrap() else {
                panic!("expected a private top inspection");
            };
            assert_eq!(ballot.request.player, origin().actor);
            assert_eq!(
                ballot.request.kind,
                ChoiceKind::Entities {
                    candidates: vec![first],
                    min: 0,
                    max: 1,
                    visibility: SelectionVisibility::PrivateSearch,
                },
            );
            assert_eq!(host.looked, [(origin().actor, first)]);
            assert_eq!(host.following_instructions, 0);

            let mut vm = Vm::restore(&view, &vm.snapshot(&view).unwrap()).unwrap();
            let answer = ChoiceAnswer::Entities(if move_to_bottom {
                vec![first]
            } else {
                Vec::new()
            });
            assert!(matches!(
                vm.resume(&mut host, ballot.ticket, SeatId::new(1).unwrap(), &answer),
                Err(VmError::InvalidChoice)
            ));
            vm.resume(&mut host, ballot.ticket, origin().actor, &answer)
                .unwrap();
            assert_eq!(
                vm.advance(&mut host, 100).unwrap(),
                Progress::Complete(None)
            );
            let order = if move_to_bottom {
                [second, third, first]
            } else {
                [first, second, third]
            };
            assert_eq!(host.members(), order.map(|item| item.entity));
            assert_eq!(host.looked, [(origin().actor, first)]);
            assert_eq!(host.following_instructions, 1);
        }
    }

    #[test]
    fn an_empty_zone_skips_and_a_changed_top_invalidates_even_keep() {
        let bytes = program();
        let view = read_pack(&bytes).unwrap();
        let mut host = Host::new();
        let mut vm = Vm::new(
            view.body,
            CardDefId(0),
            0,
            origin(),
            TargetBindings::new(),
            Vec::new(),
        )
        .unwrap();
        assert_eq!(
            vm.advance(&mut host, 100).unwrap(),
            Progress::Complete(None)
        );
        assert!(host.looked.is_empty());
        assert_eq!(host.following_instructions, 1);

        let first = host.add();
        let second = host.add();
        let zone = host.inspected_zone;
        let pending = TopInspection::begin(&host.world, origin().actor, zone)
            .unwrap()
            .unwrap();
        let payload = pending.payload();
        assert_eq!(TopInspection::from_payload(payload), Some(pending));
        let mut corrupted = payload;
        corrupted.0[INSPECTION_SIZE] = 1;
        assert!(TopInspection::from_payload(corrupted).is_none());

        assert!(matches!(
            TopInspection::begin(&host.world, SeatId::new(1).unwrap(), zone),
            Err(VmError::HostFailure(_))
        ));
        host.world
            .move_entity(
                second.entity,
                Location { zone, slot: 0 },
                IncarnationChange::Preserve,
            )
            .unwrap();
        for answer in [Vec::new(), vec![first]] {
            assert!(matches!(
                pending.choose(&host.world, &ChoiceAnswer::Entities(answer)),
                Err(VmError::InvalidChoice)
            ));
        }
        assert_eq!(host.members(), [second.entity, first.entity]);
    }
}
