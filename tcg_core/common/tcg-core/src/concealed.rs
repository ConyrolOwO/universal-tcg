//! Private placements whose later delivery uses the normal payment transaction.

use std::{collections::BTreeMap, fmt};

use crate::{
    EntityId, EntityRef, Incarnation, SeatId, SeatMask, WorldState, ZONE_CAPACITY, ZoneId,
    play::{
        Delivery, PaidPlay, PaymentContext, PaymentReceipt, PlayError, PlayPolicy, PlayRequest,
        ResourcePools, play, quote_play,
    },
};

const MAGIC: &[u8; 8] = b"TCGCNV\0\x01";
const RECORD_SIZE: usize = 17;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Placement {
    pub locked_zone: ZoneId,
    pub turn: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ConcealedRecord {
    pub actor: SeatId,
    pub source: EntityRef,
    pub private_zone: ZoneId,
    pub placement: Placement,
}

/// The host supplies its current control, window and destination policy.
pub struct Reveal<'a> {
    pub turn: u64,
    pub eligible: &'a dyn Fn(&WorldState, &ConcealedRecord) -> bool,
}

#[derive(Debug, Eq, PartialEq)]
pub struct PaidPlacement {
    pub record: ConcealedRecord,
    pub receipt: PaymentReceipt,
}

#[derive(Debug, Eq, PartialEq)]
pub struct RevealedPlay {
    pub record: ConcealedRecord,
    pub paid: PaidPlay,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ConcealedError {
    Play(PlayError),
    ConcealDelivery,
    RevealDelivery,
    PrivateZone(ZoneId),
    LockedZone(ZoneId),
    Occupied(ZoneId),
    MissingPlacement,
    TooEarly,
    Ineligible,
    InvalidCheckpoint,
}

impl fmt::Display for ConcealedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Play(error) => error.fmt(f),
            Self::ConcealDelivery => f.write_str("concealment needs a private placement delivery"),
            Self::RevealDelivery => f.write_str("revealing requires a different public zone"),
            Self::PrivateZone(zone) => write!(f, "zone {} is not private to the actor", zone.0),
            Self::LockedZone(zone) => write!(f, "invalid locked zone {}", zone.0),
            Self::Occupied(zone) => write!(f, "concealment zone {} is occupied", zone.0),
            Self::MissingPlacement => f.write_str("no matching concealed placement"),
            Self::TooEarly => f.write_str("the placement can first be revealed on a later turn"),
            Self::Ineligible => f.write_str("the placement cannot be revealed in this state"),
            Self::InvalidCheckpoint => f.write_str("invalid concealed placement checkpoint"),
        }
    }
}

impl std::error::Error for ConcealedError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Play(error) => Some(error),
            _ => None,
        }
    }
}

impl From<PlayError> for ConcealedError {
    fn from(error: PlayError) -> Self {
        Self::Play(error)
    }
}

/// The trusted match state owns this ledger. Project zones and aliases through
/// observation and only use `record` when serving the authenticated seat.
#[derive(Clone, Default, Eq, PartialEq)]
pub struct ConcealedLedger {
    records: BTreeMap<ZoneId, ConcealedRecord>,
}

impl ConcealedLedger {
    pub fn record(
        &self,
        world: &WorldState,
        viewer: SeatId,
        private_zone: ZoneId,
    ) -> Option<ConcealedRecord> {
        self.records
            .get(&private_zone)
            .copied()
            .filter(|record| record.actor == viewer && record.is_current(world))
    }

    pub fn quote_conceal(
        &self,
        world: &mut WorldState,
        pools: &mut ResourcePools,
        policy: &impl PlayPolicy,
        request: &PlayRequest,
        placement: Placement,
    ) -> Result<PaymentReceipt, ConcealedError> {
        let slot = self.conceal_slot(world, request, placement)?;
        Ok(quote_play(world, pools, &slot.guard(policy), request)?)
    }

    /// Commit fees and placement together. The result is private to the actor.
    pub fn conceal(
        &mut self,
        world: &mut WorldState,
        pools: &mut ResourcePools,
        policy: &impl PlayPolicy,
        request: &PlayRequest,
        placement: Placement,
    ) -> Result<PaidPlacement, ConcealedError> {
        let slot = self.conceal_slot(world, request, placement)?;
        let paid = play(world, pools, &slot.guard(policy), request)?;
        let record = ConcealedRecord {
            actor: paid.actor,
            source: paid.source,
            private_zone: slot.zone,
            placement,
        };
        self.records.insert(slot.zone, record);
        Ok(PaidPlacement {
            record,
            receipt: paid.receipt,
        })
    }

    pub fn quote_reveal(
        &self,
        world: &mut WorldState,
        pools: &mut ResourcePools,
        policy: &impl PlayPolicy,
        request: &PlayRequest,
        reveal: Reveal<'_>,
    ) -> Result<PaymentReceipt, ConcealedError> {
        let record = self.reveal_record(world, request, reveal)?;
        Ok(quote_play(
            world,
            pools,
            &record.slot().guard(policy),
            request,
        )?)
    }

    /// The host receives the locked zone for final placement or target rechecks.
    /// Failed attempts leave the placement and its visibility intact.
    pub fn reveal(
        &mut self,
        world: &mut WorldState,
        pools: &mut ResourcePools,
        policy: &impl PlayPolicy,
        request: &PlayRequest,
        reveal: Reveal<'_>,
    ) -> Result<RevealedPlay, ConcealedError> {
        let record = self.reveal_record(world, request, reveal)?;
        let paid = play(world, pools, &record.slot().guard(policy), request)?;
        self.records.remove(&record.private_zone);
        Ok(RevealedPlay { record, paid })
    }

    /// Call after host-driven moves such as removal from a placement zone.
    pub fn prune_invalidated(&mut self, world: &WorldState) {
        self.records.retain(|_, record| record.is_current(world));
    }

    fn conceal_slot(
        &self,
        world: &WorldState,
        request: &PlayRequest,
        placement: Placement,
    ) -> Result<ProtectedSlot, ConcealedError> {
        let Delivery::Immediate { zone: Some(zone) } = request.grant.delivery else {
            return Err(ConcealedError::ConcealDelivery);
        };
        if !request.targets.is_empty() || !request.modes.is_empty() {
            return Err(ConcealedError::ConcealDelivery);
        }
        if !private_to(world, zone, request.actor) {
            return Err(ConcealedError::PrivateZone(zone));
        }
        if placement.locked_zone == zone || world.zone(placement.locked_zone).is_none() {
            return Err(ConcealedError::LockedZone(placement.locked_zone));
        }
        let slot = ProtectedSlot { zone, member: None };
        if self.records.contains_key(&zone) || !slot.matches(world) {
            return Err(ConcealedError::Occupied(zone));
        }
        Ok(slot)
    }

    fn reveal_record(
        &self,
        world: &WorldState,
        request: &PlayRequest,
        reveal: Reveal<'_>,
    ) -> Result<ConcealedRecord, ConcealedError> {
        let record = world
            .locate(request.source.entity)
            .and_then(|location| self.record(world, request.actor, location.zone))
            .filter(|record| record.source == request.source)
            .ok_or(ConcealedError::MissingPlacement)?;
        if reveal.turn <= record.placement.turn {
            return Err(ConcealedError::TooEarly);
        }
        let destination = match request.grant.delivery {
            Delivery::Immediate { zone: Some(zone) } | Delivery::Queued { zone } => zone,
            _ => return Err(ConcealedError::RevealDelivery),
        };
        let everyone = ((1u16 << world.seat_count()) - 1) as u8;
        if destination == record.private_zone
            || !world
                .zone(destination)
                .is_some_and(|zone| zone.visible_to.bits() == everyone)
        {
            return Err(ConcealedError::RevealDelivery);
        }
        if !(reveal.eligible)(world, &record) {
            return Err(ConcealedError::Ineligible);
        }
        Ok(record)
    }

    /// Encode the private extension in zone order. The outer checkpoint binds
    /// these bytes to the world and rules pack.
    pub fn encode_checkpoint(&self, world: &WorldState) -> Result<Vec<u8>, ConcealedError> {
        let mut output = Vec::with_capacity(MAGIC.len() + 1 + self.records.len() * RECORD_SIZE);
        output.extend(MAGIC);
        output.push(self.records.len() as u8);
        for record in self.records.values() {
            if !record.is_current(world) {
                return Err(ConcealedError::InvalidCheckpoint);
            }
            output.push(record.private_zone.0);
            output.push(record.actor.index());
            output.push(record.placement.locked_zone.0);
            output.extend(record.source.entity.0.to_le_bytes());
            output.extend(record.source.incarnation.0.to_le_bytes());
            output.extend(record.placement.turn.to_le_bytes());
        }
        Ok(output)
    }

    pub fn restore_checkpoint(world: &WorldState, bytes: &[u8]) -> Result<Self, ConcealedError> {
        let Some((&count, body)) = bytes
            .strip_prefix(MAGIC)
            .and_then(|bytes| bytes.split_first())
        else {
            return Err(ConcealedError::InvalidCheckpoint);
        };
        let count = usize::from(count);
        if count > ZONE_CAPACITY || body.len() != count * RECORD_SIZE {
            return Err(ConcealedError::InvalidCheckpoint);
        }
        let mut ledger = Self::default();
        for &[
            zone,
            seat,
            locked,
            id0,
            id1,
            i0,
            i1,
            i2,
            i3,
            t0,
            t1,
            t2,
            t3,
            t4,
            t5,
            t6,
            t7,
        ] in body.as_chunks::<RECORD_SIZE>().0
        {
            let actor = SeatId::new(seat).ok_or(ConcealedError::InvalidCheckpoint)?;
            let private_zone = ZoneId(zone);
            let record = ConcealedRecord {
                actor,
                private_zone,
                source: EntityRef {
                    entity: EntityId(u16::from_le_bytes([id0, id1])),
                    incarnation: Incarnation(u32::from_le_bytes([i0, i1, i2, i3])),
                },
                placement: Placement {
                    locked_zone: ZoneId(locked),
                    turn: u64::from_le_bytes([t0, t1, t2, t3, t4, t5, t6, t7]),
                },
            };
            if !record.is_current(world)
                || ledger
                    .records
                    .last_key_value()
                    .is_some_and(|(last, _)| *last >= private_zone)
            {
                return Err(ConcealedError::InvalidCheckpoint);
            }
            ledger.records.insert(private_zone, record);
        }
        Ok(ledger)
    }
}

impl ConcealedRecord {
    fn slot(self) -> ProtectedSlot {
        ProtectedSlot {
            zone: self.private_zone,
            member: Some(self.source.entity),
        }
    }

    fn is_current(self, world: &WorldState) -> bool {
        private_to(world, self.private_zone, self.actor)
            && self.placement.locked_zone != self.private_zone
            && world.zone(self.placement.locked_zone).is_some()
            && world.resolve_entity(self.source).is_some()
            && self.slot().matches(world)
    }
}

fn private_to(world: &WorldState, zone: ZoneId, actor: SeatId) -> bool {
    world
        .zone(zone)
        .is_some_and(|zone| zone.owner == Some(actor) && zone.visible_to == SeatMask::one(actor))
}

#[derive(Clone, Copy)]
struct ProtectedSlot {
    zone: ZoneId,
    member: Option<EntityId>,
}

impl ProtectedSlot {
    fn matches(self, world: &WorldState) -> bool {
        world.members(self.zone) == Some(self.member.as_slice())
    }

    fn guard<P>(self, policy: &P) -> GuardedPolicy<'_, P> {
        GuardedPolicy { policy, slot: self }
    }
}

// A payment can move objects before delivery. Check the private slot inside
// each mutating callback so even a conflicting payment is rolled back by play.
struct GuardedPolicy<'a, P> {
    policy: &'a P,
    slot: ProtectedSlot,
}

impl<P: PlayPolicy> PlayPolicy for GuardedPolicy<'_, P> {
    fn timing_allows(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        timing: u16,
    ) -> bool {
        self.policy.timing_allows(world, actor, source, timing)
    }

    fn modes_allow(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        modes: &[u16],
    ) -> bool {
        self.policy.modes_allow(world, actor, source, modes)
    }

    fn matches_target(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        filter: u32,
        target: EntityRef,
    ) -> bool {
        self.policy
            .matches_target(world, actor, source, filter, target)
    }

    fn matches_group(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        constraint: u32,
        targets: &[EntityRef],
    ) -> bool {
        self.policy
            .matches_group(world, actor, source, constraint, targets)
    }

    fn pay_objects(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        action: u16,
        choices: &[EntityRef],
    ) -> Result<(), PlayError> {
        self.policy.pay_objects(context, actor, action, choices)?;
        self.slot
            .matches(context.world())
            .then_some(())
            .ok_or(PlayError::Origin)
    }

    fn produce(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        ability: u16,
        source: EntityRef,
    ) -> Result<(), PlayError> {
        self.policy.produce(context, actor, ability, source)?;
        self.slot
            .matches(context.world())
            .then_some(())
            .ok_or(PlayError::Origin)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        EntityState, IncarnationChange, Location, ZoneSpec,
        observation::entity_visible_to,
        play::{CostBundle, Payment, PlayGrant, ResourceId, TargetSelection, TargetSpec},
    };

    const FEE: ResourceId = ResourceId(0);

    struct Setup {
        world: WorldState,
        pools: ResourcePools,
        actor: SeatId,
        source: EntityRef,
        extra: EntityRef,
        concealed: ZoneId,
        arrival: ZoneId,
        queue: ZoneId,
    }

    impl Setup {
        fn new() -> Self {
            let mut world = WorldState::new(2).unwrap();
            let actor = SeatId::default();
            let private = ZoneSpec {
                owner: Some(actor),
                visible_to: SeatMask::one(actor),
                ..ZoneSpec::default()
            };
            let public = ZoneSpec {
                visible_to: SeatMask::from_bits(3),
                ..ZoneSpec::default()
            };
            let origin = world.add_zone(ZoneSpec { kind: 1, ..private }).unwrap();
            let concealed = world.add_zone(ZoneSpec { kind: 2, ..private }).unwrap();
            let arrival = world.add_zone(ZoneSpec { kind: 3, ..public }).unwrap();
            let queue = world.add_zone(ZoneSpec { kind: 4, ..public }).unwrap();
            let mut add = |slot| {
                let id = world
                    .add_entity(EntityState::default(), Location { zone: origin, slot })
                    .unwrap();
                world.bind_entity(id).unwrap()
            };
            let source = add(0);
            let extra = add(1);
            let mut pools = ResourcePools::default();
            pools.set(actor, FEE, 3).unwrap();
            Self {
                world,
                pools,
                actor,
                source,
                extra,
                concealed,
                arrival,
                queue,
            }
        }

        fn placement(&self) -> Placement {
            Placement {
                locked_zone: self.arrival,
                turn: 4,
            }
        }

        fn hide(&self) -> PlayRequest {
            self.request(
                self.source,
                1,
                Delivery::Immediate {
                    zone: Some(self.concealed),
                },
                1,
            )
        }

        fn flip(&self, source: EntityRef, fee: u32) -> PlayRequest {
            self.request(source, 2, Delivery::Queued { zone: self.queue }, fee)
        }

        fn request(
            &self,
            source: EntityRef,
            origin: u8,
            delivery: Delivery,
            fee: u32,
        ) -> PlayRequest {
            PlayRequest {
                actor: self.actor,
                source,
                grant: PlayGrant {
                    origin_kinds: vec![origin],
                    timing: 9,
                    delivery,
                },
                modes: Vec::new(),
                targets: Vec::new(),
                costs: CostBundle {
                    stages: vec![vec![Payment::Spend {
                        payer: self.actor,
                        resource: FEE,
                        amount: fee,
                    }]],
                },
            }
        }
    }

    #[derive(Default)]
    struct Policy {
        move_payment_to: Option<ZoneId>,
        target_zone: Option<ZoneId>,
    }

    impl PlayPolicy for Policy {
        fn timing_allows(&self, _: &WorldState, _: SeatId, _: EntityRef, timing: u16) -> bool {
            timing == 9
        }
        fn modes_allow(&self, _: &WorldState, _: SeatId, _: EntityRef, _: &[u16]) -> bool {
            true
        }
        fn matches_target(
            &self,
            world: &WorldState,
            _: SeatId,
            _: EntityRef,
            _: u32,
            target: EntityRef,
        ) -> bool {
            world
                .locate(target.entity)
                .is_some_and(|location| Some(location.zone) == self.target_zone)
        }
        fn matches_group(
            &self,
            _: &WorldState,
            _: SeatId,
            _: EntityRef,
            _: u32,
            _: &[EntityRef],
        ) -> bool {
            true
        }
        fn produce(
            &self,
            context: &mut PaymentContext<'_>,
            _: SeatId,
            ability: u16,
            source: EntityRef,
        ) -> Result<(), PlayError> {
            let zone = self
                .move_payment_to
                .ok_or(PlayError::UnsupportedPayment(ability))?;
            context.move_to_end(source, zone)?;
            Ok(())
        }
    }

    #[test]
    fn placement_quote_and_commit_bind_the_new_private_object_once() {
        let mut setup = Setup::new();
        let mut ledger = ConcealedLedger::default();
        let policy = Policy::default();
        let request = setup.hide();
        let placement = setup.placement();
        let quote = ledger
            .quote_conceal(
                &mut setup.world,
                &mut setup.pools,
                &policy,
                &request,
                placement,
            )
            .unwrap();
        assert_eq!(quote.spent_amount(setup.actor, FEE), 1);
        assert_eq!(setup.pools.amount(setup.actor, FEE), Some(3));
        assert!(
            ledger
                .record(&setup.world, setup.actor, setup.concealed)
                .is_none()
        );

        let paid = ledger
            .conceal(
                &mut setup.world,
                &mut setup.pools,
                &policy,
                &request,
                placement,
            )
            .unwrap();
        let record = ledger
            .record(&setup.world, setup.actor, setup.concealed)
            .unwrap();
        assert_eq!(record, paid.record);
        assert_eq!(paid.receipt, quote);
        assert_eq!(record.placement, placement);
        assert_ne!(record.source, setup.source);
        let opponent = SeatId::new(1).unwrap();
        assert!(
            ledger
                .record(&setup.world, opponent, setup.concealed)
                .is_none()
        );
        assert!(!entity_visible_to(
            &setup.world,
            opponent,
            record.source,
            |_, _, _, _| None
        ));
        assert_eq!(setup.pools.amount(setup.actor, FEE), Some(2));
        assert_eq!(
            ledger.quote_conceal(
                &mut setup.world,
                &mut setup.pools,
                &policy,
                &request,
                placement
            ),
            Err(ConcealedError::Occupied(setup.concealed))
        );
    }

    #[test]
    fn reveal_rechecks_timing_target_payment_and_keeps_failures_private() {
        let mut setup = Setup::new();
        let mut ledger = ConcealedLedger::default();
        let policy = Policy {
            target_zone: Some(setup.arrival),
            ..Policy::default()
        };
        let hide = setup.hide();
        let placement = setup.placement();
        let paid = ledger
            .conceal(
                &mut setup.world,
                &mut setup.pools,
                &policy,
                &hide,
                placement,
            )
            .unwrap();
        let permit = |_: &WorldState, record: &ConcealedRecord| record.placement == placement;
        let mut flip = setup.flip(paid.record.source, 3);
        assert_eq!(
            ledger.quote_reveal(
                &mut setup.world,
                &mut setup.pools,
                &policy,
                &flip,
                Reveal {
                    turn: 4,
                    eligible: &permit
                }
            ),
            Err(ConcealedError::TooEarly)
        );
        assert_eq!(
            ledger.reveal(
                &mut setup.world,
                &mut setup.pools,
                &policy,
                &flip,
                Reveal {
                    turn: 5,
                    eligible: &|_, _| false
                }
            ),
            Err(ConcealedError::Ineligible)
        );
        flip.targets.push(TargetSelection {
            spec: TargetSpec {
                count: [1, 1],
                filter: 1,
                group_constraint: None,
            },
            objects: vec![setup.extra],
        });
        assert_eq!(
            ledger.reveal(
                &mut setup.world,
                &mut setup.pools,
                &policy,
                &flip,
                Reveal {
                    turn: 5,
                    eligible: &permit
                }
            ),
            Err(PlayError::IllegalTarget(setup.extra).into())
        );
        flip.targets.clear();
        assert!(matches!(
            ledger.reveal(
                &mut setup.world,
                &mut setup.pools,
                &policy,
                &flip,
                Reveal {
                    turn: 5,
                    eligible: &permit
                }
            ),
            Err(ConcealedError::Play(PlayError::InsufficientResource { .. }))
        ));
        assert_eq!(setup.pools.amount(setup.actor, FEE), Some(2));
        assert_eq!(
            ledger
                .record(&setup.world, setup.actor, setup.concealed)
                .unwrap()
                .source,
            paid.record.source
        );

        let flip = setup.flip(paid.record.source, 1);
        let quote = ledger
            .quote_reveal(
                &mut setup.world,
                &mut setup.pools,
                &policy,
                &flip,
                Reveal {
                    turn: 5,
                    eligible: &permit,
                },
            )
            .unwrap();
        assert_eq!(setup.pools.amount(setup.actor, FEE), Some(2));
        let revealed = ledger
            .reveal(
                &mut setup.world,
                &mut setup.pools,
                &policy,
                &flip,
                Reveal {
                    turn: 5,
                    eligible: &permit,
                },
            )
            .unwrap();
        assert_eq!(revealed.record.placement, placement);
        assert_eq!(revealed.paid.receipt, quote);
        assert_eq!(setup.pools.amount(setup.actor, FEE), Some(1));
        assert_eq!(
            setup
                .world
                .locate(revealed.paid.source.entity)
                .unwrap()
                .zone,
            setup.queue
        );
        assert!(
            ledger
                .record(&setup.world, setup.actor, setup.concealed)
                .is_none()
        );
    }

    #[test]
    fn a_payment_cannot_occupy_the_slot_and_pass_the_transaction() {
        let mut setup = Setup::new();
        let mut ledger = ConcealedLedger::default();
        let mut request = setup.hide();
        let placement = setup.placement();
        let policy = Policy {
            move_payment_to: Some(setup.concealed),
            ..Policy::default()
        };
        request.costs.stages[0].push(Payment::Produce {
            ability: 1,
            source: setup.extra,
        });
        assert_eq!(
            ledger.conceal(
                &mut setup.world,
                &mut setup.pools,
                &policy,
                &request,
                placement
            ),
            Err(PlayError::Origin.into())
        );
        assert!(setup.world.members(setup.concealed).unwrap().is_empty());
        assert!(setup.world.resolve_entity(setup.extra).is_some());
        assert_eq!(setup.pools.amount(setup.actor, FEE), Some(3));
        assert!(
            ledger
                .record(&setup.world, setup.actor, setup.concealed)
                .is_none()
        );
    }

    #[test]
    fn checkpoint_round_trip_rejects_corrupt_or_departed_placements() {
        let mut setup = Setup::new();
        let mut ledger = ConcealedLedger::default();
        let policy = Policy::default();
        let request = setup.hide();
        let placement = setup.placement();
        let paid = ledger
            .conceal(
                &mut setup.world,
                &mut setup.pools,
                &policy,
                &request,
                placement,
            )
            .unwrap();
        let bytes = ledger.encode_checkpoint(&setup.world).unwrap();
        let restored = ConcealedLedger::restore_checkpoint(&setup.world, &bytes).unwrap();
        assert!(restored == ledger);
        assert!(
            ConcealedLedger::restore_checkpoint(&setup.world, &bytes[..bytes.len() - 1]).is_err()
        );
        let mut corrupt = bytes.clone();
        corrupt[MAGIC.len() + 2] = SeatId::new(1).unwrap().index();
        assert!(ConcealedLedger::restore_checkpoint(&setup.world, &corrupt).is_err());

        setup
            .world
            .move_entity(
                paid.record.source.entity,
                Location {
                    zone: setup.queue,
                    slot: 0,
                },
                IncarnationChange::Advance,
            )
            .unwrap();
        setup
            .world
            .move_entity(
                paid.record.source.entity,
                Location {
                    zone: setup.concealed,
                    slot: 0,
                },
                IncarnationChange::Advance,
            )
            .unwrap();
        assert!(ConcealedLedger::restore_checkpoint(&setup.world, &bytes).is_err());
        assert!(
            ledger
                .record(&setup.world, setup.actor, setup.concealed)
                .is_none()
        );
        ledger.prune_invalidated(&setup.world);
        assert_eq!(
            ledger.encode_checkpoint(&setup.world).unwrap().len(),
            MAGIC.len() + 1
        );
    }
}
