//! Paid facedown placement and its private record at a controlled battlefield.

use std::{fmt, num::NonZeroU32};

use tcg_core::{
    EntityRef, IncarnationChange, Location, SeatId, WorldState, ZoneId, ZoneSpec,
    concealed::{ConcealedRecord, Placement},
    observation::{ObservationCache, OpaqueHandle},
    play::{
        self, Delivery, Payment, PaymentContext, PaymentReceipt, PlayError, PlayPolicy,
        PlayRequest, ResourcePools, TargetSelection, TargetSpec,
    },
};
use tcg_ir::{
    eval::{EvalContext, ExprHost},
    play_spec::{PaymentRef, PlaySpecError, read_play_spec},
    vm::{Bindings, TargetBindings},
};
use tcg_pack::ArchivedGamePack;

use crate::{
    movement::BattlefieldControl,
    pack_symbol,
    priority::{Priority, Timing, Window},
    resources::{BoxCost, PowerRequirement, RuneDomain, RuneRules},
    setup::{SeatZone, Zones},
};

#[path = "hidden/reveal.rs"]
mod reveal;

#[cfg(test)]
pub(crate) use reveal::FACE_UP;
pub(crate) use reveal::{REVEAL_PAYMENT_FILTER, RevealRoute, apply_reveal_payment, reveal_payment};

pub use reveal::{
    HiddenPermanentChoice, HiddenPermanentOption, HiddenUnitChoice, HiddenUnitOption,
    HiddenUnitWindow, RevealUnitError, RevealedPermanent, RevealedUnit,
};

#[cfg(test)]
#[path = "hidden/tests.rs"]
mod tests;

pub const FACE_DOWN: u8 = 2;

const MOVE_FACEDOWN: u16 = 0;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HideChoice {
    pub actor: SeatId,
    pub source: EntityRef,
    pub site: ZoneId,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HideOption {
    pub choice: HideChoice,
    pub power: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HiddenSite {
    pub control: BattlefieldControl,
    pub waive_cost: bool,
    pub capacity: u16,
    pub can_reveal: bool,
}

impl From<BattlefieldControl> for HiddenSite {
    fn from(control: BattlefieldControl) -> Self {
        Self {
            control,
            capacity: 1,
            waive_cost: false,
            can_reveal: true,
        }
    }
}

pub struct HideContext<'a> {
    pub world: &'a mut WorldState,
    pub pools: &'a mut ResourcePools,
    pub runes: &'a RuneRules,
}

pub struct HideWindow<'a, T> {
    pub priority: &'a Priority<T>,
    pub turn: u32,
    pub sites: &'a [HiddenSite],
}

impl<T> HideWindow<'_, T> {
    fn price(&self, site: ZoneId) -> u32 {
        u32::from(
            !self
                .sites
                .iter()
                .any(|entry| entry.control.site == site && entry.waive_cost),
        )
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HiddenBackHandle {
    /// A visible card, such as a chosen Champion, became a back.
    Prior(OpaqueHandle),
    /// The public action introduced a back for a previously untracked card.
    Placed(NonZeroU32),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HiddenBack {
    pub actor: SeatId,
    pub site: ZoneId,
    pub private_zone: ZoneId,
    pub handle: HiddenBackHandle,
}

/// Stable back identity and an optional face for this viewer. The display
/// identity is independent of the observation cache's action handles.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ObservedHiddenCard {
    pub back: HiddenBack,
    pub face: Option<tcg_core::CardDefId>,
}

#[derive(Debug, Eq, PartialEq)]
pub struct HideReceipt {
    pub record: ConcealedRecord,
    pub payment: PaymentReceipt,
}

#[derive(Debug)]
pub enum HideError {
    MissingSymbol(&'static str),
    Timing,
    Source,
    Site,
    Occupied,
    UnavailablePrice,
    Unaffordable,
    SequenceExhausted,
    Spec(PlaySpecError),
    Payment(PlayError),
}

impl fmt::Display for HideError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingSymbol(name) => write!(f, "missing facedown placement symbol {name}"),
            Self::Timing => f.write_str("Hide requires the acting player's open Main window"),
            Self::Source => f.write_str("the selected card cannot hide from its current zone"),
            Self::Site => f.write_str("the acting player does not control this battlefield"),
            Self::Occupied => f.write_str("the facedown zone has reached its current capacity"),
            Self::UnavailablePrice => f.write_str("the archived facedown price is unsupported"),
            Self::Unaffordable => f.write_str("hiding requires one Power of any domain"),
            Self::SequenceExhausted => f.write_str("facedown back handles exhausted"),
            Self::Spec(error) => error.fmt(f),
            Self::Payment(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for HideError {}

impl From<PlaySpecError> for HideError {
    fn from(error: PlaySpecError) -> Self {
        Self::Spec(error)
    }
}

impl From<PlayError> for HideError {
    fn from(error: PlayError) -> Self {
        Self::Payment(error)
    }
}

#[derive(Clone, Copy)]
struct HiddenEntry {
    record: ConcealedRecord,
    back: HiddenBackHandle,
}

#[derive(Clone)]
pub struct HiddenCards<'p> {
    pack: &'p ArchivedGamePack,
    zones: Zones,
    timing: u16,
    keyword: Option<u32>,
    entries: Vec<HiddenEntry>,
    sequence: u32,
}

impl<'p> HiddenCards<'p> {
    pub fn from_pack(pack: &'p ArchivedGamePack, zones: Zones) -> Result<Self, HideError> {
        let timing = pack_symbol(pack, "timing", "own_main_priority")
            .and_then(|id| u16::try_from(id).ok())
            .ok_or(HideError::MissingSymbol("own_main_priority"))?;
        Ok(Self {
            pack,
            zones,
            timing,
            keyword: pack_symbol(pack, "keyword", "Hidden"),
            entries: Vec::new(),
            sequence: 0,
        })
    }

    /// V136 lists sites first, then Hand and chosen Champion in physical order.
    pub fn options<T>(
        &self,
        context: &HideContext<'_>,
        window: &HideWindow<'_, T>,
        viewer: SeatId,
    ) -> Vec<HideOption> {
        self.priced_options(context, window, viewer, false)
    }

    pub(crate) fn priced_options<T>(
        &self,
        context: &HideContext<'_>,
        window: &HideWindow<'_, T>,
        viewer: SeatId,
        energy: bool,
    ) -> Vec<HideOption> {
        if !placement_window(window.priority, viewer) {
            return Vec::new();
        }
        let mut options = Vec::new();
        for site in self.zones.active_battlefields(context.world) {
            if self
                .available_site(context.world, window, viewer, site)
                .is_err()
            {
                continue;
            }
            for role in [SeatZone::Hand, SeatZone::Champion] {
                let Some(cards) = self
                    .zones
                    .owned(viewer, role)
                    .and_then(|zone| context.world.members(zone))
                else {
                    continue;
                };
                for &id in cards {
                    let Some(source) = context.world.bind_entity(id) else {
                        continue;
                    };
                    let choice = HideChoice {
                        actor: viewer,
                        source,
                        site,
                    };
                    if self.plan(context, window, choice, energy).is_ok() {
                        options.push(HideOption {
                            choice,
                            power: if energy { 0 } else { window.price(site) },
                        });
                    }
                }
            }
        }
        options
    }

    pub(crate) fn can_pay_price<T>(
        &self,
        context: &HideContext<'_>,
        window: &HideWindow<'_, T>,
        choice: HideChoice,
        energy: bool,
    ) -> bool {
        self.plan(context, window, choice, energy).is_ok()
    }

    pub fn quote<T>(
        &self,
        context: &HideContext<'_>,
        window: &HideWindow<'_, T>,
        choice: HideChoice,
    ) -> Result<HideOption, HideError> {
        self.plan(context, window, choice, false)?;
        Ok(HideOption {
            choice,
            power: window.price(choice.site),
        })
    }

    /// The trusted observer supplies a preceding alias only if the other seat
    /// could already track this physical card, as with a visible Champion.
    pub fn commit<T>(
        &mut self,
        context: &mut HideContext<'_>,
        window: &HideWindow<'_, T>,
        choice: HideChoice,
        previous_opponent: Option<&ObservationCache>,
    ) -> Result<HideReceipt, HideError> {
        self.commit_priced(context, window, choice, previous_opponent, false)
    }

    pub(crate) fn commit_priced<T>(
        &mut self,
        context: &mut HideContext<'_>,
        window: &HideWindow<'_, T>,
        choice: HideChoice,
        previous_opponent: Option<&ObservationCache>,
        energy: bool,
    ) -> Result<HideReceipt, HideError> {
        let next = self
            .sequence
            .checked_add(1)
            .and_then(NonZeroU32::new)
            .ok_or(HideError::SequenceExhausted)?;
        let (request, policy) = self.plan(context, window, choice, energy)?;
        let back = previous_opponent
            .filter(|observer| observer.observe_view().viewer != choice.actor)
            .and_then(|observer| previous_handle(observer, context.world, choice.source))
            .map_or(HiddenBackHandle::Placed(next), HiddenBackHandle::Prior);
        let paid = play::play(context.world, context.pools, &policy, &request)?;
        let record = ConcealedRecord {
            actor: choice.actor,
            source: paid.source,
            private_zone: policy.private_zone,
            placement: Placement {
                locked_zone: choice.site,
                turn: u64::from(window.turn),
            },
        };
        self.entries.push(HiddenEntry { record, back });
        self.sequence = next.get();
        Ok(HideReceipt {
            record,
            payment: paid.receipt,
        })
    }

    /// Use with the normal observation cache for the face. The opponent's back
    /// is projected separately, without the physical entity or card definition.
    pub fn visibility(
        &self,
        viewer: SeatId,
        entity: EntityRef,
        location: Location,
        _zone: ZoneSpec,
    ) -> Option<bool> {
        self.entries.iter().find_map(|entry| {
            let record = entry.record;
            (record.source == entity && record.private_zone == location.zone)
                .then_some(record.actor == viewer)
        })
    }

    pub fn observed_backs<'a>(
        &'a self,
        world: &'a WorldState,
        viewer: SeatId,
    ) -> impl Iterator<Item = HiddenBack> + 'a {
        self.entries.iter().filter_map(move |entry| {
            let record = entry.record;
            (record.actor != viewer
                && viewer.index() < world.seat_count()
                && current(world, record))
            .then_some(HiddenBack {
                actor: record.actor,
                site: record.placement.locked_zone,
                private_zone: record.private_zone,
                handle: entry.back,
            })
        })
    }

    pub(crate) fn observed_with_faces<'a>(
        &'a self,
        world: &'a WorldState,
        observer: &'a ObservationCache,
        eligible: impl Fn(SeatId, EntityRef, Location, ZoneSpec) -> bool + 'a,
    ) -> impl Iterator<Item = ObservedHiddenCard> + 'a {
        let view = observer.observe_view();
        self.entries.iter().filter_map(move |entry| {
            let record = entry.record;
            if record.actor == view.viewer
                || view.viewer.index() >= world.seat_count()
                || !current(world, record)
            {
                return None;
            }
            let location = world.locate(record.source.entity)?;
            let spec = world.zone(location.zone)?;
            let face = if eligible(view.viewer, record.source, location, spec) {
                view.cards_in(location.zone).and_then(|cards| {
                    cards.iter().find_map(|card| {
                        (observer.resolve_handle(world, card.handle) == Some(record.source))
                            .then_some(card.definition)
                    })
                })
            } else {
                None
            };
            Some(ObservedHiddenCard {
                back: HiddenBack {
                    actor: record.actor,
                    site: record.placement.locked_zone,
                    private_zone: record.private_zone,
                    handle: entry.back,
                },
                face,
            })
        })
    }

    pub fn ready_to_reveal<'a, T>(
        &'a self,
        world: &'a WorldState,
        window: &HideWindow<'a, T>,
        actor: SeatId,
    ) -> impl Iterator<Item = ConcealedRecord> + 'a {
        let reaction = window.priority.allows(actor, Timing::Reaction);
        let sites = window.sites;
        let turn = u64::from(window.turn);
        self.entries.iter().filter_map(move |entry| {
            let record = entry.record;
            (reaction
                && record.actor == actor
                && turn > record.placement.turn
                && current(world, record)
                && sites.iter().any(|site| {
                    site.control.site == record.placement.locked_zone
                        && site.control.controller == Some(actor)
                        && site.can_reveal
                }))
            .then_some(record)
        })
    }

    pub(crate) fn controls_at(&self, world: &WorldState, actor: SeatId, site: ZoneId) -> bool {
        self.entries.iter().any(|entry| {
            entry.record.actor == actor
                && entry.record.placement.locked_zone == site
                && current(world, entry.record)
        })
    }

    pub(crate) fn has_placements(&self, actor: SeatId) -> bool {
        self.entries.iter().any(|entry| entry.record.actor == actor)
    }

    pub(crate) fn has_hidden_cards(&self) -> bool {
        !self.entries.is_empty()
    }

    /// Consume only records whose physical card already left the facedown zone.
    pub fn prune_moved(&mut self, world: &WorldState) {
        self.entries.retain(|entry| current(world, entry.record));
    }

    fn plan<'r, T>(
        &self,
        context: &HideContext<'r>,
        window: &HideWindow<'_, T>,
        choice: HideChoice,
        energy: bool,
    ) -> Result<(PlayRequest, HidePayment<'r>), HideError> {
        let HideChoice {
            actor,
            source,
            site,
        } = choice;
        if !placement_window(window.priority, actor) {
            return Err(HideError::Timing);
        }
        let (private_zone, capacity) = self.available_site(context.world, window, actor, site)?;
        let world = &*context.world;
        let origin = owned_origin(world, self.zones, actor, source).ok_or(HideError::Source)?;
        let definition = world
            .resolve_entity(source)
            .ok_or(HideError::Source)?
            .definition;
        let keyword = self.keyword.ok_or(HideError::Source)?;
        let printed = self
            .pack
            .cards
            .get(definition.0 as usize)
            .ok_or(HideError::Source)?;
        if !printed
            .keyword_mask
            .get((keyword / 64) as usize)
            .is_some_and(|word| word.to_native() & (1u64 << (keyword % 64)) != 0)
        {
            return Err(HideError::Source);
        }
        let spec = read_play_spec(self.pack, definition)?.ok_or(HideError::Source)?;
        let concealed = spec.concealed.as_ref().ok_or(HideError::Source)?;
        let mut grant = concealed.cover_grant(world, private_zone, site, self.timing)?;
        if grant.timing != self.timing || !grant.origin_kinds.contains(&origin) {
            return Err(HideError::Source);
        }
        let [stage] = concealed.cover_cost.stages.as_slice() else {
            return Err(HideError::UnavailablePrice);
        };
        let [
            PaymentRef::AnyResource {
                payer: None,
                resources,
                amount,
            },
        ] = stage.payments.as_slice()
        else {
            return Err(HideError::UnavailablePrice);
        };
        let domains = RuneDomain::ALL;
        if resources.len() != domains.len()
            || !domains.iter().all(|&domain| {
                resources
                    .iter()
                    .any(|resource| resource.id == u32::from(context.runes.power(domain).0))
            })
        {
            return Err(HideError::UnavailablePrice);
        }
        let eval = EvalContext {
            program: spec.program(),
            pack: self.pack,
            host: &CoverFee,
            registers: &Bindings::new(),
            inputs: &Bindings::new(),
            targets: &TargetBindings::new(),
            actor,
            source,
        };
        if !matches!(eval.int(amount.index), Ok(1)) {
            return Err(HideError::UnavailablePrice);
        }
        let mut costs = context
            .runes
            .quote_box_for(
                world,
                context.pools,
                actor,
                &BoxCost {
                    energy: if energy { window.price(site) } else { 0 },
                    power: PowerRequirement::OneOf {
                        amount: if energy { 0 } else { window.price(site) },
                        domains: domains.to_vec(),
                    },
                },
                Some(source),
            )
            .ok_or(HideError::Unaffordable)?;
        // Preserve the actor's existing face alias as a privately tracked
        // placement. Run this movement in the same rollback as the fees.
        costs.stages.push(vec![Payment::Objects {
            action: MOVE_FACEDOWN,
            selection: TargetSelection {
                spec: TargetSpec {
                    count: [1, 1],
                    filter: 0,
                    group_constraint: None,
                },
                objects: vec![source],
            },
        }]);
        grant.delivery = Delivery::Immediate { zone: None };
        let request = PlayRequest {
            actor,
            source,
            grant,
            modes: Vec::new(),
            targets: Vec::new(),
            costs,
        };
        Ok((
            request,
            HidePayment {
                runes: context.runes,
                choice,
                timing: self.timing,
                private_zone,
                capacity,
            },
        ))
    }

    fn available_site<T>(
        &self,
        world: &WorldState,
        window: &HideWindow<'_, T>,
        actor: SeatId,
        site: ZoneId,
    ) -> Result<(ZoneId, usize), HideError> {
        let private = self
            .zones
            .concealed_at(world, site)
            .ok_or(HideError::Site)?;
        let site = window
            .sites
            .iter()
            .find(|entry| entry.control.site == site && entry.control.controller == Some(actor))
            .ok_or(HideError::Site)?;
        let capacity = usize::from(site.capacity);
        if !world
            .members(private)
            .is_some_and(|cards| cards.len() < capacity)
        {
            return Err(HideError::Occupied);
        }
        Ok((private, capacity))
    }
}

pub(crate) fn placement_window<T>(priority: &Priority<T>, viewer: SeatId) -> bool {
    priority.active() == viewer
        && priority.window() == Window::Main(viewer)
        && priority.showdown().is_none()
        && priority.chain().is_empty()
}

pub(crate) fn current(world: &WorldState, record: ConcealedRecord) -> bool {
    world
        .resolve_entity(record.source)
        .is_some_and(|state| state.controller == record.actor && state.orientation == FACE_DOWN)
        && world
            .locate(record.source.entity)
            .is_some_and(|location| location.zone == record.private_zone)
}

fn owned_origin(world: &WorldState, zones: Zones, actor: SeatId, source: EntityRef) -> Option<u8> {
    let card = world.resolve_entity(source)?;
    if card.owner != actor || card.controller != actor {
        return None;
    }
    let origin = world.locate(source.entity)?.zone;
    if ![SeatZone::Hand, SeatZone::Champion]
        .into_iter()
        .any(|role| zones.owned(actor, role) == Some(origin))
    {
        return None;
    }
    world.zone(origin).map(|zone| zone.kind)
}

fn previous_handle(
    cache: &ObservationCache,
    world: &WorldState,
    source: EntityRef,
) -> Option<OpaqueHandle> {
    let location = world.locate(source.entity)?;
    cache
        .observe_view()
        .cards_in(location.zone)?
        .iter()
        .find_map(|card| {
            (cache.resolve_handle(world, card.handle) == Some(source)).then_some(card.handle)
        })
}

struct CoverFee;

impl ExprHost for CoverFee {
    fn entities(&self) -> Vec<EntityRef> {
        Vec::new()
    }
}

struct HidePayment<'a> {
    runes: &'a RuneRules,
    choice: HideChoice,
    timing: u16,
    private_zone: ZoneId,
    capacity: usize,
}

impl PlayPolicy for HidePayment<'_> {
    fn timing_allows(&self, _: &WorldState, actor: SeatId, source: EntityRef, timing: u16) -> bool {
        timing == self.timing && actor == self.choice.actor && source == self.choice.source
    }

    fn modes_allow(&self, _: &WorldState, _: SeatId, _: EntityRef, modes: &[u16]) -> bool {
        modes.is_empty()
    }

    fn matches_target(
        &self,
        _: &WorldState,
        actor: SeatId,
        source: EntityRef,
        filter: u32,
        target: EntityRef,
    ) -> bool {
        actor == self.choice.actor
            && source == self.choice.source
            && filter == 0
            && target == source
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

    fn produce(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        ability: u16,
        source: EntityRef,
    ) -> Result<(), PlayError> {
        self.runes
            .produce(context, actor, ability, source)
            .unwrap_or(Err(PlayError::UnsupportedPayment(ability)))
    }

    fn pay_objects(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        action: u16,
        choices: &[EntityRef],
    ) -> Result<(), PlayError> {
        if action != MOVE_FACEDOWN
            || actor != self.choice.actor
            || choices != [self.choice.source]
            || !context
                .world()
                .members(self.private_zone)
                .is_some_and(|cards| cards.len() < self.capacity)
        {
            return Err(PlayError::IllegalTarget(self.choice.source));
        }
        context.set_orientation(self.choice.source, FACE_DOWN)?;
        context.move_to_end_with(
            self.choice.source,
            self.private_zone,
            IncarnationChange::Preserve,
        )?;
        Ok(())
    }
}
