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

pub(crate) use reveal::{
    FACE_UP, REVEAL_PAYMENT_FILTER, RevealRoute, apply_reveal_payment, reveal_payment,
};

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

#[derive(Clone, Copy)]
struct CoverSpec {
    private_kind: u8,
    locked_kind: u8,
    origin_kinds: [u8; 4],
    origin_len: u8,
}

impl CoverSpec {
    #[inline]
    fn has_origin(self, origin: u8) -> bool {
        self.origin_kinds[..usize::from(self.origin_len)].contains(&origin)
    }
}

#[derive(Clone, Copy)]
pub(super) struct RevealSpec {
    pub(super) kind: crate::deployment::DeploymentKind,
    pub(super) private_kind: u8,
    pub(super) locked_kind: u8,
    pub(super) reveal_timing: u16,
}

#[derive(Clone)]
pub(crate) struct HiddenTemplate {
    timing: u16,
    keyword: Option<u32>,
    cover_specs: std::sync::Arc<[Option<CoverSpec>]>,
    reveal_specs: std::sync::Arc<[Option<RevealSpec>]>,
}

impl HiddenTemplate {
    pub(crate) fn from_pack(pack: &ArchivedGamePack, runes: &RuneRules) -> Result<Self, HideError> {
        let timing = pack_symbol(pack, "timing", "own_main_priority")
            .and_then(|id| u16::try_from(id).ok())
            .ok_or(HideError::MissingSymbol("own_main_priority"))?;
        let keyword = pack_symbol(pack, "keyword", "Hidden");
        let unit_type = pack_symbol(pack, "card_type", "unit");
        let gear_type = pack_symbol(pack, "card_type", "gear");
        let mut cover_specs = vec![None; pack.cards.len()];
        let mut reveal_specs = vec![None; pack.cards.len()];
        if let Some(kw) = keyword {
            let domains = RuneDomain::ALL;
            let dummy_ref = EntityRef {
                entity: tcg_core::EntityId(0),
                incarnation: tcg_core::Incarnation(0),
            };
            let dummy_actor = SeatId::new(0).expect("seat 0");
            for (index, card) in pack.cards.iter().enumerate() {
                if !card
                    .keyword_mask
                    .get((kw / 64) as usize)
                    .is_some_and(|word| word.to_native() & (1u64 << (kw % 64)) != 0)
                {
                    continue;
                }
                let def = tcg_core::CardDefId(index as u32);
                let Ok(Some(spec)) = read_play_spec(pack, def) else {
                    continue;
                };
                let Some(concealed) = spec.concealed.as_ref() else {
                    continue;
                };
                if let (Some(ut), Some(gt)) = (unit_type, gear_type) {
                    let is_unit = crate::has_type(card, ut);
                    let is_gear = crate::has_type(card, gt);
                    let perm_kind = match (is_unit, is_gear) {
                        (true, false) => Some(crate::deployment::DeploymentKind::Unit),
                        (false, true) => Some(crate::deployment::DeploymentKind::Gear),
                        _ => None,
                    };
                    if let Some(kind) = perm_kind {
                        let start = card.slots.start.to_native();
                        let len = card.slots.len.to_native();
                        let gear_slots_ok = kind != crate::deployment::DeploymentKind::Gear
                            || crate::deployment::Deployments::check_slots(pack, def, start, len)
                                .is_ok();
                        let slots_ok = pack
                            .bytecode
                            .slots
                            .get(start as usize..(start + len) as usize)
                            .is_some_and(|slots| {
                                !slots.iter().any(|slot| {
                                    matches!(
                                        slot.status,
                                        tcg_pack::ArchivedSlotStatus::Unimplemented
                                    )
                                })
                            });
                        if gear_slots_ok
                            && slots_ok
                            && let tcg_ir::play_spec::TimingRef::Named(t) = concealed.reveal_timing
                            && t.name == "reaction"
                            && let Ok(reveal_timing) = u16::try_from(t.id)
                            && matches!(
                                concealed.reveal_base_cost,
                                tcg_ir::play_spec::CostOverrideRef::Free
                            )
                            && !concealed.reveal_requires_target_candidate
                            && spec.alt_routes.is_empty()
                            && spec.additional_cost.is_none()
                            && spec.repeat_costs.is_empty()
                            && spec.entry_after_cost.is_none()
                            && spec.entry_orientation.is_none()
                            && spec.targets.is_empty()
                            && spec.declared_zone.is_none()
                            && spec.chain_target.is_none()
                            && spec.ordered_pair.is_none()
                            && spec.modes.is_none()
                            && let (Ok(pk), Ok(lk)) = (
                                u8::try_from(concealed.private_zone.id),
                                u8::try_from(concealed.locked_zone.id),
                            )
                        {
                            reveal_specs[index] = Some(RevealSpec {
                                kind,
                                private_kind: pk,
                                locked_kind: lk,
                                reveal_timing,
                            });
                        }
                    }
                }
                let cover_timing = match concealed.cover_timing {
                    tcg_ir::play_spec::TimingRef::Inherit => Some(timing),
                    tcg_ir::play_spec::TimingRef::Named(sym) => u16::try_from(sym.id).ok(),
                    _ => None,
                };
                if cover_timing != Some(timing) {
                    continue;
                }
                let (Ok(private_kind), Ok(locked_kind)) = (
                    u8::try_from(concealed.private_zone.id),
                    u8::try_from(concealed.locked_zone.id),
                ) else {
                    continue;
                };
                let [stage] = concealed.cover_cost.stages.as_slice() else {
                    continue;
                };
                let [
                    PaymentRef::AnyResource {
                        payer: None,
                        resources,
                        amount,
                    },
                ] = stage.payments.as_slice()
                else {
                    continue;
                };
                if resources.len() != domains.len()
                    || !domains.iter().all(|&domain| {
                        resources
                            .iter()
                            .any(|resource| resource.id == u32::from(runes.power(domain).0))
                    })
                {
                    continue;
                }
                let eval = EvalContext {
                    program: spec.program(),
                    pack,
                    host: &CoverFee,
                    registers: &Bindings::new(),
                    inputs: &Bindings::new(),
                    targets: &TargetBindings::new(),
                    actor: dummy_actor,
                    source: dummy_ref,
                };
                if !matches!(eval.int(amount.index), Ok(1)) {
                    continue;
                }
                if concealed.origin_zones.len() > 4 {
                    continue;
                }
                let mut origin_kinds = [0u8; 4];
                let mut ok = true;
                for (i, z) in concealed.origin_zones.iter().enumerate() {
                    if let Ok(k) = u8::try_from(z.id) {
                        origin_kinds[i] = k;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    cover_specs[index] = Some(CoverSpec {
                        private_kind,
                        locked_kind,
                        origin_kinds,
                        origin_len: concealed.origin_zones.len() as u8,
                    });
                }
            }
        }
        Ok(Self {
            timing,
            keyword,
            cover_specs: cover_specs.into(),
            reveal_specs: reveal_specs.into(),
        })
    }
}

#[derive(Clone)]
pub struct HiddenCards<'p> {
    pack: &'p ArchivedGamePack,
    zones: Zones,
    timing: u16,
    keyword: Option<u32>,
    cover_specs: Option<std::sync::Arc<[Option<CoverSpec>]>>,
    reveal_specs: Option<std::sync::Arc<[Option<RevealSpec>]>>,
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
            cover_specs: None,
            reveal_specs: None,
            entries: Vec::new(),
            sequence: 0,
        })
    }

    pub(crate) fn from_template(
        pack: &'p ArchivedGamePack,
        template: &HiddenTemplate,
        zones: Zones,
    ) -> Self {
        Self {
            pack,
            zones,
            timing: template.timing,
            keyword: template.keyword,
            cover_specs: Some(std::sync::Arc::clone(&template.cover_specs)),
            reveal_specs: Some(std::sync::Arc::clone(&template.reveal_specs)),
            entries: Vec::new(),
            sequence: 0,
        }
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
            let Ok((private_zone, _)) = self.available_site(context.world, window, viewer, site)
            else {
                continue;
            };
            if let Some(cover_specs) = &self.cover_specs {
                let price = window.price(site);
                let site_cost = BoxCost {
                    energy: if energy { price } else { 0 },
                    power: PowerRequirement::OneOf {
                        amount: if energy { 0 } else { price },
                        domains: crate::resources::DomainList::ALL,
                    },
                };
                if !context
                    .runes
                    .can_afford_box(context.world, context.pools, viewer, &site_cost)
                {
                    continue;
                }
                let (Some(private_spec), Some(site_spec)) =
                    (context.world.zone(private_zone), context.world.zone(site))
                else {
                    continue;
                };
                let private_kind = private_spec.kind;
                let locked_kind = site_spec.kind;
                for role in [SeatZone::Hand, SeatZone::Champion] {
                    let Some(origin_zone) = self.zones.owned(viewer, role) else {
                        continue;
                    };
                    let Some(origin_kind) = context.world.zone(origin_zone).map(|z| z.kind) else {
                        continue;
                    };
                    let Some(cards) = context.world.members(origin_zone) else {
                        continue;
                    };
                    for &id in cards {
                        let Some(state) = context.world.entity(id) else {
                            continue;
                        };
                        let Some(spec) = cover_specs
                            .get(state.definition.0 as usize)
                            .copied()
                            .flatten()
                        else {
                            continue;
                        };
                        if spec.private_kind == private_kind
                            && spec.locked_kind == locked_kind
                            && spec.has_origin(origin_kind)
                        {
                            let choice = HideChoice {
                                actor: viewer,
                                source: EntityRef {
                                    entity: id,
                                    incarnation: state.incarnation,
                                },
                                site,
                            };
                            options.push(HideOption {
                                choice,
                                power: if energy { 0 } else { price },
                            });
                        }
                    }
                }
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

    pub(crate) fn override_zone_mask(&self) -> u128 {
        self.entries.iter().fold(0u128, |mask, entry| {
            mask | (1u128 << entry.record.private_zone.0)
        })
    }

    pub(crate) fn has_hideable_card(&self, world: &WorldState, actor: SeatId) -> bool {
        let Some(keyword) = self.keyword else {
            return false;
        };
        let word_idx = (keyword / 64) as usize;
        let bit = 1u64 << (keyword % 64);
        for role in [SeatZone::Hand, SeatZone::Champion] {
            let Some(cards) = self
                .zones
                .owned(actor, role)
                .and_then(|zone| world.members(zone))
            else {
                continue;
            };
            for &id in cards {
                let Some(state) = world.entity(id) else {
                    continue;
                };
                if let Some(printed) = self.pack.cards.get(state.definition.0 as usize)
                    && printed
                        .keyword_mask
                        .get(word_idx)
                        .is_some_and(|word| word.to_native() & bit != 0)
                {
                    return true;
                }
            }
        }
        false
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
                        domains: crate::resources::DomainList::from_slice(&domains),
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
