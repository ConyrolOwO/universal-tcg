//! Reveal and immediately queue an ordinary board card at its original site.

use tcg_core::{CardDefId, play::PlayGrant};
use tcg_ir::play_spec::{CostOverrideRef, TimingRef, completed_play::ReceiptPlacement};
use tcg_pack::ArchivedSlotStatus;

use crate::{
    deployment::{AnnouncedDeployment, DeploymentAcceleration, DeploymentKind, Deployments},
    has_type,
    priority::{ChainId, PriorityError},
};

use super::*;

#[cfg(test)]
#[path = "reveal_tests.rs"]
mod tests;

const REVEAL_OBJECT: u16 = 0;
pub(crate) const FACE_UP: u8 = 3;
pub(crate) const REVEAL_PAYMENT_FILTER: u32 = u32::MAX;

pub(crate) fn reveal_payment(record: ConcealedRecord) -> Payment {
    Payment::Objects {
        action: REVEAL_OBJECT,
        selection: TargetSelection {
            spec: TargetSpec {
                count: [1, 1],
                filter: REVEAL_PAYMENT_FILTER,
                group_constraint: None,
            },
            objects: vec![record.source],
        },
    }
}

pub(crate) fn apply_reveal_payment(
    context: &mut PaymentContext<'_>,
    record: ConcealedRecord,
    actor: SeatId,
    action: u16,
    choices: &[EntityRef],
) -> Result<(), PlayError> {
    if action != REVEAL_OBJECT
        || actor != record.actor
        || choices != [record.source]
        || !current(context.world(), record)
    {
        return Err(PlayError::IllegalTarget(record.source));
    }
    context.set_orientation(record.source, FACE_UP)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HiddenPermanentChoice {
    pub actor: SeatId,
    pub source: EntityRef,
    pub destination: ZoneId,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HiddenPermanentOption {
    pub choice: HiddenPermanentChoice,
    pub acceleration: DeploymentAcceleration,
    pub energy: u32,
    pub power: u32,
}

pub type HiddenUnitChoice = HiddenPermanentChoice;
pub type HiddenUnitOption = HiddenPermanentOption;

pub(crate) enum RevealRoute<'a> {
    Ordinary(DeploymentKind),
    Paid {
        kind: DeploymentKind,
        runes: &'a RuneRules,
        costs: play::CostBundle,
        accelerated: bool,
    },
}

pub struct HiddenUnitWindow<'a> {
    pub turn: u32,
    pub sites: &'a [HiddenSite],
    /// Apply live site and Unit play restrictions before offering a choice.
    pub allows_unit: &'a dyn Fn(&WorldState, HiddenUnitChoice) -> bool,
}

impl HiddenUnitWindow<'_> {
    fn placement<'a, T>(&'a self, priority: &'a Priority<T>) -> HideWindow<'a, T> {
        HideWindow {
            priority,
            turn: self.turn,
            sites: self.sites,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RevealedPermanent {
    pub chain: ChainId,
    pub record: ConcealedRecord,
    pub source: EntityRef,
    pub opponent_back: HiddenBackHandle,
}

pub type RevealedUnit = RevealedPermanent;

#[derive(Debug)]
pub enum RevealUnitError {
    Ineligible,
    Unsupported(CardDefId),
    Priority(PriorityError),
    Spec(PlaySpecError),
    Payment(PlayError),
}

impl fmt::Display for RevealUnitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ineligible => {
                f.write_str("the facedown card cannot be played at the locked site")
            }
            Self::Unsupported(card) => write!(
                f,
                "card {} requires a different facedown declaration",
                card.0
            ),
            Self::Priority(error) => error.fmt(f),
            Self::Spec(error) => error.fmt(f),
            Self::Payment(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for RevealUnitError {}

impl HiddenCards<'_> {
    pub fn unit_options<T>(
        &self,
        world: &WorldState,
        priority: &Priority<T>,
        window: &HiddenUnitWindow<'_>,
        viewer: SeatId,
    ) -> Vec<HiddenUnitOption> {
        self.permanent_options(world, priority, window, viewer, DeploymentKind::Unit, false)
    }

    pub(crate) fn permanent_options<T>(
        &self,
        world: &WorldState,
        priority: &Priority<T>,
        window: &HiddenUnitWindow<'_>,
        viewer: SeatId,
        kind: DeploymentKind,
        any_site: bool,
    ) -> Vec<HiddenPermanentOption> {
        self.ready_to_reveal(world, &window.placement(priority), viewer)
            .flat_map(|record| {
                window.sites.iter().filter_map(move |site| {
                    let choice = HiddenUnitChoice {
                        actor: viewer,
                        source: record.source,
                        destination: site.control.site,
                    };
                    self.permanent_grant(world, window, choice, record, kind, any_site)
                        .ok()?;
                    Some(HiddenUnitOption {
                        choice,
                        acceleration: DeploymentAcceleration::Declined,
                        energy: 0,
                        power: 0,
                    })
                })
            })
            .collect()
    }

    pub fn announce_unit<T: From<AnnouncedDeployment>>(
        &mut self,
        world: &mut WorldState,
        pools: &mut ResourcePools,
        priority: &mut Priority<T>,
        window: &HiddenUnitWindow<'_>,
        choice: HiddenUnitChoice,
    ) -> Result<RevealedUnit, RevealUnitError> {
        self.announce_permanent(
            world,
            pools,
            priority,
            window,
            choice,
            (RevealRoute::Ordinary(DeploymentKind::Unit), false),
        )
    }

    pub(crate) fn announce_permanent<T: From<AnnouncedDeployment>>(
        &mut self,
        world: &mut WorldState,
        pools: &mut ResourcePools,
        priority: &mut Priority<T>,
        window: &HiddenUnitWindow<'_>,
        choice: HiddenPermanentChoice,
        (route, any_site): (RevealRoute<'_>, bool),
    ) -> Result<RevealedPermanent, RevealUnitError> {
        priority
            .check_announcement(choice.actor, Timing::Reaction)
            .map_err(RevealUnitError::Priority)?;
        let index = self
            .entries
            .iter()
            .position(|entry| entry.record.source == choice.source)
            .ok_or(RevealUnitError::Ineligible)?;
        let HiddenEntry { record, back } = self.entries[index];
        if !self
            .ready_to_reveal(world, &window.placement(priority), choice.actor)
            .any(|entry| entry == record)
        {
            return Err(RevealUnitError::Ineligible);
        }
        let (kind, runes, mut costs, accelerated) = match route {
            RevealRoute::Ordinary(kind) => (kind, None, play::CostBundle::default(), false),
            RevealRoute::Paid {
                kind,
                runes,
                costs,
                accelerated,
            } => (kind, Some(runes), costs, accelerated),
        };
        let (definition, grant) =
            self.permanent_grant(world, window, choice, record, kind, any_site)?;
        costs.stages.push(vec![reveal_payment(record)]);
        let request = PlayRequest {
            actor: choice.actor,
            source: choice.source,
            grant,
            modes: Vec::new(),
            targets: Vec::new(),
            costs,
        };
        let paid = play::play(
            world,
            pools,
            &RevealPayment {
                record,
                runes,
                timing: request.grant.timing,
            },
            &request,
        )
        .map_err(RevealUnitError::Payment)?;
        let source = paid.source;
        let item = AnnouncedDeployment::revealed_permanent(
            paid,
            definition,
            choice.destination,
            ReceiptPlacement {
                origin: record.private_zone,
                turn_player: priority.active(),
            },
            kind,
            accelerated,
        );
        let chain = priority
            .announce_immediate(choice.actor, Timing::Reaction, item.into())
            .expect("phase, seat, and sequence were checked before the reveal");
        self.entries.remove(index);
        Ok(RevealedUnit {
            chain,
            record,
            source,
            opponent_back: back,
        })
    }

    fn permanent_grant(
        &self,
        world: &WorldState,
        window: &HiddenUnitWindow<'_>,
        choice: HiddenUnitChoice,
        record: ConcealedRecord,
        kind: DeploymentKind,
        any_site: bool,
    ) -> Result<(CardDefId, PlayGrant), RevealUnitError> {
        if (record.placement.locked_zone != choice.destination
            && !(any_site
                && kind == DeploymentKind::Unit
                && window
                    .sites
                    .iter()
                    .any(|site| site.control.site == choice.destination)))
            || !(window.allows_unit)(world, choice)
        {
            return Err(RevealUnitError::Ineligible);
        }
        let definition = world
            .resolve_entity(choice.source)
            .ok_or(RevealUnitError::Ineligible)?
            .definition;
        let unsupported = || RevealUnitError::Unsupported(definition);
        if let Some(reveal_specs) = &self.reveal_specs {
            let Some(spec) = reveal_specs.get(definition.0 as usize).copied().flatten() else {
                return Err(unsupported());
            };
            if spec.kind != kind {
                return Err(unsupported());
            }
            let private_kind = world
                .zone(record.private_zone)
                .ok_or(RevealUnitError::Ineligible)?
                .kind;
            let locked_kind = world
                .zone(record.placement.locked_zone)
                .ok_or(RevealUnitError::Ineligible)?
                .kind;
            if private_kind != spec.private_kind || locked_kind != spec.locked_kind {
                return Err(RevealUnitError::Ineligible);
            }
            let chain = self
                .zones
                .owned(choice.actor, SeatZone::Chain)
                .ok_or(RevealUnitError::Ineligible)?;
            return Ok((
                definition,
                PlayGrant {
                    origin_kinds: vec![private_kind],
                    timing: spec.reveal_timing,
                    delivery: Delivery::Queued { zone: chain },
                },
            ));
        }
        let unit_type = pack_symbol(self.pack, "card_type", "unit").ok_or_else(unsupported)?;
        let gear_type = pack_symbol(self.pack, "card_type", "gear").ok_or_else(unsupported)?;
        let card = self
            .pack
            .cards
            .get(definition.0 as usize)
            .ok_or_else(unsupported)?;
        let is_unit = has_type(card, unit_type);
        let is_gear = has_type(card, gear_type);
        if !match kind {
            DeploymentKind::Unit => is_unit && !is_gear,
            DeploymentKind::Gear => is_gear && !is_unit,
        } {
            return Err(unsupported());
        }
        if kind == DeploymentKind::Gear {
            Deployments::check_slots(
                self.pack,
                definition,
                card.slots.start.to_native(),
                card.slots.len.to_native(),
            )
            .map_err(|_| unsupported())?;
        }
        let start = card.slots.start.to_native() as usize;
        let end = start + card.slots.len.to_native() as usize;
        let slots = self
            .pack
            .bytecode
            .slots
            .get(start..end)
            .ok_or_else(unsupported)?;
        if slots
            .iter()
            .any(|slot| matches!(slot.status, ArchivedSlotStatus::Unimplemented))
        {
            return Err(unsupported());
        }
        let spec = read_play_spec(self.pack, definition)
            .map_err(RevealUnitError::Spec)?
            .ok_or_else(unsupported)?;
        let concealed = spec.concealed.as_ref().ok_or_else(unsupported)?;
        // This route supports the archived free ordinary reveal. Additional
        // selection phases, grants and alternate prices need their own host.
        if !matches!(concealed.reveal_timing, TimingRef::Named(timing) if timing.name == "reaction")
            || !matches!(concealed.reveal_base_cost, CostOverrideRef::Free)
            || concealed.reveal_requires_target_candidate
            || !spec.alt_routes.is_empty()
            || spec.additional_cost.is_some()
            || !spec.repeat_costs.is_empty()
            || spec.entry_after_cost.is_some()
            || spec.entry_orientation.is_some()
            || !spec.targets.is_empty()
            || spec.declared_zone.is_some()
            || spec.chain_target.is_some()
            || spec.ordered_pair.is_some()
            || spec.modes.is_some()
        {
            return Err(unsupported());
        }
        let chain = self
            .zones
            .owned(choice.actor, SeatZone::Chain)
            .ok_or(RevealUnitError::Ineligible)?;
        let grant = concealed
            .reveal_grant(
                world,
                &record,
                self.timing,
                Delivery::Queued { zone: chain },
            )
            .map_err(RevealUnitError::Spec)?;
        Ok((definition, grant))
    }
}

struct RevealPayment<'a> {
    runes: Option<&'a RuneRules>,
    record: ConcealedRecord,
    timing: u16,
}

impl PlayPolicy for RevealPayment<'_> {
    fn produce(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        ability: u16,
        source: EntityRef,
    ) -> Result<(), PlayError> {
        self.runes
            .and_then(|runes| runes.produce(context, actor, ability, source))
            .unwrap_or(Err(PlayError::UnsupportedPayment(ability)))
    }

    fn timing_allows(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        timing: u16,
    ) -> bool {
        actor == self.record.actor
            && source == self.record.source
            && timing == self.timing
            && current(world, self.record)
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
        actor == self.record.actor
            && source == self.record.source
            && filter == REVEAL_PAYMENT_FILTER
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

    fn pay_objects(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        action: u16,
        choices: &[EntityRef],
    ) -> Result<(), PlayError> {
        apply_reveal_payment(context, self.record, actor, action, choices)
    }
}
