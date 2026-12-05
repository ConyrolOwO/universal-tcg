//! Choose a physical zone after announcing the referenced object.

use std::collections::BTreeSet;

use tcg_core::{EntityRef, SeatId, WorldState, ZoneId};

use super::{PlaySpecError, Reader, SymbolRef, TextRef, invalid};
use crate::{ArchivedCellValue, eval::ExprHost, vm::TargetBindings};

#[derive(Debug)]
pub struct DeclaredZoneRef<'a> {
    pub target: TextRef<'a>,
    pub bind: TextRef<'a>,
    pub public_zones: Vec<SymbolRef<'a>>,
    pub target_controller_zones: Vec<SymbolRef<'a>>,
    pub exclude_current: bool,
    pub(crate) play_slot: u32,
}

/// The original physical target and chosen destination, retained across responses.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeclaredZoneChoice {
    pub(crate) play_slot: u32,
    pub(crate) bind: u32,
    pub(crate) target: EntityRef,
    pub(crate) destination: ZoneId,
}

impl DeclaredZoneChoice {
    pub const fn target(self) -> EntityRef {
        self.target
    }

    pub const fn destination(self) -> ZoneId {
        self.destination
    }
}

impl DeclaredZoneRef<'_> {
    /// Current controller's permitted zones come first, followed by public zones
    /// in physical order. A destination's effect restrictions resolve later.
    pub fn options(
        &self,
        world: &WorldState,
        host: &impl ExprHost,
        targets: &TargetBindings,
    ) -> Vec<ZoneId> {
        let Some(target) = self.subject(targets) else {
            return Vec::new();
        };
        let Some(location) = world
            .resolve_entity(target)
            .and_then(|_| world.locate(target.entity))
        else {
            return Vec::new();
        };
        let controller = if self.target_controller_zones.is_empty() {
            None
        } else {
            let Some(controller) = host.controller(target) else {
                return Vec::new();
            };
            Some(controller)
        };
        let mut options = Vec::new();
        if let Some(controller) = controller {
            Self::extend_options(
                world,
                Some(controller),
                &self.target_controller_zones,
                &mut options,
            );
        }
        Self::extend_options(world, None, &self.public_zones, &mut options);
        if self.exclude_current {
            options.retain(|&zone| zone != location.zone);
        }
        options
    }

    pub fn choose(
        &self,
        world: &WorldState,
        host: &impl ExprHost,
        targets: &TargetBindings,
        destination: ZoneId,
    ) -> Option<DeclaredZoneChoice> {
        let target = self.subject(targets)?;
        self.options(world, host, targets)
            .contains(&destination)
            .then_some(DeclaredZoneChoice {
                play_slot: self.play_slot,
                bind: self.bind.index,
                target,
                destination,
            })
    }

    fn subject(&self, targets: &TargetBindings) -> Option<EntityRef> {
        let [target] = targets.get(&self.target.index)?.as_slice() else {
            return None;
        };
        Some(*target)
    }

    fn extend_options(
        world: &WorldState,
        owner: Option<SeatId>,
        kinds: &[SymbolRef<'_>],
        options: &mut Vec<ZoneId>,
    ) {
        for zone in (0..world.zone_count()).map(ZoneId) {
            let Some(spec) = world.zone(zone) else {
                continue;
            };
            if owner.is_none_or(|seat| spec.owner == Some(seat))
                && kinds.iter().any(|kind| kind.id == u32::from(spec.kind))
                && !options.contains(&zone)
            {
                options.push(zone);
            }
        }
    }
}

pub(super) fn read_declared_zone<'a>(
    reader: Reader<'a>,
    value: &ArchivedCellValue,
    play_slot: u32,
) -> Result<DeclaredZoneRef<'a>, PlaySpecError> {
    let fields = reader
        .node(value, "declared_zone")?
        .expect_tag("declared_zone")?
        .shape(&[
            "target",
            "bind",
            "public_zones",
            "target_controller_zones",
            "exclude_current",
        ])?;
    let public_zones = fields.list("public_zones", |zone| reader.symbol(zone, "zone"))?;
    let target_controller_zones = fields.list("target_controller_zones", |zone| {
        reader.symbol(zone, "zone")
    })?;
    let mut kinds = BTreeSet::new();
    if public_zones
        .iter()
        .chain(&target_controller_zones)
        .any(|kind| !kinds.insert(kind.id))
        || kinds.is_empty()
    {
        return Err(invalid("declared_zone.zone"));
    }
    let target = fields.text("target")?;
    let bind = fields.text("bind")?;
    if target == bind {
        return Err(invalid("declared_zone.bind"));
    }
    Ok(DeclaredZoneRef {
        target,
        bind,
        public_zones,
        target_controller_zones,
        exclude_current: fields.boolean("exclude_current")?,
        play_slot,
    })
}
