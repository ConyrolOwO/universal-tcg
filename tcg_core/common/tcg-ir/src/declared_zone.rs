//! Choose a physical zone after announcing the referenced object.

use std::collections::BTreeSet;

use tcg_core::{EntityRef, SeatId, WorldState, ZoneId};

use super::{PlaySpecError, Reader, SymbolRef, TextRef, invalid};
use crate::{ArchivedCellValue, eval::ExprHost, vm::TargetBindings};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ZoneFirstRef<'a> {
    pub target: TextRef<'a>,
    pub bind: TextRef<'a>,
    pub zone_kind: SymbolRef<'a>,
    pub actor_controlled: bool,
    pub actor_object_type: Option<SymbolRef<'a>>,
    pub use_locked_zone: bool,
    pub target_in_selected_zone: bool,
    pub allow_target_in_any_zone: bool,
    pub opponent_zone_kind: Option<SymbolRef<'a>>,
    pub(crate) play_slot: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ZoneFirstChoice {
    pub(crate) play_slot: u32,
    pub(crate) bind: u32,
    destination: ZoneId,
}

impl ZoneFirstRef<'_> {
    pub fn allows_target(self, host: &impl ExprHost, selected: ZoneId, target: EntityRef) -> bool {
        host.entity_zone(target).is_some_and(|zone| {
            self.allow_target_in_any_zone || (zone == selected) == self.target_in_selected_zone
        })
    }

    /// Bind the physical zone after the game's destination and payment checks.
    pub fn bind_choice(self, host: &impl ExprHost, destination: ZoneId) -> Option<ZoneFirstChoice> {
        (host.zone_kind(destination) == Some(self.zone_kind.id)
            || self
                .opponent_zone_kind
                .is_some_and(|k| host.zone_kind(destination) == Some(k.id)))
        .then_some(ZoneFirstChoice {
            play_slot: self.play_slot,
            bind: self.bind.index,
            destination,
        })
    }
}

impl ZoneFirstChoice {
    pub const fn destination(self) -> ZoneId {
        self.destination
    }
}

pub(super) fn read_zone_first<'a>(
    reader: Reader<'a>,
    value: &ArchivedCellValue,
    play_slot: u32,
) -> Result<ZoneFirstRef<'a>, PlaySpecError> {
    let fields = reader
        .node(value, "zone_first")?
        .expect_tag("zone_first")?
        .shape(&[
            "target",
            "bind",
            "zone_kind",
            "actor_controlled",
            "actor_object_type",
            "use_locked_zone",
            "target_in_selected_zone",
            "allow_target_in_any_zone",
            "opponent_zone_kind",
        ])?;
    Ok(ZoneFirstRef {
        target: fields.text("target")?,
        bind: fields.text("bind")?,
        zone_kind: fields.symbol("zone_kind", "zone")?,
        actor_controlled: fields
            .optional_extension("actor_controlled", |_| fields.boolean("actor_controlled"))?
            .unwrap_or(false),
        actor_object_type: fields.optional_extension("actor_object_type", |value| {
            reader.symbol(value, "card_type")
        })?,
        use_locked_zone: fields
            .optional_extension("use_locked_zone", |_| fields.boolean("use_locked_zone"))?
            .unwrap_or(false),
        target_in_selected_zone: fields
            .optional_extension("target_in_selected_zone", |_| {
                fields.boolean("target_in_selected_zone")
            })?
            .unwrap_or(false),
        opponent_zone_kind: fields
            .optional_extension("opponent_zone_kind", |v| reader.symbol(v, "zone"))?,
        allow_target_in_any_zone: fields
            .optional_extension("allow_target_in_any_zone", |_| {
                fields.boolean("allow_target_in_any_zone")
            })?
            .unwrap_or(false),
        play_slot,
    })
}

#[derive(Clone, Debug)]
pub struct DeclaredZoneRef<'a> {
    pub target: TextRef<'a>,
    pub bind: TextRef<'a>,
    pub public_zones: Vec<SymbolRef<'a>>,
    pub target_controller_zones: Vec<SymbolRef<'a>>,
    pub exclude_current: bool,
    pub required_if_available: Option<TextRef<'a>>,
    pub following: Option<(TextRef<'a>, TextRef<'a>)>,
    pub(crate) play_slot: u32,
}

/// The original physical target and chosen destination, retained across responses.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeclaredZoneChoice {
    pub(crate) play_slot: u32,
    pub(crate) bind: u32,
    pub(crate) target: EntityRef,
    pub(crate) destination: ZoneId,
    pub(crate) following: Option<(u32, EntityRef, ZoneId)>,
}

impl DeclaredZoneChoice {
    pub fn followed_by(mut self, other: Self) -> Option<Self> {
        if self.play_slot != other.play_slot
            || self.bind == other.bind
            || self.following.is_some()
            || other.following.is_some()
        {
            return None;
        }
        self.following = Some((other.bind, other.target, other.destination));
        Some(self)
    }
    pub fn second_destination(self) -> Option<ZoneId> {
        self.following.map(|value| value.2)
    }
    pub const fn target(self) -> EntityRef {
        self.target
    }

    pub const fn destination(self) -> ZoneId {
        self.destination
    }
}

impl DeclaredZoneRef<'_> {
    pub fn next_role(&self) -> Option<Self> {
        let (target, bind) = self.following?;
        Some(Self {
            target,
            bind,
            following: None,
            ..self.clone()
        })
    }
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
                following: None,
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
            "following_target",
            "following_bind",
            "required_if_available",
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
        required_if_available: fields.optional_extension("required_if_available", |_| {
            fields.text("required_if_available")
        })?,
        following: match (
            fields.optional_extension("following_target", |_| fields.text("following_target"))?,
            fields.optional_extension("following_bind", |_| fields.text("following_bind"))?,
        ) {
            (Some(t), Some(b)) if t != target && b != bind && t != b => Some((t, b)),
            (None, None) => None,
            _ => return Err(invalid("declared_zone.following")),
        },
        play_slot,
    })
}
