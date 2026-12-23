//! Track the exact Units that participated in a Riftbound Combat.

use std::fmt;

use tcg_core::{
    CardDefId, EntityRef, SeatId, SeatMask, WorldState, ZoneId,
    derived::{LayerDuration, LayerOp, LayerPredicate, LayerRule},
    events::{Event, EventCause, EventKind, IntentKind, TimingFlag},
};
use tcg_ir::{
    eval::ExprHost,
    play_spec::PlaySpecError,
    static_spec::{StaticSpecRef, read_static_spec},
    vm::{VmError, VmModifier},
};
use tcg_pack::{ArchivedGamePack, ArchivedSlotKind, ArchivedSlotStatus};

use crate::{
    board_view::BoardFacts,
    empower::{EmpowerChange, EmpowerError, EmpowerRules},
    movement::ShowdownStart,
    pack_symbol,
    setup::{SeatZone, Zones},
    triggers::{Committed, TriggerSubject},
};

#[cfg(test)]
#[path = "showdown_members/tests.rs"]
mod tests;

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ShowdownMembers {
    field: ZoneId,
    attacker: SeatId,
    defender: SeatId,
    combat: bool,
    members: Vec<EntityRef>,
    role_designations: Option<[Vec<EntityRef>; 2]>,
    attacking_conquer: Option<(u32, Vec<EntityRef>)>,
}

impl ShowdownMembers {
    pub const fn field(&self) -> ZoneId {
        self.field
    }

    pub const fn is_combat(&self) -> bool {
        self.combat
    }

    pub const fn attacker(&self) -> SeatId {
        self.attacker
    }

    pub const fn has_role_designations(&self) -> bool {
        self.role_designations.is_some()
    }

    pub(crate) fn has_designation_at(&self, object: EntityRef, field: ZoneId) -> bool {
        self.field == field
            && self
                .role_designations
                .as_ref()
                .is_some_and(|roles| roles.iter().any(|designated| designated.contains(&object)))
    }

    pub fn participants(&self) -> &[EntityRef] {
        &self.members
    }

    pub(crate) fn record_assignment(&mut self, receipt: &crate::combat_apply::CombatReceipt) {
        if self.combat
            && self.field == receipt.showdown.battlefield
            && self.attacker == receipt.showdown.attacker
        {
            self.attacking_conquer = (receipt.attack_excess > 0)
                .then(|| (receipt.attack_excess, receipt.attacking_members.clone()));
        }
    }

    pub(crate) fn attacking_conquer(
        &self,
        actor: SeatId,
        site: ZoneId,
    ) -> Option<(u32, &[EntityRef])> {
        let (excess, units) = self.attacking_conquer.as_ref()?;
        (self.attacker == actor && self.field == site).then_some((*excess, units.as_slice()))
    }
}

#[derive(Clone, Copy)]
pub(crate) struct CombatRoleGain {
    pub subject: TriggerSubject,
    pub attacking: bool,
    pub alone: bool,
}

#[derive(Debug)]
pub enum ShowdownMemberError {
    MissingSymbol(&'static str),
    InvalidField(ZoneId),
    InvalidAttacker(SeatId),
    WitnessStatic,
    Static(PlaySpecError),
    Effect(VmError),
    Empower(EmpowerError),
}

impl fmt::Display for ShowdownMemberError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingSymbol(name) => write!(f, "missing Riftbound symbol {name}"),
            Self::InvalidField(zone) => write!(f, "invalid showdown field {}", zone.0),
            Self::InvalidAttacker(seat) => write!(f, "invalid showdown attacker {}", seat.index()),
            Self::WitnessStatic => f.write_str("invalid archived Mournful Witness Might ability"),
            Self::Static(error) => error.fmt(f),
            Self::Effect(error) => error.fmt(f),
            Self::Empower(error) => error.fmt(f),
        }
    }
}
impl std::error::Error for ShowdownMemberError {}

#[derive(Clone)]
pub struct ShowdownMemberRules<'p> {
    pack: &'p ArchivedGamePack,
    zones: Zones,
    unit: u32,
    might: u32,
    add_might: u8,
    empowered: u32,
    empower: EmpowerRules,
    member_end: Option<EventKind>,
    witness_static: Option<StaticSpecRef<'p>>,
}

impl<'p> ShowdownMemberRules<'p> {
    pub fn from_archive(
        pack: &'p ArchivedGamePack,
        zones: Zones,
    ) -> Result<Self, ShowdownMemberError> {
        let symbol = |namespace, name| {
            pack_symbol(pack, namespace, name).ok_or(ShowdownMemberError::MissingSymbol(name))
        };
        let member_end = pack_symbol(pack, "event", "combat_member_end")
            .map(u16::try_from)
            .transpose()
            .map_err(|_| ShowdownMemberError::MissingSymbol("combat_member_end"))?
            .map(EventKind);
        let add_might = u8::try_from(symbol("layer", "add_might")?)
            .map_err(|_| ShowdownMemberError::MissingSymbol("add_might"))?;
        let witness_static = witness_static(pack)?;
        if witness_static
            .as_ref()
            .is_some_and(|spec| spec.layer.id != u32::from(add_might))
        {
            return Err(ShowdownMemberError::WitnessStatic);
        }
        Ok(Self {
            pack,
            zones,
            unit: symbol("card_type", "unit")?,
            might: symbol("stat", "might")?,
            add_might,
            empowered: symbol("counter", "empowered")?,
            empower: EmpowerRules::from_pack(pack).map_err(ShowdownMemberError::Empower)?,
            member_end,
            witness_static,
        })
    }

    pub fn open(
        &self,
        board: &impl ExprHost,
        opened: ShowdownStart,
    ) -> Result<ShowdownMembers, ShowdownMemberError> {
        let field = opened.battlefield;
        if !self.is_field(board, field) {
            return Err(ShowdownMemberError::InvalidField(field));
        }
        let attacker = opened.attacker;
        let defender = board
            .opponent(attacker)
            .ok_or(ShowdownMemberError::InvalidAttacker(attacker))?;
        let mut ledger = ShowdownMembers {
            field,
            attacker,
            defender,
            combat: false,
            members: Vec::new(),
            role_designations: None,
            attacking_conquer: None,
        };
        if opened.combat {
            self.begin_combat(&mut ledger, board)?;
        }
        Ok(ledger)
    }

    /// Call at the actual Combat announcement if a quiet Showdown becomes
    /// contested. Merely opening a Showdown is insufficient.
    pub fn begin_combat(
        &self,
        ledger: &mut ShowdownMembers,
        board: &impl ExprHost,
    ) -> Result<(), ShowdownMemberError> {
        if !ledger.combat {
            self.join_field(ledger, board)?;
            ledger.combat = true;
        }
        Ok(())
    }

    /// Observe one committed group movement. Source-zone exits invalidate
    /// old references; only arrivals at this Combat's field can join.
    pub fn after_zone_move(
        &self,
        ledger: &mut ShowdownMembers,
        board: &impl ExprHost,
        from: ZoneId,
        to: ZoneId,
    ) -> Result<(), ShowdownMemberError> {
        if !ledger.combat {
            return Ok(());
        }
        if to == ledger.field {
            self.join_field(ledger, board)?;
        }
        if self.is_board(board, from) && !self.is_board(board, to) {
            ledger.members.retain(|&member| {
                board
                    .entity_zone(member)
                    .is_some_and(|zone| self.is_board(board, zone))
            });
        }
        Ok(())
    }

    /// Observe the committed roster, including units that gain a role after opening.
    /// Each designation persists across Board moves and ends when the incarnation leaves.
    pub(crate) fn capture_role_gains(
        &self,
        ledger: &mut ShowdownMembers,
        board: &impl ExprHost,
    ) -> Result<Vec<CombatRoleGain>, ShowdownMemberError> {
        let field = board
            .zone_members(ledger.field)
            .ok_or(ShowdownMemberError::InvalidField(ledger.field))?;
        let [attacker, defender] = [ledger.attacker, ledger.defender];
        let roles = [attacker, defender];
        let friendly_units = |seat| {
            field.iter().copied().filter(move |&unit| {
                board.has_card_type(unit, self.unit) == Some(true)
                    && board.controller(unit) == Some(seat)
            })
        };
        if !ledger.combat {
            if roles
                .iter()
                .any(|&seat| friendly_units(seat).next().is_none())
            {
                return Ok(Vec::new());
            }
            self.begin_combat(ledger, board)?;
        }
        let seen = ledger
            .role_designations
            .get_or_insert_with(Default::default);
        let mut gained = Vec::new();
        for (role, controller) in roles.into_iter().enumerate() {
            let mut units = friendly_units(controller).peekable();
            let Some(first) = units.next() else { continue };
            let alone = units.peek().is_none();
            for unit in std::iter::once(first).chain(units) {
                if !seen[role].contains(&unit) {
                    seen[role].push(unit);
                    gained.push(CombatRoleGain {
                        subject: TriggerSubject {
                            object: unit,
                            controller,
                        },
                        attacking: controller == attacker,
                        alone,
                    });
                }
            }
        }
        Ok(gained)
    }

    /// Consume after combat-win and Conquer follow-ups finish. Capture and
    /// place these as ordinary mandatory triggers, before the next Main choice.
    pub fn end_events(
        &self,
        ledger: ShowdownMembers,
        board: &impl ExprHost,
    ) -> Vec<Event<Committed<'static>>> {
        let Some(kind) = self.member_end.filter(|_| ledger.combat) else {
            return Vec::new();
        };
        ledger
            .members
            .into_iter()
            .filter_map(|object| {
                if !self.is_live_board_unit(board, object) {
                    return None;
                }
                let controller = board.controller(object)?;
                Some(Event {
                    kind,
                    intent_kind: IntentKind(kind.0),
                    actor: Some(controller),
                    cause: Some(EventCause {
                        actor: controller,
                        source: object,
                        chain_item: None,
                    }),
                    audience: SeatMask::from_bits(3),
                    timing: TimingFlag::Last,
                    payload: Committed {
                        subject: Some(TriggerSubject { object, controller }),
                        ..Committed::default()
                    },
                    lki: Vec::new(),
                })
            })
            .collect()
    }

    pub const fn empowered_counter(&self) -> u32 {
        self.empowered
    }

    /// Apply SetCounter for the binary Empower status, keeping the world
    /// marker and the archived expression counter in agreement.
    pub fn set_empowered(
        &self,
        world: &mut WorldState,
        facts: &mut BoardFacts,
        actor: SeatId,
        object: EntityRef,
        amount: i32,
    ) -> Result<Option<EmpowerChange>, ShowdownMemberError> {
        let delta = match amount {
            0 => -1,
            1 => 1,
            _ => {
                return Err(ShowdownMemberError::Empower(EmpowerError::InvalidAmount(
                    amount,
                )));
            }
        };
        let changed = self
            .empower
            .change(self.pack, world, actor, object, delta)
            .map_err(ShowdownMemberError::Empower)?;
        if let Some(value) = self
            .empower
            .counter(self.pack, world, object, self.empowered)
            .map_err(ShowdownMemberError::Empower)?
        {
            facts.set_counter(object, self.empowered, value);
        }
        Ok(changed)
    }

    /// Clear the marker on the resulting object when its move left the board,
    /// including moves that changed incarnation.
    pub fn clear_empower_after_move(
        &self,
        world: &mut WorldState,
        facts: &mut BoardFacts,
        from: ZoneId,
        arrived: EntityRef,
    ) -> Result<bool, ShowdownMemberError> {
        let cleared = self
            .empower
            .clear_after_move(self.pack, world, arrived, from)
            .map_err(ShowdownMemberError::Empower)?;
        if cleared {
            facts.set_counter(arrived, self.empowered, 0);
        }
        Ok(cleared)
    }

    /// Evaluate the signed Witness static ability for the current board.
    /// Compose these rules with the host's other layers when refreshing.
    pub fn witness_might_layers(
        &self,
        board: &impl ExprHost,
    ) -> Result<Vec<LayerRule>, ShowdownMemberError> {
        let mut rules = Vec::new();
        let Some(spec) = &self.witness_static else {
            return Ok(rules);
        };
        let index = u8::try_from(self.might).map_err(|_| ShowdownMemberError::WitnessStatic)?;
        for source in board.entities() {
            if board.card_definition(source) != Some(spec.card) {
                continue;
            }
            self.push_witness_rule(spec, index, board, source, &mut rules)?;
        }
        Ok(rules)
    }

    pub(crate) fn witness_rule_info(&self) -> Option<(CardDefId, u128)> {
        self.witness_static.as_ref().map(|spec| {
            (
                spec.card,
                crate::symbols::zone_kind_mask(&spec.active_zones),
            )
        })
    }

    pub(crate) fn append_witness_might_layers(
        &self,
        world: &tcg_core::WorldState,
        board: &impl ExprHost,
        has_copy_layer: bool,
        rules: &mut Vec<LayerRule>,
    ) -> Result<(), ShowdownMemberError> {
        let Some(spec) = &self.witness_static else {
            return Ok(());
        };
        let index = u8::try_from(self.might).map_err(|_| ShowdownMemberError::WitnessStatic)?;
        let mask = crate::symbols::zone_kind_mask(&spec.active_zones);
        for zone in (0..world.zone_count()).map(ZoneId) {
            let Some(zone_state) = world.zone(zone) else {
                continue;
            };
            let kind = u32::from(zone_state.kind);
            if mask != u128::MAX && (kind >= 128 || (mask & (1u128 << kind)) == 0) {
                continue;
            }
            for &id in world.members(zone).unwrap_or_default() {
                let Some(state) = world.entity(id) else {
                    continue;
                };
                if !has_copy_layer && state.definition != spec.card {
                    continue;
                }
                let source = EntityRef {
                    entity: id,
                    incarnation: state.incarnation,
                };
                if has_copy_layer && board.card_definition(source) != Some(spec.card) {
                    continue;
                }
                self.push_witness_rule(spec, index, board, source, rules)?;
            }
        }
        Ok(())
    }

    fn push_witness_rule(
        &self,
        spec: &StaticSpecRef<'_>,
        index: u8,
        board: &impl ExprHost,
        source: EntityRef,
        rules: &mut Vec<LayerRule>,
    ) -> Result<(), ShowdownMemberError> {
        let modifiers = spec
            .modifiers_for(board, source, source)
            .map_err(ShowdownMemberError::Effect)?;
        match modifiers.as_slice() {
            [] => Ok(()),
            [VmModifier::AddStat { stat, amount }] if *stat == self.might => {
                rules.push(LayerRule {
                    layer: self.add_might,
                    timestamp: 0,
                    source: Some(source),
                    duration: LayerDuration::Ongoing,
                    predicate: LayerPredicate::Entity(source),
                    operation: LayerOp::AddStat {
                        index,
                        amount: *amount,
                    },
                });
                Ok(())
            }
            _ => Err(ShowdownMemberError::WitnessStatic),
        }
    }

    fn join_field(
        &self,
        ledger: &mut ShowdownMembers,
        board: &impl ExprHost,
    ) -> Result<(), ShowdownMemberError> {
        let field = board
            .zone_members(ledger.field)
            .ok_or(ShowdownMemberError::InvalidField(ledger.field))?;
        for member in field {
            if self.is_live_board_unit(board, member)
                && board
                    .controller(member)
                    .is_some_and(|seat| seat == ledger.attacker || seat == ledger.defender)
                && !ledger.members.contains(&member)
            {
                ledger.members.push(member);
            }
        }
        Ok(())
    }

    fn is_live_board_unit(&self, board: &impl ExprHost, object: EntityRef) -> bool {
        board
            .entity_zone(object)
            .is_some_and(|zone| self.is_board(board, zone))
            && board.has_card_type(object, self.unit) == Some(true)
    }

    fn is_field(&self, board: &impl ExprHost, zone: ZoneId) -> bool {
        self.zones.fields.contains(&zone)
            || board
                .zone_kind(self.zones.fields[0])
                .is_some_and(|kind| board.zone_kind(zone) == Some(kind))
    }

    fn is_board(&self, board: &impl ExprHost, zone: ZoneId) -> bool {
        self.is_field(board, zone)
            || (0..2).any(|seat| {
                SeatId::new(seat).and_then(|seat| self.zones.owned(seat, SeatZone::Base))
                    == Some(zone)
            })
    }
}

fn witness_static(
    pack: &ArchivedGamePack,
) -> Result<Option<StaticSpecRef<'_>>, ShowdownMemberError> {
    for (index, card) in pack.cards.iter().enumerate() {
        let card_id = CardDefId(index as u32);
        let start = card.slots.start.to_native();
        let end = start + card.slots.len.to_native();
        let mut empowered_might = None;
        let mut listens_combat_end = false;
        for slot in start..end {
            let declaration = &pack.bytecode.slots[slot as usize];
            if !matches!(declaration.status, ArchivedSlotStatus::Executable) {
                continue;
            }
            if matches!(declaration.kind, ArchivedSlotKind::StaticAbility) {
                let spec =
                    read_static_spec(pack, card_id, slot).map_err(ShowdownMemberError::Static)?;
                if spec.id.value == "rules-empowered-might" {
                    empowered_might = Some(spec);
                }
            } else if matches!(declaration.kind, ArchivedSlotKind::Effect)
                && let Ok(Some(trigger)) =
                    tcg_ir::trigger_spec::read_trigger_spec(pack, card_id, slot)
                && trigger.event.event.name == "combat_member_end"
            {
                listens_combat_end = true;
            }
        }
        if listens_combat_end && let Some(spec) = empowered_might {
            return Ok(Some(spec));
        }
    }
    Ok(None)
}
