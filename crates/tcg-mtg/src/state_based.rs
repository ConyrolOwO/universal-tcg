//! Targeted Aura resolution and the creature and Aura state-based actions.

use std::{collections::BTreeMap, fmt};

use tcg_core::{
    CardDefId, EntityRef, EntityState, IncarnationChange, Location, SeatId, WorldError, WorldState,
    ZoneId,
};
use tcg_ir::{
    ArchivedGamePack, RuleProgram,
    eval::{EvalContext, ExprHost},
    play_spec::{PlaySpecError, PlaySpecRef, read_play_spec},
    vm::{
        DamageTarget, HostStep, Origin, OutcomeStatus, Progress, TargetBindings, Vm, VmError,
        VmHost, VmIntent, VmOutcome,
    },
};
use tcg_pack::game_pack::{ArchivedSlotKind, ArchivedSlotStatus, symbol_tag};

use crate::layers::{LayerError, LayerView, Layers, ResolvedEffect, StaticEffect};

#[derive(Debug)]
pub enum BattleError {
    Invalid(&'static str),
    World(WorldError),
    Layers(LayerError),
    Archive(PlaySpecError),
    Rule(VmError),
}

impl fmt::Display for BattleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(reason) => f.write_str(reason),
            Self::World(error) => error.fmt(f),
            Self::Layers(error) => error.fmt(f),
            Self::Archive(error) => error.fmt(f),
            Self::Rule(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for BattleError {}

impl From<WorldError> for BattleError {
    fn from(error: WorldError) -> Self {
        Self::World(error)
    }
}

impl From<LayerError> for BattleError {
    fn from(error: LayerError) -> Self {
        Self::Layers(error)
    }
}

impl From<PlaySpecError> for BattleError {
    fn from(error: PlaySpecError) -> Self {
        Self::Archive(error)
    }
}

impl From<VmError> for BattleError {
    fn from(error: VmError) -> Self {
        Self::Rule(error)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MoveEvent {
    pub previous: EntityRef,
    pub current: EntityRef,
    pub from: ZoneId,
    pub to: ZoneId,
    pub before: EntityState,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StateAction {
    ZeroToughness,
    LethalDamage,
    IllegalAuraAttachment,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StateChange {
    pub reason: StateAction,
    pub movement: MoveEvent,
}

/// A stack object and the specific incarnation chosen as its target.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TargetedSpell {
    object: EntityRef,
    target: EntityRef,
}

impl TargetedSpell {
    pub fn object(self) -> EntityRef {
        self.object
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Resolution {
    IllegalTarget {
        spell: MoveEvent,
    },
    AuraEntered {
        aura: MoveEvent,
        attached_to: EntityRef,
    },
    DamageMarked {
        spell: MoveEvent,
        target: EntityRef,
        amount: u32,
    },
    Destroyed {
        spell: MoveEvent,
        destroyed: MoveEvent,
    },
}

/// Continuous effects supplied by the rest of the host. Aura effects which
/// entered through this battlefield are already included in every calculation.
#[derive(Clone, Copy, Default)]
pub struct Effects<'a, 'p> {
    pub static_effects: &'a [StaticEffect<'p>],
    pub resolved: &'a [ResolvedEffect],
    pub now: u64,
}

/// Native state for targeted creature Auras, scripted damage and destruction,
/// and the related state-based actions. The host publishes each event before
/// giving priority or performing another state-based action check.
pub struct BattleState<'p> {
    pack: &'p ArchivedGamePack,
    world: WorldState,
    layers: Layers<'p>,
    battlefield: ZoneId,
    stack: ZoneId,
    hand_kind: u8,
    graveyards: BTreeMap<SeatId, ZoneId>,
    creature: u32,
    aura: Option<u32>,
    damage: BTreeMap<EntityRef, u32>,
    attachments: BTreeMap<EntityRef, EntityRef>,
    aura_effects: BTreeMap<EntityRef, StaticEffect<'p>>,
}

impl<'p> BattleState<'p> {
    pub fn new(pack: &'p ArchivedGamePack, world: WorldState) -> Result<Self, BattleError> {
        let layout = &world;
        let zones = |kind: u8| {
            (0..layout.zone_count()).map(ZoneId).filter_map(move |id| {
                layout
                    .zone(id)
                    .filter(|zone| zone.kind == kind)
                    .map(|zone| (id, zone.owner))
            })
        };
        let shared = |name| {
            let kind = zone_symbol(pack, name)?;
            match zones(kind).collect::<Vec<_>>().as_slice() {
                [(id, None)] => Ok(*id),
                _ => Err(BattleError::Invalid(
                    "expected one shared zone for this kind",
                )),
            }
        };
        let battlefield = shared("battlefield")?;
        let stack = shared("stack")?;
        let mut graveyards = BTreeMap::new();
        for (zone, owner) in zones(zone_symbol(pack, "graveyard")?) {
            if let Some(owner) = owner
                && graveyards.insert(owner, zone).is_none()
            {
                continue;
            }
            return Err(BattleError::Invalid(
                "each graveyard must have a unique owner",
            ));
        }
        if graveyards.len() != usize::from(world.seat_count()) {
            return Err(BattleError::Invalid("each seat must have a graveyard"));
        }
        Ok(Self {
            pack,
            world,
            layers: Layers::from_pack(pack)?,
            battlefield,
            stack,
            hand_kind: zone_symbol(pack, "hand")?,
            graveyards,
            creature: symbol(pack, "card_type", "creature")
                .ok_or(BattleError::Invalid("missing creature type"))?,
            aura: symbol(pack, "trait", "Aura"),
            damage: BTreeMap::new(),
            attachments: BTreeMap::new(),
            aura_effects: BTreeMap::new(),
        })
    }

    pub fn world(&self) -> &WorldState {
        &self.world
    }

    pub fn attachment(&self, aura: EntityRef) -> Option<EntityRef> {
        let target = *self.attachments.get(&aura)?;
        (self.is_permanent(aura) && self.is_permanent(target)).then_some(target)
    }

    pub fn damage_marked(&self, object: EntityRef) -> u32 {
        self.damage.get(&object).copied().unwrap_or_default()
    }

    /// CR 514.2. Call at the same cleanup boundary as end-of-turn effects expire.
    pub fn clear_damage(&mut self) {
        self.damage.clear();
    }

    pub fn view(&self, effects: Effects<'_, 'p>) -> Result<LayerView<'_>, BattleError> {
        Ok(self.layers.calculate_with_attachments(
            &self.world,
            effects
                .static_effects
                .iter()
                .chain(self.aura_effects.values()),
            effects.resolved,
            effects.now,
            Some(&self.attachments),
        )?)
    }

    pub fn legal_target(
        &self,
        spell: EntityRef,
        candidate: EntityRef,
        effects: Effects<'_, 'p>,
    ) -> Result<bool, BattleError> {
        let view = self.view(effects)?;
        let play = self.targeted_play(spell)?;
        let context = context(self.pack, &view, &play, spell)?;
        Ok(play.targets[0]
            .matches_announcement(&context, candidate)
            .map_err(VmError::from)?)
    }

    /// Put a targeted card from a player's hand on the stack and bind its
    /// declared target. The caller validates timing and pays the casting cost.
    pub fn put_on_stack(
        &mut self,
        actor: SeatId,
        spell: EntityRef,
        target: EntityRef,
        effects: Effects<'_, 'p>,
    ) -> Result<TargetedSpell, BattleError> {
        let state = self
            .world
            .resolve_entity(spell)
            .ok_or(BattleError::Invalid("stale spell"))?;
        let zone = self
            .world
            .locate(spell.entity)
            .and_then(|location| self.world.zone(location.zone));
        if state.controller != actor
            || !zone.is_some_and(|zone| zone.kind == self.hand_kind && zone.owner == Some(actor))
            || !self.is_permanent(target)
            || !self.legal_target(spell, target, effects)?
        {
            return Err(BattleError::Invalid("illegal hand spell or target"));
        }
        let stack = self.stack;
        let movement = transaction(&mut self.world, |world| move_object(world, spell, stack))?;
        Ok(TargetedSpell {
            object: movement.current,
            target,
        })
    }

    /// Resolve a single-target archived spell, without opening a priority or
    /// SBA window. The supported spells either enter attached, mark damage on
    /// a permanent, or destroy a permanent.
    pub fn resolve(
        &mut self,
        spell: TargetedSpell,
        timestamp: u64,
        effects: Effects<'_, 'p>,
    ) -> Result<Resolution, BattleError> {
        let TargetedSpell {
            object: spell,
            target,
        } = spell;
        if !in_zone(&self.world, spell, self.stack) {
            return Err(BattleError::Invalid("spell is no longer on the stack"));
        }
        let play = self.targeted_play(spell)?;
        let spell_graveyard = self.graveyard(spell)?;
        let view = self.view(effects)?;
        let evaluation = context(self.pack, &view, &play, spell)?;
        if !self.is_permanent(target)
            || !play.targets[0]
                .matches_resolution(&evaluation, target)
                .map_err(VmError::from)?
        {
            let spell = transaction(&mut self.world, |world| {
                move_object(world, spell, spell_graveyard)
            })?;
            return Ok(Resolution::IllegalTarget { spell });
        }
        if self.is_aura(&view, spell) {
            if view.has_card_type(target, self.creature) != Some(true) {
                return Err(BattleError::Invalid("expected a creature Aura target"));
            }
            return self.enter_attached(spell, target, play.card, timestamp);
        }
        let origin = Origin {
            actor: evaluation.actor,
            source: spell,
            chain_item: None,
        };
        let mut vm = Vm::new(
            self.pack,
            play.card,
            self.resolution_slot(play.card)?,
            origin,
            TargetBindings::from([(play.targets[0].bind.index, vec![target])]),
            Vec::new(),
        )?;
        let mut host = Capture {
            view,
            intents: Vec::new(),
        };
        if vm.advance(&mut host, 64)? != Progress::Complete(None) {
            return Err(BattleError::Invalid(
                "expected a synchronous targeted spell",
            ));
        }
        match host.intents.as_slice() {
            [
                VmIntent::DealDamage {
                    target: DamageTarget::Entity(damaged),
                    amount,
                    source: Some(source),
                },
            ] if *damaged == target && *source == spell => {
                let amount =
                    u32::try_from(*amount).map_err(|_| BattleError::Invalid("negative damage"))?;
                let total = self
                    .damage_marked(target)
                    .checked_add(amount)
                    .ok_or(BattleError::Invalid("marked damage overflow"))?;
                let spell = transaction(&mut self.world, |world| {
                    move_object(world, spell, spell_graveyard)
                })?;
                self.damage.insert(target, total);
                Ok(Resolution::DamageMarked {
                    spell,
                    target,
                    amount,
                })
            }
            [VmIntent::Destroy { cards }] if cards == &[target] => {
                let destination = self.graveyard(target)?;
                let (destroyed, spell) = transaction(&mut self.world, |world| {
                    let destroyed = move_object(world, target, destination)?;
                    let spell = move_object(world, spell, spell_graveyard)?;
                    Ok((destroyed, spell))
                })?;
                self.forget_permanent(target);
                Ok(Resolution::Destroyed { spell, destroyed })
            }
            _ => Err(BattleError::Invalid("unsupported targeted spell effect")),
        }
    }

    /// First compute all applicable actions in one layered view, then commit all
    /// moves as one transaction. The caller publishes this wave and repeats the
    /// check before it places waiting triggers or restores priority.
    pub fn check_state_based_actions(
        &mut self,
        effects: Effects<'_, 'p>,
    ) -> Result<Vec<StateChange>, BattleError> {
        let view = self.view(effects)?;
        let mut actions = Vec::new();
        for &id in self
            .world
            .members(self.battlefield)
            .ok_or(BattleError::Invalid("battlefield disappeared"))?
        {
            let entity = self
                .world
                .bind_entity(id)
                .ok_or(BattleError::Invalid("permanent disappeared"))?;
            if let Some(reason) = self.state_action(&view, entity)? {
                actions.push((entity, self.graveyard(entity)?, reason));
            }
        }
        if actions.is_empty() {
            return Ok(Vec::new());
        }
        let changes = transaction(&mut self.world, |world| {
            actions
                .iter()
                .map(|&(entity, destination, reason)| {
                    Ok(StateChange {
                        reason,
                        movement: move_object(world, entity, destination)?,
                    })
                })
                .collect::<Result<Vec<_>, _>>()
        })?;
        for change in &changes {
            self.forget_permanent(change.movement.previous);
        }
        Ok(changes)
    }

    fn is_permanent(&self, entity: EntityRef) -> bool {
        in_zone(&self.world, entity, self.battlefield)
    }

    fn is_aura(&self, view: &LayerView<'_>, entity: EntityRef) -> bool {
        self.aura
            .is_some_and(|aura| view.has_trait(entity, aura) == Some(true))
    }

    fn graveyard(&self, entity: EntityRef) -> Result<ZoneId, BattleError> {
        let owner = self
            .world
            .resolve_entity(entity)
            .ok_or(BattleError::Invalid("stale object"))?
            .owner;
        self.graveyards
            .get(&owner)
            .copied()
            .ok_or(BattleError::Invalid("missing owner's graveyard"))
    }

    fn targeted_play(&self, spell: EntityRef) -> Result<PlaySpecRef<'p>, BattleError> {
        let definition = self
            .world
            .resolve_entity(spell)
            .ok_or(BattleError::Invalid("stale spell"))?
            .definition;
        let play = read_play_spec(self.pack, definition)?
            .ok_or(BattleError::Invalid("missing executable spell play"))?;
        if !matches!(
            play.targets.as_slice(),
            [target] if target.count == [1, 1] && target.group_constraint.is_none()
        ) {
            return Err(BattleError::Invalid("expected exactly one required target"));
        }
        Ok(play)
    }

    fn resolution_slot(&self, card: CardDefId) -> Result<u32, BattleError> {
        let mut slots = slots(self.pack, card, ArchivedSlotKind::Effect)?
            .into_iter()
            .filter(|&slot| {
                RuleProgram::new(self.pack, slot)
                    .ok()
                    .and_then(|program| program.root())
                    .is_some_and(|root| root.tag.to_native() == symbol_tag("resolve"))
            });
        let slot = slots
            .next()
            .ok_or(BattleError::Invalid("missing executable resolution body"))?;
        if slots.next().is_some() {
            return Err(BattleError::Invalid("multiple resolution bodies"));
        }
        Ok(slot)
    }

    fn enter_attached(
        &mut self,
        spell: EntityRef,
        target: EntityRef,
        definition: CardDefId,
        timestamp: u64,
    ) -> Result<Resolution, BattleError> {
        if symbol(self.pack, "relation", "attached").is_none() {
            return Err(BattleError::Invalid("missing Aura attachment relation"));
        }
        // This slice accepts an ordinary creature Aura. Its ongoing enchant
        // restriction is distinct from target legality during resolution.
        let parts = slots(self.pack, definition, ArchivedSlotKind::StaticAbility)?;
        let layers = &self.layers;
        let battlefield = self.battlefield;
        let (aura, effect) = transaction(&mut self.world, |world| {
            let aura = move_object(world, spell, battlefield)?;
            let effect = layers.static_effect(aura.current, definition, timestamp, &parts)?;
            Ok((aura, effect))
        })?;
        self.attachments.insert(aura.current, target);
        self.aura_effects.insert(aura.current, effect);
        Ok(Resolution::AuraEntered {
            aura,
            attached_to: target,
        })
    }

    fn state_action(
        &self,
        view: &LayerView<'_>,
        object: EntityRef,
    ) -> Result<Option<StateAction>, BattleError> {
        if view.has_card_type(object, self.creature) == Some(true) {
            let toughness = view
                .object(object)
                .and_then(|characteristics| characteristics.toughness)
                .ok_or(BattleError::Invalid("creature toughness is unavailable"))?;
            if toughness <= 0 {
                return Ok(Some(StateAction::ZeroToughness));
            }
            if self.damage_marked(object) >= toughness as u32 {
                return Ok(Some(StateAction::LethalDamage));
            }
        }
        if self.is_aura(view, object)
            && (view.has_card_type(object, self.creature) == Some(true)
                || self
                    .attachment(object)
                    .is_none_or(|target| view.has_card_type(target, self.creature) != Some(true)))
        {
            return Ok(Some(StateAction::IllegalAuraAttachment));
        }
        Ok(None)
    }

    fn forget_permanent(&mut self, object: EntityRef) {
        self.damage.remove(&object);
        self.attachments.remove(&object);
        self.aura_effects.remove(&object);
    }
}

fn context<'a, 'p>(
    pack: &'p ArchivedGamePack,
    view: &'a LayerView<'a>,
    play: &PlaySpecRef<'p>,
    source: EntityRef,
) -> Result<EvalContext<'a, 'p, LayerView<'a>>, BattleError> {
    Ok(EvalContext {
        pack,
        host: view,
        program: play.program(),
        registers: &EMPTY_BINDINGS,
        inputs: &EMPTY_BINDINGS,
        targets: &EMPTY_TARGETS,
        actor: view
            .controller(source)
            .ok_or(BattleError::Invalid("missing spell controller"))?,
        source,
    })
}

static EMPTY_BINDINGS: tcg_ir::vm::Bindings = tcg_ir::vm::Bindings::new();
static EMPTY_TARGETS: TargetBindings = TargetBindings::new();

struct Capture<'a> {
    view: LayerView<'a>,
    intents: Vec<VmIntent>,
}

impl ExprHost for Capture<'_> {
    fn entities(&self) -> Vec<EntityRef> {
        self.view.entities()
    }

    fn entity_zone(&self, object: EntityRef) -> Option<ZoneId> {
        self.view.entity_zone(object)
    }
}

impl VmHost for Capture<'_> {
    fn emit(&mut self, _: Origin, intent: VmIntent) -> Result<HostStep<VmOutcome>, VmError> {
        self.intents.push(intent);
        Ok(HostStep::Complete(VmOutcome {
            status: OutcomeStatus::Applied,
            actual_count: 1,
            excess: 0,
            destination: None,
            lki: None,
        }))
    }
}

fn in_zone(world: &WorldState, entity: EntityRef, zone: ZoneId) -> bool {
    world.resolve_entity(entity).is_some()
        && world
            .locate(entity.entity)
            .is_some_and(|actual| actual.zone == zone)
}

fn symbol(pack: &ArchivedGamePack, kind: &str, name: &str) -> Option<u32> {
    pack.schema.symbols.iter().find_map(|symbol| {
        let strings = &pack.strings;
        (strings.get(symbol.kind.to_native() as usize)?.as_str() == kind
            && strings.get(symbol.name.to_native() as usize)?.as_str() == name)
            .then_some(symbol.id.to_native())
    })
}

fn zone_symbol(pack: &ArchivedGamePack, name: &str) -> Result<u8, BattleError> {
    symbol(pack, "zone", name)
        .and_then(|id| u8::try_from(id).ok())
        .ok_or(BattleError::Invalid("invalid or missing zone symbol"))
}

fn slots(
    pack: &ArchivedGamePack,
    card: CardDefId,
    kind: ArchivedSlotKind,
) -> Result<Vec<u32>, BattleError> {
    let span = &pack
        .cards
        .get(card.0 as usize)
        .ok_or(BattleError::Invalid("missing card definition"))?
        .slots;
    let start = span.start.to_native();
    let end = start
        .checked_add(span.len.to_native())
        .filter(|&end| end as usize <= pack.bytecode.slots.len())
        .ok_or(BattleError::Invalid("invalid card slot range"))?;
    Ok((start..end)
        .filter(|&index| {
            let slot = &pack.bytecode.slots[index as usize];
            std::mem::discriminant(&slot.kind) == std::mem::discriminant(&kind)
                && matches!(slot.status, ArchivedSlotStatus::Executable)
        })
        .collect())
}

fn transaction<T>(
    world: &mut WorldState,
    apply: impl FnOnce(&mut WorldState) -> Result<T, BattleError>,
) -> Result<T, BattleError> {
    let savepoint = world.begin()?;
    match apply(world) {
        Ok(result) => {
            world.commit(savepoint)?;
            Ok(result)
        }
        Err(error) => {
            world.rollback(savepoint)?;
            Err(error)
        }
    }
}

fn move_object(
    world: &mut WorldState,
    previous: EntityRef,
    to: ZoneId,
) -> Result<MoveEvent, BattleError> {
    let before = *world
        .resolve_entity(previous)
        .ok_or(BattleError::Invalid("stale moving object"))?;
    let from = world
        .locate(previous.entity)
        .ok_or(BattleError::Invalid("missing source zone"))?
        .zone;
    if from == to {
        return Err(BattleError::Invalid("zone transition must change zone"));
    }
    let slot = world
        .members(to)
        .ok_or(BattleError::Invalid("missing destination zone"))?
        .len() as u16;
    world.move_entity(
        previous.entity,
        Location { zone: to, slot },
        IncarnationChange::Advance,
    )?;
    let current = world
        .bind_entity(previous.entity)
        .ok_or(BattleError::Invalid("missing moved object"))?;
    Ok(MoveEvent {
        previous,
        current,
        from,
        to,
        before,
    })
}
