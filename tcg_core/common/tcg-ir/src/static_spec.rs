//! Checked continuous declaration and its candidate-scoped modifiers.

use tcg_core::{EntityRef, SeatId};
use tcg_pack::{ArchivedSlotKind, ArchivedSlotStatus, CardDefId, symbol_tag};

use super::{ExprKind, ExprRef, PlaySpecError, Reader, SymbolRef, TextRef, invalid};
use crate::{
    ArchivedGamePack, RuleProgram,
    eval::{EvalContext, EvalError, ExprHost},
    vm::{Bindings, DeclarationRef, TargetBindings, VmError, VmModifier, evaluate_modifier},
};

static EMPTY_BINDINGS: Bindings = Bindings::new();
static EMPTY_TARGETS: TargetBindings = TargetBindings::new();

/// Decode restrictions that prohibit a named action for every actor.
pub fn unconditional_action_restriction(
    pack: &ArchivedGamePack,
    declaration: DeclarationRef,
) -> Result<Option<SymbolRef<'_>>, PlaySpecError> {
    let program = RuleProgram::new(pack, declaration.slot)?;
    let reader = Reader { pack, program };
    let fields = reader.fields(program.node(declaration.node)?)?;
    let tag = fields.variant("restriction", &["action", "target"])?;
    if tag != "action" {
        return Ok(None);
    }
    let fields = fields.shape(&["action", "by", "condition"])?;
    if fields.optional_expr("by", ExprKind::Player)?.is_some()
        || fields
            .optional_expr("condition", ExprKind::Boolean)?
            .is_some()
    {
        return Ok(None);
    }
    fields.symbol("action", "action").map(Some)
}

#[derive(Clone)]
pub struct StaticSpecRef<'a> {
    pub card: CardDefId,
    pub slot_index: u32,
    pub id: TextRef<'a>,
    pub active_zones: Vec<SymbolRef<'a>>,
    pub filter: ExprRef,
    pub condition: Option<ExprRef>,
    pub layer: SymbolRef<'a>,
    modifiers: Vec<u32>,
    pack: &'a ArchivedGamePack,
    program: RuleProgram<'a>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StaticTargetZone {
    Source,
    Associated(u32),
}

impl<'p> StaticSpecRef<'p> {
    /// True when the rule's target filter exclusively matches the rule's own source entity.
    pub fn is_self_targeted(&self) -> bool {
        self.program.is_self_filter(self.filter.index) == Some(true)
    }

    /// Read literal trait grants for indexing unconditional rules in the host.
    pub fn trait_grants(&self) -> Result<Vec<SymbolRef<'p>>, PlaySpecError> {
        let reader = Reader {
            pack: self.pack,
            program: self.program,
        };
        let mut grants = Vec::new();
        for &index in &self.modifiers {
            let fields = reader.fields(self.program.node(index)?)?;
            if fields.tag == symbol_tag("add_trait") {
                grants.push(fields.shape(&["trait_id"])?.symbol("trait_id", "trait")?);
            }
        }
        Ok(grants)
    }

    /// The declaration stays on its provider. Its active zones and selection
    /// predicates determine which objects can act as the activation source.
    pub fn activation_grants(&self) -> Result<Vec<TextRef<'p>>, PlaySpecError> {
        let reader = Reader {
            pack: self.pack,
            program: self.program,
        };
        let mut grants = Vec::new();
        for &index in &self.modifiers {
            let fields = reader.fields(self.program.node(index)?)?;
            if fields.tag == symbol_tag("grant_activation") {
                grants.push(fields.shape(&["ability_id"])?.text("ability_id")?);
            }
        }
        Ok(grants)
    }

    /// A public provider can have no controller, so use the requesting actor.
    pub fn applies_to_actor(
        &self,
        host: &impl ExprHost,
        source: EntityRef,
        candidate: EntityRef,
        actor: SeatId,
    ) -> Result<bool, VmError> {
        Ok(self.select(host, source, candidate, Some(actor))?.is_some())
    }

    /// Read the after-attachment copy instruction without evaluating static modifiers.
    pub fn copies_on_attach(&self) -> Result<bool, PlaySpecError> {
        let reader = Reader {
            pack: self.pack,
            program: self.program,
        };
        for &index in &self.modifiers {
            let fields = reader.fields(self.program.node(index)?)?;
            if fields.tag == symbol_tag("copy_on_attach") {
                fields.shape(&[])?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The source-relative zone required by the selection filter, if one can be inferred.
    pub fn target_zone_scope(&self) -> Result<Option<StaticTargetZone>, PlaySpecError> {
        let reader = Reader {
            pack: self.pack,
            program: self.program,
        };
        let filter = reader.fields(self.program.node(self.filter.index)?)?;
        let local = |filter: super::Fields<'p>| {
            let (entity, scope) = match filter.tag {
                tag if tag == symbol_tag("entity") => (
                    filter.expr("entity", ExprKind::Entity)?,
                    StaticTargetZone::Source,
                ),
                tag if tag == symbol_tag("in_zone") => {
                    let zone = filter.expr("zone", ExprKind::Zone)?;
                    let zone = reader.fields(self.program.node(zone.index)?)?;
                    let scope = match zone.tag {
                        tag if tag == symbol_tag("entity_zone") => StaticTargetZone::Source,
                        tag if tag == symbol_tag("associated") => {
                            StaticTargetZone::Associated(zone.symbol("relation", "relation")?.id)
                        }
                        _ => return Ok(None),
                    };
                    (zone.expr("entity", ExprKind::Entity)?, scope)
                }
                _ => return Ok(None),
            };
            Ok(
                (self.program.node(entity.index)?.tag.to_native() == symbol_tag("self"))
                    .then_some(scope),
            )
        };
        if filter.tag == symbol_tag("all") {
            return Ok(filter
                .list("filters", |value| local(reader.node(value, "filters")?))?
                .into_iter()
                .flatten()
                .next());
        }
        local(filter)
    }

    /// Read the live actor and source predicates of a static target restriction.
    pub fn prohibits_target(
        &self,
        host: &impl ExprHost,
        provider: EntityRef,
        actor: SeatId,
        source: EntityRef,
        target: EntityRef,
    ) -> Result<bool, PlaySpecError> {
        let Some(context) = self
            .select(
                host,
                provider,
                target,
                host.controller(provider).or(Some(actor)),
            )
            .map_err(|_| invalid("target restriction context"))?
        else {
            return Ok(false);
        };
        for modifier in self
            .evaluate(&context, target)
            .map_err(|_| invalid("target restriction modifier"))?
        {
            let VmModifier::Restriction(declaration) = modifier else {
                continue;
            };
            let program = RuleProgram::new(self.pack, declaration.slot)?;
            let reader = Reader {
                pack: self.pack,
                program,
            };
            let fields = reader.fields(program.node(declaration.node)?)?;
            if fields.variant("restriction", &["action", "target"])? != "target" {
                continue;
            }
            let fields = fields.shape(&["by", "source"])?;
            if let Some(by) = fields.optional_expr("by", ExprKind::Player)?
                && context
                    .player_at(by.index, Some(target))
                    .map_err(|_| invalid("target restriction actor"))?
                    != actor
            {
                continue;
            }
            if let Some(filter) = fields.optional_expr("source", ExprKind::Filter)?
                && !context
                    .filter(filter.index, source)
                    .map_err(|_| invalid("target restriction source"))?
            {
                continue;
            }
            return Ok(true);
        }
        Ok(false)
    }
    /// Evaluate in the selected layer's view. The view supplies the source's
    /// effective controller and the candidate's properties at this layer.
    pub fn modifiers_for(
        &self,
        host: &impl ExprHost,
        source: EntityRef,
        candidate: EntityRef,
    ) -> Result<Vec<VmModifier>, VmError> {
        self.select(host, source, candidate, None)?.map_or_else(
            || Ok(Vec::new()),
            |context| self.evaluate(&context, candidate),
        )
    }

    /// Evaluate a rule whose acting player comes from the pending action.
    /// This supports rules from public sources that can lack a controller.
    pub fn modifiers_for_actor(
        &self,
        host: &impl ExprHost,
        source: EntityRef,
        candidate: EntityRef,
        actor: SeatId,
    ) -> Result<Vec<VmModifier>, VmError> {
        self.select(host, source, candidate, Some(actor))?
            .map_or_else(
                || Ok(Vec::new()),
                |context| self.evaluate(&context, candidate),
            )
    }

    /// Test this declaration's active zones and selection predicates.
    pub fn applies_to(
        &self,
        host: &impl ExprHost,
        source: EntityRef,
        candidate: EntityRef,
    ) -> Result<bool, VmError> {
        Ok(self.select(host, source, candidate, None)?.is_some())
    }

    /// Evaluate another part of an effect for an object that this effect
    /// already selected in an earlier layer. The caller must preserve the
    /// original target set. Source and target must still be live, but the
    /// predicates are not rechecked and values are read from this layer.
    pub fn modifiers_for_selected(
        &self,
        host: &impl ExprHost,
        source: EntityRef,
        candidate: EntityRef,
    ) -> Result<Vec<VmModifier>, VmError> {
        if !host.is_live(source) || !host.is_live(candidate) {
            return Ok(Vec::new());
        }
        self.evaluate(&self.context(host, source, None)?, candidate)
    }

    fn select<'h, H: ExprHost>(
        &self,
        host: &'h H,
        source: EntityRef,
        candidate: EntityRef,
        actor: Option<SeatId>,
    ) -> Result<Option<EvalContext<'h, 'p, H>>, VmError> {
        let Some(zone) = host.entity_zone(source) else {
            return Ok(None);
        };
        if !host.is_live(candidate) {
            return Ok(None);
        }
        if !self.active_zones.is_empty() {
            let kind = host
                .zone_kind(zone)
                .ok_or(EvalError::Unavailable("source zone kind"))?;
            if !self.active_zones.iter().any(|zone| zone.id == kind) {
                return Ok(None);
            }
        }
        let context = self.context(host, source, actor)?;
        if !context.filter(self.filter.index, candidate)? {
            return Ok(None);
        }
        if let Some(condition) = self.condition
            && !context.bool_at(condition.index, candidate)?
        {
            return Ok(None);
        }
        Ok(Some(context))
    }

    fn context<'h, H: ExprHost>(
        &self,
        host: &'h H,
        source: EntityRef,
        actor: Option<SeatId>,
    ) -> Result<EvalContext<'h, 'p, H>, VmError> {
        let actor = actor
            .or_else(|| host.controller(source))
            .ok_or(EvalError::Unavailable("source controller"))?;
        Ok(EvalContext {
            program: self.program,
            pack: self.pack,
            host,
            registers: &EMPTY_BINDINGS,
            inputs: &EMPTY_BINDINGS,
            targets: &EMPTY_TARGETS,
            actor,
            source,
        })
    }

    fn evaluate(
        &self,
        context: &EvalContext<'_, 'p, impl ExprHost>,
        candidate: EntityRef,
    ) -> Result<Vec<VmModifier>, VmError> {
        self.modifiers
            .iter()
            .map(|&modifier| evaluate_modifier(context, self.slot_index, modifier, candidate))
            .collect()
    }
}

/// Read one executable static declaration owned by this card.
pub fn read_static_spec(
    pack: &ArchivedGamePack,
    card: CardDefId,
    slot_index: u32,
) -> Result<StaticSpecRef<'_>, PlaySpecError> {
    let card_def = pack
        .cards
        .get(card.0 as usize)
        .ok_or(PlaySpecError::UnknownCard(card))?;
    let start = card_def.slots.start.to_native();
    let end = start
        .checked_add(card_def.slots.len.to_native())
        .filter(|&end| end as usize <= pack.bytecode.slots.len())
        .ok_or(PlaySpecError::InvalidSlot(slot_index))?;
    if !(start..end).contains(&slot_index) {
        return Err(PlaySpecError::InvalidSlot(slot_index));
    }
    let program = RuleProgram::new(pack, slot_index)?;
    let slot = program.slot();
    if !matches!(slot.kind, ArchivedSlotKind::StaticAbility)
        || !matches!(slot.status, ArchivedSlotStatus::Executable)
    {
        return Err(PlaySpecError::InvalidSlot(slot_index));
    }
    let root = program
        .root()
        .ok_or(PlaySpecError::InvalidSlot(slot_index))?;
    let reader = Reader { pack, program };
    let fields = reader.fields(root)?.expect_tag("static_ability")?.shape(&[
        "id",
        "active_zones",
        "filter",
        "condition",
        "layer",
        "modifiers",
    ])?;
    let id = fields.text("id")?;
    if slot.binding.as_ref().map(|value| value.to_native()) != Some(id.index) {
        return Err(invalid("id"));
    }
    let modifiers = fields.list("modifiers", |value| {
        let crate::ArchivedCellValue::Node(index) = value else {
            return Err(invalid("modifiers"));
        };
        reader.node(value, "modifiers")?.variant(
            "modifiers",
            &[
                "stat",
                "swap_stats",
                "add_keyword",
                "remove_keyword",
                "remove_all_abilities",
                "copy_on_attach",
                "add_trait",
                "remove_trait",
                "add_type",
                "remove_type",
                "set_types",
                "set_controller",
                "restrict",
                "grant_play",
                "grant_activation",
                "play_cost_discount",
                "play_cost_increase",
            ],
        )?;
        Ok(index.to_native())
    })?;
    Ok(StaticSpecRef {
        card,
        slot_index,
        id,
        active_zones: fields.list("active_zones", |value| reader.symbol(value, "zone"))?,
        filter: fields.expr("filter", ExprKind::Filter)?,
        condition: fields.optional_expr("condition", ExprKind::Boolean)?,
        layer: fields.symbol("layer", "layer")?,
        modifiers,
        pack,
        program,
    })
}
