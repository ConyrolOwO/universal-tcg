//! Checked access to the qualification and body of an archived replacement rule.

use tcg_core::{EntityRef, SeatId, ZoneId, events::IntentKind};
use tcg_pack::{ArchivedSlotKind, ArchivedSlotStatus, CardDefId};

use super::{ExprKind, ExprRef, PlaySpecError, Reader, SymbolRef, TextRef};
use crate::{
    ArchivedGamePack, RuleProgram,
    eval::{EvalContext, EvalError, ExprHost},
    vm::{Origin, TargetBindings},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IntentSubject {
    pub kind: IntentKind,
    pub actor: Option<SeatId>,
    pub object: Option<EntityRef>,
    pub source: Option<EntityRef>,
    pub from: Option<ZoneId>,
    pub to: Option<ZoneId>,
}

#[derive(Debug)]
pub struct IntentFilterRef<'a> {
    pub intent: SymbolRef<'a>,
    pub actor: Option<ExprRef>,
    pub subject: Option<ExprRef>,
    pub source: Option<ExprRef>,
    pub from: Option<ExprRef>,
    pub to: Option<ExprRef>,
    pub condition: Option<ExprRef>,
}

pub struct ReplacementSpecRef<'a> {
    pub card: CardDefId,
    pub slot_index: u32,
    pub id: TextRef<'a>,
    pub active_zones: Vec<SymbolRef<'a>>,
    pub filter: IntentFilterRef<'a>,
    pub requires_registration: bool,
    pub bind_subject: Option<TextRef<'a>>,
    pub optional: bool,
    pub chooser: Option<ExprRef>,
    pub body: Vec<u32>,
    pack: &'a ArchivedGamePack,
    program: RuleProgram<'a>,
}

impl<'a> ReplacementSpecRef<'a> {
    pub fn program(&self) -> RuleProgram<'a> {
        self.program
    }

    /// 判断替代规则首条指令是否为 `ReplaceOriginal`。
    #[inline]
    pub fn replaces_original(&self) -> bool {
        self.body.first().is_some_and(|&index| {
            self.program.opcode(index) == Ok(tcg_pack::Opcode::ReplaceOriginal)
        })
    }

    /// 若替代规则为 `[ReplaceOriginal, DialectOp(op_id)]` 形态，返回其方言操作号。
    #[inline]
    pub fn single_dialect_op(&self) -> Option<u32> {
        let [replace, op] = *self.body.as_slice() else {
            return None;
        };
        (self.program.opcode(replace) == Ok(tcg_pack::Opcode::ReplaceOriginal))
            .then(|| self.program.dialect_op_id(op))
            .flatten()
    }

    /// 判断替代规则体中是否存在销毁来源自身的 `destroy` 意图。
    pub fn destroys_self(&self) -> bool {
        self.body
            .iter()
            .any(|&instruction| self.program.emits_self_destroy(instruction))
    }

    /// 判断替代规则体中指定位置是否为发射指定标签的 `EmitIntent`。
    #[inline]
    pub fn emits_intent_at(&self, index: usize, tag: &str) -> bool {
        self.body
            .get(index)
            .is_some_and(|&instruction| self.program.emits_intent_tag(instruction, tag))
    }

    /// 读取替代规则体中指定位置 `SelectCards` 指令的 `filter` 节点索引。
    pub fn select_filter_at(&self, index: usize) -> Result<u32, PlaySpecError> {
        let invalid = || PlaySpecError::InvalidField("replacement select filter");
        let &instruction = self.body.get(index).ok_or_else(invalid)?;
        if self.program.opcode(instruction)? != tcg_pack::Opcode::SelectCards {
            return Err(invalid());
        }
        self.program
            .instruction_fields(instruction)?
            .iter()
            .find_map(|cell| {
                (cell.key.to_native() == tcg_pack::symbol_tag("filter")).then_some(&cell.value)
            })
            .and_then(|value| match value {
                crate::ArchivedCellValue::Node(node) => Some(node.to_native()),
                _ => None,
            })
            .ok_or_else(invalid)
    }

    /// Decode a replacement's explicit payment before offering its optional
    /// branch. The host commits this fee atomically with the replacement.
    pub fn payment_at(&self, index: usize) -> Result<super::PaymentRef<'a>, PlaySpecError> {
        let invalid = || PlaySpecError::InvalidField("replacement payment");
        let &instruction = self.body.get(index).ok_or_else(invalid)?;
        if self.program.opcode(instruction)? != tcg_pack::Opcode::EmitIntent {
            return Err(invalid());
        }
        let reader = Reader {
            pack: self.pack,
            program: self.program,
        };
        let value = self
            .program
            .instruction_fields(instruction)?
            .iter()
            .find(|field| field.key.to_native() == tcg_pack::symbol_tag("intent"))
            .ok_or_else(invalid)?;
        let intent = reader
            .node(&value.value, "intent")?
            .expect_tag("pay_cost")?
            .shape(&["cost"])?;
        reader.payment(intent.value("cost")?)
    }

    /// Match against the live pre-commit world. A present outer result means
    /// the replacement qualifies and carries an optional chooser.
    pub fn qualify(
        &self,
        host: &impl ExprHost,
        origin: Origin,
        intent: IntentSubject,
    ) -> Result<Option<QualifiedReplacement>, EvalError> {
        if self.requires_registration || !host.is_live(origin.source) {
            return Ok(None);
        }
        if !self.active_zones.is_empty()
            && !host
                .entity_zone(origin.source)
                .and_then(|zone| host.zone_kind(zone))
                .is_some_and(|kind| self.active_zones.iter().any(|zone| zone.id == kind))
        {
            return Ok(None);
        }
        self.qualify_subject(host, origin, intent)
    }

    fn qualify_subject(
        &self,
        host: &impl ExprHost,
        origin: Origin,
        intent: IntentSubject,
    ) -> Result<Option<QualifiedReplacement>, EvalError> {
        if u32::from(intent.kind.0) != self.filter.intent.id {
            return Ok(None);
        }
        let context = EvalContext {
            program: self.program,
            pack: self.pack,
            host,
            registers: &Default::default(),
            inputs: &Default::default(),
            targets: &Default::default(),
            actor: origin.actor,
            source: origin.source,
        };
        let candidate = intent.object;
        if let Some(filter) = self.filter.subject {
            let Some(subject) = candidate.filter(|&object| host.is_live(object)) else {
                return Ok(None);
            };
            if !context.filter(filter.index, subject)? {
                return Ok(None);
            }
        }
        if let Some(expr) = self.filter.actor
            && Some(context.player_at(expr.index, candidate)?) != intent.actor
        {
            return Ok(None);
        }
        if let Some(expr) = self.filter.source
            && Some(context.entity_at(expr.index, candidate)?) != intent.source
        {
            return Ok(None);
        }
        for (expr, value) in [(self.filter.from, intent.from), (self.filter.to, intent.to)] {
            if let Some(expr) = expr
                && Some(context.zone_at(expr.index, candidate)?) != value
            {
                return Ok(None);
            }
        }
        if let Some(expr) = self.filter.condition {
            let passes = match candidate {
                Some(subject) => context.bool_at(expr.index, subject)?,
                None => context.bool(expr.index)?,
            };
            if !passes {
                return Ok(None);
            }
        }
        let chooser = self
            .chooser
            .map(|expr| context.player_at(expr.index, candidate))
            .transpose()?;
        Ok(Some(QualifiedReplacement { chooser }))
    }

    /// After selecting this replacement, pass the affected object's current
    /// reference to its VM frame without reopening a target ballot.
    pub fn subject_targets(
        &self,
        subject: Option<EntityRef>,
    ) -> Result<TargetBindings, PlaySpecError> {
        let Some(bind) = self.bind_subject else {
            return Ok(TargetBindings::new());
        };
        let subject = subject.ok_or(PlaySpecError::InvalidField("bind_subject"))?;
        Ok(TargetBindings::from([(bind.index, vec![subject])]))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QualifiedReplacement {
    pub chooser: Option<SeatId>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TurnRegistration {
    pub card: CardDefId,
    pub slot: u32,
    pub subject: EntityRef,
}

impl TurnRegistration {
    /// The host supplies the current turn at commit, after damage replacements.
    pub const fn bind(self, origin: Origin, turn: u64) -> TurnReplacement {
        TurnReplacement {
            registration: self,
            origin,
            turn,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TurnReplacement {
    pub registration: TurnRegistration,
    pub origin: Origin,
    pub turn: u64,
}

impl TurnReplacement {
    /// The registered object must remain live. The originating object may leave
    /// its zone after resolution. The host drops these records at turn end.
    pub fn qualify(
        self,
        spec: &ReplacementSpecRef<'_>,
        host: &impl ExprHost,
        turn: u64,
        intent: IntentSubject,
    ) -> Result<Option<QualifiedReplacement>, EvalError> {
        if !spec.requires_registration
            || (spec.card, spec.slot_index) != (self.registration.card, self.registration.slot)
            || self.turn != turn
            || intent.object != Some(self.registration.subject)
            || !host.is_live(self.registration.subject)
        {
            return Ok(None);
        }
        spec.qualify_subject(host, self.origin, intent)
    }
}

pub(crate) fn registered_rule_slot(
    pack: &ArchivedGamePack,
    card: CardDefId,
    rule_name: u32,
) -> Result<u32, PlaySpecError> {
    for slot in card_slots(pack, card)? {
        if !matches!(
            pack.bytecode.slots[slot as usize].kind,
            ArchivedSlotKind::Replacement
        ) {
            continue;
        }
        let rule = read_replacement_spec(pack, card, slot)?;
        if rule.id.index == rule_name && rule.requires_registration {
            return Ok(slot);
        }
    }
    Err(PlaySpecError::InvalidField("rule_ref"))
}

pub fn read_replacement_spec(
    pack: &ArchivedGamePack,
    card: CardDefId,
    slot_index: u32,
) -> Result<ReplacementSpecRef<'_>, PlaySpecError> {
    if !card_slots(pack, card)?.contains(&slot_index) {
        return Err(PlaySpecError::InvalidSlot(slot_index));
    }
    let program = RuleProgram::new(pack, slot_index)?;
    let slot = program.slot();
    if !matches!(slot.kind, ArchivedSlotKind::Replacement)
        || !matches!(slot.status, ArchivedSlotStatus::Executable)
    {
        return Err(PlaySpecError::InvalidSlot(slot_index));
    }
    let root = program
        .root()
        .ok_or(PlaySpecError::InvalidSlot(slot_index))?;
    let reader = Reader { pack, program };
    let fields = reader.fields(root)?.expect_tag("replacement")?.shape(&[
        "id",
        "active_zones",
        "filter",
        "requires_registration",
        "bind_subject",
        "optional",
        "chooser",
        "body",
    ])?;
    let filter = reader
        .node(fields.value("filter")?, "filter")?
        .expect_tag("filter")?
        .shape(&[
            "intent",
            "actor",
            "subject",
            "source",
            "from",
            "to",
            "condition",
        ])?;
    let subject = filter.optional_expr("subject", ExprKind::Filter)?;
    let bind_subject = fields.optional_text("bind_subject")?;
    if bind_subject.is_some_and(|bind| bind.value.is_empty() || subject.is_none()) {
        return Err(PlaySpecError::InvalidField("bind_subject"));
    }
    let active_zones = fields.list("active_zones", |value| reader.symbol(value, "zone"))?;
    let requires_registration = match fields.boolean("requires_registration") {
        Ok(value) => value,
        Err(PlaySpecError::MissingField("requires_registration")) => false,
        Err(error) => return Err(error),
    };
    if requires_registration && (bind_subject.is_none() || !active_zones.is_empty()) {
        return Err(PlaySpecError::InvalidField("requires_registration"));
    }
    Ok(ReplacementSpecRef {
        card,
        slot_index,
        id: fields.text("id")?,
        active_zones,
        filter: IntentFilterRef {
            intent: filter.symbol("intent", "intent")?,
            actor: filter.optional_expr("actor", ExprKind::Player)?,
            subject,
            source: filter.optional_expr("source", ExprKind::Entity)?,
            from: filter.optional_expr("from", ExprKind::Zone)?,
            to: filter.optional_expr("to", ExprKind::Zone)?,
            condition: filter.optional_expr("condition", ExprKind::Boolean)?,
        },
        requires_registration,
        bind_subject,
        optional: fields.boolean("optional")?,
        chooser: fields.optional_expr("chooser", ExprKind::Player)?,
        body: fields.body()?,
        pack,
        program,
    })
}

fn card_slots(
    pack: &ArchivedGamePack,
    card: CardDefId,
) -> Result<std::ops::Range<u32>, PlaySpecError> {
    let definition = pack
        .cards
        .get(card.0 as usize)
        .ok_or(PlaySpecError::UnknownCard(card))?;
    let start = definition.slots.start.to_native();
    let end = start
        .checked_add(definition.slots.len.to_native())
        .filter(|&end| end as usize <= pack.bytecode.slots.len())
        .ok_or(PlaySpecError::InvalidSlot(start))?;
    Ok(start..end)
}
