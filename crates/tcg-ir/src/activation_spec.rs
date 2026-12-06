//! Checked activation headers and the slot-local references for their resolution.

use std::fmt;

use tcg_core::{
    play::{Delivery, PlayGrant},
    usage::UsageLimit,
};
use tcg_pack::{ArchivedSlotKind, ArchivedSlotStatus, CardDefId, symbol_tag};

use crate::{
    ArchivedGamePack, RuleProgram, is_resolve_tag,
    usage_spec::{UsageSpecError, read_usage_limit},
};

use super::{
    CostBundleRef, ExprKind, ExprRef, PaymentRef, PlaySpecError, Reader, SymbolRef, TargetSpecRef,
    TextRef, TimingRef,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ActivationSpecError {
    InvalidSlot(u32),
    Declaration(PlaySpecError),
    Usage(UsageSpecError),
}

impl From<PlaySpecError> for ActivationSpecError {
    fn from(error: PlaySpecError) -> Self {
        Self::Declaration(error)
    }
}

impl From<UsageSpecError> for ActivationSpecError {
    fn from(error: UsageSpecError) -> Self {
        Self::Usage(error)
    }
}

impl fmt::Display for ActivationSpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSlot(slot) => {
                write!(f, "slot {slot} is not an executable effect of this card")
            }
            Self::Declaration(error) => error.fmt(f),
            Self::Usage(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for ActivationSpecError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Declaration(error) => Some(error),
            Self::Usage(error) => Some(error),
            Self::InvalidSlot(_) => None,
        }
    }
}

#[derive(Clone)]
pub struct ActivationSpecRef<'a> {
    pub card: CardDefId,
    pub slot_index: u32,
    pub id: TextRef<'a>,
    pub active_zones: Vec<SymbolRef<'a>>,
    pub timing: TimingRef<'a>,
    pub allow_consumed_source: bool,
    /// Select and reserve the objects needed for payment before declaring targets.
    /// Reserve by original reference and quote each target with the fixed choices.
    /// Commit the costs in their declared order only after the complete declaration
    /// validates, including any target-dependent fees.
    pub objects_before_targets: bool,
    pub cost: CostBundleRef<'a>,
    pub targets: Vec<TargetSpecRef<'a>>,
    /// Check on announcement before committing activation costs.
    pub condition: Option<ExprRef>,
    pub usage_limit: Option<UsageLimit>,
    pub body: Vec<u32>,
    program: RuleProgram<'a>,
}

impl fmt::Debug for ActivationSpecRef<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ActivationSpecRef")
            .field("card", &self.card)
            .field("slot_index", &self.slot_index)
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl<'a> ActivationSpecRef<'a> {
    pub fn program(&self) -> RuleProgram<'a> {
        self.program
    }

    /// The caller checks the condition and usage limit during announcement,
    /// then uses this grant to quote and commit the cost without moving the source.
    pub fn payment_grant(&self, inherited_timing: u16) -> Result<PlayGrant, PlaySpecError> {
        let timing = match self.timing {
            TimingRef::Inherit | TimingRef::Immediate => inherited_timing,
            TimingRef::Named(symbol) | TimingRef::ImmediateNamed(symbol) => {
                u16::try_from(symbol.id).map_err(|_| PlaySpecError::InvalidField("timing"))?
            }
        };
        let immediate = matches!(
            self.timing,
            TimingRef::Immediate | TimingRef::ImmediateNamed(_)
        );
        let delivery = match (immediate, self.allow_consumed_source) {
            (false, false) => Delivery::DeferredInPlace,
            (false, true) => Delivery::DeferredFromLastKnown,
            (true, false) => Delivery::Immediate { zone: None },
            (true, true) => Delivery::ImmediateFromLastKnown,
        };
        let origin_kinds = self
            .active_zones
            .iter()
            .map(|zone| {
                u8::try_from(zone.id).map_err(|_| PlaySpecError::InvalidField("active_zones"))
            })
            .collect::<Result<_, _>>()?;
        Ok(PlayGrant {
            origin_kinds,
            timing,
            delivery,
        })
    }
}

/// Read an executable effect slot owned by the named card. Resolve and trigger
/// declarations return `None`; invalid ownership, references and tags fail.
pub fn read_activation_spec(
    pack: &ArchivedGamePack,
    card: CardDefId,
    slot_index: u32,
) -> Result<Option<ActivationSpecRef<'_>>, ActivationSpecError> {
    let definition = pack
        .cards
        .get(card.0 as usize)
        .ok_or(PlaySpecError::UnknownCard(card))?;
    let start = definition.slots.start.to_native();
    let end = start
        .checked_add(definition.slots.len.to_native())
        .filter(|&end| end as usize <= pack.bytecode.slots.len())
        .ok_or(ActivationSpecError::InvalidSlot(slot_index))?;
    if !(start..end).contains(&slot_index) {
        return Err(ActivationSpecError::InvalidSlot(slot_index));
    }
    let program = RuleProgram::new(pack, slot_index).map_err(PlaySpecError::from)?;
    let slot = program.slot();
    if !matches!(slot.kind, ArchivedSlotKind::Effect)
        || !matches!(slot.status, ArchivedSlotStatus::Executable)
    {
        return Err(ActivationSpecError::InvalidSlot(slot_index));
    }
    let root = program
        .root()
        .ok_or(ActivationSpecError::InvalidSlot(slot_index))?;
    let tag = root.tag.to_native();
    if is_resolve_tag(tag) || tag == symbol_tag("triggered") {
        return Ok(None);
    }
    let reader = Reader { pack, program };
    let fields = reader.fields(root)?.expect_tag("activated")?.shape(&[
        "id",
        "active_zones",
        "timing",
        "allow_consumed_source",
        "objects_before_targets",
        "cost",
        "targets",
        "condition",
        "usage_limit",
        "body",
    ])?;
    let id = fields.text("id")?;
    let usage_limit = read_usage_limit(pack, slot_index)?;
    let active_zones = fields.list("active_zones", |value| reader.symbol(value, "zone"))?;
    let default_false = |field| match fields.boolean(field) {
        Err(PlaySpecError::MissingField(_)) => Ok(false),
        result => result,
    };
    let allow_consumed_source = default_false("allow_consumed_source")?;
    let objects_before_targets = default_false("objects_before_targets")?;
    let cost = reader.cost(fields.value("cost")?, "cost")?;
    let targets = fields.targets()?;
    if objects_before_targets
        && (targets.is_empty()
            || !cost
                .stages
                .iter()
                .flat_map(|stage| &stage.payments)
                .any(|payment| matches!(payment, PaymentRef::Object { .. })))
    {
        return Err(PlaySpecError::InvalidField("objects_before_targets").into());
    }
    Ok(Some(ActivationSpecRef {
        card,
        slot_index,
        id,
        active_zones,
        timing: reader.timing(fields.value("timing")?)?,
        allow_consumed_source,
        objects_before_targets,
        cost,
        targets,
        condition: fields.optional_expr("condition", ExprKind::Boolean)?,
        usage_limit,
        body: fields.body()?,
        program,
    }))
}
