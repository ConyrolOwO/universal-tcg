//! Declared targets among finalized, publicly announced chain items.

use std::{collections::BTreeSet, fmt};

use tcg_core::{EntityRef, SeatId};
use tcg_pack::{
    CardDefId,
    game_pack::{ArchivedBaseStatValue, symbol_tag},
};

use super::{
    ExprKind, ExprRef, PlaySpecError, Reader, SymbolRef, TargetSpecRef, TextRef, invalid, unique,
    unsigned,
};
use crate::{
    ArchivedCellValue, RuleProgram,
    eval::{EvalContext, EvalError, ExprHost},
    vm::{Bindings, Origin, VmValue},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChainEntryKind {
    Card,
    Activated,
    Triggered,
}

/// Public details from the match host's current chain. Keep the original
/// announced object references here, including subsequent target declarations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FinalizedChainItem<'a> {
    pub id: u32,
    pub controller: SeatId,
    pub card: CardDefId,
    pub kind: ChainEntryKind,
    pub declared_objects: &'a [EntityRef],
}

pub struct ChainTargetRef<'a> {
    pub bind: TextRef<'a>,
    pub valid: TextRef<'a>,
    pub controlled_by_actor: Option<TextRef<'a>>,
    pub kinds: Vec<ChainEntryKind>,
    pub card_type: Option<SymbolRef<'a>>,
    pub opponent_only: bool,
    pub after_target: Option<TextRef<'a>>,
    pub printed_limits: Vec<PrintedLimitRef<'a>>,
    pub read_printed_stat: Option<ReadPrintedStatRef<'a>>,
    pub objects: Option<ChainObjectsRef>,
    play_slot: u32,
    program: RuleProgram<'a>,
    preceding_filter: Option<ExprRef>,
}

impl fmt::Debug for ChainTargetRef<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChainTargetRef")
            .field("bind", &self.bind)
            .field("kinds", &self.kinds)
            .field("after_target", &self.after_target)
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PrintedLimitRef<'a> {
    pub stat: SymbolRef<'a>,
    pub minimum: u16,
    pub maximum: u16,
}

#[derive(Clone, Copy, Debug)]
pub struct ReadPrintedStatRef<'a> {
    pub stat: SymbolRef<'a>,
    pub bind: TextRef<'a>,
}

#[derive(Clone, Copy, Debug)]
pub struct ChainObjectsRef {
    pub filter: ExprRef,
    pub minimum: u16,
    pub maximum: u16,
    pub includes_previous_target: bool,
}

/// The original selected item and preceding object, locked before payment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChainTargetChoice {
    play_slot: u32,
    item: u32,
    actor: SeatId,
    source: EntityRef,
    preceding: Option<EntityRef>,
}

pub struct ChainResolution<'a, H> {
    pub choice: ChainTargetChoice,
    pub items: &'a [FinalizedChainItem<'a>],
    pub host: &'a H,
}

impl ChainTargetChoice {
    pub const fn item(self) -> u32 {
        self.item
    }
}

impl ChainTargetRef<'_> {
    /// Preserve the publicly announced order, using only finalized entries
    /// supplied by the match host. None of the search touches a private zone.
    pub fn options<H: ExprHost + ?Sized>(
        &self,
        context: &EvalContext<'_, '_, H>,
        items: &[FinalizedChainItem<'_>],
    ) -> Result<Vec<u32>, EvalError> {
        let Some(preceding) = self.preceding(context, false)? else {
            return Ok(Vec::new());
        };
        let mut options = Vec::new();
        for item in items {
            if self.matches(context, item, preceding)? {
                options.push(item.id);
            }
        }
        Ok(options)
    }

    pub fn choose<H: ExprHost + ?Sized>(
        &self,
        context: &EvalContext<'_, '_, H>,
        items: &[FinalizedChainItem<'_>],
        item: u32,
    ) -> Result<Option<ChainTargetChoice>, EvalError> {
        let Some(preceding) = self.preceding(context, false)? else {
            return Ok(None);
        };
        let Some(found) = items.iter().find(|entry| entry.id == item) else {
            return Ok(None);
        };
        if !self.matches(context, found, preceding)? {
            return Ok(None);
        }
        Ok(Some(ChainTargetChoice {
            play_slot: self.play_slot,
            item,
            actor: context.actor,
            source: context.source,
            preceding,
        }))
    }

    /// Use current, revalidated entity targets for the effect, and the original
    /// chosen chain item. A vanished or newly ineligible item gives a false
    /// input so instructions independent of that target can still run.
    pub(crate) fn resolution_inputs<H: ExprHost + ?Sized>(
        &self,
        context: &EvalContext<'_, '_, H>,
        origin: Origin,
        choice: ChainTargetChoice,
        items: &[FinalizedChainItem<'_>],
    ) -> Result<Option<Bindings>, EvalError> {
        let Some(current) = origin.chain_item else {
            return Ok(None);
        };
        let live_preceding = self.preceding(context, true)?.flatten();
        if choice.play_slot != self.play_slot
            || choice.actor != origin.actor
            || choice.source.entity != origin.source.entity
            || choice.item >= current
            || (live_preceding.is_some() && live_preceding != choice.preceding)
        {
            return Ok(None);
        }
        let mut eligible = None;
        if let Some(item) = items.iter().find(|item| item.id == choice.item)
            && self.matches(context, item, live_preceding)?
        {
            eligible = Some(item);
        }

        let mut inputs = Bindings::new();
        inputs.insert(self.bind.index, VmValue::ChainItem(choice.item));
        inputs.insert(self.valid.index, VmValue::Bool(eligible.is_some()));
        if let Some(key) = self.controlled_by_actor {
            let controlled = eligible.is_some_and(|item| item.controller == choice.actor);
            inputs.insert(key.index, VmValue::Bool(controlled));
        }
        if let Some(read) = self.read_printed_stat {
            let amount = eligible
                .map(|item| printed_stat(context, item.card, read.stat.id))
                .transpose()?
                .unwrap_or_default();
            inputs.insert(read.bind.index, VmValue::Int(amount));
        }
        Ok(Some(inputs))
    }

    fn preceding<H: ExprHost + ?Sized>(
        &self,
        context: &EvalContext<'_, '_, H>,
        resolving: bool,
    ) -> Result<Option<Option<EntityRef>>, EvalError> {
        let (Some(role), Some(filter)) = (self.after_target, self.preceding_filter) else {
            return Ok(Some(None));
        };
        let Some([entity]) = context.targets.get(&role.index).map(Vec::as_slice) else {
            return Ok(None);
        };
        let selection = EvalContext {
            program: self.program,
            ..*context
        };
        let valid = selection.host.is_live(*entity)
            && if resolving {
                selection.filter_at_resolution(filter.index, *entity)?
            } else {
                selection.filter(filter.index, *entity)?
            };
        Ok(valid.then_some(Some(*entity)))
    }

    fn matches<H: ExprHost + ?Sized>(
        &self,
        context: &EvalContext<'_, '_, H>,
        item: &FinalizedChainItem<'_>,
        preceding: Option<EntityRef>,
    ) -> Result<bool, EvalError> {
        if !self.kinds.contains(&item.kind)
            || (self.opponent_only && item.controller == context.actor)
        {
            return Ok(false);
        }
        if let Some(card_type) = self.card_type
            && item.kind == ChainEntryKind::Card
        {
            let card = context
                .pack
                .cards
                .get(item.card.0 as usize)
                .ok_or(EvalError::Unavailable("chain item card definition"))?;
            if !card
                .card_type_mask
                .get((card_type.id / 64) as usize)
                .is_some_and(|word| word.to_native() & (1 << (card_type.id % 64)) != 0)
            {
                return Ok(false);
            }
        }
        for limit in &self.printed_limits {
            let value = printed_stat(context, item.card, limit.stat.id)?;
            if !(i32::from(limit.minimum)..=i32::from(limit.maximum)).contains(&value) {
                return Ok(false);
            }
        }
        let Some(objects) = self.objects else {
            return Ok(true);
        };
        let selection = EvalContext {
            program: self.program,
            ..*context
        };
        let mut selected = BTreeSet::new();
        for &target in item.declared_objects {
            if selection.host.is_live(target) && selection.filter(objects.filter.index, target)? {
                selected.insert(target);
            }
        }
        let includes = !objects.includes_previous_target
            || preceding.is_some_and(|entity| selected.contains(&entity));
        Ok(includes
            && (usize::from(objects.minimum)..=usize::from(objects.maximum))
                .contains(&selected.len()))
    }
}

fn printed_stat<H: ExprHost + ?Sized>(
    context: &EvalContext<'_, '_, H>,
    card: CardDefId,
    stat: u32,
) -> Result<i32, EvalError> {
    let card = context
        .pack
        .cards
        .get(card.0 as usize)
        .ok_or(EvalError::Unavailable("chain item card definition"))?;
    let amount = card
        .base_stats
        .iter()
        .find(|amount| amount.stat_id.to_native() == stat);
    match amount.map(|amount| &amount.value) {
        None => Ok(0),
        Some(ArchivedBaseStatValue::Int(value)) => i32::try_from(value.to_native())
            .map_err(|_| EvalError::Unavailable("chain item printed stat")),
        Some(ArchivedBaseStatValue::Unsigned(value)) => i32::try_from(value.to_native())
            .map_err(|_| EvalError::Unavailable("chain item printed stat")),
        _ => Err(EvalError::Unavailable("chain item printed stat")),
    }
}

pub(super) fn read_chain_target<'a>(
    reader: Reader<'a>,
    value: &ArchivedCellValue,
    play_slot: u32,
    targets: &[TargetSpecRef<'a>],
) -> Result<ChainTargetRef<'a>, PlaySpecError> {
    let fields = reader
        .node(value, "chain_target")?
        .expect_tag("chain_target")?
        .shape(&[
            "bind",
            "valid",
            "controlled_by_actor",
            "kinds",
            "card_type",
            "opponent_only",
            "after_target",
            "printed_limits",
            "read_printed_stat",
            "objects",
        ])?;
    let bind = fields.text("bind")?;
    let valid = fields.text("valid")?;
    let controlled_by_actor = fields.optional("controlled_by_actor", |v| {
        reader.text(v, "controlled_by_actor")
    })?;
    let kinds = fields.list("kinds", |value| {
        let ArchivedCellValue::Unsigned(tag) = value else {
            return Err(invalid("chain_target.kinds"));
        };
        match tag.to_native() {
            t if t == u64::from(symbol_tag("card")) => Ok(ChainEntryKind::Card),
            t if t == u64::from(symbol_tag("activated")) => Ok(ChainEntryKind::Activated),
            t if t == u64::from(symbol_tag("triggered")) => Ok(ChainEntryKind::Triggered),
            _ => Err(invalid("chain_target.kinds")),
        }
    })?;
    let card_type = fields.optional("card_type", |v| reader.symbol(v, "card_type"))?;
    let opponent_only = fields.boolean("opponent_only")?;
    let after_target = fields.optional("after_target", |v| reader.text(v, "after_target"))?;
    let printed_limits = fields.list("printed_limits", |v| {
        let fields = reader
            .node(v, "printed_limits")?
            .expect_tag("printed_limits")?
            .shape(&["stat", "minimum", "maximum"])?;
        let minimum = unsigned(fields.value("minimum")?, "minimum")?;
        let maximum = unsigned(fields.value("maximum")?, "maximum")?;
        if maximum < minimum {
            return Err(invalid("printed_limits"));
        }
        Ok(PrintedLimitRef {
            stat: fields.symbol("stat", "stat")?,
            minimum,
            maximum,
        })
    })?;
    let read_printed_stat = fields.optional("read_printed_stat", |v| {
        let fields = reader
            .node(v, "read_printed_stat")?
            .expect_tag("read_printed_stat")?
            .shape(&["stat", "bind"])?;
        Ok(ReadPrintedStatRef {
            stat: fields.symbol("stat", "stat")?,
            bind: fields.text("bind")?,
        })
    })?;
    let objects = fields.optional("objects", |v| {
        let fields = reader.node(v, "objects")?.expect_tag("objects")?.shape(&[
            "filter",
            "minimum",
            "maximum",
            "includes_previous_target",
        ])?;
        let minimum = unsigned(fields.value("minimum")?, "minimum")?;
        let maximum = unsigned(fields.value("maximum")?, "maximum")?;
        let includes_previous_target = fields.boolean("includes_previous_target")?;
        if maximum < minimum
            || (includes_previous_target && (after_target.is_none() || minimum == 0))
        {
            return Err(invalid("chain_target.objects"));
        }
        Ok(ChainObjectsRef {
            filter: reader.expr(fields.value("filter")?, "filter", ExprKind::Filter)?,
            minimum,
            maximum,
            includes_previous_target,
        })
    })?;
    unique(
        [
            Some(bind),
            Some(valid),
            controlled_by_actor,
            read_printed_stat.map(|read| read.bind),
        ]
        .into_iter()
        .flatten()
        .chain(targets.iter().map(|target| target.bind)),
        "chain_target.binds",
    )?;
    if printed_limits
        .iter()
        .map(|limit| limit.stat.index)
        .collect::<BTreeSet<_>>()
        .len()
        != printed_limits.len()
    {
        return Err(invalid("chain_target.printed_limits"));
    }
    if kinds.is_empty()
        || kinds
            .iter()
            .enumerate()
            .any(|(index, kind)| kinds[..index].contains(kind))
        || (card_type.is_some() && !kinds.contains(&ChainEntryKind::Card))
        || ((!printed_limits.is_empty() || read_printed_stat.is_some())
            && kinds.as_slice() != [ChainEntryKind::Card])
        || after_target.is_some_and(|name| {
            !targets
                .iter()
                .any(|target| target.bind == name && target.count == [1, 1])
        })
    {
        return Err(invalid("chain_target"));
    }
    let preceding_filter = after_target.and_then(|name| {
        targets
            .iter()
            .find(|target| target.bind == name)
            .map(|target| target.item_filter)
    });
    Ok(ChainTargetRef {
        bind,
        valid,
        controlled_by_actor,
        kinds,
        card_type,
        opponent_only,
        after_target,
        printed_limits,
        read_printed_stat,
        objects,
        play_slot,
        program: reader.program,
        preceding_filter,
    })
}
