//! Reselect already-declared targets after a change during spell priority.

use tcg_core::play::{SameZoneReselection, StatBudgetReselection};

use super::*;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum TargetRepairSelection {
    Stat {
        limit: u32,
        selection: StatBudgetReselection,
    },
    SameZone(SameZoneReselection),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct SpellTargetRepair {
    pub item: ChainId,
    pub actor: SeatId,
    pub execution: u16,
    pub selection: TargetRepairSelection,
}

impl<'p> Spells<'p> {
    pub(super) fn repair_selection(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        item: &CastSpell,
        spec: &PlaySpecRef<'_>,
        policy: &impl PlayPolicy,
        group: &CheckedGroup,
    ) -> Option<TargetRepairSelection> {
        if let Some((_, budget)) = stat_budget::ordinary_budget(spec) {
            let host = context.board.expressions(context.world);
            let selection = budget.reselection(context.world, policy, &item.paid, group, &host)?;
            return Some(TargetRepairSelection::Stat {
                limit: budget.limit,
                selection,
            });
        }
        let [rule] = spec.targets.as_slice() else {
            return None;
        };
        let node = spec.program().node(rule.group_constraint?.index).ok()?;
        if node.tag.to_native() != symbol_tag("same_zone") {
            return None;
        }
        SameZoneReselection::new(context.world, policy, &item.paid, group)
            .map(TargetRepairSelection::SameZone)
    }

    pub(crate) fn resume_target_repair(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        item: &CastSpell,
        repair: &SpellTargetRepair,
        answer: &[EntityRef],
    ) -> Result<Vm<'p>, SpellError> {
        if priority.window() != Window::Resolving(repair.item) || item.paid.actor != repair.actor {
            return Err(SpellError::StaleDeclaration);
        }
        let spec = self
            .cached_play(item.definition)?
            .map(Arc::as_ref)
            .ok_or(SpellError::Unsupported(item.definition))?;
        let [rule] = spec.targets.as_slice() else {
            return Err(SpellError::StaleDeclaration);
        };
        let announced = spec
            .resolution_targets_with_extra(
                &item.paid.receipt,
                &item.paid.targets,
                item.base_repeats,
            )?
            .nth(usize::from(repair.execution))
            .ok_or(SpellError::StaleDeclaration)?;
        let policy = SpellPolicy {
            rules: self,
            board: context.board,
            rune_rules: context.rune_rules,
            spec,
            announced: announced_bindings(spec, announced),
            timing: u16::MAX,
            locked_target: item.origin.locked_target_zone(spec),
            reveal: None,
        };
        let targets = match &repair.selection {
            TargetRepairSelection::Stat { selection, .. } => {
                let (_, budget) =
                    stat_budget::ordinary_budget(spec).ok_or(SpellError::StaleDeclaration)?;
                let view = context.board.expressions(context.world);
                selection.resolve(context.world, &policy, answer, |target| {
                    budget.weight(&view, target)
                })
            }
            TargetRepairSelection::SameZone(selection) => {
                selection.resolve(context.world, &policy, answer)
            }
        }
        .ok_or(SpellError::WrongTargetShape)?;
        self.start_prepared_execution(
            context,
            priority,
            repair.item,
            item,
            PreparedSpellExecution {
                mode: None,
                targets: TargetBindings::from([(rule.bind.index, targets)]),
                chain_index: repair.execution,
            },
        )
    }
}
