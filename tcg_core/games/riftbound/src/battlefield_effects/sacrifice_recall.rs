//! Elective once-per-turn recalls paid by killing another unit.

use super::*;
use tcg_core::CardDefId;
use tcg_ir::{
    ArchivedCellValue,
    eval::EvalContext,
    replacement_spec::{IntentSubject, read_replacement_spec},
    vm::Origin,
};
use tcg_pack::{game_pack::Opcode, symbol_tag};

pub(super) const RULE: &str = "rules-once-sacrifice-recall";

impl BattlefieldEffects<'_> {
    pub(crate) fn has_sacrifice_recall(&self, card: CardDefId) -> bool {
        self.sacrifice_recall.contains_key(&card)
    }

    pub(super) fn sacrifice_recall_choices(
        &self,
        state: &CombatState<'_, '_>,
        draft: &DepartureDraft,
        subject: IntentSubject,
        choices: &mut Vec<DeathChoice>,
    ) -> Result<(), BattlefieldEffectError> {
        let card = draft.before.lki.state.definition;
        let Some(&slot) = self.sacrifice_recall.get(&card) else {
            return Ok(());
        };
        let source = draft.before.lki.entity;
        if state.facts.sacrifice_recalls_this_turn.contains(&source) {
            return Ok(());
        }
        let invalid = || BattlefieldEffectError::InvalidReplacement(RULE);
        let rule = read_replacement_spec(self.pack, card, slot).map_err(|_| invalid())?;
        let actor = draft.before.controller();
        let origin = Origin {
            actor,
            source,
            chain_item: None,
        };
        let view = state.view();
        if rule
            .qualify(&view, origin, subject)
            .map_err(|_| invalid())?
            .is_none_or(|rule| rule.chooser != Some(actor))
        {
            return Ok(());
        }
        let program = rule.program();
        let expected = [
            Opcode::ReplaceOriginal,
            Opcode::SelectCards,
            Opcode::EmitIntent,
            Opcode::EmitIntent,
            Opcode::EmitIntent,
            Opcode::Branch,
        ];
        if !rule.optional
            || rule.body.len() != expected.len()
            || rule
                .body
                .iter()
                .zip(expected)
                .any(|(&index, op)| program.opcode(index).ok() != Some(op))
        {
            return Err(invalid());
        }
        let filter = program
            .instruction_fields(rule.body[1])
            .map_err(|_| invalid())?
            .iter()
            .find_map(|cell| {
                if cell.key.to_native() == symbol_tag("filter")
                    && let ArchivedCellValue::Node(node) = &cell.value
                {
                    Some(node.to_native())
                } else {
                    None
                }
            })
            .ok_or_else(invalid)?;
        let context = EvalContext {
            program,
            pack: self.pack,
            host: &view,
            actor,
            source,
            registers: &Default::default(),
            inputs: &Default::default(),
            targets: &Default::default(),
        };
        let choice = DeathChoice {
            kind: ReplacementKind::DeclineSacrificeRecall,
            target: source,
            source,
            source_card: card,
            sacrifice: None,
            source_controller: actor,
            registration: None,
        };
        // The payment sees the board before the lethal wave, including other
        // units the same wave is about to kill. The IR filter excludes self.
        let start = choices.len();
        for zone in self.board_sites(state)? {
            for ally in self.board.unit_members(state, zone)? {
                if context.filter(filter, ally).map_err(|_| invalid())? {
                    choices.push(DeathChoice {
                        kind: ReplacementKind::SacrificeRecall,
                        sacrifice: Some(ally),
                        ..choice
                    });
                }
            }
        }
        if choices.len() != start {
            choices.push(choice);
        }
        Ok(())
    }
}

/// Only persist usage once the board transaction has actually committed.
pub(crate) fn record_sacrifice_recalls(
    state: &mut CombatState<'_, '_>,
    replacements: &[AppliedDeathReplacement],
) {
    for replacement in replacements {
        if replacement.sacrifice.is_some() {
            state
                .facts
                .sacrifice_recalls_this_turn
                .insert(replacement.choice.target);
        }
    }
}
