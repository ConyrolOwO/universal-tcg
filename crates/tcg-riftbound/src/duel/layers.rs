use tcg_core::derived::{LayerDuration, LayerOp, LayerPredicate};
use tcg_ir::vm::{Duration, VmModifier};

use super::*;

fn layer_operation(modifier: VmModifier) -> Result<LayerOp> {
    Ok(match modifier {
        VmModifier::SetStat { stat, amount } => LayerOp::SetStat {
            index: u8::try_from(stat)?,
            value: amount,
        },
        VmModifier::AddStat { stat, amount } => LayerOp::AddStat {
            index: u8::try_from(stat)?,
            amount,
        },
        VmModifier::MultiplyStat { stat, amount } => LayerOp::MultiplyStat {
            index: u8::try_from(stat)?,
            factor: amount,
        },
        VmModifier::SwapStats { left, right } => LayerOp::SwapStats {
            left: u8::try_from(left)?,
            right: u8::try_from(right)?,
        },
        VmModifier::AddKeyword {
            keyword,
            argument: None,
        } => LayerOp::Keyword {
            keyword: u8::try_from(keyword)?,
            present: true,
        },
        VmModifier::RemoveKeyword(keyword) => LayerOp::Keyword {
            keyword: u8::try_from(keyword)?,
            present: false,
        },
        other => {
            return Err(
                VmError::HostFailure(format!("unhandled Riftbound modifier {other:?}")).into(),
            );
        }
    })
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn add_board_modifiers(
        &mut self,
        targets: &[EntityRef],
        layer: u32,
        modifier: VmModifier,
        duration: Duration,
    ) -> Result<VmOutcome> {
        let layer = u8::try_from(layer)?;
        let operation = layer_operation(modifier)?;
        let duration = match duration {
            Duration::Static => LayerDuration::Ongoing,
            Duration::UntilEndOfTurn => LayerDuration::Until(u64::from(self.turn.turn()) + 1),
            other => {
                return Err(VmError::HostFailure(format!(
                    "unhandled Riftbound modifier duration {other:?}"
                ))
                .into());
            }
        };
        let sequence = self
            .layer_sequence
            .checked_add(1)
            .ok_or(VmError::HostFailure(
                "continuous effect sequence exhausted".into(),
            ))?;
        let rules: Vec<_> = targets
            .iter()
            .enumerate()
            .filter_map(|(index, &target)| {
                (self.is_live(target) && !targets[..index].contains(&target)).then_some(LayerRule {
                    layer,
                    timestamp: sequence,
                    source: None,
                    duration,
                    predicate: LayerPredicate::Entity(target),
                    operation,
                })
            })
            .collect();
        let count = i32::try_from(rules.len())?;
        if count > 0 {
            self.install_board_layers(self.runtime_layers.iter().chain(&rules).cloned())?;
            self.runtime_layers.extend(rules);
            self.layer_sequence = sequence;
            self.board_resolution.affects_lethality(self.turn.active());
        }
        Ok(applied(count, None))
    }

    pub(super) fn expire_board_layers(&mut self) -> Result<()> {
        let next_turn = u64::from(self.turn.turn());
        let world = &self.entry.world;
        self.runtime_layers.retain(|rule| {
            !matches!(rule.duration, LayerDuration::Until(end) if next_turn >= end)
                && !matches!(rule.predicate, LayerPredicate::Entity(target) if world.resolve_entity(target).is_none())
        });
        self.refresh_witness_layers()
    }

    pub(super) fn refresh_witness_layers(&self) -> Result<()> {
        self.install_board_layers(self.runtime_layers.iter().cloned())
    }

    fn install_board_layers(&self, runtime: impl Iterator<Item = LayerRule>) -> Result<()> {
        let mut rules = self.showdown_members.witness_might_layers(&self.view())?;
        rules.extend(runtime);
        Ok(self.board.replace_rules(rules)?)
    }
}
