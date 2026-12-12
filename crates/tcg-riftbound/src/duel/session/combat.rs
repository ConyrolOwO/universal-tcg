//! Advance combat and scoring without crossing native trigger or choice boundaries.

use tcg_core::{SeatId, random::RngSource};

use crate::{
    combat::{
        AssignmentAnswer, AssignmentRequest, AssignmentRules, Combat, CombatError, CombatProgress,
        CombatUnit,
    },
    combat_apply::{CombatInput, CombatReceipt, OrdinaryCombat},
    movement::ShowdownStart,
    points::BattlefieldScore,
    priority::Window,
};

use super::super::{Duel, MatchError, Result};
use super::score_policy;

pub(super) enum ShowdownStep {
    Choice(AssignmentRequest),
    Progressed,
    Finished,
}

#[derive(Clone, Default)]
pub(super) struct ShowdownFlow {
    stage: Stage,
}

#[derive(Clone, Default)]
enum Stage {
    #[default]
    Start,
    Assign {
        showdown: ShowdownStart,
        roster: Vec<CombatUnit>,
        combat: Box<Combat>,
    },
    Victory(Box<CombatReceipt>),
    Control,
    Conquer(BattlefieldScore),
    Finish,
}

impl ShowdownFlow {
    /// The session drives native pending choices and Chain events between steps.
    pub(super) fn advance<R: RngSource + Clone>(
        &mut self,
        duel: &mut Duel<'_, R>,
        observe: &mut impl FnMut(tcg_core::ZoneId, &[CombatUnit]),
    ) -> Result<ShowdownStep> {
        let priority = duel.turn().priority();
        let window = priority.window();
        if window == Window::Ended {
            self.stage = Stage::Start;
            return Ok(ShowdownStep::Finished);
        }
        if window != Window::FinishShowdown {
            return Err(MatchError::Window(window).into());
        }
        duel.require_no_pending_triggers()?;

        let rules = AssignmentRules::default();

        if matches!(self.stage, Stage::Start) {
            let current = priority.showdown().ok_or(MatchError::Window(window))?;
            let ledger = duel
                .showdown_ledger
                .as_ref()
                .ok_or(MatchError::Window(window))?;
            self.stage = if ledger.is_combat() {
                let previous_controller = duel
                    .battlefield_control()
                    .iter()
                    .find(|field| field.site == current.battlefield)
                    .and_then(|field| field.controller);
                Stage::Assign {
                    showdown: ShowdownStart {
                        battlefield: current.battlefield,
                        attacker: current.attacker,
                        previous_controller,
                        combat: true,
                    },
                    roster: duel.combat_roster()?,
                    combat: Box::new(duel.prepare_combat_assignment(rules)?),
                }
            } else {
                Stage::Control
            };
        }

        if let Stage::Assign {
            showdown, roster, ..
        } = &self.stage
        {
            observe(showdown.battlefield, roster);
        }
        self.stage = match &mut self.stage {
            Stage::Start => unreachable!("initialized above"),
            Stage::Assign {
                showdown,
                roster,
                combat,
            } => match combat.advance()? {
                CombatProgress::Awaiting(request) => {
                    return Ok(ShowdownStep::Choice(request.clone()));
                }
                CombatProgress::Resolved(outcome) => {
                    let receipt = duel.apply_combat(
                        CombatInput {
                            showdown: *showdown,
                            roster,
                            outcome,
                            rules,
                        },
                        &OrdinaryCombat,
                    );
                    match receipt {
                        Ok(receipt) => {
                            // Collect replacement and death events in the same APNAP wave.
                            let captured = duel.capture_combat_deaths(&receipt);
                            self.stage = Stage::Victory(Box::new(receipt));
                            captured?;
                            return Ok(ShowdownStep::Progressed);
                        }
                        Err(error)
                            if matches!(
                                error.downcast_ref::<MatchError>(),
                                Some(MatchError::PendingDeathReplacement)
                            ) && duel.board_resolution.has_pending() =>
                        {
                            // Replay the same frozen assignment when APNAP chooses.
                            return Ok(ShowdownStep::Progressed);
                        }
                        Err(error) => return Err(error),
                    }
                }
            },
            Stage::Victory(receipt) => {
                duel.combat_victory(receipt)?;
                Stage::Control
            }
            Stage::Control => duel
                .update_showdown_control()?
                .conquer
                .map_or(Stage::Finish, Stage::Conquer),
            Stage::Conquer(score) => {
                duel.score(*score, score_policy(duel))?;
                Stage::Finish
            }
            Stage::Finish => {
                duel.finish_showdown()?;
                self.stage = Stage::Start;
                return Ok(ShowdownStep::Finished);
            }
        };
        Ok(ShowdownStep::Progressed)
    }

    pub(super) fn submit(
        &mut self,
        actor: SeatId,
        request: u32,
        answer: AssignmentAnswer,
    ) -> Result<()> {
        let Stage::Assign { combat, .. } = &mut self.stage else {
            return Err(CombatError::InvalidChoice.into());
        };
        combat.submit(actor, request, answer)?;
        Ok(())
    }
}
