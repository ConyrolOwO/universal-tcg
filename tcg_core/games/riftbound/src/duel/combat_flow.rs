//! 移动对决开启、战斗伤害结算、战死捕获与控制权收尾流程。

use super::*;

impl<'p, R: RngSource + Clone> Duel<'p, R> {
    /// Called after the Move's successful events and their triggers are processed.
    pub fn open_move_showdown(
        &mut self,
        moved: &MoveReceipt,
        has_pending_attack: bool,
    ) -> Result<bool> {
        self.require_no_pending_triggers()?;
        let Some(showdown) = moved.showdown(
            &self.movement(),
            &self.entry.world,
            self.battlefield_control(),
        ) else {
            return Ok(false);
        };
        self.open_showdown_members(showdown, has_pending_attack)?;
        Ok(true)
    }

    pub(super) fn open_showdown_members(
        &mut self,
        showdown: ShowdownStart,
        has_pending_attack: bool,
    ) -> Result<()> {
        let ledger = self.rules.showdown_members.open(&self.view(), showdown)?;
        let priority = self.turn.priority_mut();
        if priority.window() == Window::BetweenTurns {
            priority.open_turn_step_showdown(
                showdown.battlefield,
                showdown.attacker,
                has_pending_attack,
            )?;
        } else {
            priority.open_showdown(showdown.battlefield, showdown.attacker, has_pending_attack)?;
        }
        self.showdown_ledger = Some(ledger);
        self.facts.showdown_site = Some(showdown.battlefield);
        self.combat_victory_dispatched = false;
        self.capture_showdown_beginning(showdown.attacker, showdown.battlefield)?;
        self.capture_showdown_role_gains()?;
        self.capture_mighty_crossings()?;
        self.observe_live_static_modifiers();
        Ok(())
    }

    /// Apply finalized assignments after both Focus passes. Death events
    /// are captured before the later combat victory and control checks.
    pub fn apply_combat(
        &mut self,
        mut input: CombatInput<'_>,
        policy: &impl CombatPolicy,
    ) -> Result<CombatReceipt> {
        self.require_no_pending_triggers()?;
        let board_rules = self.combat_assignment_rules();
        input.rules.ignore_attacker_targets_tank |= board_rules.ignore_attacker_targets_tank;
        input.rules.ignore_defender_targets_tank |= board_rules.ignore_defender_targets_tank;
        input.rules.recall_defenders_on_tie |= board_rules.recall_defenders_on_tie;
        let priority = self.turn.priority();
        let window = priority.window();
        if window != Window::FinishShowdown
            || !priority.showdown().is_some_and(|showdown| {
                showdown.attacker == input.showdown.attacker
                    && showdown.battlefield == input.showdown.battlefield
            })
        {
            return Err(MatchError::Window(window).into());
        }
        let controllers = self
            .rules
            .damage
            .lethal_controllers(&self.view(), self.zones());
        let needs_replacements =
            input.showdown.combat && self.combat_can_replace_deaths(input.roster);
        let turn = self
            .board_resolution
            .combat_turn(self.turn.active(), self.turn.turn());
        let choices = self.board_resolution.combat_choices(input)?;
        let effects = &self.rules.battlefield_effects;
        let mut pending = None;
        let replace =
            |state: &mut CombatState<'_, '_>,
             undo: &mut Vec<(EntityRef, i32)>,
             deaths: &[(crate::combat_apply::UnitBeforeCombatEvent, bool)]| {
                use crate::{
                    battlefield_effects::CombatReplacementProgress,
                    combat_apply::{CombatApplyError, CombatRuleStage},
                };
                let progress = effects
                    .replace_combat_deaths(
                        state,
                        undo,
                        input.showdown.attacker,
                        deaths,
                        turn,
                        choices,
                    )
                    .map_err(|error| VmError::HostFailure(error.to_string()))?;
                match progress {
                    CombatReplacementProgress::Applied(receipt) => Ok(receipt),
                    CombatReplacementProgress::Awaiting(next) => {
                        pending = Some(next);
                        Err(CombatApplyError::NeedsHost {
                            stage: CombatRuleStage::Defeat,
                            unit: deaths[0].0.lki.entity,
                        })
                    }
                }
            };
        let has_immunity = input
            .outcome
            .damage
            .iter()
            .any(|hit| self.rules.damage.immune(&self.view(), hit.target));
        let mut state = CombatState {
            world: &mut self.entry.world,
            facts: &mut self.facts,
            model: &self.board,
            history: self.turn.history(),
            pools: Some(&self.resources),
        };
        let receipt = if !has_immunity && self.damage_effects.shields.is_empty() && controllers == 0
        {
            if needs_replacements {
                self.rules
                    .combat
                    .apply_with_replacements(&mut state, input, policy, replace)
            } else {
                self.rules.combat.apply(&mut state, input, policy)
            }
        } else {
            let adjusted = damage_rules::CombatDamagePolicy {
                damage_rules: &self.rules.damage,
                delegate: policy,
                original_shields: &self.damage_effects.shields,
                shields: self.damage_effects.shields.clone().into(),
                credits: self.damage_effects.credits.clone().into(),
                controllers,
            };
            let receipt = if needs_replacements {
                self.rules
                    .combat
                    .apply_with_replacements(&mut state, input, &adjusted, replace)
            } else {
                self.rules.combat.apply(&mut state, input, &adjusted)
            };
            if receipt.is_ok() {
                self.damage_effects.shields = adjusted.shields.into_inner();
                self.damage_effects
                    .shields
                    .retain(damage_rules::DamageShield::has_remaining);
            }
            receipt
        };
        if let Some(next) = pending {
            self.suspend_combat_death(input, next)?;
            return Err(MatchError::PendingDeathReplacement.into());
        }
        let receipt = receipt?;
        self.commit_paid_death_replacements(
            &receipt.death_replacements.applied,
            receipt.death_replacements.pools_after.as_deref(),
        )?;
        self.complete_combat_death_choices();
        if input.showdown.combat {
            self.damage_effects.credits.clear();
        }
        Ok(receipt)
    }

    pub fn capture_combat_deaths(&mut self, combat: &CombatReceipt) -> Result<()> {
        for hit in &combat.damage {
            self.capture_unit_damage(hit.before, hit.placed)?;
        }
        self.capture_combat_death_replacements(&combat.death_replacements)?;
        for recall in &combat.recalls {
            self.move_host_attachments(recall.object, recall.base)?;
        }
        let mut casualties = tcg_core::SeatMask::EMPTY;
        for event in combat.death_events() {
            let death = event.payload;
            casualties = casualties.union(tcg_core::SeatMask::one(death.before.controller()));
            let captured = Event {
                kind: event.kind,
                intent_kind: event.intent_kind,
                actor: event.actor,
                cause: event.cause,
                audience: event.audience,
                timing: event.timing,
                payload: Committed {
                    subject: Some(TriggerSubject {
                        object: death.before.lki.entity,
                        controller: death.before.controller(),
                    }),
                    from: Some(death.before.lki.location.zone),
                    to: Some(death.trash),
                    ..Committed::default()
                },
                lki: event.lki,
            };
            self.capture_death_event(&captured, death.before)?;
            if let Some(kind) = self.event_kind("unit_killed")
                && let Some(hit) = combat.damage.iter().find(|hit| {
                    hit.before.lki.entity == death.before.lki.entity
                        && hit.placed > 0
                        && hit.assigner != death.before.controller()
                })
            {
                let killed = Event {
                    kind,
                    intent_kind: IntentKind(kind.0),
                    actor: Some(hit.assigner),
                    ..captured
                };
                let pending_start = self.pending_triggers.len();
                let observers = self.rules.triggers.capture_death_board(
                    &self.entry.world,
                    &self.view(),
                    &killed,
                    death.before,
                    self.turn.active(),
                )?;
                self.append_trigger_captures(observers)?;
                self.capture_delayed_with_snapshot(&killed, Some(death.before))?;
                self.observe_causal_from_pending(&killed, pending_start);
            }
        }
        self.capture_unit_deaths(casualties)?;
        self.recall_unattached_equipment()?;
        Ok(())
    }

    pub fn combat_victory(&mut self, receipt: &CombatReceipt) -> Result<Option<CombatVictory>> {
        if self.has_combat_death_choice() {
            return Err(MatchError::PendingDeathReplacement.into());
        }
        self.require_no_pending_triggers()?;
        let state = CombatState {
            world: &mut self.entry.world,
            facts: &mut self.facts,
            model: &self.board,
            history: self.turn.history(),
            pools: Some(&self.resources),
        };
        let victory = self.rules.combat.victory(&state, receipt)?;
        if let Some(ledger) = &mut self.showdown_ledger {
            ledger.record_assignment(receipt);
        }
        if !self.combat_victory_dispatched
            && let Some(result) = victory
            && let Some(winner) = result.winner
        {
            // CR 468 (42036). The winner's legends listen to the player event,
            // independently of battlefield and surviving member abilities.
            if !self.rules.compat.prior_wave_four() {
                self.capture_local_field("combat_win", winner, result.site)?;
            }
            self.capture_local_field("local_battlefield_combat_win", winner, result.site)?;
            if let Some(kind) = self.event_kind("combat_member_win") {
                for &member in &receipt.members {
                    if self.entity_zone(member) == Some(result.site)
                        && self.controller(member) == Some(winner)
                    {
                        let mut event =
                            self.caused_board_event(kind, winner, Some(member), Some(member));
                        event.payload.to = Some(result.site);
                        self.capture_event(&event, |_, _| 0)?;
                    }
                }
            }
            self.combat_victory_dispatched = true;
        }
        Ok(victory)
    }

    /// Run after combat-win observers. The returned Conquer can now be scored.
    pub fn update_showdown_control(&mut self) -> Result<CombatControl> {
        if self.has_combat_death_choice() {
            return Err(MatchError::PendingDeathReplacement.into());
        }
        self.require_no_pending_triggers()?;
        let priority = self.turn.priority();
        if priority.window() != Window::FinishShowdown {
            return Err(MatchError::Window(priority.window()).into());
        }
        let site = priority.showdown().expect("showdown exists").battlefield;
        let index = self
            .fields
            .iter()
            .position(|field| field.site == site)
            .ok_or(MatchError::MissingSymbol("showdown site"))?;
        let state = CombatState {
            world: &mut self.entry.world,
            facts: &mut self.facts,
            model: &self.board,
            history: self.turn.history(),
            pools: Some(&self.resources),
        };
        let control = self
            .rules
            .combat
            .control_change(&state, self.fields[index])?;
        if control.previous.controller != control.next.controller {
            self.trash_displaced_hidden(site, control.next.controller)?;
        }
        self.fields[index] = control.next;
        self.uncontrolled_conquest = control
            .conquer
            .filter(|_| control.previous.controller.is_none())
            .map(|score| score.site);
        self.sync_site_controllers();
        Ok(control)
    }

    pub fn finish_showdown(&mut self) -> Result<()> {
        if self.has_combat_death_choice() {
            return Err(MatchError::PendingDeathReplacement.into());
        }
        self.require_no_pending_triggers()?;
        self.uncontrolled_conquest = None;
        if self.turn.priority().window() == Window::FinishShowdown
            && let Some(winner) = self.turn.scores().winner(self.threshold)
        {
            self.turn.finish(winner);
            self.clear_finished_information()?;
            self.showdown_ledger = None;
            return Ok(());
        }
        if self.turn.phase() == TurnPhase::Main {
            self.turn.priority_mut().finish_showdown()?;
        } else {
            self.turn.priority_mut().finish_turn_step_showdown()?;
        }
        self.capture_ending_combat_members()?;
        self.capture_mighty_crossings()?;
        self.open_queued_move_contest()
    }
}
