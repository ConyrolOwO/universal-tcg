use tcg_ir::play_spec::completed_play::{PlayFacts, ReceiptPlacement};

use super::*;
use crate::{
    spells::{SpellError, SpellOrigin},
    triggers::Completed,
};

struct CompletedDetails {
    origin: ZoneId,
    destination: ZoneId,
    placement: Option<ReceiptPlacement>,
    disclosed: bool,
    deployment_kind: Option<DeploymentKind>,
    returned_energy: Option<i32>,
    facts: PlayFacts,
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn grant_entry_orientation(
        &mut self,
        player: SeatId,
        orientation: tcg_ir::vm::Orientation,
        next_only: bool,
    ) -> Result<VmOutcome> {
        if orientation != tcg_ir::vm::Orientation::Ready {
            return Err(MatchError::MissingSymbol("ready entry orientation").into());
        }
        let index = usize::from(player.index());
        if next_only {
            self.facts.next_unit_ready[index] = true;
        } else {
            self.facts.enter_ready_this_turn[index] = true;
        }
        Ok(applied(1, None))
    }

    pub(super) fn capture_completed_deployment(
        &mut self,
        id: ChainId,
        announced: &AnnouncedDeployment,
        entered: EnteredDeployment,
    ) -> Result<()> {
        self.bind_ending_unit(id, entered.object);
        self.finish_instructed_trigger(announced.paid.source, entered.object);
        let actor = entered.actor;
        let index = usize::from(actor.index());
        let ordinal = self.completed_ordinals[index]
            .checked_add(1)
            .and_then(NonZeroU16::new)
            .ok_or(MatchError::OrdinalOverflow)?;
        let play = CompletedPlay {
            object: entered.object,
            ..announced.completed_play(ordinal)
        };
        let disclosed = self.complete_show_off_deployment(id, entered);
        let captured = self.completed_play_captures(
            play,
            CompletedDetails {
                origin: announced.placement.origin,
                destination: entered.destination,
                placement: Some(announced.placement),
                disclosed,
                deployment_kind: Some(entered.kind),
                facts: announced.announcement_facts,
                returned_energy: announced.returned_energy,
            },
        )?;
        self.append_trigger_captures(captured)?;
        self.completed_ordinals[index] = ordinal.get();
        Ok(())
    }

    pub(super) fn capture_completed_board_play(
        &mut self,
        play: CompletedPlay<'_>,
        entered: EnteredDeployment,
        placement: Option<ReceiptPlacement>,
    ) -> Result<()> {
        let origin = placement.map_or(entered.from, |receipt| receipt.origin);
        let captured = self.completed_play_captures(
            play,
            CompletedDetails {
                origin,
                destination: entered.destination,
                placement,
                disclosed: false,
                deployment_kind: Some(entered.kind),
                facts: PlayFacts::default(),
                returned_energy: None,
            },
        )?;
        self.append_trigger_captures(captured)?;
        Ok(())
    }

    /// A successfully resolved physical Spell observes completion only after its Chain exit.
    pub(super) fn capture_completed_spell(
        &mut self,
        spell: &CastSpell,
        arrived: EntityRef,
    ) -> Result<()> {
        let actor = spell.paid.actor;
        let index = usize::from(actor.index());
        let ordinal = self.completed_ordinals[index]
            .checked_add(1)
            .and_then(NonZeroU16::new)
            .ok_or(MatchError::OrdinalOverflow)?;
        let zones = self.zones();
        // A transferred spell resolves for its controller but its placement
        // receipt still describes the original zone at finalization.
        let from = spell.finalized_by;
        let origin = match spell.origin() {
            SpellOrigin::Hand | SpellOrigin::InstructedHand => zones.owned(from, SeatZone::Hand),
            SpellOrigin::InstructedBanish | SpellOrigin::Banish => {
                zones.owned(self.owner(arrived).unwrap_or(from), SeatZone::Banish)
            }
            SpellOrigin::Trash | SpellOrigin::InstructedTrash => zones.owned(from, SeatZone::Trash),
            SpellOrigin::Concealed { private_zone, .. } => Some(private_zone),
        }
        .ok_or(SpellError::InvalidSource)?;
        let destination = self
            .entry
            .world
            .locate(arrived.entity)
            .ok_or(WorldError::NoEntity(arrived.entity))?
            .zone;
        let play = CompletedPlay {
            actor,
            object: arrived,
            definition: spell.definition,
            kind: CompletedPlayKind::Card {
                ordinal,
                payment: &spell.paid.receipt,
            },
        };
        let placement = ReceiptPlacement {
            origin,
            turn_player: self.turn.active(),
        };
        let captured = self.completed_play_captures(
            play,
            CompletedDetails {
                origin,
                destination,
                placement: Some(placement),
                disclosed: false,
                deployment_kind: None,
                facts: spell.announcement_facts,
                returned_energy: None,
            },
        )?;
        self.append_trigger_captures(captured)?;
        self.completed_ordinals[index] = ordinal.get();
        Ok(())
    }

    fn completed_play_captures(
        &mut self,
        play: CompletedPlay<'_>,
        CompletedDetails {
            origin,
            destination,
            placement,
            disclosed,
            deployment_kind,
            mut facts,
            returned_energy,
        }: CompletedDetails,
    ) -> Result<Vec<CapturedTrigger>> {
        let actor = play.actor;
        if self.world().zone(origin).is_some_and(|zone| {
            Some(u32::from(zone.kind)) != pack_symbol(self.pack, "zone", "hand")
        }) && let Some(symbol) = pack_symbol(self.pack, "play_fact", "played_outside_hand")
            && let Some(known) = facts.with(symbol)
        {
            facts = known;
        }
        if let CompletedPlayKind::Card { payment, .. } = play.kind
            && deployment_kind.is_none()
            && let Some(symbol) = pack_symbol(self.pack, "play_fact", "paid_four_energy")
        {
            let spent = self
                .rules
                .deployment
                .legend_resources()
                .spent_energy(payment, actor);
            if spent >= 4
                && let Some(known) = facts.with(symbol)
            {
                facts = known;
            }
        }
        if let Some(symbol) = pack_symbol(self.pack, "play_fact", "no_experience_paid")
            && let Some(xp) = pack_symbol(self.pack, "resource", "experience")
            && !matches!(play.kind, CompletedPlayKind::Card { payment, .. }
                if payment.spent_amount(actor, ResourceId(xp as u8)) > 0)
            && let Some(known) = facts.with(symbol)
        {
            facts = known;
        }
        if disclosed
            && let Some(symbol) =
                pack_symbol(self.pack, "play_fact", show_off::COMPLETED_DISCLOSURE)
            && let Some(known) = facts.with(symbol)
        {
            facts = known;
        }
        if self.turn.priority().showdown().is_some()
            && let Some(symbol) = pack_symbol(self.pack, "play_fact", "during_showdown")
            && let Some(known) = facts.with(symbol)
        {
            facts = known;
        }
        let subject = TriggerSubject {
            object: play.object,
            controller: self.controller(play.object).unwrap_or(actor),
        };
        let route_card_type =
            deployment_kind.map(|kind| self.rules.deployment.play_card_type(kind));
        // Snapshot the printed cost once. Discounts, alternative payments and
        // later zone changes must not change a completed play's event amount.
        let printed_energy = pack_symbol(self.pack, "stat", "energy")
            .and_then(|stat| self.view().printed_stat(play.object, stat));
        let mut captured = Vec::new();
        for name in [
            "immediate_completed_play",
            "completed_play_before_observers",
            "play_card",
            "completed_play",
            "completed_play_with_return",
            "completed_play_after_observers",
        ] {
            let Some(kind) = self.event_kind(name) else {
                continue;
            };
            let amount = if name == "completed_play_with_return" {
                if returned_energy.is_none() {
                    continue;
                }
                returned_energy
            } else {
                printed_energy
            };
            let immediate = name == "immediate_completed_play";
            if immediate && !self.rules.triggers.card_observes(play.definition, kind) {
                continue;
            }
            let basis = self.caused_board_event(kind, actor, None, Some(play.object));
            let event = Event {
                payload: Committed {
                    subject: Some(subject),
                    from: Some(origin),
                    to: Some(destination),
                    completed: Some(Completed {
                        play,
                        placement,
                        facts,
                        route_card_type,
                    }),
                    amount,
                },
                ..basis
            };
            let captures = self.rules.triggers.capture_filtered(
                &self.entry.world,
                &self.view(),
                &event,
                self.turn.active(),
                |_, _| 0,
                |donor| !immediate || donor == play.object,
            )?;
            if immediate {
                self.apply_immediate_entry(captures, play.object)?;
            } else {
                self.observe_causal_event_and_triggers(&event, &captures);
                captured.extend(captures);
                let pending_start = self.pending_triggers.len();
                self.capture_delayed_event(&event)?;
                self.observe_causal_triggers_only(&event, pending_start);
            }
        }
        Ok(captured)
    }
}
