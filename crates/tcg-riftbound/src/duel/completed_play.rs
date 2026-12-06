use tcg_ir::play_spec::completed_play::{PlayFacts, ReceiptPlacement};

use super::*;
use crate::{
    spells::{SpellError, SpellOrigin},
    triggers::Completed,
};

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn capture_completed_deployment(
        &mut self,
        announced: &AnnouncedDeployment,
        entered: EnteredDeployment,
    ) -> Result<()> {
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
        self.capture_completed_board_play(play, entered, Some(announced.placement))?;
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
        let captured =
            self.completed_play_captures(play, origin, entered.destination, placement)?;
        self.pending_triggers.extend(captured);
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
        let origin = match spell.origin() {
            SpellOrigin::Hand => zones.owned(actor, SeatZone::Hand),
            SpellOrigin::Trash => zones.owned(actor, SeatZone::Trash),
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
        let captured = self.completed_play_captures(play, origin, destination, Some(placement))?;
        self.append_trigger_captures(captured)?;
        self.completed_ordinals[index] = ordinal.get();
        Ok(())
    }

    fn completed_play_captures(
        &self,
        play: CompletedPlay<'_>,
        origin: ZoneId,
        destination: ZoneId,
        placement: Option<ReceiptPlacement>,
    ) -> Result<Vec<CapturedTrigger>> {
        let actor = play.actor;
        let mut facts = PlayFacts::default();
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
        let mut captured = Vec::new();
        for name in [
            "completed_play_before_observers",
            "play_card",
            "completed_play",
            "completed_play_after_observers",
        ] {
            let Some(kind) = self.event_kind(name) else {
                continue;
            };
            let basis = board_event(kind, actor, None);
            let event = Event {
                payload: Committed {
                    subject: Some(subject),
                    from: Some(origin),
                    to: Some(destination),
                    completed: Some(Completed {
                        play,
                        placement,
                        facts,
                    }),
                },
                ..basis
            };
            captured.extend(self.rules.triggers.capture(
                &self.entry.world,
                &self.view(),
                &event,
                self.turn.active(),
                |_, _| 0,
            )?);
        }
        Ok(captured)
    }
}
