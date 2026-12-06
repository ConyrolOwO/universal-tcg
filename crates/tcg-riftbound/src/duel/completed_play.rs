use tcg_ir::play_spec::completed_play::{PlayFacts, ReceiptPlacement};

use super::*;
use crate::triggers::Completed;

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
        let actor = entered.actor;
        let mut facts = PlayFacts::default();
        if self.turn.priority().showdown().is_some()
            && let Some(symbol) = pack_symbol(self.pack, "play_fact", "during_showdown")
            && let Some(known) = facts.with(symbol)
        {
            facts = known;
        }
        let subject = TriggerSubject {
            object: entered.object,
            controller: self.controller(entered.object).unwrap_or(actor),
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
                    from: Some(placement.map_or(entered.from, |original| original.origin)),
                    to: Some(entered.destination),
                    completed: Some(Completed {
                        play,
                        placement,
                        facts,
                    }),
                },
                ..basis
            };
            captured.extend(self.triggers.capture(
                &self.entry.world,
                &self.view(),
                &event,
                self.turn.active(),
                |_, _| 0,
            )?);
        }
        self.pending_triggers.extend(captured);
        Ok(())
    }
}
