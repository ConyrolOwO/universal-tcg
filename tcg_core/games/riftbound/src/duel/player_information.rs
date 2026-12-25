//! Opponent declarations and timed information in the match host.

use crate::{
    hidden::ObservedHiddenCard,
    information::{
        FacedownViewingGranted, HandRevealEnded, HandRevealed, InformationChange, InformationView,
    },
    triggers::opponent_ballot::{
        OpponentBallot, OpponentBallotContext, OpponentPlacement, OpponentRequest, OpponentResponse,
    },
};

use super::*;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InformationEvent {
    HandRevealed(HandRevealed),
    HandRevealEnded(HandRevealEnded),
    FacedownViewingGranted(FacedownViewingGranted),
    DeckTopRevealed {
        item: ChainId,
        player: SeatId,
        card: CardDefId,
    },
    InspectedDeckCardRevealed {
        item: ChainId,
        player: SeatId,
        card: CardDefId,
    },
}

impl InformationEvent {
    pub(super) fn visible_to(&self, viewer: SeatId) -> bool {
        match self {
            Self::HandRevealed(event) => event.audience.contains(viewer),
            Self::HandRevealEnded(event) => event.audience.contains(viewer),
            Self::FacedownViewingGranted(event) => event.viewer == viewer,
            Self::DeckTopRevealed { .. } | Self::InspectedDeckCardRevealed { .. } => true,
        }
    }
}

impl DuelObservation<'_> {
    pub fn hidden_cards_with_faces(&self) -> impl Iterator<Item = ObservedHiddenCard> + '_ {
        self.visibility.information.observed_facedown(self.observer)
    }

    pub fn information_events(&self) -> impl Iterator<Item = &InformationEvent> + '_ {
        self.information_events
            .iter()
            .filter(|event| event.visible_to(self.board.viewer))
    }

    pub fn declared_chain_players(&self) -> &[(ChainId, SeatId)] {
        &self.declared_chain_players
    }

    pub fn opponent_request(&self) -> Option<NonZeroU32> {
        self.opponent_request
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn opponent_trigger(&self) -> Option<&OpponentBallot> {
        match &self.projected_choice {
            ProjectedChoice::TriggerOpponent(ballot)
                if self.turn.priority().window() == Window::PlacingTriggers =>
            {
                Some(ballot)
            }
            _ => None,
        }
    }

    pub(super) fn open_sole_opponent_trigger(&mut self) -> Result<Option<PriorityPrompt>> {
        let index = {
            let mut placements = self.trigger_placement_options();
            match (placements.next(), placements.next()) {
                (Some(index), None) => index,
                _ => return Ok(None),
            }
        };
        let capture = &self.pending_triggers[index];
        if !capture.has_declaration()
            || self
                .rules
                .triggers
                .declaration(capture)?
                .player_target
                .is_none()
        {
            return Ok(None);
        }
        let chooser = capture.chooser;
        self.open_opponent_trigger(chooser, index)
    }

    /// Open the explicit opponent declaration for the chosen APNAP capture.
    pub fn open_opponent_trigger(
        &mut self,
        chooser: SeatId,
        index: usize,
    ) -> Result<Option<PriorityPrompt>> {
        if self.targeted_trigger().is_some()
            || self.opponent_trigger().is_some()
            || self.zone_trigger_choice().is_some()
        {
            return Err(BallotError::StaleRequest.into());
        }
        let request = self.next_priority_request()?;
        let placement = self.opponent_placement();
        let host = self.view();
        let Some(ballot) = OpponentBallot::offer(
            &self.rules.triggers,
            &OpponentBallotContext {
                world: &self.entry.world,
                host: &host,
                placement,
            },
            OpponentRequest {
                request,
                index,
                chooser,
            },
        )?
        else {
            return Ok(None);
        };
        self.rebuild_observers(Some(ballot.projection()))?;
        self.priority_sequence = request.get();
        self.projected_choice = ProjectedChoice::TriggerOpponent(ballot);
        Ok(Some(PriorityPrompt::TriggerOpponent {
            request,
            actor: chooser,
        }))
    }

    pub fn submit_opponent_trigger(
        &mut self,
        chooser: SeatId,
        response: OpponentResponse,
    ) -> Result<ChainId> {
        let ballot = self.opponent_trigger().ok_or(BallotError::StaleRequest)?;
        let observer = self
            .entry
            .observers
            .get(usize::from(chooser.index()))
            .ok_or(BallotError::WrongSeat)?;
        let placement = self.opponent_placement();
        let host = self.view();
        let player = ballot.bind(
            &self.rules.triggers,
            &OpponentBallotContext {
                world: &self.entry.world,
                host: &host,
                placement,
            },
            observer,
            chooser,
            response,
        )?;
        let index = ballot.request().index;
        let id = self
            .place_trigger_with_player(
                chooser,
                index,
                OpponentBallot::announcement(),
                Some(player),
            )?
            .ok_or(MatchError::InvalidTriggerChoice)?;
        if self.pending_triggers.is_empty() {
            self.finish_trigger_placement()?;
        }
        Ok(id)
    }

    fn opponent_placement(&self) -> OpponentPlacement<'_> {
        OpponentPlacement {
            pending: &self.pending_triggers,
            active: self.turn.active(),
            window: self.turn.priority().window(),
        }
    }

    pub(super) fn information_view(&self) -> InformationView<'_, '_> {
        self.information
            .view(
                &self.entry.world,
                &self.hidden,
                self.turn.priority().window(),
                self.turn.turn(),
            )
            .with_disclosed_facedown(self.show_off_revealed_source())
    }

    pub(super) fn apply_information(
        &mut self,
        origin: Origin,
        intent: &VmIntent,
    ) -> Result<VmOutcome> {
        let window = self.turn.priority().window();
        if !matches!(window, Window::Resolving(id) if origin.chain_item == Some(id.get())) {
            return Err(MatchError::Window(window).into());
        }
        let change = self.information.apply(
            &self.entry.world,
            self.entry.zones,
            window,
            self.turn.turn(),
            intent,
        )?;
        let (count, event) = match change {
            InformationChange::HandRevealed(event) => (
                i32::try_from(event.cards.len())?,
                InformationEvent::HandRevealed(event),
            ),
            InformationChange::FacedownViewingGranted(event) => {
                (1, InformationEvent::FacedownViewingGranted(event))
            }
            InformationChange::AlreadyGranted => return Ok(applied(0, None)),
        };
        self.information_events.push(event);
        self.rebuild_observers(None)?;
        Ok(applied(count, None))
    }

    pub(super) fn close_resolving_information(&mut self) -> Result<()> {
        self.private_hand_selection = None;
        let ended = self
            .information
            .close_hand_reveals(self.turn.priority().window())?;
        if !ended.is_empty() {
            self.information_events
                .extend(ended.into_iter().map(InformationEvent::HandRevealEnded));
            self.rebuild_observers(None)?;
        }
        Ok(())
    }

    pub(super) fn expire_information(&mut self) -> Result<()> {
        if self.information.expire_turn(self.turn.turn()) {
            self.rebuild_observers(None)?;
        }
        Ok(())
    }

    pub(super) fn clear_finished_information(&mut self) -> Result<()> {
        if self.information.end_match() {
            self.rebuild_observers(None)?;
        }
        Ok(())
    }
}
