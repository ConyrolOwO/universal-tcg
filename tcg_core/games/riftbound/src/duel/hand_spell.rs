//! Opponent declarations and protected selections from a revealed hand.

use tcg_core::observation::ActionSpec;
use tcg_ir::vm::{ChoiceKind, SelectionVisibility};

use crate::spells::{SpellOpponentBallot, SpellOpponentResponse};

use super::*;

const PICK_REVEALED_HAND: u16 = 0x22a;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RevealedHandResponse {
    pub request: NonZeroU32,
    pub option: u16,
}

#[derive(Clone)]
pub(super) struct RevealedHandChoice {
    item: ChainId,
    actor: SeatId,
    opponent: SeatId,
    request: NonZeroU32,
    ticket: u64,
    actions: Vec<ActionSpec>,
}

impl DuelObservation<'_> {
    pub fn spell_opponent_request(&self) -> Option<NonZeroU32> {
        self.spell_opponent_request
    }

    pub fn revealed_hand_request(&self) -> Option<NonZeroU32> {
        self.revealed_hand_request
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn spell_opponent(&self) -> Option<&SpellOpponentBallot> {
        match &self.projected_choice {
            ProjectedChoice::SpellOpponent(ballot)
                if ballot.window() == self.turn.priority().window() =>
            {
                Some(ballot)
            }
            _ => None,
        }
    }

    pub(super) fn publish_spell_opponent(
        &mut self,
        ballot: SpellOpponentBallot,
    ) -> Result<PrioritySubmission> {
        let request = ballot.request();
        self.rebuild_observers(Some(ballot.projection()))?;
        self.priority_sequence = request.get();
        self.projected_choice = ProjectedChoice::SpellOpponent(ballot);
        Ok(PrioritySubmission::SpellOpponent(request))
    }

    pub fn submit_spell_opponent(
        &mut self,
        actor: SeatId,
        response: SpellOpponentResponse,
    ) -> Result<ChainId> {
        let ProjectedChoice::SpellOpponent(ballot) = &self.projected_choice else {
            return Err(BallotError::StaleRequest.into());
        };
        let cache = self
            .entry
            .observers
            .get(usize::from(actor.index()))
            .ok_or(BallotError::WrongSeat)?;
        let ordinal = self.next_ordinal(actor)?;
        let (history, priority) = self.turn.history_and_priority();
        let board = self
            .board
            .spells_for_play(history, &self.facts, &self.resources);
        let id = self.rules.spells.cast_with_opponent(
            &mut SpellContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                rune_rules: &self.rules.runes,
                board: &board,
            },
            priority,
            ballot,
            cache,
            response,
        )?;
        drop(board);
        self.record_announced(actor, id, ordinal)?;
        self.invalidate_priority_ballot();
        Ok(id)
    }

    pub(super) fn revealed_hand_prompt(&self) -> Option<(NonZeroU32, SeatId)> {
        let pending = self.revealed_hand_choice.as_ref()?;
        (self.turn.priority().window() == Window::Resolving(pending.item))
            .then_some((pending.request, pending.actor))
    }

    fn declared_hand_players(&self, id: ChainId) -> Option<(SeatId, SeatId)> {
        let entry = self
            .turn
            .priority()
            .chain()
            .last()
            .filter(|item| item.id == id)?;
        let opponent = match &entry.payload {
            Item::Spell(spell) => spell.declared_player(),
            Item::Trigger { prepared, .. } => prepared.player_target(),
            _ => None,
        }?;
        Some((entry.controller, opponent))
    }

    pub(super) fn discard_for_effect(
        &mut self,
        origin: Origin,
        cards: &[EntityRef],
        trash: ZoneId,
    ) -> Result<VmOutcome> {
        if self.zones().owned(origin.actor, SeatZone::Trash) == Some(trash) {
            return self.discard_hand_cards(origin.actor, cards, trash);
        }
        let Window::Resolving(id) = self.turn.priority().window() else {
            return Err(VmError::InvalidChoice.into());
        };
        // A whole-hand effect never asks the caster to choose or see an
        // opponent's private cards. Authenticate the complete ordered hand.
        if origin.chain_item == Some(id.get())
            && let Some(other) = self.opponent(origin.actor)
            && self.zones().owned(other, SeatZone::Trash) == Some(trash)
            && let Some(hand) = self.zones().owned(other, SeatZone::Hand)
            && self.zone_members(hand).as_deref() == Some(cards)
        {
            return self.discard_hand_cards(other, cards, trash);
        }
        if origin.chain_item != Some(id.get()) || cards.is_empty() {
            return Err(VmError::InvalidChoice.into());
        }
        // "Each player discards" needs no player target. Only accept the
        // private choice actually signed by that hand's owner on this item.
        if let Some((item, chooser, selected)) = &self.private_hand_selection
            && *item == id
            && selected == cards
            && self.zones().owned(*chooser, SeatZone::Trash) == Some(trash)
            && self
                .turn
                .priority()
                .chain()
                .last()
                .is_some_and(|entry| entry.id == id && entry.controller == origin.actor)
        {
            let result = self.discard_hand_cards(*chooser, cards, trash)?;
            self.private_hand_selection = None;
            return Ok(result);
        }
        let (_, opponent) = self
            .declared_hand_players(id)
            .filter(|(actor, _)| *actor == origin.actor)
            .ok_or(VmError::InvalidChoice)?;
        let snapshot = self
            .information
            .publicly_revealed_hand(self.world(), id, opponent)
            .ok_or(VmError::InvalidChoice)?;
        if cards.iter().any(|card| !snapshot.contains(card)) {
            return Err(VmError::InvalidChoice.into());
        }
        // Only the original survivors of a public discard remain known. Later
        // draws and cards entering with a new incarnation stay private.
        let hand = self
            .zones()
            .owned(opponent, SeatZone::Hand)
            .ok_or(BallotError::WrongSeat)?;
        let survivors: Vec<_> = snapshot
            .iter()
            .copied()
            .filter(|card| !cards.contains(card))
            .collect();
        let result = self.discard_hand_cards(opponent, cards, trash)?;
        for card in survivors {
            self.information.remember_public_hand_card(card, hand);
        }
        Ok(result)
    }

    pub(super) fn sync_revealed_hand_choice(
        &mut self,
        id: ChainId,
        progress: &Progress,
    ) -> Result<()> {
        let Progress::NeedChoice(ballot) = progress else {
            return Ok(());
        };
        let Some((actor, opponent)) = self.declared_hand_players(id) else {
            return Ok(());
        };
        if self
            .information
            .revealed_hand(id, opponent, actor)
            .is_none()
        {
            return Ok(());
        }
        if self
            .revealed_hand_choice
            .as_ref()
            .is_some_and(|pending| pending.item == id && pending.ticket == ballot.ticket)
        {
            return Ok(());
        }
        // A revealed hand remains visible through an optional payment. The VM
        // validates the mode independently, before any card can be selected.
        if matches!(ballot.request.kind, ChoiceKind::Modes { .. }) && ballot.request.player == actor
        {
            return Ok(());
        }
        let ChoiceKind::Entities {
            candidates,
            min: 1,
            max: 1,
            visibility: SelectionVisibility::Public,
        } = &ballot.request.kind
        else {
            return Err(VmError::InvalidChoice.into());
        };
        if ballot.request.player != actor
            || candidates.is_empty()
            || candidates
                .iter()
                .any(|&card| !self.is_revealed_hand_card(id, opponent, actor, card))
        {
            return Err(VmError::InvalidChoice.into());
        }
        let mut ordered: Vec<_> = candidates
            .iter()
            .map(|card| {
                let definition = self
                    .entry
                    .world
                    .resolve_entity(*card)
                    .expect("checked revealed card")
                    .definition;
                let printing = &self.pack.cards[definition.0 as usize];
                (
                    &self.pack.strings[printing.card_id.to_native() as usize],
                    *card,
                )
            })
            .collect();
        ordered.sort_unstable_by_key(|(name, card)| (name.as_str(), card.entity));
        let actions: Vec<_> = ordered
            .into_iter()
            .map(|(_, card)| ActionSpec {
                kind: PICK_REVEALED_HAND,
                subject: Some(card),
                ..ActionSpec::default()
            })
            .collect();
        let request = self.next_priority_request()?;
        self.rebuild_observers(Some(ProjectionBallot {
            active: actor,
            schema: ChoiceSchema::Option,
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        self.revealed_hand_choice = Some(RevealedHandChoice {
            item: id,
            actor,
            opponent,
            request,
            ticket: ballot.ticket,
            actions,
        });
        Ok(())
    }

    pub fn submit_revealed_hand(
        &mut self,
        actor: SeatId,
        response: RevealedHandResponse,
    ) -> Result<ChainProgress> {
        let (request, chooser) = self
            .revealed_hand_prompt()
            .ok_or(BallotError::StaleRequest)?;
        if actor != chooser {
            return Err(BallotError::WrongSeat.into());
        }
        if response.request != request {
            return Err(BallotError::StaleRequest.into());
        }
        let pending = self
            .revealed_hand_choice
            .as_ref()
            .expect("validated pending reveal");
        let cache = &self.entry.observers[usize::from(actor.index())];
        let view = cache.observe_view();
        let index = usize::from(response.option);
        let expected = pending
            .actions
            .get(index)
            .ok_or(BallotError::InvalidOption)?;
        let candidate = view
            .candidates
            .filter(|choices| {
                view.choice_schema == Some(ChoiceSchema::Option)
                    && choices.len() == pending.actions.len()
            })
            .and_then(|choices| choices.get(index))
            .filter(|candidate| {
                candidate.kind == expected.kind
                    && candidate.target.is_none()
                    && candidate.flags == 0
                    && candidate.aux == 0
                    && candidate.cost_ref == 0
            })
            .and_then(|candidate| cache.resolve_handle(&self.entry.world, candidate.subject?))
            .filter(|&card| {
                expected.subject == Some(card)
                    && self.is_revealed_hand_card(pending.item, pending.opponent, actor, card)
            })
            .ok_or(BallotError::StaleProjection)?;
        let ticket = pending.ticket;
        let result = self.run_effect(|vm, host| {
            vm.resume(
                host,
                ticket,
                actor,
                &ChoiceAnswer::Entities(vec![candidate]),
            )
        })?;
        self.revealed_hand_choice = None;
        self.rebuild_observers(None)?;
        Ok(result)
    }

    fn is_revealed_hand_card(
        &self,
        item: ChainId,
        opponent: SeatId,
        actor: SeatId,
        card: EntityRef,
    ) -> bool {
        self.entry.world.resolve_entity(card).is_some()
            && self.entity_zone(card) == self.zones().owned(opponent, SeatZone::Hand)
            && self
                .information
                .revealed_hand_contains(item, opponent, actor, card)
    }
}
