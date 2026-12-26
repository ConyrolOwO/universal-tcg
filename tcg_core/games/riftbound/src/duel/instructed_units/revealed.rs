//! Reveal a deck prefix, then offer one ordinary paid play via Banish.

use super::*;

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(in crate::duel) fn offer_revealed_play(
        &mut self,
        origin: Origin,
        parent: ChainId,
        count: usize,
    ) -> Result<HostStep<()>> {
        let player = origin.actor;
        let deck = self
            .zones()
            .owned(player, SeatZone::Deck)
            .ok_or(VmError::InvalidChoice)?;
        let cards = self
            .world()
            .members(deck)
            .ok_or(WorldError::NoZone(deck))?
            .iter()
            .take(count)
            .map(|&id| self.world().bind_entity(id).ok_or(WorldError::NoEntity(id)))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        for &card in &cards {
            self.predict
                .mark_public_deck_card(&self.entry.world, card, deck);
            self.information_events
                .push(InformationEvent::InspectedDeckCardRevealed {
                    item: parent,
                    player,
                    card: self.card_definition(card).ok_or(VmError::InvalidChoice)?,
                });
            self.apply_deck_reveal(player, card)?;
        }

        // All revealed cards contribute their resources before we quote any play.
        let rules = DirectedUnit {
            parent,
            player,
            instruction: UnitPlayInstruction {
                source: deck,
                location: InstructedLocation::Normal,
                payment: InstructedPayment::Printed,
            },
        };
        let mut actions = Vec::new();
        for &card in &cards {
            let power = if self.revealed_spell(card) {
                if !self.can_play_revealed_spell(player, card)? {
                    continue;
                }
                printed_box(
                    self.pack,
                    self.card_definition(card).ok_or(VmError::InvalidChoice)?,
                )?
                .power
                .total()
            } else if let Some(choice) = self.instructed_destinations(rules, card, false)?.first() {
                choice.cost.power
            } else {
                continue;
            };
            actions.push(ActionSpec {
                kind: SELECT_INSTRUCTED_UNIT,
                subject: Some(card),
                cost_ref: u16::try_from(power)?,
                ..ActionSpec::default()
            });
        }
        self.offer_candidates(origin, rules, actions, true, cards)
    }

    pub(super) fn revealed_spell(&self, card: EntityRef) -> bool {
        self.rules
            .symbols
            .card_type_spell
            .is_some_and(|spell| self.has_card_type(card, spell) == Some(true))
    }

    pub(super) fn commit_revealed_play(
        &mut self,
        origin: Origin,
        mut rules: DirectedUnit,
        source: EntityRef,
        mut revealed: Vec<EntityRef>,
    ) -> Result<()> {
        let actor = rules.player;
        if self.entity_zone(source) != Some(rules.instruction.source) || !revealed.contains(&source)
        {
            return Err(VmError::InvalidChoice.into());
        }
        let banish = self
            .zones()
            .owned(actor, SeatZone::Banish)
            .ok_or(VmError::InvalidChoice)?;
        let card = move_unit(&mut self.entry.world, source, banish, actor)?;
        self.capture_owned_banish(actor, card, banish)?;
        if self.revealed_spell(card) {
            self.stage_revealed_spell(rules.parent, actor, card)?;
        } else {
            rules.instruction.source = banish;
            self.stage_instructed_unit(rules, card)?;
        }
        revealed.retain(|&other| other != source);
        self.recycle_revealed(origin, revealed)
    }
}
