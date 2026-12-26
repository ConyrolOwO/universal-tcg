use crate::{main_deck::DeckEvent, movement::UnitMove};

use super::*;

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn capture_announced_targets(&mut self, id: ChainId, actor: SeatId) -> Result<()> {
        let Some(kind) = self.event_kind("target_declared") else {
            return Ok(());
        };
        let declared = self
            .turn
            .priority()
            .chain()
            .iter()
            .find(|entry| entry.id == id);
        let declared_cause = declared.map(|entry| {
            let source = match &entry.payload {
                Item::Spell(spell) => spell.paid.source,
                Item::Deployment(deployment) => deployment.paid.source,
                Item::Trigger { prepared, .. } => prepared.capture.origin.source,
                Item::Activation(ability) => ability.paid.source,
                Item::Token(token) => token.object,
            };
            EventCause {
                actor,
                source,
                chain_item: Some(entry.id.get()),
            }
        });
        let targets = declared
            .and_then(|entry| entry.payload.finalized(entry.id, entry.controller))
            .map(|item| item.declared_objects.to_vec())
            .unwrap_or_default();
        if !targets.is_empty()
            && declared.is_some_and(|entry| {
                matches!(&entry.payload, Item::Spell(spell)
                if self.view().printed_domains(spell.paid.source)
                    .is_some_and(|domains| domains.contains(&"fury")))
            })
        {
            self.facts
                .fury_spell_targets
                .insert(id.get(), (actor, targets.clone()));
        }
        let unit = self.rules.symbols.card_type_unit;
        let gear = self.rules.symbols.card_type_gear;
        let eligible = declared.is_some_and(|entry| match &entry.payload {
            Item::Spell(_) => true,
            Item::Trigger { prepared, .. } => unit.is_some_and(|kind| {
                crate::has_type(
                    &self.pack.cards[prepared.capture.donor_definition.0 as usize],
                    kind,
                )
            }),
            Item::Activation(ability) => unit.is_some_and(|kind| {
                crate::has_type(&self.pack.cards[ability.definition.0 as usize], kind)
            }),
            _ => false,
        });
        let is_spell = declared.is_some_and(|entry| matches!(entry.payload, Item::Spell(_)));
        let spell_target_kind = self.event_kind("spell_target_declared");
        for object in targets {
            let Some(controller) = self.controller(object) else {
                continue;
            };
            if controller != actor
                && unit.is_some_and(|kind| self.has_card_type(object, kind) == Some(true))
            {
                self.turn.history_mut().record_enemy_unit_choice(actor)?;
            }
            if eligible
                && controller != actor
                && self
                    .entity_zone(object)
                    .is_some_and(|zone| self.is_board_zone(zone))
                && [unit, gear]
                    .into_iter()
                    .flatten()
                    .any(|kind| self.has_card_type(object, kind) == Some(true))
            {
                self.turn.history_mut().record_enemy_target(actor)?;
            }
            let mut event = self.caused_board_event(kind, actor, None, None);
            // A redeclaration occurs while a different chain item is resolving.
            // Targeting belongs to the item that owns the new declaration.
            if event.cause.is_none()
                || matches!(self.turn.priority().window(), Window::Resolving(current) if current != id)
            {
                event.cause = declared_cause;
            }
            event.payload.subject = Some(TriggerSubject { object, controller });
            self.capture_event(&event, |_, _| 0)?;
            if is_spell && let Some(spell_kind) = spell_target_kind {
                let spell_event = Event {
                    kind: spell_kind,
                    intent_kind: IntentKind(spell_kind.0),
                    ..event
                };
                self.capture_event(&spell_event, |_, _| 0)?;
            }
        }
        Ok(())
    }

    /// A signed spell exit can recycle the spell on resolution or counter.
    pub(super) fn capture_chain_recycle(&mut self, arrived: EntityRef) -> Result<()> {
        if let Some(owner) = self.owner(arrived)
            && let Some(deck) = self.zones().owned(owner, SeatZone::Deck)
            && self.entity_zone(arrived) == Some(deck)
        {
            self.capture_card_recycle(owner)?;
        }
        Ok(())
    }

    /// One observation for each group actually recycled by a Main Deck owner.
    pub(super) fn capture_card_recycle(&mut self, owner: SeatId) -> Result<()> {
        if let Some(kind) = self.event_kind("cards_recycled") {
            self.capture_event(&self.caused_board_event(kind, owner, None, None), |_, _| 0)?;
        }
        Ok(())
    }

    pub(super) fn record_deck_outcome(&mut self, outcome: DeckOutcome) -> Result<()> {
        self.update_deck_knowledge(&outcome)?;
        let actor = outcome.player;
        let just_drew = outcome.events.iter().fold(0u8, |draws, event| match event {
            DeckEvent::Taken {
                action: DeckAction::Draw,
                cards,
            } => draws.saturating_add(u8::try_from(cards.len()).unwrap_or(u8::MAX)),
            _ => draws,
        });
        let draws = &mut self.successful_draws[usize::from(actor.index())];
        let crossed_second = *draws < 2 && draws.saturating_add(just_drew) >= 2;
        *draws = draws.saturating_add(just_drew).min(2);
        let ended = outcome.winner.is_some();
        if !ended {
            for event in &outcome.events {
                if matches!(event, DeckEvent::Recycled(cards) if !cards.is_empty()) {
                    self.capture_card_recycle(actor)?;
                }
            }
        }
        self.deck_actions.push(outcome);
        if just_drew > 0
            && !ended
            && let Some(kind) = self.event_kind("cards_drawn")
        {
            let mut event = self.caused_board_event(kind, actor, None, None);
            event.payload.amount = Some(i32::from(just_drew));
            self.capture_event(&event, |_, _| 0)?;
        }
        if crossed_second
            && !ended
            && let Some(kind) = self.event_kind("second_card_drawn")
        {
            self.capture_event(&self.caused_board_event(kind, actor, None, None), |_, _| 0)?;
        }
        Ok(())
    }

    // Link the follow-up to the burn that actually moved this card. A different
    // copy on the board must not see it, even if it has the same definition.
    pub(super) fn capture_burn_receipt(&mut self, origin: Origin, player: SeatId) -> Result<()> {
        let Some(kind) = self.event_kind("linked_card_burned") else {
            return Ok(());
        };
        let Some(Item::Trigger { prepared, .. }) = self
            .turn
            .priority()
            .chain()
            .last()
            .filter(|e| Some(e.id.get()) == origin.chain_item)
            .map(|e| &e.payload)
        else {
            return Ok(());
        };
        if prepared.capture.origin.source != origin.source
            || !self
                .rules
                .triggers
                .card_observes(prepared.capture.donor_definition, kind)
        {
            return Ok(());
        }
        let parent = prepared.capture.clone();
        let moved: Vec<_> = self
            .deck_actions
            .last()
            .into_iter()
            .flat_map(|o| &o.events)
            .filter_map(|event| match event {
                DeckEvent::Taken {
                    action: DeckAction::Burn,
                    cards,
                } => Some(cards),
                _ => None,
            })
            .flatten()
            .map(|card| card.object)
            .collect();
        let stat = self
            .rules
            .symbols
            .stat_might
            .ok_or(MatchError::MissingSymbol("might"))?;
        for object in moved {
            let mut event =
                self.caused_board_event(kind, player, Some(object), Some(origin.source));
            event.payload.amount = self.derived_stat(object, stat);
            let captures =
                self.rules
                    .triggers
                    .capture_linked(self.world(), &self.view(), &event, &parent)?;
            self.observe_causal_event_and_triggers(&event, &captures);
            self.append_trigger_captures(captures)?;
        }
        Ok(())
    }

    pub(super) fn is_board_zone(&self, zone: ZoneId) -> bool {
        self.entry.zones.is_battlefield(self.world(), zone)
            || (0..self.entry.world.seat_count()).any(|index| {
                SeatId::new(index).and_then(|seat| self.zones().owned(seat, SeatZone::Base))
                    == Some(zone)
            })
    }

    pub(super) fn capture_battlefield_origin_move(&mut self, moved: &UnitMove) -> Result<()> {
        let Some(kind) = self.rules.battlefield_departure_event else {
            return Ok(());
        };
        let before = moved.before;
        let Some(site) = self
            .battlefield_sources()
            .find(|site| site.site == before.location.zone)
        else {
            return Ok(());
        };
        if !self.rules.triggers.has_event(site.definition, kind) {
            return Ok(());
        }
        let controller = before
            .derived
            .map_or(before.state.controller, |state| state.controller);
        let actor = moved
            .origin_controller
            .unwrap_or_else(|| self.turn.active());
        let event = Event {
            payload: Committed {
                subject: Some(TriggerSubject {
                    object: before.entity,
                    controller,
                }),
                from: Some(before.location.zone),
                to: Some(moved.destination),
                ..Committed::default()
            },
            lki: vec![before],
            ..self.caused_board_event(kind, actor, None, Some(before.entity))
        };
        let captured = self.rules.triggers.capture_filtered(
            &self.entry.world,
            &self.view(),
            &event,
            self.turn.active(),
            |_, _| 0,
            |donor| donor == site.card,
        )?;
        self.observe_causal_event_and_triggers(&event, &captured);
        self.append_trigger_captures(captured)?;
        Ok(())
    }

    /// Observe a committed move into the acting player's own Banish zone.
    /// The pre-move handle may no longer resolve, so bind the new incarnation.
    pub(super) fn capture_owned_banish(
        &mut self,
        actor: SeatId,
        card: EntityRef,
        to: ZoneId,
    ) -> Result<()> {
        if self.zones().owned(actor, SeatZone::Banish) == Some(to)
            && let Some(kind) = self.event_kind("owned_card_banished")
            && let Some(arrived) = self.world().bind_entity(card.entity)
            && self.entity_zone(arrived) == Some(to)
            && self.owner(arrived) == Some(actor)
            && self.is_token(arrived) == Some(false)
        {
            self.capture_event(
                &self.caused_board_event(kind, actor, Some(arrived), Some(arrived)),
                |_, _| 0,
            )?;
        }
        Ok(())
    }

    pub(super) fn capture_board_exit(
        &mut self,
        actor: SeatId,
        before: LkiSnapshot,
        to: ZoneId,
    ) -> Result<()> {
        if self.is_board_zone(before.location.zone) && !self.is_board_zone(to) {
            self.release_borrowed_gear(before.entity)?;
        }
        if let Some(kind) = self.event_kind("board_departure")
            && self.is_board_zone(before.location.zone)
            && !self.is_board_zone(to)
        {
            let controller = before
                .derived
                .map_or(before.state.controller, |derived| derived.controller);
            let event = Event {
                payload: Committed {
                    subject: Some(TriggerSubject {
                        object: before.entity,
                        controller,
                    }),
                    from: Some(before.location.zone),
                    to: Some(to),
                    ..Committed::default()
                },
                lki: vec![before],
                ..self.caused_board_event(kind, actor, None, Some(before.entity))
            };
            self.capture_event(&event, |_, _| 0)?;
        }
        self.capture_site_unit_return(before, to)?;
        self.capture_owned_banish(actor, before.entity, to)?;
        Ok(())
    }
}
