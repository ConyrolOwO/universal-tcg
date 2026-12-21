//! Evolution keeps each printed card in the world. Only the top occupies a
//! board slot; the public cards underneath are distinct from Energy edges.

use tcg_core::observation::OpaqueHandle;

use super::*;

#[derive(Clone)]
pub(super) struct EvolutionState {
    entered: [u16; CARDS],
    underneath: BTreeMap<EntityId, Vec<EntityId>>,
}

impl Default for EvolutionState {
    fn default() -> Self {
        Self {
            entered: [0; CARDS],
            underneath: BTreeMap::new(),
        }
    }
}

impl EvolutionState {
    pub(super) fn layers(&self, top: EntityId) -> &[EntityId] {
        self.underneath.get(&top).map_or(&[], Vec::as_slice)
    }
    pub(super) fn replace_top(&mut self, old: EntityId, new: EntityId) {
        if let Some(stack) = self.underneath.remove(&old) {
            self.underneath.insert(new, stack);
        }
        self.entered[entity_index(new)] = self.entered[entity_index(old)];
    }
    pub(super) fn has_layers(&self, top: EntityId) -> bool {
        self.underneath.contains_key(&top)
    }
    pub(super) fn just_evolved(&self, top: EntityId, turn: u16) -> bool {
        self.has_layers(top) && self.entered[entity_index(top)] == turn
    }
    pub(super) fn moved(&mut self, card: EntityId, from: ZoneKind, to: ZoneKind, turn: u16) {
        // Switching or promoting the same Pokémon does not restart this clock.
        if matches!(to, ZoneKind::Active | ZoneKind::Bench)
            && !matches!(from, ZoneKind::Active | ZoneKind::Bench)
        {
            self.entered[entity_index(card)] = turn;
        }
    }

    pub(super) fn ready(&self, card: EntityId, turn: u16) -> bool {
        turn > 2 && self.entered[entity_index(card)] < turn
    }

    fn cover(&mut self, previous: EntityId, top: EntityId) {
        let mut layers = self.underneath.remove(&previous).unwrap_or_default();
        layers.insert(0, previous);
        self.underneath.insert(top, layers);
    }

    pub(super) fn visible_stacks(
        &self,
        visible: &[(EntityRef, OpaqueHandle)],
    ) -> Vec<(OpaqueHandle, Vec<OpaqueHandle>)> {
        visible
            .iter()
            .filter_map(|&(top, handle)| {
                let layers = self.underneath.get(&top.entity)?;
                let handles = layers
                    .iter()
                    .map(|layer| {
                        visible
                            .iter()
                            .find(|(reference, _)| reference.entity == *layer)
                            .map(|&(_, handle)| handle)
                    })
                    .collect::<Option<Vec<_>>>()?;
                Some((handle, handles))
            })
            .collect()
    }
}

impl<R: SetupRandom> Duel<'_, R> {
    pub(super) fn can_evolve(&self, target: EntityId, name: &str) -> Result<bool, DuelError> {
        Ok(
            (self.evolution.ready(target, self.turn.number) || self.early_evolution(target)?)
                && self.pool.name(self.definition(target)?) == Some(name),
        )
    }

    pub(super) fn hand_evolution(
        &self,
        card: EntityId,
        target: EntityId,
        name: &str,
    ) -> Result<bool, DuelError> {
        if self.combat.history.no_evolve == self.turn.number
            || self.combat.conditions[entity_index(target)].no_evolution == self.turn.number
        {
            return Ok(false);
        }
        let printed = self.pokemon(card)?;
        Ok(printed.ability != abilities::Ability::HeroOnly
            && (self.can_evolve(target, name)?
                || name == "伊布"
                    && printed.prizes == 2
                    && self.pokemon(target)?.ability == abilities::Ability::Rainbow
                    && self.evolution.ready(target, self.turn.number)))
    }

    pub(super) fn evolve(
        &mut self,
        seat: SeatId,
        card: EntityId,
        target: EntityId,
    ) -> Result<(), DuelError> {
        let to = self.definition(card)?;
        let name = self
            .pokemon(card)?
            .evolves_from
            .ok_or(DuelError::InvalidChoice)?;
        if self.pool.is_basic_pokemon(to) || !self.hand_evolution(card, target, name)? {
            return Err(DuelError::InvalidChoice);
        }
        self.place_evolution(seat, ZoneKind::Hand, card, target)
    }

    /// Apply a verified evolution, including a stage skip granted by a trainer.
    pub(super) fn place_evolution(
        &mut self,
        seat: SeatId,
        origin: ZoneKind,
        card: EntityId,
        target: EntityId,
    ) -> Result<(), DuelError> {
        let from = self.definition(target)?;
        let to = self.definition(card)?;
        if self.pokemon(card)?.ability == abilities::Ability::HeroOnly {
            return Err(DuelError::InvalidChoice);
        }
        let location = self.world.locate(target).ok_or(DuelError::InvalidWorld)?;
        let zone = [ZoneKind::Active, ZoneKind::Bench]
            .into_iter()
            .find(|&kind| self.zones.get(seat, kind) == Some(location.zone))
            .ok_or(DuelError::InvalidChoice)?;
        let poison = self.retained_poison(seat, target)?;
        self.move_cards(seat, zone, ZoneKind::Attached, &[target])?;
        self.move_cards(seat, origin, zone, &[card])?;
        if poison {
            self.inflict_status(card, crate::combat::POISON)?;
        }
        // move_cards appends, but an evolution should keep its original slot.
        self.world
            .move_entity(card, location, IncarnationChange::Preserve)?;
        self.evolution.cover(target, card);
        self.tools[entity_index(card)] = self.tools[entity_index(target)].take();
        self.extra_tools[entity_index(card)] =
            std::mem::take(&mut self.extra_tools[entity_index(target)]);
        self.damage[entity_index(card)] = std::mem::take(&mut self.damage[entity_index(target)]);
        for edge in &mut self.energy {
            if edge.host() == Some(target) {
                *edge = EnergyEdge::new(card, usize::from(edge.order()));
            }
        }
        self.emit(DuelEvent::PokemonEvolved { seat, from, to });
        if origin == ZoneKind::Hand {
            self.arrival_ability(seat, card, true)?;
        }
        if let abilities::Ability::MillOnEvolve(n) = self.pokemon(card)?.ability {
            self.take_top(seat, n.into(), ZoneKind::Discard)?;
        }
        Ok(())
    }

    pub(super) fn take_underneath(&mut self, top: EntityId) -> Vec<EntityId> {
        self.evolution.underneath.remove(&top).unwrap_or_default()
    }

    /// Remove just the latest evolution, preserving position, remaining stack,
    /// damage, energy and tools; a skipped stage is never synthesized.
    pub(in crate::duel) fn devolve(
        &mut self,
        seat: SeatId,
        top: EntityId,
        destination: ZoneKind,
    ) -> Result<(), DuelError> {
        if !matches!(destination, ZoneKind::Hand | ZoneKind::Deck) {
            return Err(DuelError::InvalidChoice);
        }
        if destination == ZoneKind::Hand && self.blocks_return(seat) {
            return Ok(());
        }
        let Some(location) = self.world.locate(top) else {
            return Ok(());
        };
        let Some(zone) = [ZoneKind::Active, ZoneKind::Bench]
            .into_iter()
            .find(|&kind| self.zones.get(seat, kind) == Some(location.zone))
        else {
            return Ok(());
        };
        let mut layers = self.take_underneath(top);
        if layers.is_empty() {
            return Ok(());
        }
        let previous = layers.remove(0);
        let poison = self.retained_poison(seat, top)?;
        if !layers.is_empty() {
            self.evolution.underneath.insert(previous, layers);
        }
        self.known[entity_index(top)] = if destination == ZoneKind::Hand {
            ALL
        } else {
            SeatMask::EMPTY
        };
        self.move_cards(seat, zone, destination, &[top])?;
        self.move_cards(seat, ZoneKind::Attached, zone, &[previous])?;
        if poison {
            self.inflict_status(previous, crate::combat::POISON)?;
        }
        self.world
            .move_entity(previous, location, IncarnationChange::Preserve)?;
        self.tools[entity_index(previous)] = self.tools[entity_index(top)].take();
        self.extra_tools[entity_index(previous)] =
            std::mem::take(&mut self.extra_tools[entity_index(top)]);
        self.damage[entity_index(previous)] = std::mem::take(&mut self.damage[entity_index(top)]);
        for id in self.attached(seat, top) {
            if self.accepts_energy(previous, id) {
                let edge = &mut self.energy[entity_index(id)];
                *edge = EnergyEdge::new(previous, usize::from(edge.order()));
            } else {
                self.discard_energy(seat, &[id])?;
            }
        }
        Ok(())
    }

    pub(super) fn discard_underneath(
        &mut self,
        seat: SeatId,
        top: EntityId,
    ) -> Result<(), DuelError> {
        let layers = self.take_underneath(top);
        self.move_cards(seat, ZoneKind::Attached, ZoneKind::Discard, &layers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        SetupProgress,
        setup::tests::{ReplayRng, archived, drive_seed_2402_opening},
    };
    use tcg_core::Incarnation;

    #[test]
    fn opening_and_newly_placed_cards_must_wait_but_switching_is_neutral() {
        let mut state = EvolutionState::default();
        let basic = EntityId(1);
        assert!(!state.ready(basic, 1));
        assert!(!state.ready(basic, 2));
        assert!(state.ready(basic, 3));
        state.moved(basic, ZoneKind::Hand, ZoneKind::Bench, 3);
        state.moved(basic, ZoneKind::Bench, ZoneKind::Active, 3);
        assert!(!state.ready(basic, 3));
        state.moved(basic, ZoneKind::Active, ZoneKind::Bench, 5);
        assert!(state.ready(basic, 5));
        let next = EntityId(2);
        state.moved(next, ZoneKind::Hand, ZoneKind::Bench, 5);
        assert!(!state.ready(next, 5));
        assert!(state.ready(next, 7));
    }

    #[test]
    fn stacks_are_ordered_by_evolution_and_use_only_the_viewers_handles() {
        let mut state = EvolutionState::default();
        let [basic, stage_one, stage_two] = [4, 8, 2].map(EntityId);
        state.cover(basic, stage_one);
        state.cover(stage_one, stage_two);
        let handles = [20, 5, 10].map(|value| OpaqueHandle::new(value).unwrap());
        let visible = [basic, stage_two, stage_one]
            .into_iter()
            .zip(handles)
            .map(|(entity, handle)| {
                (
                    EntityRef {
                        entity,
                        incarnation: Incarnation(0),
                    },
                    handle,
                )
            })
            .collect::<Vec<_>>();
        assert!(state.visible_stacks(&visible[..2]).is_empty());
        assert_eq!(
            state.visible_stacks(&visible),
            [(handles[1], vec![handles[2], handles[0]])]
        );
    }

    // The signed nine-card pack contains no Evolution. Supply an in-memory
    // test printing by replacing the rules of an unused non-Basic definition.
    fn fixture(zone: ZoneKind) -> (Duel<'static, ReplayRng>, EntityId, EntityId) {
        let mut setup = drive_seed_2402_opening();
        assert_eq!(
            setup.advance().unwrap(),
            SetupProgress::FirstMain { seat: A }
        );
        let mut duel =
            Duel::from_first_main(setup.into_first_main().unwrap(), &archived()).unwrap();
        duel.turn.actor = B;
        duel.turn.number = 4;
        let target = duel.members(B, zone)[0];
        let card = duel.members(B, ZoneKind::Hand)[0];
        let to = duel.pool.definition("ptcg:sv1-196").unwrap();
        let mut rule = duel.pokemon(target).unwrap().clone();
        rule.evolves_from = Some(duel.pool.name(duel.definition(target).unwrap()).unwrap());
        duel.rules.insert(to, CardRules::Pokemon(rule));
        duel.world.set_definition(card, to).unwrap();
        let energy = duel.members(B, ZoneKind::Hand)[1];
        duel.move_cards(B, ZoneKind::Hand, ZoneKind::Attached, &[energy])
            .unwrap();
        duel.energy[entity_index(energy)] = EnergyEdge::new(target, 0);
        duel.damage[entity_index(target)] = 20;
        duel.refresh().unwrap();
        (duel, card, target)
    }

    fn choose(duel: &mut Duel<'_, ReplayRng>, seat: SeatId, action: DuelAction) {
        duel.advance().unwrap();
        let choice = duel.observe(seat).unwrap().choice.unwrap();
        let selected = choice
            .options
            .iter()
            .position(|entry| entry.kind == action as u16)
            .unwrap();
        duel.submit(seat, choice.id, DuelAnswer::Option(selected as u16))
            .unwrap();
    }

    #[test]
    #[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
    fn bench_evolution_is_transactional_and_preserves_slot_and_public_attachments() {
        let (mut duel, card, target) = fixture(ZoneKind::Bench);
        let before = duel.members(B, ZoneKind::Bench).to_vec();
        let energy = duel.attached(B, target);
        let events = duel.events.len();
        let result = duel.transact(|duel| {
            duel.evolve(B, card, target)?;
            Err::<(), _>(DuelError::InvalidWorld)
        });
        assert!(result.is_err());
        assert!(duel.evolution.underneath.is_empty());
        assert_eq!(duel.events.len(), events);
        assert_eq!(duel.members(B, ZoneKind::Bench), before);
        assert_eq!(duel.attached(B, target), energy);
        assert_eq!(duel.damage[entity_index(target)], 20);

        choose(&mut duel, B, DuelAction::Evolve);
        let bench = duel.members(B, ZoneKind::Bench);
        assert_eq!(bench[0], card);
        assert_eq!(bench[1..], before[1..]);
        assert_eq!(duel.attached(B, card), energy);
        assert_eq!(duel.damage[entity_index(target)], 0);
        assert!(!duel.evolution.ready(card, 4));
        for viewer in SEATS {
            let obs = duel.observe(viewer).unwrap();
            let top = obs
                .board
                .cards_in(duel.zones.get(B, ZoneKind::Bench).unwrap())
                .unwrap()[0]
                .handle;
            assert_eq!(obs.damage, [(top, 20)]);
            assert_eq!(obs.attached_energy.len(), 1);
            assert_eq!(obs.attached_energy[0].1, top);
            assert_eq!(obs.evolution_stacks.len(), 1);
            assert_eq!(obs.evolution_stacks[0].0, top);
            assert_eq!(obs.evolution_stacks[0].1.len(), 1);
            assert!(matches!(
                obs.events.last(),
                Some(DuelEvent::PokemonEvolved { seat: B, .. })
            ));
        }
    }

    #[test]
    #[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
    fn knocking_out_an_evolved_active_discards_all_layers_and_energy() {
        let (mut duel, card, target) = fixture(ZoneKind::Active);
        let energy = duel.attached(B, target)[0];
        let attacker = duel.active(A).unwrap();
        let payment = [EntityId(18), EntityId(20), EntityId(24)];
        duel.move_cards(A, ZoneKind::Hand, ZoneKind::Attached, &payment)
            .unwrap();
        for (order, energy) in payment.into_iter().enumerate() {
            duel.energy[entity_index(energy)] = EnergyEdge::new(attacker, order);
        }
        choose(&mut duel, B, DuelAction::Evolve);
        assert_eq!(duel.active(B).unwrap(), card);
        duel.damage[entity_index(card)] = duel.pokemon(card).unwrap().hp - 10;
        choose(&mut duel, B, DuelAction::EndTurn);
        choose(&mut duel, A, DuelAction::Attack);
        assert!(duel.members(B, ZoneKind::Attached).is_empty());
        assert!(duel.members(B, ZoneKind::Active).is_empty());
        assert_eq!(duel.members(B, ZoneKind::Discard), [energy, target, card]);
        for viewer in SEATS {
            assert!(duel.observe(viewer).unwrap().evolution_stacks.is_empty());
        }
    }
}
