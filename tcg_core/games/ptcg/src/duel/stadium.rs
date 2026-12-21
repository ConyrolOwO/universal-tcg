//! Both seats share one Stadium. Its zone retains the owner for replacements.
use super::*;
use crate::printed::Element;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stadium {
    Cave,
    Castle,
    Postwick,
    Wasteland,
    Beach,
    Studio,
    League,
    Jungle,
    Lab,
    Resort,
    Festival,
    Snow,
    Gravity,
    Vitality,
    Tower,
    Community,
    Moon,
    Cycling,
    Academy,
    Mesagoza,
    Artazon,
    Store,
    Spikemuth,
    Levincia,
    Factory,
    Neutral,
    Watchtower,
    Cavern,
    Tree,
}
impl Stadium {
    pub(crate) fn parse(text: &str) -> Option<Self> {
        use Stadium::*;
        Some(match text {
            "cave" => Cave,
            "castle" => Castle,
            "postwick" => Postwick,
            "wasteland" => Wasteland,
            "beach" => Beach,
            "studio" => Studio,
            "league" => League,
            "jungle" => Jungle,
            "lab" => Lab,
            "resort" => Resort,
            "festival" => Festival,
            "snow" => Snow,
            "gravity" => Gravity,
            "vitality" => Vitality,
            "tower" => Tower,
            "community" => Community,
            "moon" => Moon,
            "cycling" => Cycling,
            "academy" => Academy,
            "mesagoza" => Mesagoza,
            "artazon" => Artazon,
            "store" => Store,
            "spikemuth" => Spikemuth,
            "levincia" => Levincia,
            "factory" => Factory,
            "neutral" => Neutral,
            "watchtower" => Watchtower,
            "cavern" => Cavern,
            "tree" => Tree,
            _ => return None,
        })
    }
}
impl<R: SetupRandom> Duel<'_, R> {
    pub(super) fn stadium(&self) -> Option<Stadium> {
        SEATS.into_iter().find_map(|seat| {
            let card = *self.members(seat, ZoneKind::Stadium).first()?;
            match self.card_rule(card).ok()? {
                CardRules::Stadium(s) => Some(*s),
                _ => None,
            }
        })
    }
    pub(super) fn affecting_stadium(&self, id: EntityId) -> Option<Stadium> {
        let kind = self.stadium()?;
        let seat = SEATS
            .into_iter()
            .find(|&s| self.field_cards(s).any(|h| h == id))?;
        if self.field_cards(seat).any(|h| {
            self.definition(h)
                .is_ok_and(|def| self.pool.name(def) == Some("太阳岩"))
        }) && self.field_cards(seat).any(|h| {
            self.pokemon_raw(h)
                .is_ok_and(|p| p.ability == abilities::Ability::MoonShield)
                && !self.ability_suppressed(h).unwrap_or(true)
        }) {
            return None;
        }
        Some(kind)
    }
    pub(super) fn neutral_protects(
        &self,
        source: EntityId,
        target: EntityId,
    ) -> Result<bool, DuelError> {
        Ok(self.affecting_stadium(target) == Some(Stadium::Neutral)
            && self.pokemon(source)?.prizes > 1
            && self.pokemon(target)?.prizes == 1)
    }
    pub(super) fn discard_stadium(&mut self) -> Result<(), DuelError> {
        for owner in SEATS {
            if let Some(&id) = self.members(owner, ZoneKind::Stadium).first() {
                self.move_cards(owner, ZoneKind::Stadium, ZoneKind::Discard, &[id])?;
            }
        }
        self.clear_protected_conditions()
    }
    pub(super) fn can_play_stadium(&self, seat: SeatId, kind: Stadium) -> Result<bool, DuelError> {
        Ok(!self.turn.stadium_played
            && self.stadium() != Some(kind)
            && self.pokemon(self.active(opponent(seat))?)?.ability
                != abilities::Ability::StadiumLock)
    }
    pub(super) fn play_stadium(&mut self, seat: SeatId, id: EntityId) -> Result<(), DuelError> {
        let CardRules::Stadium(s) = self.card_rule(id)? else {
            return Err(DuelError::InvalidChoice);
        };
        if !self.can_play_stadium(seat, *s)? {
            return Err(DuelError::InvalidChoice);
        }
        if *s == Stadium::Cavern {
            self.turn.cavern_owner = seat;
        }
        self.discard_stadium()?;
        self.move_cards(seat, ZoneKind::Hand, ZoneKind::Stadium, &[id])?;
        self.turn.stadium_played = true;
        self.turn.stadium_used = false;
        self.clear_protected_conditions()?;
        Ok(())
    }
    pub(super) fn stadium_hp(&self, id: EntityId, hp: u16) -> Result<u16, DuelError> {
        Ok(
            match (self.affecting_stadium(id), self.pokemon(id)?.stage) {
                (Some(Stadium::Gravity), 2) => hp.saturating_sub(30),
                (Some(Stadium::Vitality), 0) => hp.saturating_add(30),
                _ => hp,
            },
        )
    }
    pub(super) fn bench_limit(&self, seat: SeatId) -> usize {
        if self.active(opponent(seat)).is_ok_and(|id| {
            self.pokemon(id)
                .is_ok_and(|p| p.ability == abilities::Ability::DustField)
        }) {
            return 3;
        }
        if self.stadium() == Some(Stadium::Cavern)
            && self
                .field_cards(seat)
                .any(|id| self.pokemon(id).is_ok_and(|p| p.tera))
        {
            8
        } else {
            BENCH_LIMIT
        }
    }
    pub(super) fn offer_bench_cut(&mut self, during_resolution: bool) -> Result<bool, DuelError> {
        let first = self.turn.cavern_owner;
        for seat in [first, opponent(first)] {
            let bench = self.members(seat, ZoneKind::Bench);
            let excess = bench.len().saturating_sub(self.bench_limit(seat)) as u16;
            if excess == 0 {
                continue;
            }
            let options = bench.iter().copied().map(Decision::Cut).collect();
            self.turn.phase = Phase::BenchCut(during_resolution);
            self.offer(
                seat,
                DuelWindow::AttackChoice,
                ChoiceSchema::Set {
                    min: excess,
                    max: excess,
                },
                options,
            )?;
            return Ok(true);
        }
        Ok(false)
    }
    pub(super) fn resolve_bench_cut(
        &mut self,
        seat: SeatId,
        resolving: bool,
        choices: &[Decision],
    ) -> Result<(), DuelError> {
        for &choice in choices {
            let Decision::Cut(host) = choice else {
                return Err(DuelError::InvalidChoice);
            };
            self.discard_energy(seat, &self.attached(seat, host))?;
            self.discard_tool(seat, host)?;
            self.discard_underneath(seat, host)?;
            self.damage[entity_index(host)] = 0;
            self.move_cards(seat, ZoneKind::Bench, ZoneKind::Discard, &[host])?;
        }
        if resolving {
            self.continue_resolution()
        } else {
            self.turn.phase = Phase::Main;
            Ok(())
        }
    }
    fn clear_protected_conditions(&mut self) -> Result<(), DuelError> {
        for owner in SEATS {
            for id in self.field_cards(owner).collect::<Vec<_>>() {
                if self.tool_protects_status(id)?
                    || (self.affecting_stadium(id) == Some(Stadium::Festival)
                        && !self.attached(owner, id).is_empty())
                {
                    self.combat.conditions[entity_index(id)].flags = 0;
                }
            }
        }
        Ok(())
    }
    fn stadium_targets(&self, seat: SeatId, kind: Stadium) -> Result<Vec<EntityId>, DuelError> {
        use Stadium::*;
        let zone = match kind {
            Academy | Cycling | Moon => ZoneKind::Hand,
            Levincia => ZoneKind::Discard,
            _ => ZoneKind::Deck,
        };
        let mut cards = vec![];
        for &id in self.members(seat, zone) {
            let r = self.card_rule(id)?;
            let legal = match kind {
                Academy => true,
                Cycling => matches!(r, CardRules::Energy(_)),
                Moon => matches!(r, CardRules::Energy(Element::Psychic)),
                Levincia => matches!(r, CardRules::Energy(Element::Lightning)),
                Store => matches!(r, CardRules::Tool(_)),
                Artazon => matches!(r,CardRules::Pokemon(p) if p.stage==0 && p.prizes==1),
                Spikemuth => {
                    matches!(r, CardRules::Pokemon(_))
                        && self
                            .pool
                            .name(self.definition(id)?)
                            .is_some_and(|name| name.starts_with("玛俐的"))
                }
                Mesagoza => matches!(r, CardRules::Pokemon(_)),
                _ => false,
            };
            if legal {
                cards.push(id);
            }
        }
        if zone == ZoneKind::Deck {
            cards.sort_by_key(|&id| self.definition(id).ok());
        }
        Ok(cards)
    }
    pub(super) fn usable_stadium(&self, seat: SeatId) -> Result<Option<EntityId>, DuelError> {
        use Stadium::*;
        let Some(kind) = self.stadium() else {
            return Ok(None);
        };
        if self.turn.stadium_used {
            return Ok(None);
        }
        let damaged = || {
            self.field_cards(seat).any(|id| {
                self.damage[entity_index(id)] > 0 && matches!(self.heal_allowed(id), Ok(true))
            })
        };
        let legal = match kind {
            Community => self.turn.supported && damaged(),
            Factory => self.turn.rocket_supporter && !self.members(seat, ZoneKind::Deck).is_empty(),
            Tree => {
                !self.members(seat, ZoneKind::Deck).is_empty()
                    && !self.tree_candidates(seat).is_empty()
            }
            Moon => damaged() && !self.stadium_targets(seat, kind)?.is_empty(),
            Cycling => {
                !self.members(seat, ZoneKind::Deck).is_empty()
                    && !self.stadium_targets(seat, kind)?.is_empty()
            }
            Academy | Levincia => !self.stadium_targets(seat, kind)?.is_empty(),
            Artazon if self.members(seat, ZoneKind::Bench).len() >= BENCH_LIMIT => false,
            Store | Artazon | Spikemuth | Mesagoza => {
                !self.members(seat, ZoneKind::Deck).is_empty()
            }
            _ => false,
        };
        Ok(if legal {
            SEATS
                .into_iter()
                .find_map(|s| self.members(s, ZoneKind::Stadium).first().copied())
        } else {
            None
        })
    }
    pub(super) fn use_stadium(&mut self, seat: SeatId, source: EntityId) -> Result<(), DuelError> {
        use Stadium::*;
        if self.usable_stadium(seat)? != Some(source) {
            return Err(DuelError::InvalidChoice);
        }
        let kind = self.stadium().ok_or(DuelError::InvalidChoice)?;
        self.turn.stadium_used = true;
        if kind == Tree {
            return self.start_tree(seat);
        }
        if kind == Factory {
            return self.take_top(seat, 2, ZoneKind::Hand);
        }
        if kind == Community {
            return self.resolve_stadium(seat, kind, &[]);
        }
        if kind == Mesagoza && !self.flip(seat)? {
            return Ok(());
        }
        let targets = self.stadium_targets(seat, kind)?;
        if targets.is_empty() {
            return self.resolve_stadium(seat, kind, &[]);
        }
        let (min, max) = match kind {
            Moon | Cycling | Academy => (1, 1),
            Levincia => (1, 2),
            _ => {
                for &id in &targets {
                    self.known[entity_index(id)] = SeatMask::one(seat);
                }
                (0, 1)
            }
        };
        self.turn.phase = Phase::StadiumChoice(kind);
        self.offer(
            seat,
            DuelWindow::AttackChoice,
            ChoiceSchema::Set {
                min,
                max: max.min(targets.len() as u16),
            },
            targets.into_iter().map(Decision::AttackChoice).collect(),
        )
    }
    pub(super) fn resolve_stadium(
        &mut self,
        seat: SeatId,
        kind: Stadium,
        choices: &[Decision],
    ) -> Result<(), DuelError> {
        use Stadium::*;
        let cards = choices
            .iter()
            .map(|d| {
                if let Decision::AttackChoice(id) = d {
                    Ok(*id)
                } else {
                    Err(DuelError::InvalidChoice)
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let zone = self
            .zones
            .get(seat, ZoneKind::Deck)
            .ok_or(DuelError::InvalidWorld)?;
        match (kind, cards.as_slice()) {
            (Community, []) | (Moon, [_]) => {
                self.move_cards(seat, ZoneKind::Hand, ZoneKind::Discard, &cards)?;
                for id in self.field_cards(seat).collect::<Vec<_>>() {
                    if self.heal_allowed(id)? {
                        self.restore_hp(id, if kind == Moon { 30 } else { 10 })?;
                    }
                }
            }
            (Cycling, [_]) => {
                self.move_cards(seat, ZoneKind::Hand, ZoneKind::Discard, &cards)?;
                self.take_top(seat, 1, ZoneKind::Hand)?;
            }
            (Academy, [id]) => {
                self.move_cards(seat, ZoneKind::Hand, ZoneKind::Deck, &cards)?;
                self.known[entity_index(*id)] = SeatMask::EMPTY;
                self.world.move_entity(
                    *id,
                    Location { zone, slot: 0 },
                    IncarnationChange::Preserve,
                )?;
            }
            (Levincia, [_] | [_, _]) => {
                for &id in &cards {
                    self.known[entity_index(id)] = ALL;
                }
                self.move_cards(seat, ZoneKind::Discard, ZoneKind::Hand, &cards)?;
            }
            (Artazon | Mesagoza | Store | Spikemuth, [] | [_]) => {
                for &id in &cards {
                    self.known[entity_index(id)] = ALL;
                }
                let to = if kind == Artazon {
                    ZoneKind::Bench
                } else {
                    ZoneKind::Hand
                };
                self.move_cards(seat, ZoneKind::Deck, to, &cards)?;
                self.trainer_shuffle(zone)?;
            }
            _ => return Err(DuelError::InvalidChoice),
        }
        self.turn.phase = Phase::Main;
        Ok(())
    }
    pub(super) fn stadium_bonus(&self, attacker: EntityId) -> Result<u16, DuelError> {
        let p = self.pokemon(attacker)?;
        Ok(match self.affecting_stadium(attacker) {
            Some(Stadium::Postwick)
                if self
                    .pool
                    .name(self.definition(attacker)?)
                    .is_some_and(|s| s.starts_with("赫普的")) =>
            {
                30
            }
            Some(Stadium::Studio) if p.stage == 1 => 10,
            _ => 0,
        })
    }
    pub(super) fn stadium_reduction(&self, defender: EntityId) -> Result<u16, DuelError> {
        Ok(match self.affecting_stadium(defender) {
            Some(Stadium::Cave)
                if self
                    .pool
                    .name(self.definition(defender)?)
                    .is_some_and(|s| s.starts_with("大吾的")) =>
            {
                30
            }
            Some(Stadium::Lab) if self.pokemon(defender)?.element == Element::Metal => 30,
            _ => 0,
        })
    }
}
