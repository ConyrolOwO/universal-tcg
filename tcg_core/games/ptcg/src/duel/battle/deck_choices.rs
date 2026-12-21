//! Printed deck and discard searches including limited top-card views and ordering.
use super::*;
use crate::combat::{
    Effect::{self, *},
    Technique::*,
};
use crate::printed::Element;
impl<R: SetupRandom> Duel<'_, R> {
    pub(super) fn shuffle_stack(&mut self, seat: SeatId) -> Result<(), DuelError> {
        self.trainer_shuffle(
            self.zones
                .get(seat, ZoneKind::Deck)
                .ok_or(DuelError::InvalidWorld)?,
        )?;
        Ok(())
    }

    pub(super) fn order_top(
        &mut self,
        owner: SeatId,
        offset: u16,
        end: u16,
    ) -> Result<(), DuelError> {
        let seat = self.turn.actor;
        let deck = self.members(owner, ZoneKind::Deck);
        let end = end.min(deck.len() as u16);
        if offset + 1 >= end {
            let viewed = deck[..usize::from(end)].to_vec();
            for id in viewed {
                self.known[entity_index(id)] = SeatMask::EMPTY;
            }
            return self.knockouts(false);
        }
        let options = deck[usize::from(offset)..usize::from(end)].to_vec();
        for &id in &options {
            self.known[entity_index(id)] = SeatMask::one(seat);
        }
        self.choose_effect(seat, OrderTop(owner, offset, end), options, 1, 1)
    }
    pub(super) fn position_card(
        &mut self,
        owner: SeatId,
        id: EntityId,
        slot: u16,
    ) -> Result<(), DuelError> {
        let zone = self
            .zones
            .get(owner, ZoneKind::Deck)
            .ok_or(DuelError::InvalidWorld)?;
        self.world
            .move_entity(id, Location { zone, slot }, IncarnationChange::Preserve)?;
        self.known[entity_index(id)] = SeatMask::EMPTY;
        Ok(())
    }

    pub(super) fn card_search(&mut self, rule: Effect, x: u16, used: u16) -> Result<(), DuelError> {
        let seat = self.turn.actor;
        let other = opponent(seat);
        let active = self.active(seat)?;
        let from = match rule {
            WaterBack | GrassBack | SteelBack | GearBack | Revive | ReviveWater | ReviveDragon
            | ReviveName | TrainerBack | RestoreDeck | WaterDeck => ZoneKind::Discard,
            HideItem | HideCard | HideSupport | StripGear | StripHand | ForceBench => {
                ZoneKind::Hand
            }
            _ => ZoneKind::Deck,
        };
        let owner = if from == ZoneKind::Hand || rule == TopShuffle {
            other
        } else {
            seat
        };
        let bench = matches!(
            rule,
            Revive
                | ReviveWater
                | ReviveDragon
                | ReviveName
                | CallClefairy
                | CallGrass
                | CallLillie
                | CallGreen
                | CallBug
                | CallFrog
                | CallBattery
                | CallFamily
                | TopBench
                | ForceBench
        );
        let top = match rule {
            TopDraw | TopCharge | TopBench => x,
            TopBottom | TopDiscard | TopShuffle => 1,
            _ => 60,
        };
        let group = self
            .members(owner, from)
            .iter()
            .copied()
            .take(top.into())
            .collect::<Vec<_>>();
        let mut max = match rule {
            TopBench | TopCharge => 60,
            MixedEnergy | MixedTeam | StackTwo | TopDraw | TopBottom | TopDiscard | TopShuffle
            | HideItem | HideCard | HideSupport | StripHand => 1,
            ForceBench => 2,
            _ => x,
        };
        if bench {
            max = max.min(
                self.bench_limit(owner)
                    .saturating_sub(self.members(owner, ZoneKind::Bench).len())
                    as u16,
            );
        }
        if max == 0 {
            if from == ZoneKind::Deck && used > 0 {
                self.shuffle_stack(owner)?;
            }
            return self.knockouts(false);
        }
        if from == ZoneKind::Hand
            || matches!(
                rule,
                TopDraw | TopBench | TopCharge | TopBottom | TopShuffle | TopDiscard
            )
        {
            self.events.push(Notice {
                event: DuelEvent::CardsRevealed {
                    cards: self.definitions(&group)?,
                },
                viewers: SeatMask::one(seat),
            });
        }
        let mut options = Vec::new();
        for &id in &group {
            if from == ZoneKind::Discard
                && !self.can_reclaim(id)
                && !matches!(rule, Revive | ReviveDragon | ReviveWater | ReviveName)
            {
                continue;
            }
            let def = self.definition(id)?;
            let name = self.pool.name(def).unwrap_or("");
            let mon = self
                .pokemon(id)
                .ok()
                .filter(|_| matches!(self.card_rule(id), Ok(CardRules::Pokemon(_))));
            let ty = mon.map(|p| p.element);
            let basic = matches!(self.card_rule(id)?, CardRules::Energy(_));
            let item = matches!(self.card_rule(id)?, CardRules::Item | CardRules::Fossil(_));
            let tool = matches!(self.card_rule(id)?, CardRules::Tool(_));
            let legal = match rule {
                MixedEnergy => {
                    matches!(self.card_rule(id)?,CardRules::Energy(e) if used & (1<<(*e as u8))==0)
                }
                MixedTeam => ty.is_some_and(|e| used & (1 << (e as u8)) == 0),
                WaterBack | WaterDeck => self.match_energy(id, 5),
                SteelBack => self.match_energy(id, 7),
                GrassBack | FindGrass => self.match_energy(id, 3),
                GearBack | StripGear => item || tool,
                TrainerBack => {
                    item || tool
                        || matches!(
                            self.card_rule(id)?,
                            CardRules::Stadium(_) | CardRules::Supporter
                        )
                }
                RestoreDeck => basic || mon.is_some(),
                Revive | TopBench => mon.is_some(),
                ReviveDragon => ty == Some(Element::Dragon),
                ReviveWater => ty == Some(Element::Water),
                ReviveName => name == "夜巡灵",
                CallClefairy => name == "皮皮",
                CallGrass => ty == Some(Element::Grass),
                CallGreen => self.pool.is_basic_pokemon(def) && ty == Some(Element::Grass),
                CallBug => name == "强颚鸡母虫",
                CallFrog => name == "呱呱泡蛙",
                CallBattery => name == "虫电宝",
                CallFamily => matches!(name, "一家鼠" | "一家鼠ex"),
                CallLillie => self.pool.is_basic_pokemon(def) && name.starts_with("莉莉艾的"),
                FindMisty => ty.is_some() && name.starts_with("小霞的"),
                FindFennel => name == "真菰",
                FindFire => ty == Some(Element::Fire) || self.match_energy(id, 4),
                FindDark => ty == Some(Element::Darkness),
                FindLightning => ty == Some(Element::Lightning),
                MatchColor => ty.is_some_and(|e| {
                    self.attached(seat, active)
                        .iter()
                        .any(|&c| matches!(self.card_rule(c),Ok(CardRules::Energy(t))if *t==e))
                }),
                HideItem => item,
                HideSupport => matches!(self.card_rule(id)?, CardRules::Supporter),
                ForceBench => self.pool.is_basic_pokemon(def),
                TopCharge => basic,
                PoisonCharge => self.match_energy(id, 6),
                TopDraw => group.first() == Some(&id),
                FindSwitch | TopDiscard | TopShuffle | TopBottom | HideCard | StripHand
                | StackTwo => true,
                _ => return Err(DuelError::InvalidChoice),
            };
            if legal {
                options.push(id);
            }
        }
        if rule == StripGear {
            return self.finish_search(rule, x, used, &options);
        }
        if options.is_empty() {
            if from == ZoneKind::Deck
                && !matches!(rule, TopDiscard | TopShuffle | TopBottom | TopDraw)
            {
                self.shuffle_stack(owner)?;
            }
            if rule == FindSwitch {
                return self.optional_switch(seat);
            }
            return self.knockouts(false);
        }
        for &id in &options {
            if from != ZoneKind::Discard {
                self.known[entity_index(id)] =
                    self.known[entity_index(id)].union(SeatMask::one(seat));
            }
        }
        if from == ZoneKind::Deck && top == 60 {
            options.sort_by_key(|&id| self.definition(id).ok());
        }
        max = max.min(options.len() as u16);
        let min = u16::from(matches!(
            rule,
            GrassBack
                | TrainerBack
                | Revive
                | HideCard
                | HideSupport
                | HideItem
                | StripHand
                | StackTwo
        ));
        self.choose_effect(seat, SearchEffect(rule, x, used), options, min, max)
    }

    pub(super) fn optional_switch(&mut self, seat: SeatId) -> Result<(), DuelError> {
        let options = self.members(seat, ZoneKind::Bench).to_vec();
        if options.is_empty() {
            return self.knockouts(false);
        }
        self.choose_effect(seat, Switch(true), options, 0, 1)
    }
    pub(super) fn finish_search(
        &mut self,
        rule: Effect,
        x: u16,
        used: u16,
        cards: &[EntityId],
    ) -> Result<(), DuelError> {
        let seat = self.turn.actor;
        let other = opponent(seat);
        let active = self.active(seat)?;
        let mut shuffle = true;
        match rule {
            CallClefairy | CallGrass | CallLillie | CallGreen | CallBug | CallFrog
            | CallBattery | CallFamily | TopBench => {
                self.move_cards(seat, ZoneKind::Deck, ZoneKind::Bench, cards)?;
            }
            Revive | ReviveWater | ReviveDragon | ReviveName => {
                self.move_cards(seat, ZoneKind::Discard, ZoneKind::Bench, cards)?;
                shuffle = false;
            }
            WaterBack | SteelBack | GrassBack | GearBack | TrainerBack => {
                self.reveal_to_hand(seat, ZoneKind::Discard, cards)?;
                shuffle = false;
            }
            RestoreDeck | WaterDeck => {
                self.move_cards(seat, ZoneKind::Discard, ZoneKind::Deck, cards)?
            }
            TopCharge | PoisonCharge => {
                for &id in cards {
                    let order = self.attached(seat, active).len();
                    self.move_cards(seat, ZoneKind::Deck, ZoneKind::Attached, &[id])?;
                    self.energy[entity_index(id)] = EnergyEdge::new(active, order);
                    self.on_special_attachment(seat, ZoneKind::Deck, id, active)?;
                }
                if rule == PoisonCharge && !cards.is_empty() {
                    self.inflict_status(active, POISON)?;
                }
            }
            HideItem | HideCard | HideSupport | StripGear | StripHand | ForceBench => {
                let to = match rule {
                    StripGear | StripHand => ZoneKind::Discard,
                    ForceBench => ZoneKind::Bench,
                    _ => ZoneKind::Deck,
                };
                self.move_cards(other, ZoneKind::Hand, to, cards)?;
                for &id in self
                    .members(other, ZoneKind::Hand)
                    .to_vec()
                    .iter()
                    .chain(cards)
                {
                    self.known[entity_index(id)] = SeatMask::EMPTY;
                }
                shuffle = false;
            }
            TopDraw | TopDiscard | TopBottom | TopShuffle => {
                let owner = if rule == TopShuffle { other } else { seat };
                let id = self.members(owner, ZoneKind::Deck)[0];
                self.known[entity_index(id)] = SeatMask::EMPTY;
                if !cards.is_empty() {
                    match rule {
                        TopBottom => self.position_card(
                            seat,
                            id,
                            self.members(seat, ZoneKind::Deck).len() as u16 - 1,
                        )?,
                        TopShuffle => self.shuffle_stack(other)?,
                        _ => self.take_top(seat, x.max(1).into(), ZoneKind::Discard)?,
                    }
                }
                if rule == TopDraw {
                    self.take_top(seat, x.into(), ZoneKind::Hand)?;
                }
                shuffle = false;
            }
            MixedEnergy | MixedTeam => {
                self.reveal_to_hand(seat, ZoneKind::Deck, cards)?;
                if let Some(&id) = cards.first()
                    && x > 1
                {
                    let element = match self.card_rule(id)? {
                        CardRules::Energy(e) => *e,
                        _ => self.pokemon(id)?.element,
                    };
                    return self.card_search(rule, x - 1, used | (1 << (element as u8)));
                }
            }
            FindSwitch => self.move_cards(seat, ZoneKind::Deck, ZoneKind::Hand, cards)?,
            FindMisty | FindFennel | FindFire | FindDark | FindLightning | MatchColor
            | FindGrass => self.reveal_to_hand(seat, ZoneKind::Deck, cards)?,
            _ => return Err(DuelError::InvalidChoice),
        }
        if shuffle {
            self.shuffle_stack(seat)?;
        }
        if rule == FindSwitch {
            return self.optional_switch(seat);
        }
        self.knockouts(false)
    }
    pub(super) fn reveal_to_hand(
        &mut self,
        seat: SeatId,
        from: ZoneKind,
        cards: &[EntityId],
    ) -> Result<(), DuelError> {
        if !cards.is_empty() {
            for &id in cards {
                self.known[entity_index(id)] = ALL;
            }
            self.emit(DuelEvent::CardsRevealed {
                cards: self.definitions(cards)?,
            });
            self.move_cards(seat, from, ZoneKind::Hand, cards)?;
        }
        Ok(())
    }
}
