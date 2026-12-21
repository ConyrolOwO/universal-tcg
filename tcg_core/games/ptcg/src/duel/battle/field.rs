//! Board-dependent attack formulas. Hidden zones are only used for public counts.
use super::*;
use crate::combat::Effect::{self, *};
use crate::printed::Element;

impl<R: SetupRandom> Duel<'_, R> {
    pub(super) fn typed_units(
        &self,
        seat: SeatId,
        host: EntityId,
        ty: u16,
    ) -> Result<u16, DuelError> {
        self.attached(seat, host)
            .into_iter()
            .filter(|&id| self.attached_type(seat, host, id, ty))
            .try_fold(0, |n, id| {
                Ok(n + u16::from(self.energy_units(seat, host, id)?))
            })
    }

    pub(super) fn field_multiplier(
        &self,
        rule: Effect,
        seat: SeatId,
        source: EntityId,
        target: EntityId,
    ) -> Result<Option<u16>, DuelError> {
        let other = opponent(seat);
        let own = self.in_play(seat);
        let foes = self.in_play(other);
        let bench = self.members(seat, ZoneKind::Bench);
        let trash = self.members(seat, ZoneKind::Discard);
        let theirs = self.members(other, ZoneKind::Discard);
        let prizes = self.members(other, ZoneKind::Prize).len();
        let a = entity_index(source);
        let d = entity_index(target);
        let name = |id| {
            self.definition(id)
                .ok()
                .and_then(|id| self.pool.name(id))
                .unwrap_or("")
        };
        let has = |s: &str| bench.iter().any(|&id| name(id) == s);
        let element = |id| self.pokemon(id).map(|p| p.element);
        let tags = |id| self.pokemon(id).is_ok_and(|p| p.tera);
        let colors = |cards: &[EntityId]| {
            cards
                .iter()
                .filter_map(|&id| element(id).ok())
                .fold(0u16, |mask, e| mask | (1 << e as u8))
                .count_ones() as u16
        };
        let special = |id| matches!(self.card_rule(id), Ok(CardRules::Special(_)));
        let basic = |id| matches!(self.card_rule(id), Ok(CardRules::Energy(_)));
        let ink = |id| self.damage[entity_index(id)] / 10;
        let total = |seat, host| self.energy_total(seat, host);
        let energy = |cards: &[EntityId], seat, ty| -> Result<u16, DuelError> {
            cards
                .iter()
                .try_fold(0, |n, &id| Ok(n + self.typed_units(seat, id, ty)?))
        };
        let count = match rule {
            EmptySting => self.members(seat, ZoneKind::Hand).is_empty() as u16,
            BenchMagmar => has("鸭嘴火兽") as u16,
            BenchElectabuzz => has("电击兽") as u16,
            BenchIllumise => has("甜甜萤") as u16,
            BenchMightyena => has("大狼犬") as u16,
            BenchFalinks => has("列阵兵") as u16,
            BenchDurant => has("铁蚁") as u16,
            BenchNidoking => bench.iter().any(|&id| name(id).contains("尼多王")) as u16,
            BeldumPair => (has("铁哑铃") && has("金属怪")) as u16,
            Pikachu => own
                .iter()
                .filter(|&&id| matches!(name(id), "皮卡丘" | "皮卡丘ex"))
                .count() as u16,
            BasicColors => {
                let mut mask = 0u16;
                for &host in &own {
                    for id in self.attached(seat, host) {
                        if let CardRules::Energy(e) = self.card_rule(id)? {
                            mask |= 1 << (*e as u8);
                        }
                    }
                }
                mask.count_ones() as u16
            }
            BabyBench => bench
                .iter()
                .filter(|&&id| self.max_hp(id).is_ok_and(|hp| hp == 30))
                .count() as u16,
            EvenPrizes => matches!(prizes, 2 | 4) as u16,
            TheirTool => self.tools[d].is_some() as u16,
            SpecialCount => self
                .attached(seat, source)
                .iter()
                .filter(|&&id| special(id))
                .count() as u16,
            ShareType => own.iter().any(|&id| {
                foes.iter()
                    .any(|&foe| element(id).ok() == element(foe).ok())
            }) as u16,
            TheirFire => energy(&foes, other, 4)?,
            Gas => own
                .iter()
                .chain(&foes)
                .filter(|&&id| name(id).contains("瓦斯弹") || name(id).contains("双弹瓦斯"))
                .count() as u16,
            Adventure => trash.iter().filter(|&&id| name(id) == "阿响的冒险").count() as u16,
            Rockets => own
                .iter()
                .filter(|&&id| name(id).starts_with("火箭队的"))
                .count() as u16,
            Healed => (self.combat.healed[a] == self.turn.number) as u16,
            TenFire => (trash.iter().filter(|&&id| self.match_energy(id, 4)).count() >= 10) as u16,
            TheirItems => theirs
                .iter()
                .filter(|&&id| {
                    matches!(
                        self.card_rule(id),
                        Ok(CardRules::Fossil(_) | CardRules::Item)
                    )
                })
                .count() as u16,
            PrizesRecoil | PrizesDiscard => 6u16.saturating_sub(prizes as u16),
            Evolutions => own
                .iter()
                .filter(|&&id| self.pokemon(id).is_ok_and(|p| p.stage > 0))
                .count() as u16,
            Promoted => (self.combat.promoted[a] == self.turn.number) as u16,
            ResistFight => self
                .pokemon(target)?
                .resistance
                .is_some_and(|(e, _)| e == Element::Fighting) as u16,
            FightingMarks => bench
                .iter()
                .filter(|&&id| element(id).ok() == Some(Element::Fighting))
                .map(|&id| ink(id))
                .sum(),
            TheirBasic => theirs.iter().filter(|&&id| basic(id)).count() as u16,
            Iono => {
                let mut n = 0;
                for &id in &own {
                    if name(id).starts_with("奇树的") {
                        n += self.typed_units(seat, id, 1)?;
                    }
                }
                n
            }
            StageTwoBench => bench
                .iter()
                .filter(|&&id| self.pokemon(id).is_ok_and(|p| p.stage == 2))
                .count() as u16,
            CynthiaMarks => bench
                .iter()
                .filter(|&&id| name(id).starts_with("竹兰的"))
                .map(|&id| ink(id))
                .sum(),
            Unhurt => (self.damage[a] == 0) as u16,
            TheirEx => foes
                .iter()
                .filter(|&&id| self.pokemon(id).is_ok_and(|p| p.prizes >= 2))
                .count() as u16,
            Tatsugiri => trash.iter().filter(|&&id| name(id) == "米立龙").count() as u16,
            LightningBench => bench
                .iter()
                .filter(|&&id| element(id).ok() == Some(Element::Lightning))
                .count() as u16,
            LastPrize => (prizes == 1) as u16,
            Family => own.iter().filter(|&&id| name(id) == "一家鼠").count() as u16,
            OurStadium => (!self.members(seat, ZoneKind::Stadium).is_empty()) as u16,
            BothActive => total(seat, source)? + total(other, target)?,
            RevengeStun => (self.combat.revenge[index(seat)] == self.turn.number) as u16,
            BenchColors => colors(bench),
            Abilities => foes
                .iter()
                .filter(|&&id| self.pokemon(id).is_ok_and(|p| p.ability_name.is_some()))
                .count() as u16,
            GrassBench => bench
                .iter()
                .filter(|&&id| self.typed_units(seat, id, 3).is_ok_and(|n| n > 0))
                .count() as u16,
            TheirHand => self.members(other, ZoneKind::Hand).len() as u16,
            OurPsychic => energy(&own, seat, 2)?,
            SmallDeck => (self.members(seat, ZoneKind::Deck).len() <= 3) as u16,
            TheirDiscarded => theirs
                .iter()
                .filter(|&&id| basic(id) || special(id))
                .count() as u16,
            Tulip => trash.iter().any(|&id| name(id) == "莉普") as u16,
            Sick => (self.combat.conditions[a].flags != 0) as u16,
            DurantMarks => own
                .iter()
                .filter(|&&id| name(id) == "铁蚁")
                .map(|&id| ink(id))
                .sum(),
            Grass => own
                .iter()
                .filter(|&&id| element(id).ok() == Some(Element::Grass))
                .count() as u16,
            BenchMetal => bench
                .iter()
                .any(|&id| element(id).ok() == Some(Element::Metal))
                as u16,
            BreakStadium | Stadium => self.stadium().is_some() as u16,
            TheyHaveWater => {
                foes.iter()
                    .any(|&id| element(id).ok() == Some(Element::Water)) as u16
            }
            Charjabug => bench.iter().filter(|&&id| name(id) == "虫电宝").count() as u16,
            OurPower => {
                (own.iter()
                    .try_fold(0u16, |n, &id| total(seat, id).map(|v| v + n))?
                    >= 3) as u16
            }
            AllHurt => (!bench.is_empty() && bench.iter().all(|&id| ink(id) > 0)) as u16,
            Burning => (self.combat.conditions[d].flags & BURN != 0) as u16,
            EvolutionDiscard => (self.pokemon(target)?.stage > 0) as u16,
            StageOne => own
                .iter()
                .filter(|&&id| self.pokemon(id).is_ok_and(|p| p.stage == 1))
                .count() as u16,
            Confused => (self.combat.conditions[d].flags & CONFUSION != 0) as u16,
            Cubone => bench
                .iter()
                .any(|&id| name(id) == "卡拉卡拉" && ink(id) > 0) as u16,
            TheirFuture => {
                foes.iter()
                    .any(|&id| self.pokemon(id).is_ok_and(|p| p.future)) as u16
            }
            DarkPower => (energy(&own, seat, 6)? >= 3) as u16,
            Poisoned => (self.combat.conditions[a].flags & POISON != 0) as u16,
            WoundedTeam => own.iter().filter(|&&id| ink(id) > 0).count() as u16,
            Tera => tags(target) as u16,
            LateBench => bench.len() as u16,
            OurGrass => energy(&own, seat, 3)?,
            BenchTera => bench.iter().any(|&id| tags(id)) as u16,
            FourLeft => (prizes <= 4) as u16,
            TheirSpecial => foes
                .iter()
                .flat_map(|&id| self.attached(other, id))
                .filter(|&id| special(id))
                .count() as u16,
            More => (total(seat, source)? > total(other, target)?) as u16,
            ThreeBench => (self.members(other, ZoneKind::Bench).len() >= 3) as u16,
            AttachedBasic => self
                .attached(seat, source)
                .iter()
                .filter(|&&id| basic(id))
                .count() as u16,
            Heavy => (self.retreat_cost(other, target)? >= 2) as u16,
            Same => (total(seat, source)? == total(other, target)?) as u16,
            TwoGrass => (self.typed_units(seat, source, 3)? >= 2) as u16,
            Basics => own
                .iter()
                .filter(|&&id| self.pokemon(id).is_ok_and(|p| p.stage == 0))
                .count() as u16,
            _ => return Ok(None),
        };
        Ok(Some(count))
    }
}
