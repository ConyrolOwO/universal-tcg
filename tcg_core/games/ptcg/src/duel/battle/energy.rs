//! Attacks with repeated Energy choices. An assignment is committed only
//! after both the card and its eligible recipient have been selected.
use super::*;
use crate::printed::Element;
use EnergyRule::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum EnergyRule {
    ElementBlast,
    MoonMove,
    Wheel,
    Mud,
    StaticCharge,
    Dislocate,
    Storm,
    Prepare,
    Wave,
    Cheer,
    Hound,
    DualTurbo,
    NewLeaf,
    Peak,
    Feast,
    Blend,
    Rain,
    Focus,
    Graffiti,
    Prism,
    Kiss,
    MetalMove,
    Rotate,
    Dragon,
}
impl EnergyRule {
    pub(crate) fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "energy_element_blast" => ElementBlast,
            "energy_moon_move" => MoonMove,
            "energy_wheel" => Wheel,
            "energy_mud" => Mud,
            "energy_static_charge" => StaticCharge,
            "energy_dislocate" => Dislocate,
            "energy_storm" => Storm,
            "energy_prepare" => Prepare,
            "energy_wave" => Wave,
            "energy_cheer" => Cheer,
            "energy_hound" => Hound,
            "energy_dual_turbo" => DualTurbo,
            "energy_new_leaf" => NewLeaf,
            "energy_peak" => Peak,
            "energy_feast" => Feast,
            "energy_blend" => Blend,
            "energy_rain" => Rain,
            "energy_focus" => Focus,
            "energy_graffiti" => Graffiti,
            "energy_prism" => Prism,
            "energy_kiss" => Kiss,
            "energy_metal_move" => MetalMove,
            "energy_rotate" => Rotate,
            "energy_dragon" => Dragon,
            _ => return None,
        })
    }
    fn source(self) -> ZoneKind {
        match self {
            ElementBlast | MoonMove | Wheel | Dislocate | Storm | Blend | MetalMove => {
                ZoneKind::Attached
            }
            Cheer | NewLeaf | Feast | Rotate => ZoneKind::Hand,
            Mud | DualTurbo | Focus | Graffiti | Dragon => ZoneKind::Discard,
            _ => ZoneKind::Deck,
        }
    }
    fn optional(self) -> bool {
        matches!(
            self,
            MoonMove
                | StaticCharge
                | Prepare
                | Wave
                | DualTurbo
                | Peak
                | Blend
                | Rain
                | Graffiti
                | Prism
                | Kiss
                | MetalMove
                | Rotate
        )
    }
    fn amount(self) -> u8 {
        match self {
            Mud | Hound | MoonMove | Blend | Rain | MetalMove => CARDS as u8,
            ElementBlast | Wave | Graffiti | Prism => 3,
            StaticCharge => 4,
            Wheel | Prepare | DualTurbo | Peak | Rotate => 2,
            _ => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Step {
    Energy,
    Target(EntityId),
    Call,
    Switch,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct EnergyPlan {
    kind: EnergyRule,
    step: Step,
    left: u8,
    host: Option<EntityId>,
    moved: u128,
    recipients: u128,
    top: u128,
    types: u8,
    grass: u8,
    lightning: u8,
}

fn bit(id: EntityId) -> u128 {
    1u128 << id.0
}
const _: () = assert!(CARDS <= 128);

impl EnergyPlan {
    fn owner(self, seat: SeatId) -> SeatId {
        if matches!(self.kind, Dislocate | Graffiti) {
            opponent(seat)
        } else {
            seat
        }
    }
    fn accepts(self, rule: &CardRules<'_>) -> bool {
        let CardRules::Energy(e) = rule else {
            return matches!(rule, CardRules::Special(_))
                && matches!(self.kind, Cheer | Feast | Rain | Focus | Graffiti);
        };
        match self.kind {
            Mud => *e == Element::Fighting,
            StaticCharge => {
                (*e == Element::Grass && self.grass < 2)
                    || (*e == Element::Lightning && self.lightning < 2)
            }
            Prepare => *e == Element::Water,
            Wave | DualTurbo | Dragon => *e == Element::Fire,
            Hound => *e == Element::Darkness,
            NewLeaf => *e == Element::Grass,
            Prism => e.energy_index().is_some_and(|i| self.types & (1 << i) == 0),
            Rotate => *e == Element::Lightning,
            _ => true,
        }
    }
}

impl<R: SetupRandom> Duel<'_, R> {
    pub(super) fn begin_energy_attack(&mut self, kind: EnergyRule) -> Result<(), DuelError> {
        let seat = self.turn.actor;
        let mut plan = EnergyPlan {
            kind,
            step: Step::Energy,
            left: kind.amount(),
            host: None,
            moved: 0,
            recipients: 0,
            top: 0,
            types: 0,
            grass: 0,
            lightning: 0,
        };
        match kind {
            Rain => {
                let cards = self
                    .members(seat, ZoneKind::Deck)
                    .iter()
                    .take(20)
                    .copied()
                    .collect::<Vec<_>>();
                plan.top = cards.iter().fold(0, |mask, &id| mask | bit(id));
                self.events.push(Notice {
                    event: DuelEvent::CardsRevealed {
                        cards: self.definitions(&cards)?,
                    },
                    viewers: SeatMask::one(seat),
                });
            }
            Kiss => {
                if self.members(seat, ZoneKind::Bench).len() >= self.bench_limit(seat) {
                    return self.knockouts(false);
                }
                let mut targets = self
                    .members(seat, ZoneKind::Deck)
                    .iter()
                    .copied()
                    .filter(
                        |&id| matches!(self.card_rule(id),Ok(CardRules::Pokemon(p)) if p.stage==0),
                    )
                    .collect::<Vec<_>>();
                if targets.is_empty() {
                    return self.end_energy_attack(plan);
                }
                self.reveal_energy_candidates(seat, &mut targets);
                plan.step = Step::Call;
                return self.choose_effect(seat, Technique::EnergyPick(plan), targets, 0, 1);
            }
            Rotate => {
                let targets = self.members(seat, ZoneKind::Bench).to_vec();
                plan.host = Some(self.active(seat)?);
                if !targets.is_empty() {
                    plan.step = Step::Switch;
                    return self.choose_effect(seat, Technique::EnergyPick(plan), targets, 1, 1);
                }
            }
            _ => {}
        }
        self.choose_next_energy(plan)
    }

    fn reveal_energy_candidates(&mut self, seat: SeatId, targets: &mut [EntityId]) {
        targets.sort_by_key(|&id| self.definition(id).ok());
        for &id in targets.iter() {
            self.known[entity_index(id)] = SeatMask::one(seat);
        }
    }

    fn end_energy_attack(&mut self, plan: EnergyPlan) -> Result<(), DuelError> {
        let seat = self.turn.actor;
        if plan.kind.source() == ZoneKind::Deck {
            self.trainer_shuffle(
                self.zones
                    .get(seat, ZoneKind::Deck)
                    .ok_or(DuelError::InvalidWorld)?,
            )?;
        }
        if plan.kind == ElementBlast {
            let ids = self
                .attached(seat, self.active(seat)?)
                .into_iter()
                .filter(|&id| plan.moved & bit(id) != 0)
                .collect::<Vec<_>>();
            self.discard_for_attack(seat, &ids)?;
        }
        self.knockouts(false)
    }

    // An all-type unit pays one distinct deficit, never all three at once.
    fn blast_units(&self, seat: SeatId, host: EntityId, selected: u128) -> Result<u8, DuelError> {
        let mut regular = 0u8;
        let mut wild = 0;
        for id in self.attached(seat, host) {
            if selected & bit(id) == 0 {
                continue;
            }
            match self.provided_energy(seat, host, id)? {
                Element::Water => regular |= 1,
                Element::Fire => regular |= 2,
                Element::Lightning => regular |= 4,
                Element::Wild => wild += self.energy_units(seat, host, id)?,
                _ => {}
            }
        }
        Ok((regular.count_ones() as u8 + wild).min(3))
    }
    fn movable_energy(
        &self,
        plan: EnergyPlan,
        owner: SeatId,
        card: EntityId,
    ) -> Result<bool, DuelError> {
        let Some(host) = self.energy[entity_index(card)].host() else {
            return Ok(false);
        };
        let element = self.provided_energy(owner, host, card)?;
        let active = self.active(owner)?;
        Ok(match plan.kind {
            ElementBlast => {
                host == active
                    && self.blast_units(owner, host, plan.moved | bit(card))?
                        > self.blast_units(owner, host, plan.moved)?
            }
            MoonMove => element.provides(Element::Psychic),
            MetalMove => element.provides(Element::Metal),
            Wheel => host == active && element.provides(Element::Darkness),
            Storm => host == active && matches!(self.card_rule(card)?, CardRules::Energy(_)),
            Kiss => host == active,
            Dislocate => !self.guard_effects(self.active(self.turn.actor)?, host)?,
            Blend => true,
            _ => false,
        })
    }
    fn energy_recipients(
        &self,
        plan: EnergyPlan,
        energy: EntityId,
    ) -> Result<Vec<EntityId>, DuelError> {
        let seat = self.turn.actor;
        let owner = plan.owner(seat);
        let source = self.energy[entity_index(energy)].host();
        let active = self.active(owner)?;
        let mut targets = vec![];
        for id in self.field_cards(owner) {
            if source == Some(id) || plan.host.is_some_and(|h| h != id) {
                continue;
            }
            if plan.kind.source() != ZoneKind::Attached && !self.accepts_energy(id, energy) {
                continue;
            }
            if owner != seat && self.guard_effects(self.active(seat)?, id)? {
                continue;
            }
            let p = self.pokemon(id)?;
            let valid = match plan.kind {
                Hound | Mud | Wave | DualTurbo => {
                    id != active
                        && plan.recipients & bit(id) == 0
                        && (plan.kind != Hound
                            || self.pool.name(self.definition(id)?) == Some("戴鲁比"))
                }
                NewLeaf | Storm | Wheel => id != active,
                Prepare => p.stage == 0,
                Peak => p.future,
                Prism => p.tera,
                Focus | Feast => id == active,
                Dragon => p.element == Element::Dragon,
                _ => true,
            };
            if valid {
                targets.push(id);
            }
        }
        Ok(targets)
    }
    fn choose_next_energy(&mut self, mut plan: EnergyPlan) -> Result<(), DuelError> {
        let seat = self.turn.actor;
        if plan.left == 0 {
            return self.end_energy_attack(plan);
        }
        let owner = plan.owner(seat);
        let zone = if plan.kind == Kiss {
            ZoneKind::Attached
        } else {
            plan.kind.source()
        };
        let mut choices = vec![];
        for &card in self.members(owner, zone) {
            if plan.moved & bit(card) != 0 || (plan.kind == Rain && plan.top & bit(card) == 0) {
                continue;
            }
            let allowed = if zone == ZoneKind::Attached {
                self.movable_energy(plan, owner, card)?
            } else {
                plan.accepts(self.card_rule(card)?)
            };
            if allowed
                && (plan.kind == ElementBlast || !self.energy_recipients(plan, card)?.is_empty())
            {
                choices.push(card);
            }
        }
        if choices.is_empty() {
            return self.end_energy_attack(plan);
        }
        if zone == ZoneKind::Deck {
            self.reveal_energy_candidates(seat, &mut choices);
        }
        plan.step = Step::Energy;
        let optional = plan.kind.optional() && plan.kind != Kiss;
        self.choose_effect(
            seat,
            Technique::EnergyPick(plan),
            choices,
            u16::from(!optional),
            1,
        )
    }
    pub(super) fn apply_energy_pick(
        &mut self,
        mut plan: EnergyPlan,
        choices: &[EntityId],
    ) -> Result<(), DuelError> {
        let seat = self.turn.actor;
        let Some(&id) = choices.first() else {
            return self.end_energy_attack(plan);
        };
        match plan.step {
            Step::Call => {
                self.move_cards(seat, ZoneKind::Deck, ZoneKind::Bench, &[id])?;
                plan.host = Some(id);
                self.choose_next_energy(plan)
            }
            Step::Switch => {
                let old = self.active(seat)?;
                self.move_cards(seat, ZoneKind::Active, ZoneKind::Bench, &[old])?;
                self.move_cards(seat, ZoneKind::Bench, ZoneKind::Active, &[id])?;
                self.choose_next_energy(plan)
            }
            Step::Energy if plan.kind == ElementBlast => {
                plan.moved |= bit(id);
                plan.left -= 1;
                self.choose_next_energy(plan)
            }
            Step::Energy => {
                let targets = self.energy_recipients(plan, id)?;
                if let [host] = targets.as_slice() {
                    return self.place_selected_energy(plan, id, *host);
                }
                plan.step = Step::Target(id);
                self.choose_effect(seat, Technique::EnergyPick(plan), targets, 1, 1)
            }
            Step::Target(card) => self.place_selected_energy(plan, card, id),
        }
    }
    fn place_selected_energy(
        &mut self,
        mut plan: EnergyPlan,
        card: EntityId,
        host: EntityId,
    ) -> Result<(), DuelError> {
        let seat = self.turn.actor;
        let owner = plan.owner(seat);
        let zone = if plan.kind == Kiss {
            ZoneKind::Attached
        } else {
            plan.kind.source()
        };
        let mut paid = 1;
        if zone == ZoneKind::Attached {
            if plan.kind == Wheel {
                paid = self.energy_units(owner, self.active(owner)?, card)?;
            }
            self.transfer_energy(owner, card, host)?;
        } else {
            if let CardRules::Energy(e) = self.card_rule(card)? {
                if let Some(i) = e.energy_index() {
                    plan.types |= 1 << i;
                }
                plan.grass += u8::from(*e == Element::Grass);
                plan.lightning += u8::from(*e == Element::Lightning);
            }
            self.attach_energy(owner, zone, card, host)?;
            self.known[entity_index(card)] = SeatMask::EMPTY;
        }
        plan.left = plan.left.saturating_sub(paid);
        plan.moved |= bit(card);
        plan.recipients |= bit(host);
        match plan.kind {
            NewLeaf => self.restore_hp(host, u16::MAX)?,
            Feast => self.restore_hp(host, 60)?,
            Wheel | Prepare => plan.host = Some(host),
            _ => {}
        }
        self.choose_next_energy(plan)
    }
}
