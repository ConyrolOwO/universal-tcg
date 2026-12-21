//! Activated and continuous printed rules. Card text is never evaluated while playing.
mod actions;
mod choices;
mod continuous;
mod damage;
mod departure;
mod energy;
mod modes;
mod protections;
mod requirements;
mod response;
mod shared;
#[cfg(test)]
mod tests;
mod transfers;
mod transform;
mod triggers;

use super::*;
use crate::{
    combat::{BURN, POISON},
    printed::{Attack, Element},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Ability {
    None,
    Heal(u16, u16),
    HealActive(u16, u16),
    HealTeam(u16),
    Cure,
    Draw(u16, u16),
    DrawTo(u16),
    DrawBoth(u16),
    Switch,
    SwitchSelf,
    SwitchIn,
    HandReveal,
    Condition(u16),
    AttachHand(u16, u16),
    AttachDiscard(u16, u16),
    AttachHeal(u16),
    DrawDiscardEnergy(u16),
    DrawDiscard(u16),
    GuardEffects,
    GuardAbilities,
    BasicAttackCost,
    StadiumLock,
    BenchGuard,
    BenchAura(u16),
    Reduce(u16),
    ReduceEnergy(u16),
    ReduceFull(u16),
    ReduceAura(u16, u16),
    GuardEx,
    GuardBasicEx,
    GuardSkilled,
    GuardTera,
    GuardEqual,
    GuardLightning,
    GuardFire,
    GuardLarge(u16),
    Sturdy,
    Dodge(u16),
    Endure,
    StatusGuard(u16),
    Retaliate(u16, u16),
    RetaliateStatus(u16),
    RetreatAura(u16),
    RetreatFree(u16, u16),
    RetreatEnergy(u16),
    RetreatEmpty,
    RetreatIncrease(u16, u16),
    RetreatLock,
    AttackFirst,
    AttackRestrictEx,
    AttackRequireTeam(u16),
    AttackLock(u16),
    ItemLock,
    AttackCost(u16),
    CostBench,
    CostPrizes,
    CostDiscard,
    CostThree,
    CostPartner,
    CostEqual,
    CostTera,
    Evolve(u16),
    Boost(u16, u16),
    BoostWounds(u16, u16),
    BoostVsSkilled(u16),
    Debuff(u16),
    MillOnEvolve(u16),
    MillEnd(u16),
    BurnBonus(u16),
    PoisonBonus(u16),
    CheckupDamage(u16, u16),
    CheckupHeal(u16),
    HpGrass(u16),
    HpFighting(u16),
    HpMetal(u16),
    HpDark(u16),
    HpAura(u16),
    HealBlock(u16),
    SleepHeal,
    SleepTwice,
    FamilyCounter(u16),
    FishCounter(u16),
    MetalCounter(u16),
    Bird(u16),
    BurnCost(u16),
    DrawLightning(u16),
    PassFire,
    ReturnBasic(u16),
    PeekBoth,
    DrawBottom(u16),
    InstantBench(u16),
    Search(u16, u16),
    Force(u16),
    EnergyChoice(u16),
    WeaknessAura(u16),
    DragonWeakness,
    KeepPoison,
    PrizeBonus(u16),
    PrizeGuard(u16),
    Trigger,
    ChargeNext(u16, u16),
    MoveTo(u16),
    Festival,
    HpSpecial(u16),
    WardSpecial,
    NoWeakness,
    Piercing,
    ToolCounter(u16),
    Destiny(u16),
    PrizeVoid,
    PrizePartner(u16),
    PrizeBasic(u16),
    HurtDraw(u16),
    HurtBoost(u16),
    FirstDraw(u16),
    FoeRedraw(u16),
    Comeback(u16),
    Rebuild(u16),
    EndDraw(u16),
    DarkSwitch,
    Damp,
    PoisonField,
    Bouquet(u16),
    Therapy,
    FireBoost(u16),
    MoveWound(u16),
    MoveDamage(u16),
    MoveRocket,
    Pulse(u16),
    Arrival(u16),
    EvolutionHit(u16),
    SelfBomb(u16),
    BurnSwitch,
    Lifeboat,
    Delivery,
    SlimeChoice,
    StatusChoice,
    TurboDiscard,
    LightningRod,
    BlockRecycle,
    Lucky,
    Depart(u16),
    SharedAttack(u16),
    Suppress(u16),
    Revert,
    TrainerGuard,
    Dual(u16),
    MoonShield,
    MultiTool,
    BlockRecovery,
    DustField,
    StellarVeil,
    Turbo(u16),
    HeroOnly,
    SupporterGuard,
    JanineDraw(u16),
    BlockReturn,
    Rainbow,
    Slime,
    Tail,
    BlockAce,
    AntiPlasma,
    Transfer(u16),
    AfterDamage(u16),
    RocketGuard,
    ChargedGuard,
    PrizeHp(u16),
    Curse(u16),
    Meteor,
    ChargeSelf,
    ShiftBasic,
    Salvage(u16),
    AncientPoison,
    Prey(u16),
    GoldFire(u16),
    Nest,
    LockGear,
    Glare,
}

impl Ability {
    /// Accept only the reviewed argument combinations in the frozen card set.
    pub(crate) fn parse(kind: &str, value: u16, n: u16) -> Option<Self> {
        let result = match (kind, value, n) {
            ("lightning_rod", 0, 0) => Self::LightningRod,
            ("block_recycle", 0, 0) => Self::BlockRecycle,
            ("lucky", 0, 0) => Self::Lucky,
            ("depart", 1, 0)
            | ("depart", 2, 0)
            | ("depart", 3, 0)
            | ("depart", 4, 0)
            | ("depart", 5, 0) => Self::Depart(value),
            ("search", 1, 37) | ("search", 1, 38) | ("search", 1, 39) | ("search", 1, 40) => {
                Self::Search(value, n)
            }
            ("shared_attack", 1, 0) | ("shared_attack", 2, 0) => Self::SharedAttack(value),
            ("suppress", 1, 0)
            | ("suppress", 2, 0)
            | ("suppress", 3, 0)
            | ("suppress", 4, 0)
            | ("suppress", 5, 0)
            | ("suppress", 6, 0) => Self::Suppress(value),
            ("revert", 0, 0) => Self::Revert,
            ("trainer_guard", 0, 0) => Self::TrainerGuard,
            ("arrival", 26, 0) | ("arrival", 27, 0) | ("arrival", 28, 0) | ("arrival", 29, 0) => {
                Self::Arrival(value)
            }
            ("dual", 1, 0) | ("dual", 2, 0) => Self::Dual(value),
            ("moon_shield", 0, 0) => Self::MoonShield,
            ("multi_tool", 0, 0) => Self::MultiTool,
            ("block_recovery", 0, 0) => Self::BlockRecovery,
            ("dust_field", 0, 0) => Self::DustField,
            ("stellar_veil", 0, 0) => Self::StellarVeil,
            ("turbo", 4, 0) => Self::Turbo(value),
            ("hero_only", 0, 0) => Self::HeroOnly,
            ("supporter_guard", 0, 0) => Self::SupporterGuard,
            ("janine_draw", 8, 0) => Self::JanineDraw(value),
            ("block_return", 0, 0) => Self::BlockReturn,
            ("rainbow", 0, 0) => Self::Rainbow,
            ("slime", 0, 0) => Self::Slime,
            ("tail", 0, 0) => Self::Tail,
            ("block_ace", 0, 0) => Self::BlockAce,
            ("anti_plasma", 0, 0) => Self::AntiPlasma,
            ("search", 3, 20)
            | ("search", 8, 21)
            | ("search", 3, 22)
            | ("search", 3, 23)
            | ("search", 2, 24)
            | ("search", 5, 25)
            | ("search", 3, 26)
            | ("search", 4, 27)
            | ("search", 2, 28)
            | ("search", 1, 29)
            | ("search", 3, 30)
            | ("search", 2, 31)
            | ("search", 1, 32)
            | ("search", 1, 34)
            | ("search", 1, 36) => Self::Search(value, n),
            ("arrival", 19, 0)
            | ("arrival", 20, 0)
            | ("arrival", 21, 0)
            | ("arrival", 22, 0)
            | ("arrival", 23, 0)
            | ("arrival", 24, 0)
            | ("arrival", 25, 0) => Self::Arrival(value),
            ("after_damage", 1, 0)
            | ("after_damage", 2, 0)
            | ("after_damage", 3, 0)
            | ("after_damage", 4, 0)
            | ("after_damage", 5, 0)
            | ("after_damage", 6, 0) => Self::AfterDamage(value),
            ("stadium_lock", 0, 0) => Self::StadiumLock,
            ("rocket_guard", 0, 0) => Self::RocketGuard,
            ("charged_guard", 0, 0) => Self::ChargedGuard,
            ("prize_hp", 50, 0) => Self::PrizeHp(value),
            ("boost", 20, 8) => Self::Boost(value, n),
            ("attach_hand", 1, 4) => Self::AttachHand(value, n),
            ("curse", 20, 0) => Self::Curse(value),
            ("meteor", 0, 0) => Self::Meteor,
            ("charge_self", 0, 0) => Self::ChargeSelf,
            ("shift_basic", 0, 0) => Self::ShiftBasic,
            ("salvage", 2, 0) => Self::Salvage(value),
            ("ancient_poison", 0, 0) => Self::AncientPoison,
            ("prey", 70, 0) => Self::Prey(value),
            ("gold_fire", 2, 0) => Self::GoldFire(value),
            ("nest", 0, 0) => Self::Nest,
            ("lock_gear", 0, 0) => Self::LockGear,
            ("glare", 0, 0) => Self::Glare,
            ("festival", 0, 0) => Self::Festival,
            ("search", 1, 10)
            | ("search", 1, 11)
            | ("search", 1, 12)
            | ("search", 1, 13)
            | ("search", 2, 14)
            | ("search", 3, 15)
            | ("search", 5, 16)
            | ("search", 3, 17)
            | ("search", 3, 18)
            | ("search", 3, 19) => Self::Search(value, n),
            ("bird", 3, 0) => Self::Bird(value),
            ("hp_special", 100, 0) => Self::HpSpecial(value),
            ("ward_special", 0, 0) => Self::WardSpecial,
            ("no_weakness", 0, 0) => Self::NoWeakness,
            ("piercing", 0, 0) => Self::Piercing,
            ("tool_counter", 50, 0) => Self::ToolCounter(value),
            ("destiny", 0, 1) | ("destiny", 0, 0) => Self::Destiny(n),
            ("prize_void", 0, 0) => Self::PrizeVoid,
            ("prize_partner", 1, 0) => Self::PrizePartner(value),
            ("prize_basic", 1, 0) => Self::PrizeBasic(value),
            ("hurt_draw", 10, 0) => Self::HurtDraw(value),
            ("hurt_boost", 120, 0) => Self::HurtBoost(value),
            ("first_draw", 6, 0) => Self::FirstDraw(value),
            ("foe_redraw", 3, 0) => Self::FoeRedraw(value),
            ("comeback", 3, 0) => Self::Comeback(value),
            ("rebuild", 2, 0) => Self::Rebuild(value),
            ("end_draw", 8, 0) => Self::EndDraw(value),
            ("dark_switch", 0, 0) => Self::DarkSwitch,
            ("damp", 0, 0) => Self::Damp,
            ("poison_field", 0, 0) => Self::PoisonField,
            ("bouquet", 30, 0) => Self::Bouquet(value),
            ("therapy", 0, 0) => Self::Therapy,
            ("fire_boost", 60, 0) => Self::FireBoost(value),
            ("move_wound", 10, 0) => Self::MoveWound(value),
            ("move_damage", 3, 0) => Self::MoveDamage(value),
            ("move_rocket", 0, 0) => Self::MoveRocket,
            ("pulse", 20, 0) => Self::Pulse(value),
            ("arrival", 0, 1)
            | ("arrival", 0, 2)
            | ("arrival", 0, 3)
            | ("arrival", 0, 4)
            | ("arrival", 0, 5)
            | ("arrival", 0, 6)
            | ("arrival", 0, 7)
            | ("arrival", 0, 8)
            | ("arrival", 0, 9)
            | ("arrival", 0, 10)
            | ("arrival", 0, 11)
            | ("arrival", 0, 12)
            | ("arrival", 0, 13)
            | ("arrival", 0, 14)
            | ("arrival", 0, 15)
            | ("arrival", 0, 16)
            | ("arrival", 0, 17)
            | ("arrival", 0, 18) => Self::Arrival(n),
            ("evolution_hit", 40, 0) => Self::EvolutionHit(value),
            ("self_bomb", 50, 0) | ("self_bomb", 130, 0) => Self::SelfBomb(value),
            ("burn_switch", 0, 0) => Self::BurnSwitch,
            ("hp_grass", 250, 0) => Self::HpGrass(value),
            ("hp_fighting", 40, 0) => Self::HpFighting(value),
            ("hp_metal", 100, 0) => Self::HpMetal(value),
            ("hp_dark", 100, 0) => Self::HpDark(value),
            ("hp_aura", 40, 0) => Self::HpAura(value),
            ("heal_block", 0, 0) | ("heal_block", 0, 1) => Self::HealBlock(n),
            ("sleep_heal", 0, 0) => Self::SleepHeal,
            ("sleep_twice", 0, 0) => Self::SleepTwice,
            ("dodge", 0, 2) => Self::Dodge(n),
            ("reduce_aura", 60, 3) => Self::ReduceAura(value, n),
            ("family_counter", 30, 0) => Self::FamilyCounter(value),
            ("fish_counter", 30, 0) => Self::FishCounter(value),
            ("metal_counter", 20, 0) => Self::MetalCounter(value),
            ("bird", 2, 0) | ("bird", 4, 0) => Self::Bird(value),
            ("burn_cost", 2, 0) => Self::BurnCost(value),
            ("draw_lightning", 6, 0) => Self::DrawLightning(value),
            ("pass_fire", 0, 0) => Self::PassFire,
            ("return_basic", 70, 0) => Self::ReturnBasic(value),
            ("peek_both", 0, 0) => Self::PeekBoth,
            ("draw_bottom", 5, 0) => Self::DrawBottom(value),
            ("instant_bench", 0, 0) | ("instant_bench", 0, 1) => Self::InstantBench(n),
            ("search", 1, 0)
            | ("search", 1, 1)
            | ("search", 2, 2)
            | ("search", 1, 3)
            | ("search", 2, 4)
            | ("search", 1, 5)
            | ("search", 1, 6)
            | ("search", 2, 7)
            | ("search", 1, 8)
            | ("search", 1, 9) => Self::Search(value, n),
            ("force", 0, 0) | ("force", 0, 1) | ("force", 0, 2) | ("force", 0, 3) => Self::Force(n),
            ("energy_choice", 0, 1) | ("energy_choice", 0, 0) => Self::EnergyChoice(n),
            ("weakness_aura", 4, 0) | ("weakness_aura", 3, 0) => Self::WeaknessAura(value),
            ("dragon_weakness", 0, 0) => Self::DragonWeakness,
            ("keep_poison", 0, 0) => Self::KeepPoison,
            ("prize_bonus", 1, 0) => Self::PrizeBonus(value),
            ("prize_guard", 1, 0) => Self::PrizeGuard(value),
            ("heal", 30, 0) | ("heal", 60, 1) => Self::Heal(value, n),
            ("heal_active", 20, 0) | ("heal_active", 20, 1) => Self::HealActive(value, n),
            ("heal_team", 20, 0) => Self::HealTeam(value),
            ("cure", 0, 0) => Self::Cure,
            ("draw", 1, 0) | ("draw", 1, 1) => Self::Draw(value, n),
            ("draw_to", 3, 0) => Self::DrawTo(value),
            ("draw_both", 1, 0) => Self::DrawBoth(value),
            ("switch", 0, 0) => Self::Switch,
            ("switch_self", 0, 0) => Self::SwitchSelf,
            ("switch_in", 0, 0) => Self::SwitchIn,
            ("hand_reveal", 0, 0) => Self::HandReveal,
            ("condition", 2, 0) | ("condition", 4, 0) => Self::Condition(value),
            ("attach_hand", 1, 3)
            | ("attach_hand", 2, 0)
            | ("attach_hand", 3, 0)
            | ("attach_hand", 4, 1)
            | ("attach_hand", 5, 2) => Self::AttachHand(value, n),
            ("attach_discard", 4, 0)
            | ("attach_discard", 5, 2)
            | ("attach_discard", 6, 1)
            | ("attach_discard", 6, 3) => Self::AttachDiscard(value, n),
            ("attach_heal", 90, 0) => Self::AttachHeal(value),
            ("draw_discard_energy", 6, 0) => Self::DrawDiscardEnergy(value),
            ("draw_discard", 2, 0) | ("draw_discard", 3, 0) => Self::DrawDiscard(value),
            ("guard_effects", 0, 0) => Self::GuardEffects,
            ("bench_guard", 0, 0) => Self::BenchGuard,
            ("bench_aura", 0, 0) | ("bench_aura", 0, 1) | ("bench_aura", 0, 2) => {
                Self::BenchAura(n)
            }
            ("reduce", 20, 0) | ("reduce", 30, 0) => Self::Reduce(value),
            ("reduce_energy", 30, 0) => Self::ReduceEnergy(value),
            ("reduce_full", 80, 0) => Self::ReduceFull(value),
            ("reduce_aura", 10, 0) | ("reduce_aura", 20, 1) | ("reduce_aura", 30, 2) => {
                Self::ReduceAura(value, n)
            }
            ("guard_ex", 0, 0) => Self::GuardEx,
            ("guard_basic_ex", 0, 0) => Self::GuardBasicEx,
            ("guard_ability", 0, 0) => Self::GuardSkilled,
            ("guard_tera", 0, 0) => Self::GuardTera,
            ("guard_equal", 0, 0) => Self::GuardEqual,
            ("guard_lightning", 0, 0) => Self::GuardLightning,
            ("guard_fire", 0, 0) => Self::GuardFire,
            ("guard_large", 200, 0) => Self::GuardLarge(value),
            ("sturdy", 0, 0) => Self::Sturdy,
            ("dodge", 0, 0) | ("dodge", 0, 1) => Self::Dodge(n),
            ("endure", 0, 0) => Self::Endure,
            ("status_guard", 4, 0) | ("status_guard", 8, 0) | ("status_guard", 31, 0) => {
                Self::StatusGuard(value)
            }
            ("retaliate", 30, 0) | ("retaliate", 60, 1) => Self::Retaliate(value, n),
            ("retaliate_status", 1, 0) | ("retaliate_status", 2, 0) => Self::RetaliateStatus(value),
            ("retreat_aura", 2, 0) => Self::RetreatAura(value),
            ("retreat_free", 0, 0)
            | ("retreat_free", 0, 1)
            | ("retreat_free", 5, 2)
            | ("retreat_free", 8, 2) => Self::RetreatFree(value, n),
            ("retreat_energy", 2, 0)
            | ("retreat_energy", 3, 0)
            | ("retreat_energy", 4, 0)
            | ("retreat_energy", 5, 0) => Self::RetreatEnergy(value),
            ("retreat_empty", 0, 0) => Self::RetreatEmpty,
            ("retreat_increase", 1, 0) | ("retreat_increase", 1, 1) => {
                Self::RetreatIncrease(value, n)
            }
            ("retreat_lock", 0, 0) => Self::RetreatLock,
            ("attack_first", 0, 0) => Self::AttackFirst,
            ("attack_restrict_ex", 0, 0) => Self::AttackRestrictEx,
            ("attack_require_team", 4, 0) => Self::AttackRequireTeam(value),
            ("attack_lock", 40, 0) => Self::AttackLock(value),
            ("item_lock", 0, 0) => Self::ItemLock,
            ("attack_cost", 1, 0) => Self::AttackCost(value),
            ("cost_bench", 0, 0) => Self::CostBench,
            ("cost_prizes", 0, 0) => Self::CostPrizes,
            ("cost_discard", 0, 0) => Self::CostDiscard,
            ("cost_three", 0, 0) => Self::CostThree,
            ("cost_partner", 0, 0) => Self::CostPartner,
            ("cost_equal", 0, 0) => Self::CostEqual,
            ("cost_tera", 0, 0) => Self::CostTera,
            ("evolve", 0, 0)
            | ("evolve", 0, 1)
            | ("evolve", 0, 2)
            | ("evolve", 0, 3)
            | ("evolve", 0, 4) => Self::Evolve(n),
            ("boost", 10, 4)
            | ("boost", 20, 0)
            | ("boost", 20, 3)
            | ("boost", 30, 1)
            | ("boost", 30, 2)
            | ("boost", 30, 5)
            | ("boost", 30, 6)
            | ("boost", 30, 7) => Self::Boost(value, n),
            ("boost_wounds", 120, 2) => Self::BoostWounds(value, n),
            ("boost_ability", 50, 0) => Self::BoostVsSkilled(value),
            ("debuff", 20, 0) => Self::Debuff(value),
            ("mill_on_evolve", 5, 0) => Self::MillOnEvolve(value),
            ("mill_end", 5, 0) => Self::MillEnd(value),
            ("burn_bonus", 30, 0) => Self::BurnBonus(value),
            ("poison_bonus", 50, 0) => Self::PoisonBonus(value),
            ("checkup_damage", 10, 0) | ("checkup_damage", 10, 2) | ("checkup_damage", 20, 1) => {
                Self::CheckupDamage(value, n)
            }
            ("checkup_heal", 20, 0) => Self::CheckupHeal(value),
            _ => return None,
        };
        Some(result)
    }
}
impl Ability {
    fn status_mask(self) -> u16 {
        match self {
            Self::StatusGuard(mask) => mask,
            Self::GuardFire => BURN,
            _ => 0,
        }
    }
    fn repeatable(self) -> bool {
        matches!(
            self,
            Self::AttachHand(_, 0 | 1)
                | Self::AttachDiscard(_, 2)
                | Self::PassFire
                | Self::MoveRocket
                | Self::MoveWound(_)
        )
    }
}

fn typed_energy(code: u16) -> Option<Element> {
    [
        Element::Grass,
        Element::Fire,
        Element::Water,
        Element::Lightning,
        Element::Psychic,
        Element::Fighting,
        Element::Darkness,
        Element::Metal,
    ]
    .get(usize::from(code.checked_sub(1)?))
    .copied()
}

impl<'p, R: SetupRandom> Duel<'p, R> {
    pub(super) fn field_cards(&self, seat: SeatId) -> impl Iterator<Item = EntityId> + '_ {
        self.members(seat, ZoneKind::Active)
            .iter()
            .chain(self.members(seat, ZoneKind::Bench))
            .copied()
    }
    fn printed_name(&self, card: EntityId) -> Result<&'p str, DuelError> {
        self.pool
            .name(self.definition(card)?)
            .ok_or(DuelError::InvalidWorld)
    }
    fn has_in_play(&self, seat: SeatId, name: &str) -> bool {
        self.field_cards(seat)
            .any(|id| self.printed_name(id).ok() == Some(name))
    }
    fn energy_in(&self, seat: SeatId, zone: ZoneKind, code: u16) -> Option<EntityId> {
        let wanted = typed_energy(code)?;
        self.members(seat, zone)
            .iter()
            .copied()
            .find(|&id| self.energy_element(id).ok() == Some(wanted))
    }
    fn has_attached(&self, seat: SeatId, id: EntityId, code: u16) -> bool {
        self.attached(seat, id).into_iter().any(|c| {
            self.provided_energy(seat, id, c)
                .is_ok_and(|e| typed_energy(code).is_some_and(|kind| e.provides(kind)))
        })
    }
    pub(super) fn inflict_status(&mut self, target: EntityId, flags: u16) -> Result<(), DuelError> {
        if self.tool_protects_status(target)?
            || (self.affecting_stadium(target) == Some(stadium::Stadium::Festival)
                && self.energy.iter().any(|edge| edge.host() == Some(target)))
        {
            return Ok(());
        }
        if self.is_fossil(target) {
            return Ok(());
        }
        let mask = self.pokemon(target)?.ability.status_mask() | self.energy_mask(target);
        self.combat.conditions[entity_index(target)].inflict(flags & !mask);
        Ok(())
    }
    pub(super) fn ability_options(
        &self,
        seat: SeatId,
        options: &mut Vec<Decision>,
    ) -> Result<(), DuelError> {
        use Ability::*;
        let active = self.active(seat)?;
        let other = opponent(seat);
        let opponent_active = self.active(other)?;
        let deck = self.members(seat, ZoneKind::Deck);
        let hand = self.members(seat, ZoneKind::Hand);
        let wounded =
            |id| self.damage[entity_index(id)] != 0 && self.heal_allowed(id).unwrap_or(false);
        for source in self.field_cards(seat) {
            let rule = self.pokemon(source)?.ability;
            if !rule.repeatable() && self.ability_turn[entity_index(source)] == self.turn.number {
                continue;
            }
            let mut add = |target| options.push(Decision::Ability { source, target });
            match rule {
                Heal(_, condition) if condition == 0 || source == active => {
                    for target in self.field_cards(seat).filter(|&id| wounded(id)) {
                        add(target);
                    }
                }
                HealActive(_, condition)
                    if wounded(active)
                        && (condition == 0 || self.pokemon(active)?.evolves_from.is_some()) =>
                {
                    add(active)
                }
                HealTeam(_) if self.field_cards(seat).any(wounded) => add(source),
                Cure if self.combat.conditions[entity_index(active)].flags != 0 => add(active),
                Draw(_, _) if !deck.is_empty() => add(source),
                DrawTo(n) if hand.len() < usize::from(n) && !deck.is_empty() => add(source),
                DrawBoth(_)
                    if !deck.is_empty() || !self.members(other, ZoneKind::Deck).is_empty() =>
                {
                    add(source)
                }
                DrawDiscard(_) if !deck.is_empty() => hand.iter().copied().for_each(add),
                DrawDiscardEnergy(n) if !deck.is_empty() && hand.len() <= usize::from(n) => {
                    for &id in hand {
                        if matches!(
                            self.card_rule(id)?,
                            CardRules::Energy(_) | CardRules::Special(_)
                        ) {
                            add(id)
                        }
                    }
                }
                HandReveal
                    if source == active && !self.members(other, ZoneKind::Hand).is_empty() =>
                {
                    add(source)
                }
                Switch | SwitchSelf | SwitchIn if rule != SwitchIn || source != active => {
                    for &id in self.members(seat, ZoneKind::Bench) {
                        if rule == Switch || active == source || id == source {
                            add(id)
                        }
                    }
                }
                Condition(flags)
                    if source == active
                        && self.pokemon(opponent_active)?.ability.status_mask() & flags == 0 =>
                {
                    add(opponent_active)
                }
                AttachHand(code, condition)
                    if self.energy_in(seat, ZoneKind::Hand, code).is_some() =>
                {
                    for target in self.field_cards(seat) {
                        if !self.hand_energy_allowed(target) {
                            continue;
                        }
                        match condition {
                            1 if !self.printed_name(target)?.starts_with("奇树的") => continue,
                            2 if target == active => continue,
                            4 if target != source => continue,
                            _ => add(target),
                        }
                    }
                }
                AttachDiscard(code, condition)
                    if self.energy_in(seat, ZoneKind::Discard, code).is_some() =>
                {
                    for target in self.field_cards(seat) {
                        let printed = self.pokemon(target)?;
                        match condition {
                            0 if target == active => continue,
                            2 if printed.element != Element::Psychic
                                || self.damage[entity_index(target)].saturating_add(20)
                                    >= self.max_hp(target)? =>
                            {
                                continue;
                            }
                            3 if target != source
                                || self.members(other, ZoneKind::Prize).len() > 4 =>
                            {
                                continue;
                            }
                            _ => add(target),
                        }
                    }
                }
                _ => {}
            }
        }
        self.extra_options(seat, options)
    }
    fn heal_team(&mut self, seat: SeatId, n: u16) -> Result<(), DuelError> {
        for card in self.field_cards(seat).collect::<Vec<_>>() {
            self.restore_hp(card, n)?;
        }
        Ok(())
    }
    pub(super) fn take_top(
        &mut self,
        seat: SeatId,
        n: usize,
        to: ZoneKind,
    ) -> Result<(), DuelError> {
        let cards = self
            .members(seat, ZoneKind::Deck)
            .iter()
            .take(n)
            .copied()
            .collect::<Vec<_>>();
        self.move_cards(seat, ZoneKind::Deck, to, &cards)
    }
    pub(super) fn attach_basic(
        &mut self,
        seat: SeatId,
        from: ZoneKind,
        card: EntityId,
        target: EntityId,
    ) -> Result<(), DuelError> {
        self.energy_element(card)?;
        self.attach_energy(seat, from, card, target)
    }
    pub(super) fn attach_energy(
        &mut self,
        seat: SeatId,
        from: ZoneKind,
        card: EntityId,
        target: EntityId,
    ) -> Result<(), DuelError> {
        if !matches!(
            self.card_rule(card)?,
            CardRules::Energy(_) | CardRules::Special(_)
        ) {
            return Err(DuelError::InvalidWorld);
        }
        let order = self.attached(seat, target).len();
        self.move_cards(seat, from, ZoneKind::Attached, &[card])?;
        self.energy[entity_index(card)] = EnergyEdge::new(target, order);
        if self.affecting_stadium(target) == Some(stadium::Stadium::Festival) {
            self.combat.conditions[entity_index(target)].flags = 0;
        }
        self.emit(DuelEvent::EnergyAttached {
            seat,
            energy: self.definition(card)?,
            target: self.definition(target)?,
        });
        if from == ZoneKind::Hand
            && let Ability::AttachHeal(n) = self.pokemon(self.active(seat)?)?.ability
        {
            self.restore_hp(target, n)?;
        }
        if from == ZoneKind::Hand
            && self.has_in_play(opponent(seat), "正电拍拍")
            && self.holder_of(opponent(seat), Ability::Pulse(20))
            && self.pokemon(target)?.ability != Ability::GuardAbilities
        {
            self.hit(target, 20)?;
        }
        if from == ZoneKind::Hand {
            if self.pokemon(target)?.ability == Ability::Meteor
                && self.members(seat, ZoneKind::Bench).contains(&target)
            {
                self.combat.conditions[entity_index(target)].arrival = true;
            }
            if self.pokemon(target)?.ability != Ability::GuardAbilities {
                let curses = self
                    .field_cards(opponent(seat))
                    .filter(|&id| {
                        self.pokemon(id)
                            .is_ok_and(|p| p.ability == Ability::Curse(20))
                    })
                    .count();
                if curses > 0 {
                    self.hit(target, 20 * curses as u16)?;
                }
            }
        }
        self.on_special_attachment(seat, from, card, target)
    }
    pub(super) fn activate_ability(
        &mut self,
        seat: SeatId,
        source: EntityId,
        target: EntityId,
    ) -> Result<(), DuelError> {
        use Ability::*;
        // The bound menu is authoritative. Recheck on resolution before paying any costs.
        let mut options = vec![];
        self.ability_options(seat, &mut options)?;
        if !options
            .iter()
            .any(|d| matches!(d,Decision::Ability{source:s,target:t} if (*s,*t)==(source,target)))
        {
            return Err(DuelError::InvalidChoice);
        }
        let printed = self.pokemon(source)?;
        let rule = printed.ability;
        let ability = printed.ability_name.ok_or(DuelError::InvalidChoice)?;
        let active = self.active(seat)?;
        self.ability_turn[entity_index(source)] = self.turn.number;
        self.emit(DuelEvent::AbilityUsed {
            seat,
            card: self.definition(source)?,
            ability,
        });
        let draw = |duel: &mut Self, n: usize| duel.take_top(seat, n, ZoneKind::Hand);
        match rule {
            Heal(n, _) | HealActive(n, _) => self.restore_hp(target, n)?,
            HealTeam(n) => self.heal_team(seat, n)?,
            Cure => self.combat.conditions[entity_index(target)].flags = 0,
            Draw(n, extra) => draw(
                self,
                usize::from(n + if source == active { extra } else { 0 }),
            )?,
            DrawBoth(n) => {
                draw(self, n.into())?;
                self.take_top(opponent(seat), n.into(), ZoneKind::Hand)?;
            }
            DrawTo(n) | DrawDiscardEnergy(n) => {
                if matches!(rule, DrawDiscardEnergy(_)) {
                    self.move_cards(seat, ZoneKind::Hand, ZoneKind::Discard, &[target])?;
                }
                draw(
                    self,
                    usize::from(n).saturating_sub(self.members(seat, ZoneKind::Hand).len()),
                )?;
            }
            DrawDiscard(n) => {
                self.move_cards(seat, ZoneKind::Hand, ZoneKind::Discard, &[target])?;
                draw(self, n.into())?;
            }
            HandReveal => {
                let cards = self.definitions(self.members(opponent(seat), ZoneKind::Hand))?;
                self.events.push(Notice {
                    event: DuelEvent::CardsRevealed { cards },
                    viewers: SeatMask::one(seat),
                });
            }
            Switch | SwitchSelf | SwitchIn => {
                self.move_cards(seat, ZoneKind::Active, ZoneKind::Bench, &[active])?;
                self.move_cards(seat, ZoneKind::Bench, ZoneKind::Active, &[target])?;
            }
            Condition(flags) => self.inflict_status(target, flags)?,
            AttachHand(code, _) | AttachDiscard(code, _) => {
                let from = if matches!(rule, AttachHand(..)) {
                    ZoneKind::Hand
                } else {
                    ZoneKind::Discard
                };
                let card = self
                    .energy_in(seat, from, code)
                    .ok_or(DuelError::InvalidChoice)?;
                self.attach_basic(seat, from, card, target)?;
                match rule {
                    AttachHand(_, 2) => draw(self, 2)?,
                    AttachHand(_, 4) => draw(self, 1)?,
                    AttachHand(_, 3) | AttachDiscard(_, 1) => self.restore_hp(target, 30)?,
                    AttachDiscard(_, 2) => self.hit(target, 20)?,
                    _ => {}
                }
            }
            _ => return self.resolve_extra(seat, source, target, rule),
        }
        Ok(())
    }
}
