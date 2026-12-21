//! Parameters of printed attacks. Text is matched offline, never during a duel.
mod effects;
pub(crate) use effects::Effect;
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum Technique {
    #[default]
    Hit,
    CounterPlay(crate::duel::CounterPlay),
    Modes(Effect),
    EnergyPlay(crate::duel::EnergyRule),
    EnergyPick(crate::duel::EnergyPlan),
    Pay(Effect, u16),
    SelectEffect(Effect, u16),
    SelectedDamage(Effect, u16),
    SearchEffect(Effect, u16, u16),
    OrderTop(tcg_core::SeatId, u16, u16),
    StackCards,
    PickGrow(Effect, u128, u16),
    Growing(Effect, u128, u16, tcg_core::EntityId),
    MoveMarks(tcg_core::EntityId, u16),
    Printed(Effect, u16),
    BothDiscard,
    Expire,
    DelayedCounters(u16),
    GuardEffects,
    Mirror,
    ConfuseTrap,
    MayClear,
    SwitchBoth,
    ReturnFoe(u16),
    MayReturn(u16),
    Revenge(u16),
    ExtraPrize(u16),
    BoostNext(u16),
    Burden(u16),
    TrashPsychic(u16),
    RemoveHeads(u16),
    VsStage(u16, u16),
    StatusCount(u16),
    RocketSupport(u16),
    Allocate(u16, bool),
    AllocateEnergy(Distribution),
    ChooseHost(Distribution, tcg_core::EntityId),
    ForceTails,
    Evolve,
    ShiftHeads,
    ShiftTarget(tcg_core::EntityId),
    Vulnerable(u16),
    CallSteven(u16),
    BlindReturn(u16),
    VsType(u16, u16),
    ChargeHeads(u16, u16),
    ClearStadium,
    StripTool,
    Shred,
    PoisonTrap,
    DisableBasic,
    FailFresh,
    ItemLock,
    Fog,
    RiskGuard,
    MinusRetreat(u16),
    HasTool(u16),
    EqualHand(u16),
    VsStatus(u16),
    HasSpecial(u16),
    AfterSupport(u16),
    Counter(u16),
    Toxic(u16),
    HealCure(u16),
    Place(u16),
    HealStationary(u16),
    DrawTo(u16),
    RemoveSpecial(u16),
    BlindDiscard(u16),
    SpreadAll(u16),
    CountTools(u16),
    CountHand(u16),
    Wings(u16),
    Taken(u16),
    TheirTaken(u16),
    TrashedEnergy(u16),
    SmallHand(u16, u16),
    BenchGroup(u16, u16),
    PlaceGroup(u16, u16),
    HasType(u16, u16),
    DiscardType(u16, u16),
    RecoverUpTo(u16, u16),
    Draw(u16),
    Mill(u16),
    Heal(u16),
    Drain,
    Recoil(u16),
    BonusHeads(u16),
    FailTails,
    Heads(u16, u16),
    UntilTails(u16),
    OwnDamage(u16),
    TheirDamage(u16),
    OwnBench(u16),
    TheirBench(u16),
    TheirEnergy(u16),
    OwnEnergy(u16),
    Wounded(u16),
    DamagedTarget(u16),
    IgnoreResistance,
    Pierce,
    Shield(u16),
    Protect,
    ProtectHeads,
    NoRetreat,
    Rest,
    LocksMove,
    Condition(u16, bool),
    DiscardAll,
    Discard(u16),
    Remove(u16, bool),
    Switch(bool),
    ForceSwitch,
    Gust,
    BenchHit(u16),
    Spread(u16),
    Call(u16),
    Peek,
    Disable,
    GuardHeads,
    GuardBasic,
    Cure,
    RestTails,
    GustHeads,
    LuckyDraw,
    GustHit(u16),
    VsEx(u16),
    VsEvolution(u16),
    VsBasic(u16),
    VsPoison(u16),
    Behind(u16),
    BenchWounded(u16),
    SelfMill(u16),
    Weaken(u16),
    HealOne(u16),
    HealBench(u16),
    HealTeam(u16),
    SleepHeal(u16),
    Recall(u16),
    DiscardHand(u16),
    FriendlySpread(u16),
    FriendlyHit(u16),
    MinusDamage(u16),
    PeekTrainers(u16),
    OwnField(u16),
    BothBench(u16),
    Retreat(u16),
    FieldEnergy(u16),
    FieldDamage(u16),
    Chorus(u16),
    SelfCondition(u16),
    Targets(u16, u16),
    Find(u16, u16),
    Recover(u16, u16),
    Charge(u16, u16),
    Recharge(u16, u16),
    EnergyType(u16, u16),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Distribution {
    pub from: crate::ZoneKind,
    pub energy: u16,
    pub left: u16,
    pub optional: bool,
    pub bench: bool,
    pub same: bool,
    pub host: Option<tcg_core::EntityId>,
    pub own: bool,
}
impl Distribution {
    fn parse(kind: &str, left: u16, energy: u16) -> Option<Self> {
        if !(1..=60).contains(&left) || energy > 8 {
            return None;
        }
        let (source, tail) = kind.strip_prefix("attach_")?.split_once('_')?;
        let from = match source {
            "deck" => crate::ZoneKind::Deck,
            "trash" => crate::ZoneKind::Discard,
            "hand" => crate::ZoneKind::Hand,
            _ => return None,
        };
        let optional = tail.starts_with("up_");
        let to = tail.strip_prefix("up_").unwrap_or(tail);
        let same = to.ends_with("_one");
        let group = to.strip_suffix("_one").unwrap_or(to);
        if !matches!(group, "field" | "bench" | "self") {
            return None;
        }
        Some(Self {
            from,
            energy,
            left,
            optional,
            bench: group == "bench",
            same,
            host: None,
            own: group == "self",
        })
    }
}
impl Technique {
    pub(crate) fn parse(kind: &str, value: u16, n: u16) -> Option<Self> {
        use Technique::*;
        Some(match kind {
            "hit" => Hit,
            "counter_rage" if value == 20 && matches!(n, 9 | 12) => {
                CounterPlay(crate::duel::CounterPlay::Rage(n))
            }
            "counter_oil" if value == 0 && n == 0 => CounterPlay(crate::duel::CounterPlay::Oil),
            "counter_gather" if value == 0 && n == 0 => {
                CounterPlay(crate::duel::CounterPlay::Gather)
            }
            "counter_scramble" if value == 0 && n == 0 => {
                CounterPlay(crate::duel::CounterPlay::Scramble)
            }
            key if key.starts_with("energy_") && value == 0 && n == 0 => {
                EnergyPlay(crate::duel::EnergyRule::parse(key)?)
            }
            k if n == 0 && k.starts_with("printed_") => Printed(Effect::parse(k, value)?, value),
            "both_discard" => BothDiscard,
            "expire" => Expire,
            "delayed_counters" => DelayedCounters(value),
            "guard_effects" => GuardEffects,
            "mirror" => Mirror,
            "confuse_trap" => ConfuseTrap,
            "may_clear" => MayClear,
            "switch_both" => SwitchBoth,
            "return_foe" => ReturnFoe(value),
            "may_return" => MayReturn(value),
            "revenge" => Revenge(value),
            "extra_prize" => ExtraPrize(value),
            "boost_next" => BoostNext(value),
            "burden" => Burden(value),
            "trash_psychic" => TrashPsychic(value),
            "remove_heads" => RemoveHeads(value),
            "vs_stage" => VsStage(value, n),
            "status_count" => StatusCount(value),
            "rocket_support" => RocketSupport(value),
            "allocate" if value > 0 && n <= 1 => Allocate(value, n != 0),
            "transfer" if value > 0 && n <= 1 => AllocateEnergy(Distribution {
                from: crate::ZoneKind::Attached,
                energy: 8,
                left: value,
                optional: false,
                bench: true,
                same: n == 1,
                host: None,
                own: false,
            }),
            name if name.starts_with("attach_") => {
                AllocateEnergy(Distribution::parse(name, value, n)?)
            }
            "draw" => Draw(value),
            "mill" => Mill(value),
            "heal" => Heal(value),
            "drain" => Drain,
            "recoil" => Recoil(value),
            "bonus_heads" => BonusHeads(value),
            "fail_tails" => FailTails,
            "heads" if (1..=50).contains(&n) => Heads(value, n),
            "until_tails" if value > 0 => UntilTails(value),
            "own_damage" => OwnDamage(value),
            "their_damage" => TheirDamage(value),
            "own_bench" => OwnBench(value),
            "their_bench" => TheirBench(value),
            "their_energy" => TheirEnergy(value),
            "own_energy" => OwnEnergy(value),
            "wounded" => Wounded(value),
            "damaged_target" => DamagedTarget(value),
            "ignore_resistance" => IgnoreResistance,
            "pierce" => Pierce,
            "shield" => Shield(value),
            "protect" => Protect,
            "protect_heads" => ProtectHeads,
            "no_retreat" => NoRetreat,
            "rest" => Rest,
            "locks_move" => LocksMove,
            "condition" if value > 0 && value <= 31 && (value & 28).count_ones() <= 1 => {
                Condition(value, n == 1)
            }
            "discard_all" => DiscardAll,
            "discard" => Discard(value),
            "remove" => Remove(value, n == 1),
            "switch" => Switch(n == 1),
            "force_switch" => ForceSwitch,
            "gust" => Gust,
            "bench_hit" => BenchHit(value),
            "spread" => Spread(value),
            "call" => Call(value),
            "peek" => Peek,
            "disable" => Disable,
            "guard_heads" => GuardHeads,
            "guard_basic" => GuardBasic,
            "cure" => Cure,
            "rest_tails" => RestTails,
            "gust_heads" => GustHeads,
            "lucky_draw" => LuckyDraw,
            "gust_hit" => GustHit(value),
            "vs_ex" => VsEx(value),
            "vs_evolution" => VsEvolution(value),
            "vs_basic" => VsBasic(value),
            "vs_poison" => VsPoison(value),
            "behind" => Behind(value),
            "bench_wounded" => BenchWounded(value),
            "self_mill" => SelfMill(value),
            "weaken" => Weaken(value),
            "heal_one" => HealOne(value),
            "heal_bench" => HealBench(value),
            "heal_team" => HealTeam(value),
            "sleep_heal" => SleepHeal(value),
            "recall" => Recall(value),
            "discard_hand" => DiscardHand(value),
            "friendly_spread" => FriendlySpread(value),
            "friendly_hit" => FriendlyHit(value),
            "minus_damage" => MinusDamage(value),
            "peek_trainers" => PeekTrainers(value),
            "own_field" => OwnField(value),
            "both_bench" => BothBench(value),
            "retreat" => Retreat(value),
            "field_energy" => FieldEnergy(value),
            "field_damage" => FieldDamage(value),
            "chorus" => Chorus(value),
            "self_condition" => SelfCondition(value),
            "targets" => Targets(value, n),
            "find" => Find(value, n),
            "recover" => Recover(value, n),
            "charge" => Charge(value, n),
            "recharge" => Recharge(value, n),
            "energy_type" => EnergyType(value, n),
            "clear_stadium" => ClearStadium,
            "strip_tool" => StripTool,
            "shred" => Shred,
            "poison_trap" => PoisonTrap,
            "disable_basic" => DisableBasic,
            "fail_fresh" => FailFresh,
            "item_lock" => ItemLock,
            "fog" => Fog,
            "risk_guard" => RiskGuard,
            "minus_retreat" => MinusRetreat(value),
            "has_tool" => HasTool(value),
            "equal_hand" => EqualHand(value),
            "vs_status" => VsStatus(value),
            "has_special" => HasSpecial(value),
            "after_support" => AfterSupport(value),
            "counter" => Counter(value),
            "toxic" => Toxic(value),
            "heal_cure" => HealCure(value),
            "place" => Place(value),
            "heal_stationary" => HealStationary(value),
            "draw_to" => DrawTo(value),
            "remove_special" => RemoveSpecial(value),
            "blind_discard" => BlindDiscard(value),
            "spread_all" => SpreadAll(value),
            "count_tools" => CountTools(value),
            "count_hand" => CountHand(value),
            "wings" => Wings(value),
            "taken" => Taken(value),
            "their_taken" => TheirTaken(value),
            "trashed_energy" => TrashedEnergy(value),
            "small_hand" => SmallHand(value, n),
            "bench_group" => BenchGroup(value, n),
            "place_group" => PlaceGroup(value, n),
            "has_type" => HasType(value, n),
            "discard_type" => DiscardType(value, n),
            "recover_up_to" => RecoverUpTo(value, n),
            "force_tails" => ForceTails,
            "evolve" => Evolve,
            "shift_heads" => ShiftHeads,
            "vulnerable" => Vulnerable(value),
            "call_steven" => CallSteven(value),
            "blind_return" => BlindReturn(value),
            "vs_type" => VsType(value, n),
            "charge_heads" => ChargeHeads(value, n),
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Condition {
    pub festival_attack: u16,
    pub festival_pending: bool,
    pub arrival: bool,
    pub reaction: u16,
    pub lucky: bool,
    pub lightning: u128,
    pub charging: bool,
    pub looked: bool,
    pub end_prompt: u16,
    pub flags: u16,
    pub no_evolution: u16,
    pub no_energy: u16,
    pub short_turn: u16,
    pub deep_sleep: bool,
    pub bounty: Option<(u16, u16)>,
    pub shift_weakness: Option<(u16, crate::printed::Element)>,
    pub no_weakness: u16,
    pub future_guard: u16,
    pub ancient_guard: u16,
    pub doom: u16,
    pub defense: Option<(u16, Effect, u16)>,
    pub fang: u16,
    pub retreat_plus: u16,
    pub attack_plus: Option<(u16, u16)>,
    pub confusion_hit: u16,
    pub expire: u16,
    pub delayed: Option<(u16, u16)>,
    pub boost: Option<(u16, u16)>,
    pub effects: u16,
    pub burden: Option<(u16, u16)>,
    pub mirror: u16,
    pub counter: Option<(u16, u16)>,
    pub fog: u16,
    pub double_fog: u16,
    pub repeat: Option<(u16, u16, u16)>,
    pub lasting_lock: Option<u16>,
    pub vulnerable: Option<(u16, u16)>,
    pub poison_counters: u16,
    pub block_retreat: u16,
    pub block_attack: u16,
    pub block_move: Option<(u16, u16)>,
    pub reduction: Option<(u16, u16)>,
    pub protected: u16,
    pub weakened: Option<(u16, u16)>,
    pub guard_basic: u16,
}
pub(crate) const POISON: u16 = 1;
pub(crate) const BURN: u16 = 2;
pub(crate) const SLEEP: u16 = 4;
pub(crate) const PARALYSIS: u16 = 8;
pub(crate) const CONFUSION: u16 = 16;

impl Condition {
    pub fn inflict(&mut self, flags: u16) {
        if flags & (SLEEP | PARALYSIS | CONFUSION) != 0 {
            self.deep_sleep = false;
            self.confusion_hit = 0;
            self.flags &= POISON | BURN;
        }
        if flags & POISON != 0 {
            self.poison_counters = 0;
        }
        self.flags |= flags;
    }
    pub fn labels(self, turn: u16) -> Vec<&'static str> {
        let mut result = Vec::new();
        for (flag, name) in [
            (POISON, "中毒"),
            (BURN, "灼伤"),
            (SLEEP, "睡眠"),
            (PARALYSIS, "麻痹"),
            (CONFUSION, "混乱"),
        ] {
            if self.flags & flag != 0 {
                result.push(name)
            }
        }
        if self.vulnerable.is_some_and(|(end, _)| end >= turn) {
            result.push("受到伤害增加")
        }
        if self.fog >= turn || self.double_fog >= turn {
            result.push("招式需掷币")
        }
        if self.counter.is_some_and(|(end, _)| end >= turn) {
            result.push("反击")
        }
        if self.block_retreat >= turn {
            result.push("不可撤退")
        }
        if self.block_attack >= turn {
            result.push("不能攻击")
        }
        if self.guard_basic >= turn {
            result.push("防御基础招式")
        }
        if self.weakened.is_some_and(|(end, _)| end >= turn) {
            result.push("攻击降低")
        }
        if self.boost.is_some_and(|(end, _)| end >= turn) {
            result.push("攻击提升")
        }
        if self.effects >= turn {
            result.push("效果防护")
        }
        if self.burden.is_some_and(|(end, _)| end >= turn) {
            result.push("费用增加")
        }
        if self.mirror >= turn {
            result.push("反击")
        }
        if self.expire >= turn {
            result.push("回合结束弃置")
        }
        if self.delayed.is_some_and(|(end, _)| end >= turn) {
            result.push("延迟伤害指示物")
        }
        if self.protected >= turn {
            result.push("招式防护")
        }
        if self.reduction.is_some_and(|(end, _)| end >= turn) {
            result.push("减伤")
        }
        if self.lasting_lock.is_some() || self.block_move.is_some_and(|(end, _)| end >= turn) {
            result.push("招式限制")
        }
        result
    }
    pub fn can_attack(self, turn: u16, attack: u16) -> bool {
        self.flags & (SLEEP | PARALYSIS) == 0
            && self.block_attack != turn
            && self.block_move != Some((turn, attack))
            && self.lasting_lock != Some(attack)
    }
    pub fn can_retreat(self, turn: u16) -> bool {
        self.flags & (SLEEP | PARALYSIS) == 0 && self.block_retreat != turn
    }
}
