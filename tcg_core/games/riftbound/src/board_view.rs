//! Trusted live view for evaluating compiled Riftbound expressions.

mod combat;
mod entry;
#[cfg(test)]
mod tests;

use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, BTreeSet},
    fmt,
    sync::Arc,
};

use tcg_core::{
    CardDefId, EntityId, EntityRef, KeywordBitset, SeatId, WorldState, ZoneId,
    derived::{
        BaseProperties, DerivedCache, DerivedEntity, DerivedError, LayerOrder, LayerRule,
        OP_CONTROL, OP_COPY, OP_KEYWORDS, OP_RESTRICTIONS, OP_STATS, OP_TYPES, STAT_CAPACITY,
    },
    play::{ResourceId, ResourcePools},
};
use tcg_ir::{
    card_payload::CardPayload,
    eval::ExprHost,
    static_spec::{StaticSpecRef, StaticTargetZone, read_static_spec},
    vm::{Orientation, VmError, VmModifier},
};
use tcg_pack::{
    ArchivedGamePack, ArchivedSlotKind, ArchivedSlotStatus,
    game_pack::{ArchivedBaseStatValue, ArchivedCardDef},
};

use crate::{
    history::TurnHistory,
    resources::{BoxCost, PowerRequirement},
    setup::READY,
    spells::SpellState,
    symbols::{CardRuleTable, ResolvedSymbols, SmallIdSet, SymbolLookup, zone_kind_mask},
    turn::EXHAUSTED,
};

trait BaseReader: FnMut(CardDefId) -> BaseProperties + Send + Sync {
    fn clone_reader(&self) -> Box<dyn BaseReader>;
}

impl<F> BaseReader for F
where
    F: FnMut(CardDefId) -> BaseProperties + Clone + Send + Sync + 'static,
{
    fn clone_reader(&self) -> Box<dyn BaseReader> {
        Box::new(self.clone())
    }
}

impl Clone for Box<dyn BaseReader> {
    fn clone(&self) -> Self {
        (**self).clone_reader()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BoardError {
    InvalidSymbol(&'static str, u32),
    InvalidStat(CardDefId, u32),
    InvalidPrintedList(CardDefId, &'static str),
    InvalidRestriction(CardDefId, u32),
    Derived(DerivedError),
}

impl fmt::Display for BoardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSymbol(namespace, id) => write!(f, "invalid {namespace} symbol {id}"),
            Self::InvalidStat(card, stat) => {
                write!(f, "invalid printed stat {stat} on card {}", card.0)
            }
            Self::InvalidPrintedList(card, name) => {
                write!(f, "invalid printed {name} list on card {}", card.0)
            }
            Self::InvalidRestriction(card, slot) => {
                write!(f, "invalid static declaration {slot} on card {}", card.0)
            }
            Self::Derived(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for BoardError {}

impl From<DerivedError> for BoardError {
    fn from(error: DerivedError) -> Self {
        Self::Derived(error)
    }
}

#[derive(Default)]
struct Printed<'p> {
    base: BaseProperties,
    stats: u16,
    traits: u128,
    token: bool,
    keywords: KeywordBitset,
    domains: Vec<&'p str>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct TextCopy {
    pub gear: EntityRef,
    pub host: EntityRef,
    pub definition: CardDefId,
    pub instance: u16,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct SiteControllers {
    inline: [Option<(EntityRef, Option<SeatId>)>; 4],
    overflow: Vec<(EntityRef, Option<SeatId>)>,
}

impl SiteControllers {
    #[inline]
    fn get(&self, entity: &EntityRef) -> Option<&Option<SeatId>> {
        for entry in &self.inline {
            let Some((site, controller)) = entry else {
                return None;
            };
            if site == entity {
                return Some(controller);
            }
        }
        for (site, controller) in &self.overflow {
            if site == entity {
                return Some(controller);
            }
        }
        None
    }

    #[inline]
    fn keys(&self) -> impl Iterator<Item = &EntityRef> + '_ {
        self.inline
            .iter()
            .take_while(|entry| entry.is_some())
            .map(|entry| &entry.as_ref().expect("present").0)
            .chain(self.overflow.iter().map(|(site, _)| site))
    }

    fn insert(&mut self, entity: EntityRef, controller: Option<SeatId>) {
        for entry in &mut self.inline {
            if let Some((site, value)) = entry {
                if *site == entity {
                    *value = controller;
                    return;
                }
            } else {
                *entry = Some((entity, controller));
                self.sort_inline();
                return;
            }
        }
        for (site, value) in &mut self.overflow {
            if *site == entity {
                *value = controller;
                return;
            }
        }
        self.overflow.push((entity, controller));
        self.sort_all();
    }

    fn retain(&mut self, mut keep: impl FnMut(&EntityRef) -> bool) {
        let mut kept = Vec::new();
        for entry in self.inline.iter_mut() {
            if let Some((site, controller)) = entry.take()
                && keep(&site)
            {
                kept.push((site, controller));
            }
        }
        for (site, controller) in self.overflow.drain(..) {
            if keep(&site) {
                kept.push((site, controller));
            }
        }
        for (site, controller) in kept {
            let mut placed = false;
            for slot in &mut self.inline {
                if slot.is_none() {
                    *slot = Some((site, controller));
                    placed = true;
                    break;
                }
            }
            if !placed {
                self.overflow.push((site, controller));
            }
        }
    }

    fn sort_inline(&mut self) {
        let len = self.inline.iter().take_while(|e| e.is_some()).count();
        self.inline[..len].sort_unstable_by_key(|e| e.expect("present").0);
    }

    fn sort_all(&mut self) {
        let mut all = Vec::with_capacity(4 + self.overflow.len());
        for entry in self.inline.iter_mut() {
            if let Some(pair) = entry.take() {
                all.push(pair);
            }
        }
        all.append(&mut self.overflow);
        all.sort_unstable_by_key(|&(site, _)| site);
        for (i, pair) in all.into_iter().enumerate() {
            if i < 4 {
                self.inline[i] = Some(pair);
            } else {
                self.overflow.push(pair);
            }
        }
    }
}

/// Mutable rule facts owned by the host. All keys bind exact incarnations, so
/// moving through an identity boundary cannot grant an old object's counters
/// or attachments to a later incarnation.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct BoardFacts {
    pub(crate) play_permissions: BTreeSet<(SeatId, EntityRef)>,
    pub(crate) named_plays: BTreeMap<EntityRef, (CardDefId, u32)>,
    pub(crate) named_tags: BTreeMap<EntityRef, String>,
    pub(crate) max_spell_energy: [u32; 2],
    pub(crate) spell_locks: [bool; 2],
    pub(crate) unit_locks: [bool; 2],
    pub(crate) selected_gear_discounts: Vec<EntityRef>,
    pub(crate) used_gear_discounts: BTreeSet<EntityRef>,
    pub(crate) gear_locks: [bool; 2],
    pub(crate) fury_spell_targets: BTreeMap<u32, (SeatId, Vec<EntityRef>)>,
    counters: BTreeMap<(EntityRef, u32), i32>,
    associated: BTreeMap<(EntityRef, u32), ZoneId>,
    site_controllers: SiteControllers,
    // Attachments follow their host in the order the relations were created.
    related: Vec<(u32, EntityRef, EntityRef)>,
    // The old endpoint remains addressable only by the death event or
    // consumed-source instruction that carries its exact incarnation.
    departed_links: Vec<(u32, EntityRef, EntityRef)>,
    pub(crate) text_copies: Vec<TextCopy>,
    runtime_stats: BTreeSet<(EntityRef, u32)>,
    traits: BTreeMap<(EntityRef, u32), bool>,
    keyword_grants: Vec<ActiveKeywordGrant>,
    pub(crate) granted_activations: BTreeSet<(EntityRef, u16)>,
    pub(crate) activated_gear: [bool; 2],
    pub(crate) assault_from_shield: BTreeMap<EntityRef, u32>,
    temporary_target_protection: BTreeSet<EntityRef>,
    copied_tokens: BTreeSet<EntityRef>,
    combat_site: Option<(ZoneId, SeatId)>,
    pub(crate) showdown_site: Option<ZoneId>,
    combat_might_bonuses: BTreeMap<EntityRef, i32>,
    attacking_excess: u32,
    pub(crate) beginning_player: Option<SeatId>,
    pub(crate) attached_this_turn: BTreeSet<EntityRef>,
    pub(crate) sacrifice_recalls_this_turn: BTreeSet<EntityRef>,
    pub(crate) unit_events_this_turn: BTreeSet<(EntityRef, u32)>,
    pub(crate) enter_ready_this_turn: [bool; 2],
    pub(crate) next_unit_ready: [bool; 2],
    pub(crate) next_unit_discounts: [Vec<(EntityRef, u32, u32)>; 2],
    pub(crate) unit_cost_increase: [u32; 2],
    pub(crate) chosen_champions: [Option<u32>; 2],
    pub(crate) site_events_this_turn: BTreeSet<(SeatId, ZoneId, u32)>,
    pub(crate) buff_layers: BTreeMap<EntityRef, Vec<u64>>,
    pub(crate) buff_bonus: [u32; 2],
    pub(crate) free_hiding: [bool; 2],
    pub(crate) spell_exhaustion: Option<(EntityRef, Vec<EntityRef>)>,
    pub(crate) target_discount: Option<(EntityRef, u16)>,
    pub(crate) buff_election: Option<crate::spells::buff_payment::BuffElection>,
    next_card_discounts: [(u32, u32); 2],
    pub(crate) next_spell_repeats: [u16; 2],
    pub(crate) next_unit_any_site: [bool; 2],
    pub(crate) next_unit_accelerate: [bool; 2],
    pub(crate) next_spell_damage: [u32; 2],
    pub(crate) spell_damage: BTreeMap<EntityRef, u32>,
    pub(crate) spell_damage_counts: BTreeMap<tcg_core::EntityId, u32>,
    pub(crate) gear_waivers: [Vec<u32>; 2],
    pub(crate) spell_waivers: [Vec<u32>; 2],
    pub(crate) used_token_duplicators: BTreeSet<EntityRef>,
    pub(crate) repeat_election: Option<RepeatElection>,
    pub(crate) instructed_spell: Option<crate::spells::InstructedSpellPermission>,
    pub(crate) temporary_flow: BTreeSet<(SeatId, EntityRef)>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct RepeatElection {
    pub source: EntityRef,
    pub offered: u16,
    pub paid: u16,
    pub fixed: Option<RepeatFee>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct RepeatFee {
    pub count: u16,
    pub energy: u32,
    pub domain: crate::resources::RuneDomain,
    pub power: u32,
}

impl RepeatFee {
    pub(crate) fn price(self) -> BoxCost {
        BoxCost {
            energy: self.energy,
            power: PowerRequirement::OneOf {
                amount: self.power,
                domains: crate::resources::DomainList::single(self.domain),
            },
        }
    }

    pub(crate) fn combine(self, prior: Option<Self>) -> Option<Self> {
        let Some(prior) = prior else {
            return Some(self);
        };
        if self.domain != prior.domain {
            return None;
        }
        Some(Self {
            count: self.count.checked_add(prior.count)?,
            energy: self.energy.checked_add(prior.energy)?,
            power: self.power.checked_add(prior.power)?,
            ..self
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum KeywordExpiry {
    Never,
    Turn(u64),
    CombatEnd,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ActiveKeywordGrant {
    pub target: EntityRef,
    pub keyword: u32,
    pub amount: u32,
    pub expires: KeywordExpiry,
    pub zone_kinds: Vec<u32>,
    pub card_type: u32,
}

impl BoardFacts {
    pub(crate) fn with_chosen_champions(chosen_champions: [Option<u32>; 2]) -> Self {
        Self {
            chosen_champions,
            ..Self::default()
        }
    }

    pub(crate) fn has_related(&self) -> bool {
        !self.related.is_empty()
    }

    #[inline]
    pub(crate) fn has_combat_might_bonuses(&self) -> bool {
        !self.combat_might_bonuses.is_empty()
    }

    pub(crate) fn has_deployment_cost_modifiers(&self, actor: SeatId) -> bool {
        let idx = usize::from(actor.index());
        self.next_card_discounts[idx] != (0, 0)
            || !self.next_unit_discounts[idx].is_empty()
            || self.unit_cost_increase[idx] != 0
            || !self.selected_gear_discounts.is_empty()
    }

    pub(crate) fn grants_ready_entry(&self, actor: SeatId) -> bool {
        let index = usize::from(actor.index());
        self.enter_ready_this_turn[index] || self.next_unit_ready[index]
    }

    #[cfg(test)]
    pub(crate) fn stored_counters(&self) -> impl Iterator<Item = (EntityRef, u32, i32)> + '_ {
        self.counters
            .iter()
            .map(|(&(entity, counter), &amount)| (entity, counter, amount))
    }

    pub(crate) fn next_card_discount(&self, seat: SeatId) -> (u32, u32) {
        self.next_card_discounts[usize::from(seat.index())]
    }

    pub(crate) fn grant_next_card_discount(&mut self, seat: SeatId, energy: u32, power: u32) {
        let price = &mut self.next_card_discounts[usize::from(seat.index())];
        price.0 = price.0.saturating_add(energy);
        price.1 = price.1.saturating_add(power);
    }

    pub(crate) fn consume_next_card_discount(&mut self, seat: SeatId) {
        self.next_card_discounts[usize::from(seat.index())] = (0, 0);
    }

    pub(crate) fn discount_unit(&self, actor: SeatId, price: &mut BoxCost) {
        for &(_, energy, power) in &self.next_unit_discounts[usize::from(actor.index())] {
            price.energy = price.energy.saturating_sub(energy);
            price.power.reduce(power);
        }
    }

    pub(crate) fn expire_next_card_discounts(&mut self) {
        self.next_unit_discounts = Default::default();
        self.unit_cost_increase = [0; 2];
        self.next_card_discounts = [(0, 0); 2];
    }

    pub(crate) fn adjust_next_card_box(&self, seat: SeatId, cost: &mut BoxCost) {
        let (energy, power) = self.next_card_discounts[usize::from(seat.index())];
        cost.energy = cost.energy.saturating_sub(energy);
        if power != 0
            && let PowerRequirement::OneOf { amount, .. } = &mut cost.power
        {
            *amount = amount.saturating_sub(power);
            if *amount == 0 {
                cost.power = PowerRequirement::None;
            }
        } else if power != 0
            && let PowerRequirement::Adjusted { .. } = &cost.power
        {
            cost.power.reduce(power);
        }
    }

    pub(crate) fn grant_keywords(&mut self, grants: impl IntoIterator<Item = ActiveKeywordGrant>) {
        self.keyword_grants.extend(grants);
    }

    pub(crate) fn expire_keywords(&mut self, turn: u64) {
        self.keyword_grants
            .retain(|grant| !matches!(grant.expires, KeywordExpiry::Turn(end) if turn >= end));
        self.granted_activations.clear();
        self.activated_gear = [false; 2];
        self.assault_from_shield.clear();
    }

    pub(crate) fn protect_from_opponent_targeting(&mut self, target: EntityRef) {
        self.temporary_target_protection.insert(target);
    }

    pub(crate) fn expire_target_protection(&mut self) {
        self.temporary_target_protection.clear();
    }

    pub(crate) fn mark_copied_token(&mut self, token: EntityRef) {
        self.copied_tokens.insert(token);
    }

    pub(crate) fn is_copied_token(&self, token: EntityRef) -> bool {
        self.copied_tokens.contains(&token)
    }

    pub(crate) fn set_combat_site(&mut self, site: Option<(ZoneId, SeatId)>) {
        if self.combat_site != site {
            self.combat_might_bonuses.clear();
            self.keyword_grants
                .retain(|grant| grant.expires != KeywordExpiry::CombatEnd);
        }
        self.combat_site = site;
    }

    pub(crate) fn is_attacking(&self, actor: SeatId, site: ZoneId) -> bool {
        self.combat_site == Some((site, actor))
    }

    pub(crate) fn grant_combat_might(&mut self, target: EntityRef, amount: i32) {
        let bonus = self.combat_might_bonuses.entry(target).or_default();
        *bonus = bonus.saturating_add(amount);
    }

    pub(crate) fn set_attacking_excess(&mut self, amount: u32) {
        self.attacking_excess = amount;
    }

    pub fn set_counter(&mut self, entity: EntityRef, counter: u32, value: i32) {
        if value == 0 {
            self.counters.remove(&(entity, counter));
        } else {
            self.counters.insert((entity, counter), value);
        }
    }

    pub(crate) fn clear_counter(&mut self, counter: u32) {
        self.counters.retain(|&(_, key), _| key != counter);
    }

    pub fn set_associated_zone(&mut self, entity: EntityRef, relation: u32, zone: Option<ZoneId>) {
        if let Some(zone) = zone {
            self.associated.insert((entity, relation), zone);
        } else {
            self.associated.remove(&(entity, relation));
        }
    }

    pub(crate) fn set_site_controller(&mut self, site: EntityRef, controller: Option<SeatId>) {
        self.site_controllers.insert(site, controller);
    }

    pub fn set_relation(
        &mut self,
        relation: u32,
        source: EntityRef,
        target: EntityRef,
        present: bool,
    ) {
        let entry = (relation, source, target);
        if present {
            self.departed_links
                .retain(|&(kind, from, _)| kind != relation || from != source);
        }
        if !present {
            self.related.retain(|&existing| existing != entry);
        } else if !self.related.contains(&entry) {
            self.related.push(entry);
        }
    }

    pub(crate) fn relation_target(&self, relation: u32, source: EntityRef) -> Option<EntityRef> {
        self.related
            .iter()
            .find(|&&(kind, from, _)| kind == relation && from == source)
            .map(|&(_, _, to)| to)
    }

    pub(crate) fn related_sources(
        &self,
        relation: u32,
        target: EntityRef,
    ) -> impl Iterator<Item = EntityRef> + '_ {
        self.related
            .iter()
            .filter_map(move |&(kind, from, to)| (kind == relation && to == target).then_some(from))
    }

    /// Declare that a stat whose value is provided by the runtime layers exists
    /// on an object even when its effective value is zero.
    pub fn set_runtime_stat(&mut self, entity: EntityRef, stat: u32, present: bool) {
        if present {
            self.runtime_stats.insert((entity, stat));
        } else {
            self.runtime_stats.remove(&(entity, stat));
        }
    }

    /// Represent an explicitly granted or removed trait after other rules apply.
    /// Passing None restores the printed or copied trait membership.
    pub fn set_trait(&mut self, entity: EntityRef, trait_id: u32, value: Option<bool>) {
        if let Some(value) = value {
            self.traits.insert((entity, trait_id), value);
        } else {
            self.traits.remove(&(entity, trait_id));
        }
    }

    #[inline]
    pub(crate) fn has_keyword_grants(&self) -> bool {
        !self.keyword_grants.is_empty()
    }

    pub fn retain_live(&mut self, world: &WorldState) {
        let live = |entity| world.resolve_entity(entity).is_some();
        self.counters.retain(|&(entity, _), _| live(entity));
        self.named_plays.retain(|&entity, _| live(entity));
        self.named_tags.retain(|&entity, _| live(entity));
        self.associated
            .retain(|&(entity, _), &mut zone| live(entity) && world.zone(zone).is_some());
        self.site_controllers.retain(|&site| live(site));
        self.departed_links.retain(|&(_, from, _)| live(from));
        self.text_copies.retain(|copy| live(copy.gear));
        self.related.retain(|&link @ (_, from, to)| {
            if !live(to) {
                self.departed_links.push(link);
            }
            live(from) && live(to)
        });
        self.runtime_stats.retain(|&(entity, _)| live(entity));
        self.traits.retain(|&(entity, _), _| live(entity));
        self.keyword_grants.retain(|grant| live(grant.target));
        self.temporary_target_protection
            .retain(|&target| live(target));
        self.copied_tokens.retain(|&token| live(token));
        self.attached_this_turn.retain(|&gear| live(gear));
        self.granted_activations.retain(|&(unit, _)| live(unit));
        self.buff_layers.retain(|&unit, _| live(unit));
    }
}

pub(crate) const RULE_SELF_TRAITS: u64 = 1 << 0;
pub(crate) const RULE_TARGET_RESTRICTIONS: u64 = 1 << 1;
pub(crate) const RULE_MOVEMENT_CHARGES: u64 = 1 << 2;
pub(crate) const RULE_SELF_STATS: u64 = 1 << 3;
pub(crate) const RULE_UNIT_STATS: u64 = 1 << 4;
pub(crate) const RULE_UNIT_KEYWORDS: u64 = 1 << 5;
pub(crate) const RULE_ENTRY_RULES: u64 = 1 << 6;
pub(crate) const RULE_ENTRY_CHOICES: u64 = 1 << 7;
pub(crate) const RULE_RESOURCE_RULES: u64 = 1 << 8;
pub(crate) const RULE_SCORING_RULES: u64 = 1 << 9;
pub(crate) const RULE_DESTINATION_RULES: u64 = 1 << 10;
pub(crate) const RULE_OPTIONAL_PLAY_COSTS: u64 = 1 << 11;
pub(crate) const RULE_UNIT_COST_RULES: u64 = 1 << 12;
pub(crate) const RULE_SHOWDOWN_COST_RULES: u64 = 1 << 13;
pub(crate) const RULE_SELF_KEYWORDS: u64 = 1 << 14;
pub(crate) const RULE_LOCAL_KEYWORDS: u64 = 1 << 15;
pub(crate) const RULE_SITE_KEYWORDS: u64 = 1 << 16;
pub(crate) const RULE_LEGEND_KEYWORDS: u64 = 1 << 17;
pub(crate) const RULE_PLAY_KEYWORDS: u64 = 1 << 18;
pub(crate) const RULE_OPTIONAL_COST_RULES: u64 = 1 << 19;
pub(crate) const RULE_COMBAT_SPELL_COST_RULES: u64 = 1 << 20;
pub(crate) const RULE_SPELL_COST_RULES: u64 = 1 << 21;
pub(crate) const RULE_COMBAT_DAMAGE: u64 = 1 << 22;
pub(crate) const RULE_COMBAT_STATS: u64 = 1 << 23;
pub(crate) const RULE_COMBAT_RESTRICTIONS: u64 = 1 << 24;
pub(crate) const RULE_LOCAL_PLAY_COST: u64 = 1 << 25;
pub(crate) const RULE_CHOSEN_SPELL_COST: u64 = 1 << 26;
pub(crate) const RULE_GRANT_DONOR: u64 = 1 << 27;
/// Any card carrying `target_restrictions` currently in a public zone (never set in `non_public_table_flags`).
pub(crate) const RULE_BOARD_TARGET_RESTRICTIONS: u64 = 1 << 28;
pub(crate) const RULE_UNHANDLED_PAYMENT_SOURCE: u64 = 1 << 29;
pub(crate) const RULE_LEGEND_RESOURCE: u64 = 1 << 30;
pub(crate) const RULE_GEAR_AURA: u64 = 1 << 31;
pub(crate) const RULE_WITNESS_MIGHT: u64 = 1 << 32;
pub(crate) const RULE_EXCHANGE_MIGHT: u64 = 1 << 33;
pub(crate) const RULE_DYNBF_AURA: u64 = 1 << 34;
pub(crate) const RULE_GRANTED_EQUIP: u64 = 1 << 35;
pub(crate) const RULE_RETREAT_BLOCKER: u64 = 1 << 36;
pub(crate) const RULE_GEAR_ACT_MAIN: u64 = 1 << 37;
pub(crate) const RULE_GEAR_ACT_ACTION: u64 = 1 << 38;
pub(crate) const RULE_GEAR_ACT_REACTION: u64 = 1 << 39;
pub(crate) const RULE_INHERIT_EXHAUST_TRAIT: u64 = 1 << 40;

const ZONE_TABLE_KINDS: usize = 16;
const AMBIGUOUS_ZONE: ZoneId = ZoneId(u8::MAX);

struct BoardPresenceCache {
    zone_count: u8,
    overflow_public: bool,
    public_zones: [ZoneId; 8],
    public_zone_len: u8,
    bf_cards_zone: Option<ZoneId>,
    zone_table: [[Option<ZoneId>; 3]; ZONE_TABLE_KINDS],
    key: Option<(u64, u64)>,
    op_mask: u8,
    public_flags: u64,
    public_trigger_events: u128,
}

impl Default for BoardPresenceCache {
    fn default() -> Self {
        Self {
            zone_count: 0,
            overflow_public: false,
            public_zones: [ZoneId(0); 8],
            public_zone_len: 0,
            bf_cards_zone: None,
            zone_table: [[None; 3]; ZONE_TABLE_KINDS],
            key: None,
            op_mask: 0,
            public_flags: 0,
            public_trigger_events: u128::MAX,
        }
    }
}

impl BoardPresenceCache {
    #[inline]
    fn ensure_layout(&mut self, world: &WorldState, catalog: &BoardCatalog<'_>) {
        let zone_count = world.zone_count();
        if self.zone_count == zone_count && zone_count != 0 {
            return;
        }
        let mut public_zones = [ZoneId(0); 8];
        let mut len = 0usize;
        let mut bf_cards_zone = None;
        let mut zone_table = [[None; 3]; ZONE_TABLE_KINDS];
        let mut overflow_public = false;
        for zone in (0..zone_count).map(ZoneId) {
            let Some(z) = world.zone(zone) else {
                continue;
            };
            let kind = u32::from(z.kind);
            if (kind as usize) < ZONE_TABLE_KINDS {
                let owner_slot = match z.owner {
                    Some(seat) if seat.index() < 2 => usize::from(seat.index()),
                    None => 2,
                    _ => usize::MAX,
                };
                if owner_slot < 3 {
                    let entry = &mut zone_table[kind as usize][owner_slot];
                    *entry = match *entry {
                        None => Some(zone),
                        Some(_) => Some(AMBIGUOUS_ZONE),
                    };
                }
            }
            let is_public = catalog.legend_kind == Some(kind)
                || catalog.base_kind == Some(kind)
                || catalog.battlefield_kind == Some(kind);
            let is_bf_cards = catalog.battlefield_cards_kind == Some(kind) && z.owner.is_none();
            if is_public {
                if len < public_zones.len() {
                    public_zones[len] = zone;
                    len += 1;
                } else {
                    overflow_public = true;
                }
            }
            if is_bf_cards {
                bf_cards_zone = Some(zone);
            }
        }
        if overflow_public {
            len = 0;
        }
        self.zone_count = zone_count;
        self.overflow_public = overflow_public;
        self.public_zones = public_zones;
        self.public_zone_len = len as u8;
        self.bf_cards_zone = bf_cards_zone;
        self.zone_table = zone_table;
        self.key = None;
    }

    #[inline]
    fn refresh(&mut self, world: &WorldState, catalog: &BoardCatalog<'_>, op_mask: u8) {
        self.ensure_layout(world, catalog);
        let key = world.characteristics_key();
        if self.key == Some(key) && self.op_mask == op_mask {
            return;
        }
        let copy_active = op_mask & OP_COPY != 0;
        let (flags, trigger_events) = if copy_active || self.overflow_public {
            (u64::MAX, u128::MAX)
        } else {
            let mut flags = catalog.non_public_table_flags;
            let mut trigger_events = catalog.non_public_trigger_events;
            let len = usize::from(self.public_zone_len);
            let card_rule_flags = &catalog.card_rule_flags;
            let card_trigger_events = &catalog.card_trigger_events;
            for &zone in &self.public_zones[..len] {
                for &id in world.members(zone).unwrap_or_default() {
                    if let Some(state) = world.entity(id) {
                        let def_idx = state.definition.0 as usize;
                        if let Some(&bits) = card_rule_flags.get(def_idx) {
                            flags |= bits;
                        }
                        if let Some(&ev_bits) = card_trigger_events.get(def_idx) {
                            trigger_events |= ev_bits;
                        }
                    }
                }
            }
            if let Some(zone) = self.bf_cards_zone {
                for &id in world.members(zone).unwrap_or_default() {
                    if let Some(state) = world.entity(id) {
                        let def_idx = state.definition.0 as usize;
                        if let Some(&bits) = card_rule_flags.get(def_idx) {
                            flags |= bits;
                        }
                        if let Some(&ev_bits) = card_trigger_events.get(def_idx) {
                            trigger_events |= ev_bits;
                        }
                    }
                }
            }
            (flags, trigger_events)
        };
        self.key = Some(key);
        self.op_mask = op_mask;
        self.public_flags = flags;
        self.public_trigger_events = trigger_events;
    }
}

/// Archive rules and the single-world derived-property cache. World changes
/// invalidate the underlying cache even inside a speculative payment.
pub struct BoardModel<'p> {
    catalog: Arc<BoardCatalog<'p>>,
    derived: RefCell<DerivedCache<Box<dyn BaseReader>>>,
    op_mask: Cell<u8>,
    presence: RefCell<BoardPresenceCache>,
}

impl Clone for BoardModel<'_> {
    fn clone(&self) -> Self {
        Self {
            catalog: Arc::clone(&self.catalog),
            derived: RefCell::new(self.derived.borrow().fork_invalidated()),
            op_mask: Cell::new(self.op_mask.get()),
            presence: RefCell::new(BoardPresenceCache::default()),
        }
    }
}

pub(crate) struct BoardCatalog<'p> {
    pack: &'p ArchivedGamePack,
    pub(crate) symbols: ResolvedSymbols,
    pub(crate) symbol_lookup: SymbolLookup<'p>,
    card_rule_flags: Vec<u64>,
    non_public_table_flags: u64,
    public_zone_mask: u128,
    card_trigger_events: Vec<u128>,
    non_public_trigger_events: u128,
    printed: Vec<Printed<'p>>,
    base: Arc<[BaseProperties]>,
    layers: LayerOrder,
    types: SmallIdSet,
    keywords: SmallIdSet,
    traits: SmallIdSet,
    counters: SmallIdSet,
    special_counters_mask: u128,
    combat: combat::CombatLayers<'p>,
    relations: SmallIdSet,
    resources: SmallIdSet,
    stats: SmallIdSet,
    self_traits: CardRuleTable<StaticSpecRef<'p>>,
    target_restrictions: CardRuleTable<StaticSpecRef<'p>>,
    movement_charges: CardRuleTable<StaticSpecRef<'p>>,
    moves_this_turn: Option<u32>,
    shield_value: Option<u32>,
    assault_value: Option<u32>,
    deflect_value: Option<u32>,
    hunt_value: Option<u32>,
    spell_damage_count_this_turn: Option<u32>,
    self_stats: CardRuleTable<StaticSpecRef<'p>>,
    unit_stats: CardRuleTable<StaticSpecRef<'p>>,
    unit_keywords: CardRuleTable<StaticSpecRef<'p>>,
    power_spent: Option<u32>,
    max_spell_energy: Option<u32>,
    experience: Option<ResourceId>,
    power_resources: Vec<ResourceId>,
    entry_rules: CardRuleTable<StaticSpecRef<'p>>,
    entry_choices: CardRuleTable<StaticSpecRef<'p>>,
    resource_rules: CardRuleTable<StaticSpecRef<'p>>,
    scoring_rules: CardRuleTable<StaticSpecRef<'p>>,
    destination_rules: CardRuleTable<StaticSpecRef<'p>>,
    extra_energy: Option<u32>,
    optional_play_costs: CardRuleTable<StaticSpecRef<'p>>,
    unit_cost_rules: CardRuleTable<StaticSpecRef<'p>>,
    showdown_cost_rules: CardRuleTable<StaticSpecRef<'p>>,
    self_keywords: CardRuleTable<StaticSpecRef<'p>>,
    local_keywords: CardRuleTable<StaticSpecRef<'p>>,
    site_keywords: CardRuleTable<StaticSpecRef<'p>>,
    legend_keywords: CardRuleTable<StaticSpecRef<'p>>,
    play_keywords: CardRuleTable<StaticSpecRef<'p>>,
    local_keyword_zones: SmallIdSet,
    optional_cost_rules: CardRuleTable<StaticSpecRef<'p>>,
    combat_spell_cost_rules: CardRuleTable<StaticSpecRef<'p>>,
    spell_cost_rules: CardRuleTable<StaticSpecRef<'p>>,
    base_kind: Option<u32>,
    reaction_keyword: Option<u32>,
    gear_permissions: Option<(u32, [Option<u32>; 3])>,
    flow_keyword: Option<u32>,
    in_showdown: Option<u32>,
    optional_cost_rebate: Option<u32>,
    repeat_energy_rebate: Option<u32>,
    empower_cost_rebate: Option<u32>,
    battlefield_cards_kind: Option<u32>,
    battlefield_kind: Option<u32>,
    legend_kind: Option<u32>,
    site_relation: Option<u32>,
    own_beginning: Option<u32>,
    attached_this_turn: Option<u32>,
    equipped: Option<u32>,
    stunned: Option<(u32, u128)>,
    fury_threat: Option<u32>,
    chosen_champion: Option<u32>,
}

impl<'p> BoardCatalog<'p> {
    fn spent_power(&self, pools: &ResourcePools, player: SeatId) -> i32 {
        if !pools.has_spent() {
            return 0;
        }
        let total = self
            .power_resources
            .iter()
            .map(|&id| pools.spent_since_reset(player, id))
            .fold(0u32, u32::saturating_add);
        i32::try_from(total).unwrap_or(i32::MAX)
    }

    pub(crate) fn from_archive(pack: &'p ArchivedGamePack) -> Result<Arc<Self>, BoardError> {
        Self::from_archive_with_triggers(pack, None)
    }

    pub(crate) fn from_archive_with_triggers(
        pack: &'p ArchivedGamePack,
        triggers: Option<&crate::triggers::Triggers<'p>>,
    ) -> Result<Arc<Self>, BoardError> {
        let resolved = ResolvedSymbols::from_archive(pack);
        let symbol_lookup = SymbolLookup::from_archive(pack);
        let symbols = |namespace| {
            pack.schema.symbols.iter().filter_map(move |symbol| {
                let kind = pack.strings.get(symbol.kind.to_native() as usize)?.as_str();
                let name = pack.strings.get(symbol.name.to_native() as usize)?.as_str();
                (kind == namespace).then_some((symbol.id.to_native(), name))
            })
        };
        let traits = symbols("trait").collect::<Vec<_>>();
        let stats = symbols("stat").map(|(id, _)| id).collect::<SmallIdSet>();
        let layers = symbols("layer")
            .map(|(id, _)| u8::try_from(id).map_err(|_| BoardError::InvalidSymbol("layer", id)))
            .collect::<Result<Vec<_>, _>>()?;
        let types = symbols("card_type")
            .map(|(id, _)| id)
            .collect::<SmallIdSet>();
        let keywords = symbols("keyword").map(|(id, _)| id).collect::<SmallIdSet>();
        let trait_ids = traits.iter().map(|&(id, _)| id).collect::<SmallIdSet>();
        for (namespace, ids, limit) in [
            ("stat", &stats, STAT_CAPACITY as u32),
            ("card_type", &types, 128),
            ("keyword", &keywords, 128),
            ("trait", &trait_ids, 128),
        ] {
            if let Some(id) = ids.iter().find(|&id| id >= limit) {
                return Err(BoardError::InvalidSymbol(namespace, id));
            }
        }
        let card_count = pack.cards.len();
        let printed = pack
            .cards
            .iter()
            .enumerate()
            .map(|(index, card)| {
                Printed::read(
                    pack,
                    card,
                    CardDefId(index as u32),
                    &stats,
                    &traits,
                    &resolved,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;

        let base = printed.iter().map(|card| card.base).collect::<Arc<[_]>>();
        let new_buckets = || vec![Vec::<StaticSpecRef<'p>>::new(); card_count];
        let mut self_traits = new_buckets();
        let mut target_restrictions = new_buckets();
        let mut movement_charges = new_buckets();
        let mut self_stats = new_buckets();
        let mut unit_stats = new_buckets();
        let mut unit_keywords = new_buckets();
        let mut entry_rules = new_buckets();
        let mut entry_choices = new_buckets();
        let mut resource_rules = new_buckets();
        let mut scoring_rules = new_buckets();
        let mut destination_rules = new_buckets();
        let mut optional_play_costs = new_buckets();
        let mut unit_cost_rules = new_buckets();
        let mut showdown_cost_rules = new_buckets();
        let mut self_keywords = new_buckets();
        let mut local_keywords = new_buckets();
        let mut site_keywords = new_buckets();
        let mut legend_keywords = new_buckets();
        let mut play_keywords = new_buckets();
        let mut local_keyword_zones = SmallIdSet::default();
        let battlefield_kind = resolved.zone_battlefield;
        let site_relation = resolved.rel_site;
        let mut optional_cost_rules = new_buckets();
        let mut combat_spell_cost_rules = new_buckets();
        let mut spell_cost_rules = new_buckets();
        let mut combat = combat::CombatLayers::new(pack, card_count);
        let mut extra_card_flags = vec![0u64; card_count];
        let mut extra_zone_masks = [0u128; 4]; // 0=play_cost, 1=chosen_spell_cost, 2=grant_donor, 3=inherit_exhaust_trait
        let inherit_exhaust_sym_idx =
            pack.schema.symbols.iter().enumerate().find_map(|(i, sym)| {
                let kind = pack.strings.get(sym.kind.to_native() as usize)?;
                let name = pack.strings.get(sym.name.to_native() as usize)?;
                (kind.as_str() == "trait" && name.as_str() == "inherit_exhaust_abilities")
                    .then_some(i as u32)
            });
        for (index, card) in pack.cards.iter().enumerate() {
            let definition = CardDefId(index as u32);
            let start = card.slots.start.to_native();
            for slot in start..start + card.slots.len.to_native() {
                let entry = &pack.bytecode.slots[slot as usize];
                if matches!(entry.kind, ArchivedSlotKind::StaticAbility)
                    && matches!(entry.status, ArchivedSlotStatus::Executable)
                {
                    let spec = read_static_spec(pack, definition, slot)
                        .map_err(|_| BoardError::InvalidRestriction(definition, slot))?;
                    if spec.activation_grants().is_ok_and(|g| !g.is_empty()) {
                        extra_card_flags[index] |= RULE_GRANT_DONOR;
                        extra_zone_masks[2] |= zone_kind_mask(&spec.active_zones);
                    }
                    let table = match spec.layer.name {
                        "traits" => {
                            if let Some(sym_idx) = inherit_exhaust_sym_idx {
                                let op_start = entry.operands.start.to_native() as usize;
                                let op_end = op_start + entry.operands.len.to_native() as usize;
                                let references_inherit =
                                    pack.expressions.operands.get(op_start..op_end).is_some_and(
                                        |ops| {
                                            ops.iter().any(|cell| {
                                                matches!(
                                                    cell.value,
                                                    tcg_pack::ArchivedCellValue::Symbol(idx)
                                                        if idx.to_native() == sym_idx
                                                )
                                            })
                                        },
                                    );
                                if references_inherit {
                                    extra_card_flags[index] |= RULE_INHERIT_EXHAUST_TRAIT;
                                    extra_zone_masks[3] |= zone_kind_mask(&spec.active_zones);
                                }
                            }
                            &mut self_traits
                        }
                        "restrictions" => &mut target_restrictions,
                        "move_cost" | "additional_move_cost" => &mut movement_charges,
                        "self_stats" => &mut self_stats,
                        "unit_stats" => &mut unit_stats,
                        "unit_keywords" => &mut unit_keywords,
                        "entry_rules" => &mut entry_rules,
                        "entry_choice" => &mut entry_choices,
                        "resource_policy" => &mut resource_rules,
                        "scoring_policy" => &mut scoring_rules,
                        "destination_policy" => &mut destination_rules,
                        "optional_play_cost" => &mut optional_play_costs,
                        "unit_cost" => &mut unit_cost_rules,
                        "showdown_cost" => &mut showdown_cost_rules,
                        "self_keywords" => &mut self_keywords,
                        "play_keywords" => &mut play_keywords,
                        "play_cost" => {
                            extra_card_flags[index] |= RULE_LOCAL_PLAY_COST;
                            extra_zone_masks[0] |= zone_kind_mask(&spec.active_zones);
                            continue;
                        }
                        "chosen_spell_cost" => {
                            extra_card_flags[index] |= RULE_CHOSEN_SPELL_COST;
                            extra_zone_masks[1] |= zone_kind_mask(&spec.active_zones);
                            continue;
                        }
                        "keywords" => match spec
                            .target_zone_scope()
                            .map_err(|_| BoardError::InvalidRestriction(definition, slot))?
                        {
                            Some(StaticTargetZone::Source) => {
                                if spec.active_zones.is_empty() {
                                    local_keyword_zones
                                        .extend(symbols("zone").map(|(zone, _)| zone));
                                } else {
                                    local_keyword_zones
                                        .extend(spec.active_zones.iter().map(|zone| zone.id));
                                }
                                &mut local_keywords
                            }
                            Some(StaticTargetZone::Associated(relation))
                                if Some(relation) == site_relation =>
                            {
                                local_keyword_zones.extend(battlefield_kind);
                                &mut site_keywords
                            }
                            None if matches!(spec.active_zones.as_slice(), [zone] if zone.name == "legend") =>
                            {
                                local_keyword_zones.extend(resolved.zone_base);
                                local_keyword_zones.extend(battlefield_kind);
                                &mut legend_keywords
                            }
                            _ => continue,
                        },
                        "combat_spell_cost" => &mut combat_spell_cost_rules,
                        "spell_cost" => &mut spell_cost_rules,
                        "optional_cost_policy" | "activation_cost_policy" => {
                            &mut optional_cost_rules
                        }
                        _ => {
                            combat.register(spec);
                            continue;
                        }
                    };
                    table[index].push(spec);
                }
            }
        }
        let build_table = |grouped: Vec<Vec<StaticSpecRef<'p>>>| {
            CardRuleTable::from_grouped(card_count, grouped, |spec| {
                zone_kind_mask(&spec.active_zones)
            })
        };
        let max_spell_energy = symbol_lookup.get("metric", "turn_max_spell_energy");
        let power_spent = symbol_lookup.get("metric", "turn_power_spent");
        let own_beginning = symbol_lookup.get("metric", "in_own_beginning");
        combat.finish(card_count);
        let self_traits = build_table(self_traits);
        let target_restrictions = build_table(target_restrictions);
        let movement_charges = build_table(movement_charges);
        let self_stats = build_table(self_stats);
        let unit_stats = build_table(unit_stats);
        let unit_keywords = build_table(unit_keywords);
        let entry_rules = build_table(entry_rules);
        let entry_choices = build_table(entry_choices);
        let resource_rules = build_table(resource_rules);
        let scoring_rules = build_table(scoring_rules);
        let destination_rules = build_table(destination_rules);
        let unit_cost_rules = build_table(unit_cost_rules);
        let optional_play_costs = build_table(optional_play_costs);
        let showdown_cost_rules = build_table(showdown_cost_rules);
        let self_keywords = build_table(self_keywords);
        let local_keywords = build_table(local_keywords);
        let site_keywords = build_table(site_keywords);
        let legend_keywords = build_table(legend_keywords);
        let play_keywords = build_table(play_keywords);
        let optional_cost_rules = build_table(optional_cost_rules);
        let combat_spell_cost_rules = build_table(combat_spell_cost_rules);
        let spell_cost_rules = build_table(spell_cost_rules);
        let mut public_zone_mask = 0u128;
        for kind in [
            resolved.zone_base,
            battlefield_kind,
            resolved.zone_battlefields,
            resolved.zone_legend,
        ]
        .into_iter()
        .flatten()
        {
            if kind < 128 {
                public_zone_mask |= 1u128 << kind;
            }
        }
        let mut card_rule_flags = vec![0u64; card_count];
        let mut non_public_table_flags = 0u64;
        let mut record_table = |table: &CardRuleTable<StaticSpecRef<'p>>, bit: u64| {
            if table.is_empty() {
                return;
            }
            if (table.active_zone_mask() & !public_zone_mask) != 0 {
                non_public_table_flags |= bit;
            }
            for (idx, slot) in card_rule_flags.iter_mut().enumerate() {
                if table.contains_key(CardDefId(idx as u32)) {
                    *slot |= bit;
                }
            }
        };
        record_table(&self_traits, RULE_SELF_TRAITS);
        record_table(&target_restrictions, RULE_TARGET_RESTRICTIONS);
        record_table(&movement_charges, RULE_MOVEMENT_CHARGES);
        record_table(&self_stats, RULE_SELF_STATS);
        record_table(&unit_stats, RULE_UNIT_STATS);
        record_table(&unit_keywords, RULE_UNIT_KEYWORDS);
        record_table(&entry_rules, RULE_ENTRY_RULES);
        record_table(&entry_choices, RULE_ENTRY_CHOICES);
        record_table(&resource_rules, RULE_RESOURCE_RULES);
        record_table(&scoring_rules, RULE_SCORING_RULES);
        record_table(&destination_rules, RULE_DESTINATION_RULES);
        record_table(&optional_play_costs, RULE_OPTIONAL_PLAY_COSTS);
        record_table(&unit_cost_rules, RULE_UNIT_COST_RULES);
        record_table(&showdown_cost_rules, RULE_SHOWDOWN_COST_RULES);
        record_table(&self_keywords, RULE_SELF_KEYWORDS);
        record_table(&local_keywords, RULE_LOCAL_KEYWORDS);
        record_table(&site_keywords, RULE_SITE_KEYWORDS);
        record_table(&legend_keywords, RULE_LEGEND_KEYWORDS);
        record_table(&play_keywords, RULE_PLAY_KEYWORDS);
        record_table(&optional_cost_rules, RULE_OPTIONAL_COST_RULES);
        record_table(&combat_spell_cost_rules, RULE_COMBAT_SPELL_COST_RULES);
        record_table(&spell_cost_rules, RULE_SPELL_COST_RULES);
        for (idx, slot) in card_rule_flags.iter_mut().enumerate() {
            if let Some(specs) = target_restrictions.get(CardDefId(idx as u32)) {
                *slot |= RULE_BOARD_TARGET_RESTRICTIONS | RULE_RETREAT_BLOCKER;
                for spec in specs {
                    if !spec.is_self_targeted()
                        && (zone_kind_mask(&spec.active_zones) & !public_zone_mask) != 0
                    {
                        non_public_table_flags |= RULE_RETREAT_BLOCKER;
                    }
                }
            }
        }
        combat.record_flags(
            &mut card_rule_flags,
            &mut non_public_table_flags,
            public_zone_mask,
        );
        for (slot, &extra) in card_rule_flags.iter_mut().zip(&extra_card_flags) {
            *slot |= extra;
        }
        for (mask, bit) in [
            (extra_zone_masks[0], RULE_LOCAL_PLAY_COST),
            (extra_zone_masks[1], RULE_CHOSEN_SPELL_COST),
            (extra_zone_masks[2], RULE_GRANT_DONOR),
            (extra_zone_masks[3], RULE_INHERIT_EXHAUST_TRAIT),
        ] {
            if (mask & !public_zone_mask) != 0 {
                non_public_table_flags |= bit;
            }
        }
        let (card_trigger_events, non_public_trigger_events) = match triggers {
            Some(t) => t.card_current_event_masks(public_zone_mask),
            None => (vec![0u128; card_count], u128::MAX),
        };
        let mut special_counters_mask = 0u128;
        for id in [
            resolved.ctr_chosen_champion,
            resolved.ctr_moves_this_turn,
            combat.local_damage_bonus,
            resolved.ctr_shield_value,
            resolved.ctr_assault_value,
            resolved.ctr_hunt_value,
            resolved.ctr_deflect_value,
            resolved.ctr_spell_damage_count_this_turn,
            combat.in_combat,
            resolved.ctr_enemy_fury_threat,
            resolved.ctr_stunned,
            resolved.ctr_equipped,
            resolved.ctr_attached_this_turn,
            resolved.ctr_in_showdown,
            combat.defending_alone,
            combat.attacking,
            combat.attacking_excess,
        ]
        .into_iter()
        .flatten()
        {
            if id < 128 {
                special_counters_mask |= 1u128 << id;
            }
        }
        Ok(Arc::new(Self {
            pack,
            symbols: resolved,
            symbol_lookup,
            card_rule_flags,
            non_public_table_flags,
            public_zone_mask,
            card_trigger_events,
            non_public_trigger_events,
            printed,
            base,
            layers: LayerOrder::new(&layers)?,
            types,
            keywords,
            traits: trait_ids,
            counters: symbols("counter").map(|(id, _)| id).collect(),
            special_counters_mask,
            chosen_champion: resolved.ctr_chosen_champion,
            fury_threat: resolved.ctr_enemy_fury_threat,
            combat,
            relations: symbols("relation").map(|(id, _)| id).collect(),
            resources: symbols("resource").map(|(id, _)| id).collect(),
            stats,
            self_traits,
            target_restrictions,
            movement_charges,
            moves_this_turn: resolved.ctr_moves_this_turn,
            shield_value: resolved.ctr_shield_value,
            assault_value: resolved.ctr_assault_value,
            deflect_value: resolved.ctr_deflect_value,
            hunt_value: resolved.ctr_hunt_value,
            spell_damage_count_this_turn: resolved.ctr_spell_damage_count_this_turn,
            self_stats,
            unit_stats,
            unit_keywords,
            max_spell_energy,
            power_spent,
            experience: resolved
                .res_experience
                .and_then(|id| u8::try_from(id).ok())
                .map(ResourceId),
            power_resources: symbols("resource")
                .filter_map(|(id, name)| {
                    name.starts_with("power_")
                        .then_some(ResourceId(u8::try_from(id).ok()?))
                })
                .collect(),
            entry_rules,
            entry_choices,
            resource_rules,
            scoring_rules,
            destination_rules,
            extra_energy: resolved.trait_golden_income,
            unit_cost_rules,
            optional_play_costs,
            showdown_cost_rules,
            self_keywords,
            local_keywords,
            site_keywords,
            legend_keywords,
            play_keywords,
            local_keyword_zones,
            optional_cost_rules,
            combat_spell_cost_rules,
            spell_cost_rules,
            base_kind: resolved.zone_base,
            reaction_keyword: resolved.kw_reaction,
            gear_permissions: resolved.card_type_gear.map(|gear| {
                let ids = [
                    resolved.kw_quick_draw,
                    resolved.kw_reaction,
                    resolved.kw_action,
                ];
                (gear, ids)
            }),
            flow_keyword: resolved.kw_flow,
            in_showdown: resolved.ctr_in_showdown,
            optional_cost_rebate: resolved.trait_optional_cost_rebate,
            repeat_energy_rebate: resolved.trait_repeat_energy_rebate,
            empower_cost_rebate: resolved.trait_empower_cost_rebate,
            battlefield_cards_kind: resolved.zone_battlefields,
            battlefield_kind,
            legend_kind: resolved.zone_legend,
            site_relation,
            own_beginning,
            attached_this_turn: resolved.ctr_attached_this_turn,
            equipped: resolved.ctr_equipped,
            stunned: resolved
                .ctr_stunned
                .zip(resolved.action_assign_combat_damage_bit),
        }))
    }

    pub(crate) fn add_card_flag(&mut self, card: CardDefId, bit: u64) {
        if let Some(slot) = self.card_rule_flags.get_mut(card.0 as usize) {
            *slot |= bit;
        }
    }

    pub(crate) fn add_non_public_flag_if_needed(&mut self, active_zone_mask: u128, bit: u64) {
        if (active_zone_mask & !self.public_zone_mask) != 0 {
            self.non_public_table_flags |= bit;
        }
    }
}

impl<'p> BoardModel<'p> {
    pub fn from_archive(pack: &'p ArchivedGamePack) -> Result<Self, BoardError> {
        Ok(Self::from_catalog(BoardCatalog::from_archive(pack)?))
    }

    pub(crate) fn from_catalog(catalog: Arc<BoardCatalog<'p>>) -> Self {
        let base = Arc::clone(&catalog.base);
        let reader: Box<dyn BaseReader> =
            Box::new(move |id| base.get(id.0 as usize).copied().unwrap_or_default());
        let derived = RefCell::new(DerivedCache::new(catalog.layers.clone(), reader));
        Self {
            catalog,
            derived,
            op_mask: Cell::new(0),
            presence: RefCell::new(BoardPresenceCache::default()),
        }
    }

    pub fn replace_rules(&self, rules: Vec<LayerRule>) -> Result<(), DerivedError> {
        let mut derived = self.derived.borrow_mut();
        derived.replace_rules(rules)?;
        self.op_mask.set(derived.op_mask());
        Ok(())
    }

    #[inline]
    pub(crate) fn rule_flags(&self, world: &WorldState, facts: &BoardFacts) -> u64 {
        let mut flags = self.presence_flags(world);
        if !facts.text_copies.is_empty() {
            for copy in &facts.text_copies {
                if let Some(&bits) = self.catalog.card_rule_flags.get(copy.definition.0 as usize) {
                    flags |= bits;
                }
            }
        }
        flags
    }

    #[inline]
    pub(crate) fn has_keyword_layer(&self) -> bool {
        (self.op_mask.get() & (OP_COPY | OP_KEYWORDS)) != 0
    }

    #[inline]
    pub(crate) fn has_copy_or_stat_layers(&self) -> bool {
        (self.op_mask.get() & (OP_COPY | OP_STATS)) != 0
    }

    #[inline]
    pub(crate) fn has_copy_layer(&self) -> bool {
        (self.op_mask.get() & OP_COPY) != 0
    }

    #[inline]
    pub(crate) fn op_mask_value(&self) -> u8 {
        self.op_mask.get()
    }

    #[inline]
    pub(crate) fn has_rules(&self) -> bool {
        self.op_mask.get() != 0 || self.derived.borrow().has_rules()
    }

    #[inline]
    pub(crate) fn has_derived_rule_for(&self, id: EntityId) -> bool {
        self.op_mask.get() != 0 && self.derived.borrow().has_rule_for(id)
    }

    #[inline]
    fn presence_flags(&self, world: &WorldState) -> u64 {
        let mut cache = self.presence.borrow_mut();
        cache.refresh(world, &self.catalog, self.op_mask.get());
        cache.public_flags
    }

    #[inline]
    fn presence_trigger_events(&self, world: &WorldState) -> u128 {
        let mut cache = self.presence.borrow_mut();
        cache.refresh(world, &self.catalog, self.op_mask.get());
        cache.public_trigger_events
    }

    #[inline]
    fn presence_bf_cards_zone(&self, world: &WorldState) -> Option<ZoneId> {
        let mut cache = self.presence.borrow_mut();
        cache.ensure_layout(world, &self.catalog);
        cache.bf_cards_zone
    }

    #[inline]
    fn presence_zone(&self, world: &WorldState, kind: usize, owner_slot: usize) -> Option<ZoneId> {
        let mut cache = self.presence.borrow_mut();
        cache.ensure_layout(world, &self.catalog);
        cache.zone_table[kind][owner_slot]
    }

    #[inline]
    fn presence_public_zones(&self, world: &WorldState) -> ([ZoneId; 8], usize) {
        let mut cache = self.presence.borrow_mut();
        cache.ensure_layout(world, &self.catalog);
        (cache.public_zones, usize::from(cache.public_zone_len))
    }

    pub fn set_time(&self, time: u64) {
        self.derived.borrow_mut().set_time(time);
    }

    pub fn refresh(&self, world: &WorldState) -> Result<bool, DerivedError> {
        self.derived.borrow_mut().refresh(world)
    }

    /// Seed a newly created object's keyword flags from its signed printing.
    /// Thereafter the world's runtime flags and derived keyword layers are used.
    pub fn printed_keywords(&self, card: CardDefId) -> Option<KeywordBitset> {
        self.card(card).map(|card| card.keywords)
    }

    pub fn view<'a>(
        &'a self,
        world: &'a WorldState,
        services: BoardServices<'a>,
    ) -> BoardView<'a, 'p> {
        BoardView {
            world,
            model: self,
            services,
            self_layers: true,
            partial_might: None,
            play_snapshot: None,
            play_reaction: None,
            play_card_type: None,
            link_snapshot: None,
            combat_snapshot: None,
            staged_origin: None,
        }
    }

    /// Use the live expression view with the ordinary archived spell path.
    pub fn spells<'a>(&'a self, services: BoardServices<'a>) -> impl SpellState + 'a {
        SpellBoard {
            model: self,
            services,
            play_snapshot: None,
        }
    }

    /// Payment needs an exclusive borrow of the pools. Capture the levels and
    /// spending used by predicates independently at declaration and resolution.
    pub(crate) fn spells_for_play<'a>(
        &'a self,
        history: &'a TurnHistory,
        facts: &'a BoardFacts,
        pools: &ResourcePools,
    ) -> impl SpellState + 'a {
        let play_snapshot = [0, 1].map(|index| {
            let player = SeatId::new(index).expect("duel seat");
            PlayerReading {
                experience: self
                    .catalog
                    .experience
                    .and_then(|id| pools.amount(player, id)),
                power_spent: self.catalog.spent_power(pools, player),
            }
        });
        SpellBoard {
            model: self,
            services: BoardServices {
                history,
                facts,
                resources: None,
            },
            play_snapshot: Some(play_snapshot),
        }
    }

    pub(crate) fn base_properties(&self, card: CardDefId) -> Option<BaseProperties> {
        self.card(card).map(|entry| entry.base)
    }

    fn card(&self, card: CardDefId) -> Option<&Printed<'p>> {
        self.catalog.printed.get(card.0 as usize)
    }

    pub(crate) fn derived(
        &self,
        world: &WorldState,
        reference: EntityRef,
    ) -> Option<DerivedEntity> {
        let current = world.resolve_entity(reference)?;
        let card = self.card(current.definition)?;
        if self.op_mask.get() == 0 || !self.derived.borrow().has_rule_for(reference.entity) {
            return Some(DerivedEntity {
                definition: current.definition,
                controller: current.controller,
                owner: current.owner,
                keywords: current.keywords,
                types: card.base.types,
                stats: card.base.stats,
                restrictions: card.base.restrictions,
            });
        }
        self.derived
            .borrow_mut()
            .get_copied(world, reference.entity)
            .ok()
            .flatten()
    }
}

/// Optional resources represent contexts that cannot answer expense queries
/// (for example, a separate quoting adapter before receiving its payment context).
#[derive(Clone, Copy)]
pub struct BoardServices<'a> {
    pub history: &'a TurnHistory,
    pub resources: Option<&'a ResourcePools>,
    pub facts: &'a BoardFacts,
}

#[derive(Clone, Copy)]
struct PlayerReading {
    experience: Option<u32>,
    power_spent: i32,
}

struct SpellBoard<'a, 'p> {
    model: &'a BoardModel<'p>,
    services: BoardServices<'a>,
    play_snapshot: Option<[PlayerReading; 2]>,
}

impl<'p> SpellBoard<'_, 'p> {
    fn view<'a>(&'a self, world: &'a WorldState) -> BoardView<'a, 'p> {
        BoardView {
            play_snapshot: self.play_snapshot,
            ..self.model.view(world, self.services)
        }
    }
}

impl SpellState for SpellBoard<'_, '_> {
    fn paid_fixed_repeat_fee(&self, source: EntityRef) -> Option<(u16, BoxCost)> {
        self.services
            .facts
            .repeat_election
            .filter(|election| election.source == source)
            .and_then(|election| election.fixed)
            .map(|fee| (fee.count, fee.price()))
    }

    fn paid_base_repeats(&self, source: EntityRef) -> u16 {
        self.services
            .facts
            .repeat_election
            .filter(|election| election.source == source)
            .map_or(0, |election| election.paid)
    }

    fn permits_trash(&self, world: &WorldState, actor: SeatId) -> bool {
        self.view(world).controls_trait(actor, "play_from_trash")
    }

    fn permits_name(&self, world: &WorldState, actor: SeatId, source: EntityRef) -> bool {
        self.view(world).permits_name(actor, source)
    }

    fn has_named_plays(&self) -> bool {
        !self.services.facts.named_plays.is_empty()
    }

    fn has_banished_permissions(&self) -> bool {
        !self.services.facts.play_permissions.is_empty()
    }

    fn has_any_temporary_flow(&self) -> bool {
        !self.services.facts.temporary_flow.is_empty()
    }

    fn has_copy_layer(&self) -> bool {
        (self.model.op_mask.get() & OP_COPY) != 0
    }

    fn has_local_play_costs(&self, world: &WorldState) -> bool {
        (self.model.rule_flags(world, self.services.facts) & RULE_LOCAL_PLAY_COST) != 0
    }

    fn has_chosen_spell_costs(&self, world: &WorldState) -> bool {
        (self.model.rule_flags(world, self.services.facts) & RULE_CHOSEN_SPELL_COST) != 0
    }

    fn has_unhandled_payment_sources(&self, world: &WorldState) -> bool {
        (self.model.rule_flags(world, self.services.facts) & RULE_UNHANDLED_PAYMENT_SOURCE) != 0
    }

    fn has_legend_resources(&self, world: &WorldState) -> bool {
        (self.model.rule_flags(world, self.services.facts) & RULE_LEGEND_RESOURCE) != 0
    }

    fn has_spell_cost_modifiers(&self, world: &WorldState, actor: SeatId) -> bool {
        const COST_FLAGS: u64 = RULE_SPELL_COST_RULES
            | RULE_COMBAT_SPELL_COST_RULES
            | RULE_SHOWDOWN_COST_RULES
            | RULE_OPTIONAL_PLAY_COSTS
            | RULE_LOCAL_PLAY_COST
            | RULE_CHOSEN_SPELL_COST;
        let idx = usize::from(actor.index());
        let facts = self.services.facts;
        (self.model.rule_flags(world, facts) & COST_FLAGS) != 0
            || facts.instructed_spell.is_some()
            || facts.repeat_election.is_some()
            || facts.buff_election.is_some()
            || facts.spell_exhaustion.is_some()
            || facts.next_card_discounts[idx] != (0, 0)
            || !facts.spell_waivers[idx].is_empty()
    }

    fn may_upgrade_timing(&self, world: &WorldState) -> bool {
        self.services.facts.showdown_site.is_some()
            && self.model.catalog.reaction_keyword.is_some()
            && (self.view(world).board_rule_flags() & RULE_PLAY_KEYWORDS) != 0
    }

    fn may_play_spell(&self, actor: SeatId) -> bool {
        self.services
            .facts
            .spell_locks
            .get(usize::from(actor.index()))
            == Some(&false)
    }

    fn spell_exhaustion(&self, source: EntityRef) -> Option<&[EntityRef]> {
        self.services
            .facts
            .spell_exhaustion
            .as_ref()
            .filter(|(card, _)| *card == source)
            .map(|(_, donors)| donors.as_slice())
    }

    fn target_discount(&self, source: EntityRef) -> Option<u16> {
        self.services
            .facts
            .target_discount
            .filter(|(spell, _)| *spell == source)
            .map(|(_, energy)| energy)
    }

    fn buff_election(&self, actor: SeatId, source: EntityRef) -> Option<Option<EntityRef>> {
        self.services
            .facts
            .buff_election
            .filter(|election| (election.actor, election.spell) == (actor, source))
            .map(|election| election.donor)
    }

    fn optional_cost_rebates(&self, world: &WorldState, actor: SeatId) -> u32 {
        self.view(world).optional_cost_rebates(actor)
    }

    fn repeat_energy_rebates(&self, world: &WorldState, actor: SeatId) -> u32 {
        self.view(world).repeat_energy_rebates(actor)
    }

    fn expressions<'a>(&'a self, world: &'a WorldState) -> impl ExprHost + 'a {
        self.view(world)
    }

    fn instructed_spell(
        &self,
        actor: SeatId,
        source: EntityRef,
    ) -> Option<crate::spells::InstructedSpellPermission> {
        self.services
            .facts
            .instructed_spell
            .filter(|permission| permission.actor == actor && permission.source == source)
    }

    fn permits_banished(&self, actor: SeatId, source: EntityRef) -> bool {
        self.services
            .facts
            .play_permissions
            .contains(&(actor, source))
    }

    fn has_temporary_flow(&self, actor: SeatId, source: EntityRef) -> bool {
        self.services
            .facts
            .temporary_flow
            .contains(&(actor, source))
    }

    fn effective_timing(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        timing: crate::priority::Timing,
    ) -> crate::priority::Timing {
        if self.services.facts.showdown_site.is_some()
            && self
                .model
                .catalog
                .reaction_keyword
                .is_some_and(|keyword| self.view(world).grants_play_keyword(actor, source, keyword))
        {
            crate::priority::Timing::Reaction
        } else {
            timing
        }
    }

    fn effective_deflect_with_pools(
        &self,
        world: &WorldState,
        pools: &ResourcePools,
        target: EntityRef,
        keyword: u32,
    ) -> Option<u16> {
        let services = BoardServices {
            resources: Some(pools),
            ..self.services
        };
        self.model
            .view(world, services)
            .effective_deflect(target, keyword)
    }

    fn waives_ordered_deflect(&self, world: &WorldState, target: EntityRef) -> bool {
        self.view(world).waives_deflect(target)
    }

    fn waives_source_deflect(&self, world: &WorldState, actor: SeatId, source: EntityRef) -> bool {
        self.view(world)
            .restricts_action_on(actor, source, source, "charge_deflect")
    }

    fn allows_hidden_reveal(&self, world: &WorldState, actor: SeatId, site: ZoneId) -> bool {
        !self
            .view(world)
            .restricts_local_unit_site_action(actor, site, "reveal_hidden")
    }

    fn apply_combat_spell_cost(
        &self,
        world: &WorldState,
        actor: SeatId,
        spell: EntityRef,
        cost: &mut BoxCost,
    ) -> Result<(), VmError> {
        self.view(world).apply_combat_spell_cost(actor, spell, cost)
    }

    fn adjust_printed_box(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        cost: &mut BoxCost,
    ) {
        if let Some(permission) = self.instructed_spell(actor, source) {
            cost.energy = cost.energy.saturating_sub(permission.energy_reduction);
        }
        for &waiver in &self.services.facts.spell_waivers[usize::from(actor.index())] {
            cost.energy = cost.energy.saturating_sub(waiver);
        }
        self.services.facts.adjust_next_card_box(actor, cost);
        if self
            .spell_exhaustion(source)
            .is_none_or(|payment| !payment.is_empty())
            && let Some((_, _, _, discount)) = self.view(world).spell_exhaust_offer(actor, source)
        {
            cost.energy = cost.energy.saturating_sub(discount);
        }
    }
}

/// This view includes hidden cards and is only for authoritative rule execution.
#[derive(Clone, Copy)]
pub struct BoardView<'a, 'p> {
    world: &'a WorldState,
    model: &'a BoardModel<'p>,
    services: BoardServices<'a>,
    self_layers: bool,
    partial_might: Option<(EntityRef, usize, i32)>,
    play_snapshot: Option<[PlayerReading; 2]>,
    play_reaction: Option<EntityRef>,
    play_card_type: Option<(EntityRef, u32)>,
    link_snapshot: Option<EntityRef>,
    combat_snapshot: Option<bool>,
    staged_origin: Option<(EntityRef, ZoneId)>,
}

impl<'p> BoardView<'_, 'p> {
    pub(crate) fn text_copies(&self, host: EntityRef) -> impl Iterator<Item = TextCopy> + '_ {
        let attached = self.model.catalog.symbols.rel_attached;
        self.services
            .facts
            .text_copies
            .iter()
            .copied()
            .filter(move |copy| {
                copy.host == host
                    && self.is_live(copy.gear)
                    && attached.is_some_and(|id| self.related(id, copy.gear, host) == Some(true))
                    && (self.link_snapshot == Some(host)
                        || self.entity_zone(host) == self.entity_zone(copy.gear))
            })
    }

    #[inline]
    pub(crate) fn has_control_layer(&self) -> bool {
        (self.model.op_mask.get() & (OP_COPY | OP_CONTROL)) != 0
    }

    #[inline]
    pub(crate) fn has_copy_layer(&self) -> bool {
        (self.model.op_mask.get() & OP_COPY) != 0
    }

    #[inline]
    pub(super) fn board_rule_flags(&self) -> u64 {
        let mut flags = self.model.presence_flags(self.world);
        if !self.services.facts.text_copies.is_empty() {
            for copy in &self.services.facts.text_copies {
                if let Some(&bits) = self
                    .model
                    .catalog
                    .card_rule_flags
                    .get(copy.definition.0 as usize)
                {
                    flags |= bits;
                }
            }
        }
        flags
    }

    #[inline]
    pub(crate) fn present_trigger_events(&self) -> u128 {
        let mut events = self.model.presence_trigger_events(self.world);
        if !self.services.facts.text_copies.is_empty() {
            for copy in &self.services.facts.text_copies {
                if let Some(&bits) = self
                    .model
                    .catalog
                    .card_trigger_events
                    .get(copy.definition.0 as usize)
                {
                    events |= bits;
                }
            }
        }
        events
    }

    pub(crate) fn entities_in_zone_mask(&self, mask: u128) -> impl Iterator<Item = EntityRef> + '_ {
        (0..self.world.zone_count())
            .map(ZoneId)
            .filter(move |&zone| {
                mask != 0
                    && (mask == u128::MAX
                        || self
                            .zone_kind(zone)
                            .is_some_and(|kind| kind < 128 && (mask & (1u128 << kind)) != 0))
            })
            .flat_map(|zone| self.world.members(zone).unwrap_or_default())
            .filter_map(|&id| self.world.bind_entity(id))
    }

    fn text_definitions(
        &self,
        source: EntityRef,
        current: CardDefId,
    ) -> impl Iterator<Item = CardDefId> + '_ {
        std::iter::once(current).chain(self.text_copies(source).map(|copy| copy.definition))
    }

    pub(crate) fn with_link_snapshot(mut self, source: EntityRef) -> Self {
        self.link_snapshot = Some(source);
        self
    }

    pub(crate) fn with_death_snapshot(mut self, source: EntityRef, in_combat: bool) -> Self {
        self.combat_snapshot = Some(in_combat);
        self.with_link_snapshot(source)
    }

    pub(crate) fn attachments(&self) -> impl Iterator<Item = (EntityRef, EntityRef)> + '_ {
        let relation = self.model.catalog.symbols.rel_attached;
        self.services
            .facts
            .related
            .iter()
            .filter_map(move |&(kind, gear, target)| {
                (Some(kind) == relation
                    && self.is_live(gear)
                    && self.is_live(target)
                    && self.entity_zone(gear) == self.entity_zone(target))
                .then_some((gear, target))
            })
    }

    pub(crate) fn attachments_for(&self, host: EntityRef) -> impl Iterator<Item = EntityRef> + '_ {
        self.attachments()
            .filter_map(move |(gear, target)| (target == host).then_some(gear))
    }

    pub(crate) fn with_staged_origin(mut self, source: EntityRef, origin: Option<ZoneId>) -> Self {
        self.staged_origin = origin.map(|zone| (source, zone));
        self
    }

    pub(crate) fn with_play_card_type(mut self, source: EntityRef, card_type: u32) -> Self {
        self.play_card_type = Some((source, card_type));
        self
    }

    pub(crate) fn spell_damage_bonus(&self, source: EntityRef) -> u32 {
        self.services
            .facts
            .spell_damage
            .get(&source)
            .copied()
            .unwrap_or(0)
    }

    pub(crate) fn damage_multiplier(&self, target: EntityRef) -> Option<u32> {
        let doublings = self
            .model
            .catalog
            .symbols
            .ctr_double_damage
            .and_then(|counter| self.counter(target, counter))
            .unwrap_or(0);
        1u32.checked_shl(u32::try_from(doublings).ok()?)
    }

    pub(crate) fn empower_cost_rebates(&self, actor: SeatId, unit: EntityRef) -> u32 {
        let catalog = &self.model.catalog;
        let (Some(rebate), Some(kind), Some(site)) = (
            catalog.empower_cost_rebate,
            catalog.battlefield_cards_kind,
            self.entity_zone(unit),
        ) else {
            return 0;
        };
        let Some(storage) = self.zone(kind, None) else {
            return 0;
        };
        let Some(site_relation) = catalog.site_relation else {
            return 0;
        };
        self.world.members(storage).into_iter().flatten().filter_map(|&id| self.world.bind_entity(id))
            .filter(|&source| self.associated_zone(site_relation, source) == Some(site))
            .filter_map(|source| Some((source, catalog.optional_cost_rules.get(self.card_definition(source)?)?)))
            .map(|(source, rules)| rules.iter().filter(|rule| rule.modifiers_for_actor(self, source, unit, actor)
                .is_ok_and(|modifiers| modifiers.into_iter().any(|modifier| matches!(modifier, VmModifier::AddTrait(id) if id == rebate))))
                .count() as u32).sum()
    }

    pub(crate) fn repeat_fees(
        &self,
        actor: SeatId,
        card: EntityRef,
        runes: &crate::resources::RuneRules,
    ) -> Vec<RepeatFee> {
        let catalog = &self.model.catalog;
        let Some(repeat) = catalog.symbols.kw_repeat else {
            return Vec::new();
        };
        if self.board_rule_flags() & RULE_PLAY_KEYWORDS == 0 {
            return Vec::new();
        }
        let mut result = Vec::new();
        for source in self.entities_in_zone_mask(catalog.play_keywords.active_zone_mask()) {
            let Some(def) = self.world.entity(source.entity).map(|s| s.definition) else {
                continue;
            };
            let Some(specs) = catalog.play_keywords.get(def) else {
                continue;
            };
            if self.controller(source) != Some(actor) {
                continue;
            }
            for spec in specs {
                let Ok(modifiers) = spec.modifiers_for(self, source, card) else {
                    continue;
                };
                if let [
                    VmModifier::AddKeyword { keyword, .. },
                    VmModifier::PlayCostIncrease {
                        resource: energy_id,
                        amount: energy,
                    },
                    VmModifier::PlayCostIncrease {
                        resource: power_id,
                        amount: power,
                    },
                ] = modifiers.as_slice()
                    && *keyword == repeat
                    && *energy_id == u32::from(runes.energy().0)
                    && let Some(domain) = crate::resources::RuneDomain::ALL
                        .into_iter()
                        .find(|&d| u32::from(runes.power(d).0) == *power_id)
                {
                    result.push(RepeatFee {
                        count: 1,
                        energy: energy.saturating_sub(self.repeat_energy_rebates(actor)),
                        domain,
                        power: *power,
                    });
                }
            }
        }
        result
    }

    pub(crate) fn grants_play_keyword(&self, actor: SeatId, card: EntityRef, keyword: u32) -> bool {
        if self.board_rule_flags() & RULE_PLAY_KEYWORDS == 0 {
            return false;
        }
        let rules = &self.model.catalog.play_keywords;
        self.entities_in_zone_mask(rules.active_zone_mask())
            .any(|source| {
                let Some(def) = self.world.entity(source.entity).map(|s| s.definition) else {
                    return false;
                };
                let Some(specs) = rules.get(def) else {
                    return false;
                };
                self.controller(source) == Some(actor)
                    && specs.iter().any(|spec| {
                        spec.modifiers_for(self, source, card)
                            .is_ok_and(|modifiers| {
                                modifiers.into_iter().any(|m| {
                                    matches!(
                                        m,
                                        VmModifier::AddKeyword { keyword: id, .. } if id == keyword
                                    )
                                })
                            })
                    })
            })
    }

    pub(crate) fn optional_cost_rebates(&self, actor: SeatId) -> u32 {
        let catalog = &self.model.catalog;
        let Some(rebate) = catalog.optional_cost_rebate else {
            return 0;
        };
        if self.board_rule_flags() & RULE_OPTIONAL_COST_RULES == 0 {
            return 0;
        }
        self.entities_in_zone_mask(catalog.optional_cost_rules.active_zone_mask())
            .filter_map(|source| {
                let def = self.world.entity(source.entity)?.definition;
                let rules = catalog.optional_cost_rules.get(def)?;
                (self.controller(source) == Some(actor)).then_some((source, rules))
            })
            .map(|(source, rules)| {
                rules
                    .iter()
                    .filter(|rule| {
                        rule.modifiers_for_actor(self, source, source, actor)
                            .is_ok_and(|modifiers| {
                                modifiers
                                    .into_iter()
                                    .any(|modifier| matches!(modifier, VmModifier::AddTrait(id) if id == rebate))
                            })
                    })
                    .count() as u32
            })
            .sum()
    }

    pub(crate) fn repeat_energy_rebates(&self, actor: SeatId) -> u32 {
        let catalog = &self.model.catalog;
        let Some(rebate) = catalog.repeat_energy_rebate else {
            return 0;
        };
        if self.board_rule_flags() & RULE_OPTIONAL_COST_RULES == 0 {
            return 0;
        }
        self.entities_in_zone_mask(catalog.optional_cost_rules.active_zone_mask())
            .filter_map(|source| {
                let def = self.world.entity(source.entity)?.definition;
                let rules = catalog.optional_cost_rules.get(def)?;
                (self.controller(source) == Some(actor)).then_some((source, rules))
            })
            .map(|(source, rules)| {
                rules
                    .iter()
                    .filter(|rule| {
                        rule.modifiers_for_actor(self, source, source, actor)
                            .is_ok_and(|modifiers| {
                                modifiers
                                    .into_iter()
                                    .any(|modifier| matches!(modifier, VmModifier::AddTrait(id) if id == rebate))
                            })
                    })
                    .count() as u32
            })
            .sum()
    }

    pub(crate) fn single_phase_channel(&self, actor: SeatId) -> bool {
        let catalog = &self.model.catalog;
        let Some(id) = catalog.symbols.trait_single_phase_channel else {
            return false;
        };
        if self.board_rule_flags() & RULE_RESOURCE_RULES == 0 {
            return false;
        }
        self.public_permanents()
            .filter_map(|source| {
                Some((
                    source,
                    catalog.resource_rules.get(self.card_definition(source)?)?,
                ))
            })
            .any(|(source, rules)| {
                rules.iter().any(|rule| {
                    rule.modifiers_for_actor(self, source, source, actor)
                        .is_ok_and(|changes| changes.contains(&VmModifier::AddTrait(id)))
                })
            })
    }

    pub(crate) fn world(&self) -> &WorldState {
        self.world
    }

    pub(crate) fn extra_exhausted_runes(&self, actor: SeatId) -> u16 {
        let catalog = &self.model.catalog;
        let Some(id) = catalog.symbols.trait_additional_exhausted_rune else {
            return 0;
        };
        if self.board_rule_flags() & RULE_RESOURCE_RULES == 0 {
            return 0;
        }
        self.public_permanents()
            .filter(|&source| self.controller(source) == Some(actor))
            .filter_map(|source| {
                Some((
                    source,
                    catalog.resource_rules.get(self.card_definition(source)?)?,
                ))
            })
            .filter(|(source, rules)| {
                rules.iter().any(|rule| {
                    rule.modifiers_for_actor(self, *source, *source, actor)
                        .is_ok_and(|changes| changes.contains(&VmModifier::AddTrait(id)))
                })
            })
            .count() as u16
    }

    pub(crate) fn scoring_rule(&self, actor: SeatId, source: EntityRef, name: &str) -> bool {
        let catalog = &self.model.catalog;
        let Some(rules) = self
            .card_definition(source)
            .and_then(|id| catalog.scoring_rules.get(id))
        else {
            return false;
        };
        let Some(id) = catalog.symbol_lookup.get("trait", name) else {
            return false;
        };
        rules.iter().any(|rule| {
            rule.modifiers_for_actor(self, source, source, actor)
                .is_ok_and(|changes| changes.contains(&VmModifier::AddTrait(id)))
        })
    }

    pub(crate) fn destination_surcharge(
        &self,
        actor: SeatId,
        unit: EntityRef,
        site: ZoneId,
    ) -> Option<u32> {
        let catalog = &self.model.catalog;
        if self.board_rule_flags() & RULE_DESTINATION_RULES == 0 {
            return None;
        }
        let source = self.site_card(site)?;
        let rules = catalog
            .destination_rules
            .get(self.card_definition(source)?)?;
        let power = catalog.symbols.res_power_wild?;
        rules.iter().find_map(|rule| {
            rule.modifiers_for_actor(self, source, unit, actor)
                .ok()?
                .into_iter()
                .find_map(|change| match change {
                    VmModifier::PlayCostIncrease { resource, amount } if resource == power => {
                        Some(amount)
                    }
                    _ => None,
                })
        })
    }

    pub(crate) fn restricts_site_action(&self, actor: SeatId, site: ZoneId, action: &str) -> bool {
        let catalog = &self.model.catalog;
        if action == "play_unit"
            && self.zone_kind(site) == catalog.battlefield_kind
            && self.restricts_entry_rule(actor, "play_away_from_base")
        {
            return true;
        }
        if self.board_rule_flags() & RULE_BOARD_TARGET_RESTRICTIONS == 0 {
            return false;
        }
        let Some(target) = self.site_card(site) else {
            return false;
        };
        let legend = catalog
            .legend_kind
            .and_then(|legend| self.zone(legend, Some(actor)))
            .and_then(|zone| self.world.members(zone))
            .into_iter()
            .flatten()
            .filter_map(|&id| self.world.bind_entity(id));
        std::iter::once(target)
            .chain(legend)
            .any(|source| self.restricts_action_on(actor, source, target, action))
    }

    pub(crate) fn charges_for_move(
        &self,
        actor: SeatId,
        site: ZoneId,
    ) -> Result<[(u32, u32); 2], VmError> {
        let catalog = &self.model.catalog;
        let mut amounts = [(0_u32, 0_u32); 2];
        if self.board_rule_flags() & RULE_MOVEMENT_CHARGES == 0 {
            return Ok(amounts);
        }
        for &id in self.world.members(site).unwrap_or_default() {
            let Some(source) = self.world.bind_entity(id) else {
                continue;
            };
            let Some(specs) = self
                .card_definition(source)
                .and_then(|card| catalog.movement_charges.get(card))
            else {
                continue;
            };
            for spec in specs {
                let fees = &mut amounts[usize::from(spec.layer.name == "additional_move_cost")];
                for item in spec.modifiers_for_actor(self, source, source, actor)? {
                    let VmModifier::PlayCostIncrease { resource, amount } = item else {
                        return Err(VmError::Malformed("expected move charge"));
                    };
                    let slot = if Some(resource) == catalog.symbols.res_energy {
                        &mut fees.0
                    } else if Some(resource) == catalog.symbols.res_power_wild {
                        &mut fees.1
                    } else {
                        return Err(VmError::Malformed("unsupported move charge"));
                    };
                    *slot = slot.saturating_add(amount);
                }
            }
        }
        Ok(amounts)
    }

    pub(crate) fn blocks_retreat(&self, actor: SeatId, unit: EntityRef) -> bool {
        let catalog = &self.model.catalog;
        if self.board_rule_flags() & RULE_RETREAT_BLOCKER == 0 {
            return false;
        }
        self.entities_in_zone_mask(catalog.target_restrictions.active_zone_mask())
            .any(|source| {
                self.world
                    .entity(source.entity)
                    .is_some_and(|state| catalog.target_restrictions.contains_key(state.definition))
                    && self.restricts_action_on(actor, source, unit, "move_to_base")
            })
    }

    pub(crate) fn restricts_local_unit_site_action(
        &self,
        actor: SeatId,
        site: ZoneId,
        action: &str,
    ) -> bool {
        let catalog = &self.model.catalog;
        if self.board_rule_flags() & RULE_BOARD_TARGET_RESTRICTIONS == 0 {
            return false;
        }
        let Some(target) = self.site_card(site) else {
            return false;
        };
        let Some(unit) = catalog.symbols.card_type_unit else {
            return false;
        };
        self.world
            .members(site)
            .into_iter()
            .flatten()
            .filter_map(|&id| self.world.bind_entity(id))
            .filter(|&source| self.has_card_type(source, unit) == Some(true))
            .any(|source| self.restricts_action_on(actor, source, target, action))
    }

    fn site_card(&self, site: ZoneId) -> Option<EntityRef> {
        let catalog = &self.model.catalog;
        let association = catalog.site_relation?;
        let storage = self.model.presence_bf_cards_zone(self.world)?;
        self.world
            .members(storage)?
            .iter()
            .filter_map(|&id| self.world.bind_entity(id))
            .find(|&field| self.associated_zone(association, field) == Some(site))
    }

    pub(crate) fn restricts_action_on(
        &self,
        actor: SeatId,
        source: EntityRef,
        target: EntityRef,
        action: &str,
    ) -> bool {
        let catalog = &self.model.catalog;
        if catalog.target_restrictions.is_empty() {
            return false;
        }
        self.card_definition(source)
            .and_then(|definition| catalog.target_restrictions.get(definition))
            .into_iter()
            .flatten()
            .any(
                |spec| match spec.modifiers_for_actor(self, source, target, actor) {
                    Ok(modifiers) => modifiers.into_iter().any(|modifier| {
                        if let VmModifier::Restriction(reference) = modifier {
                            return tcg_ir::static_spec::unconditional_action_restriction(
                                catalog.pack,
                                reference,
                            )
                            .is_ok_and(|value| {
                                value.is_some_and(|restriction| restriction.name == action)
                            });
                        }
                        false
                    }),
                    Err(_) => false,
                },
            )
    }

    /// Match a live intrinsic rule without re-entering derived trait evaluation.
    pub(crate) fn controls_trait(&self, actor: SeatId, name: &str) -> bool {
        if self.board_rule_flags() & RULE_SELF_TRAITS == 0 {
            return false;
        }
        let catalog = &self.model.catalog;
        let Some(id) = catalog.symbol_lookup.get("trait", name) else {
            return false;
        };
        self.public_permanents().any(|object| {
            self.controller(object) == Some(actor) && self.has_self_trait_id(object, id)
        })
    }

    pub(crate) fn permits_name(&self, actor: SeatId, source: EntityRef) -> bool {
        if self.services.facts.named_plays.is_empty() {
            return true;
        }
        let Some(def) = self.card_definition(source) else {
            return false;
        };
        let cards = &self.model.catalog.pack.cards;
        let key = cards[def.0 as usize].name_key;
        !self
            .services
            .facts
            .named_plays
            .iter()
            .any(|(&provider, &(named, zone))| {
                cards[named.0 as usize].name_key == key
                    && self.entity_zone(provider).and_then(|z| self.zone_kind(z)) == Some(zone)
                    && self.controller(provider).is_some_and(|seat| seat != actor)
            })
    }

    pub(crate) fn has_self_trait(&self, entity: EntityRef, name: &str) -> bool {
        let catalog = &self.model.catalog;
        if catalog.self_traits.is_empty() {
            return false;
        }
        let Some(id) = catalog.symbol_lookup.get("trait", name) else {
            return false;
        };
        self.has_self_trait_id(entity, id)
    }

    pub(crate) fn has_self_trait_id(&self, entity: EntityRef, id: u32) -> bool {
        let catalog = &self.model.catalog;
        if catalog.self_traits.is_empty() {
            return false;
        }
        self.card_definition(entity).is_some_and(|card| {
            self.text_definitions(entity, card)
                .filter_map(|def| catalog.self_traits.get(def))
                .flatten()
                .any(|rule| {
                    rule.modifiers_for(self, entity, entity)
                        .is_ok_and(|changes| changes.contains(&VmModifier::AddTrait(id)))
                })
        })
    }

    pub(crate) fn first_activation_rebate(
        &self,
        actor: SeatId,
        source: EntityRef,
    ) -> Result<u32, VmError> {
        if self.services.facts.activated_gear[usize::from(actor.index())] {
            return Ok(0);
        }
        let catalog = &self.model.catalog;
        if self.board_rule_flags() & RULE_OPTIONAL_COST_RULES == 0 {
            return Ok(0);
        }
        let energy = catalog.symbols.res_energy;
        let mut amount = 0u32;
        for field in self.services.facts.site_controllers.keys().copied() {
            let Some(rules) = self
                .card_definition(field)
                .and_then(|d| catalog.optional_cost_rules.get(d))
            else {
                continue;
            };
            for spec in rules
                .iter()
                .filter(|s| s.layer.name == "activation_cost_policy")
            {
                for change in spec.modifiers_for_actor(self, field, source, actor)? {
                    if let VmModifier::PlayCostDiscount {
                        resource,
                        discount,
                        first_matching_play_each_turn: true,
                        ..
                    } = change
                        && Some(resource) == energy
                    {
                        amount = amount.saturating_add(discount.amount);
                    }
                }
            }
        }
        Ok(amount)
    }

    pub(crate) fn active_traits(&self, entity: EntityRef) -> Option<u128> {
        let mut traits = self.model.card(self.card_definition(entity)?)?.traits;
        if !self.services.facts.traits.is_empty() {
            for trait_id in self.model.catalog.traits.iter() {
                if let Some(&active) = self.services.facts.traits.get(&(entity, trait_id)) {
                    let bit = 1_u128.checked_shl(trait_id)?;
                    if active {
                        traits |= bit;
                    } else {
                        traits &= !bit;
                    }
                }
            }
        }
        Some(traits)
    }

    pub fn printed_domains(&self, entity: EntityRef) -> Option<&[&'p str]> {
        self.model
            .card(self.card_definition(entity)?)
            .map(|card| card.domains.as_slice())
    }

    pub(crate) fn printed_stat(&self, entity: EntityRef, stat: u32) -> Option<i32> {
        let definition = self.card_definition(entity)?;
        let card = self.model.card(definition)?;
        if card.stats & (1_u16.checked_shl(stat)?) == 0 {
            return None;
        }
        card.base.stats.get(stat as usize).copied()
    }

    pub fn effective(&self, entity: EntityRef) -> Option<DerivedEntity> {
        let mut entry = self.with_self_stats(entity)?;
        for (keyword, _) in self.live_keywords(entity, entry)? {
            entry.keywords = entry.keywords.with(u8::try_from(keyword).ok()?, true)?;
        }
        Some(entry)
    }

    fn with_self_stats(&self, entity: EntityRef) -> Option<DerivedEntity> {
        self.with_stat_reductions(entity, |_, _| {})
    }

    pub(crate) fn with_stat_reductions(
        &self,
        entity: EntityRef,
        reduction: impl FnMut(EntityRef, i32),
    ) -> Option<DerivedEntity> {
        let mut entry = self.model.derived(self.world, entity)?;
        if let Some(&bonus) = self.services.facts.combat_might_bonuses.get(&entity) {
            let might = self.model.catalog.combat.might_index()?;
            entry.stats[might] = entry.stats[might].checked_add(bonus)?;
        }
        if self.self_layers {
            let board_flags = self.board_rule_flags();
            if (board_flags & RULE_SELF_STATS) != 0 && !self.model.catalog.self_stats.is_empty() {
                let lower = Self {
                    self_layers: false,
                    ..*self
                };
                for spec in self
                    .text_definitions(entity, entry.definition)
                    .filter_map(|id| self.model.catalog.self_stats.get(id))
                    .flatten()
                {
                    for modifier in spec.modifiers_for(&lower, entity, entity).ok()? {
                        match modifier {
                            VmModifier::SetStat { stat, amount } => {
                                *entry.stats.get_mut(stat as usize)? = amount
                            }
                            VmModifier::AddStat { stat, amount } => {
                                let value = entry.stats.get_mut(stat as usize)?;
                                *value = value.checked_add(amount)?;
                            }
                            VmModifier::MultiplyStat { stat, amount } => {
                                let value = entry.stats.get_mut(stat as usize)?;
                                *value = value.checked_mul(amount)?;
                            }
                            _ => return None,
                        }
                    }
                }
            }
            if (board_flags & (RULE_UNIT_STATS | RULE_COMBAT_STATS)) != 0 {
                let lower = Self {
                    self_layers: false,
                    ..*self
                };
                if (board_flags & RULE_UNIT_STATS) != 0 {
                    lower.apply_unit_stats(entity, &mut entry, reduction)?;
                }
                if (board_flags & RULE_COMBAT_STATS) != 0 {
                    lower.add_combat_stats(entity, &mut entry)?;
                }
            }
        }
        Some(entry)
    }

    fn live_keywords(&self, entity: EntityRef, entry: DerivedEntity) -> Option<Vec<(u32, u32)>> {
        let mut result = Vec::new();
        let catalog = &self.model.catalog;
        let board_flags = self.board_rule_flags();
        if self.self_layers
            && (board_flags & RULE_SELF_KEYWORDS) != 0
            && !catalog.self_keywords.is_empty()
        {
            let lower = Self {
                self_layers: false,
                ..*self
            };
            for spec in self
                .text_definitions(entity, entry.definition)
                .filter_map(|id| catalog.self_keywords.get(id))
                .flatten()
            {
                for modifier in spec.modifiers_for(&lower, entity, entity).ok()? {
                    let VmModifier::AddKeyword { keyword, argument } = modifier else {
                        return None;
                    };
                    result.push((keyword, u32::try_from(argument.unwrap_or(1)).ok()?));
                }
            }
        }
        if self.self_layers
            && (board_flags & (RULE_LOCAL_KEYWORDS | RULE_SITE_KEYWORDS | RULE_LEGEND_KEYWORDS))
                != 0
            && !catalog.local_keyword_zones.is_empty()
        {
            self.add_local_keywords(entity, entry.controller, &mut result)?;
        }
        if self.self_layers
            && (board_flags & RULE_UNIT_KEYWORDS) != 0
            && self
                .entity_zone(entity)
                .and_then(|zone| self.zone_kind(zone))
                .is_some_and(|kind| {
                    [catalog.base_kind, catalog.battlefield_kind].contains(&Some(kind))
                })
        {
            let lower = Self {
                self_layers: false,
                ..*self
            };
            for source in lower.public_permanents() {
                for rule in lower
                    .text_definitions(source, lower.card_definition(source)?)
                    .filter_map(|id| catalog.unit_keywords.get(id))
                    .flatten()
                {
                    for modifier in rule.modifiers_for(&lower, source, entity).ok()? {
                        let VmModifier::AddKeyword { keyword, argument } = modifier else {
                            return None;
                        };
                        result.push((keyword, u32::try_from(argument.unwrap_or(1)).ok()?));
                    }
                }
            }
        }
        if !self.services.facts.keyword_grants.is_empty() {
            let zone = self
                .entity_zone(entity)
                .and_then(|zone| self.zone_kind(zone))?;
            for grant in self
                .services
                .facts
                .keyword_grants
                .iter()
                .filter(|grant| grant.target == entity)
            {
                if grant.zone_kinds.contains(&zone) && entry.types & (1 << grant.card_type) != 0 {
                    result.push((grant.keyword, grant.amount));
                }
            }
        }
        // The granted ability reads the current Shield, including grants made
        // later. Sum this layer directly to avoid re-entering live_keywords.
        if let Some(&copies) = self.services.facts.assault_from_shield.get(&entity) {
            let shield = catalog.symbols.kw_shield?;
            let printed = catalog
                .combat
                .printed_amount(entry.definition, shield)?
                .checked_add(self.copied_keyword_amount(entity, shield)?)?;
            let value = result
                .iter()
                .filter(|&&(id, _)| id == shield)
                .try_fold(printed, |total, &(_, n)| total.checked_add(n))?;
            if value > 0 {
                let assault = catalog.symbols.kw_assault?;
                result.push((assault, value.checked_mul(copies)?));
            }
        }
        Some(result)
    }

    fn has_live_keyword(
        &self,
        entity: EntityRef,
        definition: CardDefId,
        controller: SeatId,
        types: u128,
        target_keyword: u32,
    ) -> Option<bool> {
        let catalog = &self.model.catalog;
        if self
            .services
            .facts
            .assault_from_shield
            .contains_key(&entity)
            && catalog.symbols.kw_assault == Some(target_keyword)
        {
            let entry = self.model.derived(self.world, entity)?;
            return Some(
                self.live_keywords(entity, entry)?
                    .into_iter()
                    .any(|(id, _)| id == target_keyword),
            );
        }
        if !self.services.facts.keyword_grants.is_empty() {
            let zone = self
                .entity_zone(entity)
                .and_then(|zone| self.zone_kind(zone))?;
            for grant in self
                .services
                .facts
                .keyword_grants
                .iter()
                .filter(|grant| grant.target == entity && grant.keyword == target_keyword)
            {
                if grant.zone_kinds.contains(&zone) && types & (1 << grant.card_type) != 0 {
                    return Some(true);
                }
            }
        }
        if !self.self_layers {
            return Some(false);
        }
        let board_flags = self.board_rule_flags();
        if (board_flags & RULE_SELF_KEYWORDS) != 0 && !catalog.self_keywords.is_empty() {
            let lower = Self {
                self_layers: false,
                ..*self
            };
            for spec in self
                .text_definitions(entity, definition)
                .filter_map(|id| catalog.self_keywords.get(id))
                .flatten()
            {
                for modifier in spec.modifiers_for(&lower, entity, entity).ok()? {
                    let VmModifier::AddKeyword { keyword, argument } = modifier else {
                        return None;
                    };
                    let _ = u32::try_from(argument.unwrap_or(1)).ok()?;
                    if keyword == target_keyword {
                        return Some(true);
                    }
                }
            }
        }
        if (board_flags & (RULE_LOCAL_KEYWORDS | RULE_SITE_KEYWORDS | RULE_LEGEND_KEYWORDS)) != 0
            && !catalog.local_keyword_zones.is_empty()
        {
            let zone = self.entity_zone(entity)?;
            let kind = self.zone_kind(zone)?;
            if catalog.local_keyword_zones.contains(kind) {
                let lower = Self {
                    self_layers: false,
                    ..*self
                };
                let local = self
                    .world
                    .members(zone)?
                    .iter()
                    .filter_map(|&id| self.world.bind_entity(id))
                    .map(|source| (source, &catalog.local_keywords));
                let battlefield = if (board_flags & RULE_SITE_KEYWORDS) != 0
                    && catalog.battlefield_kind == Some(kind)
                {
                    self.site_card(zone)
                } else {
                    None
                };
                let legend = catalog
                    .legend_kind
                    .filter(|_| (board_flags & RULE_LEGEND_KEYWORDS) != 0)
                    .and_then(|kind| self.zone(kind, Some(controller)))
                    .and_then(|zone| self.world.members(zone))
                    .into_iter()
                    .flatten()
                    .filter_map(|&id| self.world.bind_entity(id))
                    .map(|source| (source, &catalog.legend_keywords));
                let sources = local
                    .chain(battlefield.map(|site| (site, &catalog.site_keywords)))
                    .chain(legend);
                for (source, rules) in sources {
                    let Some(declarations) = rules.get(lower.card_definition(source)?) else {
                        continue;
                    };
                    let actor = lower.controller(source).unwrap_or(controller);
                    for spec in declarations {
                        for modifier in spec
                            .modifiers_for_actor(&lower, source, entity, actor)
                            .ok()?
                        {
                            let VmModifier::AddKeyword { keyword, argument } = modifier else {
                                return None;
                            };
                            let _ = u32::try_from(argument.unwrap_or(1)).ok()?;
                            if keyword == target_keyword {
                                return Some(true);
                            }
                        }
                    }
                }
            }
        }
        if (board_flags & RULE_UNIT_KEYWORDS) != 0
            && self
                .entity_zone(entity)
                .and_then(|zone| self.zone_kind(zone))
                .is_some_and(|kind| {
                    [catalog.base_kind, catalog.battlefield_kind].contains(&Some(kind))
                })
        {
            let lower = Self {
                self_layers: false,
                ..*self
            };
            for source in lower.public_permanents() {
                for rule in lower
                    .text_definitions(source, lower.card_definition(source)?)
                    .filter_map(|id| catalog.unit_keywords.get(id))
                    .flatten()
                {
                    for modifier in rule.modifiers_for(&lower, source, entity).ok()? {
                        let VmModifier::AddKeyword { keyword, argument } = modifier else {
                            return None;
                        };
                        let _ = u32::try_from(argument.unwrap_or(1)).ok()?;
                        if keyword == target_keyword {
                            return Some(true);
                        }
                    }
                }
            }
        }
        Some(false)
    }

    fn add_local_keywords(
        &self,
        target: EntityRef,
        controller: SeatId,
        result: &mut Vec<(u32, u32)>,
    ) -> Option<()> {
        let zone = self.entity_zone(target)?;
        let kind = self.zone_kind(zone)?;
        let catalog = &self.model.catalog;
        if !catalog.local_keyword_zones.contains(kind) {
            return Some(());
        }
        let lower = Self {
            self_layers: false,
            ..*self
        };
        let local = self
            .world
            .members(zone)?
            .iter()
            .filter_map(|&id| self.world.bind_entity(id))
            .map(|source| (source, &catalog.local_keywords));
        let battlefield =
            if !catalog.site_keywords.is_empty() && catalog.battlefield_kind == Some(kind) {
                self.site_card(zone)
            } else {
                None
            };
        let legend = catalog
            .legend_kind
            .filter(|_| !catalog.legend_keywords.is_empty())
            .and_then(|kind| self.zone(kind, Some(controller)))
            .and_then(|zone| self.world.members(zone))
            .into_iter()
            .flatten()
            .filter_map(|&id| self.world.bind_entity(id))
            .map(|source| (source, &catalog.legend_keywords));
        let sources = local
            .chain(battlefield.map(|site| (site, &catalog.site_keywords)))
            .chain(legend);
        for (source, rules) in sources {
            let Some(declarations) = rules.get(lower.card_definition(source)?) else {
                continue;
            };
            let actor = lower.controller(source).unwrap_or(controller);
            for spec in declarations {
                for modifier in spec
                    .modifiers_for_actor(&lower, source, target, actor)
                    .ok()?
                {
                    let VmModifier::AddKeyword { keyword, argument } = modifier else {
                        return None;
                    };
                    result.push((keyword, u32::try_from(argument.unwrap_or(1)).ok()?));
                }
            }
        }
        Some(())
    }

    fn copied_keyword_amount(&self, entity: EntityRef, keyword: u32) -> Option<u32> {
        let mut copied = 0u32;
        if self.services.facts.text_copies.is_empty() {
            return Some(0);
        }
        let catalog = &self.model.catalog;
        for grant in self.text_copies(entity) {
            if !self
                .model
                .printed_keywords(grant.definition)?
                .contains(u8::try_from(keyword).ok()?)
            {
                continue;
            }
            let pack = catalog.pack;
            let amount = if catalog.symbols.kw_deflect == Some(keyword) {
                u32::from(crate::spells::printed_deflect(
                    pack,
                    pack.cards.get(grant.definition.0 as usize)?,
                )?)
            } else if catalog.symbols.kw_hunt == Some(keyword) {
                u32::from(
                    crate::scoring::HuntRules::from_pack(pack)
                        .ok()?
                        .printed_amount(pack, grant.definition)
                        .ok()?,
                )
            } else {
                catalog.combat.printed_amount(grant.definition, keyword)?
            };
            copied = copied.checked_add(amount)?;
        }
        Some(copied)
    }

    pub(crate) fn extra_keyword_amount(&self, entity: EntityRef, keyword: u32) -> Option<u32> {
        const KEYWORD_RULES: u64 = RULE_SELF_KEYWORDS
            | RULE_LOCAL_KEYWORDS
            | RULE_SITE_KEYWORDS
            | RULE_LEGEND_KEYWORDS
            | RULE_UNIT_KEYWORDS;
        if self.services.facts.text_copies.is_empty()
            && self.services.facts.keyword_grants.is_empty()
            && self.services.facts.assault_from_shield.is_empty()
            && (!self.self_layers || (self.board_rule_flags() & KEYWORD_RULES) == 0)
        {
            let state = self.world.resolve_entity(entity)?;
            self.model.card(state.definition)?;
            return Some(0);
        }
        let entry = self.model.derived(self.world, entity)?;
        let copied = self.copied_keyword_amount(entity, keyword)?;
        self.live_keywords(entity, entry)?
            .into_iter()
            .filter(|&(id, _)| id == keyword)
            .try_fold(copied, |sum, (_, amount)| sum.checked_add(amount))
    }

    /// A battlefield can waive the entire declaration's surcharge without
    /// removing any keywords or changing subsequent declarations.
    pub(crate) fn waives_deflect(&self, target: EntityRef) -> bool {
        if self.board_rule_flags() & RULE_BOARD_TARGET_RESTRICTIONS == 0 {
            return false;
        }
        let Some(site) = self.entity_zone(target) else {
            return false;
        };
        if self.model.catalog.battlefield_kind != self.zone_kind(site) {
            return false;
        }
        self.site_card(site).is_some_and(|field| {
            self.controller(target).is_some_and(|actor| {
                self.restricts_action_on(actor, field, target, "charge_deflect")
            })
        })
    }

    pub(crate) fn effective_deflect(&self, entity: EntityRef, keyword: u32) -> Option<u16> {
        if self.waives_deflect(entity) {
            return Some(0);
        }
        let extra = u16::try_from(self.extra_keyword_amount(entity, keyword)?).ok()?;
        if extra == 0 {
            return None;
        }
        let pack = self.model.catalog.pack;
        let actual = self.model.derived(self.world, entity)?;
        let def = pack.cards.get(actual.definition.0 as usize)?;
        let printed = if actual.keywords.contains(u8::try_from(keyword).ok()?) {
            crate::spells::printed_deflect(pack, def).unwrap_or_default()
        } else {
            0
        };
        printed.checked_add(extra)
    }
}

impl ExprHost for BoardView<'_, '_> {
    fn entities(&self) -> Vec<EntityRef> {
        self.world
            .entities()
            .map(|(entity, state)| EntityRef {
                entity,
                incarnation: state.incarnation,
            })
            .collect()
    }

    fn is_live(&self, entity: EntityRef) -> bool {
        self.world.resolve_entity(entity).is_some()
    }

    fn visit_entities(
        &self,
        zone_kind_mask: u128,
        ordered: bool,
        visit: &mut dyn FnMut(EntityRef) -> bool,
    ) {
        if zone_kind_mask != u128::MAX && self.staged_origin.is_none() {
            if zone_kind_mask == 0 {
                return;
            }
            let zone_count = self.world.zone_count();
            let mut matching_zones = [ZoneId(0); 12];
            let mut num_zones = 0usize;
            for raw in 0..zone_count {
                let zone = ZoneId(raw);
                if self.world.zone(zone).is_some_and(|spec| {
                    let k = u32::from(spec.kind);
                    k < 128 && (zone_kind_mask & (1u128 << k)) != 0
                }) && let Some(members) = self.world.members(zone)
                    && !members.is_empty()
                {
                    if num_zones < matching_zones.len() {
                        matching_zones[num_zones] = zone;
                        num_zones += 1;
                    } else {
                        num_zones = usize::MAX;
                        break;
                    }
                }
            }
            if num_zones == 0 {
                return;
            }
            if num_zones != usize::MAX {
                if !ordered || num_zones == 1 {
                    let zone_slice = &matching_zones[..num_zones];
                    if !ordered {
                        for &zone in zone_slice {
                            for &id in self.world.members(zone).unwrap_or_default() {
                                if let Some(entity) = self.world.bind_entity(id)
                                    && !visit(entity)
                                {
                                    return;
                                }
                            }
                        }
                        return;
                    }
                    // Single zone with ordered=true: sort its members by EntityId.0.
                    let members = self.world.members(zone_slice[0]).unwrap_or_default();
                    if members.len() <= 32 {
                        let mut buf = [EntityRef {
                            entity: tcg_core::EntityId(0),
                            incarnation: tcg_core::Incarnation(0),
                        }; 32];
                        let mut n = 0;
                        for &id in members {
                            if let Some(entity) = self.world.bind_entity(id) {
                                buf[n] = entity;
                                n += 1;
                            }
                        }
                        buf[..n].sort_unstable_by_key(|e| e.entity.0);
                        for &entity in &buf[..n] {
                            if !visit(entity) {
                                return;
                            }
                        }
                        return;
                    }
                } else {
                    let mut buf = [EntityRef {
                        entity: tcg_core::EntityId(0),
                        incarnation: tcg_core::Incarnation(0),
                    }; 32];
                    let mut n = 0;
                    let mut overflow = false;
                    for &zone in &matching_zones[..num_zones] {
                        for &id in self.world.members(zone).unwrap_or_default() {
                            if let Some(entity) = self.world.bind_entity(id) {
                                if n < buf.len() {
                                    buf[n] = entity;
                                    n += 1;
                                } else {
                                    overflow = true;
                                    break;
                                }
                            }
                        }
                        if overflow {
                            break;
                        }
                    }
                    if !overflow {
                        buf[..n].sort_unstable_by_key(|e| e.entity.0);
                        for &entity in &buf[..n] {
                            if !visit(entity) {
                                return;
                            }
                        }
                        return;
                    }
                }
            }
        }
        for (entity, state) in self.world.entities() {
            if !visit(EntityRef {
                entity,
                incarnation: state.incarnation,
            }) {
                break;
            }
        }
    }

    fn visit_zone_members(
        &self,
        zone: ZoneId,
        visit: &mut dyn FnMut(EntityRef) -> bool,
    ) -> Option<()> {
        for &id in self.world.members(zone)? {
            let entity = self.world.bind_entity(id)?;
            if !visit(entity) {
                break;
            }
        }
        Some(())
    }

    fn same_allocation(&self, candidate: EntityRef, earlier: EntityRef) -> bool {
        self.world.same_object(candidate, earlier)
    }

    #[inline]
    fn card_definition(&self, entity: EntityRef) -> Option<CardDefId> {
        if self.model.op_mask.get() & OP_COPY == 0 {
            let state = self.world.resolve_entity(entity)?;
            self.model.card(state.definition)?;
            return Some(state.definition);
        }
        self.model
            .derived(self.world, entity)
            .map(|card| card.definition)
    }

    fn entity_zone(&self, entity: EntityRef) -> Option<ZoneId> {
        self.world.resolve_entity(entity)?;
        if let Some((source, zone)) = self.staged_origin
            && entity == source
        {
            return Some(zone);
        }
        self.world
            .locate(entity.entity)
            .map(|location| location.zone)
    }

    #[inline]
    fn zone(&self, kind: u32, owner: Option<SeatId>) -> Option<ZoneId> {
        if (kind as usize) < ZONE_TABLE_KINDS {
            let owner_slot = match owner {
                Some(seat) if seat.index() < 2 => usize::from(seat.index()),
                None => 2,
                _ => usize::MAX,
            };
            if owner_slot < 3 {
                let entry = self
                    .model
                    .presence_zone(self.world, kind as usize, owner_slot);
                return entry.filter(|&id| id != AMBIGUOUS_ZONE);
            }
        }
        let mut matches = (0..self.world.zone_count()).map(ZoneId).filter(|&id| {
            self.world
                .zone(id)
                .is_some_and(|zone| u32::from(zone.kind) == kind && zone.owner == owner)
        });
        let first = matches.next()?;
        matches.next().is_none().then_some(first)
    }

    fn zone_kind(&self, zone: ZoneId) -> Option<u32> {
        self.world.zone(zone).map(|zone| u32::from(zone.kind))
    }

    fn associated_zone(&self, relation: u32, entity: EntityRef) -> Option<ZoneId> {
        self.world.resolve_entity(entity)?;
        let zone = *self.services.facts.associated.get(&(entity, relation))?;
        self.world.zone(zone).map(|_| zone)
    }

    fn orientation(&self, entity: EntityRef) -> Option<Orientation> {
        match self.world.resolve_entity(entity)?.orientation {
            READY => Some(Orientation::Ready),
            EXHAUSTED => Some(Orientation::Exhausted),
            crate::hidden::FACE_DOWN => Some(Orientation::FaceDown),
            crate::hidden::FACE_UP => Some(Orientation::FaceUp),
            _ => None,
        }
    }

    fn zone_members(&self, zone: ZoneId) -> Option<Vec<EntityRef>> {
        self.world
            .members(zone)?
            .iter()
            .map(|&id| self.world.bind_entity(id))
            .collect()
    }

    fn owner(&self, entity: EntityRef) -> Option<SeatId> {
        self.world.resolve_entity(entity).map(|state| state.owner)
    }

    #[inline]
    fn controller(&self, entity: EntityRef) -> Option<SeatId> {
        if let Some(controller) = self.services.facts.site_controllers.get(&entity) {
            self.world.resolve_entity(entity)?;
            return *controller;
        }
        if self.model.op_mask.get() & OP_CONTROL == 0 {
            let state = self.world.resolve_entity(entity)?;
            self.model.card(state.definition)?;
            return Some(state.controller);
        }
        self.model
            .derived(self.world, entity)
            .map(|card| card.controller)
    }

    fn allows_target(&self, actor: SeatId, source: EntityRef, target: EntityRef) -> bool {
        let catalog = &self.model.catalog;
        if !self.services.facts.temporary_target_protection.is_empty()
            && self
                .services
                .facts
                .temporary_target_protection
                .contains(&target)
            && self.controller(target).and_then(|seat| self.opponent(seat)) == Some(actor)
            && let Some(kind) = self
                .entity_zone(target)
                .and_then(|zone| self.zone_kind(zone))
            && (catalog.base_kind == Some(kind) || catalog.battlefield_kind == Some(kind))
        {
            return false;
        }
        let flags = self.board_rule_flags();
        if (flags & RULE_TARGET_RESTRICTIONS) == 0 {
            return true;
        }
        if (flags & RULE_BOARD_TARGET_RESTRICTIONS) == 0 {
            let in_public = self
                .entity_zone(target)
                .and_then(|z| self.zone_kind(z))
                .is_some_and(|k| k < 128 && (catalog.public_zone_mask & (1u128 << k)) != 0);
            if in_public {
                return true;
            }
        }
        let restrictions = &catalog.target_restrictions;
        let permits = |provider| {
            self.card_definition(provider).is_none_or(|definition| {
                self.text_definitions(provider, definition)
                    .filter_map(|id| restrictions.get(id))
                    .flatten()
                    .all(|spec| {
                        matches!(
                            spec.prohibits_target(self, provider, actor, source, target),
                            Ok(false)
                        )
                    })
            })
        };
        restrictions.is_empty()
            || (permits(target)
                && self
                    .entity_zone(target)
                    .and_then(|zone| self.world.members(zone))
                    .into_iter()
                    .flatten()
                    .filter_map(|&id| self.world.bind_entity(id))
                    .filter(|&provider| provider != target)
                    .all(permits))
    }

    fn controlled_by(&self, entity: EntityRef, player: SeatId) -> Option<bool> {
        if let Some(controller) = self.services.facts.site_controllers.get(&entity) {
            self.world.resolve_entity(entity)?;
            return Some(*controller == Some(player));
        }
        self.controller(entity)
            .map(|controller| controller == player)
    }

    fn opponent(&self, player: SeatId) -> Option<SeatId> {
        (self.world.seat_count() == 2 && player.index() < 2)
            .then(|| SeatId::new(player.index() ^ 1))
            .flatten()
    }

    fn active_player(&self) -> Option<SeatId> {
        self.services.history.active_player()
    }

    fn derived_stat(&self, entity: EntityRef, stat: u32) -> Option<i32> {
        if self.model.catalog.combat.combat_might == Some(stat) {
            let (site, attacker) = self.services.facts.combat_site?;
            return (self.entity_zone(entity) == Some(site))
                .then(|| self.combat_might(entity, attacker))?
                .and_then(|amount| i32::try_from(amount).ok());
        }
        if !self.model.catalog.stats.contains(stat) {
            return None;
        }
        if let Some((target, index, value)) = self.partial_might
            && target == entity
            && index == stat as usize
        {
            return Some(value);
        }
        if self.services.facts.combat_might_bonuses.is_empty()
            && (!self.self_layers
                || (self.board_rule_flags()
                    & (RULE_SELF_STATS | RULE_UNIT_STATS | RULE_COMBAT_STATS))
                    == 0)
            && ((self.model.op_mask.get()
                & (OP_COPY
                    | OP_STATS
                    | if self.model.catalog.symbols.stat_might == Some(stat) {
                        OP_TYPES
                    } else {
                        0
                    }))
                == 0
                || !self.model.has_derived_rule_for(entity.entity))
        {
            let state = self.world.resolve_entity(entity)?;
            let card = self.model.card(state.definition)?;
            let value = card.base.stats[stat as usize];
            return (card.stats & (1 << stat) != 0
                || value != 0
                || self.services.facts.runtime_stats.contains(&(entity, stat)))
            .then_some(value);
        }
        let effective = self.with_self_stats(entity)?;
        let card = self.model.card(effective.definition)?;
        let value = effective.stats[stat as usize];
        let is_unit_might = self.model.catalog.symbols.stat_might == Some(stat)
            && self
                .model
                .catalog
                .symbols
                .card_type_unit
                .is_some_and(|unit| effective.types & (1u128 << unit) != 0);
        (card.stats & (1 << stat) != 0
            || value != 0
            || is_unit_might
            || self.services.facts.runtime_stats.contains(&(entity, stat)))
        .then_some(value)
    }

    fn counter_at_snapshot(
        &self,
        snapshot: &tcg_core::events::LkiSnapshot,
        counter: u32,
    ) -> Option<i32> {
        // A casualty has left play. Its live restrictions may already be gone.
        if let Some((stunned, mask)) = self.model.catalog.stunned
            && counter == stunned
        {
            return snapshot
                .derived
                .map(|state| i32::from(state.restrictions & mask != 0));
        }
        self.counter(snapshot.entity, counter)
    }

    fn counter(&self, entity: EntityRef, counter: u32) -> Option<i32> {
        if counter < 128 && (self.model.catalog.special_counters_mask & (1u128 << counter)) == 0 {
            self.world.resolve_entity(entity)?;
            return self.model.catalog.counters.contains(counter).then(|| {
                if self.services.facts.counters.is_empty() {
                    0
                } else {
                    self.services
                        .facts
                        .counters
                        .get(&(entity, counter))
                        .copied()
                        .unwrap_or(0)
                }
            });
        }
        if self.model.catalog.chosen_champion == Some(counter) {
            let owner = self.owner(entity)?;
            let card = self
                .model
                .catalog
                .pack
                .cards
                .get(self.card_definition(entity)?.0 as usize)?;
            let chosen = self.services.facts.chosen_champions[usize::from(owner.index())];
            return Some(i32::from(chosen == Some(card.name_key.to_native())));
        }
        if self.model.catalog.moves_this_turn == Some(counter) {
            return Some(self.services.history.move_count(entity));
        }
        if self.model.catalog.combat.local_damage_bonus == Some(counter) {
            return self.local_damage_bonus(entity);
        }
        if self.model.catalog.shield_value == Some(counter) {
            let keyword = self.model.catalog.symbols.kw_shield?;
            let printed = self
                .model
                .catalog
                .combat
                .printed_amount(self.card_definition(entity)?, keyword)?;
            let amount = printed.checked_add(self.extra_keyword_amount(entity, keyword)?)?;
            return i32::try_from(amount).ok();
        }
        if self.model.catalog.assault_value == Some(counter) {
            let keyword = self.model.catalog.symbols.kw_assault?;
            let printed = self
                .model
                .catalog
                .combat
                .printed_amount(self.card_definition(entity)?, keyword)?;
            let amount = printed.checked_add(self.extra_keyword_amount(entity, keyword)?)?;
            return i32::try_from(amount).ok();
        }
        if self.model.catalog.hunt_value == Some(counter) {
            let keyword = self.model.catalog.symbols.kw_hunt?;
            let printed = self
                .model
                .catalog
                .combat
                .printed_amount(self.card_definition(entity)?, keyword)?;
            let amount = printed.checked_add(self.extra_keyword_amount(entity, keyword)?)?;
            return i32::try_from(amount).ok();
        }
        if self.model.catalog.deflect_value == Some(counter) {
            let keyword = self.model.catalog.symbols.kw_deflect?;
            let total = self.effective_deflect(entity, keyword).or_else(|| {
                let actual = self.model.derived(self.world, entity)?;
                actual
                    .keywords
                    .contains(u8::try_from(keyword).ok()?)
                    .then(|| {
                        let def = self
                            .model
                            .catalog
                            .pack
                            .cards
                            .get(actual.definition.0 as usize)?;
                        crate::spells::printed_deflect(self.model.catalog.pack, def)
                    })
                    .flatten()
            });
            return Some(i32::from(total.unwrap_or(0)));
        }
        if self.model.catalog.spell_damage_count_this_turn == Some(counter) {
            let count = self
                .services
                .facts
                .spell_damage_counts
                .get(&entity.entity)
                .copied()
                .unwrap_or(0);
            return Some(i32::try_from(count).unwrap_or(i32::MAX));
        }
        if self.link_snapshot == Some(entity)
            && self.model.catalog.combat.in_combat == Some(counter)
            && let Some(in_combat) = self.combat_snapshot
        {
            return Some(i32::from(in_combat));
        }
        if self.model.catalog.fury_threat == Some(counter) {
            return self.enemy_fury_threat(entity).map(i32::from);
        }
        if let Some((stunned, mask)) = self.model.catalog.stunned
            && stunned == counter
        {
            if (self.model.op_mask.get() & (OP_COPY | OP_RESTRICTIONS)) == 0 {
                let state = self.world.resolve_entity(entity)?;
                let card = self.model.card(state.definition)?;
                return Some(i32::from(card.base.restrictions & mask != 0));
            }
            return self
                .model
                .derived(self.world, entity)
                .map(|state| i32::from(state.restrictions & mask != 0));
        }
        if self.model.catalog.equipped == Some(counter) {
            return Some(i32::from(self.attachments_for(entity).next().is_some()));
        }
        if self.model.catalog.attached_this_turn == Some(counter) {
            return self
                .is_live(entity)
                .then(|| i32::from(self.services.facts.attached_this_turn.contains(&entity)));
        }
        if self.model.catalog.in_showdown == Some(counter) {
            return Some(i32::from(
                self.services.facts.showdown_site == Some(self.entity_zone(entity)?),
            ));
        }
        if self.model.catalog.combat.in_combat == Some(counter) {
            let zone = self.entity_zone(entity)?;
            return Some(i32::from(
                self.services
                    .facts
                    .combat_site
                    .is_some_and(|(site, _)| site == zone),
            ));
        }
        if self.model.catalog.combat.defending_alone == Some(counter) {
            return self.defends_alone(entity);
        }
        if self.model.catalog.combat.attacking == Some(counter) {
            let (location, controller) = (self.entity_zone(entity)?, self.controller(entity)?);
            return Some(i32::from(
                self.services.facts.is_attacking(controller, location),
            ));
        }
        if self.model.catalog.combat.attacking_excess == Some(counter) {
            return i32::try_from(self.services.facts.attacking_excess).ok();
        }
        self.world.resolve_entity(entity)?;
        self.model.catalog.counters.contains(counter).then(|| {
            self.services
                .facts
                .counters
                .get(&(entity, counter))
                .copied()
                .unwrap_or(0)
        })
    }

    fn resource_amount(&self, player: SeatId, resource: u32) -> Option<u32> {
        if let Some(readings) = self.play_snapshot
            && self
                .model
                .catalog
                .experience
                .is_some_and(|id| u32::from(id.0) == resource)
        {
            return readings.get(usize::from(player.index()))?.experience;
        }
        if player.index() >= self.world.seat_count()
            || !self.model.catalog.resources.contains(resource)
        {
            return None;
        }
        self.services
            .resources?
            .amount(player, ResourceId(u8::try_from(resource).ok()?))
    }

    fn entity_event_this_turn(&self, entity: EntityRef, event: u32) -> Option<bool> {
        self.world.resolve_entity(entity)?;
        Some(
            self.services
                .facts
                .unit_events_this_turn
                .contains(&(entity, event)),
        )
    }

    fn player_metric(&self, player: SeatId, metric: u32) -> Option<i32> {
        if Some(metric) == self.model.catalog.max_spell_energy {
            let spent = self
                .services
                .facts
                .max_spell_energy
                .get(usize::from(player.index()))?;
            return Some(i32::try_from(*spent).unwrap_or(i32::MAX));
        }
        if Some(metric) == self.model.catalog.power_spent {
            if let Some(readings) = self.play_snapshot {
                return Some(readings.get(usize::from(player.index()))?.power_spent);
            }
            return Some(
                self.services
                    .resources
                    .map_or(0, |pools| self.model.catalog.spent_power(pools, player)),
            );
        }
        if Some(metric) == self.model.catalog.own_beginning {
            return (player.index() < self.world.seat_count())
                .then(|| i32::from(self.services.facts.beginning_player == Some(player)));
        }
        self.services.history.player_metric(player, metric)
    }

    fn has_player_history(
        &self,
        player: SeatId,
        history: u32,
        excluding: EntityRef,
    ) -> Option<bool> {
        self.services
            .history
            .has_player_history(self.world, player, history, excluding)
    }

    fn moved_this_turn(&self, entity: EntityRef) -> Option<bool> {
        self.world
            .resolve_entity(entity)
            .map(|_| self.services.history.has_moved_unit(entity))
    }

    #[inline]
    fn has_card_type(&self, entity: EntityRef, card_type: u32) -> Option<bool> {
        if !self.model.catalog.types.contains(card_type) {
            return None;
        }
        if let Some((source, route)) = self.play_card_type
            && source == entity
        {
            return Some(route == card_type);
        }
        if self.model.op_mask.get() & (OP_COPY | OP_TYPES) == 0 {
            let state = self.world.resolve_entity(entity)?;
            let card = self.model.card(state.definition)?;
            return Some(card.base.types & (1 << card_type) != 0);
        }
        Some(self.model.derived(self.world, entity)?.types & (1 << card_type) != 0)
    }

    fn is_token(&self, entity: EntityRef) -> Option<bool> {
        let printed = self
            .model
            .card(self.world.resolve_entity(entity)?.definition)?;
        Some(printed.token || self.services.facts.is_copied_token(entity))
    }

    fn has_trait(&self, entity: EntityRef, trait_id: u32) -> Option<bool> {
        let catalog = &self.model.catalog;
        if !catalog.traits.contains(trait_id) {
            return None;
        }
        if self.self_layers && catalog.symbols.trait_inherit_exhaust_abilities == Some(trait_id) {
            return Some(self.has_self_trait_id(entity, trait_id));
        }
        if self.self_layers
            && catalog.extra_energy == Some(trait_id)
            && (self.board_rule_flags() & RULE_RESOURCE_RULES) != 0
        {
            let lower = Self {
                self_layers: false,
                ..*self
            };
            if self.public_permanents().any(|source| {
                self.card_definition(source)
                    .and_then(|card| catalog.resource_rules.get(card))
                    .into_iter().flatten().any(|spec| {
                        spec.modifiers_for(&lower,source,entity).is_ok_and(|changes|
                            changes.into_iter().any(|change| matches!(change, VmModifier::AddTrait(id) if id==trait_id)))
                    })
            }) { return Some(true); }
        }
        let card = self.model.card(self.card_definition(entity)?)?;
        Some(
            self.services
                .facts
                .traits
                .get(&(entity, trait_id))
                .copied()
                .unwrap_or(card.traits & (1 << trait_id) != 0),
        )
    }

    fn has_keyword(&self, entity: EntityRef, keyword: u32) -> Option<bool> {
        let catalog = &self.model.catalog;
        if self.play_reaction == Some(entity) && catalog.reaction_keyword == Some(keyword) {
            return Some(true);
        }
        if catalog.flow_keyword == Some(keyword)
            && self
                .services
                .facts
                .temporary_flow
                .contains(&(self.controller(entity)?, entity))
        {
            return Some(true);
        }
        if !catalog.keywords.contains(keyword) {
            return None;
        }
        // CR 819.3 makes granted Quick-Draw a characteristic in every zone.
        // Evaluate grant predicates on the lower layer to avoid a cycle.
        if self.self_layers
            && let Some((gear, permissions)) = catalog.gear_permissions
            && permissions.contains(&Some(keyword))
            && self.has_card_type(entity, gear) == Some(true)
            && let Some(actor) = self.controller(entity)
        {
            let lower = Self {
                self_layers: false,
                ..*self
            };
            if lower.grants_play_keyword(actor, entity, keyword) {
                return Some(true);
            }
        }
        let op_mask = self.model.op_mask.get();
        if op_mask & (OP_COPY | OP_KEYWORDS | OP_CONTROL | OP_TYPES) == 0 {
            let state = self.world.resolve_entity(entity)?;
            let card = self.model.card(state.definition)?;
            if state.keywords.contains(keyword as u8) {
                return Some(true);
            }
            return self.has_live_keyword(
                entity,
                state.definition,
                state.controller,
                card.base.types,
                keyword,
            );
        }
        let entry = self.model.derived(self.world, entity)?;
        if entry.keywords.contains(keyword as u8) {
            return Some(true);
        }
        self.has_live_keyword(
            entity,
            entry.definition,
            entry.controller,
            entry.types,
            keyword,
        )
    }

    fn related(&self, relation: u32, from: EntityRef, to: EntityRef) -> Option<bool> {
        if !self.model.catalog.relations.contains(relation) {
            return None;
        }
        if self.link_snapshot == Some(to)
            && self
                .services
                .facts
                .departed_links
                .contains(&(relation, from, to))
        {
            return Some(true);
        }
        Some(
            self.is_live(from)
                && self.is_live(to)
                && self.services.facts.related.contains(&(relation, from, to)),
        )
    }
}

impl<'p> Printed<'p> {
    fn read(
        pack: &'p ArchivedGamePack,
        card: &'p ArchivedCardDef,
        definition: CardDefId,
        known_stats: &SmallIdSet,
        traits: &[(u32, &str)],
        resolved: &ResolvedSymbols,
    ) -> Result<Self, BoardError> {
        let words = |index: usize| {
            card.card_type_mask
                .get(index)
                .map_or(0, |word| word.to_native())
        };
        let keywords = KeywordBitset::from_words(std::array::from_fn(|i| {
            card.keyword_mask.get(i).map_or(0, |word| word.to_native())
        }));
        let mut base = BaseProperties {
            types: u128::from(words(0)) | (u128::from(words(1)) << 64),
            ..BaseProperties::default()
        };
        let mut stats = 0u16;
        for stat in card.base_stats.iter() {
            let id = stat.stat_id.to_native();
            if !known_stats.contains(id) {
                return Err(BoardError::InvalidStat(definition, id));
            }
            let value = match &stat.value {
                ArchivedBaseStatValue::Int(value) => i32::try_from(value.to_native()),
                ArchivedBaseStatValue::Unsigned(value) => i32::try_from(value.to_native()),
                ArchivedBaseStatValue::Dynamic(_) | ArchivedBaseStatValue::FloatBits(_) => continue,
            }
            .map_err(|_| BoardError::InvalidStat(definition, id))?;
            base.stats[id as usize] = value;
            stats |= 1 << id;
        }
        let list = |field| {
            printed_list(pack, card, field).ok_or(BoardError::InvalidPrintedList(definition, field))
        };
        let tags = list("tags")?;
        let super_types = list("super_types")?;
        let token = super_types
            .iter()
            .any(|label| label.eq_ignore_ascii_case("token"));
        // Unit token templates without a numeric Might start at zero. Mark
        // the stat as present even before a combat modifier raises it.
        if token
            && resolved
                .card_type_unit
                .is_some_and(|id| crate::has_type(card, id))
            && let Some(might) = resolved.stat_might
        {
            stats |= 1 << might;
        }
        let traits = traits.iter().fold(0u128, |flags, &(id, label)| {
            let found = tags
                .iter()
                .chain(&super_types)
                .any(|text| text.eq_ignore_ascii_case(label));
            flags | (u128::from(found) << id)
        });
        Ok(Self {
            base,
            stats,
            traits,
            token,
            keywords,
            domains: list("domains")?,
        })
    }
}

pub(crate) fn printed_list<'p>(
    pack: &'p ArchivedGamePack,
    card: &'p ArchivedCardDef,
    field: &str,
) -> Option<Vec<&'p str>> {
    let payload = CardPayload::new(pack, card);
    let Some(values) = payload.field(payload.root(), field).ok()? else {
        return Some(Vec::new());
    };
    values
        .list_items()
        .ok()?
        .map(|item| {
            let text_val = if field == "tags" {
                let node = item.as_object()?;
                payload.field(node, "name").ok()??
            } else {
                item
            };
            text_val.as_str()
        })
        .collect()
}
