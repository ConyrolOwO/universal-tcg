//! Trusted live view for evaluating compiled Riftbound expressions.

mod combat;
mod entry;
#[cfg(test)]
mod tests;

use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    fmt,
    sync::Arc,
};

use tcg_core::{
    CardDefId, EntityRef, KeywordBitset, SeatId, WorldState, ZoneId,
    derived::{
        BaseProperties, DerivedCache, DerivedEntity, DerivedError, LayerOrder, LayerRule,
        STAT_CAPACITY,
    },
    play::{ResourceId, ResourcePools},
};
use tcg_ir::{
    eval::ExprHost,
    static_spec::{StaticSpecRef, StaticTargetZone, read_static_spec},
    vm::{Orientation, VmError, VmModifier},
};
use tcg_pack::{
    ArchivedGamePack, ArchivedSlotKind, ArchivedSlotStatus,
    game_pack::{
        ArchivedBaseStatValue, ArchivedCardDef, ArchivedCellValue, ArchivedOperandCell,
        ArchivedSpan, PayloadTag,
    },
};

use crate::{
    history::TurnHistory,
    resources::{BoxCost, PowerRequirement},
    setup::READY,
    spells::SpellState,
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
    site_controllers: BTreeMap<EntityRef, Option<SeatId>>,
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
                domains: vec![self.domain],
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

    pub fn retain_live(&mut self, world: &WorldState) {
        let live = |entity| world.resolve_entity(entity).is_some();
        self.counters.retain(|&(entity, _), _| live(entity));
        self.named_plays.retain(|&entity, _| live(entity));
        self.named_tags.retain(|&entity, _| live(entity));
        self.associated
            .retain(|&(entity, _), &mut zone| live(entity) && world.zone(zone).is_some());
        self.site_controllers.retain(|&site, _| live(site));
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

/// Archive rules and the single-world derived-property cache. World changes
/// invalidate the underlying cache even inside a speculative payment.
pub struct BoardModel<'p> {
    catalog: Arc<BoardCatalog<'p>>,
    derived: RefCell<DerivedCache<Box<dyn BaseReader>>>,
}

impl Clone for BoardModel<'_> {
    fn clone(&self) -> Self {
        Self {
            catalog: Arc::clone(&self.catalog),
            derived: RefCell::new(self.derived.borrow().fork_invalidated()),
        }
    }
}

pub(crate) struct BoardCatalog<'p> {
    pack: &'p ArchivedGamePack,
    printed: Vec<Printed<'p>>,
    base: Arc<[BaseProperties]>,
    layers: LayerOrder,
    types: BTreeSet<u32>,
    keywords: BTreeSet<u32>,
    traits: BTreeSet<u32>,
    counters: BTreeSet<u32>,
    combat: combat::CombatLayers<'p>,
    relations: BTreeSet<u32>,
    resources: BTreeSet<u32>,
    stats: BTreeSet<u32>,
    self_traits: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>>,
    target_restrictions: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>>,
    movement_charges: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>>,
    moves_this_turn: Option<u32>,
    shield_value: Option<u32>,
    assault_value: Option<u32>,
    deflect_value: Option<u32>,
    hunt_value: Option<u32>,
    spell_damage_count_this_turn: Option<u32>,
    self_stats: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>>,
    unit_stats: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>>,
    unit_keywords: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>>,
    power_spent: Option<u32>,
    max_spell_energy: Option<u32>,
    experience: Option<ResourceId>,
    power_resources: Vec<ResourceId>,
    entry_rules: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>>,
    entry_choices: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>>,
    resource_rules: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>>,
    scoring_rules: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>>,
    destination_rules: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>>,
    extra_energy: Option<u32>,
    optional_play_costs: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>>,
    unit_cost_rules: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>>,
    showdown_cost_rules: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>>,
    self_keywords: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>>,
    local_keywords: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>>,
    site_keywords: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>>,
    legend_keywords: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>>,
    play_keywords: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>>,
    local_keyword_zones: BTreeSet<u32>,
    optional_cost_rules: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>>,
    combat_spell_cost_rules: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>>,
    spell_cost_rules: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>>,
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
        let total = self
            .power_resources
            .iter()
            .map(|&id| pools.spent_since_reset(player, id))
            .fold(0u32, u32::saturating_add);
        i32::try_from(total).unwrap_or(i32::MAX)
    }

    pub(crate) fn from_archive(pack: &'p ArchivedGamePack) -> Result<Arc<Self>, BoardError> {
        let symbols = |namespace| {
            pack.schema.symbols.iter().filter_map(move |symbol| {
                let kind = pack.strings.get(symbol.kind.to_native() as usize)?.as_str();
                let name = pack.strings.get(symbol.name.to_native() as usize)?.as_str();
                (kind == namespace).then_some((symbol.id.to_native(), name))
            })
        };
        let traits = symbols("trait").collect::<Vec<_>>();
        let stats = symbols("stat").map(|(id, _)| id).collect::<BTreeSet<_>>();
        let layers = symbols("layer")
            .map(|(id, _)| u8::try_from(id).map_err(|_| BoardError::InvalidSymbol("layer", id)))
            .collect::<Result<Vec<_>, _>>()?;
        let types = symbols("card_type")
            .map(|(id, _)| id)
            .collect::<BTreeSet<_>>();
        let keywords = symbols("keyword")
            .map(|(id, _)| id)
            .collect::<BTreeSet<_>>();
        let trait_ids = traits.iter().map(|&(id, _)| id).collect::<BTreeSet<_>>();
        for (namespace, ids, limit) in [
            ("stat", &stats, STAT_CAPACITY as u32),
            ("card_type", &types, 128),
            ("keyword", &keywords, 128),
            ("trait", &trait_ids, 128),
        ] {
            if let Some(&id) = ids.iter().find(|&&id| id >= limit) {
                return Err(BoardError::InvalidSymbol(namespace, id));
            }
        }
        let printed = pack
            .cards
            .iter()
            .enumerate()
            .map(|(index, card)| {
                Printed::read(pack, card, CardDefId(index as u32), &stats, &traits)
            })
            .collect::<Result<Vec<_>, _>>()?;

        let base = printed.iter().map(|card| card.base).collect::<Arc<[_]>>();
        let mut self_traits = BTreeMap::<_, Vec<_>>::new();
        let mut target_restrictions = BTreeMap::<_, Vec<_>>::new();
        let mut movement_charges = BTreeMap::<_, Vec<_>>::new();
        let mut self_stats = BTreeMap::<_, Vec<_>>::new();
        let mut unit_stats = BTreeMap::<_, Vec<_>>::new();
        let mut unit_keywords = BTreeMap::<_, Vec<_>>::new();
        let mut entry_rules = BTreeMap::<_, Vec<_>>::new();
        let mut entry_choices = BTreeMap::<_, Vec<_>>::new();
        let mut resource_rules = BTreeMap::<_, Vec<_>>::new();
        let mut scoring_rules = BTreeMap::<_, Vec<_>>::new();
        let mut destination_rules = BTreeMap::<_, Vec<_>>::new();
        let mut optional_play_costs = BTreeMap::<_, Vec<_>>::new();
        let mut unit_cost_rules = BTreeMap::<_, Vec<_>>::new();
        let mut showdown_cost_rules = BTreeMap::<_, Vec<_>>::new();
        let mut self_keywords = BTreeMap::<_, Vec<_>>::new();
        let mut local_keywords = BTreeMap::<_, Vec<_>>::new();
        let mut site_keywords = BTreeMap::<_, Vec<_>>::new();
        let mut legend_keywords = BTreeMap::<_, Vec<_>>::new();
        let mut play_keywords = BTreeMap::<_, Vec<_>>::new();
        let mut local_keyword_zones = BTreeSet::new();
        let battlefield_kind = crate::pack_symbol(pack, "zone", "battlefield");
        let site_relation = crate::pack_symbol(pack, "relation", "site");
        let mut optional_cost_rules = BTreeMap::<_, Vec<_>>::new();
        let mut combat_spell_cost_rules = BTreeMap::<_, Vec<_>>::new();
        let mut spell_cost_rules = BTreeMap::<_, Vec<_>>::new();
        let mut combat = combat::CombatLayers::new(pack);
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
                    let table = match spec.layer.name {
                        "traits" => &mut self_traits,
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
                                local_keyword_zones
                                    .extend(crate::pack_symbol(pack, "zone", "base"));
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
                    table.entry(definition).or_default().push(spec);
                }
            }
        }
        Ok(Arc::new(Self {
            pack,
            printed,
            base,
            layers: LayerOrder::new(&layers)?,
            types,
            keywords,
            traits: trait_ids,
            counters: symbols("counter").map(|(id, _)| id).collect(),
            chosen_champion: crate::pack_symbol(pack, "counter", "chosen_champion"),
            fury_threat: symbols("counter")
                .find(|&(_, name)| name == "enemy_fury_threat")
                .map(|(id, _)| id),
            combat,
            relations: symbols("relation").map(|(id, _)| id).collect(),
            resources: symbols("resource").map(|(id, _)| id).collect(),
            stats,
            self_traits,
            target_restrictions,
            movement_charges,
            moves_this_turn: crate::pack_symbol(pack, "counter", "moves_this_turn"),
            shield_value: crate::pack_symbol(pack, "counter", "shield_value"),
            assault_value: crate::pack_symbol(pack, "counter", "assault_value"),
            deflect_value: crate::pack_symbol(pack, "counter", "deflect_value"),
            hunt_value: crate::pack_symbol(pack, "counter", "hunt_value"),
            spell_damage_count_this_turn: crate::pack_symbol(
                pack,
                "counter",
                "spell_damage_count_this_turn",
            ),
            self_stats,
            unit_stats,
            unit_keywords,
            max_spell_energy: crate::pack_symbol(pack, "metric", "turn_max_spell_energy"),
            power_spent: crate::pack_symbol(pack, "metric", "turn_power_spent"),
            experience: crate::pack_symbol(pack, "resource", "experience")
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
            extra_energy: crate::pack_symbol(pack, "trait", "golden_income"),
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
            base_kind: crate::pack_symbol(pack, "zone", "base"),
            reaction_keyword: crate::pack_symbol(pack, "keyword", "Reaction"),
            gear_permissions: crate::pack_symbol(pack, "card_type", "gear").map(|gear| {
                let ids = ["Quick-Draw", "Reaction", "Action"]
                    .map(|name| crate::pack_symbol(pack, "keyword", name));
                (gear, ids)
            }),
            flow_keyword: crate::pack_symbol(pack, "keyword", "Flow"),
            in_showdown: crate::pack_symbol(pack, "counter", "in_showdown"),
            optional_cost_rebate: crate::pack_symbol(pack, "trait", "optional_cost_rebate"),
            repeat_energy_rebate: crate::pack_symbol(pack, "trait", "repeat_energy_rebate"),
            empower_cost_rebate: crate::pack_symbol(pack, "trait", "empower_cost_rebate"),
            battlefield_cards_kind: crate::pack_symbol(pack, "zone", "battlefields"),
            battlefield_kind,
            legend_kind: crate::pack_symbol(pack, "zone", "legend"),
            site_relation,
            own_beginning: crate::pack_symbol(pack, "metric", "in_own_beginning"),
            attached_this_turn: crate::pack_symbol(pack, "counter", "attached_this_turn"),
            equipped: crate::pack_symbol(pack, "counter", "equipped"),
            stunned: crate::pack_symbol(pack, "counter", "stunned").zip(
                crate::pack_symbol(pack, "action", "assign_combat_damage")
                    .and_then(|action| 1u128.checked_shl(action)),
            ),
        }))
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
        Self { catalog, derived }
    }

    pub fn replace_rules(&self, rules: Vec<LayerRule>) -> Result<(), DerivedError> {
        self.derived.borrow_mut().replace_rules(rules)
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
        self.card(current.definition)?;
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
        self.services
            .facts
            .text_copies
            .iter()
            .copied()
            .filter(move |copy| {
                copy.host == host
                    && self.is_live(copy.gear)
                    && crate::pack_symbol(self.model.catalog.pack, "relation", "attached")
                        .is_some_and(|id| self.related(id, copy.gear, host) == Some(true))
                    && (self.link_snapshot == Some(host)
                        || self.entity_zone(host) == self.entity_zone(copy.gear))
            })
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
        let relation = crate::pack_symbol(self.model.catalog.pack, "relation", "attached");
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
        let doublings = crate::pack_symbol(self.model.catalog.pack, "counter", "double_damage")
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
            .filter_map(|source| Some((source, catalog.optional_cost_rules.get(&self.card_definition(source)?)?)))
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
        let Some(repeat) = crate::pack_symbol(self.model.catalog.pack, "keyword", "Repeat") else {
            return Vec::new();
        };
        let mut result = Vec::new();
        for (entity, state) in self.world.entities() {
            let Some(specs) = self.model.catalog.play_keywords.get(&state.definition) else {
                continue;
            };
            let source = EntityRef {
                entity,
                incarnation: state.incarnation,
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
        let rules = &self.model.catalog.play_keywords;
        !rules.is_empty()
            && self.world.entities().any(|(entity, state)| {
                let Some(specs) = rules.get(&state.definition) else {
                    return false;
                };
                let source = EntityRef {
                    entity,
                    incarnation: state.incarnation,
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
        if catalog.optional_cost_rules.is_empty() {
            return 0;
        }
        self.world.entities().filter_map(|(entity, state)| {
            let rules = catalog.optional_cost_rules.get(&state.definition)?;
            let source = EntityRef { entity, incarnation: state.incarnation };
            (self.controller(source) == Some(actor)).then_some((source, rules))
        }).map(|(source, rules)| {
            rules.iter().filter(|rule| rule.modifiers_for_actor(self, source, source, actor)
                .is_ok_and(|modifiers| modifiers.into_iter().any(|modifier| matches!(modifier, VmModifier::AddTrait(id) if id == rebate))))
                .count() as u32
        }).sum()
    }

    pub(crate) fn repeat_energy_rebates(&self, actor: SeatId) -> u32 {
        let catalog = &self.model.catalog;
        let Some(rebate) = catalog.repeat_energy_rebate else {
            return 0;
        };
        if catalog.optional_cost_rules.is_empty() {
            return 0;
        }
        self.world
            .entities()
            .filter_map(|(entity, state)| {
                let rules = catalog.optional_cost_rules.get(&state.definition)?;
                let source = EntityRef {
                    entity,
                    incarnation: state.incarnation,
                };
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
        let Some(id) = crate::pack_symbol(catalog.pack, "trait", "single_phase_channel") else {
            return false;
        };
        self.public_permanents()
            .filter_map(|source| {
                Some((
                    source,
                    catalog.resource_rules.get(&self.card_definition(source)?)?,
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
        let Some(id) = crate::pack_symbol(catalog.pack, "trait", "additional_exhausted_rune")
        else {
            return 0;
        };
        self.public_permanents()
            .filter(|&source| self.controller(source) == Some(actor))
            .filter_map(|source| {
                Some((
                    source,
                    catalog.resource_rules.get(&self.card_definition(source)?)?,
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
            .and_then(|id| catalog.scoring_rules.get(&id))
        else {
            return false;
        };
        let Some(id) = crate::pack_symbol(catalog.pack, "trait", name) else {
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
        if catalog.destination_rules.is_empty() {
            return None;
        }
        let source = self.site_card(site)?;
        let rules = catalog
            .destination_rules
            .get(&self.card_definition(source)?)?;
        let power = crate::pack_symbol(catalog.pack, "resource", "power_wild")?;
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
        for &id in self.world.members(site).unwrap_or_default() {
            let Some(source) = self.world.bind_entity(id) else {
                continue;
            };
            let Some(specs) = self
                .card_definition(source)
                .and_then(|card| catalog.movement_charges.get(&card))
            else {
                continue;
            };
            for spec in specs {
                let fees = &mut amounts[usize::from(spec.layer.name == "additional_move_cost")];
                for item in spec.modifiers_for_actor(self, source, source, actor)? {
                    let VmModifier::PlayCostIncrease { resource, amount } = item else {
                        return Err(VmError::Malformed("expected move charge"));
                    };
                    let slot = if Some(resource)
                        == crate::pack_symbol(catalog.pack, "resource", "energy")
                    {
                        &mut fees.0
                    } else if Some(resource)
                        == crate::pack_symbol(catalog.pack, "resource", "power_wild")
                    {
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
        self.world.entities().any(|(id, state)| {
            catalog.target_restrictions.contains_key(&state.definition)
                && self.restricts_action_on(
                    actor,
                    EntityRef {
                        entity: id,
                        incarnation: state.incarnation,
                    },
                    unit,
                    "move_to_base",
                )
        })
    }

    pub(crate) fn restricts_local_unit_site_action(
        &self,
        actor: SeatId,
        site: ZoneId,
        action: &str,
    ) -> bool {
        let Some(target) = self.site_card(site) else {
            return false;
        };
        let Some(unit) = crate::pack_symbol(self.model.catalog.pack, "card_type", "unit") else {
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
        let kind = catalog.battlefield_cards_kind?;
        let association = catalog.site_relation?;
        self.zone(kind, None)
            .and_then(|zone| self.world.members(zone))
            .into_iter()
            .flatten()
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
        self.card_definition(source)
            .and_then(|definition| catalog.target_restrictions.get(&definition))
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
        self.public_permanents().any(|object| {
            self.controller(object) == Some(actor) && self.has_self_trait(object, name)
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
        let Some(id) = crate::pack_symbol(catalog.pack, "trait", name) else {
            return false;
        };
        self.card_definition(entity).is_some_and(|card| {
            self.text_definitions(entity, card)
                .filter_map(|id| catalog.self_traits.get(&id))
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
        let energy = crate::pack_symbol(catalog.pack, "resource", "energy");
        let mut amount = 0u32;
        for field in self.services.facts.site_controllers.keys().copied() {
            let Some(rules) = self
                .card_definition(field)
                .and_then(|d| catalog.optional_cost_rules.get(&d))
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
        for &trait_id in &self.model.catalog.traits {
            if let Some(&active) = self.services.facts.traits.get(&(entity, trait_id)) {
                let bit = 1_u128.checked_shl(trait_id)?;
                if active {
                    traits |= bit;
                } else {
                    traits &= !bit;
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
            let lower = Self {
                self_layers: false,
                ..*self
            };
            for spec in self
                .text_definitions(entity, entry.definition)
                .filter_map(|id| self.model.catalog.self_stats.get(&id))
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
        if self.self_layers {
            let lower = Self {
                self_layers: false,
                ..*self
            };
            lower.apply_unit_stats(entity, &mut entry, reduction)?;
            lower.add_combat_stats(entity, &mut entry)?;
        }
        Some(entry)
    }

    fn live_keywords(&self, entity: EntityRef, entry: DerivedEntity) -> Option<Vec<(u32, u32)>> {
        let mut result = Vec::new();
        if self.self_layers {
            let lower = Self {
                self_layers: false,
                ..*self
            };
            for spec in self
                .text_definitions(entity, entry.definition)
                .filter_map(|id| self.model.catalog.self_keywords.get(&id))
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
        if self.self_layers && !self.model.catalog.local_keyword_zones.is_empty() {
            self.add_local_keywords(entity, entry.controller, &mut result)?;
        }
        let catalog = &self.model.catalog;
        if self.self_layers
            && !catalog.unit_keywords.is_empty()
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
                    .filter_map(|id| catalog.unit_keywords.get(&id))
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
            let shield = crate::pack_symbol(catalog.pack, "keyword", "Shield")?;
            let printed = catalog
                .combat
                .printed_amount(entry.definition, shield)?
                .checked_add(self.copied_keyword_amount(entity, shield)?)?;
            let value = result
                .iter()
                .filter(|&&(id, _)| id == shield)
                .try_fold(printed, |total, &(_, n)| total.checked_add(n))?;
            if value > 0 {
                let assault = crate::pack_symbol(catalog.pack, "keyword", "Assault")?;
                result.push((assault, value.checked_mul(copies)?));
            }
        }
        Some(result)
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
        if !catalog.local_keyword_zones.contains(&kind) {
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
            let Some(declarations) = rules.get(&lower.card_definition(source)?) else {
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
        for grant in self.text_copies(entity) {
            if !self
                .model
                .printed_keywords(grant.definition)?
                .contains(u8::try_from(keyword).ok()?)
            {
                continue;
            }
            let pack = self.model.catalog.pack;
            let amount = if crate::pack_symbol(pack, "keyword", "Deflect") == Some(keyword) {
                u32::from(crate::spells::printed_deflect(
                    pack,
                    pack.cards.get(grant.definition.0 as usize)?,
                )?)
            } else if crate::pack_symbol(pack, "keyword", "Hunt") == Some(keyword) {
                u32::from(
                    crate::scoring::HuntRules::from_pack(pack)
                        .ok()?
                        .printed_amount(pack, grant.definition)
                        .ok()?,
                )
            } else {
                self.model
                    .catalog
                    .combat
                    .printed_amount(grant.definition, keyword)?
            };
            copied = copied.checked_add(amount)?;
        }
        Some(copied)
    }

    pub(crate) fn extra_keyword_amount(&self, entity: EntityRef, keyword: u32) -> Option<u32> {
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

    fn same_allocation(&self, candidate: EntityRef, earlier: EntityRef) -> bool {
        self.world.same_object(candidate, earlier)
    }

    fn card_definition(&self, entity: EntityRef) -> Option<CardDefId> {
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

    fn zone(&self, kind: u32, owner: Option<SeatId>) -> Option<ZoneId> {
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

    fn controller(&self, entity: EntityRef) -> Option<SeatId> {
        if let Some(controller) = self.services.facts.site_controllers.get(&entity) {
            self.world.resolve_entity(entity)?;
            return *controller;
        }
        self.model
            .derived(self.world, entity)
            .map(|card| card.controller)
    }

    fn allows_target(&self, actor: SeatId, source: EntityRef, target: EntityRef) -> bool {
        if self
            .services
            .facts
            .temporary_target_protection
            .contains(&target)
            && self.controller(target).and_then(|seat| self.opponent(seat)) == Some(actor)
            && let Some(kind) = self
                .entity_zone(target)
                .and_then(|zone| self.zone_kind(zone))
            && ["base", "battlefield"]
                .into_iter()
                .any(|name| crate::pack_symbol(self.model.catalog.pack, "zone", name) == Some(kind))
        {
            return false;
        }
        let restrictions = &self.model.catalog.target_restrictions;
        let permits = |provider| {
            self.card_definition(provider).is_none_or(|definition| {
                self.text_definitions(provider, definition)
                    .filter_map(|id| restrictions.get(&id))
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
        if !self.model.catalog.stats.contains(&stat) {
            return None;
        }
        if let Some((target, index, value)) = self.partial_might
            && target == entity
            && index == stat as usize
        {
            return Some(value);
        }
        let effective = self.with_self_stats(entity)?;
        let card = self.model.card(effective.definition)?;
        let value = effective.stats[stat as usize];
        (card.stats & (1 << stat) != 0
            || value != 0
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
            let keyword = crate::pack_symbol(self.model.catalog.pack, "keyword", "Shield")?;
            let printed = self
                .model
                .catalog
                .combat
                .printed_amount(self.card_definition(entity)?, keyword)?;
            let amount = printed.checked_add(self.extra_keyword_amount(entity, keyword)?)?;
            return i32::try_from(amount).ok();
        }
        if self.model.catalog.assault_value == Some(counter) {
            let keyword = crate::pack_symbol(self.model.catalog.pack, "keyword", "Assault")?;
            let printed = self
                .model
                .catalog
                .combat
                .printed_amount(self.card_definition(entity)?, keyword)?;
            let amount = printed.checked_add(self.extra_keyword_amount(entity, keyword)?)?;
            return i32::try_from(amount).ok();
        }
        if self.model.catalog.hunt_value == Some(counter) {
            let keyword = crate::pack_symbol(self.model.catalog.pack, "keyword", "Hunt")?;
            let printed = self
                .model
                .catalog
                .combat
                .printed_amount(self.card_definition(entity)?, keyword)?;
            let amount = printed.checked_add(self.extra_keyword_amount(entity, keyword)?)?;
            return i32::try_from(amount).ok();
        }
        if self.model.catalog.deflect_value == Some(counter) {
            let keyword = crate::pack_symbol(self.model.catalog.pack, "keyword", "Deflect")?;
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
        self.model.catalog.counters.contains(&counter).then(|| {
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
            || !self.model.catalog.resources.contains(&resource)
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

    fn has_card_type(&self, entity: EntityRef, card_type: u32) -> Option<bool> {
        if !self.model.catalog.types.contains(&card_type) {
            return None;
        }
        if let Some((source, route)) = self.play_card_type
            && source == entity
        {
            return Some(route == card_type);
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
        if !self.model.catalog.traits.contains(&trait_id) {
            return None;
        }
        if self.self_layers
            && crate::pack_symbol(
                self.model.catalog.pack,
                "trait",
                "inherit_exhaust_abilities",
            ) == Some(trait_id)
        {
            return Some(self.has_self_trait(entity, "inherit_exhaust_abilities"));
        }
        if self.self_layers && self.model.catalog.extra_energy == Some(trait_id) {
            let lower = Self {
                self_layers: false,
                ..*self
            };
            if self.public_permanents().any(|source| {
                self.card_definition(source)
                    .and_then(|card| self.model.catalog.resource_rules.get(&card))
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
        if self.play_reaction == Some(entity)
            && self.model.catalog.reaction_keyword == Some(keyword)
        {
            return Some(true);
        }
        if self.model.catalog.flow_keyword == Some(keyword)
            && self
                .services
                .facts
                .temporary_flow
                .contains(&(self.controller(entity)?, entity))
        {
            return Some(true);
        }
        if !self.model.catalog.keywords.contains(&keyword) {
            return None;
        }
        // CR 819.3 makes granted Quick-Draw a characteristic in every zone.
        // Evaluate grant predicates on the lower layer to avoid a cycle.
        if self.self_layers
            && let Some((gear, permissions)) = self.model.catalog.gear_permissions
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
        Some(self.effective(entity)?.keywords.contains(keyword as u8))
    }

    fn related(&self, relation: u32, from: EntityRef, to: EntityRef) -> Option<bool> {
        if !self.model.catalog.relations.contains(&relation) {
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
        known_stats: &BTreeSet<u32>,
        traits: &[(u32, &str)],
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
            if !known_stats.contains(&id) {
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
            && crate::pack_symbol(pack, "card_type", "unit")
                .is_some_and(|id| crate::has_type(card, id))
            && let Some(might) = crate::pack_symbol(pack, "stat", "might")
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
    let cells = |span: &ArchivedSpan| -> Option<&'p [ArchivedOperandCell]> {
        let start = span.start.to_native();
        let end = start.checked_add(span.len.to_native())?;
        card.payload.operands.get(start as usize..end as usize)
    };
    let member = |node: u32, name: &str| -> Option<Option<&'p ArchivedCellValue>> {
        let root = card.payload.nodes.get(node as usize)?;
        if root.tag.to_native() != PayloadTag::Object as u32 {
            return None;
        }
        Some(cells(&root.fields)?.iter().find_map(|cell| {
            let key = pack.strings.get(cell.key.to_native() as usize)?;
            (key.as_str() == name).then_some(&cell.value)
        }))
    };
    let Some(values) = member(card.payload_root.to_native(), field)? else {
        return Some(Vec::new());
    };
    match values {
        ArchivedCellValue::List(span) => cells(span)?
            .iter()
            .map(|cell| {
                let value = match (&cell.value, field) {
                    (ArchivedCellValue::Node(node), "tags") => member(node.to_native(), "name")??,
                    (value, _) => value,
                };
                let ArchivedCellValue::String(text) = value else {
                    return None;
                };
                pack.strings
                    .get(text.to_native() as usize)
                    .map(|text| text.as_str())
            })
            .collect(),
        _ => None,
    }
}
