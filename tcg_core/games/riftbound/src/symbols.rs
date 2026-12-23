//! Pre-resolved schema symbols, O(1) small-ID bitsets, and dense card rule tables.

use tcg_core::CardDefId;
use tcg_pack::ArchivedGamePack;

/// Fast O(1) set for small non-negative integer symbol IDs (0..256 inline, rare overflow fallback).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct SmallIdSet {
    words: [u64; 4],
    overflow: Vec<u32>,
}

impl SmallIdSet {
    pub(crate) fn insert(&mut self, id: u32) {
        let index = (id / 64) as usize;
        if let Some(word) = self.words.get_mut(index) {
            *word |= 1u64 << (id % 64);
        } else if !self.overflow.contains(&id) {
            self.overflow.push(id);
        }
    }

    #[inline]
    pub(crate) fn contains(&self, id: u32) -> bool {
        let index = (id / 64) as usize;
        if let Some(&word) = self.words.get(index) {
            (word & (1u64 << (id % 64))) != 0
        } else {
            self.overflow.contains(&id)
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.words == [0; 4] && self.overflow.is_empty()
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        let inline = (0..4usize).flat_map(move |w| {
            let mut bits = self.words[w];
            std::iter::from_fn(move || {
                if bits == 0 {
                    return None;
                }
                let tz = bits.trailing_zeros();
                bits &= bits - 1;
                Some((w as u32) * 64 + tz)
            })
        });
        inline.chain(self.overflow.iter().copied())
    }
}

impl FromIterator<u32> for SmallIdSet {
    fn from_iter<T: IntoIterator<Item = u32>>(iter: T) -> Self {
        let mut set = Self::default();
        for id in iter {
            set.insert(id);
        }
        set
    }
}

impl Extend<u32> for SmallIdSet {
    fn extend<T: IntoIterator<Item = u32>>(&mut self, iter: T) {
        for id in iter {
            self.insert(id);
        }
    }
}

/// Dense O(1) lookup table mapping `CardDefId` to a slice of static rule items,
/// together with a bitmask of zone kinds where any entry can be active.
#[derive(Clone, Debug)]
pub(crate) struct CardRuleTable<T> {
    ranges: Vec<(u32, u32)>,
    items: Vec<T>,
    active_zone_mask: u128,
}

impl<T> Default for CardRuleTable<T> {
    fn default() -> Self {
        Self {
            ranges: Vec::new(),
            items: Vec::new(),
            active_zone_mask: 0,
        }
    }
}

impl<T> CardRuleTable<T> {
    pub(crate) fn from_grouped(
        card_count: usize,
        grouped: Vec<Vec<T>>,
        mut zone_mask_of: impl FnMut(&T) -> u128,
    ) -> Self {
        let mut items = Vec::new();
        let mut ranges = vec![(0u32, 0u32); card_count];
        let mut active_zone_mask = 0u128;
        for (index, bucket) in grouped.into_iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            let start = items.len() as u32;
            for item in bucket {
                active_zone_mask |= zone_mask_of(&item);
                items.push(item);
            }
            let end = items.len() as u32;
            if let Some(slot) = ranges.get_mut(index) {
                *slot = (start, end);
            }
        }
        Self {
            ranges,
            items,
            active_zone_mask,
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    #[inline]
    pub(crate) fn active_zone_mask(&self) -> u128 {
        self.active_zone_mask
    }

    #[inline]
    pub(crate) fn get(&self, card: CardDefId) -> Option<&[T]> {
        let &(start, end) = self.ranges.get(card.0 as usize)?;
        (start < end).then(|| &self.items[start as usize..end as usize])
    }

    #[inline]
    pub(crate) fn contains_key(&self, card: CardDefId) -> bool {
        self.ranges
            .get(card.0 as usize)
            .is_some_and(|&(start, end)| start < end)
    }
}

/// Compute a 128-bit zone-kind mask for a slice of active zone refs.
/// An empty slice means "active in every zone" (`u128::MAX`).
#[inline]
pub(crate) fn zone_kind_mask(active_zones: &[tcg_ir::play_spec::SymbolRef<'_>]) -> u128 {
    if active_zones.is_empty() {
        return u128::MAX;
    }
    let mut mask = 0u128;
    for zone in active_zones {
        if zone.id < 128 {
            mask |= 1u128 << zone.id;
        } else {
            return u128::MAX;
        }
    }
    mask
}

/// Sorted schema symbol index for O(log N) dynamic `(namespace, name)` lookup.
#[derive(Clone, Debug, Default)]
pub(crate) struct SymbolLookup<'p> {
    entries: Vec<(&'p str, &'p str, u32)>,
}

impl<'p> SymbolLookup<'p> {
    pub(crate) fn from_archive(pack: &'p ArchivedGamePack) -> Self {
        let mut entries = Vec::with_capacity(pack.schema.symbols.len());
        for symbol in pack.schema.symbols.iter() {
            let Some(kind) = pack.strings.get(symbol.kind.to_native() as usize) else {
                continue;
            };
            let Some(name) = pack.strings.get(symbol.name.to_native() as usize) else {
                continue;
            };
            entries.push((kind.as_str(), name.as_str(), symbol.id.to_native()));
        }
        entries.sort_unstable_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
        entries.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
        Self { entries }
    }

    #[inline]
    pub(crate) fn get(&self, namespace: &str, name: &str) -> Option<u32> {
        self.entries
            .binary_search_by(|&(ns, nm, _)| (ns, nm).cmp(&(namespace, name)))
            .ok()
            .map(|idx| self.entries[idx].2)
    }
}

/// Pre-resolved `Copy` integer IDs for all hot-path Riftbound schema symbols.
/// Built in a single pass over `pack.schema.symbols` when preparing `BoardCatalog` / `DuelRules`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct ResolvedSymbols {
    // card_type
    pub card_type_unit: Option<u32>,
    pub card_type_spell: Option<u32>,
    pub card_type_gear: Option<u32>,
    pub card_type_rune: Option<u32>,
    pub card_type_legend: Option<u32>,
    pub card_type_battlefield: Option<u32>,

    // zone
    pub zone_base: Option<u32>,
    pub zone_battlefield: Option<u32>,
    pub zone_battlefields: Option<u32>,
    pub zone_legend: Option<u32>,
    pub zone_hand: Option<u32>,
    pub zone_deck: Option<u32>,
    pub zone_trash: Option<u32>,
    pub zone_banish: Option<u32>,
    pub zone_chain: Option<u32>,
    pub zone_concealed: Option<u32>,
    pub zone_runes: Option<u32>,
    pub zone_rune_deck: Option<u32>,

    // stat
    pub stat_might: Option<u32>,
    pub stat_combat_might: Option<u32>,
    pub stat_energy: Option<u32>,
    pub stat_bonus_damage: Option<u32>,
    pub stat_unit_exhaust_cost: Option<u32>,
    pub stat_empower_limit: Option<u32>,

    // keyword
    pub kw_deflect: Option<u32>,
    pub kw_temporary: Option<u32>,
    pub kw_accelerate: Option<u32>,
    pub kw_hidden: Option<u32>,
    pub kw_deploy: Option<u32>,
    pub kw_assault: Option<u32>,
    pub kw_shield: Option<u32>,
    pub kw_ganking: Option<u32>,
    pub kw_stun: Option<u32>,
    pub kw_tank: Option<u32>,
    pub kw_backline: Option<u32>,
    pub kw_repeat: Option<u32>,
    pub kw_reaction: Option<u32>,
    pub kw_action: Option<u32>,
    pub kw_quick_draw: Option<u32>,
    pub kw_flow: Option<u32>,
    pub kw_equip: Option<u32>,
    pub kw_hunt: Option<u32>,
    pub kw_open_routes: Option<u32>,

    // counter
    pub ctr_buff: Option<u32>,
    pub ctr_damage: Option<u32>,
    pub ctr_empowered: Option<u32>,
    pub ctr_double_damage: Option<u32>,
    pub ctr_object_disclosed: Option<u32>,
    pub ctr_disclosed_might: Option<u32>,
    pub ctr_played_face_down: Option<u32>,
    pub ctr_in_combat: Option<u32>,
    pub ctr_in_showdown: Option<u32>,
    pub ctr_chosen_champion: Option<u32>,
    pub ctr_enemy_fury_threat: Option<u32>,
    pub ctr_moves_this_turn: Option<u32>,
    pub ctr_shield_value: Option<u32>,
    pub ctr_assault_value: Option<u32>,
    pub ctr_deflect_value: Option<u32>,
    pub ctr_hunt_value: Option<u32>,
    pub ctr_spell_damage_count_this_turn: Option<u32>,
    pub ctr_attached_this_turn: Option<u32>,
    pub ctr_equipped: Option<u32>,
    pub ctr_stunned: Option<u32>,

    // relation
    pub rel_attached: Option<u32>,
    pub rel_site: Option<u32>,
    pub rel_bound_card: Option<u32>,
    pub rel_declared_move_destination: Option<u32>,

    // resource
    pub res_energy: Option<u32>,
    pub res_power_wild: Option<u32>,
    pub res_experience: Option<u32>,

    // layer
    pub layer_add_might: Option<u32>,
    pub layer_set_might: Option<u32>,
    pub layer_linked_types: Option<u32>,
    pub layer_linked_might: Option<u32>,
    pub layer_control: Option<u32>,
    pub layer_activation_policy: Option<u32>,
    pub layer_keywords: Option<u32>,
    pub layer_unit_cost: Option<u32>,

    // trait
    pub trait_inherit_exhaust_abilities: Option<u32>,
    pub trait_play_from_trash: Option<u32>,
    pub trait_hide_for_energy: Option<u32>,
    pub trait_replace_unit_token: Option<u32>,
    pub trait_play_to_open: Option<u32>,
    pub trait_play_to_lone_enemy: Option<u32>,
    pub trait_duplicate_unit_token_once: Option<u32>,
    pub trait_single_phase_channel: Option<u32>,
    pub trait_additional_exhausted_rune: Option<u32>,
    pub trait_assault_equals_shield: Option<u32>,
    pub trait_copy_host_text: Option<u32>,
    pub trait_golden_income: Option<u32>,
    pub trait_optional_cost_rebate: Option<u32>,
    pub trait_repeat_energy_rebate: Option<u32>,
    pub trait_empower_cost_rebate: Option<u32>,

    // event
    pub ev_might_threshold_up: Option<u32>,
    pub ev_might_ten_threshold_up: Option<u32>,
    pub ev_might_reduced: Option<u32>,

    // action
    pub action_assign_combat_damage: Option<u32>,
    pub action_assign_combat_damage_bit: Option<u128>,

    // intent
    pub intent_destroy: Option<u32>,
    pub intent_stun: Option<u32>,
    pub intent_return_to_hand: Option<u32>,
    pub intent_reduce_might: Option<u32>,

    // play_fact
    pub play_fact_played_outside_hand: Option<u32>,
    pub play_fact_paid_four_energy: Option<u32>,
    pub play_fact_no_experience_paid: Option<u32>,
    pub play_fact_during_showdown: Option<u32>,
    pub play_fact_completed_disclosure: Option<u32>,

    // dialect_op
    pub op_named_play: Option<u16>,
    pub op_restrict_named_play: Option<u16>,
}

impl ResolvedSymbols {
    pub(crate) fn from_archive(pack: &ArchivedGamePack) -> Self {
        let mut s = Self::default();
        for symbol in pack.schema.symbols.iter() {
            let Some(kind) = pack.strings.get(symbol.kind.to_native() as usize) else {
                continue;
            };
            let Some(name) = pack.strings.get(symbol.name.to_native() as usize) else {
                continue;
            };
            let id = symbol.id.to_native();
            match (kind.as_str(), name.as_str()) {
                ("card_type", "unit") => s.card_type_unit.get_or_insert(id),
                ("card_type", "spell") => s.card_type_spell.get_or_insert(id),
                ("card_type", "gear") => s.card_type_gear.get_or_insert(id),
                ("card_type", "rune") => s.card_type_rune.get_or_insert(id),
                ("card_type", "legend") => s.card_type_legend.get_or_insert(id),
                ("card_type", "battlefield") => s.card_type_battlefield.get_or_insert(id),

                ("zone", "base") => s.zone_base.get_or_insert(id),
                ("zone", "battlefield") => s.zone_battlefield.get_or_insert(id),
                ("zone", "battlefields") => s.zone_battlefields.get_or_insert(id),
                ("zone", "legend") => s.zone_legend.get_or_insert(id),
                ("zone", "hand") => s.zone_hand.get_or_insert(id),
                ("zone", "deck") => s.zone_deck.get_or_insert(id),
                ("zone", "trash") => s.zone_trash.get_or_insert(id),
                ("zone", "banish") => s.zone_banish.get_or_insert(id),
                ("zone", "chain") => s.zone_chain.get_or_insert(id),
                ("zone", "concealed") => s.zone_concealed.get_or_insert(id),
                ("zone", "runes") => s.zone_runes.get_or_insert(id),
                ("zone", "rune_deck") => s.zone_rune_deck.get_or_insert(id),

                ("stat", "might") => s.stat_might.get_or_insert(id),
                ("stat", "combat_might") => s.stat_combat_might.get_or_insert(id),
                ("stat", "energy") => s.stat_energy.get_or_insert(id),
                ("stat", "bonus_damage") => s.stat_bonus_damage.get_or_insert(id),
                ("stat", "unit_exhaust_cost") => s.stat_unit_exhaust_cost.get_or_insert(id),
                ("stat", "empower_limit") => s.stat_empower_limit.get_or_insert(id),

                ("keyword", "Deflect") => s.kw_deflect.get_or_insert(id),
                ("keyword", "Temporary") => s.kw_temporary.get_or_insert(id),
                ("keyword", "Accelerate") => s.kw_accelerate.get_or_insert(id),
                ("keyword", "Hidden") => s.kw_hidden.get_or_insert(id),
                ("keyword", "Deploy") => s.kw_deploy.get_or_insert(id),
                ("keyword", "Assault") => s.kw_assault.get_or_insert(id),
                ("keyword", "Shield") => s.kw_shield.get_or_insert(id),
                ("keyword", "Ganking") => s.kw_ganking.get_or_insert(id),
                ("keyword", "Stun") => s.kw_stun.get_or_insert(id),
                ("keyword", "Tank") => s.kw_tank.get_or_insert(id),
                ("keyword", "Backline") => s.kw_backline.get_or_insert(id),
                ("keyword", "Repeat") => s.kw_repeat.get_or_insert(id),
                ("keyword", "Reaction") => s.kw_reaction.get_or_insert(id),
                ("keyword", "Action") => s.kw_action.get_or_insert(id),
                ("keyword", "Quick-Draw") => s.kw_quick_draw.get_or_insert(id),
                ("keyword", "Flow") => s.kw_flow.get_or_insert(id),
                ("keyword", "Equip") => s.kw_equip.get_or_insert(id),
                ("keyword", "Hunt") => s.kw_hunt.get_or_insert(id),
                ("keyword", "OpenRoutes") => s.kw_open_routes.get_or_insert(id),

                ("counter", "buff") => s.ctr_buff.get_or_insert(id),
                ("counter", "damage") => s.ctr_damage.get_or_insert(id),
                ("counter", "empowered") => s.ctr_empowered.get_or_insert(id),
                ("counter", "double_damage") => s.ctr_double_damage.get_or_insert(id),
                ("counter", "object_disclosed") => s.ctr_object_disclosed.get_or_insert(id),
                ("counter", "disclosed_might") => s.ctr_disclosed_might.get_or_insert(id),
                ("counter", "played_face_down") => s.ctr_played_face_down.get_or_insert(id),
                ("counter", "in_combat") => s.ctr_in_combat.get_or_insert(id),
                ("counter", "in_showdown") => s.ctr_in_showdown.get_or_insert(id),
                ("counter", "chosen_champion") => s.ctr_chosen_champion.get_or_insert(id),
                ("counter", "enemy_fury_threat") => s.ctr_enemy_fury_threat.get_or_insert(id),
                ("counter", "moves_this_turn") => s.ctr_moves_this_turn.get_or_insert(id),
                ("counter", "shield_value") => s.ctr_shield_value.get_or_insert(id),
                ("counter", "assault_value") => s.ctr_assault_value.get_or_insert(id),
                ("counter", "deflect_value") => s.ctr_deflect_value.get_or_insert(id),
                ("counter", "hunt_value") => s.ctr_hunt_value.get_or_insert(id),
                ("counter", "spell_damage_count_this_turn") => {
                    s.ctr_spell_damage_count_this_turn.get_or_insert(id)
                }
                ("counter", "attached_this_turn") => s.ctr_attached_this_turn.get_or_insert(id),
                ("counter", "equipped") => s.ctr_equipped.get_or_insert(id),
                ("counter", "stunned") => s.ctr_stunned.get_or_insert(id),

                ("relation", "attached") => s.rel_attached.get_or_insert(id),
                ("relation", "site") => s.rel_site.get_or_insert(id),
                ("relation", "bound_card") => s.rel_bound_card.get_or_insert(id),
                ("relation", "declared_move_destination") => {
                    s.rel_declared_move_destination.get_or_insert(id)
                }

                ("resource", "energy") => s.res_energy.get_or_insert(id),
                ("resource", "power_wild") => s.res_power_wild.get_or_insert(id),
                ("resource", "experience") => s.res_experience.get_or_insert(id),

                ("layer", "add_might") => s.layer_add_might.get_or_insert(id),
                ("layer", "set_might") => s.layer_set_might.get_or_insert(id),
                ("layer", "linked_types") => s.layer_linked_types.get_or_insert(id),
                ("layer", "linked_might") => s.layer_linked_might.get_or_insert(id),
                ("layer", "control") => s.layer_control.get_or_insert(id),
                ("layer", "activation_policy") => s.layer_activation_policy.get_or_insert(id),
                ("layer", "keywords") => s.layer_keywords.get_or_insert(id),
                ("layer", "unit_cost") => s.layer_unit_cost.get_or_insert(id),

                ("trait", "inherit_exhaust_abilities") => {
                    s.trait_inherit_exhaust_abilities.get_or_insert(id)
                }
                ("trait", "play_from_trash") => s.trait_play_from_trash.get_or_insert(id),
                ("trait", "hide_for_energy") => s.trait_hide_for_energy.get_or_insert(id),
                ("trait", "replace_unit_token") => s.trait_replace_unit_token.get_or_insert(id),
                ("trait", "play_to_open") => s.trait_play_to_open.get_or_insert(id),
                ("trait", "play_to_lone_enemy") => s.trait_play_to_lone_enemy.get_or_insert(id),
                ("trait", "duplicate_unit_token_once") => {
                    s.trait_duplicate_unit_token_once.get_or_insert(id)
                }
                ("trait", "single_phase_channel") => s.trait_single_phase_channel.get_or_insert(id),
                ("trait", "additional_exhausted_rune") => {
                    s.trait_additional_exhausted_rune.get_or_insert(id)
                }
                ("trait", "assault_equals_shield") => {
                    s.trait_assault_equals_shield.get_or_insert(id)
                }
                ("trait", "copy_host_text") => s.trait_copy_host_text.get_or_insert(id),
                ("trait", "golden_income") => s.trait_golden_income.get_or_insert(id),
                ("trait", "optional_cost_rebate") => s.trait_optional_cost_rebate.get_or_insert(id),
                ("trait", "repeat_energy_rebate") => s.trait_repeat_energy_rebate.get_or_insert(id),
                ("trait", "empower_cost_rebate") => s.trait_empower_cost_rebate.get_or_insert(id),

                ("event", "might_threshold_up") => s.ev_might_threshold_up.get_or_insert(id),
                ("event", "might_ten_threshold_up") => {
                    s.ev_might_ten_threshold_up.get_or_insert(id)
                }
                ("event", "might_reduced") => s.ev_might_reduced.get_or_insert(id),

                ("action", "assign_combat_damage") => {
                    s.action_assign_combat_damage.get_or_insert(id);
                    if s.action_assign_combat_damage_bit.is_none() {
                        s.action_assign_combat_damage_bit = 1u128.checked_shl(id);
                    }
                    continue;
                }

                ("intent", "destroy") => s.intent_destroy.get_or_insert(id),
                ("intent", "stun") => s.intent_stun.get_or_insert(id),
                ("intent", "return_to_hand") => s.intent_return_to_hand.get_or_insert(id),
                ("intent", "reduce_might") => s.intent_reduce_might.get_or_insert(id),

                ("play_fact", "played_outside_hand") => {
                    s.play_fact_played_outside_hand.get_or_insert(id)
                }
                ("play_fact", "paid_four_energy") => s.play_fact_paid_four_energy.get_or_insert(id),
                ("play_fact", "no_experience_paid") => {
                    s.play_fact_no_experience_paid.get_or_insert(id)
                }
                ("play_fact", "during_showdown") => s.play_fact_during_showdown.get_or_insert(id),
                ("play_fact", "object_disclosed") => {
                    s.play_fact_completed_disclosure.get_or_insert(id)
                }

                ("dialect_op", "grant_named_card_play") => {
                    if s.op_named_play.is_none() {
                        s.op_named_play = u16::try_from(id).ok();
                    }
                    continue;
                }
                ("dialect_op", crate::duel::named_play::OP) => {
                    if s.op_restrict_named_play.is_none() {
                        s.op_restrict_named_play = u16::try_from(id).ok();
                    }
                    continue;
                }
                _ => continue,
            };
        }
        s
    }
}
