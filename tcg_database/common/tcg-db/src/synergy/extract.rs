//! 从冻结 `.tcgpak` 印刷卡面与 `CardBehaviorIR` YAML AST 离线提取 7 类协同端口。

use std::collections::{BTreeMap, BTreeSet};

use tcg_pack::{
    ArchivedGamePack,
    game_pack::{
        ArchivedBaseStatValue, ArchivedCardDef, ArchivedCellValue, ArchivedOperandCell,
        ArchivedSlotStatus, ArchivedSpan, PayloadTag,
    },
};

use super::{
    matcher::{MatchContext, eval_player_rel, eval_zone_mask_and_owner},
    model::{
        AnswerPort, CardSignature, EventClass, FetchPort, Interval, ModPolarity, ModPort, ObjDesc,
        Port, PortVia, SeatAlignment, SeatRel, SynergyVocab, TagSet, Timing, rule_suppression_bits,
    },
    tables::{DialectOpSignaturesTable, IntentEventsTable},
};
use crate::ir::{
    CardBehaviorIR,
    declarations::{
        ChainEntryKind, Cost, CostBundle, CostOverride, Effect, EventFilter, Modifier,
        ObjectCostAction, PlayGrant, PlayMode, PlaySpec, Replacement, Restriction, StatOperation,
        StaticAbility, Subroutine, TargetSpec, TriggerCapture,
    },
    expr::{BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr},
    instructions::{
        DamageTarget, ImmediateArg, Instruction, Intent, PrintedCardFilter, TokenDestination,
    },
    validation::SchemaDict,
};

/// 根据 `SchemaDict` 与可选 `.tcgpak` 构造符号词汇表。
pub fn build_vocab(dict: &SchemaDict, pack: Option<&ArchivedGamePack>) -> SynergyVocab {
    let mut vocab = SynergyVocab {
        game_id: dict.game_id.clone(),
        ..SynergyVocab::default()
    };

    if let Some(pack) = pack {
        for sym in pack.schema.symbols.iter() {
            let Some(kind) = pack.strings.get(sym.kind.to_native() as usize) else {
                continue;
            };
            let Some(name) = pack.strings.get(sym.name.to_native() as usize) else {
                continue;
            };
            let id = sym.id.to_native();
            match kind.as_str() {
                "card_type" => {
                    vocab.card_types.insert(name.as_str().to_owned(), id);
                }
                "zone" => {
                    vocab.zones.insert(name.as_str().to_owned(), id);
                }
                "keyword" => {
                    vocab.keywords.insert(name.as_str().to_owned(), id);
                }
                "trait" => {
                    vocab.traits.insert(name.as_str().to_owned(), id);
                }
                "event" => {
                    if let Ok(eid) = u16::try_from(id) {
                        vocab.events.insert(name.as_str().to_owned(), eid);
                    }
                }
                _ => {}
            }
        }
        for (idx, card) in pack.cards.iter().enumerate() {
            if let Some(cid) = pack.strings.get(card.card_id.to_native() as usize) {
                vocab.card_ids.insert(cid.as_str().to_owned(), idx as u32);
            }
        }
    } else {
        for (i, ct) in dict.card_types.iter().enumerate() {
            vocab.card_types.insert(ct.clone(), i as u32);
        }
        for (i, z) in dict.zones.iter().enumerate() {
            vocab.zones.insert(z.clone(), i as u32);
        }
        for (i, kw) in dict.keywords.iter().enumerate() {
            vocab.keywords.insert(kw.clone(), i as u32);
        }
        for (i, tr) in dict.traits.iter().enumerate() {
            vocab.traits.insert(tr.clone(), i as u32);
        }
        for (i, ev) in dict.events.iter().enumerate() {
            vocab.events.insert(ev.clone(), i as u16);
        }
        for (i, cid) in dict.cards.iter().enumerate() {
            vocab.card_ids.insert(cid.clone(), i as u32);
        }
    }

    // 分配最多 4 个核心属性槽位：优先选有 payload_pointer 的基础印刷属性。
    let preferred_stats = [
        "energy",
        "power",
        "might",
        "hp",
        "toughness",
        "retreat_cost",
        "might_bonus",
    ];
    for name in preferred_stats {
        if vocab.stat_slots.len() < 4 && dict.stats.contains_key(name) {
            let next = vocab.stat_slots.len();
            vocab.stat_slots.insert(name.to_owned(), next);
        }
    }
    for name in dict.stats.keys() {
        if vocab.stat_slots.len() < 4 && !vocab.stat_slots.contains_key(name) {
            let next = vocab.stat_slots.len();
            vocab.stat_slots.insert(name.clone(), next);
        }
    }

    // 基础资源流（不建立泛化 ENABLES 边）：energy、power_*、mana_* 等通用费用资源；
    // experience 等机制型资源保留在非基础资源中以识别等级/赋能体系协同。
    for res in &dict.resources {
        if res == "energy"
            || res == "energy_showdown"
            || res.starts_with("power_")
            || res.starts_with("mana_")
        {
            vocab.basic_resources.insert(res.clone());
        }
    }

    for &id in vocab.card_types.values() {
        if id < 32 {
            vocab.all_card_types_mask |= 1u32 << id;
        }
    }
    if vocab.all_card_types_mask == 0 {
        vocab.all_card_types_mask = u32::MAX;
    }
    for &id in vocab.zones.values() {
        if id < 32 {
            vocab.all_zones_mask |= 1u32 << id;
        }
    }
    if vocab.all_zones_mask == 0 {
        vocab.all_zones_mask = u32::MAX;
    }
    for &id in vocab.traits.values() {
        if id < 128 {
            vocab.all_traits_mask |= 1u128 << id;
        }
    }

    for board_name in [
        "base",
        "battlefield",
        "battlefields",
        "active",
        "bench",
        "legend",
    ] {
        vocab.board_zones_mask |= vocab.zone_bit(board_name);
    }
    if vocab.board_zones_mask == 0 {
        vocab.board_zones_mask = vocab.all_zones_mask;
    }

    vocab
}

fn read_archived_printed_list<'p>(
    pack: &'p ArchivedGamePack,
    card: &'p ArchivedCardDef,
    field: &str,
) -> Vec<&'p str> {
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
    let Some(Some(ArchivedCellValue::List(span))) = member(card.payload_root.to_native(), field)
    else {
        return Vec::new();
    };
    let Some(items) = cells(span) else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(|cell| {
            let value = match (&cell.value, field) {
                (ArchivedCellValue::Node(node), "tags") => member(node.to_native(), "name")??,
                (value, _) => value,
            };
            let ArchivedCellValue::String(text) = value else {
                return None;
            };
            pack.strings
                .get(text.to_native() as usize)
                .map(|s| s.as_str())
        })
        .collect()
}

/// 从归档 `.tcgpak` 的 `ArchivedCardDef` 读取精确印刷 `ObjDesc` 与是否存在可执行槽位。
pub fn read_printed_obj_from_pack(
    pack: &ArchivedGamePack,
    card: &ArchivedCardDef,
    def_id: u32,
    vocab: &SynergyVocab,
) -> (ObjDesc, bool) {
    let ct_word0 = card
        .card_type_mask
        .first()
        .map_or(0, |w| w.to_native() as u32);
    let kw_word0 = card.keyword_mask.first().map_or(0, |w| w.to_native());
    let mut kw_all_known = 0u64;
    for &id in vocab.keywords.values() {
        if id < 64 {
            kw_all_known |= 1u64 << id;
        }
    }

    let mut stat_id_to_slot = BTreeMap::new();
    for sym in pack.schema.symbols.iter() {
        if let Some(kind) = pack.strings.get(sym.kind.to_native() as usize)
            && kind.as_str() == "stat"
            && let Some(name) = pack.strings.get(sym.name.to_native() as usize)
            && let Some(&slot) = vocab.stat_slots.get(name.as_str())
        {
            stat_id_to_slot.insert(sym.id.to_native(), slot);
        }
    }

    let mut stats = [Interval::exact(0); 4];
    for base_stat in card.base_stats.iter() {
        let sid = base_stat.stat_id.to_native();
        let Some(&slot) = stat_id_to_slot.get(&sid) else {
            continue;
        };
        match &base_stat.value {
            ArchivedBaseStatValue::Int(v) => {
                if let Ok(val) = i32::try_from(v.to_native()) {
                    stats[slot] = Interval::exact(val);
                }
            }
            ArchivedBaseStatValue::Unsigned(v) => {
                if let Ok(val) = i32::try_from(v.to_native()) {
                    stats[slot] = Interval::exact(val);
                }
            }
            ArchivedBaseStatValue::Dynamic(_) | ArchivedBaseStatValue::FloatBits(_) => {
                stats[slot] = Interval::ANY;
            }
        }
    }

    let tags_raw = read_archived_printed_list(pack, card, "tags");
    let super_types = read_archived_printed_list(pack, card, "super_types");
    let domains = read_archived_printed_list(pack, card, "domains");
    let subtypes = read_archived_printed_list(pack, card, "subtypes");

    let is_token = super_types
        .iter()
        .any(|label| label.eq_ignore_ascii_case("token"));

    let mut present_trait_bits = 0u128;
    let mut extra_present = BTreeSet::new();
    for label in tags_raw
        .iter()
        .chain(&super_types)
        .chain(&domains)
        .chain(&subtypes)
    {
        if let Some(tid) = vocab.trait_id(label)
            && tid < 128
        {
            present_trait_bits |= 1u128 << tid;
        }
        extra_present.insert(label.to_ascii_lowercase());
    }

    let start = card.slots.start.to_native() as usize;
    let len = card.slots.len.to_native() as usize;
    let has_executable = card.play_slot.is_some()
        || pack
            .bytecode
            .slots
            .get(start..start.saturating_add(len))
            .is_some_and(|slice| {
                slice
                    .iter()
                    .any(|s| matches!(s.status, ArchivedSlotStatus::Executable))
            });

    let obj = ObjDesc {
        card_types: if ct_word0 == 0 {
            vocab.all_card_types_mask
        } else {
            ct_word0
        },
        controller: SeatRel::Own,
        zone_from: vocab.all_zones_mask,
        zone_to: vocab.all_zones_mask,
        kw_known: kw_all_known,
        kw_may: kw_word0,
        tags: TagSet::exact_printed(present_trait_bits, vocab.all_traits_mask, extra_present),
        stats,
        identity: Some(def_id),
        is_token: Some(is_token),
        complete_printed: true,
    };
    (obj, has_executable)
}

/// 在无 `.tcgpak` 的跨游戏 YAML 单测冒烟模式下，根据 `CardBehaviorIR` 启发推导基础 `ObjDesc`。
pub fn infer_printed_obj_without_pack(
    ir: &CardBehaviorIR,
    def_id: u32,
    vocab: &SynergyVocab,
) -> ObjDesc {
    let mut ct_mask = 0u32;
    for eff in &ir.effects {
        let zones = match eff {
            Effect::Resolve { active_zones, .. }
            | Effect::Triggered { active_zones, .. }
            | Effect::Activated { active_zones, .. } => active_zones.as_slice(),
            Effect::ResolveWithPlayerTarget { .. } => &[],
        };
        for z in zones {
            if matches!(z.as_str(), "battlefield" | "base") {
                ct_mask |= vocab.card_type_bit("unit")
                    | vocab.card_type_bit("gear")
                    | vocab.card_type_bit("creature")
                    | vocab.card_type_bit("artifact")
                    | vocab.card_type_bit("enchantment")
                    | vocab.card_type_bit("land");
            } else if z == "battlefields" {
                ct_mask |= vocab.card_type_bit("battlefield");
            } else if z == "legend" {
                ct_mask |= vocab.card_type_bit("legend");
            } else if matches!(z.as_str(), "active" | "bench") {
                ct_mask |= vocab.card_type_bit("pokemon");
            } else if z == "attached" {
                ct_mask |= vocab.card_type_bit("energy");
            }
        }
    }
    for sa in &ir.static_abilities {
        for z in &sa.active_zones {
            if z == "battlefield" {
                ct_mask |= vocab.card_type_bit("creature")
                    | vocab.card_type_bit("enchantment")
                    | vocab.card_type_bit("artifact")
                    | vocab.card_type_bit("unit")
                    | vocab.card_type_bit("gear");
            }
        }
    }
    if ct_mask == 0 && ir.play.is_some() {
        ct_mask |= vocab.card_type_bit("spell")
            | vocab.card_type_bit("trainer")
            | vocab.card_type_bit("creature")
            | vocab.card_type_bit("enchantment")
            | vocab.card_type_bit("artifact")
            | vocab.card_type_bit("land")
            | vocab.card_type_bit("pokemon")
            | vocab.card_type_bit("energy")
            | vocab.card_type_bit("unit")
            | vocab.card_type_bit("gear");
    }
    if ct_mask == 0 {
        ct_mask = vocab.all_card_types_mask;
    }
    ObjDesc {
        card_types: ct_mask,
        controller: SeatRel::Own,
        zone_from: vocab.all_zones_mask,
        zone_to: vocab.all_zones_mask,
        kw_known: 0,
        kw_may: ObjDesc::ALL_BITS_64,
        tags: TagSet::unknown(),
        stats: [Interval::ANY; 4],
        identity: Some(def_id),
        is_token: Some(false),
        complete_printed: false,
    }
}

/// 将 `FilterExpr` 约束收紧到抽象 `ObjDesc` 上（用于从 `targets[].item_filter` / `matching` 构造产出对象描述）。
pub fn refine_obj_from_filter(
    filter: &FilterExpr,
    mut base: ObjDesc,
    vocab: &SynergyVocab,
    self_printed: &ObjDesc,
) -> ObjDesc {
    base.complete_printed = false;
    match filter {
        FilterExpr::Any {} => base,
        FilterExpr::All { filters } => {
            for f in filters {
                base = refine_obj_from_filter(f, base, vocab, self_printed);
            }
            base
        }
        FilterExpr::AnyOf { filters } => {
            if filters.is_empty() {
                return base;
            }
            let mut acc: Option<ObjDesc> = None;
            for f in filters {
                let branch = refine_obj_from_filter(f, base.clone(), vocab, self_printed);
                acc = Some(match acc {
                    None => branch,
                    Some(prev) => prev.union_overapprox(&branch),
                });
            }
            acc.unwrap_or(base)
        }
        FilterExpr::AtDeclaration { filter: inner } => {
            refine_obj_from_filter(inner, base, vocab, self_printed)
        }
        FilterExpr::CardType { card_type } => {
            let bit = vocab.card_type_bit(card_type);
            if bit != 0 {
                base.card_types &= bit;
            }
            base
        }
        FilterExpr::CardIdentity { card } => {
            if let Some(&cid) = vocab.card_ids.get(card) {
                base.identity = Some(cid);
            }
            base
        }
        FilterExpr::Entity {
            entity: EntityExpr::SelfEntity {},
        } => {
            let mut s = self_printed.clone();
            s.controller = SeatRel::Own;
            s
        }
        FilterExpr::IsToken {} => {
            base.is_token = Some(true);
            base
        }
        FilterExpr::Trait { trait_name } => {
            let bit = vocab.trait_id(trait_name);
            base.tags
                .require_tag(bit, &trait_name.to_ascii_lowercase(), true);
            base
        }
        FilterExpr::PrintedListContains { field, value, .. } => {
            if field == "keywords" {
                if let Some(bit) = vocab.keyword_bit(value) {
                    base.kw_known |= bit;
                    base.kw_may |= bit;
                }
            } else if matches!(
                field.as_str(),
                "tags" | "domains" | "super_types" | "supertypes" | "subtypes" | "traits"
            ) {
                let bit = vocab.trait_id(value);
                base.tags
                    .require_tag(bit, &value.to_ascii_lowercase(), true);
            }
            base
        }
        FilterExpr::Keyword { keyword } => {
            if let Some(bit) = vocab.keyword_bit(keyword) {
                base.kw_known |= bit;
                base.kw_may |= bit;
            }
            base
        }
        FilterExpr::ControlledBy { player } | FilterExpr::OwnedBy { player } => {
            let rel = eval_player_rel(player, false);
            if let Some(m) = base.controller.meet(rel) {
                base.controller = m;
            } else {
                base.controller = rel;
            }
            base
        }
        FilterExpr::ZoneKind { zone } => {
            let bit = vocab.zone_bit(zone);
            if bit != 0 {
                base.zone_from &= bit;
                base.zone_to &= bit;
            }
            base
        }
        FilterExpr::InZone { zone } => {
            let (mask, owner_rel) = eval_zone_mask_and_owner(zone, vocab, false);
            base.zone_from &= mask;
            base.zone_to &= mask;
            if owner_rel != SeatRel::Any
                && let Some(m) = base.controller.meet(owner_rel)
            {
                base.controller = m;
            }
            base
        }
        FilterExpr::Not { filter: inner } => match inner.as_ref() {
            FilterExpr::ControlledBy { player } | FilterExpr::OwnedBy { player } => {
                let rel = eval_player_rel(player, false).invert();
                if let Some(m) = base.controller.meet(rel) {
                    base.controller = m;
                }
                base
            }
            FilterExpr::CardType { card_type } => {
                let bit = vocab.card_type_bit(card_type);
                if bit != 0 {
                    base.card_types &= !bit;
                }
                base
            }
            FilterExpr::IsToken {} => {
                base.is_token = Some(false);
                base
            }
            _ => base,
        },
        FilterExpr::Compare {
            comparison,
            left:
                IntExpr::PrintedStat {
                    entity: EntityExpr::CurrentTarget {} | EntityExpr::RootCandidate {},
                    stat,
                },
            right: IntExpr::Constant { value },
        } => {
            if let Some(&slot) = vocab.stat_slots.get(stat) {
                let bound = match comparison {
                    Comparison::Equal {} => Interval::exact(*value),
                    Comparison::Less {} => Interval::at_most(value.saturating_sub(1)),
                    Comparison::LessOrEqual {} => Interval::at_most(*value),
                    Comparison::Greater {} => Interval::at_least(value.saturating_add(1)),
                    Comparison::GreaterOrEqual {} => Interval::at_least(*value),
                    Comparison::NotEqual {} => Interval::ANY,
                };
                base.stats[slot] = base.stats[slot].intersect(bound);
            }
            base
        }
        _ => base,
    }
}

struct ExtractEnv<'a> {
    vocab: &'a SynergyVocab,
    intent_events: &'a IntentEventsTable,
    dialect_ops: &'a DialectOpSignaturesTable,
    all_printed: &'a BTreeMap<u32, ObjDesc>,
    subroutines: BTreeMap<&'a str, &'a Subroutine>,
    strict_tables: bool,
}

#[derive(Clone, Default)]
struct ScopeBindings {
    targets: BTreeMap<String, (ObjDesc, Option<FilterExpr>)>,
    registers: BTreeMap<String, (ObjDesc, Option<FilterExpr>)>,
    first_play_target: Option<(ObjDesc, Option<FilterExpr>)>,
    optional: bool,
    usage_limited: bool,
    timing: Timing,
}

impl ScopeBindings {
    fn resolve_entity(
        &self,
        expr: &EntityExpr,
        self_printed: &ObjDesc,
        vocab: &SynergyVocab,
    ) -> (ObjDesc, Option<FilterExpr>) {
        match expr {
            EntityExpr::SelfEntity {} => {
                let mut s = self_printed.clone();
                s.controller = SeatRel::Own;
                (s, None)
            }
            EntityExpr::Target { bind } => self.targets.get(bind).cloned().unwrap_or_else(|| {
                (
                    ObjDesc::any(vocab.all_card_types_mask, vocab.all_zones_mask),
                    None,
                )
            }),
            EntityExpr::Register { name } | EntityExpr::Input { name } => self
                .registers
                .get(name)
                .or_else(|| self.targets.get(name))
                .cloned()
                .unwrap_or_else(|| {
                    (
                        ObjDesc::any(vocab.all_card_types_mask, vocab.all_zones_mask),
                        None,
                    )
                }),
            EntityExpr::CurrentTarget {} | EntityExpr::RootCandidate {} => (
                ObjDesc::any(vocab.all_card_types_mask, vocab.all_zones_mask),
                None,
            ),
        }
    }

    fn resolve_entity_set(
        &self,
        expr: &EntitySetExpr,
        self_printed: &ObjDesc,
        vocab: &SynergyVocab,
    ) -> (ObjDesc, Option<FilterExpr>) {
        match expr {
            EntitySetExpr::Target { bind } => {
                self.targets.get(bind).cloned().unwrap_or_else(|| {
                    (
                        ObjDesc::any(vocab.all_card_types_mask, vocab.all_zones_mask),
                        None,
                    )
                })
            }
            EntitySetExpr::Register { name } | EntitySetExpr::Input { name } => self
                .registers
                .get(name)
                .or_else(|| self.targets.get(name))
                .cloned()
                .unwrap_or_else(|| {
                    (
                        ObjDesc::any(vocab.all_card_types_mask, vocab.all_zones_mask),
                        None,
                    )
                }),
            EntitySetExpr::Entities { entities } => {
                let mut acc: Option<ObjDesc> = None;
                for e in entities {
                    let (o, _) = self.resolve_entity(e, self_printed, vocab);
                    acc = Some(match acc {
                        None => o,
                        Some(prev) => prev.union_overapprox(&o),
                    });
                }
                (
                    acc.unwrap_or_else(|| {
                        ObjDesc::any(vocab.all_card_types_mask, vocab.all_zones_mask)
                    }),
                    None,
                )
            }
            EntitySetExpr::Matching { filter } => {
                let base = ObjDesc::any(vocab.all_card_types_mask, vocab.all_zones_mask);
                (
                    refine_obj_from_filter(filter, base, vocab, self_printed),
                    Some((**filter).clone()),
                )
            }
            EntitySetExpr::Filtered { entities, filter } => {
                let (base, prev_f) = self.resolve_entity_set(entities, self_printed, vocab);
                let combined_f = match prev_f {
                    Some(pf) => FilterExpr::All {
                        filters: vec![pf, (**filter).clone()],
                    },
                    None => (**filter).clone(),
                };
                (
                    refine_obj_from_filter(filter, base, vocab, self_printed),
                    Some(combined_f),
                )
            }
            EntitySetExpr::ZoneMembers { zone, filter } => {
                let mut base = ObjDesc::any(vocab.all_card_types_mask, vocab.all_zones_mask);
                let (zmask, zowner) = eval_zone_mask_and_owner(zone, vocab, false);
                base.zone_from &= zmask;
                base.zone_to &= zmask;
                if zowner != SeatRel::Any {
                    base.controller = zowner;
                }
                let combined = FilterExpr::All {
                    filters: vec![
                        FilterExpr::InZone { zone: zone.clone() },
                        (**filter).clone(),
                    ],
                };
                (
                    refine_obj_from_filter(filter, base, vocab, self_printed),
                    Some(combined),
                )
            }
            EntitySetExpr::ZonePrefix { zone, .. } => {
                let mut base = ObjDesc::any(vocab.all_card_types_mask, vocab.all_zones_mask);
                let (zmask, zowner) = eval_zone_mask_and_owner(zone, vocab, false);
                base.zone_from &= zmask;
                base.zone_to &= zmask;
                if zowner != SeatRel::Any {
                    base.controller = zowner;
                }
                (base, Some(FilterExpr::InZone { zone: zone.clone() }))
            }
        }
    }
}

fn rule_suppression_bit_from_name(name: &str) -> u8 {
    match name {
        "score" => rule_suppression_bits::SCORE,
        "attack" | "assign_combat_damage" => rule_suppression_bits::ATTACK,
        "draw" => rule_suppression_bits::DRAW,
        "remove_all_abilities" | "ability" => rule_suppression_bits::ABILITY,
        "play_unit" | "play_spell" | "play_away_from_base" => rule_suppression_bits::PLAY_CARD,
        "ready_by_effect" | "resource" => rule_suppression_bits::RESOURCE,
        "move" | "move_to_base" | "move_by_opponent" => rule_suppression_bits::MOVE,
        _ => 0,
    }
}

fn classify_modifier(
    modifier: &Modifier,
    vocab: &SynergyVocab,
) -> (Option<ModPolarity>, bool, bool, u8) {
    // 返回 (polarity, boosts_might, negative_lethal_stat, suppressed_rule_bits)
    match modifier {
        Modifier::Stat {
            stat,
            operation,
            amount,
        } => {
            let is_might_like = matches!(
                stat.as_str(),
                "might" | "combat_might" | "might_bonus" | "power" | "toughness" | "hp"
            );
            match operation {
                StatOperation::Set {} => (Some(ModPolarity::Positive), is_might_like, true, 0),
                StatOperation::Multiply {} => {
                    if let IntExpr::Constant { value } = amount {
                        if *value > 1 {
                            (Some(ModPolarity::Positive), is_might_like, false, 0)
                        } else {
                            (Some(ModPolarity::Suppress), false, true, 0)
                        }
                    } else {
                        (Some(ModPolarity::Positive), is_might_like, true, 0)
                    }
                }
                StatOperation::Add {} => match amount {
                    IntExpr::Constant { value } if *value > 0 => {
                        (Some(ModPolarity::Positive), is_might_like, false, 0)
                    }
                    IntExpr::Constant { value } if *value < 0 => (None, false, is_might_like, 0),
                    IntExpr::Constant { .. } => (None, false, false, 0),
                    // 动态加减值（如正数计数加成或 chosen_might_penalty）做过近似双标
                    IntExpr::Negate { .. } => (None, false, is_might_like, 0),
                    _ => (Some(ModPolarity::Positive), is_might_like, is_might_like, 0),
                },
            }
        }
        Modifier::SwapStats { .. } => (Some(ModPolarity::Positive), true, true, 0),
        Modifier::AddKeyword { keyword, .. } => {
            let boosts = keyword == "Assault";
            (Some(ModPolarity::Positive), boosts, false, 0)
        }
        Modifier::CopyOnAttach {}
        | Modifier::AddTrait { .. }
        | Modifier::AddType { .. }
        | Modifier::SetTypes { .. }
        | Modifier::GrantPlay { .. }
        | Modifier::GrantActivation { .. }
        | Modifier::PlayCostDiscount { .. } => (Some(ModPolarity::Positive), false, false, 0),
        Modifier::RemoveKeyword { .. }
        | Modifier::RemoveTrait { .. }
        | Modifier::RemoveType { .. } => (
            Some(ModPolarity::Suppress),
            false,
            false,
            rule_suppression_bits::ABILITY,
        ),
        Modifier::RemoveAllAbilities {} => (
            Some(ModPolarity::Suppress),
            false,
            false,
            rule_suppression_bits::ABILITY,
        ),
        Modifier::PlayCostIncrease { .. } => (
            Some(ModPolarity::Suppress),
            false,
            false,
            rule_suppression_bits::PLAY_CARD,
        ),
        Modifier::SetController { .. } => {
            let _ = vocab;
            (None, false, false, 0)
        }
        Modifier::Restrict { restriction } => match restriction {
            Restriction::Target { by, .. } => {
                let rel = by
                    .as_ref()
                    .map_or(SeatRel::Any, |p| eval_player_rel(p, false));
                if rel != SeatRel::Own {
                    (Some(ModPolarity::Positive), false, false, 0)
                } else {
                    (Some(ModPolarity::Suppress), false, false, 0)
                }
            }
            Restriction::Action { action, by, .. } => {
                // `enter_exhausted*` / `token_enter_exhausted` 的压制实际上让己方单位「进场重置」（正向增益！）
                if matches!(
                    action.as_str(),
                    "enter_exhausted"
                        | "enter_exhausted_at_battlefield"
                        | "token_enter_exhausted"
                        | "counter_friendly"
                        | "counter_spell"
                        | "move_by_opponent"
                ) {
                    return (Some(ModPolarity::Positive), false, false, 0);
                }
                let by_rel = by
                    .as_ref()
                    .map_or(SeatRel::Any, |p| eval_player_rel(p, false));
                let rbit = rule_suppression_bit_from_name(action);
                if by_rel == SeatRel::Own {
                    (None, false, false, 0)
                } else {
                    (Some(ModPolarity::Suppress), false, false, rbit)
                }
            }
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn push_produced_event(
    sig: &mut CardSignature,
    env: &ExtractEnv<'_>,
    event_name: &str,
    mut obj: ObjDesc,
    player: SeatRel,
    via: PortVia,
    scope: &ScopeBindings,
    counter: Option<String>,
) {
    let Some(ev_spec) = env.intent_events.events.get(event_name) else {
        return;
    };
    if !ev_spec.required_card_types.is_empty() {
        let mut req_mask = 0u32;
        for ct in &ev_spec.required_card_types {
            req_mask |= env.vocab.card_type_bit(ct);
        }
        if req_mask != 0 {
            if obj.card_types & req_mask == 0 {
                // 主体类型与该方言事件不兼容（例如装备被消灭不会产出 unit_dies）
                return;
            }
            obj.card_types &= req_mask;
            obj.complete_printed = false;
        }
    }
    if matches!(
        event_name,
        "unit_dies" | "gear_dies" | "unit_killed" | "unit_deaths"
    ) {
        obj.zone_to |= env.vocab.zone_bit("trash")
            | env.vocab.zone_bit("graveyard")
            | env.vocab.zone_bit("banish");
    }
    let dialect_event = env
        .vocab
        .events
        .get(event_name)
        .copied()
        .unwrap_or(u16::MAX);
    sig.produces.push(Port {
        event_class: ev_spec.event_class,
        dialect_event,
        event_name: event_name.to_owned(),
        obj,
        player,
        via,
        timing: scope.timing,
        optional: scope.optional,
        usage_limited: scope.usage_limited,
        self_subject_only: false,
        counter,
        resource: None,
        filter_ast: None,
        completed_play_filter: None,
    });
}

/// 添加单张卡的自身生命周期产出端口（不依赖效果体，由牌种、打出路径与印刷关键词决定）。
fn add_self_lifecycle_ports(
    sig: &mut CardSignature,
    ir: Option<&CardBehaviorIR>,
    env: &ExtractEnv<'_>,
) {
    let vocab = env.vocab;
    let scope = ScopeBindings::default();
    let unit_bit = vocab.card_type_bit("unit")
        | vocab.card_type_bit("creature")
        | vocab.card_type_bit("pokemon");
    let gear_bit = vocab.card_type_bit("gear")
        | vocab.card_type_bit("artifact")
        | vocab.card_type_bit("enchantment");
    let spell_bit = vocab.card_type_bit("spell") | vocab.card_type_bit("trainer");
    let rune_bit =
        vocab.card_type_bit("rune") | vocab.card_type_bit("land") | vocab.card_type_bit("energy");
    let is_unit = sig.printed.card_types & unit_bit != 0;
    let is_gear = sig.printed.card_types & gear_bit != 0;
    let is_spell = sig.printed.card_types & spell_bit != 0;
    let is_rune = sig.printed.card_types & rune_bit != 0;
    let is_token = sig.printed.is_token == Some(true);

    if is_unit || is_gear || is_spell {
        let mut play_obj = sig.printed.clone();
        let hand_bit = vocab.zone_bit("hand");
        let board_or_trash = if is_spell {
            vocab.zone_bit("trash") | vocab.zone_bit("banish") | vocab.zone_bit("chain")
        } else {
            vocab.board_zones_mask
        };
        play_obj.zone_from = if is_token {
            vocab.all_zones_mask
        } else if hand_bit != 0 {
            hand_bit
        } else {
            vocab.all_zones_mask
        };
        if let Some(play) = ir.and_then(|c| c.play.as_ref()) {
            if let Some(def) = &play.default {
                for oz in &def.origin_zones {
                    play_obj.zone_from |= vocab.zone_bit(oz);
                }
            }
            for alt in &play.alt_routes {
                for oz in &alt.origin_zones {
                    play_obj.zone_from |= vocab.zone_bit(oz);
                }
            }
            if play.concealed.is_some() {
                play_obj.zone_from |= vocab.zone_bit("concealed");
            }
        }
        let has_hidden = !is_token
            && (ir
                .and_then(|c| c.play.as_ref())
                .is_some_and(|p| p.concealed.is_some())
                || vocab
                    .keyword_bit("Hidden")
                    .is_some_and(|b| sig.printed.kw_may & b != 0));
        if has_hidden {
            play_obj.zone_from |= vocab.zone_bit("concealed");
            let mut site_obj = ObjDesc::any(
                vocab.card_type_bit("battlefield"),
                vocab.zone_bit("battlefield") | vocab.zone_bit("battlefields"),
            );
            site_obj.controller = SeatRel::Any;
            push_produced_event(
                sig,
                env,
                "hide_at_battlefield",
                site_obj,
                SeatRel::Own,
                PortVia::EffectBody,
                &scope,
                None,
            );
        }
        play_obj.zone_to = if board_or_trash != 0 {
            board_or_trash
        } else {
            vocab.all_zones_mask
        };
        for ev in [
            "immediate_completed_play",
            "completed_play_before_observers",
            "play_card",
            "completed_play",
            "completed_play_with_return",
            "completed_play_after_observers",
            "permanent_enters",
        ] {
            push_produced_event(
                sig,
                env,
                ev,
                play_obj.clone(),
                SeatRel::Own,
                PortVia::SelfLifecycle,
                &scope,
                None,
            );
        }
        // 法术自带或受 Flow 授予从坟墓打出时结算后进入放逐区
        if is_spell {
            let mut banish_obj = sig.printed.clone();
            banish_obj.zone_to = vocab.zone_bit("banish");
            push_produced_event(
                sig,
                env,
                "owned_card_banished",
                banish_obj,
                SeatRel::Own,
                PortVia::SelfLifecycle,
                &scope,
                None,
            );
        }
    }

    if is_unit {
        let mut board_self = sig.printed.clone();
        board_self.zone_from = vocab.board_zones_mask;
        board_self.zone_to = vocab.board_zones_mask
            | vocab.zone_bit("trash")
            | vocab.zone_bit("hand")
            | vocab.zone_bit("banish");
        for ev in [
            "move",
            "immediate_move",
            "battlefield_unit_departed",
            "attack",
            "defend",
            "combat_role_alone",
            "combat_member_win",
            "combat_member_end",
            "conquer",
            "attacking_combat_conquer",
            "uncontrolled_conquer",
            "hold",
            "hold_with_hidden",
            "unit_dies",
            "unit_deaths",
            "board_departure",
            "unit_returned_to_hand",
            "owned_card_banished",
            "unit_damaged",
            "orientation_changed",
            "permanent_enters",
        ] {
            push_produced_event(
                sig,
                env,
                ev,
                board_self.clone(),
                SeatRel::Own,
                PortVia::SelfLifecycle,
                &scope,
                None,
            );
        }
        // 任意在场单位在进场、移动、交锋或受护盾/光环/装备修正时均可能作为事件主体越过战力阈值
        for ev in ["might_threshold_up", "might_ten_threshold_up"] {
            push_produced_event(
                sig,
                env,
                ev,
                board_self.clone(),
                SeatRel::Own,
                PortVia::SelfLifecycle,
                &scope,
                None,
            );
        }
        // 任意在场单位均可在战场交锋中击杀敌方在场单位，触发敌方或延迟监听的死亡事件
        let bf_mask = vocab.zone_bit("battlefield") | vocab.zone_bit("battlefields");
        let combat_zones = if bf_mask != 0 {
            bf_mask
        } else {
            vocab.board_zones_mask
        };
        let mut combat_victim = ObjDesc::any(vocab.card_type_bit("unit"), combat_zones);
        combat_victim.controller = SeatRel::Opp;
        combat_victim.zone_to =
            vocab.zone_bit("trash") | vocab.zone_bit("graveyard") | vocab.zone_bit("banish");
        for ev in ["unit_dies", "unit_killed", "unit_deaths", "board_departure"] {
            push_produced_event(
                sig,
                env,
                ev,
                combat_victim.clone(),
                SeatRel::Own,
                PortVia::EffectBody,
                &scope,
                None,
            );
        }
    }

    let has_activated = ir.is_some_and(|c| {
        c.effects
            .iter()
            .any(|e| matches!(e, Effect::Activated { .. }))
    });
    if has_activated {
        let mut act_self = sig.printed.clone();
        act_self.zone_from = vocab.board_zones_mask | vocab.zone_bit("legend");
        push_produced_event(
            sig,
            env,
            "completed_activation",
            act_self,
            SeatRel::Own,
            PortVia::SelfLifecycle,
            &scope,
            None,
        );
    }

    if is_gear {
        let mut gear_self = sig.printed.clone();
        gear_self.zone_from = vocab.board_zones_mask;
        gear_self.zone_to = vocab.board_zones_mask
            | vocab.zone_bit("trash")
            | vocab.zone_bit("banish")
            | vocab.zone_bit("hand");
        for ev in [
            "gear_dies",
            "board_departure",
            "owned_card_banished",
            "orientation_changed",
            "permanent_enters",
        ] {
            push_produced_event(
                sig,
                env,
                ev,
                gear_self.clone(),
                SeatRel::Own,
                PortVia::SelfLifecycle,
                &scope,
                None,
            );
        }
        let has_equip = vocab
            .keyword_bit("Equip")
            .is_some_and(|b| sig.printed.kw_may & b != 0)
            || sig
                .printed
                .tags
                .test(vocab.trait_id("Equipment"), "equipment", true)
                .may_hold();
        if has_activated || has_equip {
            for ev in ["gear_activated", "completed_activation"] {
                push_produced_event(
                    sig,
                    env,
                    ev,
                    gear_self.clone(),
                    SeatRel::Own,
                    PortVia::SelfLifecycle,
                    &scope,
                    None,
                );
            }
        }
        if has_equip {
            let mut host_unit = ObjDesc::any(vocab.card_type_bit("unit"), vocab.board_zones_mask);
            host_unit.controller = SeatRel::Own;
            for ev in ["equipment_attached", "target_declared"] {
                push_produced_event(
                    sig,
                    env,
                    ev,
                    host_unit.clone(),
                    SeatRel::Own,
                    PortVia::EffectBody,
                    &scope,
                    None,
                );
            }
            sig.modifies.push(ModPort {
                polarity: ModPolarity::Positive,
                target: host_unit,
                layer: "equip_attachment".to_owned(),
                boosts_might: true,
                suppressed_rule_bits: 0,
                filter_ast: Some(FilterExpr::All {
                    filters: vec![
                        FilterExpr::CardType {
                            card_type: "unit".to_owned(),
                        },
                        FilterExpr::ControlledBy {
                            player: PlayerExpr::Actor {},
                        },
                    ],
                }),
            });
        }
    }

    if is_rune {
        let rune_self = sig.printed.clone();
        for ev in ["rune_recycled", "orientation_changed", "permanent_enters"] {
            push_produced_event(
                sig,
                env,
                ev,
                rune_self.clone(),
                SeatRel::Own,
                PortVia::SelfLifecycle,
                &scope,
                None,
            );
        }
    }

    // 跨游戏兜底：若某规则集尚未定义方言级出牌/进场事件名（如 PTCG 最小复现集），
    // 为可入场/可打出卡牌补齐通用 EventClass 生命周期端口（dialect_event = u16::MAX）。
    if (is_unit || is_gear || is_spell || is_rune)
        && !sig
            .produces
            .iter()
            .any(|p| matches!(p.event_class, EventClass::Play | EventClass::Enter))
    {
        let mut self_obj = sig.printed.clone();
        self_obj.zone_to = if is_spell {
            vocab.all_zones_mask
        } else if vocab.board_zones_mask != 0 {
            vocab.board_zones_mask
        } else {
            vocab.all_zones_mask
        };
        sig.produces.push(Port {
            event_class: if is_rune {
                EventClass::Enter
            } else {
                EventClass::Play
            },
            dialect_event: u16::MAX,
            event_name: String::new(),
            obj: self_obj,
            player: SeatRel::Own,
            via: PortVia::SelfLifecycle,
            timing: scope.timing,
            optional: false,
            usage_limited: false,
            self_subject_only: false,
            counter: None,
            resource: None,
            filter_ast: None,
            completed_play_filter: None,
        });
    }
}

/// 扫描布尔条件式中的计数器读取、机制型资源读取（如 `experience`）与状态过滤依赖，生成 `Condition` 消费端口。
fn walk_condition_consumes(
    cond: &BoolExpr,
    sig: &mut CardSignature,
    env: &ExtractEnv<'_>,
    scope: &ScopeBindings,
) {
    match cond {
        BoolExpr::Not { value } => walk_condition_consumes(value, sig, env, scope),
        BoolExpr::All { conditions } | BoolExpr::Any { conditions } => {
            for c in conditions {
                walk_condition_consumes(c, sig, env, scope);
            }
        }
        BoolExpr::Compare { left, right, .. } => {
            walk_int_consumes(left, sig, env, scope);
            walk_int_consumes(right, sig, env, scope);
        }
        BoolExpr::Matches { entity, filter } => {
            if !matches!(entity, EntityExpr::SelfEntity {}) {
                let mut obj = ObjDesc::any(env.vocab.all_card_types_mask, env.vocab.all_zones_mask);
                obj = refine_obj_from_filter(filter, obj, env.vocab, &sig.printed);
                sig.consumes.push(Port {
                    event_class: EventClass::Enter,
                    dialect_event: u16::MAX,
                    event_name: String::new(),
                    obj,
                    player: SeatRel::Own,
                    via: PortVia::Condition,
                    timing: scope.timing,
                    optional: scope.optional,
                    usage_limited: scope.usage_limited,
                    self_subject_only: false,
                    counter: None,
                    resource: None,
                    filter_ast: Some((**filter).clone()),
                    completed_play_filter: None,
                });
            }
            walk_filter_nested_consumes(filter, sig, env, scope);
        }
        BoolExpr::EntityEventThisTurn { event, .. } => {
            if let Some(ev_spec) = env.intent_events.events.get(event) {
                sig.consumes.push(Port {
                    event_class: ev_spec.event_class,
                    dialect_event: env.vocab.events.get(event).copied().unwrap_or(u16::MAX),
                    event_name: event.clone(),
                    obj: ObjDesc::any(env.vocab.all_card_types_mask, env.vocab.all_zones_mask),
                    player: SeatRel::Own,
                    via: PortVia::Condition,
                    timing: scope.timing,
                    optional: scope.optional,
                    usage_limited: scope.usage_limited,
                    self_subject_only: false,
                    counter: None,
                    resource: None,
                    filter_ast: None,
                    completed_play_filter: None,
                });
            }
        }
        _ => {}
    }
}

fn walk_filter_nested_consumes(
    filter: &FilterExpr,
    sig: &mut CardSignature,
    env: &ExtractEnv<'_>,
    scope: &ScopeBindings,
) {
    match filter {
        FilterExpr::All { filters } | FilterExpr::AnyOf { filters } => {
            for f in filters {
                walk_filter_nested_consumes(f, sig, env, scope);
            }
        }
        FilterExpr::Not { filter: inner } | FilterExpr::AtDeclaration { filter: inner } => {
            walk_filter_nested_consumes(inner, sig, env, scope);
        }
        FilterExpr::Compare { left, right, .. } => {
            walk_int_consumes(left, sig, env, scope);
            walk_int_consumes(right, sig, env, scope);
        }
        _ => {}
    }
}

fn walk_int_consumes(
    expr: &IntExpr,
    sig: &mut CardSignature,
    env: &ExtractEnv<'_>,
    scope: &ScopeBindings,
) {
    match expr {
        IntExpr::Counter { counter, .. } => {
            // 仅将可由卡牌能力正向前置产出的计数标记建模为 ENABLES 消费端口
            if matches!(
                counter.as_str(),
                "buff" | "empowered" | "stunned" | "double_damage" | "shield_value" | "equipped"
            ) {
                let mut obj = ObjDesc::any(
                    env.vocab.card_type_bit("unit") | env.vocab.card_type_bit("gear"),
                    env.vocab.board_zones_mask,
                );
                obj.controller = SeatRel::Own;
                sig.consumes.push(Port {
                    event_class: EventClass::Counter,
                    dialect_event: u16::MAX,
                    event_name: String::new(),
                    obj,
                    player: SeatRel::Own,
                    via: PortVia::Condition,
                    timing: scope.timing,
                    optional: scope.optional,
                    usage_limited: scope.usage_limited,
                    self_subject_only: false,
                    counter: Some(counter.clone()),
                    resource: None,
                    filter_ast: None,
                    completed_play_filter: None,
                });
            }
        }
        IntExpr::PlayerResource { player, resource } => {
            if !env.vocab.is_basic_resource(resource) {
                let rel = eval_player_rel(player, false);
                sig.consumes.push(Port {
                    event_class: EventClass::Resource,
                    dialect_event: u16::MAX,
                    event_name: String::new(),
                    obj: ObjDesc::any(env.vocab.all_card_types_mask, env.vocab.all_zones_mask),
                    player: rel,
                    via: PortVia::Condition,
                    timing: scope.timing,
                    optional: scope.optional,
                    usage_limited: scope.usage_limited,
                    self_subject_only: false,
                    counter: None,
                    resource: Some(resource.clone()),
                    filter_ast: None,
                    completed_play_filter: None,
                });
            }
        }
        IntExpr::Count { entities } => {
            let (obj, f_ast) = scope.resolve_entity_set(entities, &sig.printed, env.vocab);
            // 若计数带有明确具体标签/身份/墓地区域约束，记为条件消费
            let trash_or_banish = env.vocab.zone_bit("trash") | env.vocab.zone_bit("banish");
            if obj.tags.known_mask != 0
                || !obj.tags.extra_known.is_empty()
                || obj.identity.is_some()
                || obj.is_token == Some(true)
                || (obj.zone_from & trash_or_banish != 0 && obj.zone_from & !trash_or_banish == 0)
            {
                sig.consumes.push(Port {
                    event_class: EventClass::Enter,
                    dialect_event: u16::MAX,
                    event_name: String::new(),
                    obj,
                    player: SeatRel::Own,
                    via: PortVia::Condition,
                    timing: scope.timing,
                    optional: scope.optional,
                    usage_limited: scope.usage_limited,
                    self_subject_only: false,
                    counter: None,
                    resource: None,
                    filter_ast: f_ast,
                    completed_play_filter: None,
                });
            }
        }
        IntExpr::If {
            condition,
            then,
            otherwise,
        } => {
            walk_condition_consumes(condition, sig, env, scope);
            walk_int_consumes(then, sig, env, scope);
            walk_int_consumes(otherwise, sig, env, scope);
        }
        IntExpr::Add { left, right }
        | IntExpr::Subtract { left, right }
        | IntExpr::Multiply { left, right }
        | IntExpr::Divide { left, right }
        | IntExpr::Remainder { left, right }
        | IntExpr::Min { left, right }
        | IntExpr::Max { left, right } => {
            walk_int_consumes(left, sig, env, scope);
            walk_int_consumes(right, sig, env, scope);
        }
        IntExpr::Negate { value } => walk_int_consumes(value, sig, env, scope),
        _ => {}
    }
}

fn extract_cost_bundle(
    bundle: &CostBundle,
    sig: &mut CardSignature,
    env: &ExtractEnv<'_>,
    scope: &mut ScopeBindings,
) {
    for stage in &bundle.stages {
        for cost in &stage.payments {
            match cost {
                Cost::Resource { resource, .. } => {
                    if !env.vocab.is_basic_resource(resource) {
                        sig.consumes.push(Port {
                            event_class: EventClass::Resource,
                            dialect_event: u16::MAX,
                            event_name: String::new(),
                            obj: ObjDesc::any(
                                env.vocab.all_card_types_mask,
                                env.vocab.all_zones_mask,
                            ),
                            player: SeatRel::Own,
                            via: PortVia::Cost,
                            timing: scope.timing,
                            optional: scope.optional,
                            usage_limited: scope.usage_limited,
                            self_subject_only: false,
                            counter: None,
                            resource: Some(resource.clone()),
                            filter_ast: None,
                            completed_play_filter: None,
                        });
                    }
                }
                Cost::Object {
                    action,
                    candidates,
                    bind,
                    ..
                } => {
                    let is_self_only = matches!(
                        candidates,
                        FilterExpr::Entity {
                            entity: EntityExpr::SelfEntity {}
                        }
                    ) || matches!(
                        candidates,
                        FilterExpr::All { filters }
                            if filters.iter().any(|f| matches!(
                                f,
                                FilterExpr::Entity {
                                    entity: EntityExpr::SelfEntity {}
                                }
                            ))
                    );
                    let mut obj = refine_obj_from_filter(
                        candidates,
                        ObjDesc::any(env.vocab.all_card_types_mask, env.vocab.all_zones_mask),
                        env.vocab,
                        &sig.printed,
                    );
                    if let Some(b) = bind {
                        scope
                            .registers
                            .insert(b.clone(), (obj.clone(), Some(candidates.clone())));
                    }
                    if !is_self_only && !matches!(action, ObjectCostAction::Exhaust {}) {
                        let counter_req = match action {
                            ObjectCostAction::RemoveCounter { counter, .. } => {
                                Some(counter.clone())
                            }
                            _ => None,
                        };
                        sig.consumes.push(Port {
                            event_class: if counter_req.is_some() {
                                EventClass::Counter
                            } else {
                                EventClass::Leave
                            },
                            dialect_event: u16::MAX,
                            event_name: String::new(),
                            obj: obj.clone(),
                            player: SeatRel::Own,
                            via: PortVia::Cost,
                            timing: scope.timing,
                            optional: scope.optional,
                            usage_limited: scope.usage_limited,
                            self_subject_only: false,
                            counter: counter_req,
                            resource: None,
                            filter_ast: Some(candidates.clone()),
                            completed_play_filter: None,
                        });
                    }
                    // 支付对象费用同时也会在规则引擎内造成真实事件产出（如献祭友军触发死亡、弃手牌入坟等）！
                    match action {
                        ObjectCostAction::Discard {} => {
                            obj.zone_to = env.vocab.zone_bit("trash")
                                | env.vocab.zone_bit("discard")
                                | env.vocab.zone_bit("graveyard");
                            push_produced_event(
                                sig,
                                env,
                                "board_departure",
                                obj,
                                SeatRel::Own,
                                PortVia::Cost,
                                scope,
                                None,
                            );
                        }
                        ObjectCostAction::Sacrifice {} | ObjectCostAction::Destroy {} => {
                            obj.zone_to =
                                env.vocab.zone_bit("trash") | env.vocab.zone_bit("graveyard");
                            for ev in [
                                "unit_dies",
                                "gear_dies",
                                "unit_killed",
                                "unit_deaths",
                                "board_departure",
                                "owned_card_banished",
                            ] {
                                push_produced_event(
                                    sig,
                                    env,
                                    ev,
                                    obj.clone(),
                                    SeatRel::Own,
                                    PortVia::Cost,
                                    scope,
                                    None,
                                );
                            }
                        }
                        ObjectCostAction::Exhaust {} => {
                            for ev in ["orientation_changed", "exhaust_three_allies"] {
                                push_produced_event(
                                    sig,
                                    env,
                                    ev,
                                    obj.clone(),
                                    SeatRel::Own,
                                    PortVia::Cost,
                                    scope,
                                    None,
                                );
                            }
                        }
                        ObjectCostAction::Move { destination }
                        | ObjectCostAction::Recycle { destination } => {
                            let (zmask, _) =
                                eval_zone_mask_and_owner(destination, env.vocab, false);
                            obj.zone_to = zmask;
                            for ev in ["board_departure", "owned_card_banished", "rune_recycled"] {
                                push_produced_event(
                                    sig,
                                    env,
                                    ev,
                                    obj.clone(),
                                    SeatRel::Own,
                                    PortVia::Cost,
                                    scope,
                                    None,
                                );
                            }
                        }
                        ObjectCostAction::RemoveCounter { counter, .. } => {
                            if counter == "buff" {
                                push_produced_event(
                                    sig,
                                    env,
                                    "buff_spent",
                                    obj,
                                    SeatRel::Own,
                                    PortVia::Cost,
                                    scope,
                                    Some("buff".to_owned()),
                                );
                            }
                        }
                        ObjectCostAction::Reveal {} => {}
                    }
                }
                _ => {}
            }
        }
    }
}

fn register_targets(
    targets: &[TargetSpec],
    sig: &mut CardSignature,
    env: &ExtractEnv<'_>,
    scope: &mut ScopeBindings,
    is_play_level: bool,
) {
    for (idx, t) in targets.iter().enumerate() {
        let obj = refine_obj_from_filter(
            &t.item_filter,
            ObjDesc::any(env.vocab.all_card_types_mask, env.vocab.all_zones_mask),
            env.vocab,
            &sig.printed,
        );
        if is_play_level && idx == 0 && scope.first_play_target.is_none() {
            scope.first_play_target = Some((obj.clone(), Some(t.item_filter.clone())));
        }
        scope
            .targets
            .insert(t.bind.clone(), (obj.clone(), Some(t.item_filter.clone())));
        walk_filter_nested_consumes(&t.item_filter, sig, env, scope);
        push_produced_event(
            sig,
            env,
            "target_declared",
            obj.clone(),
            SeatRel::Own,
            PortVia::EffectBody,
            scope,
            None,
        );
        // 仅对己方或带特定牌种/标签/计数前置的目标登记 ENABLES 消费端口（纯敌方目标属于 ANSWERS，不是己方前置）
        if obj.controller != SeatRel::Opp {
            sig.consumes.push(Port {
                event_class: EventClass::Enter,
                dialect_event: u16::MAX,
                event_name: String::new(),
                obj,
                player: SeatRel::Own,
                via: PortVia::Target,
                timing: scope.timing,
                optional: scope.optional || t.count[0] == 0,
                usage_limited: scope.usage_limited,
                self_subject_only: false,
                counter: None,
                resource: None,
                filter_ast: Some(t.item_filter.clone()),
                completed_play_filter: None,
            });
        }
    }
}

fn extract_play_grant(
    grant: &PlayGrant,
    is_self_route: bool,
    sig: &mut CardSignature,
    env: &ExtractEnv<'_>,
    scope: &mut ScopeBindings,
) {
    if let Some(cond) = &grant.condition {
        walk_condition_consumes(cond, sig, env, scope);
    }
    if let CostOverride::Alternative { cost } = &grant.cost_override {
        extract_cost_bundle(cost, sig, env, scope);
    }
    let non_hand_zones: Vec<&String> = grant
        .origin_zones
        .iter()
        .filter(|z| z.as_str() != "hand")
        .collect();
    if is_self_route {
        // 自身可从坟墓/放逐区打出 -> 消费将自身送入坟墓/放逐区的前置动作
        let trash_banish = env.vocab.zone_bit("trash")
            | env.vocab.zone_bit("banish")
            | env.vocab.zone_bit("graveyard")
            | env.vocab.zone_bit("discard");
        let mut route_mask = 0u32;
        for z in non_hand_zones {
            route_mask |= env.vocab.zone_bit(z);
        }
        if route_mask & trash_banish != 0 {
            let mut self_in_zone = sig.printed.clone();
            self_in_zone.zone_from = route_mask & trash_banish;
            self_in_zone.zone_to = route_mask & trash_banish;
            sig.consumes.push(Port {
                event_class: EventClass::Leave,
                dialect_event: u16::MAX,
                event_name: String::new(),
                obj: self_in_zone,
                player: SeatRel::Own,
                via: PortVia::PlayGrant,
                timing: scope.timing,
                optional: scope.optional,
                usage_limited: scope.usage_limited,
                self_subject_only: false,
                counter: None,
                resource: None,
                filter_ast: None,
                completed_play_filter: None,
            });
        }
    } else {
        // 授予其他卡牌打出权限（如 OfferPlay / StaticAbility::GrantPlay）
        let mut zmask = 0u32;
        for z in &grant.origin_zones {
            zmask |= env.vocab.zone_bit(z);
        }
        if zmask == 0 {
            zmask = env.vocab.all_zones_mask;
        }
        let mut target_obj = ObjDesc::any(env.vocab.all_card_types_mask, zmask);
        target_obj.controller = SeatRel::Own;
        if let Some(tf) = &grant.target_filter {
            target_obj = refine_obj_from_filter(tf, target_obj, env.vocab, &sig.printed);
        }
        sig.modifies.push(ModPort {
            polarity: ModPolarity::Positive,
            target: target_obj.clone(),
            layer: "play_grant".to_owned(),
            boosts_might: false,
            suppressed_rule_bits: 0,
            filter_ast: grant.target_filter.clone(),
        });
        let trash_banish = env.vocab.zone_bit("trash")
            | env.vocab.zone_bit("banish")
            | env.vocab.zone_bit("graveyard")
            | env.vocab.zone_bit("discard");
        if zmask & trash_banish != 0 {
            sig.fetches.push(FetchPort {
                target: target_obj.clone(),
                is_filtered_or_recursion: true,
                filter_ast: grant.target_filter.clone(),
            });
            sig.consumes.push(Port {
                event_class: EventClass::Leave,
                dialect_event: u16::MAX,
                event_name: String::new(),
                obj: target_obj.clone(),
                player: SeatRel::Own,
                via: PortVia::PlayGrant,
                timing: scope.timing,
                optional: true,
                usage_limited: scope.usage_limited,
                self_subject_only: false,
                counter: None,
                resource: None,
                filter_ast: grant.target_filter.clone(),
                completed_play_filter: None,
            });
        }
        for ev in [
            "immediate_completed_play",
            "completed_play_before_observers",
            "play_card",
            "completed_play",
            "completed_play_after_observers",
        ] {
            push_produced_event(
                sig,
                env,
                ev,
                target_obj.clone(),
                SeatRel::Own,
                PortVia::PlayGrant,
                scope,
                None,
            );
        }
    }
}

fn intent_kind_name(intent: &Intent) -> &'static str {
    match intent {
        Intent::PayCost { .. } => "pay_cost",
        Intent::RestrictPlayUntilTurnEnd { .. } => "restrict_play_until_turn_end",
        Intent::CounterChainItem { .. } => "counter_chain_item",
        Intent::DealDamage { .. } => "deal_damage",
        Intent::DealGroupDamage { .. } => "deal_group_damage",
        Intent::DealAllocatedDamage { .. } => "deal_allocated_damage",
        Intent::DealDamageBatch { .. } => "deal_damage_batch",
        Intent::Draw { .. } => "draw",
        Intent::DiscardDeckTop { .. } => "discard_deck_top",
        Intent::AwardPoints { .. } => "award_points",
        Intent::GrantNextPlayRepeatUntilTurnEnd { .. } => "grant_next_play_repeat_until_turn_end",
        Intent::GrantPlayModifierUntilTurnEnd { .. } => "grant_play_modifier_until_turn_end",
        Intent::InspectTop { .. } => "inspect_top",
        Intent::InspectReorder { .. } => "inspect_reorder",
        Intent::WinGame { .. } => "win_game",
        Intent::InspectPrefix { .. } => "inspect_prefix",
        Intent::PlayUnitTokens { .. } => "play_unit_tokens",
        Intent::QueueTokenPlays { .. } => "queue_token_plays",
        Intent::Move { .. } => "move",
        Intent::MoveAlongRoutes { .. } => "move_along_routes",
        Intent::MovePrefix { .. } => "move_prefix",
        Intent::ReturnToOwner { .. } => "return_to_owner",
        Intent::MoveToOwner { .. } => "move_to_owner",
        Intent::Attach { .. } => "attach",
        Intent::Detach { .. } => "detach",
        Intent::Destroy { .. } => "destroy",
        Intent::DestroyBy { .. } => "destroy_by",
        Intent::RegisterTurnReplacement { .. } => "register_turn_replacement",
        Intent::QueueExtraTurn { .. } => "queue_extra_turn",
        Intent::AddResource { .. } => "add_resource",
        Intent::ChangeKeyword { .. } => "change_keyword",
        Intent::GrantKeywords { .. } => "grant_keywords",
        Intent::AddModifier { .. } => "add_modifier",
        Intent::AddGroupModifier { .. } => "add_group_modifier",
        Intent::SetCounter { .. } => "set_counter",
        Intent::AddCounters { .. } => "add_counters",
        Intent::SetOrientation { .. } => "set_orientation",
        Intent::SetGroupOrientation { .. } => "set_group_orientation",
        Intent::Reveal { .. } => "reveal",
        Intent::RevealZoneForResolution { .. } => "reveal_zone_for_resolution",
        Intent::GrantControlledZoneVisibilityUntilTurnEnd { .. } => {
            "grant_controlled_zone_visibility_until_turn_end"
        }
        Intent::Shuffle { .. } => "shuffle",
        Intent::GainLife { .. } => "gain_life",
    }
}

fn obj_from_printed_card_filter(pf: &PrintedCardFilter, vocab: &SynergyVocab) -> ObjDesc {
    let mut ct_mask = 0u32;
    for ct in &pf.card_types {
        ct_mask |= vocab.card_type_bit(ct);
    }
    let mut obj = ObjDesc::any(
        if ct_mask == 0 {
            vocab.all_card_types_mask
        } else {
            ct_mask
        },
        vocab.zone_bit("deck") | vocab.zone_bit("hand"),
    );
    obj.controller = SeatRel::Own;
    if pf.exclude_tokens {
        obj.is_token = Some(false);
    }
    for bound in &pf.stat_bounds {
        if let Some(&slot) = vocab.stat_slots.get(&bound.stat) {
            let min = bound.min.unwrap_or(Interval::ANY.min);
            let max = bound.max.unwrap_or(Interval::ANY.max);
            obj.stats[slot] = obj.stats[slot].intersect(Interval { min, max });
        }
    }
    obj
}

fn extract_emit_intent(
    intent: &Intent,
    sig: &mut CardSignature,
    env: &ExtractEnv<'_>,
    scope: &mut ScopeBindings,
) -> Result<(), String> {
    let kind = intent_kind_name(intent);
    let Some(emission) = env.intent_events.intents.get(kind) else {
        if env.strict_tables {
            return Err(format!(
                "card '{}': unregistered intent_kind '{kind}' in intent-events.yaml",
                sig.card_id
            ));
        }
        return Ok(());
    };
    let vocab = env.vocab;

    match intent {
        Intent::Destroy { cards } | Intent::DestroyBy { cards, .. } => {
            let (mut obj, f_ast) = scope.resolve_entity_set(cards, &sig.printed, vocab);
            obj.zone_to = vocab.zone_bit("trash") | vocab.zone_bit("graveyard");
            if obj.controller != SeatRel::Own {
                sig.answers.push(AnswerPort {
                    kind: kind.to_owned(),
                    target: obj.clone(),
                    filter_ast: f_ast,
                });
            }
            for ev in emission.all_events() {
                push_produced_event(
                    sig,
                    env,
                    ev,
                    obj.clone(),
                    SeatRel::Own,
                    PortVia::EffectBody,
                    scope,
                    None,
                );
            }
        }

        Intent::DealDamage { target, .. } => {
            if let DamageTarget::Entity { entity } = target {
                let (mut obj, f_ast) = scope.resolve_entity(entity, &sig.printed, vocab);
                let unit_like = vocab.card_type_bit("unit")
                    | vocab.card_type_bit("creature")
                    | vocab.card_type_bit("pokemon");
                if unit_like != 0 && obj.card_types & unit_like != 0 {
                    obj.card_types &= unit_like;
                }
                if obj.controller != SeatRel::Own {
                    sig.answers.push(AnswerPort {
                        kind: "deal_damage".to_owned(),
                        target: obj.clone(),
                        filter_ast: f_ast,
                    });
                }
                for ev in emission.all_events() {
                    push_produced_event(
                        sig,
                        env,
                        ev,
                        obj.clone(),
                        SeatRel::Own,
                        PortVia::EffectBody,
                        scope,
                        None,
                    );
                }
            }
        }

        Intent::DealGroupDamage { targets, .. } => {
            let (mut obj, f_ast) = scope.resolve_entity_set(targets, &sig.printed, vocab);
            let unit_like = vocab.card_type_bit("unit")
                | vocab.card_type_bit("creature")
                | vocab.card_type_bit("pokemon");
            if unit_like != 0 && obj.card_types & unit_like != 0 {
                obj.card_types &= unit_like;
            }
            if obj.controller != SeatRel::Own {
                sig.answers.push(AnswerPort {
                    kind: "deal_group_damage".to_owned(),
                    target: obj.clone(),
                    filter_ast: f_ast,
                });
            }
            for ev in emission.all_events() {
                push_produced_event(
                    sig,
                    env,
                    ev,
                    obj.clone(),
                    SeatRel::Own,
                    PortVia::EffectBody,
                    scope,
                    None,
                );
            }
        }

        Intent::DealAllocatedDamage {
            allocation, groups, ..
        } => {
            let mut resolved = Vec::new();
            if let Some(allocation) = allocation {
                let name = match allocation {
                    crate::ir::instructions::BindingRef::Register { name }
                    | crate::ir::instructions::BindingRef::Input { name } => name,
                };
                resolved.push(scope.registers.get(name).cloned().unwrap_or_else(|| {
                    (
                        ObjDesc::any(vocab.all_card_types_mask, vocab.board_zones_mask),
                        None,
                    )
                }));
            }
            for group in groups {
                resolved.push(scope.resolve_entity_set(&group.targets, &sig.printed, vocab));
            }
            let unit_like = vocab.card_type_bit("unit")
                | vocab.card_type_bit("creature")
                | vocab.card_type_bit("pokemon");
            for (mut obj, f_ast) in resolved {
                if unit_like != 0 && obj.card_types & unit_like != 0 {
                    obj.card_types &= unit_like;
                }
                if obj.controller != SeatRel::Own {
                    sig.answers.push(AnswerPort {
                        kind: "deal_allocated_damage".to_owned(),
                        target: obj.clone(),
                        filter_ast: f_ast,
                    });
                }
                for ev in emission.all_events() {
                    push_produced_event(
                        sig,
                        env,
                        ev,
                        obj.clone(),
                        SeatRel::Own,
                        PortVia::EffectBody,
                        scope,
                        None,
                    );
                }
            }
        }

        Intent::DealDamageBatch { hits } => {
            for hit in hits {
                let (mut obj, f_ast) = scope.resolve_entity(&hit.target, &sig.printed, vocab);
                let unit_like = vocab.card_type_bit("unit")
                    | vocab.card_type_bit("creature")
                    | vocab.card_type_bit("pokemon");
                if unit_like != 0 && obj.card_types & unit_like != 0 {
                    obj.card_types &= unit_like;
                }
                if obj.controller != SeatRel::Own {
                    sig.answers.push(AnswerPort {
                        kind: "deal_damage_batch".to_owned(),
                        target: obj.clone(),
                        filter_ast: f_ast,
                    });
                }
                for ev in emission.all_events() {
                    push_produced_event(
                        sig,
                        env,
                        ev,
                        obj.clone(),
                        SeatRel::Own,
                        PortVia::EffectBody,
                        scope,
                        None,
                    );
                }
            }
        }

        Intent::ReturnToOwner { cards, zone } | Intent::MoveToOwner { cards, zone } => {
            let (mut obj, f_ast) = scope.resolve_entity_set(cards, &sig.printed, vocab);
            let zbit = vocab.zone_bit(zone);
            if zbit != 0 {
                obj.zone_to = zbit;
            }
            if obj.controller != SeatRel::Own && (obj.zone_from & vocab.board_zones_mask != 0) {
                sig.answers.push(AnswerPort {
                    kind: kind.to_owned(),
                    target: obj.clone(),
                    filter_ast: f_ast.clone(),
                });
            }
            if zone == "hand" && obj.controller != SeatRel::Opp {
                sig.fetches.push(FetchPort {
                    target: obj.clone(),
                    is_filtered_or_recursion: true,
                    filter_ast: f_ast,
                });
            }
            for ev in emission.all_events() {
                push_produced_event(
                    sig,
                    env,
                    ev,
                    obj.clone(),
                    SeatRel::Own,
                    PortVia::EffectBody,
                    scope,
                    None,
                );
            }
        }

        Intent::Move { cards, to, .. } => {
            let (mut obj, f_ast) = scope.resolve_entity_set(cards, &sig.printed, vocab);
            let (to_mask, to_owner) = eval_zone_mask_and_owner(to, vocab, false);
            obj.zone_to = to_mask;
            if obj.controller != SeatRel::Own && (obj.zone_from & vocab.board_zones_mask != 0) {
                sig.answers.push(AnswerPort {
                    kind: "move".to_owned(),
                    target: obj.clone(),
                    filter_ast: f_ast.clone(),
                });
            }
            let hand_or_board = vocab.zone_bit("hand") | vocab.board_zones_mask;
            let deck_or_trash = vocab.zone_bit("deck")
                | vocab.zone_bit("library")
                | vocab.zone_bit("trash")
                | vocab.zone_bit("discard")
                | vocab.zone_bit("graveyard")
                | vocab.zone_bit("banish");
            if (to_mask & hand_or_board != 0)
                && (obj.zone_from & deck_or_trash != 0)
                && to_owner != SeatRel::Opp
                && obj.identity != Some(sig.card_def_id)
            {
                sig.fetches.push(FetchPort {
                    target: obj.clone(),
                    is_filtered_or_recursion: true,
                    filter_ast: f_ast,
                });
            }
            for ev in emission.all_events() {
                push_produced_event(
                    sig,
                    env,
                    ev,
                    obj.clone(),
                    SeatRel::Own,
                    PortVia::EffectBody,
                    scope,
                    None,
                );
            }
        }

        Intent::MoveAlongRoutes { routes, .. } => {
            for r in routes {
                let (mut obj, f_ast) = scope.resolve_entity(&r.entity, &sig.printed, vocab);
                let (to_mask, _) = eval_zone_mask_and_owner(&r.destination, vocab, false);
                obj.zone_to = to_mask;
                if obj.controller != SeatRel::Own && (obj.zone_from & vocab.board_zones_mask != 0) {
                    sig.answers.push(AnswerPort {
                        kind: "move_along_routes".to_owned(),
                        target: obj.clone(),
                        filter_ast: f_ast,
                    });
                }
                for ev in emission.all_events() {
                    push_produced_event(
                        sig,
                        env,
                        ev,
                        obj.clone(),
                        SeatRel::Own,
                        PortVia::EffectBody,
                        scope,
                        None,
                    );
                }
            }
        }

        Intent::DiscardDeckTop { player, .. } => {
            let rel = eval_player_rel(player, false);
            let mut obj = ObjDesc::any(vocab.all_card_types_mask, vocab.zone_bit("deck"));
            obj.controller = rel;
            obj.zone_to =
                vocab.zone_bit("trash") | vocab.zone_bit("discard") | vocab.zone_bit("graveyard");
            sig.produces.push(Port {
                event_class: EventClass::Leave,
                dialect_event: u16::MAX,
                event_name: String::new(),
                obj,
                player: rel,
                via: PortVia::EffectBody,
                timing: scope.timing,
                optional: scope.optional,
                usage_limited: scope.usage_limited,
                self_subject_only: false,
                counter: None,
                resource: None,
                filter_ast: None,
                completed_play_filter: None,
            });
        }

        Intent::CounterChainItem { item, .. } => {
            let bind_name = match item {
                crate::ir::instructions::ChainItemExpr::Input { name }
                | crate::ir::instructions::ChainItemExpr::Register { name } => Some(name.as_str()),
                crate::ir::instructions::ChainItemExpr::Current {} => None,
            };
            let mut target = bind_name
                .and_then(|n| scope.targets.get(n))
                .map(|(o, _)| o.clone())
                .unwrap_or_else(|| {
                    ObjDesc::any(
                        vocab.card_type_bit("spell")
                            | vocab.card_type_bit("unit")
                            | vocab.card_type_bit("gear")
                            | vocab.card_type_bit("legend")
                            | vocab.card_type_bit("battlefield"),
                        vocab.zone_bit("chain") | vocab.zone_bit("stack"),
                    )
                });
            target.controller = SeatRel::Opp;
            sig.answers.push(AnswerPort {
                kind: "counter_chain_item".to_owned(),
                target: target.clone(),
                filter_ast: None,
            });
            for ev in emission.all_events() {
                push_produced_event(
                    sig,
                    env,
                    ev,
                    target.clone(),
                    SeatRel::Any,
                    PortVia::EffectBody,
                    scope,
                    None,
                );
            }
        }

        Intent::Draw { player, .. } => {
            let rel = eval_player_rel(player, false);
            let mut obj = ObjDesc::any(vocab.all_card_types_mask, vocab.zone_bit("deck"));
            obj.controller = rel;
            obj.zone_to = vocab.zone_bit("hand");
            for ev in emission.all_events() {
                push_produced_event(
                    sig,
                    env,
                    ev,
                    obj.clone(),
                    rel,
                    PortVia::EffectBody,
                    scope,
                    None,
                );
            }
        }

        Intent::InspectPrefix {
            player,
            filter,
            selected_to,
            ..
        } => {
            let rel = eval_player_rel(player, false);
            let mut obj = obj_from_printed_card_filter(filter, vocab);
            let (to_mask, _) = eval_zone_mask_and_owner(selected_to, vocab, false);
            obj.zone_to = to_mask;
            obj.controller = rel;
            if rel != SeatRel::Opp {
                sig.fetches.push(FetchPort {
                    target: obj.clone(),
                    is_filtered_or_recursion: true,
                    filter_ast: None,
                });
            }
            for ev in emission.all_events() {
                push_produced_event(
                    sig,
                    env,
                    ev,
                    obj.clone(),
                    rel,
                    PortVia::EffectBody,
                    scope,
                    None,
                );
            }
        }

        Intent::PlayUnitTokens {
            player,
            token_card,
            destination,
            ..
        } => {
            let rel = eval_player_rel(player, false);
            let mut tok_obj = vocab
                .card_ids
                .get(token_card)
                .and_then(|id| env.all_printed.get(id))
                .cloned()
                .unwrap_or_else(|| {
                    let mut fallback =
                        ObjDesc::any(vocab.card_type_bit("unit"), vocab.board_zones_mask);
                    fallback.is_token = Some(true);
                    fallback
                });
            tok_obj.controller = rel;
            tok_obj.is_token = Some(true);
            if let TokenDestination::Fixed { zone } = destination {
                let (zmask, _) = eval_zone_mask_and_owner(zone, vocab, false);
                tok_obj.zone_to = zmask;
            } else {
                tok_obj.zone_to = vocab.board_zones_mask;
            }
            for ev in emission.all_events() {
                push_produced_event(
                    sig,
                    env,
                    ev,
                    tok_obj.clone(),
                    rel,
                    PortVia::EffectBody,
                    scope,
                    None,
                );
            }
        }

        Intent::QueueTokenPlays {
            player,
            token_card,
            destination,
            ..
        } => {
            let rel = eval_player_rel(player, false);
            let mut tok_obj = vocab
                .card_ids
                .get(token_card)
                .and_then(|id| env.all_printed.get(id))
                .cloned()
                .unwrap_or_else(|| {
                    let mut fallback = ObjDesc::any(
                        vocab.card_type_bit("unit") | vocab.card_type_bit("gear"),
                        vocab.board_zones_mask,
                    );
                    fallback.is_token = Some(true);
                    fallback
                });
            tok_obj.controller = rel;
            tok_obj.is_token = Some(true);
            let (zmask, _) = eval_zone_mask_and_owner(destination, vocab, false);
            tok_obj.zone_to = zmask;
            for ev in emission.all_events() {
                push_produced_event(
                    sig,
                    env,
                    ev,
                    tok_obj.clone(),
                    rel,
                    PortVia::EffectBody,
                    scope,
                    None,
                );
            }
        }

        Intent::Attach {
            host, host_filter, ..
        } => {
            let (mut h_obj, _) = scope.resolve_entity(host, &sig.printed, vocab);
            h_obj = refine_obj_from_filter(host_filter, h_obj, vocab, &sig.printed);
            if h_obj.identity != Some(sig.card_def_id) {
                sig.modifies.push(ModPort {
                    polarity: ModPolarity::Positive,
                    target: h_obj.clone(),
                    layer: "attach".to_owned(),
                    boosts_might: true,
                    suppressed_rule_bits: 0,
                    filter_ast: Some((**host_filter).clone()),
                });
            }
            for ev in emission.all_events() {
                push_produced_event(
                    sig,
                    env,
                    ev,
                    h_obj.clone(),
                    SeatRel::Own,
                    PortVia::EffectBody,
                    scope,
                    None,
                );
            }
        }

        Intent::AddModifier {
            target,
            layer,
            modifier,
            ..
        } => {
            let is_self_target = matches!(target, EntityExpr::SelfEntity {});
            let (obj, f_ast) = scope.resolve_entity(target, &sig.printed, vocab);
            apply_extracted_modifier(sig, env, scope, obj, f_ast, is_self_target, layer, modifier);
        }

        Intent::AddGroupModifier {
            targets,
            layer,
            modifier,
            ..
        } => {
            let is_self_target = matches!(
                targets,
                EntitySetExpr::Entities { entities }
                    if entities.len() == 1 && matches!(entities[0], EntityExpr::SelfEntity {})
            );
            let (obj, f_ast) = scope.resolve_entity_set(targets, &sig.printed, vocab);
            apply_extracted_modifier(sig, env, scope, obj, f_ast, is_self_target, layer, modifier);
        }

        Intent::GrantKeywords {
            targets,
            grants,
            active_zones,
            card_type,
            ..
        } => {
            let is_self_target = matches!(
                targets,
                EntitySetExpr::Entities { entities }
                    if entities.len() == 1 && matches!(entities[0], EntityExpr::SelfEntity {})
            );
            let (mut obj, f_ast) = scope.resolve_entity_set(targets, &sig.printed, vocab);
            let ct_bit = vocab.card_type_bit(card_type);
            if ct_bit != 0 {
                obj.card_types &= ct_bit;
            }
            let mut zmask = 0u32;
            for z in active_zones {
                zmask |= vocab.zone_bit(z);
            }
            if zmask != 0 {
                obj.zone_from &= zmask;
            }
            let boosts = grants.iter().any(|g| g.keyword == "Assault");
            if !is_self_target {
                sig.modifies.push(ModPort {
                    polarity: ModPolarity::Positive,
                    target: obj.clone(),
                    layer: "keywords".to_owned(),
                    boosts_might: boosts,
                    suppressed_rule_bits: 0,
                    filter_ast: f_ast,
                });
            }
            if boosts {
                for ev in ["might_threshold_up", "might_ten_threshold_up"] {
                    push_produced_event(
                        sig,
                        env,
                        ev,
                        obj.clone(),
                        SeatRel::Own,
                        PortVia::EffectBody,
                        scope,
                        None,
                    );
                }
            }
        }

        Intent::ChangeKeyword {
            target,
            keyword,
            present,
            ..
        } => {
            let is_self_target = matches!(target, EntityExpr::SelfEntity {});
            let (obj, f_ast) = scope.resolve_entity(target, &sig.printed, vocab);
            if !is_self_target {
                sig.modifies.push(ModPort {
                    polarity: if *present {
                        ModPolarity::Positive
                    } else {
                        ModPolarity::Suppress
                    },
                    target: obj.clone(),
                    layer: "keywords".to_owned(),
                    boosts_might: *present && keyword == "Assault",
                    suppressed_rule_bits: if *present {
                        0
                    } else {
                        rule_suppression_bits::ABILITY
                    },
                    filter_ast: f_ast,
                });
            }
            if *present && keyword == "Assault" {
                for ev in ["might_threshold_up", "might_ten_threshold_up"] {
                    push_produced_event(
                        sig,
                        env,
                        ev,
                        obj.clone(),
                        SeatRel::Own,
                        PortVia::EffectBody,
                        scope,
                        None,
                    );
                }
            }
        }

        Intent::AddCounters {
            targets, counter, ..
        } => {
            let is_self_target = matches!(
                targets,
                EntitySetExpr::Entities { entities }
                    if entities.len() == 1 && matches!(entities[0], EntityExpr::SelfEntity {})
            ) || matches!(
                targets,
                EntitySetExpr::Matching { filter }
                    if matches!(
                        filter.as_ref(),
                        FilterExpr::Entity { entity: EntityExpr::SelfEntity {} }
                    )
            );
            let (obj, f_ast) = scope.resolve_entity_set(targets, &sig.printed, vocab);
            let positive = matches!(
                counter.as_str(),
                "buff" | "empowered" | "double_damage" | "shield_value"
            );
            if positive && !is_self_target {
                sig.modifies.push(ModPort {
                    polarity: ModPolarity::Positive,
                    target: obj.clone(),
                    layer: format!("counter:{counter}"),
                    boosts_might: matches!(counter.as_str(), "buff" | "empowered"),
                    suppressed_rule_bits: 0,
                    filter_ast: f_ast.clone(),
                });
            } else if counter == "stunned" && obj.controller != SeatRel::Own {
                sig.modifies.push(ModPort {
                    polarity: ModPolarity::Suppress,
                    target: obj.clone(),
                    layer: "counter:stunned".to_owned(),
                    boosts_might: false,
                    suppressed_rule_bits: rule_suppression_bits::ATTACK,
                    filter_ast: f_ast,
                });
            }
            // 产出通用计数标记端口（供 ENABLES 对接读取该 counter 的条件/费用）
            sig.produces.push(Port {
                event_class: EventClass::Counter,
                dialect_event: u16::MAX,
                event_name: String::new(),
                obj: obj.clone(),
                player: SeatRel::Own,
                via: PortVia::EffectBody,
                timing: scope.timing,
                optional: scope.optional,
                usage_limited: scope.usage_limited,
                self_subject_only: false,
                counter: Some(counter.clone()),
                resource: None,
                filter_ast: None,
                completed_play_filter: None,
            });
            if counter == "buff" {
                for ev in ["buff_spent", "might_threshold_up", "might_ten_threshold_up"] {
                    push_produced_event(
                        sig,
                        env,
                        ev,
                        obj.clone(),
                        SeatRel::Own,
                        PortVia::EffectBody,
                        scope,
                        Some("buff".to_owned()),
                    );
                }
            } else if counter == "empowered" {
                for ev in [
                    "became_empowered",
                    "might_threshold_up",
                    "might_ten_threshold_up",
                ] {
                    push_produced_event(
                        sig,
                        env,
                        ev,
                        obj.clone(),
                        SeatRel::Own,
                        PortVia::EffectBody,
                        scope,
                        Some("empowered".to_owned()),
                    );
                }
            }
        }

        Intent::SetCounter {
            target,
            counter,
            amount,
        } => {
            let is_self_target = matches!(target, EntityExpr::SelfEntity {});
            let (obj, f_ast) = scope.resolve_entity(target, &sig.printed, vocab);
            let non_zero = !matches!(amount, IntExpr::Constant { value: 0 });
            if non_zero {
                if !is_self_target
                    && matches!(
                        counter.as_str(),
                        "buff" | "empowered" | "double_damage" | "shield_value"
                    )
                {
                    sig.modifies.push(ModPort {
                        polarity: ModPolarity::Positive,
                        target: obj.clone(),
                        layer: format!("counter:{counter}"),
                        boosts_might: matches!(counter.as_str(), "buff" | "empowered"),
                        suppressed_rule_bits: 0,
                        filter_ast: f_ast,
                    });
                }
                sig.produces.push(Port {
                    event_class: EventClass::Counter,
                    dialect_event: u16::MAX,
                    event_name: String::new(),
                    obj: obj.clone(),
                    player: SeatRel::Own,
                    via: PortVia::EffectBody,
                    timing: scope.timing,
                    optional: scope.optional,
                    usage_limited: scope.usage_limited,
                    self_subject_only: false,
                    counter: Some(counter.clone()),
                    resource: None,
                    filter_ast: None,
                    completed_play_filter: None,
                });
                if counter == "empowered" {
                    for ev in [
                        "became_empowered",
                        "might_threshold_up",
                        "might_ten_threshold_up",
                    ] {
                        push_produced_event(
                            sig,
                            env,
                            ev,
                            obj.clone(),
                            SeatRel::Own,
                            PortVia::EffectBody,
                            scope,
                            Some("empowered".to_owned()),
                        );
                    }
                }
            } else if counter == "buff" {
                push_produced_event(
                    sig,
                    env,
                    "buff_spent",
                    obj,
                    SeatRel::Own,
                    PortVia::EffectBody,
                    scope,
                    Some("buff".to_owned()),
                );
            }
        }

        Intent::AddResource {
            player, resource, ..
        } => {
            if !vocab.is_basic_resource(resource) {
                let rel = eval_player_rel(player, false);
                sig.produces.push(Port {
                    event_class: EventClass::Resource,
                    dialect_event: u16::MAX,
                    event_name: String::new(),
                    obj: ObjDesc::any(vocab.all_card_types_mask, vocab.all_zones_mask),
                    player: rel,
                    via: PortVia::EffectBody,
                    timing: scope.timing,
                    optional: scope.optional,
                    usage_limited: scope.usage_limited,
                    self_subject_only: false,
                    counter: None,
                    resource: Some(resource.clone()),
                    filter_ast: None,
                    completed_play_filter: None,
                });
            }
        }

        Intent::RestrictPlayUntilTurnEnd { player, card_type } => {
            let rel = eval_player_rel(player, false);
            if rel != SeatRel::Own {
                sig.suppressed_rules_mask |= rule_suppression_bits::PLAY_CARD;
                let mut target = ObjDesc::any(vocab.card_type_bit(card_type), vocab.all_zones_mask);
                target.controller = SeatRel::Opp;
                sig.modifies.push(ModPort {
                    polarity: ModPolarity::Suppress,
                    target,
                    layer: "play_restriction".to_owned(),
                    boosts_might: false,
                    suppressed_rule_bits: rule_suppression_bits::PLAY_CARD,
                    filter_ast: Some(FilterExpr::CardType {
                        card_type: card_type.clone(),
                    }),
                });
            }
        }

        Intent::GrantPlayModifierUntilTurnEnd {
            player,
            card_type,
            modifier,
            ..
        } => {
            let rel = eval_player_rel(player, false);
            if rel != SeatRel::Opp {
                let ct_mask = card_type
                    .as_deref()
                    .map(|ct| vocab.card_type_bit(ct))
                    .filter(|&m| m != 0)
                    .unwrap_or_else(|| {
                        vocab.card_type_bit("unit")
                            | vocab.card_type_bit("gear")
                            | vocab.card_type_bit("spell")
                    });
                let mut target = ObjDesc::any(ct_mask, vocab.all_zones_mask);
                target.controller = SeatRel::Own;
                let boosts = matches!(
                    modifier,
                    crate::ir::instructions::PlayModifier::CounterBonus { .. }
                        | crate::ir::instructions::PlayModifier::GrantKeyword { .. }
                );
                sig.modifies.push(ModPort {
                    polarity: ModPolarity::Positive,
                    target: target.clone(),
                    layer: "play_modifier".to_owned(),
                    boosts_might: boosts,
                    suppressed_rule_bits: 0,
                    filter_ast: card_type.as_ref().map(|ct| FilterExpr::CardType {
                        card_type: ct.clone(),
                    }),
                });
                if boosts {
                    for ev in ["might_threshold_up", "might_ten_threshold_up"] {
                        push_produced_event(
                            sig,
                            env,
                            ev,
                            target.clone(),
                            SeatRel::Own,
                            PortVia::EffectBody,
                            scope,
                            None,
                        );
                    }
                }
            }
        }

        Intent::GrantNextPlayRepeatUntilTurnEnd { player, card_type } => {
            let rel = eval_player_rel(player, false);
            if rel != SeatRel::Opp {
                let mut target = ObjDesc::any(vocab.card_type_bit(card_type), vocab.all_zones_mask);
                target.controller = SeatRel::Own;
                sig.modifies.push(ModPort {
                    polarity: ModPolarity::Positive,
                    target,
                    layer: "play_repeat".to_owned(),
                    boosts_might: false,
                    suppressed_rule_bits: 0,
                    filter_ast: Some(FilterExpr::CardType {
                        card_type: card_type.clone(),
                    }),
                });
            }
        }

        Intent::RegisterTurnReplacement { subject, .. } => {
            let is_self = matches!(subject, EntityExpr::SelfEntity {});
            let (obj, f_ast) = scope.resolve_entity(subject, &sig.printed, vocab);
            if !is_self {
                sig.modifies.push(ModPort {
                    polarity: ModPolarity::Positive,
                    target: obj,
                    layer: "turn_replacement".to_owned(),
                    boosts_might: false,
                    suppressed_rule_bits: 0,
                    filter_ast: f_ast,
                });
            }
        }

        Intent::SetOrientation { target, .. } => {
            let (obj, _) = scope.resolve_entity(target, &sig.printed, vocab);
            for ev in emission.all_events() {
                push_produced_event(
                    sig,
                    env,
                    ev,
                    obj.clone(),
                    SeatRel::Own,
                    PortVia::EffectBody,
                    scope,
                    None,
                );
            }
        }

        Intent::SetGroupOrientation { targets, .. } => {
            let (obj, _) = scope.resolve_entity_set(targets, &sig.printed, vocab);
            for ev in emission.all_events() {
                push_produced_event(
                    sig,
                    env,
                    ev,
                    obj.clone(),
                    SeatRel::Own,
                    PortVia::EffectBody,
                    scope,
                    None,
                );
            }
        }

        _ => {
            let generic = ObjDesc::any(vocab.all_card_types_mask, vocab.all_zones_mask);
            for ev in emission.all_events() {
                push_produced_event(
                    sig,
                    env,
                    ev,
                    generic.clone(),
                    SeatRel::Own,
                    PortVia::EffectBody,
                    scope,
                    None,
                );
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_extracted_modifier(
    sig: &mut CardSignature,
    env: &ExtractEnv<'_>,
    scope: &ScopeBindings,
    obj: ObjDesc,
    f_ast: Option<FilterExpr>,
    is_self_target: bool,
    layer: &str,
    modifier: &Modifier,
) {
    if matches!(modifier, Modifier::SetController { .. }) {
        sig.answers.push(AnswerPort {
            kind: "set_controller".to_owned(),
            target: obj,
            filter_ast: f_ast,
        });
        return;
    }
    let (polarity, boosts_might, negative_lethal, sup_bits) =
        classify_modifier(modifier, env.vocab);
    if sup_bits != 0 {
        sig.suppressed_rules_mask |= sup_bits;
    }
    if let Some(pol) = polarity
        && !is_self_target
    {
        sig.modifies.push(ModPort {
            polarity: pol,
            target: obj.clone(),
            layer: layer.to_owned(),
            boosts_might,
            suppressed_rule_bits: sup_bits,
            filter_ast: f_ast.clone(),
        });
    }
    if boosts_might {
        for ev in ["might_threshold_up", "might_ten_threshold_up"] {
            push_produced_event(
                sig,
                env,
                ev,
                obj.clone(),
                SeatRel::Own,
                PortVia::EffectBody,
                scope,
                None,
            );
        }
    }
    if negative_lethal {
        if obj.controller != SeatRel::Own {
            sig.answers.push(AnswerPort {
                kind: "negative_stat".to_owned(),
                target: obj.clone(),
                filter_ast: f_ast,
            });
        }
        for ev in [
            "unit_dies",
            "unit_deaths",
            "board_departure",
            "owned_card_banished",
        ] {
            push_produced_event(
                sig,
                env,
                ev,
                obj.clone(),
                SeatRel::Own,
                PortVia::EffectBody,
                scope,
                None,
            );
        }
    }
}

fn extract_dialect_op(
    op_id: &str,
    imm_args: &[ImmediateArg],
    sig: &mut CardSignature,
    env: &ExtractEnv<'_>,
    scope: &mut ScopeBindings,
    visited_subs: &mut BTreeSet<String>,
) -> Result<(), String> {
    sig.has_escape_hatch = true;
    if !sig.escape_hatch_ops.iter().any(|s| s == op_id) {
        sig.escape_hatch_ops.push(op_id.to_owned());
    }
    let Some(spec) = env.dialect_ops.dialect_ops.get(op_id) else {
        if env.strict_tables {
            return Err(format!(
                "card '{}': unregistered dialect_op '{op_id}' in dialect-op-signatures.yaml",
                sig.card_id
            ));
        }
        return Ok(());
    };
    let vocab = env.vocab;

    if let Some(sub_idx) = spec.calls_subroutine_arg_index
        && let Some(ImmediateArg::Text { value: sub_name }) = imm_args.get(sub_idx)
        && visited_subs.insert(sub_name.clone())
        && let Some(sub) = env.subroutines.get(sub_name.as_str())
    {
        walk_instructions(&sub.body, sig, env, scope, visited_subs)?;
        visited_subs.remove(sub_name);
    }

    let arg_text = |idx: Option<usize>| -> Option<&str> {
        match imm_args.get(idx?)? {
            ImmediateArg::Text { value } => Some(value.as_str()),
            ImmediateArg::Zone { id }
            | ImmediateArg::Card { id }
            | ImmediateArg::Resource { id } => Some(id.as_str()),
            _ => None,
        }
    };
    let arg_int = |idx: Option<usize>| -> Option<i32> {
        match imm_args.get(idx?)? {
            ImmediateArg::Int { value } => i32::try_from(*value).ok(),
            _ => None,
        }
    };

    for prod in &spec.produces {
        let mut obj = if prod.self_subject {
            sig.printed.clone()
        } else if let Some(card_id) = arg_text(prod.card_arg_index) {
            vocab
                .card_ids
                .get(card_id)
                .and_then(|id| env.all_printed.get(id))
                .cloned()
                .unwrap_or_else(|| ObjDesc::any(vocab.all_card_types_mask, vocab.all_zones_mask))
        } else if let Some(bind) = arg_text(prod.target_arg_index) {
            if bind == "self" {
                sig.printed.clone()
            } else {
                scope
                    .targets
                    .get(bind)
                    .map(|(o, _)| o.clone())
                    .unwrap_or_else(|| {
                        ObjDesc::any(vocab.all_card_types_mask, vocab.all_zones_mask)
                    })
            }
        } else if prod.use_first_play_target {
            scope
                .first_play_target
                .as_ref()
                .map(|(o, _)| o.clone())
                .unwrap_or_else(|| ObjDesc::any(vocab.all_card_types_mask, vocab.all_zones_mask))
        } else {
            ObjDesc::any(vocab.all_card_types_mask, vocab.all_zones_mask)
        };

        if !prod.card_types.is_empty() && !prod.self_subject && prod.card_arg_index.is_none() {
            let mut m = 0u32;
            for ct in &prod.card_types {
                m |= vocab.card_type_bit(ct);
            }
            if m != 0 {
                obj.card_types &= m;
                if obj.card_types == 0 {
                    obj.card_types = m;
                }
            }
        }
        if prod.controller != SeatRel::Any {
            obj.controller = prod.controller;
        }
        if let Some(zname) = arg_text(prod.zone_arg_index) {
            let zb = vocab.zone_bit(zname);
            if zb != 0 {
                obj.zone_from = zb;
            }
        } else if !prod.zone_from.is_empty() {
            let mut zm = 0u32;
            for z in &prod.zone_from {
                zm |= vocab.zone_bit(z);
            }
            if zm != 0 {
                obj.zone_from = zm;
            }
        }
        if !prod.zone_to.is_empty() {
            let mut zm = 0u32;
            for z in &prod.zone_to {
                zm |= vocab.zone_bit(z);
            }
            if zm != 0 {
                obj.zone_to = zm;
            }
        }
        if let Some(max_e) = arg_int(prod.max_energy_arg_index)
            && max_e >= 0
            && let Some(&slot) = vocab.stat_slots.get("energy")
        {
            obj.stats[slot] = obj.stats[slot].intersect(Interval::at_most(max_e));
        }
        let mut sub_scope = scope.clone();
        sub_scope.timing = prod.timing;
        for ev in &prod.events {
            push_produced_event(
                sig,
                env,
                ev,
                obj.clone(),
                prod.controller,
                PortVia::EffectBody,
                &sub_scope,
                None,
            );
        }
    }

    for cons in &spec.consumes {
        let (mut obj, mut f_ast) = if cons.self_subject {
            (sig.printed.clone(), None)
        } else if let Some(bind) = arg_text(cons.target_arg_index) {
            scope.targets.get(bind).cloned().unwrap_or_else(|| {
                (
                    ObjDesc::any(vocab.all_card_types_mask, vocab.all_zones_mask),
                    None,
                )
            })
        } else {
            (
                ObjDesc::any(vocab.all_card_types_mask, vocab.all_zones_mask),
                None,
            )
        };
        if !cons.card_types.is_empty() && !cons.self_subject {
            let mut m = 0u32;
            for ct in &cons.card_types {
                m |= vocab.card_type_bit(ct);
            }
            if m != 0 {
                obj.card_types &= m;
                if obj.card_types == 0 {
                    obj.card_types = m;
                }
            }
        }
        if cons.controller != SeatRel::Any {
            obj.controller = cons.controller;
        }
        if let Some(zname) = arg_text(cons.zone_arg_index) {
            let zb = vocab.zone_bit(zname);
            if zb != 0 {
                obj.zone_from = zb;
            }
        } else if !cons.zone_from.is_empty() {
            let mut zm = 0u32;
            for z in &cons.zone_from {
                zm |= vocab.zone_bit(z);
            }
            if zm != 0 {
                obj.zone_from = zm;
            }
        }
        for kw in &cons.keywords {
            if let Some(b) = vocab.keyword_bit(kw) {
                obj.kw_known |= b;
                obj.kw_may |= b;
            }
        }
        if let Some(max_e) = arg_int(cons.max_energy_arg_index)
            && max_e >= 0
            && let Some(&slot) = vocab.stat_slots.get("energy")
        {
            obj.stats[slot] = obj.stats[slot].intersect(Interval::at_most(max_e));
            let e_filter = FilterExpr::Compare {
                comparison: Comparison::LessOrEqual {},
                left: IntExpr::PrintedStat {
                    entity: EntityExpr::CurrentTarget {},
                    stat: "energy".to_owned(),
                },
                right: IntExpr::Constant { value: max_e },
            };
            f_ast = Some(match f_ast {
                Some(prev) => FilterExpr::All {
                    filters: vec![prev, e_filter],
                },
                None => FilterExpr::All {
                    filters: vec![
                        FilterExpr::CardType {
                            card_type: "unit".to_owned(),
                        },
                        e_filter,
                    ],
                },
            });
        }
        let (dialect_event, event_name) = if let Some(ev) = &cons.event {
            (
                vocab.events.get(ev).copied().unwrap_or(u16::MAX),
                ev.clone(),
            )
        } else {
            (u16::MAX, String::new())
        };
        obj.zone_to = vocab.all_zones_mask;
        let event_player = if cons.via == PortVia::Trigger {
            SeatRel::Any
        } else {
            cons.controller
        };
        sig.consumes.push(Port {
            event_class: cons.event_class,
            dialect_event,
            event_name,
            obj,
            player: event_player,
            via: cons.via,
            timing: scope.timing,
            optional: scope.optional,
            usage_limited: scope.usage_limited,
            self_subject_only: false,
            counter: cons.counter.clone(),
            resource: None,
            filter_ast: f_ast,
            completed_play_filter: None,
        });
    }

    for m in &spec.modifies {
        if m.self_target {
            continue;
        }
        let (mut obj, f_ast) = if let Some(bind) = arg_text(m.target_arg_index) {
            scope.targets.get(bind).cloned().unwrap_or_else(|| {
                (
                    ObjDesc::any(vocab.all_card_types_mask, vocab.all_zones_mask),
                    None,
                )
            })
        } else if m.use_first_play_target {
            scope.first_play_target.clone().unwrap_or_else(|| {
                (
                    ObjDesc::any(vocab.all_card_types_mask, vocab.all_zones_mask),
                    None,
                )
            })
        } else {
            (
                ObjDesc::any(vocab.all_card_types_mask, vocab.all_zones_mask),
                None,
            )
        };
        if !m.card_types.is_empty() {
            let mut mask = 0u32;
            for ct in &m.card_types {
                mask |= vocab.card_type_bit(ct);
            }
            if mask != 0 {
                obj.card_types &= mask;
                if obj.card_types == 0 {
                    obj.card_types = mask;
                }
            }
        }
        if m.controller != SeatRel::Any {
            obj.controller = m.controller;
        }
        if !m.zones.is_empty() {
            let mut zm = 0u32;
            for z in &m.zones {
                zm |= vocab.zone_bit(z);
            }
            if zm != 0 {
                obj.zone_from = zm;
            }
        }
        let sup_bits = m
            .suppressed_rule
            .as_deref()
            .map_or(0, rule_suppression_bit_from_name);
        sig.suppressed_rules_mask |= sup_bits;
        sig.modifies.push(ModPort {
            polarity: m.polarity,
            target: obj,
            layer: format!("dialect:{op_id}"),
            boosts_might: m.boosts_might,
            suppressed_rule_bits: sup_bits,
            filter_ast: f_ast,
        });
    }

    for ans in &spec.answers {
        let (mut obj, f_ast) = if let Some(bind) = arg_text(ans.target_arg_index) {
            scope.targets.get(bind).cloned().unwrap_or_else(|| {
                (
                    ObjDesc::any(vocab.all_card_types_mask, vocab.all_zones_mask),
                    None,
                )
            })
        } else if ans.use_first_play_target {
            scope.first_play_target.clone().unwrap_or_else(|| {
                (
                    ObjDesc::any(vocab.all_card_types_mask, vocab.all_zones_mask),
                    None,
                )
            })
        } else {
            let _ = ans.chain_target;
            (
                ObjDesc::any(vocab.all_card_types_mask, vocab.all_zones_mask),
                None,
            )
        };
        if !ans.card_types.is_empty() {
            let mut mask = 0u32;
            for ct in &ans.card_types {
                mask |= vocab.card_type_bit(ct);
            }
            if mask != 0 {
                obj.card_types &= mask;
                if obj.card_types == 0 {
                    obj.card_types = mask;
                }
            }
        }
        obj.controller = SeatRel::Opp;
        if !ans.zones.is_empty() {
            let mut zm = 0u32;
            for z in &ans.zones {
                zm |= vocab.zone_bit(z);
            }
            if zm != 0 {
                obj.zone_from = zm;
            }
        }
        sig.answers.push(AnswerPort {
            kind: format!("dialect:{op_id}"),
            target: obj,
            filter_ast: f_ast,
        });
    }

    for f in &spec.fetches {
        let mut ct_mask = 0u32;
        for ct in &f.card_types {
            ct_mask |= vocab.card_type_bit(ct);
        }
        let mut obj = ObjDesc::any(
            if ct_mask == 0 {
                vocab.all_card_types_mask
            } else {
                ct_mask
            },
            vocab.all_zones_mask,
        );
        obj.controller = SeatRel::Own;
        if let Some(zname) = arg_text(f.zone_arg_index) {
            let zb = vocab.zone_bit(zname);
            if zb != 0 {
                obj.zone_from = zb;
            }
        } else if !f.zone_from.is_empty() {
            let mut zm = 0u32;
            for z in &f.zone_from {
                zm |= vocab.zone_bit(z);
            }
            if zm != 0 {
                obj.zone_from = zm;
            }
        }
        if !f.zone_to.is_empty() {
            let mut zm = 0u32;
            for z in &f.zone_to {
                zm |= vocab.zone_bit(z);
            }
            if zm != 0 {
                obj.zone_to = zm;
            }
        }
        let mut filter_ast = None;
        if let Some(max_e) = arg_int(f.max_energy_arg_index)
            && max_e >= 0
            && let Some(&slot) = vocab.stat_slots.get("energy")
        {
            obj.stats[slot] = obj.stats[slot].intersect(Interval::at_most(max_e));
            filter_ast = Some(FilterExpr::Compare {
                comparison: Comparison::LessOrEqual {},
                left: IntExpr::PrintedStat {
                    entity: EntityExpr::CurrentTarget {},
                    stat: "energy".to_owned(),
                },
                right: IntExpr::Constant { value: max_e },
            });
        }
        let from_trash_or_banish =
            (obj.zone_from & (vocab.zone_bit("trash") | vocab.zone_bit("banish"))) != 0;
        let filtered_type = ct_mask != 0
            && ct_mask
                != (vocab.card_type_bit("unit")
                    | vocab.card_type_bit("gear")
                    | vocab.card_type_bit("spell"));
        sig.fetches.push(FetchPort {
            target: obj,
            is_filtered_or_recursion: from_trash_or_banish || filtered_type || filter_ast.is_some(),
            filter_ast,
        });
    }

    Ok(())
}

fn walk_instructions(
    body: &[Instruction],
    sig: &mut CardSignature,
    env: &ExtractEnv<'_>,
    scope: &mut ScopeBindings,
    visited_subs: &mut BTreeSet<String>,
) -> Result<(), String> {
    for instr in body {
        match instr {
            Instruction::Bind { bind, value } => match value {
                crate::ir::instructions::Operand::Entity { value: e } => {
                    let resolved = scope.resolve_entity(e, &sig.printed, env.vocab);
                    scope.registers.insert(bind.clone(), resolved);
                }
                crate::ir::instructions::Operand::EntitySet { value: es } => {
                    let resolved = scope.resolve_entity_set(es, &sig.printed, env.vocab);
                    scope.registers.insert(bind.clone(), resolved);
                }
                crate::ir::instructions::Operand::Int { value: i } => {
                    walk_int_consumes(i, sig, env, scope);
                }
                crate::ir::instructions::Operand::Bool { value: b } => {
                    walk_condition_consumes(b, sig, env, scope);
                }
                _ => {}
            },

            Instruction::SelectCards { filter, bind, .. } => {
                let obj = refine_obj_from_filter(
                    filter,
                    ObjDesc::any(env.vocab.all_card_types_mask, env.vocab.all_zones_mask),
                    env.vocab,
                    &sig.printed,
                );
                walk_filter_nested_consumes(filter, sig, env, scope);
                scope
                    .registers
                    .insert(bind.clone(), (obj, Some((**filter).clone())));
            }

            Instruction::AllocateBudget {
                candidates,
                budget,
                bind,
                ..
            } => {
                walk_int_consumes(budget, sig, env, scope);
                let resolved = scope.resolve_entity_set(candidates, &sig.printed, env.vocab);
                scope.registers.insert(bind.clone(), resolved);
            }

            Instruction::EmitIntent { intent, .. } => {
                extract_emit_intent(intent, sig, env, scope)?;
            }

            Instruction::ChooseMode { modes, .. } => {
                for mode in modes {
                    extract_play_mode(mode, sig, env, scope, visited_subs)?;
                }
            }

            Instruction::OfferPlay {
                grant, optional, ..
            } => {
                let mut sub = scope.clone();
                sub.optional |= *optional;
                extract_play_grant(grant, false, sig, env, &mut sub);
            }

            Instruction::Branch {
                condition,
                then,
                otherwise,
            } => {
                walk_condition_consumes(condition, sig, env, scope);
                let mut then_scope = scope.clone();
                walk_instructions(then, sig, env, &mut then_scope, visited_subs)?;
                let mut else_scope = scope.clone();
                walk_instructions(otherwise, sig, env, &mut else_scope, visited_subs)?;
            }

            Instruction::ForEach {
                entities,
                bind,
                body: loop_body,
            } => {
                let resolved = scope.resolve_entity_set(entities, &sig.printed, env.vocab);
                let mut loop_scope = scope.clone();
                loop_scope.registers.insert(bind.clone(), resolved);
                walk_instructions(loop_body, sig, env, &mut loop_scope, visited_subs)?;
            }

            Instruction::RegisterDelayedTrigger {
                event, body_ref, ..
            } => {
                extract_trigger_event_consume(
                    event,
                    TriggerCapture::Current,
                    sig,
                    env,
                    Timing::Delayed,
                    scope.optional,
                    scope.usage_limited,
                )?;
                if visited_subs.insert(body_ref.clone()) {
                    if let Some(sub) = env.subroutines.get(body_ref.as_str()) {
                        let mut delayed_scope = scope.clone();
                        delayed_scope.timing = Timing::Delayed;
                        walk_instructions(&sub.body, sig, env, &mut delayed_scope, visited_subs)?;
                    }
                    visited_subs.remove(body_ref);
                }
            }

            Instruction::EmitReflexiveTrigger { body_ref, .. } => {
                if visited_subs.insert(body_ref.clone()) {
                    if let Some(sub) = env.subroutines.get(body_ref.as_str()) {
                        walk_instructions(&sub.body, sig, env, scope, visited_subs)?;
                    }
                    visited_subs.remove(body_ref);
                }
            }

            Instruction::CallSubroutine { name, args, .. } => {
                if visited_subs.insert(name.clone()) {
                    if let Some(sub) = env.subroutines.get(name.as_str()) {
                        let mut sub_scope = scope.clone();
                        for (param, arg) in sub.parameters.iter().zip(args) {
                            match arg {
                                crate::ir::instructions::Operand::Entity { value: e } => {
                                    let r = scope.resolve_entity(e, &sig.printed, env.vocab);
                                    sub_scope.registers.insert(param.name.clone(), r);
                                }
                                crate::ir::instructions::Operand::EntitySet { value: es } => {
                                    let r = scope.resolve_entity_set(es, &sig.printed, env.vocab);
                                    sub_scope.registers.insert(param.name.clone(), r);
                                }
                                _ => {}
                            }
                        }
                        walk_instructions(&sub.body, sig, env, &mut sub_scope, visited_subs)?;
                    }
                    visited_subs.remove(name);
                }
            }

            Instruction::DialectOp { op_id, imm_args } => {
                extract_dialect_op(op_id, imm_args, sig, env, scope, visited_subs)?;
            }

            Instruction::RetargetChainItem { .. }
            | Instruction::ReplaceOriginal {}
            | Instruction::Return { .. } => {}
        }
    }
    Ok(())
}

fn extract_play_mode(
    mode: &PlayMode,
    sig: &mut CardSignature,
    env: &ExtractEnv<'_>,
    parent_scope: &ScopeBindings,
    visited_subs: &mut BTreeSet<String>,
) -> Result<(), String> {
    let mut scope = parent_scope.clone();
    if let Some(cond) = &mode.condition {
        walk_condition_consumes(cond, sig, env, &scope);
    }
    if let Some(cost) = &mode.additional_cost {
        extract_cost_bundle(cost, sig, env, &mut scope);
    }
    register_targets(&mode.targets, sig, env, &mut scope, false);
    walk_instructions(&mode.body, sig, env, &mut scope, visited_subs)
}

fn extract_trigger_event_consume(
    event: &EventFilter,
    capture: TriggerCapture,
    sig: &mut CardSignature,
    env: &ExtractEnv<'_>,
    timing: Timing,
    optional: bool,
    usage_limited: bool,
) -> Result<(), String> {
    let Some(ev_spec) = env.intent_events.events.get(&event.event) else {
        if env.strict_tables {
            return Err(format!(
                "card '{}': trigger references unknown event '{}' not in intent-events.yaml",
                sig.card_id, event.event
            ));
        }
        return Ok(());
    };

    let subject_as_source = matches!(
        capture,
        TriggerCapture::SubjectAsSource | TriggerCapture::SubjectAsSourceWithDonor
    );

    // 若触发主体严格限定为物理自身（`subject: { kind: entity, entity: { kind: self } }`），
    // 则外部其他卡牌对象的自生命周期不会作为 subject 触发此卡——仅保留非纯 self 触发消费端口！
    if !subject_as_source && let Some(subj) = &event.subject {
        let dummy = ObjDesc::any(env.vocab.all_card_types_mask, env.vocab.all_zones_mask);
        let ctx = MatchContext {
            vocab: env.vocab,
            consumer_card: Some(sig.card_def_id),
            subject_as_source: false,
            alignment: SeatAlignment::SameSeat,
        };
        if !super::matcher::may_match_filter(subj, &dummy, ctx).may_hold() {
            // 即便 subject 严格限定为物理自身（`subject: { kind: entity, entity: { kind: self } }`），
            // 其他卡牌的外部效果（如加攻法术越过阈值、暗置牌落到本战场触发 hide_at_battlefield、目标指定等）
            // 仍会以该外部卡作为 Event.cause 触发本能力；仅排除自身生命周期（prod.via == SelfLifecycle）。
            let mut self_obj = sig.printed.clone();
            self_obj.controller = SeatRel::Own;
            let self_type_filter = env
                .vocab
                .card_types
                .iter()
                .find(|&(_, &id)| id < 32 && (sig.printed.card_types & (1u32 << id) != 0))
                .map(|(ct, _)| FilterExpr::CardType {
                    card_type: ct.clone(),
                });
            sig.consumes.push(Port {
                event_class: ev_spec.event_class,
                dialect_event: env
                    .vocab
                    .events
                    .get(&event.event)
                    .copied()
                    .unwrap_or(u16::MAX),
                event_name: event.event.clone(),
                obj: self_obj,
                player: SeatRel::Any,
                via: PortVia::Trigger,
                timing,
                optional,
                usage_limited,
                self_subject_only: true,
                counter: None,
                resource: None,
                filter_ast: self_type_filter,
                completed_play_filter: event.completed_play.clone(),
            });
            return Ok(());
        }
    }

    let player = event
        .player
        .as_ref()
        .map_or(SeatRel::Any, |p| eval_player_rel(p, subject_as_source));
    let mut obj = ObjDesc::any(env.vocab.all_card_types_mask, env.vocab.all_zones_mask);
    if !ev_spec.required_card_types.is_empty() {
        let mut req_mask = 0u32;
        for ct in &ev_spec.required_card_types {
            req_mask |= env.vocab.card_type_bit(ct);
        }
        if req_mask != 0 {
            obj.card_types &= req_mask;
        }
    }
    if let Some(from) = &event.from {
        let (zmask, _) = eval_zone_mask_and_owner(from, env.vocab, subject_as_source);
        obj.zone_from &= zmask;
    }
    if let Some(to) = &event.to {
        let (zmask, _) = eval_zone_mask_and_owner(to, env.vocab, subject_as_source);
        obj.zone_to &= zmask;
    }
    let explicit_to = obj.zone_to;
    if let Some(subj) = &event.subject {
        obj = refine_obj_from_filter(subj, obj, env.vocab, &sig.printed);
        if event.to.is_none() {
            obj.zone_to = explicit_to;
        }
    }
    if let Some(cp) = &event.completed_play
        && let Some(ct) = &cp.card_type
    {
        let bit = env.vocab.card_type_bit(ct);
        if bit != 0 {
            obj.card_types &= bit;
        }
    }
    let scope = ScopeBindings {
        optional,
        usage_limited,
        timing,
        ..ScopeBindings::default()
    };
    if let Some(cond) = &event.condition {
        walk_condition_consumes(cond, sig, env, &scope);
    }

    sig.consumes.push(Port {
        event_class: ev_spec.event_class,
        dialect_event: env
            .vocab
            .events
            .get(&event.event)
            .copied()
            .unwrap_or(u16::MAX),
        event_name: event.event.clone(),
        obj,
        player,
        via: PortVia::Trigger,
        timing,
        optional,
        usage_limited,
        self_subject_only: false,
        counter: None,
        resource: None,
        filter_ast: event.subject.clone(),
        completed_play_filter: event.completed_play.clone(),
    });
    Ok(())
}

fn extract_static_ability(sa: &StaticAbility, sig: &mut CardSignature, env: &ExtractEnv<'_>) {
    let scope = ScopeBindings::default();
    if let Some(cond) = &sa.condition {
        walk_condition_consumes(cond, sig, env, &scope);
    }
    // 检查该静态过滤式是否只作用于物理自身（`filter: { kind: entity, entity: { kind: self } }`）
    let dummy = ObjDesc::any(env.vocab.all_card_types_mask, env.vocab.all_zones_mask);
    let ctx = MatchContext {
        vocab: env.vocab,
        consumer_card: Some(sig.card_def_id),
        subject_as_source: false,
        alignment: SeatAlignment::SameSeat,
    };
    let applies_externally = super::matcher::may_match_filter(&sa.filter, &dummy, ctx).may_hold();
    let target_obj = refine_obj_from_filter(&sa.filter, dummy, env.vocab, &sig.printed);

    for m in &sa.modifiers {
        if let Modifier::GrantPlay { grant } = m {
            let mut sub_scope = scope.clone();
            extract_play_grant(grant, false, sig, env, &mut sub_scope);
            continue;
        }
        let (polarity, boosts_might, _, sup_bits) = classify_modifier(m, env.vocab);
        if sup_bits != 0 {
            sig.suppressed_rules_mask |= sup_bits;
        }
        if applies_externally {
            if let Some(pol) = polarity {
                sig.modifies.push(ModPort {
                    polarity: pol,
                    target: target_obj.clone(),
                    layer: sa.layer.clone(),
                    boosts_might,
                    suppressed_rule_bits: sup_bits,
                    filter_ast: Some(sa.filter.clone()),
                });
            }
            if boosts_might {
                for ev in ["might_threshold_up", "might_ten_threshold_up"] {
                    push_produced_event(
                        sig,
                        env,
                        ev,
                        target_obj.clone(),
                        SeatRel::Own,
                        PortVia::EffectBody,
                        &scope,
                        None,
                    );
                }
            }
        } else if boosts_might {
            // 作用于自身的静态战力加成（如条件满足自身 +3 战力）在满足时可越过战力阈值
            for ev in ["might_threshold_up", "might_ten_threshold_up"] {
                push_produced_event(
                    sig,
                    env,
                    ev,
                    sig.printed.clone(),
                    SeatRel::Own,
                    PortVia::SelfLifecycle,
                    &scope,
                    None,
                );
            }
        }
    }
}

fn extract_replacement(
    rep: &Replacement,
    sig: &mut CardSignature,
    env: &ExtractEnv<'_>,
    visited_subs: &mut BTreeSet<String>,
) -> Result<(), String> {
    let mut scope = ScopeBindings {
        optional: rep.optional,
        ..ScopeBindings::default()
    };
    if let Some(cond) = &rep.filter.condition {
        walk_condition_consumes(cond, sig, env, &scope);
    }
    let mut subj_obj = ObjDesc::any(env.vocab.all_card_types_mask, env.vocab.board_zones_mask);
    if let Some(subj_filter) = &rep.filter.subject {
        walk_filter_nested_consumes(subj_filter, sig, env, &scope);
        subj_obj = refine_obj_from_filter(subj_filter, subj_obj, env.vocab, &sig.printed);
    }
    if let Some(bind) = &rep.bind_subject {
        scope
            .registers
            .insert(bind.clone(), (subj_obj.clone(), rep.filter.subject.clone()));
    }
    // 死亡替代保护（如 `intent: destroy` 改为放逐或召回）：按《构筑协同关系图方案》10.2 节补 `R MODIFIES A`
    if rep.filter.intent == "destroy" && subj_obj.controller != SeatRel::Opp {
        let is_self_only = rep.filter.subject.as_ref().is_some_and(|f| {
            let dummy = ObjDesc::any(env.vocab.all_card_types_mask, env.vocab.all_zones_mask);
            !super::matcher::may_match_filter(
                f,
                &dummy,
                MatchContext {
                    vocab: env.vocab,
                    consumer_card: Some(sig.card_def_id),
                    subject_as_source: false,
                    alignment: SeatAlignment::SameSeat,
                },
            )
            .may_hold()
        });
        if !is_self_only {
            sig.modifies.push(ModPort {
                polarity: ModPolarity::Positive,
                target: subj_obj,
                layer: "death_replacement".to_owned(),
                boosts_might: false,
                suppressed_rule_bits: 0,
                filter_ast: rep.filter.subject.clone(),
            });
        }
    }
    walk_instructions(&rep.body, sig, env, &mut scope, visited_subs)
}

fn extract_play_spec(
    play: &PlaySpec,
    sig: &mut CardSignature,
    env: &ExtractEnv<'_>,
    base_scope: &mut ScopeBindings,
    visited_subs: &mut BTreeSet<String>,
) -> Result<(), String> {
    if let Some(def) = &play.default {
        extract_play_grant(def, true, sig, env, base_scope);
    }
    for alt in &play.alt_routes {
        extract_play_grant(alt, true, sig, env, base_scope);
    }
    if let Some(concealed) = &play.concealed {
        extract_cost_bundle(&concealed.cover_cost, sig, env, base_scope);
    }
    if let Some(cost) = &play.additional_cost {
        extract_cost_bundle(cost, sig, env, base_scope);
    }
    for rc in &play.repeat_costs {
        if let Some(cond) = &rc.condition {
            walk_condition_consumes(cond, sig, env, base_scope);
        }
        extract_cost_bundle(&rc.cost, sig, env, base_scope);
    }
    if let Some(disc) = &play.object_disclosure {
        let mut obj = ObjDesc::any(
            env.vocab.all_card_types_mask,
            env.vocab.zone_bit("hand") | env.vocab.board_zones_mask,
        );
        obj.controller = SeatRel::Own;
        let mut filters = Vec::new();
        if let Some(ct) = &disc.card_type {
            obj.card_types = env.vocab.card_type_bit(ct);
            filters.push(FilterExpr::CardType {
                card_type: ct.clone(),
            });
        }
        if let Some(tr) = &disc.trait_id {
            obj.tags
                .require_tag(env.vocab.trait_id(tr), &tr.to_ascii_lowercase(), true);
            filters.push(FilterExpr::Trait {
                trait_name: tr.clone(),
            });
        }
        if let Some(kw) = &disc.keyword {
            if let Some(b) = env.vocab.keyword_bit(kw) {
                obj.kw_known |= b;
                obj.kw_may |= b;
            }
            filters.push(FilterExpr::Keyword {
                keyword: kw.clone(),
            });
        }
        if !filters.is_empty() {
            sig.consumes.push(Port {
                event_class: EventClass::Play,
                dialect_event: u16::MAX,
                event_name: String::new(),
                obj,
                player: SeatRel::Own,
                via: PortVia::Cost,
                timing: Timing::Immediate,
                optional: true,
                usage_limited: false,
                self_subject_only: false,
                counter: None,
                resource: None,
                filter_ast: Some(FilterExpr::All { filters }),
                completed_play_filter: None,
            });
        }
    }
    if let Some(ct) = &play.chain_target {
        let has_ability_kind = ct
            .kinds
            .iter()
            .any(|k| matches!(k, ChainEntryKind::Activated | ChainEntryKind::Triggered));
        let base_ct_mask = ct
            .card_type
            .as_deref()
            .map(|c| env.vocab.card_type_bit(c))
            .filter(|&m| m != 0)
            .unwrap_or(env.vocab.all_card_types_mask);
        let ct_mask = if has_ability_kind {
            base_ct_mask
                | env.vocab.card_type_bit("unit")
                | env.vocab.card_type_bit("gear")
                | env.vocab.card_type_bit("legend")
                | env.vocab.card_type_bit("battlefield")
        } else {
            base_ct_mask
        };
        let mut target = ObjDesc::any(
            ct_mask,
            env.vocab.zone_bit("chain") | env.vocab.zone_bit("stack"),
        );
        target.controller = if ct.opponent_only {
            SeatRel::Opp
        } else {
            SeatRel::Any
        };
        if !has_ability_kind {
            for lim in &ct.printed_limits {
                if let Some(&slot) = env.vocab.stat_slots.get(&lim.stat) {
                    target.stats[slot] = target.stats[slot].intersect(Interval {
                        min: i32::from(lim.minimum),
                        max: i32::from(lim.maximum),
                    });
                }
            }
        }
        push_produced_event(
            sig,
            env,
            "target_declared",
            target.clone(),
            SeatRel::Own,
            PortVia::EffectBody,
            base_scope,
            None,
        );
        base_scope.targets.insert(ct.bind.clone(), (target, None));
    }
    register_targets(&play.targets, sig, env, base_scope, true);
    if let Some(modes) = &play.modes {
        for opt in &modes.options {
            extract_play_mode(opt, sig, env, base_scope, visited_subs)?;
        }
    }
    Ok(())
}

/// 为整批卡牌提取完整 `CardSignature` 列表。
pub fn extract_all_signatures(
    pack: Option<&ArchivedGamePack>,
    vocab: &SynergyVocab,
    intent_events: &IntentEventsTable,
    dialect_ops: &DialectOpSignaturesTable,
    behaviors_by_id: &BTreeMap<String, CardBehaviorIR>,
    strict_tables: bool,
) -> Result<Vec<CardSignature>, String> {
    let mut ordered_cards: Vec<(u32, String, ObjDesc, bool)> = Vec::new();
    let mut all_printed = BTreeMap::new();

    if let Some(pack) = pack {
        for (idx, card) in pack.cards.iter().enumerate() {
            let def_id = idx as u32;
            let card_id = pack
                .strings
                .get(card.card_id.to_native() as usize)
                .ok_or_else(|| format!("pack card #{idx} has invalid card_id string index"))?
                .as_str()
                .to_owned();
            let (printed, has_executable) = read_printed_obj_from_pack(pack, card, def_id, vocab);
            all_printed.insert(def_id, printed.clone());
            ordered_cards.push((def_id, card_id, printed, has_executable));
        }
        // 确认 behaviors_by_id 中不存在未知于 pack 的幽灵卡（若有则检查是否属于同快照）
    } else {
        for (idx, (card_id, ir)) in behaviors_by_id.iter().enumerate() {
            let def_id = vocab.card_ids.get(card_id).copied().unwrap_or(idx as u32);
            let printed = infer_printed_obj_without_pack(ir, def_id, vocab);
            all_printed.insert(def_id, printed.clone());
            ordered_cards.push((def_id, card_id.clone(), printed, true));
        }
    }

    let non_pool_types = vocab.card_type_bit("battlefield")
        | vocab.card_type_bit("legend")
        | vocab.card_type_bit("rune")
        | vocab.card_type_bit("other");

    let mut signatures = Vec::with_capacity(ordered_cards.len());
    for (def_id, card_id, printed, has_executable) in ordered_cards {
        let ir = if has_executable {
            behaviors_by_id.get(&card_id)
        } else {
            None
        };
        let is_playable_pool_card = printed.is_token != Some(true)
            && (printed.card_types & !non_pool_types != 0 || non_pool_types == 0);

        let mut sig = CardSignature {
            card_def_id: def_id,
            card_id,
            is_playable_pool_card,
            printed,
            produces: Vec::new(),
            consumes: Vec::new(),
            modifies: Vec::new(),
            fetches: Vec::new(),
            answers: Vec::new(),
            suppressed_rules_mask: 0,
            has_escape_hatch: false,
            escape_hatch_ops: Vec::new(),
        };

        let mut sub_map = BTreeMap::new();
        if let Some(ir) = ir {
            for sub in &ir.subroutines {
                sub_map.insert(sub.id.as_str(), sub);
            }
        }
        let env = ExtractEnv {
            vocab,
            intent_events,
            dialect_ops,
            all_printed: &all_printed,
            subroutines: sub_map,
            strict_tables,
        };

        add_self_lifecycle_ports(&mut sig, ir, &env);

        if let Some(ir) = ir {
            let mut base_scope = ScopeBindings::default();
            let mut visited_subs = BTreeSet::new();
            if let Some(play) = &ir.play {
                extract_play_spec(play, &mut sig, &env, &mut base_scope, &mut visited_subs)?;
            }
            for sa in &ir.static_abilities {
                extract_static_ability(sa, &mut sig, &env);
            }
            for rep in &ir.replacements {
                extract_replacement(rep, &mut sig, &env, &mut visited_subs)?;
            }
            for eff in &ir.effects {
                match eff {
                    Effect::ResolveWithPlayerTarget { body, .. } => {
                        let mut scope = base_scope.clone();
                        walk_instructions(body, &mut sig, &env, &mut scope, &mut visited_subs)?;
                    }
                    Effect::Resolve {
                        targets,
                        condition,
                        usage_limit,
                        body,
                        ..
                    } => {
                        let mut scope = base_scope.clone();
                        scope.usage_limited = usage_limit.is_some();
                        if let Some(cond) = condition {
                            walk_condition_consumes(cond, &mut sig, &env, &scope);
                        }
                        register_targets(targets, &mut sig, &env, &mut scope, false);
                        walk_instructions(body, &mut sig, &env, &mut scope, &mut visited_subs)?;
                    }
                    Effect::Triggered {
                        event,
                        capture,
                        optional,
                        finalization_cost,
                        targets,
                        condition,
                        usage_limit,
                        body,
                        ..
                    } => {
                        extract_trigger_event_consume(
                            event,
                            *capture,
                            &mut sig,
                            &env,
                            Timing::Immediate,
                            *optional,
                            usage_limit.is_some(),
                        )?;
                        let mut scope = ScopeBindings {
                            optional: *optional,
                            usage_limited: usage_limit.is_some(),
                            first_play_target: base_scope.first_play_target.clone(),
                            ..ScopeBindings::default()
                        };
                        if let Some(cost) = finalization_cost {
                            extract_cost_bundle(cost, &mut sig, &env, &mut scope);
                        }
                        if let Some(cond) = condition {
                            walk_condition_consumes(cond, &mut sig, &env, &scope);
                        }
                        register_targets(targets, &mut sig, &env, &mut scope, false);
                        walk_instructions(body, &mut sig, &env, &mut scope, &mut visited_subs)?;
                    }
                    Effect::Activated {
                        active_zones,
                        cost,
                        targets,
                        condition,
                        usage_limit,
                        body,
                        ..
                    } => {
                        let mut scope = ScopeBindings {
                            usage_limited: usage_limit.is_some(),
                            ..ScopeBindings::default()
                        };
                        let legend_bit = vocab.card_type_bit("legend");
                        if legend_bit != 0
                            && sig.printed.card_types & legend_bit == 0
                            && active_zones.iter().any(|z| z == "legend")
                        {
                            let mut granted_host =
                                ObjDesc::any(legend_bit, vocab.zone_bit("legend"));
                            granted_host.controller = SeatRel::Own;
                            for ev in ["completed_activation", "orientation_changed"] {
                                push_produced_event(
                                    &mut sig,
                                    &env,
                                    ev,
                                    granted_host.clone(),
                                    SeatRel::Own,
                                    PortVia::EffectBody,
                                    &scope,
                                    None,
                                );
                            }
                        }
                        extract_cost_bundle(cost, &mut sig, &env, &mut scope);
                        if let Some(cond) = condition {
                            walk_condition_consumes(cond, &mut sig, &env, &scope);
                        }
                        register_targets(targets, &mut sig, &env, &mut scope, false);
                        walk_instructions(body, &mut sig, &env, &mut scope, &mut visited_subs)?;
                    }
                }
            }
        }

        signatures.push(sig);
    }

    Ok(signatures)
}
