//! Fixed-size, viewer-local entity and relation features.

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, HashMap};

use tcg_core::{
    CardDefId, SeatId, ZoneId,
    observation::{ObservedCard, OpaqueHandle},
    random::RngSource,
};
use tcg_ir::eval::ExprHost;
use tcg_riftbound::{
    duel::{Duel, DuelObservation, PublicChainItemKind, PublicChainItemView, PublicPromptContext},
    priority::ChainId,
    setup::{READY, SeatZone},
};

use super::encode_card_id;
use crate::{
    common::schema::{
        CARD_ID_OFFSET, ENTITY_FEAT_DIM, HIDDEN_BACK_CARD_ID, MAX_CANDIDATES, MAX_ENTITIES,
        PublicObsFrame, RelEdgeType,
    },
    riftbound::pack_store::{CardQuickMeta, LoadedPack},
};

#[derive(Clone, Copy, Eq, PartialEq)]
enum Category {
    Hand = 0,
    Base = 1,
    Runes = 2,
    Legend = 3,
    Champion = 4,
    Trash = 5,
    Banish = 6,
    Chain = 7,
    BattlefieldUnit = 8,
    OppHiddenBack = 9,
    BattlefieldCard = 10,
    OwnConcealed = 11,
    SyntheticChainItem = 12,
    Other = 13,
}

impl Category {
    fn is_battlefield(self) -> bool {
        matches!(self, Self::BattlefieldUnit | Self::BattlefieldCard)
    }
}

#[derive(Clone, Copy)]
struct Placement {
    zone: Option<ZoneId>,
    category: Category,
    battlefield: Option<usize>,
}

impl Placement {
    fn in_zone(zone: ZoneId, category: Category) -> Self {
        Self {
            zone: Some(zone),
            category,
            battlefield: None,
        }
    }
}

#[derive(Default)]
pub(super) struct EntityEncoding {
    pub(super) by_handle: HashMap<OpaqueHandle, usize>,
    pub(super) overflow_faces: HashMap<OpaqueHandle, u16>,
    pub(super) chain_slots: BTreeMap<ChainId, usize>,
    pub(super) battlefield_slots: HashMap<ZoneId, usize>,
}

struct Slotted<'a> {
    placement: Placement,
    controller: SeatId,
    face: Option<&'a ObservedCard>,
}

struct Slots<'a, 'f> {
    viewer: SeatId,
    frame: &'f mut PublicObsFrame,
    ordered: Vec<Slotted<'a>>,
    encoding: EntityEncoding,
}

impl<'a, 'f> Slots<'a, 'f> {
    fn new(viewer: SeatId, frame: &'f mut PublicObsFrame) -> Self {
        Self {
            viewer,
            frame,
            ordered: Vec::with_capacity(MAX_ENTITIES),
            encoding: EntityEncoding::default(),
        }
    }

    fn section(&mut self, slot: usize) -> &mut [f32] {
        &mut self.frame.entity_num_feat[slot * ENTITY_FEAT_DIM..][..ENTITY_FEAT_DIM]
    }

    fn write_slot(
        &mut self,
        face: Option<&'a ObservedCard>,
        placement: Placement,
        owner: SeatId,
        controller: SeatId,
        card_id: u16,
    ) -> Option<usize> {
        let slot = self.ordered.len();
        if slot == MAX_ENTITIES {
            return None;
        }
        self.ordered.push(Slotted {
            placement,
            controller,
            face,
        });
        self.frame.entity_card_id[slot] = card_id;
        self.frame.entity_mask[slot] = true;
        let viewer = self.viewer;
        let number = self.section(slot);
        number[0] = u8::from(owner == viewer).into();
        number[1] = u8::from(controller == viewer).into();
        number[2 + placement.category as usize] = 1.0;
        if let Some(field) = placement.battlefield {
            number[16 + field] = 1.0;
        }
        if let Some(card) = face {
            number[19 + usize::from(card.orientation != READY)] = 1.0;
        }
        Some(slot)
    }

    fn push_face(&mut self, card: &'a ObservedCard, placement: Placement) -> Option<usize> {
        if let Some(&slot) = self.encoding.by_handle.get(&card.handle) {
            return Some(slot);
        }
        let slot = self.write_slot(
            Some(card),
            placement,
            card.owner,
            card.controller,
            encode_card_id(card.definition),
        )?;
        self.encoding.by_handle.insert(card.handle, slot);
        Some(slot)
    }

    fn fill_zone(&mut self, view: &DuelObservation<'a>, zone: ZoneId, placement: Placement) {
        for card in view.cards_in(zone).unwrap_or_default() {
            if placement.category == Category::OwnConcealed && card.owner != self.viewer {
                continue;
            }
            if self.push_face(card, placement).is_none() {
                break;
            }
        }
    }

    fn pin(&mut self, card: &'a ObservedCard, placement: Placement) {
        if self.push_face(card, placement).is_none() {
            self.encoding
                .overflow_faces
                .insert(card.handle, encode_card_id(card.definition));
        }
    }

    fn write_base_edges(&mut self) {
        for (source, a) in self.ordered.iter().enumerate() {
            let pa = a.placement;
            for (target, b) in self.ordered.iter().enumerate() {
                if source == target {
                    continue;
                }
                let pb = b.placement;
                let edge = if pa.category.is_battlefield()
                    && pb.category.is_battlefield()
                    && pa.battlefield.is_some()
                    && pa.battlefield == pb.battlefield
                {
                    if pa.category == Category::BattlefieldCard
                        || pb.category == Category::BattlefieldCard
                        || a.controller == b.controller
                    {
                        RelEdgeType::SameBattlefield
                    } else {
                        RelEdgeType::ContestOpponent
                    }
                } else if pa.zone.is_some() && pa.zone == pb.zone && a.controller == b.controller {
                    RelEdgeType::SameZone
                } else {
                    continue;
                };
                self.frame.rel_edge_type[source * MAX_ENTITIES + target] = edge as u8;
            }
        }
    }

    fn edge(&mut self, source: usize, target: usize, edge: RelEdgeType) {
        if source != target {
            self.frame.rel_edge_type[source * MAX_ENTITIES + target] = edge as u8;
        }
    }

    fn write_visible_details<R: RngSource + Clone>(
        &mut self,
        duel: &Duel<'_, R>,
        pack: &LoadedPack,
        view: &DuelObservation<'_>,
    ) {
        let mut legends = [None; 2];
        let mut objects = [None; MAX_ENTITIES];
        for (slot, object) in objects.iter_mut().enumerate().take(self.ordered.len()) {
            let entry = &self.ordered[slot];
            let Some(card) = entry.face else {
                // A synthesized announcement gets metadata solely from its declared face.
                let id = self.frame.entity_card_id[slot];
                if let Some(def) = id.checked_sub(CARD_ID_OFFSET) {
                    write_card_types(self.section(slot), pack.quick_meta(CardDefId(def.into())));
                }
                continue;
            };
            let metadata = pack.quick_meta(card.definition);
            let field = matches!(
                entry.placement.category,
                Category::Base | Category::BattlefieldUnit
            );
            let reference = duel.visible_choice_entity(self.viewer, card.handle);
            *object = reference.map(|reference| (reference, metadata.is_gear));
            if entry.placement.category == Category::Legend && metadata.is_legend {
                legends[usize::from(card.owner.index())].get_or_insert(slot);
            }
            let might = if field && metadata.is_unit {
                reference
                    .zip(pack.might_stat)
                    .and_then(|(unit, stat)| duel.derived_stat(unit, stat))
                    .unwrap_or(metadata.might.into())
            } else {
                metadata.might.into()
            };
            let counter = |counter| {
                reference
                    .zip(counter)
                    .and_then(|(entity, id)| duel.counter(entity, id))
                    .unwrap_or(0)
            };
            let damage = if field && metadata.is_unit {
                counter(pack.damage_counter)
            } else {
                0
            };
            let number = self.section(slot);
            write_entity_numbers(number, metadata, might, damage);
            number[31] = counter(pack.buff_counter).clamp(0, 8) as f32 / 8.0;
            for (offset, id) in [
                pack.empowered_counter,
                pack.stunned_counter,
                pack.in_combat_counter,
                pack.attacking_counter,
            ]
            .into_iter()
            .enumerate()
            {
                number[32 + offset] = u8::from(counter(id) > 0).into();
            }
            for keyword in 0..35_u8 {
                let live = reference
                    .filter(|_| field)
                    .and_then(|entity| duel.has_keyword(entity, keyword.into()))
                    .unwrap_or_else(|| card.keywords.contains(keyword));
                number[38 + usize::from(keyword)] = u8::from(live).into();
            }
            number[78] = u8::from(view.is_copied_token(card.handle)).into();
        }
        for (slot, entry) in self.ordered.iter().enumerate() {
            let owner = entry.face.map_or(entry.controller, |card| card.owner);
            if let Some(legend) = legends[usize::from(owner.index())]
                && slot != legend
            {
                self.frame.rel_edge_type[slot * MAX_ENTITIES + legend] =
                    RelEdgeType::OwnerLegend as u8;
            }
        }
        if let Some(attached) = pack.attached_relation {
            for (gear_slot, gear) in objects.iter().copied().enumerate() {
                let Some((gear, true)) = gear else {
                    continue;
                };
                for (host_slot, host) in objects.iter().copied().enumerate() {
                    if let Some((host, _)) = host
                        && duel.related(attached, gear, host) == Some(true)
                    {
                        self.edge(gear_slot, host_slot, RelEdgeType::AttachedTo);
                        self.edge(host_slot, gear_slot, RelEdgeType::AttachedTo);
                    }
                }
            }
        }
    }

    fn write_target(&mut self, source: usize, target: usize, edge: RelEdgeType) {
        self.edge(source, target, edge);
        self.edge(target, source, RelEdgeType::TargetedByChain);
        let count = &mut self.section(target)[77];
        *count = (*count + 0.25).min(1.0);
    }

    fn write_chain(
        &mut self,
        chain: &[PublicChainItemView],
        field_index: impl Fn(ZoneId) -> Option<usize>,
    ) {
        let divisor = chain.len().saturating_sub(1).max(1) as f32;
        for (index, item) in chain.iter().enumerate() {
            let Some(&slot) = self.encoding.chain_slots.get(&item.chain_id) else {
                continue;
            };
            let viewer = self.viewer;
            let synthetic = self.ordered[slot].face.is_none();
            let number = self.section(slot);
            number[36] = index as f32 / divisor;
            number[37] = u8::from(synthetic).into();
            if let Some(target) = item.target_player {
                number[73 + usize::from(target != viewer)] = 1.0;
            }
            number[75] = u8::from(item.is_scoring_trigger).into();
            number[76] = item
                .selected_mode
                .map_or(0.0, |mode| f32::from(mode.saturating_add(1).min(4)) / 4.0);
            if let Some(field) = item.target_zone.and_then(&field_index) {
                number[16..19].fill(0.0);
                number[16 + field] = 1.0;
            }
            if synthetic
                && let Some(source) = item
                    .source_handle
                    .and_then(|handle| self.encoding.by_handle.get(&handle).copied())
            {
                self.edge(slot, source, RelEdgeType::ChainSource);
            }
            let primary_handle = item.target_handles.first().copied();
            for &target in &item.target_handles {
                let primary = Some(target) == primary_handle;
                if let Some(&target) = self.encoding.by_handle.get(&target) {
                    self.write_target(
                        slot,
                        target,
                        if primary {
                            RelEdgeType::ChainTargets
                        } else {
                            RelEdgeType::ChainTargetSecondary
                        },
                    );
                }
            }
            for id in &item.target_chain_ids {
                if let Some(&target) = self.encoding.chain_slots.get(id) {
                    if item.kind == PublicChainItemKind::Token {
                        self.edge(slot, target, RelEdgeType::ChainSource);
                    } else {
                        self.write_target(slot, target, RelEdgeType::ChainTargets);
                    }
                }
            }
            if let Some(target) = item
                .target_zone
                .and_then(|zone| self.encoding.battlefield_slots.get(&zone))
                .copied()
            {
                self.write_target(slot, target, RelEdgeType::ChainTargets);
            }
        }
    }
}

fn write_card_types(number: &mut [f32], card: CardQuickMeta) {
    let kind = card.type_category();
    if kind < 6 {
        number[25 + kind] = 1.0;
    }
}

fn write_entity_numbers(number: &mut [f32], card: CardQuickMeta, might: i32, damage: i32) {
    if card.is_unit {
        number[21] = might.clamp(-12, 36) as f32 / 12.0;
        number[22] = f32::from(card.might.min(24)) / 12.0;
        number[23] = damage.clamp(0, 36) as f32 / 12.0;
        number[24] = might.saturating_sub(damage).clamp(-12, 36) as f32 / 12.0;
    }
    write_card_types(number, card);
}

fn discards<'a>(
    view: &DuelObservation<'a>,
    zones: [Option<ZoneId>; 2],
) -> impl Iterator<Item = (&'a ObservedCard, Placement)> {
    let piles = zones.map(|zone| {
        zone.and_then(|zone| view.cards_in(zone))
            .unwrap_or_default()
    });
    let depth = piles.iter().map(|pile| pile.len()).max().unwrap_or(0);
    (0..depth).flat_map(move |index| {
        piles
            .into_iter()
            .zip([Category::Trash, Category::Banish])
            .filter_map(move |(pile, category)| {
                let card = pile.iter().rev().nth(index)?;
                Some((card, Placement::in_zone(card.anchor.zone, category)))
            })
    })
}

pub(super) struct EntityBoardContext<'a> {
    pub chain: &'a [PublicChainItemView],
    pub prompt: Option<&'a PublicPromptContext>,
    pub candidates: Option<&'a [u16]>,
}

pub(super) fn encode_entities<R: RngSource + Clone>(
    duel: &Duel<'_, R>,
    pack: &LoadedPack,
    view: &DuelObservation<'_>,
    viewer: SeatId,
    context: EntityBoardContext<'_>,
    frame: &mut PublicObsFrame,
) -> EntityEncoding {
    let EntityBoardContext {
        chain,
        prompt,
        candidates,
    } = context;
    let zones = duel.zones();
    let world = duel.world();
    let opponent = SeatId::new(viewer.index() ^ 1).unwrap();
    let seats = [viewer, opponent];
    let fields: Vec<_> = zones.active_battlefields(world).take(3).collect();
    let field_index = |zone| fields.iter().position(|&field| field == zone);
    let mut locations = HashMap::new();
    for (kind, category) in [
        (SeatZone::Hand, Category::Hand),
        (SeatZone::Base, Category::Base),
        (SeatZone::Chain, Category::Chain),
        (SeatZone::Legend, Category::Legend),
        (SeatZone::Champion, Category::Champion),
        (SeatZone::Runes, Category::Runes),
        (SeatZone::Trash, Category::Trash),
        (SeatZone::Banish, Category::Banish),
    ] {
        for zone in seats.into_iter().filter_map(|seat| zones.owned(seat, kind)) {
            locations.insert(zone, Placement::in_zone(zone, category));
        }
    }
    let extra_concealed = fields
        .get(2)
        .and_then(|site| site.0.checked_add(1).map(ZoneId))
        .filter(|&zone| {
            world
                .zone(zone)
                .zip(world.zone(zones.concealed[0]))
                .is_some_and(|(a, b)| a.kind == b.kind)
        });
    let concealed: Vec<_> = zones.concealed.into_iter().chain(extra_concealed).collect();
    for (index, &zone) in fields.iter().enumerate() {
        locations.insert(
            zone,
            Placement {
                zone: Some(zone),
                category: Category::BattlefieldUnit,
                battlefield: Some(index),
            },
        );
    }
    for (index, &zone) in concealed.iter().enumerate() {
        locations.insert(
            zone,
            Placement {
                zone: Some(zone),
                category: Category::OwnConcealed,
                battlefield: Some(index),
            },
        );
    }
    let selected_fields: Vec<_> = duel.battlefield_sources().collect();
    let mut faces = HashMap::new();
    let mut field_cards = [None; 3];
    for zone in (0..world.zone_count()).map(ZoneId) {
        for card in view.cards_in(zone).unwrap_or_default() {
            let placement = if zone == zones.battlefield_cards {
                let field = duel
                    .visible_choice_entity(viewer, card.handle)
                    .and_then(|reference| {
                        selected_fields.iter().find(|site| site.card == reference)
                    })
                    .and_then(|site| field_index(site.site));
                let Some(field) = field else {
                    continue;
                };
                let placement = Placement {
                    zone: Some(zone),
                    category: Category::BattlefieldCard,
                    battlefield: Some(field),
                };
                field_cards[field] = Some((card, placement));
                placement
            } else {
                locations
                    .get(&zone)
                    .copied()
                    .unwrap_or_else(|| Placement::in_zone(zone, Category::Other))
            };
            faces.insert(card.handle, (card, placement));
        }
    }

    let mut slots = Slots::new(viewer, frame);
    let native = view.candidates().unwrap_or_default();
    let default_indices: [u16; MAX_CANDIDATES] = std::array::from_fn(|index| index as u16);
    let pins = candidates
        .unwrap_or(&default_indices)
        .iter()
        .filter_map(|&index| native.get(usize::from(index)))
        .flat_map(|candidate| [candidate.subject, candidate.target].into_iter().flatten());
    let prompt_pins = prompt.into_iter().flat_map(|context| {
        context
            .source_handle
            .into_iter()
            .chain(context.already_selected_handles.iter().copied())
    });
    for handle in pins.chain(prompt_pins) {
        if let Some(&(card, placement)) = faces.get(&handle) {
            slots.pin(card, placement);
        }
    }
    for (&zone, card) in fields.iter().zip(field_cards) {
        if let Some((card, placement)) = card
            && let Some(slot) = slots.push_face(card, placement)
        {
            slots.encoding.battlefield_slots.insert(zone, slot);
        }
    }
    for item in chain {
        let slot = if let Some((card, placement)) = item
            .physical_handle
            .and_then(|handle| faces.get(&handle))
            .copied()
        {
            slots.push_face(card, placement)
        } else {
            slots.write_slot(
                None,
                Placement {
                    zone: zones.owned(item.controller, SeatZone::Chain),
                    category: Category::SyntheticChainItem,
                    battlefield: None,
                },
                item.controller,
                item.controller,
                item.declared_card_def
                    .map_or(HIDDEN_BACK_CARD_ID, encode_card_id),
            )
        };
        if let Some(slot) = slot {
            slots.encoding.chain_slots.insert(item.chain_id, slot);
        }
    }
    let home_zones = |kind| {
        seats
            .into_iter()
            .filter_map(move |seat| zones.owned(seat, kind))
    };
    for zone in home_zones(SeatZone::Chain)
        .chain(fields.iter().copied())
        .chain(home_zones(SeatZone::Base))
        .chain(zones.owned(viewer, SeatZone::Hand))
    {
        slots.fill_zone(view, zone, locations[&zone]);
    }
    for &zone in &concealed {
        let placement = locations[&zone];
        for card in view
            .cards_in(zone)
            .into_iter()
            .flatten()
            .filter(|card| card.controller == viewer)
        {
            slots.push_face(card, placement);
        }
    }
    for back in view.hidden_backs().filter(|back| back.actor != viewer) {
        slots.write_slot(
            None,
            Placement {
                zone: field_index(back.site).and_then(|field| concealed.get(field).copied()),
                category: Category::OppHiddenBack,
                battlefield: field_index(back.site),
            },
            back.actor,
            back.actor,
            HIDDEN_BACK_CARD_ID,
        );
    }
    for zone in home_zones(SeatZone::Legend)
        .chain(home_zones(SeatZone::Champion))
        .chain(home_zones(SeatZone::Runes))
    {
        slots.fill_zone(view, zone, locations[&zone]);
    }
    let mut piles = seats.map(|seat| {
        discards(
            view,
            [SeatZone::Trash, SeatZone::Banish].map(|kind| zones.owned(seat, kind)),
        )
    });
    loop {
        let mut added = false;
        for pile in &mut piles {
            if slots.ordered.len() == MAX_ENTITIES {
                break;
            }
            if let Some((card, placement)) =
                pile.find(|(card, _)| !slots.encoding.by_handle.contains_key(&card.handle))
            {
                slots.push_face(card, placement);
                added = true;
            }
        }
        if !added {
            break;
        }
    }

    slots.write_base_edges();
    slots.write_visible_details(duel, pack, view);
    slots.write_chain(chain, field_index);
    if let Some(prompt) = prompt {
        for target in &prompt.already_selected_handles {
            if let Some(&slot) = slots.encoding.by_handle.get(target) {
                slots.section(slot)[79] = 1.0;
            }
        }
    }
    slots.encoding
}
