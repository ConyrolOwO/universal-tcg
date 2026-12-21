//! Public counterfactuals have no deck-list input. Build a synthetic inventory
//! from projected objects and counts, then let the native assignment boundary
//! replace every private slot, clear private journals and re-project the ballot.
use super::env::Session;
use crate::riftbound::pack_store::{CardQuickMeta, LoadedPack};
use std::collections::BTreeMap;
use tcg_core::{CardDefId, SeatId, ZoneId};
use tcg_ir::eval::ExprHost;
use tcg_pack::ArchivedSlotKind;
use tcg_riftbound::{
    duel::{DeterminizationDeck, HiddenAssignment, SessionRequest},
    setup::SeatZone,
};

/// Inert main-deck marker. The other partitions require type-correct witnesses:
/// in particular, the engine rejects a facedown assignment without Hidden.
#[derive(Clone, Copy)]
pub(super) struct Placeholders {
    pub(super) blank: CardDefId,
    concealed: CardDefId,
    rune: CardDefId,
    reserve: CardDefId,
}

impl Placeholders {
    pub(super) fn new(pack: &LoadedPack) -> Result<Self, String> {
        let find = |test: fn(CardQuickMeta) -> bool| {
            pack.card_meta
                .iter()
                .position(|&m| test(m))
                .map(|i| CardDefId(i as u32))
                .ok_or("pack lacks a type-compatible public sandbox marker")
        };
        let archive = pack.view.body;
        let blank = pack
            .card_meta
            .iter()
            .enumerate()
            .position(|(i, m)| {
                let card = &archive.cards[i];
                let start = card.slots.start.to_native() as usize;
                !m.has_printed_cost
                    && m.energy == 0
                    && m.power == 0
                    && !m.is_reaction
                    && !m.is_spell
                    && !m.is_unit
                    && !m.is_gear
                    && !m.is_legend
                    && !m.is_rune
                    && !m.is_battlefield
                    && card.keyword_mask.iter().all(|w| w.to_native() == 0)
                    && archive.bytecode.slots[start..start + card.slots.len.to_native() as usize]
                        .iter()
                        .all(|s| matches!(s.kind, ArchivedSlotKind::Base))
            })
            .ok_or("pack lacks a costless, ability-free sandbox marker")?;
        Ok(Self {
            blank: CardDefId(blank as u32),
            concealed: find(|m| m.is_hidden && !m.is_reaction)?,
            rune: find(|m| m.is_rune && m.rune_domain_mask != 0)?,
            reserve: find(|m| m.is_battlefield)?,
        })
    }
}

#[derive(Default)]
struct Inventory {
    main: BTreeMap<CardDefId, u16>,
    runes: BTreeMap<CardDefId, u16>,
    fields: BTreeMap<CardDefId, u16>,
}

impl Inventory {
    fn add(&mut self, pack: &LoadedPack, face: CardDefId, n: u16) {
        let meta = pack.quick_meta(face);
        let counts = if meta.is_rune {
            &mut self.runes
        } else if meta.is_battlefield {
            &mut self.fields
        } else {
            &mut self.main
        };
        *counts.entry(face).or_default() += n;
    }

    fn deck(&self) -> DeterminizationDeck<'_> {
        DeterminizationDeck {
            main: &self.main,
            runes: &self.runes,
            battlefields: &self.fields,
        }
    }
}

pub(super) struct PublicSanitizedSandbox {
    pub(super) session: Session,
}

impl PublicSanitizedSandbox {
    pub(super) fn new(
        live: &Session,
        request: SessionRequest,
        pack: &LoadedPack,
        markers: Placeholders,
    ) -> Result<Self, String> {
        let actor = request.actor;
        let opponent = SeatId::new(1 - actor.index()).unwrap();
        let duel = live.duel();
        let zones = duel.zones();
        let world = duel.world();
        let view = live.observe(actor).ok_or("missing root projection")?;
        let mut lists = [Inventory::default(), Inventory::default()];
        let mut assignment = HiddenAssignment::new();

        for z in (0..world.zone_count()).map(ZoneId) {
            let visible = view.cards_in(z).unwrap_or_default();
            let total = world.members(z).ok_or("missing zone")?.len();
            if total == 0 {
                continue;
            }
            let owner = world
                .zone(z)
                .ok_or("missing zone description")?
                .owner
                .unwrap_or(opponent);
            let role = |kind| zones.owned(owner, kind) == Some(z);
            let ordered = role(SeatZone::Deck) || role(SeatZone::RuneDeck);
            let unknown = total - visible.len();
            let marker = if role(SeatZone::RuneDeck) {
                markers.rune
            } else if role(SeatZone::BattlefieldReserve) {
                markers.reserve
            } else if role(SeatZone::Hand) || role(SeatZone::Deck) {
                markers.blank
            } else {
                markers.concealed
            };
            if unknown != 0 {
                lists[usize::from(owner.index())].add(pack, marker, unknown as u16);
            }
            let mut slots = vec![marker; if ordered { total } else { unknown }];
            for card in visible {
                let entity = duel
                    .visible_choice_entity(actor, card.handle)
                    .ok_or("unresolved visible object")?;
                if ordered {
                    // Preserve the exact position, even for a partially visible top/bottom.
                    let pos = world
                        .locate(entity.entity)
                        .ok_or("missing known position")?;
                    slots[usize::from(pos.slot)] = card.definition;
                }
                // Generated tokens and legends do not consume registered main copies.
                if !pack.quick_meta(card.definition).is_legend
                    && !duel.is_token(entity).unwrap_or(false)
                {
                    lists[usize::from(card.owner.index())].add(pack, card.definition, 1);
                }
            }
            if !slots.is_empty() {
                assignment.insert(z, slots);
            }
        }

        let session = live
            .determinize_with_assignment(
                request,
                lists.each_ref().map(Inventory::deck),
                &assignment,
                0,
            )
            .map_err(|e| format!("public assignment failed: {e}"))?;
        Ok(Self { session })
    }
}
