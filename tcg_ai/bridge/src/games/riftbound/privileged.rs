//! Training-only hidden tokens and opponent-hand belief labels.
//!
//! Hidden zone reads are confined to this encoder and the privileged-enabled
//! training path that calls it.

use std::collections::BTreeMap;

use tcg_core::{CardDefId, EntityState, SeatId, WorldState, ZoneId, random::RngSource};
use tcg_riftbound::{
    duel::Duel,
    hidden::FACE_DOWN,
    setup::{Opening, SeatZone, Zones},
};

use super::{
    adapter::feat3::{PublicResourceSummary, public_resource_summary},
    pack_store::LoadedPack,
};
use crate::common::schema::{
    CARD_ID_OFFSET, MAX_PRIV_TOKENS, OPP_BELIEF_SLOTS, PRIV_FEAT_DIM, PrivilegedObsFrame,
};

const OPP_HAND_LIMIT: usize = 16;
const TOP_DECK_LIMIT: usize = 4;
const CONCEALED_TOKEN_END: usize = MAX_PRIV_TOKENS - 2 * TOP_DECK_LIMIT;

/// Encode hidden tokens and the opponent hand labels aligned to public tracker slots.
pub fn encode_privileged<R: RngSource + Clone>(
    duel: &Duel<'_, R>,
    pack: &LoadedPack,
    viewer: SeatId,
    opp_tracker_defs: &[Option<CardDefId>; OPP_BELIEF_SLOTS],
    out: &mut PrivilegedObsFrame,
) {
    out.clear();
    let Some(view) = duel.observe(viewer) else {
        return;
    };
    let zones = duel.zones();
    let resources = [SeatId::new(0).unwrap(), SeatId::new(1).unwrap()]
        .map(|seat| public_resource_summary(duel, pack, zones, &view, seat));
    encode_privileged_from_world(
        duel.world(),
        zones,
        pack,
        viewer,
        opp_tracker_defs,
        resources,
        duel.turn().priority().showdown().is_some(),
        out,
    );
}

/// Encode hidden tokens and opponent opening hand belief labels during exposed mulligan.
pub fn encode_opening_privileged<R: RngSource + Clone>(
    opening: &Opening<R>,
    pack: &LoadedPack,
    viewer: SeatId,
    opp_tracker_defs: &[Option<CardDefId>; OPP_BELIEF_SLOTS],
    out: &mut PrivilegedObsFrame,
) {
    out.clear();
    if opening.observe(viewer).is_none() {
        return;
    }
    let resources = [
        PublicResourceSummary::default(),
        PublicResourceSummary::default(),
    ];
    encode_privileged_from_world(
        opening.world(),
        opening.zones(),
        pack,
        viewer,
        opp_tracker_defs,
        resources,
        false,
        out,
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_privileged_from_world(
    world: &WorldState,
    zones: Zones,
    pack: &LoadedPack,
    viewer: SeatId,
    opp_tracker_defs: &[Option<CardDefId>; OPP_BELIEF_SLOTS],
    resources: [PublicResourceSummary; 2],
    in_showdown: bool,
    out: &mut PrivilegedObsFrame,
) {
    let opponent = SeatId::new(viewer.index() ^ 1).unwrap();
    let hand = zones
        .owned(opponent, SeatZone::Hand)
        .and_then(|zone| world.members(zone))
        .unwrap_or_default();

    let mut opp_hand_counts = BTreeMap::<CardDefId, usize>::new();
    for state in hand.iter().filter_map(|&id| world.entity(id)) {
        *opp_hand_counts.entry(state.definition).or_default() += 1;
    }
    for (label, definition) in out.belief_target.iter_mut().zip(opp_tracker_defs) {
        *label = f32::from(u8::from(
            definition.is_some_and(|def| opp_hand_counts.contains_key(&def)),
        ));
    }

    let mut tokens = PrivilegedTokens {
        out,
        pack,
        resources,
        in_showdown,
        count: 0,
    };
    for (pos, &id) in hand.iter().take(OPP_HAND_LIMIT).enumerate() {
        if let Some(state) = world.entity(id) {
            tokens.push(state, 0, pos, None);
        }
    }

    let concealed_zones = zones.concealed.into_iter().chain(
        zones
            .additional_battlefield(world)
            .map(|site| ZoneId(site.0 + 1)),
    );
    for (battlefield, zone) in concealed_zones.enumerate() {
        for (pos, &id) in world.members(zone).unwrap_or_default().iter().enumerate() {
            if tokens.count == CONCEALED_TOKEN_END {
                break;
            }
            if let Some(state) = world
                .entity(id)
                .filter(|state| state.orientation == FACE_DOWN)
            {
                let kind = if state.controller == viewer { 1 } else { 2 };
                tokens.push(state, kind, pos, Some(battlefield));
            }
        }
    }
    push_top_deck(world, zones, viewer, 3, &mut tokens);
    push_top_deck(world, zones, opponent, 4, &mut tokens);
}

fn push_top_deck(
    world: &WorldState,
    zones: Zones,
    seat: SeatId,
    kind: usize,
    tokens: &mut PrivilegedTokens<'_>,
) {
    let members = zones
        .owned(seat, SeatZone::Deck)
        .and_then(|zone| world.members(zone))
        .unwrap_or_default();
    for (pos, &id) in members.iter().take(TOP_DECK_LIMIT).enumerate() {
        if let Some(state) = world.entity(id) {
            tokens.push(state, kind, pos, None);
        }
    }
}

struct PrivilegedTokens<'a> {
    out: &'a mut PrivilegedObsFrame,
    pack: &'a LoadedPack,
    resources: [PublicResourceSummary; 2],
    in_showdown: bool,
    count: usize,
}

impl PrivilegedTokens<'_> {
    fn push(&mut self, state: &EntityState, kind: usize, pos: usize, battlefield: Option<usize>) {
        let idx = self.count;
        self.count += 1;
        let card = self.pack.quick_meta(state.definition);
        self.out.priv_card_id[idx] = CARD_ID_OFFSET
            + u16::try_from(state.definition.0).expect("Riftbound definition fits bridge ABI");
        self.out.priv_mask[idx] = true;
        let feat = &mut self.out.priv_feat[idx * PRIV_FEAT_DIM..(idx + 1) * PRIV_FEAT_DIM];
        feat[kind] = 1.0;
        feat[6] = pos as f32 / 16.0;
        feat[7] = 1.0;
        feat[8] = f32::from(card.energy.min(12)) / 12.0;
        feat[9] = f32::from(card.power.min(6)) / 6.0;
        feat[10] = f32::from(card.might.min(24)) / 12.0;
        feat[11] = f32::from(u8::from(
            self.resources[usize::from(state.owner.index())]
                .can_afford_card(card, self.in_showdown),
        ));
        if let Some(slot) = battlefield {
            feat[12 + slot] = 1.0;
        }
        feat[15..20].copy_from_slice(
            [
                card.is_unit,
                card.is_spell,
                card.is_gear,
                card.is_reaction,
                card.is_hidden,
            ]
            .map(|flag| f32::from(u8::from(flag)))
            .as_slice(),
        );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tcg_core::{Location, random::Xoshiro256PlusPlus};
    use tcg_riftbound::{
        main_deck::{DeckAction, DeckEvent},
        setup::{DuelEntry, OpeningProgress, PreparedOpening},
    };

    use super::*;
    use crate::{
        riftbound::pack_store::load_pack_and_decks, riftbound::tests::real_pack_and_decks,
    };

    fn setup(seed: u64) -> Option<(&'static LoadedPack, DuelEntry<Xoshiro256PlusPlus>)> {
        let (pack, decks) = real_pack_and_decks()?;
        let (pack, decks) = load_pack_and_decks(&pack, &decks).unwrap();
        let deck = &decks
            .iter()
            .find(|deck| deck.deck_id == "budapest-09")
            .unwrap()
            .spec;
        let mut opening = PreparedOpening::new(&pack.view, [deck, deck])
            .unwrap()
            .start(
                Some(SeatId::new(0).unwrap()),
                Xoshiro256PlusPlus::from_seed(seed),
            )
            .unwrap();
        for _ in 0..2 {
            let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
                panic!("opening must request both mulligans");
            };
            opening.submit_mulligan(actor, request_id, &[]).unwrap();
        }
        Some((pack, opening.into_beginning().unwrap()))
    }

    #[test]
    fn privileged_top_deck_starts_with_the_next_native_draw_for_eight_seeds() {
        for seed in [0, 3, 5, 17, 21, 42, 127, 20261208] {
            let Some((pack, entry)) = setup(seed) else {
                return;
            };
            let mut duel =
                Duel::from_prepared(&pack.view, entry, Arc::clone(&pack.default_rules)).unwrap();
            let viewer = duel.turn().active();
            let other_viewer = SeatId::new(viewer.index() ^ 1).unwrap();
            duel.finish_beginning().unwrap();
            duel.channel(0, 0).unwrap();
            let top_token = |seat, kind| {
                let mut frame = PrivilegedObsFrame::default();
                encode_privileged(&duel, pack, seat, &[None; OPP_BELIEF_SLOTS], &mut frame);
                let index = frame
                    .priv_feat
                    .as_chunks::<PRIV_FEAT_DIM>()
                    .0
                    .iter()
                    .position(|feat| feat[kind] == 1.0 && feat[6] == 0.0)
                    .unwrap();
                frame.priv_card_id[index]
            };
            let own = top_token(viewer, 3);
            assert_eq!(own, top_token(other_viewer, 4));
            let outcome = duel.draw_for_turn().unwrap();
            let definition = outcome
                .events
                .iter()
                .find_map(|event| match event {
                    DeckEvent::Taken {
                        action: DeckAction::Draw,
                        cards,
                    } => cards.first().map(|card| card.definition),
                    _ => None,
                })
                .expect("the native draw consumes the deck's first card");
            assert_eq!(
                own,
                u16::try_from(definition.0).unwrap() + CARD_ID_OFFSET,
                "seed {seed}"
            );
        }
    }

    #[test]
    fn privileged_belief_keeps_an_exclusive_seventeenth_hand_card() {
        let Some((pack, mut entry)) = setup(42) else {
            return;
        };
        let viewer = SeatId::new(0).unwrap();
        let opponent = SeatId::new(1).unwrap();
        let hand = entry.zones.owned(opponent, SeatZone::Hand).unwrap();
        let filler = pack.id_to_def["riftbound:watchful-sentry"];
        let exclusive = pack.id_to_def["riftbound:falling-star"];
        let absent = pack.id_to_def["riftbound:riposte"];
        let hand_ids = entry.world.members(hand).unwrap().to_vec();
        for &id in &hand_ids {
            entry.world.set_definition(id, filler).unwrap();
        }
        for i in hand_ids.len()..=OPP_HAND_LIMIT {
            entry
                .world
                .add_entity(
                    EntityState {
                        definition: if i == OPP_HAND_LIMIT {
                            exclusive
                        } else {
                            filler
                        },
                        owner: opponent,
                        controller: opponent,
                        ..EntityState::default()
                    },
                    Location {
                        zone: hand,
                        slot: i.try_into().unwrap(),
                    },
                )
                .unwrap();
        }
        let duel = Duel::from_prepared(&pack.view, entry, Arc::clone(&pack.default_rules)).unwrap();
        let mut tracker = [None; OPP_BELIEF_SLOTS];
        tracker[0] = Some(exclusive);
        tracker[1] = Some(absent);
        let mut frame = PrivilegedObsFrame::default();
        encode_privileged(&duel, pack, viewer, &tracker, &mut frame);
        assert_eq!(frame.belief_target[..2], [1.0, 0.0]);
        let filler_id = u16::try_from(filler.0).unwrap() + CARD_ID_OFFSET;
        assert_eq!(
            frame.priv_card_id[..OPP_HAND_LIMIT],
            [filler_id; OPP_HAND_LIMIT]
        );
        assert!(frame.priv_feat.as_chunks::<PRIV_FEAT_DIM>().0[OPP_HAND_LIMIT][0] == 0.0);
    }

    #[test]
    fn privileged_concealment_marks_seat_battlefield_and_printed_card_features() {
        let Some((pack, mut entry)) = setup(42) else {
            return;
        };
        let seats = [SeatId::new(0).unwrap(), SeatId::new(1).unwrap()];
        let definitions = [
            pack.id_to_def["riftbound:pyke-returned"],
            pack.id_to_def["riftbound:hidden-blade"],
        ];
        for ((owner, definition), zone) in seats
            .into_iter()
            .zip(definitions)
            .zip(entry.zones.concealed)
        {
            entry
                .world
                .add_entity(
                    EntityState {
                        definition,
                        owner,
                        controller: owner,
                        orientation: FACE_DOWN,
                        ..EntityState::default()
                    },
                    Location { zone, slot: 0 },
                )
                .unwrap();
        }
        let duel = Duel::from_prepared(&pack.view, entry, Arc::clone(&pack.default_rules)).unwrap();
        for viewer in seats {
            let mut frame = PrivilegedObsFrame::default();
            encode_privileged(&duel, pack, viewer, &[None; OPP_BELIEF_SLOTS], &mut frame);
            let rows = frame.priv_feat.as_chunks::<PRIV_FEAT_DIM>().0;
            for (field, definition) in definitions.into_iter().enumerate() {
                let own = seats[field] == viewer;
                let row_idx = rows
                    .iter()
                    .position(|row| row[if own { 1 } else { 2 }] == 1.0 && row[12 + field] == 1.0)
                    .unwrap();
                let row = rows[row_idx];
                assert_eq!(
                    frame.priv_card_id[row_idx],
                    CARD_ID_OFFSET + u16::try_from(definition.0).unwrap()
                );
                assert!(frame.priv_mask[row_idx]);
                let card = pack.quick_meta(definition);
                assert!(card.has_printed_cost && card.energy > 0);
                assert_eq!(
                    row[8..12],
                    [
                        f32::from(card.energy) / 12.0,
                        f32::from(card.power) / 6.0,
                        f32::from(card.might) / 12.0,
                        0.0
                    ],
                );
                assert_eq!(
                    row[12..15],
                    if field == 0 {
                        [1.0, 0.0, 0.0]
                    } else {
                        [0.0, 1.0, 0.0]
                    }
                );
                assert_eq!(
                    row[15..20],
                    if field == 0 {
                        [1.0, 0.0, 0.0, 0.0, 1.0]
                    } else {
                        [0.0, 1.0, 0.0, f32::from(u8::from(card.is_reaction)), 1.0]
                    }
                );
            }
        }
    }
}
