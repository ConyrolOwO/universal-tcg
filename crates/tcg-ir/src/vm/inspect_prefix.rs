use tcg_core::{
    CardDefId, EntityId, EntityRef, Incarnation, SeatId, WorldState, ZoneId,
    random::{RngError, RngSource, shuffle},
};
use tcg_pack::game_pack::{ArchivedBaseStatValue, ArchivedCardDef, PayloadTag};

use crate::{ArchivedCellValue, ArchivedGamePack, ArchivedOperandCell};

use super::{ChoiceAnswer, ChoiceKind, ChoiceRequest, ResumePayload, SelectionVisibility, VmError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixSelection {
    RevealThenAutomatic,
    LookThenOptionalRevealOne,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixRemainder {
    RandomizedBottom,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrintedCardFilter {
    pub card_types: Vec<u32>,
    pub exclude_tokens: bool,
    pub stat_bounds: Vec<PrintedStatBounds>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrintedStatBounds {
    pub stat: u32,
    pub min: Option<i32>,
    pub max: Option<i32>,
    pub missing: Option<i32>,
}

impl PrintedCardFilter {
    /// Match immutable card definitions. Numeric values that are absent or
    /// lack an integer representation use the bound's declared fallback.
    pub fn matches(&self, pack: &ArchivedGamePack, definition: CardDefId) -> Result<bool, VmError> {
        let card = pack
            .cards
            .get(definition.0 as usize)
            .ok_or(VmError::Malformed(
                "inspection definition is outside the archived card table",
            ))?;
        if card
            .card_type_mask
            .iter()
            .map(|word| word.to_native().count_ones())
            .sum::<u32>()
            != 1
            || !self.card_types.iter().any(|&kind| {
                card.card_type_mask
                    .get(kind as usize / 64)
                    .is_some_and(|word| word.to_native() & (1 << (kind % 64)) != 0)
            })
            || (self.exclude_tokens && token_super_type(pack, card)?)
        {
            return Ok(false);
        }
        Ok(self.stat_bounds.iter().all(|bounds| {
            let value = card
                .base_stats
                .iter()
                .find(|entry| entry.stat_id.to_native() == bounds.stat)
                .and_then(|entry| match &entry.value {
                    ArchivedBaseStatValue::Int(value) => Some(i128::from(value.to_native())),
                    ArchivedBaseStatValue::Unsigned(value) => Some(i128::from(value.to_native())),
                    ArchivedBaseStatValue::FloatBits(_) | ArchivedBaseStatValue::Dynamic(_) => None,
                })
                .or_else(|| bounds.missing.map(i128::from));
            value.is_some_and(|value| {
                bounds.min.is_none_or(|min| value >= i128::from(min))
                    && bounds.max.is_none_or(|max| value <= i128::from(max))
            })
        }))
    }
}

fn token_super_type(pack: &ArchivedGamePack, card: &ArchivedCardDef) -> Result<bool, VmError> {
    let root = card
        .payload
        .nodes
        .get(card.payload_root.to_native() as usize)
        .filter(|node| node.tag.to_native() == PayloadTag::Object as u32)
        .ok_or(VmError::Malformed("invalid printed card payload root"))?;
    let fields = payload_operands(
        card,
        root.fields.start.to_native(),
        root.fields.len.to_native(),
    )?;
    let Some(field) = fields.iter().find(|cell| {
        pack.strings
            .get(cell.key.to_native() as usize)
            .is_some_and(|name| name.as_str() == "super_types")
    }) else {
        return Ok(false);
    };
    let ArchivedCellValue::List(span) = &field.value else {
        return Err(VmError::Malformed("invalid printed super type list"));
    };
    for item in payload_operands(card, span.start.to_native(), span.len.to_native())? {
        let ArchivedCellValue::String(index) = &item.value else {
            return Err(VmError::Malformed("invalid printed super type"));
        };
        let name = pack
            .strings
            .get(index.to_native() as usize)
            .ok_or(VmError::Malformed("invalid printed super type string"))?;
        if name.as_str() == "token" {
            return Ok(true);
        }
    }
    Ok(false)
}

fn payload_operands(
    card: &ArchivedCardDef,
    start: u32,
    len: u32,
) -> Result<&[ArchivedOperandCell], VmError> {
    start
        .checked_add(len)
        .and_then(|end| card.payload.operands.get(start as usize..end as usize))
        .ok_or(VmError::Malformed(
            "printed card payload has an invalid range",
        ))
}

const PREFIX_TAG: &[u8; 4] = b"PFX1";
const CARD_BYTES: usize = 6;
const CARDS_OFFSET: usize = 9;

/// A pinned ordered prefix and its eligible positions. For public automatic
/// selection, capture after the public reveal replacements. For private
/// selection, capture before projecting the private look to the viewing seat.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixInspection {
    player: SeatId,
    zone: ZoneId,
    selection: PrefixSelection,
    cards: Vec<EntityRef>,
    eligible: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixResolution {
    pub selected: Option<EntityRef>,
    /// Only the selected object becomes public, before it moves.
    pub reveal_selected: bool,
    /// Original prefix order without the selected entity. Use this order for
    /// unshuffled receipts, and the shuffled copy for physical placement.
    pub remainder: Vec<EntityRef>,
}

impl PrefixResolution {
    pub fn randomized_bottom(
        &self,
        rng: &mut (impl RngSource + ?Sized),
    ) -> Result<Vec<EntityRef>, RngError> {
        let mut bottom = self.remainder.clone();
        shuffle(&mut bottom, rng)?;
        Ok(bottom)
    }
}

impl PrefixInspection {
    pub fn capture(
        world: &WorldState,
        pack: &ArchivedGamePack,
        player: SeatId,
        zone: ZoneId,
        max_count: u16,
        selection: PrefixSelection,
        filter: &PrintedCardFilter,
    ) -> Result<Option<Self>, VmError> {
        if !(1..=4).contains(&max_count)
            || (selection == PrefixSelection::RevealThenAutomatic && max_count != 1)
        {
            return Err(VmError::Malformed("invalid inspection prefix length"));
        }
        let mut cards = Vec::new();
        let mut eligible = 0;
        for (index, &entity) in owned_members(world, player, zone)?
            .iter()
            .take(usize::from(max_count))
            .enumerate()
        {
            let state = world.entity(entity).ok_or_else(|| {
                VmError::HostFailure("ordered inspection object is unavailable".into())
            })?;
            if filter.matches(pack, state.definition)? {
                eligible |= 1 << index;
            }
            cards.push(EntityRef {
                entity,
                incarnation: state.incarnation,
            });
        }
        Ok((!cards.is_empty()).then_some(Self {
            player,
            zone,
            selection,
            cards,
            eligible,
        }))
    }

    pub fn cards(&self) -> &[EntityRef] {
        &self.cards
    }

    pub const fn player(&self) -> SeatId {
        self.player
    }

    pub const fn zone(&self) -> ZoneId {
        self.zone
    }

    pub fn request(&self) -> Option<ChoiceRequest> {
        (self.selection == PrefixSelection::LookThenOptionalRevealOne && self.eligible != 0).then(
            || ChoiceRequest {
                player: self.player,
                kind: ChoiceKind::Entities {
                    candidates: self.eligible_cards().collect(),
                    min: 0,
                    max: 1,
                    visibility: SelectionVisibility::PrivateSearch,
                },
            },
        )
    }

    pub fn payload(&self) -> ResumePayload {
        let mut bytes = [0; 64];
        bytes[..4].copy_from_slice(PREFIX_TAG);
        bytes[4] = self.player.index();
        bytes[5] = self.zone.0;
        bytes[6] = u8::from(self.selection == PrefixSelection::LookThenOptionalRevealOne);
        bytes[7] = self.cards.len() as u8;
        bytes[8] = self.eligible;
        for (&entity, output) in self.cards.iter().zip(
            bytes[CARDS_OFFSET..]
                .as_chunks_mut::<CARD_BYTES>()
                .0
                .iter_mut(),
        ) {
            output[..2].copy_from_slice(&entity.entity.0.to_le_bytes());
            output[2..].copy_from_slice(&entity.incarnation.0.to_le_bytes());
        }
        ResumePayload(bytes)
    }

    pub fn from_payload(payload: ResumePayload) -> Option<Self> {
        let bytes = payload.0;
        let selection = match bytes[6] {
            0 => PrefixSelection::RevealThenAutomatic,
            1 => PrefixSelection::LookThenOptionalRevealOne,
            _ => return None,
        };
        let (count, eligible) = (bytes[7], bytes[8]);
        if &bytes[..4] != PREFIX_TAG
            || !(1..=4).contains(&count)
            || (selection == PrefixSelection::RevealThenAutomatic && count != 1)
            || eligible >> count != 0
        {
            return None;
        }
        let end = CARDS_OFFSET + usize::from(count) * CARD_BYTES;
        if bytes[end..].iter().any(|&byte| byte != 0) {
            return None;
        }
        let mut cards: Vec<EntityRef> = Vec::new();
        for bytes in bytes[CARDS_OFFSET..end].as_chunks::<CARD_BYTES>().0 {
            let card = EntityRef {
                entity: EntityId(u16::from_le_bytes([bytes[0], bytes[1]])),
                incarnation: Incarnation(u32::from_le_bytes([
                    bytes[2], bytes[3], bytes[4], bytes[5],
                ])),
            };
            if cards.iter().any(|other| other.entity == card.entity) {
                return None;
            }
            cards.push(card);
        }
        Some(Self {
            player: SeatId::new(bytes[4])?,
            zone: ZoneId(bytes[5]),
            selection,
            cards,
            eligible,
        })
    }

    /// Verify the full captured prefix and the exact choice before a selected
    /// object's public reveal. Its reveal replacements may then reorder the
    /// zone. Apply the result to the captured entities, not the new prefix.
    pub fn resolve(
        &self,
        world: &WorldState,
        answer: Option<&ChoiceAnswer>,
    ) -> Result<PrefixResolution, VmError> {
        let ordered = owned_members(world, self.player, self.zone)?;
        if !ordered.get(..self.cards.len()).is_some_and(|prefix| {
            prefix.iter().zip(&self.cards).all(|(&entity, &captured)| {
                entity == captured.entity && world.resolve_entity(captured).is_some()
            })
        }) {
            return Err(VmError::InvalidChoice);
        }
        let selected = match (self.selection, answer) {
            (PrefixSelection::RevealThenAutomatic, None) => self.eligible_cards().next(),
            (PrefixSelection::LookThenOptionalRevealOne, None) if self.eligible == 0 => None,
            (PrefixSelection::LookThenOptionalRevealOne, Some(ChoiceAnswer::Entities(items)))
                if self.eligible != 0 =>
            {
                match items.as_slice() {
                    [] => None,
                    [entity] if self.eligible_cards().any(|card| &card == entity) => Some(*entity),
                    _ => return Err(VmError::InvalidChoice),
                }
            }
            _ => return Err(VmError::InvalidChoice),
        };
        Ok(PrefixResolution {
            selected,
            reveal_selected: selected.is_some()
                && self.selection == PrefixSelection::LookThenOptionalRevealOne,
            remainder: self
                .cards
                .iter()
                .copied()
                .filter(|card| Some(*card) != selected)
                .collect(),
        })
    }

    fn eligible_cards(&self) -> impl Iterator<Item = EntityRef> + '_ {
        self.cards
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(index, card)| (self.eligible & (1 << index) != 0).then_some(card))
    }
}

fn owned_members(world: &WorldState, player: SeatId, zone: ZoneId) -> Result<&[EntityId], VmError> {
    world
        .zone(zone)
        .filter(|spec| spec.owner == Some(player))
        .and_then(|_| world.members(zone))
        .ok_or_else(|| {
            VmError::HostFailure("inspection requires a zone owned by the viewing player".into())
        })
}

#[cfg(test)]
mod tests {
    use tcg_core::{EntityState, IncarnationChange, Location, ZoneSpec, random::ScriptedRng};
    use tcg_pack::game_pack::{
        BaseStat, BaseStatValue, CardDef, CellValue, ExprNode, ExprNodePool, GamePack, OperandCell,
        PackIdentity, Span, encode_pack, read_pack,
    };

    use super::*;

    fn definition(mask: u64, energy: Option<u64>, token: bool) -> CardDef {
        CardDef {
            card_id: 0,
            name: 0,
            name_key: 0,
            layout: 0,
            gameplay_sha256: [0; 32],
            payload_schema: 0,
            payload_root: 0,
            payload: ExprNodePool {
                nodes: vec![ExprNode {
                    tag: PayloadTag::Object as u32,
                    fields: Span {
                        start: 0,
                        len: u32::from(token),
                    },
                }],
                operands: if token {
                    vec![
                        OperandCell {
                            key: 1,
                            value: CellValue::List(Span { start: 1, len: 1 }),
                        },
                        OperandCell {
                            key: 0,
                            value: CellValue::String(2),
                        },
                    ]
                } else {
                    Vec::new()
                },
            },
            base_stats: energy
                .into_iter()
                .map(|energy| BaseStat {
                    stat_id: 0,
                    value: BaseStatValue::Unsigned(energy),
                })
                .collect(),
            keyword_mask: Vec::new(),
            card_type_mask: vec![mask],
            play_slot: None,
            slots: Span::default(),
        }
    }

    #[test]
    fn archived_printed_filter_preserves_the_pending_order_and_randomizes_only_the_remainder() {
        let bytes = encode_pack(
            &PackIdentity {
                game_id: "fixture".into(),
                snapshot_id: "prefix".into(),
                ir_abi_version: 1,
                dialect_abi_version: 1,
            },
            &GamePack {
                strings: ["fixture", "super_types", "token"].map(String::from).into(),
                cards: vec![
                    definition(1, None, false),
                    definition(2, Some(4), false),
                    definition(2, Some(3), false),
                    definition(2, Some(7), false),
                    definition(3, Some(7), false),
                    definition(2, Some(7), true),
                ],
                ..GamePack::default()
            },
        )
        .unwrap();
        let pack = read_pack(&bytes).unwrap().body;
        let filter = PrintedCardFilter {
            card_types: vec![1],
            exclude_tokens: true,
            stat_bounds: vec![PrintedStatBounds {
                stat: 0,
                min: Some(4),
                max: None,
                missing: Some(0),
            }],
        };
        assert_eq!(
            (0..6)
                .map(|id| filter.matches(pack, CardDefId(id)).unwrap())
                .collect::<Vec<_>>(),
            [false, true, false, true, false, false],
        );
        let player = SeatId::default();
        let mut world = WorldState::new(2).unwrap();
        let zone = world
            .add_zone(ZoneSpec {
                owner: Some(player),
                ..ZoneSpec::default()
            })
            .unwrap();
        let policy = PrefixSelection::LookThenOptionalRevealOne;
        assert!(
            PrefixInspection::capture(&world, pack, player, zone, 4, policy, &filter)
                .unwrap()
                .is_none()
        );
        let cards = [0, 1, 2, 3, 4].map(|id| {
            let entity = world
                .add_entity(
                    EntityState {
                        definition: CardDefId(id),
                        ..EntityState::default()
                    },
                    Location {
                        zone,
                        slot: id as u16,
                    },
                )
                .unwrap();
            world.bind_entity(entity).unwrap()
        });
        let inspection = PrefixInspection::capture(&world, pack, player, zone, 4, policy, &filter)
            .unwrap()
            .unwrap();
        assert_eq!(inspection.cards(), &cards[..4]);
        assert_eq!(
            inspection.request(),
            Some(ChoiceRequest {
                player,
                kind: ChoiceKind::Entities {
                    candidates: vec![cards[1], cards[3]],
                    min: 0,
                    max: 1,
                    visibility: SelectionVisibility::PrivateSearch,
                },
            })
        );
        let inspection = PrefixInspection::from_payload(inspection.payload()).unwrap();
        assert!(
            inspection
                .resolve(&world, Some(&ChoiceAnswer::Entities(vec![cards[0]])))
                .is_err()
        );
        let accepted = ChoiceAnswer::Entities(vec![cards[1]]);
        let result = inspection.resolve(&world, Some(&accepted)).unwrap();
        assert_eq!(result.selected, Some(cards[1]));
        assert!(result.reveal_selected);
        assert_eq!(result.remainder, [cards[0], cards[2], cards[3]]);
        let mut rng = ScriptedRng::new(&[1, 1]);
        assert_eq!(
            result.randomized_bottom(&mut rng).unwrap(),
            [cards[2], cards[3], cards[0]]
        );
        assert_eq!(rng.cursor(), 2);
        assert_eq!(result.remainder, [cards[0], cards[2], cards[3]]);
        let declined = ChoiceAnswer::Entities(Vec::new());
        assert_eq!(
            inspection
                .resolve(&world, Some(&declined))
                .unwrap()
                .remainder,
            cards[..4]
        );

        let automatic = PrefixSelection::RevealThenAutomatic;
        let inspection_before_reveal =
            PrefixInspection::capture(&world, pack, player, zone, 1, automatic, &filter)
                .unwrap()
                .unwrap();
        assert!(inspection_before_reveal.request().is_none());
        assert_eq!(
            inspection_before_reveal
                .resolve(&world, None)
                .unwrap()
                .randomized_bottom(&mut ScriptedRng::new(&[]))
                .unwrap(),
            [cards[0]],
        );
        world
            .move_entity(
                cards[0].entity,
                Location { zone, slot: 4 },
                IncarnationChange::Preserve,
            )
            .unwrap();
        assert!(matches!(
            inspection.resolve(&world, Some(&accepted)),
            Err(VmError::InvalidChoice)
        ));
        assert!(matches!(
            inspection.resolve(&world, Some(&declined)),
            Err(VmError::InvalidChoice)
        ));
        let public_after_reveal =
            PrefixInspection::capture(&world, pack, player, zone, 1, automatic, &filter)
                .unwrap()
                .unwrap()
                .resolve(&world, None)
                .unwrap();
        assert_eq!(public_after_reveal.selected, Some(cards[1]));
        assert!(!public_after_reveal.reveal_selected);
        // A reveal replacement after private acceptance can reorder the zone.
        assert_eq!(result.selected, Some(cards[1]));
        assert_eq!(result.remainder, [cards[0], cards[2], cards[3]]);
    }
}
