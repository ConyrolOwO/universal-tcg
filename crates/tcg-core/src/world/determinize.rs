//! 从席位已知事实和外部信念分布采样独立分叉。

use std::fmt;

use crate::{
    EntityRef,
    observation::entity_visible_to,
    random::{RngError, RngSource, shuffle},
};

use super::{CardDefId, KeywordBitset, Location, SeatId, WorldState, ZoneId, ZoneSpec};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HiddenCard {
    pub definition: CardDefId,
    pub keywords: KeywordBitset,
    pub owner: SeatId,
    pub controller: SeatId,
    pub orientation: u8,
}

impl Default for HiddenCard {
    fn default() -> Self {
        Self {
            definition: CardDefId(0),
            keywords: KeywordBitset::default(),
            owner: SeatId::default(),
            controller: SeatId::default(),
            orientation: 0,
        }
    }
}

/// 采样器可见的事实。`known` 已按牌定义排序，不携带隐区顺序和对象下标。
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HiddenZone<'a> {
    pub observer: SeatId,
    pub zone: ZoneId,
    pub kind: u8,
    pub owner: Option<SeatId>,
    pub known: &'a [CardDefId],
    pub unknown_count: u16,
}

#[derive(Debug, Eq, PartialEq)]
pub enum SamplingError<E> {
    InvalidObserver(SeatId),
    Random(RngError),
    Sampler(E),
    WrongCount {
        zone: ZoneId,
        expected: usize,
        actual: usize,
    },
    UnknownDefinition(CardDefId),
    UnknownSeat(SeatId),
    ViolatesKnownConstraints,
}

impl<E: fmt::Display> fmt::Display for SamplingError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidObserver(seat) => write!(f, "unknown observer {}", seat.index()),
            Self::Random(error) => error.fmt(f),
            Self::Sampler(error) => error.fmt(f),
            Self::WrongCount {
                zone,
                expected,
                actual,
            } => write!(
                f,
                "sampler produced {actual} entries for zone {} with {expected} hidden positions",
                zone.0
            ),
            Self::UnknownDefinition(id) => write!(
                f,
                "sampled card definition {} is absent from the pack",
                id.0
            ),
            Self::UnknownSeat(seat) => write!(f, "sample uses unknown seat {}", seat.index()),
            Self::ViolatesKnownConstraints => {
                f.write_str("sample violates known world or deck constraints")
            }
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for SamplingError<E> {}

/// Normalize nonnegative Belief probabilities and blend them with uniform mass.
pub fn mix_belief_with_floor(belief_probs: &[f32], uniform_floor: f32) -> Vec<f32> {
    if belief_probs.is_empty() {
        return Vec::new();
    }
    let uniform = 1.0 / belief_probs.len() as f32;
    let floor = if uniform_floor.is_finite() {
        uniform_floor.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let mut weights: Vec<_> = belief_probs
        .iter()
        .map(|&probability| {
            if probability.is_finite() {
                probability.clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
        .collect();
    let total: f32 = weights.iter().sum();
    if total > 0.0 {
        for weight in &mut weights {
            *weight = (1.0 - floor) * (*weight / total) + floor * uniform;
        }
    } else {
        weights.fill(uniform);
    }
    weights
}

/// 采样器只接收观察者已经知道的牌和各区公开容量。宿主用最后一个回调验证完整的公开约束。
pub fn determinize<E>(
    world: &WorldState,
    actor: SeatId,
    card_definitions: u32,
    rng: &mut impl RngSource,
    visibility: impl FnMut(SeatId, EntityRef, Location, ZoneSpec) -> Option<bool>,
    mut sample: impl FnMut(HiddenZone<'_>, &mut dyn RngSource) -> Result<Vec<HiddenCard>, E>,
    validate: impl FnOnce(&WorldState) -> bool,
) -> Result<WorldState, SamplingError<E>> {
    fill_hidden(
        world,
        actor,
        card_definitions,
        Some(rng),
        visibility,
        |zone, rng| sample(zone, rng.expect("sampling path always supplies its RNG")),
        validate,
    )
}

/// Fill unknown positions in slot order, without any random draws or rearrangement
/// of the supplied cards. Visible objects keep their identities and positions.
pub fn assign_hidden<E>(
    world: &WorldState,
    actor: SeatId,
    card_definitions: u32,
    visibility: impl FnMut(SeatId, EntityRef, Location, ZoneSpec) -> Option<bool>,
    mut assignment: impl FnMut(HiddenZone<'_>) -> Result<Vec<HiddenCard>, E>,
    validate: impl FnOnce(&WorldState) -> bool,
) -> Result<WorldState, SamplingError<E>> {
    fill_hidden(
        world,
        actor,
        card_definitions,
        None,
        visibility,
        |zone, _| assignment(zone),
        validate,
    )
}

fn fill_hidden<E>(
    world: &WorldState,
    actor: SeatId,
    card_definitions: u32,
    mut rng: Option<&mut dyn RngSource>,
    mut visibility: impl FnMut(SeatId, EntityRef, Location, ZoneSpec) -> Option<bool>,
    mut sample: impl FnMut(HiddenZone<'_>, Option<&mut dyn RngSource>) -> Result<Vec<HiddenCard>, E>,
    validate: impl FnOnce(&WorldState) -> bool,
) -> Result<WorldState, SamplingError<E>> {
    if actor.index() >= world.seat_count() {
        return Err(SamplingError::InvalidObserver(actor));
    }
    let mut fork = world.clone();
    let mut changed = false;
    for zone in (0..world.zone_count()).map(ZoneId) {
        let spec = world.zone(zone).expect("live zone");
        let mut known = Vec::new();
        let mut unknown = Vec::new();
        let mut positions = Vec::new();
        for (slot, &id) in world.members(zone).expect("live zone").iter().enumerate() {
            let entity = world.bind_entity(id).expect("zone member is alive");
            if entity_visible_to(world, actor, entity, &mut visibility) {
                known.push(world.entity(id).expect("live entity").definition);
            } else {
                unknown.push(id);
                positions.push(slot as u16);
            }
        }
        if unknown.is_empty() {
            continue;
        }
        known.sort_unstable();
        let frame = HiddenZone {
            observer: actor,
            zone,
            kind: spec.kind,
            owner: spec.owner,
            known: &known,
            unknown_count: unknown.len() as u16,
        };
        let mut cards = match &mut rng {
            Some(source) => sample(frame, Some(&mut **source)),
            None => sample(frame, None),
        }
        .map_err(SamplingError::Sampler)?;
        if cards.len() != unknown.len() {
            return Err(SamplingError::WrongCount {
                zone,
                expected: unknown.len(),
                actual: cards.len(),
            });
        }
        if let Some(outside) = cards
            .iter()
            .find(|card| card.definition.0 >= card_definitions)
        {
            return Err(SamplingError::UnknownDefinition(outside.definition));
        }
        for card in &cards {
            for seat in [card.owner, card.controller] {
                if seat.index() >= world.seat_count() {
                    return Err(SamplingError::UnknownSeat(seat));
                }
            }
        }
        if let Some(source) = &mut rng {
            shuffle(&mut cards, *source).map_err(SamplingError::Random)?;
        }
        let storage = fork.storage_mut();
        // Do not carry the real ordering of unobserved entities into the fork.
        // A known position keeps its original reference and slot.
        unknown.sort_unstable();
        storage.permute_slots(zone, positions.into_iter().zip(unknown.iter().copied()));
        for (id, card) in unknown.into_iter().zip(cards) {
            let slot = &mut storage.entities[usize::from(id.0)];
            slot.definition = card.definition;
            slot.keywords = card.keywords;
            slot.owner = card.owner;
            slot.controller = card.controller;
            slot.orientation = card.orientation;
        }
        changed = true;
    }
    if changed {
        fork.changed();
    }
    if !validate(&fork) {
        return Err(SamplingError::ViolatesKnownConstraints);
    }
    Ok(fork)
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;

    use crate::{EntityState, SeatMask, random::Xoshiro256PlusPlus};

    use super::*;

    fn scene(first: u32, second: u32) -> (WorldState, ZoneId, EntityRef) {
        let mut world = WorldState::new(2).unwrap();
        let zone = world
            .add_zone(ZoneSpec {
                visible_to: SeatMask::one(SeatId::new(1).unwrap()),
                ..ZoneSpec::default()
            })
            .unwrap();
        let [known, ..] = [9, first, second].map(|definition| {
            let index = world.members(zone).unwrap().len() as u16;
            let id = world
                .add_entity(
                    EntityState {
                        definition: CardDefId(definition),
                        orientation: definition as u8,
                        owner: SeatId::new((definition % 2) as u8).unwrap(),
                        controller: SeatId::new((definition % 2) as u8).unwrap(),
                        ..EntityState::default()
                    },
                    Location { zone, slot: index },
                )
                .unwrap();
            world.bind_entity(id).unwrap()
        });
        (world, zone, known)
    }

    #[test]
    fn different_hidden_truth_yields_the_same_sample_from_the_same_public_facts() {
        let (one, deck, known) = scene(31, 32);
        let (other, _, _) = scene(44, 43);
        let observe = |_, entity, _, _| (entity == known).then_some(true);
        let run = |world| {
            determinize(
                world,
                SeatId::default(),
                50,
                &mut Xoshiro256PlusPlus::from_seed(8),
                observe,
                |view, _| {
                    assert_eq!(view.known, &[CardDefId(9)]);
                    assert_eq!(view.unknown_count, 2);
                    Ok::<_, Infallible>(
                        [11, 12]
                            .into_iter()
                            .map(|definition| HiddenCard {
                                definition: CardDefId(definition),
                                ..HiddenCard::default()
                            })
                            .collect(),
                    )
                },
                |sample| sample.resolve_entity(known).unwrap().definition == CardDefId(9),
            )
            .unwrap()
        };
        let sample = run(&one);
        let sample2 = run(&other);
        let values = |world: &WorldState| {
            world
                .members(deck)
                .unwrap()
                .iter()
                .map(|&id| world.entity(id).unwrap().definition)
                .collect::<Vec<_>>()
        };
        assert_eq!(values(&sample), values(&sample2));
        assert!(sample.entities().eq(sample2.entities()));
        assert_eq!(values(&one), [CardDefId(9), CardDefId(31), CardDefId(32)]);
        assert_eq!(values(&other), [CardDefId(9), CardDefId(44), CardDefId(43)]);
    }

    #[test]
    fn rejects_impossible_samples_without_mutating_the_source() {
        let (source, zone, _) = scene(1, 2);
        let result = determinize(
            &source,
            SeatId::default(),
            10,
            &mut Xoshiro256PlusPlus::from_seed(1),
            |_, _, _, _| None,
            |_, _| Ok::<_, Infallible>(vec![]),
            |_| true,
        );
        assert!(matches!(
            result,
            Err(SamplingError::WrongCount {
                expected: 3,
                actual: 0,
                ..
            })
        ));
        assert_eq!(source.members(zone).unwrap().len(), 3);
        let result = determinize(
            &source,
            SeatId::default(),
            10,
            &mut Xoshiro256PlusPlus::from_seed(1),
            |_, _, _, _| None,
            |_, _| {
                Ok::<_, Infallible>(vec![
                    HiddenCard {
                        definition: CardDefId(40),
                        ..HiddenCard::default()
                    };
                    3
                ])
            },
            |_| true,
        );
        assert!(matches!(
            result,
            Err(SamplingError::UnknownDefinition(CardDefId(40)))
        ));
    }
}
