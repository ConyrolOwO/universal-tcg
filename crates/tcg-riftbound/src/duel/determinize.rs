//! Construct independent Riftbound worlds from public lists and seat visibility.

use std::collections::BTreeMap;

use tcg_core::{
    HiddenCard, KeywordBitset, SamplingError, determinize, mix_belief_with_floor,
    observation::{ActionSpec, ObservationError, ObservationView, entity_visible_to},
    random::{RngError, Xoshiro256PlusPlus},
};

use super::*;
use crate::{has_type, hidden::FACE_DOWN};

/// Physical card counts published before the match, in each deck partition.
#[derive(Clone, Copy)]
pub struct DeterminizationDeck<'a> {
    pub main: &'a BTreeMap<CardDefId, u16>,
    pub runes: &'a BTreeMap<CardDefId, u16>,
    pub battlefields: &'a BTreeMap<CardDefId, u16>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DeterminizationError {
    InactiveSeat,
    InvalidDeck {
        seat: SeatId,
        partition: &'static str,
    },
    UnsupportedHiddenZone(ZoneId),
    UnexpectedVisibleCopies {
        seat: SeatId,
        definition: CardDefId,
    },
    PartitionSize {
        seat: SeatId,
        partition: &'static str,
        available: usize,
        slots: usize,
    },
    NoLegalConcealedCard,
    Random(RngError),
    Observation(ObservationError),
}

impl fmt::Display for DeterminizationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InactiveSeat => f.write_str("determinization requires the current ballot's seat"),
            Self::InvalidDeck { seat, partition } => {
                write!(
                    f,
                    "invalid public {partition} list for seat {}",
                    seat.index()
                )
            }
            Self::UnsupportedHiddenZone(zone) => {
                write!(f, "unrecognized private Riftbound zone {}", zone.0)
            }
            Self::UnexpectedVisibleCopies { seat, definition } => write!(
                f,
                "public list for seat {} has too few copies of visible card {}",
                seat.index(),
                definition.0
            ),
            Self::PartitionSize {
                seat,
                partition,
                available,
                slots,
            } => write!(
                f,
                "seat {} public {partition} list leaves {available} cards for {slots} hidden slots",
                seat.index()
            ),
            Self::NoLegalConcealedCard => f.write_str(
                "public main list cannot supply a card with Hidden for each facedown slot",
            ),
            Self::Random(error) => error.fmt(f),
            Self::Observation(error) => error.fmt(f),
        }
    }
}

impl Error for DeterminizationError {}

type SampleResult<T> = std::result::Result<T, SamplingError<DeterminizationError>>;

#[derive(Clone, Copy, Eq, PartialEq)]
enum Partition {
    Main,
    Runes,
    Battlefields,
}

impl Partition {
    const ALL: [Self; 3] = [Self::Main, Self::Runes, Self::Battlefields];

    fn name(self) -> &'static str {
        match self {
            Self::Main => "main",
            Self::Runes => "rune",
            Self::Battlefields => "battlefield",
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum HiddenPlacement {
    Deck,
    Hand,
    Concealed,
    RuneDeck,
    Reserve,
}

impl HiddenPlacement {
    fn partition(self) -> Partition {
        match self {
            Self::Deck | Self::Hand | Self::Concealed => Partition::Main,
            Self::RuneDeck => Partition::Runes,
            Self::Reserve => Partition::Battlefields,
        }
    }
}

struct OpenZone {
    zone: ZoneId,
    seat: SeatId,
    placement: HiddenPlacement,
    slots: usize,
}

impl<'p> Duel<'p, Xoshiro256PlusPlus> {
    /// Sample a new world using the same visibility policy as ordinary observations.
    pub fn determinize_for_seat(
        &self,
        viewer: SeatId,
        decks: [DeterminizationDeck<'_>; 2],
        belief_weights: &BTreeMap<CardDefId, f32>,
        uniform_floor: f32,
        world_seed: u64,
    ) -> SampleResult<Self> {
        let world = self.world();
        let viewer_index = usize::from(viewer.index());
        let Some(observer) = self.entry.observers.get(viewer_index) else {
            return Err(SamplingError::InvalidObserver(viewer));
        };
        let other_index = 1 - viewer_index;
        let other = self.entry.observers[other_index].observe_view();
        if other.choice_schema.is_some() {
            return Err(SamplingError::Sampler(DeterminizationError::InactiveSeat));
        }
        if !observer.is_current(world) {
            return Err(SamplingError::Sampler(DeterminizationError::Observation(
                ObservationError::StaleCache,
            )));
        }
        let observed = observer.observe_view();
        let actions = ballot_actions(world, observer, observed)?;
        let ballot = observed.choice_schema.map(|schema| ProjectionBallot {
            active: viewer,
            schema,
            actions: &actions,
        });

        let runes = pack_symbol(self.pack, "card_type", "rune");
        let battlefields = pack_symbol(self.pack, "card_type", "battlefield");
        let card_partition = |definition: CardDefId| {
            let printed = self.pack.cards.get(definition.0 as usize)?;
            if runes.is_some_and(|kind| has_type(printed, kind)) {
                Some(Partition::Runes)
            } else if battlefields.is_some_and(|kind| has_type(printed, kind)) {
                Some(Partition::Battlefields)
            } else {
                Some(Partition::Main)
            }
        };
        let mut remaining: [[BTreeMap<CardDefId, u16>; 3]; 2] = decks.map(|deck| {
            [
                deck.main.clone(),
                deck.runes.clone(),
                deck.battlefields.clone(),
            ]
        });
        for (seat, partitions) in remaining.iter().enumerate() {
            for (partition, counts) in Partition::ALL.into_iter().zip(partitions) {
                if counts
                    .keys()
                    .any(|&definition| card_partition(definition) != Some(partition))
                    || (partition == Partition::Runes
                        && counts.values().map(|&count| u32::from(count)).sum::<u32>() != 12)
                {
                    let seat = self.entry.observers[seat].observe_view().viewer;
                    return Err(SamplingError::Sampler(DeterminizationError::InvalidDeck {
                        seat,
                        partition: partition.name(),
                    }));
                }
            }
        }

        let visibility =
            |seat, object, location, zone| self.private_visibility(seat, object, location, zone);
        let mut open_zones = Vec::new();
        let mut visible = Vec::new();
        for zone in (0..world.zone_count()).map(ZoneId) {
            let mut hidden = 0;
            for &id in world.members(zone).into_iter().flatten() {
                let object = world
                    .bind_entity(id)
                    .ok_or(SamplingError::ViolatesKnownConstraints)?;
                if !entity_visible_to(world, viewer, object, visibility) {
                    hidden += 1;
                    continue;
                }
                visible.push(object);
                let state = world
                    .resolve_entity(object)
                    .ok_or(SamplingError::ViolatesKnownConstraints)?;
                if self.facts.is_copied_token(object) {
                    continue;
                }
                let partition = card_partition(state.definition)
                    .ok_or(SamplingError::ViolatesKnownConstraints)?;
                if let Some(count) = remaining[usize::from(state.owner.index())][partition as usize]
                    .get_mut(&state.definition)
                {
                    *count = count.checked_sub(1).ok_or(SamplingError::Sampler(
                        DeterminizationError::UnexpectedVisibleCopies {
                            seat: state.owner,
                            definition: state.definition,
                        },
                    ))?;
                }
            }
            if hidden > 0 {
                let (seat, placement) =
                    hidden_placement(self.zones(), world, zone, viewer, other.viewer).ok_or(
                        SamplingError::Sampler(DeterminizationError::UnsupportedHiddenZone(zone)),
                    )?;
                open_zones.push(OpenZone {
                    zone,
                    seat,
                    placement,
                    slots: hidden,
                });
            }
        }

        // Sampling and game-play randomness are separately seeded, including after a retry.
        let mut rng = Xoshiro256PlusPlus::from_seed(world_seed ^ 0x9e37_79b9_7f4a_7c15);
        let mut assignments: BTreeMap<ZoneId, Vec<HiddenCard>> = BTreeMap::new();
        let hidden_keyword = pack_symbol(self.pack, "keyword", "Hidden")
            .and_then(|keyword| u8::try_from(keyword).ok());
        for (index, partitions) in remaining.into_iter().enumerate() {
            let seat = self.entry.observers[index].observe_view().viewer;
            for (partition, counts) in Partition::ALL.into_iter().zip(partitions) {
                let mut pool = Vec::new();
                for (definition, count) in counts {
                    let card = &self.pack.cards[definition.0 as usize];
                    let keywords = KeywordBitset::from_words(std::array::from_fn(|index| {
                        card.keyword_mask
                            .get(index)
                            .map_or(0, |word| word.to_native())
                    }));
                    pool.extend(std::iter::repeat_n(
                        HiddenCard {
                            definition,
                            keywords,
                            owner: seat,
                            controller: seat,
                            orientation: READY,
                        },
                        usize::from(count),
                    ));
                }
                assign_slots(
                    &mut assignments,
                    pool,
                    open_zones.iter().filter(|zone| {
                        zone.seat == seat && zone.placement.partition() == partition
                    }),
                    DrawConfig {
                        seat,
                        partition,
                        belief_weights,
                        uniform_floor,
                        hidden_keyword,
                    },
                    &mut rng,
                )?;
            }
        }

        let sampled = determinize(
            world,
            viewer,
            self.pack.cards.len() as u32,
            &mut rng,
            visibility,
            |zone, _| Ok(assignments.remove(&zone.zone).unwrap_or_default()),
            |sample| {
                visible.iter().all(|&object| {
                    sample.resolve_entity(object) == world.resolve_entity(object)
                        && sample.locate(object.entity) == world.locate(object.entity)
                })
            },
        )?;

        let mut fork = self.clone();
        fork.entry.rng = Xoshiro256PlusPlus::from_seed(world_seed);
        fork.entry.world = sampled;
        // The search starts at this public decision. Opening receipts, old draws
        // and private opponent aliases are not inputs to simulation rules.
        fork.entry.events[other_index].clear();
        fork.deck_actions.clear();
        fork.predict.retain_visible_history(viewer);
        fork.information_events
            .retain(|event| event.visible_to(viewer));
        fork.entry.observers[other_index] = ObservationCache::new(other.viewer);
        fork.rebuild_observers(ballot)
            .map_err(|_| SamplingError::ViolatesKnownConstraints)?;
        if fork.entry.observers[viewer_index].observe_view() != observed {
            return Err(SamplingError::ViolatesKnownConstraints);
        }
        Ok(fork)
    }
}

fn ballot_actions(
    world: &WorldState,
    observer: &ObservationCache,
    observed: ObservationView<'_>,
) -> SampleResult<Vec<ActionSpec>> {
    let resolve = |handle| match handle {
        Some(handle) => observer
            .resolve_handle(world, handle)
            .map(Some)
            .ok_or(SamplingError::ViolatesKnownConstraints),
        None => Ok(None),
    };
    observed
        .candidates
        .into_iter()
        .flatten()
        .map(|action| {
            Ok(ActionSpec {
                kind: action.kind,
                subject: resolve(action.subject)?,
                target: resolve(action.target)?,
                aux: action.aux,
                flags: action.flags,
                cost_ref: action.cost_ref,
            })
        })
        .collect()
}

fn hidden_placement(
    zones: Zones,
    world: &WorldState,
    zone: ZoneId,
    viewer: SeatId,
    other: SeatId,
) -> Option<(SeatId, HiddenPlacement)> {
    if zones.is_concealed(world, zone) {
        // The observer sees their own facedown cards. Its unknown slots therefore
        // belong to the opponent. HiddenCards stores references and reads faces
        // from WorldState, so no definition is copied from its placement record.
        return Some((other, HiddenPlacement::Concealed));
    }
    let seat = world.zone(zone)?.owner?;
    [
        (SeatZone::Deck, HiddenPlacement::Deck),
        (SeatZone::RuneDeck, HiddenPlacement::RuneDeck),
        (SeatZone::BattlefieldReserve, HiddenPlacement::Reserve),
        (SeatZone::Hand, HiddenPlacement::Hand),
    ]
    .into_iter()
    .find_map(|(role, placement)| {
        (zones.owned(seat, role) == Some(zone) && (seat != viewer || role != SeatZone::Hand))
            .then_some((seat, placement))
    })
}

struct DrawConfig<'a> {
    seat: SeatId,
    partition: Partition,
    belief_weights: &'a BTreeMap<CardDefId, f32>,
    uniform_floor: f32,
    hidden_keyword: Option<u8>,
}

fn assign_slots<'a>(
    assignments: &mut BTreeMap<ZoneId, Vec<HiddenCard>>,
    mut pool: Vec<HiddenCard>,
    zones: impl Iterator<Item = &'a OpenZone>,
    config: DrawConfig<'_>,
    rng: &mut impl RngSource,
) -> SampleResult<()> {
    let mut zones: Vec<_> = zones.collect();
    let slots = zones.iter().map(|zone| zone.slots).sum();
    if pool.len() != slots {
        return Err(SamplingError::Sampler(
            DeterminizationError::PartitionSize {
                seat: config.seat,
                partition: config.partition.name(),
                available: pool.len(),
                slots,
            },
        ));
    }
    // Fill constrained facedown slots first, then weighted hand slots. The core
    // sampler independently shuffles cards within each region's unknown slots.
    zones.sort_by_key(|zone| match zone.placement {
        HiddenPlacement::Concealed => 0,
        HiddenPlacement::Hand => 1,
        _ => 2,
    });
    for zone in zones {
        let mut cards = Vec::with_capacity(zone.slots);
        for _ in 0..zone.slots {
            let chosen = match zone.placement {
                HiddenPlacement::Concealed => {
                    let index = sample_one(&pool, &config, rng, |card| {
                        config
                            .hidden_keyword
                            .is_some_and(|bit| card.keywords.contains(bit))
                    })?
                    .ok_or(SamplingError::Sampler(
                        DeterminizationError::NoLegalConcealedCard,
                    ))?;
                    let mut card = pool.swap_remove(index);
                    card.orientation = FACE_DOWN;
                    card
                }
                HiddenPlacement::Hand => {
                    let index = sample_one(&pool, &config, rng, |_| true)?
                        .ok_or(SamplingError::ViolatesKnownConstraints)?;
                    pool.swap_remove(index)
                }
                _ => pool.pop().ok_or(SamplingError::ViolatesKnownConstraints)?,
            };
            cards.push(chosen);
        }
        assignments.insert(zone.zone, cards);
    }
    Ok(())
}

fn sample_one(
    pool: &[HiddenCard],
    config: &DrawConfig<'_>,
    rng: &mut impl RngSource,
    eligible: impl Fn(&HiddenCard) -> bool,
) -> SampleResult<Option<usize>> {
    let candidates: Vec<_> = pool
        .iter()
        .enumerate()
        .filter(|(_, card)| eligible(card))
        .map(|(index, card)| {
            (
                index,
                config
                    .belief_weights
                    .get(&card.definition)
                    .copied()
                    .unwrap_or(0.0),
            )
        })
        .collect();
    if candidates.is_empty() {
        return Ok(None);
    }
    let beliefs: Vec<_> = candidates.iter().map(|&(_, belief)| belief).collect();
    let weights = mix_belief_with_floor(&beliefs, config.uniform_floor);
    let word = rng.next_u64().map_err(SamplingError::Random)?;
    let mut threshold = (word >> 11) as f64 / (1_u64 << 53) as f64;
    for (&(index, _), weight) in candidates.iter().zip(weights) {
        threshold -= f64::from(weight);
        if threshold < 0.0 {
            return Ok(Some(index));
        }
    }
    Ok(candidates.last().map(|&(index, _)| index))
}
