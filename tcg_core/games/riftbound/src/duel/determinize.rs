//! Construct independent Riftbound worlds from public lists and seat visibility.

use std::collections::BTreeMap;

use tcg_core::{
    HiddenCard, KeywordBitset, SamplingError, determinize, mix_belief_with_floor,
    observation::{ActionSpec, ObservationError, ObservationView, entity_visible_to},
    random::{RngError, Xoshiro256PlusPlus, uniform_below},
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HiddenPlacement {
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

/// Ordered decks carry the viewer's already-known slots. Other zones report
/// only unobserved copies, never positions of private hand cards.
pub struct OpenZone {
    pub zone: ZoneId,
    pub seat: SeatId,
    pub placement: HiddenPlacement,
    pub slots: usize,
    pub fixed: BTreeMap<usize, CardDefId>,
}

/// Public residual copies by owner and partition, without physical identifiers.
pub struct AssignmentLayout {
    pub zones: Vec<OpenZone>,
    remaining: [[BTreeMap<CardDefId, u16>; 3]; 2],
}

impl AssignmentLayout {
    pub fn inventory(
        &self,
        seat: SeatId,
        placement: HiddenPlacement,
    ) -> Option<&BTreeMap<CardDefId, u16>> {
        Some(&self.remaining.get(usize::from(seat.index()))?[placement.partition() as usize])
    }
}

pub type HiddenAssignment = BTreeMap<ZoneId, Vec<CardDefId>>;

impl<'p> Duel<'p, Xoshiro256PlusPlus> {
    /// Derive all inventories from the supplied lists and visible objects only.
    pub fn assignment_layout(
        &self,
        viewer: SeatId,
        decks: [DeterminizationDeck<'_>; 2],
    ) -> SampleResult<AssignmentLayout> {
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

        let runes = self.rules.symbols.card_type_rune;
        let battlefields = self.rules.symbols.card_type_battlefield;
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

        for zone in (0..world.zone_count()).map(ZoneId) {
            let mut hidden = 0;
            let ordered = [viewer, other.viewer].into_iter().any(|actor| {
                [SeatZone::Deck, SeatZone::RuneDeck]
                    .into_iter()
                    .any(|role| self.zones().owned(actor, role) == Some(zone))
            });
            let mut fixed = BTreeMap::new();
            for (slot, &id) in world.members(zone).into_iter().flatten().enumerate() {
                let object = world
                    .bind_entity(id)
                    .ok_or(SamplingError::ViolatesKnownConstraints)?;
                if !entity_visible_to(world, viewer, object, visibility) {
                    hidden += 1;
                    continue;
                }

                let state = world
                    .resolve_entity(object)
                    .ok_or(SamplingError::ViolatesKnownConstraints)?;
                if ordered {
                    fixed.insert(slot, state.definition);
                }
                if self.facts.is_copied_token(object) {
                    continue;
                }
                let partition = card_partition(state.definition)
                    .ok_or(SamplingError::ViolatesKnownConstraints)?;
                let registered = partition == Partition::Main && self.registered_main.is_some();
                if registered
                    && self
                        .registered_main
                        .as_ref()
                        .is_some_and(|ids| !ids.contains(world, state.owner, object))
                {
                    // A generated on-board object can have the same definition
                    // as a registered card without consuming one of its copies.
                    continue;
                }
                if let Some(count) = remaining[usize::from(state.owner.index())][partition as usize]
                    .get_mut(&state.definition)
                {
                    *count = count.checked_sub(1).ok_or(SamplingError::Sampler(
                        DeterminizationError::UnexpectedVisibleCopies {
                            seat: state.owner,
                            definition: state.definition,
                        },
                    ))?;
                } else if registered {
                    return Err(SamplingError::ViolatesKnownConstraints);
                }
            }
            if hidden > 0 || !fixed.is_empty() {
                let (seat, placement) =
                    hidden_placement(self.zones(), world, zone, viewer, other.viewer).ok_or(
                        SamplingError::Sampler(DeterminizationError::UnsupportedHiddenZone(zone)),
                    )?;
                open_zones.push(OpenZone {
                    zone,
                    seat,
                    placement,
                    slots: hidden,
                    fixed,
                });
            }
        }

        for (i, partitions) in remaining.iter().enumerate() {
            let seat = self.entry.observers[i].observe_view().viewer;
            for (partition, counts) in Partition::ALL.into_iter().zip(partitions) {
                let slots = open_zones
                    .iter()
                    .filter(|z| z.seat == seat && z.placement.partition() == partition)
                    .map(|z| z.slots)
                    .sum();
                let available = counts.values().map(|&n| usize::from(n)).sum();
                if slots != available {
                    return Err(SamplingError::Sampler(
                        DeterminizationError::PartitionSize {
                            seat,
                            partition: partition.name(),
                            available,
                            slots,
                        },
                    ));
                }
            }
        }
        Ok(AssignmentLayout {
            zones: open_zones,
            remaining,
        })
    }

    /// Apply an exact seat-scoped assignment. The seed controls future gameplay
    /// only. Every card in every unknown zone must be explicitly accounted for.
    pub fn determinize_with_assignment(
        &self,
        viewer: SeatId,
        decks: [DeterminizationDeck<'_>; 2],
        assignment: &HiddenAssignment,
        world_seed: u64,
    ) -> SampleResult<Self> {
        let AssignmentLayout {
            zones,
            mut remaining,
        } = self.assignment_layout(viewer, decks)?;
        if zones.len() != assignment.len() {
            return Err(SamplingError::ViolatesKnownConstraints);
        }
        let hidden = self
            .rules
            .symbols
            .kw_hidden
            .and_then(|k| u8::try_from(k).ok());
        let mut cards = BTreeMap::new();
        for zone in zones {
            let supplied = assignment
                .get(&zone.zone)
                .ok_or(SamplingError::ViolatesKnownConstraints)?;
            let expected = zone.slots + zone.fixed.len();
            if supplied.len() != expected {
                return Err(SamplingError::WrongCount {
                    zone: zone.zone,
                    expected,
                    actual: supplied.len(),
                });
            }
            let inventory =
                &mut remaining[usize::from(zone.seat.index())][zone.placement.partition() as usize];
            let mut values = Vec::with_capacity(zone.slots);
            for (slot, &definition) in supplied.iter().enumerate() {
                if let Some(&fixed) = zone.fixed.get(&slot) {
                    if definition != fixed {
                        return Err(SamplingError::ViolatesKnownConstraints);
                    }
                    continue;
                }
                let count = inventory
                    .get_mut(&definition)
                    .ok_or(SamplingError::ViolatesKnownConstraints)?;
                *count = count
                    .checked_sub(1)
                    .ok_or(SamplingError::ViolatesKnownConstraints)?;
                let mut card = self.hidden_card(zone.seat, definition);
                if zone.placement == HiddenPlacement::Concealed {
                    if !hidden.is_some_and(|k| card.keywords.contains(k)) {
                        return Err(SamplingError::Sampler(
                            DeterminizationError::NoLegalConcealedCard,
                        ));
                    }
                    card.orientation = FACE_DOWN;
                }
                values.push(card);
            }
            if !values.is_empty() {
                cards.insert(zone.zone, values);
            }
        }
        if remaining
            .iter()
            .flatten()
            .flat_map(|map| map.values())
            .any(|&n| n != 0)
        {
            return Err(SamplingError::ViolatesKnownConstraints);
        }
        let world = tcg_core::assign_hidden(
            self.world(),
            viewer,
            self.pack.cards.len() as u32,
            |seat, obj, location, zone| self.private_visibility(seat, obj, location, zone),
            |zone| Ok(cards.remove(&zone.zone).unwrap_or_default()),
            |sample| self.visible_unchanged(viewer, sample),
        )?;
        self.finish_determinization(viewer, world, world_seed, decks)
    }

    fn hidden_card(&self, seat: SeatId, definition: CardDefId) -> HiddenCard {
        let card = &self.pack.cards[definition.0 as usize];
        let keywords = KeywordBitset::from_words(std::array::from_fn(|index| {
            card.keyword_mask
                .get(index)
                .map_or(0, |word| word.to_native())
        }));
        HiddenCard {
            definition,
            keywords,
            owner: seat,
            controller: seat,
            orientation: READY,
        }
    }

    /// Sample a new world using the same visibility policy as ordinary observations.
    pub fn determinize_for_seat(
        &self,
        viewer: SeatId,
        decks: [DeterminizationDeck<'_>; 2],
        belief_weights: &BTreeMap<CardDefId, f32>,
        uniform_floor: f32,
        world_seed: u64,
    ) -> SampleResult<Self> {
        let AssignmentLayout {
            zones: open_zones,
            remaining,
        } = self.assignment_layout(viewer, decks)?;
        // Sampling and game-play randomness are separately seeded, including after a retry.
        let mut rng = Xoshiro256PlusPlus::from_seed(world_seed ^ 0x9e37_79b9_7f4a_7c15);
        let mut assignments: BTreeMap<ZoneId, Vec<HiddenCard>> = BTreeMap::new();
        let hidden_keyword = self
            .rules
            .symbols
            .kw_hidden
            .and_then(|keyword| u8::try_from(keyword).ok());
        for (index, partitions) in remaining.into_iter().enumerate() {
            let seat = self.entry.observers[index].observe_view().viewer;
            for (partition, counts) in Partition::ALL.into_iter().zip(partitions) {
                let mut pool = Vec::new();
                for (definition, count) in counts {
                    pool.extend(std::iter::repeat_n(
                        self.hidden_card(seat, definition),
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

        let visibility =
            |seat, object, location, zone| self.private_visibility(seat, object, location, zone);
        let world = self.world();
        let sampled = determinize(
            world,
            viewer,
            self.pack.cards.len() as u32,
            &mut rng,
            visibility,
            |zone, _| Ok(assignments.remove(&zone.zone).unwrap_or_default()),
            |sample| self.visible_unchanged(viewer, sample),
        )?;
        self.finish_determinization(viewer, sampled, world_seed, decks)
    }

    fn visible_unchanged(&self, viewer: SeatId, sample: &WorldState) -> bool {
        let world = self.world();
        self.entry.observers[usize::from(viewer.index())]
            .observe_view()
            .cards
            .iter()
            .all(|card| {
                self.visible_choice_entity(viewer, card.handle)
                    .is_some_and(|object| {
                        sample.resolve_entity(object) == world.resolve_entity(object)
                            && sample.locate(object.entity) == world.locate(object.entity)
                    })
            })
    }

    fn finish_determinization(
        &self,
        viewer: SeatId,
        sampled: WorldState,
        world_seed: u64,
        decks: [DeterminizationDeck<'_>; 2],
    ) -> SampleResult<Self> {
        let world = self.world();
        let viewer_index = usize::from(viewer.index());
        let other_index = 1 - viewer_index;
        let other = self.entry.observers[other_index].observe_view();
        let observer = &self.entry.observers[viewer_index];
        let observed = observer.observe_view();
        let actions = ballot_actions(world, observer, observed)?;
        let ballot = observed.choice_schema.map(|schema| ProjectionBallot {
            active: viewer,
            schema,
            actions: &actions,
        });

        let mut fork = self.clone();
        // On a seat change the simulated opponent knows its sampled list, never
        // the original closed-list opponent's private registered inventory.
        if let Some(registry) = &self.registered_main {
            fork.registered_main = Some(Arc::new(registry.with_lists(decks.map(|d| d.main))));
        }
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
    // Fill constrained facedown slots first (uniformly across remaining Hidden
    // copies, independent of opp-hand belief weights), then belief-weighted
    // hand slots. The core sampler independently shuffles cards within each
    // region's unknown slots.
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
                    // `belief_weights` models P(card in opponent's HAND). A card
                    // placed facedown into Concealed has left the hand, so its
                    // hand belief can be ~0; sample uniformly across remaining
                    // eligible Hidden physical copies instead.
                    let index = sample_one_uniform(&pool, rng, |card| {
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

fn sample_one_uniform(
    pool: &[HiddenCard],
    rng: &mut impl RngSource,
    eligible: impl Fn(&HiddenCard) -> bool,
) -> SampleResult<Option<usize>> {
    let candidates: Vec<_> = pool
        .iter()
        .enumerate()
        .filter_map(|(index, card)| eligible(card).then_some(index))
        .collect();
    if candidates.is_empty() {
        return Ok(None);
    }
    let choice =
        uniform_below(rng, candidates.len() as u64).map_err(SamplingError::Random)? as usize;
    Ok(Some(candidates[choice]))
}

fn sample_one(
    pool: &[HiddenCard],
    config: &DrawConfig<'_>,
    rng: &mut impl RngSource,
    eligible: impl Fn(&HiddenCard) -> bool,
) -> SampleResult<Option<usize>> {
    let (candidates, weights) = copy_weights(pool, config, eligible);
    if candidates.is_empty() {
        return Ok(None);
    }
    let word = rng.next_u64().map_err(SamplingError::Random)?;
    let mut threshold = (word >> 11) as f64 / (1_u64 << 53) as f64;
    for (&index, weight) in candidates.iter().zip(weights) {
        threshold -= f64::from(weight);
        if threshold < 0.0 {
            return Ok(Some(index));
        }
    }
    Ok(candidates.last().copied())
}

fn copy_weights(
    pool: &[HiddenCard],
    config: &DrawConfig<'_>,
    eligible: impl Fn(&HiddenCard) -> bool,
) -> (Vec<usize>, Vec<f32>) {
    let mut copies = BTreeMap::<CardDefId, usize>::new();
    let mut candidates = Vec::with_capacity(pool.len());
    for (index, card) in pool.iter().enumerate().filter(|(_, card)| eligible(card)) {
        candidates.push(index);
        *copies.entry(card.definition).or_default() += 1;
    }

    // The Belief head assigns mass to a card definition. Only the uniform
    // floor assigns an equal share to each eligible physical copy.
    let per_copy_beliefs: Vec<_> = candidates
        .iter()
        .map(|&index| {
            let definition = pool[index].definition;
            let mass = config
                .belief_weights
                .get(&definition)
                .copied()
                .unwrap_or(0.0);
            let mass = if mass.is_finite() {
                mass.clamp(0.0, 1.0)
            } else {
                0.0
            };
            mass / copies[&definition] as f32
        })
        .collect();
    let weights = mix_belief_with_floor(&per_copy_beliefs, config.uniform_floor);
    (candidates, weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: CardDefId = CardDefId(0);
    const B: CardDefId = CardDefId(1);

    fn pool() -> [HiddenCard; 3] {
        [
            HiddenCard {
                definition: A,
                ..HiddenCard::default()
            },
            HiddenCard {
                definition: A,
                orientation: FACE_DOWN,
                ..HiddenCard::default()
            },
            HiddenCard {
                definition: B,
                ..HiddenCard::default()
            },
        ]
    }

    fn draw_config(beliefs: &BTreeMap<CardDefId, f32>) -> DrawConfig<'_> {
        DrawConfig {
            seat: SeatId::new(0).unwrap(),
            partition: Partition::Main,
            belief_weights: beliefs,
            uniform_floor: 0.25,
            hidden_keyword: None,
        }
    }

    #[test]
    fn belief_mass_is_split_only_among_eligible_copies_before_the_floor() {
        let beliefs = BTreeMap::from([(A, 2.0 / 3.0), (B, 1.0 / 3.0)]);
        let config = draw_config(&beliefs);
        let (eligible, weights) = copy_weights(&pool(), &config, |_| true);
        assert_eq!(eligible, [0, 1, 2]);
        assert_eq!(weights, [1.0 / 3.0; 3]);
        let (eligible, weights) =
            copy_weights(&pool(), &config, |card| card.orientation != FACE_DOWN);
        assert_eq!(eligible, [0, 2]);
        assert_eq!(weights, [5.0 / 8.0, 3.0 / 8.0]);
        assert_eq!(copy_weights(&pool(), &config, |_| false), (vec![], vec![]));
    }

    #[test]
    fn belief_sampling_matches_single_draw_and_two_draw_cooccurrence() {
        let beliefs = BTreeMap::from([(A, 2.0 / 3.0), (B, 1.0 / 3.0)]);
        let config = draw_config(&beliefs);
        let mut rng = Xoshiro256PlusPlus::from_seed(136);
        const DRAWS: u32 = 24_000;
        let mut first_a = 0;
        let mut second_a = 0;
        let mut both_a = 0;
        for _ in 0..DRAWS {
            let mut cards = pool().to_vec();
            let first = sample_one(&cards, &config, &mut rng, |_| true)
                .unwrap()
                .unwrap();
            let first = cards.swap_remove(first).definition;
            let second = sample_one(&cards, &config, &mut rng, |_| true)
                .unwrap()
                .unwrap();
            first_a += u32::from(first == A);
            second_a += u32::from(cards[second].definition == A);
            both_a += u32::from(first == A && cards[second].definition == A);
        }
        assert!((f64::from(first_a) / f64::from(DRAWS) - 2.0 / 3.0).abs() < 0.012);
        assert!((f64::from(second_a) / f64::from(DRAWS) - 3.0 / 4.0).abs() < 0.012);
        assert!((f64::from(both_a) / f64::from(DRAWS) - 5.0 / 12.0).abs() < 0.012);
    }

    #[test]
    fn concealed_samples_uniformly_by_remaining_hidden_copies_ignoring_hand_belief() {
        const C: CardDefId = CardDefId(2);
        const HIDDEN_BIT: u8 = 5;
        let hidden_kw = KeywordBitset::from_words([1_u64 << HIDDEN_BIT, 0]);
        let cards = vec![
            HiddenCard {
                definition: A,
                keywords: hidden_kw,
                ..HiddenCard::default()
            },
            HiddenCard {
                definition: A,
                keywords: hidden_kw,
                ..HiddenCard::default()
            },
            HiddenCard {
                definition: B,
                keywords: hidden_kw,
                ..HiddenCard::default()
            },
            HiddenCard {
                definition: C,
                ..HiddenCard::default()
            },
        ];
        // A has 0.0 opp-hand belief (e.g. opponent just hid it), while B/C have 1.0,
        // and uniform_floor = 0.0. Concealed must still sample [A, A, B] uniformly
        // (2/3 A, 1/3 B, 0 C), while Hand must still obey belief_weights.
        let beliefs = BTreeMap::from([(A, 0.0), (B, 1.0), (C, 1.0)]);
        let seat = SeatId::new(1).unwrap();
        let config = DrawConfig {
            seat,
            partition: Partition::Main,
            belief_weights: &beliefs,
            uniform_floor: 0.0,
            hidden_keyword: Some(HIDDEN_BIT),
        };
        let concealed_zone = ZoneId(10);
        let hand_zone = ZoneId(11);
        let deck_zone = ZoneId(12);
        let open_zones = [
            OpenZone {
                fixed: BTreeMap::new(),
                zone: concealed_zone,
                seat,
                placement: HiddenPlacement::Concealed,
                slots: 1,
            },
            OpenZone {
                fixed: BTreeMap::new(),
                zone: hand_zone,
                seat,
                placement: HiddenPlacement::Hand,
                slots: 1,
            },
            OpenZone {
                fixed: BTreeMap::new(),
                zone: deck_zone,
                seat,
                placement: HiddenPlacement::Deck,
                slots: 2,
            },
        ];
        let mut rng = Xoshiro256PlusPlus::from_seed(20261208);
        const DRAWS: u32 = 18_000;
        let mut concealed_a = 0;
        let mut concealed_b = 0;
        let mut hand_a = 0;
        for _ in 0..DRAWS {
            let mut assignments = BTreeMap::new();
            assign_slots(
                &mut assignments,
                cards.clone(),
                open_zones.iter(),
                DrawConfig {
                    seat: config.seat,
                    partition: config.partition,
                    belief_weights: config.belief_weights,
                    uniform_floor: config.uniform_floor,
                    hidden_keyword: config.hidden_keyword,
                },
                &mut rng,
            )
            .unwrap();
            let concealed_card = &assignments[&concealed_zone][0];
            assert_eq!(concealed_card.orientation, FACE_DOWN);
            assert!(concealed_card.keywords.contains(HIDDEN_BIT));
            match concealed_card.definition {
                A => concealed_a += 1,
                B => concealed_b += 1,
                other => panic!("non-hidden card {other:?} placed in Concealed"),
            }
            if assignments[&hand_zone][0].definition == A {
                hand_a += 1;
            }
        }
        assert!((f64::from(concealed_a) / f64::from(DRAWS) - 2.0 / 3.0).abs() < 0.015);
        assert!((f64::from(concealed_b) / f64::from(DRAWS) - 1.0 / 3.0).abs() < 0.015);
        assert_eq!(
            hand_a, 0,
            "hand draw with floor=0 must still respect A=0.0 hand belief"
        );
    }

    #[test]
    #[ignore = "requires the signed v136 archive and its tournament main deck"]
    fn v136_determinize_preserves_predict_positions_and_real_concealed_eligibility() {
        use crate::{
            hidden::HideChoice,
            resources::RuneDomain,
            setup::{Opening, OpeningProgress},
        };
        use tcg_pack::{
            DeckSpec,
            game_pack::{PackBytes, read_pack},
        };

        let path = std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap();
        let raw = std::fs::read(path).unwrap();
        let mut bytes = PackBytes::with_capacity(raw.len());
        bytes.extend_from_slice(&raw);
        let pack = read_pack(&bytes).unwrap();
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
        ))
        .unwrap();
        let deck: DeckSpec = serde_json::from_value(fixture["deck"].clone()).unwrap();
        let [viewer, other] = [0, 1].map(|i| SeatId::new(i).unwrap());
        let mut opening = Opening::new(
            &pack,
            [&deck, &deck],
            Some(other),
            Xoshiro256PlusPlus::from_seed(136),
        )
        .unwrap();
        for _ in 0..2 {
            let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
                panic!("expected mulligan")
            };
            opening.submit_mulligan(actor, request_id, &[]).unwrap();
        }
        opening.finish_empty_beginning().unwrap();
        let mut duel = Duel::from_opening(&pack, opening.into_first_main().unwrap()).unwrap();
        let zones = duel.zones();
        let hand = zones.owned(other, SeatZone::Hand).unwrap();
        let deck_zone = zones.owned(other, SeatZone::Deck).unwrap();
        let hidden = pack_symbol(duel.pack, "keyword", "Hidden").unwrap() as u8;
        let hidden_source = [hand, deck_zone]
            .into_iter()
            .flat_map(|zone| duel.world().members(zone).unwrap())
            .copied()
            .find(|&id| duel.world().entity(id).unwrap().keywords.contains(hidden))
            .expect("the redacted v136 main deck must supply a card with Hidden");
        if duel.world().locate(hidden_source).unwrap().zone != hand {
            let slot = duel
                .world()
                .members(hand)
                .unwrap()
                .len()
                .try_into()
                .unwrap();
            duel.entry
                .world
                .move_entity(
                    hidden_source,
                    Location { zone: hand, slot },
                    IncarnationChange::Advance,
                )
                .unwrap();
        }
        let source = duel.world().bind_entity(hidden_source).unwrap();
        duel.fields[0].controller = Some(other);
        duel.sync_site_controllers();
        for domain in RuneDomain::ALL {
            duel.resources
                .set(other, duel.rules.runes.power(domain), 1)
                .unwrap();
        }
        duel.hide(HideChoice {
            actor: other,
            source,
            site: zones.fields[0],
        })
        .unwrap();

        let viewer_deck = zones.owned(viewer, SeatZone::Deck).unwrap();
        let fixed = [0, 2, duel.world().members(viewer_deck).unwrap().len() - 1].map(|position| {
            let id = duel.world().members(viewer_deck).unwrap()[position];
            let object = duel.world().bind_entity(id).unwrap();
            duel.predict
                .mark_private_deck_card(viewer, object, viewer_deck);
            (
                position,
                object,
                *duel.world().resolve_entity(object).unwrap(),
            )
        });
        duel.rebuild_observers(None).unwrap();
        let view = duel.observe(viewer).unwrap();
        let concealed = view.hidden_backs().next().unwrap().private_zone;
        let positions = view.known_deck_positions();
        assert_eq!(positions.len(), fixed.len());

        let card_ids: BTreeMap<_, _> = duel
            .pack
            .cards
            .iter()
            .enumerate()
            .map(|(index, card)| {
                (
                    duel.pack.strings[card.card_id.to_native() as usize].as_str(),
                    CardDefId(index as u32),
                )
            })
            .collect();
        let counts = |sections: &[&str]| {
            let mut counts = BTreeMap::new();
            for section in sections {
                for entry in &deck.sections[*section] {
                    *counts.entry(card_ids[entry.card_id.as_str()]).or_default() +=
                        u16::from(entry.count);
                }
            }
            counts
        };
        let [main, runes, battlefields] = [
            counts(&["main", "chosen_champion"]),
            counts(&["runes"]),
            counts(&["battlefields"]),
        ];
        let spec = DeterminizationDeck {
            main: &main,
            runes: &runes,
            battlefields: &battlefields,
        };
        // Exercise direct submissions on this real Hide and known top/interior/bottom.
        let layout = duel.assignment_layout(viewer, [spec; 2]).unwrap();
        let faces = |world: &WorldState, z: ZoneId| {
            world
                .members(z)
                .unwrap()
                .iter()
                .map(|&id| world.entity(id).unwrap().definition)
                .collect::<Vec<_>>()
        };
        let original: HiddenAssignment = layout
            .zones
            .iter()
            .map(|z| (z.zone, faces(duel.world(), z.zone)))
            .collect();
        let mut assignment = original.clone();
        assignment.get_mut(&deck_zone).unwrap().reverse();
        let submit =
            |map: &HiddenAssignment| duel.determinize_with_assignment(viewer, [spec; 2], map, 803);
        let direct = submit(&assignment).unwrap();
        for (&zone, cards) in &assignment {
            assert_eq!(faces(direct.world(), zone), *cards);
        }
        for (position, _, state) in fixed {
            let mut invalid = assignment.clone();
            let deck = invalid.get_mut(&viewer_deck).unwrap();
            let unknown = deck
                .iter()
                .enumerate()
                .position(|(i, &id)| {
                    id != state.definition && !fixed.iter().any(|(j, _, _)| *j == i)
                })
                .unwrap();
            deck.swap(position, unknown);
            assert!(submit(&invalid).is_err());
        }
        let mut invalid = assignment.clone();
        let normal = invalid[&deck_zone]
            .iter()
            .position(|d| !duel.hidden_card(other, *d).keywords.contains(hidden))
            .unwrap();
        let normal_card = invalid[&deck_zone][normal];
        invalid.get_mut(&deck_zone).unwrap()[normal] = invalid[&concealed][0];
        invalid.get_mut(&concealed).unwrap()[0] = normal_card;
        assert_eq!(
            submit(&invalid).err(),
            Some(SamplingError::Sampler(
                DeterminizationError::NoLegalConcealedCard
            ))
        );
        let mut missing = assignment.clone();
        missing.get_mut(&hand).unwrap().pop();
        assert!(submit(&missing).is_err());
        for (&zone, cards) in &original {
            assert_eq!(faces(duel.world(), zone), *cards);
        }
        assert_eq!(
            duel.observe(viewer).unwrap().known_deck_positions(),
            positions
        );
        let belief = BTreeMap::from([(fixed[0].2.definition, 1.0)]);
        for seed in 0..32 {
            let sampled = duel
                .determinize_for_seat(viewer, [spec; 2], &belief, 0.25, seed)
                .unwrap();
            assert_eq!(
                sampled.observe(viewer).unwrap().known_deck_positions(),
                positions
            );
            for (position, object, state) in fixed {
                assert_eq!(
                    sampled.world().members(viewer_deck).unwrap()[position],
                    object.entity
                );
                assert_eq!(sampled.world().resolve_entity(object), Some(&state));
            }
            let cards = sampled.world().members(concealed).unwrap();
            let [id] = cards else {
                panic!("exactly one concealed slot")
            };
            let face = sampled.world().entity(*id).unwrap();
            assert!(face.keywords.contains(hidden));
            assert_eq!(face.orientation, FACE_DOWN);
            assert_eq!(
                sampled.world().members(hand).unwrap().len(),
                duel.world().members(hand).unwrap().len()
            );
        }
    }
}
