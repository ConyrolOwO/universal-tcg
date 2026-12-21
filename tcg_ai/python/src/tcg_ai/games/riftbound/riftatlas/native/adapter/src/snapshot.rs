//! Canonical, game-semantic state snapshots for bilingual diffing.
//!
//! One snapshot type is produced from a RiftAtlas frame and from the Rust
//! kernel (`WorldState` + counters through `tcg_ir::eval::ExprHost`). Ordered
//! zones (main deck, rune deck) are compared in order; unit zones are compared
//! as multisets with their public markers (exhausted / damage / buff).

use std::{cmp::Ordering, collections::BTreeMap};

use serde::Serialize;
use tcg_core::{EntityId, EntityRef, SeatId, WorldState, random::RngSource};
use tcg_ir::eval::ExprHost;
use tcg_pack::ArchivedGamePack;
use tcg_riftbound::{
    duel::Duel,
    setup::{SeatZone, Zones},
    turn::EXHAUSTED,
};

use riftatlas_import::model::{Card, State};
use riftatlas_import::pack_index::CardIndex;

#[derive(Clone, Debug, Serialize)]
pub struct UnitSnap {
    pub card: String,
    pub concealed: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<String>,
    pub exhausted: bool,
    pub damage: i64,
    pub buff: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub might: Option<i64>,
}

impl UnitSnap {
    fn marker_key(&self) -> (&str, bool, bool, i64, i64) {
        (
            &self.card,
            self.concealed,
            self.exhausted,
            self.damage,
            self.buff,
        )
    }
}

impl PartialEq for UnitSnap {
    fn eq(&self, other: &Self) -> bool {
        self.marker_key() == other.marker_key()
    }
}

impl Eq for UnitSnap {}

impl PartialOrd for UnitSnap {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for UnitSnap {
    fn cmp(&self, other: &Self) -> Ordering {
        // Compare derived Might and attachment groups separately from movement.
        self.marker_key().cmp(&other.marker_key())
    }
}

/// A unit on one of the two global battlefields, with its owner seat so the
/// replay's per-seat `battlefieldA/B` views can be projected.
#[derive(Clone, Debug, Serialize, PartialEq, Eq, PartialOrd, Ord)]
pub struct FieldUnit {
    pub owner: u8,
    pub unit: UnitSnap,
}

#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct SeatSnapshot {
    pub hand: Vec<UnitSnap>,
    /// Top card first.
    pub deck: Vec<String>,
    /// Top card first.
    pub rune_deck: Vec<String>,
    pub runes: Vec<UnitSnap>,
    pub base: Vec<UnitSnap>,
    pub battlefield_a: Vec<UnitSnap>,
    pub battlefield_b: Vec<UnitSnap>,
    pub battlefield_c: Vec<UnitSnap>,
    pub battlefield_token: Vec<UnitSnap>,
    pub trash: Vec<String>,
    pub banished: Vec<String>,
    pub legend: Option<String>,
    pub champion: Option<String>,
    pub score: u32,
    pub legend_xp: i64,
    pub floating_energy: Option<i64>,
}

#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct Snapshot {
    pub turn: Option<u32>,
    pub active_seat: Option<u8>,
    /// Kernel `TurnPhase` / replay `activeTurnStep` label.
    pub phase: String,
    pub winner: Option<u8>,
    pub seats: [SeatSnapshot; 2],
    /// Kernel-only: battlefield A/B candidates and the optional third battlefield.
    pub global_fields: [Vec<FieldUnit>; 3],
}

impl Snapshot {
    pub fn from_replay(state: &State, index: &CardIndex<'_>) -> Result<Snapshot, String> {
        let mut snapshot = Snapshot {
            turn: state.turn_number,
            active_seat: state
                .players
                .iter()
                .find(|player| Some(&player.id) == state.active_turn_player_id.as_ref())
                .map(|player| player.seat),
            phase: state
                .active_turn_step
                .clone()
                .unwrap_or_else(|| state.phase.clone().unwrap_or_default()),
            winner: None,
            seats: [SeatSnapshot::default(), SeatSnapshot::default()],
            global_fields: [Vec::new(), Vec::new(), Vec::new()],
        };
        for seat in 0u8..2 {
            let Some(player) = state.seats()[usize::from(seat)] else {
                continue;
            };
            let board = &player.board;
            let resolve = |cards: &[Card]| -> Result<Vec<String>, String> {
                cards
                    .iter()
                    .map(|card| {
                        index
                            .resolve(card)
                            .map(|definition| index.card_slug(definition).to_owned())
                    })
                    .collect()
            };
            let units = |cards: &[Card], on_board: bool| -> Result<Vec<UnitSnap>, String> {
                let mut attachment_groups: BTreeMap<&str, Vec<String>> = BTreeMap::new();
                if on_board {
                    for gear in cards {
                        if let Some(host) = gear.attached_to_card_id.as_deref() {
                            attachment_groups
                                .entry(host)
                                .or_default()
                                .extend(resolve(std::slice::from_ref(gear))?);
                        }
                    }
                }
                cards
                    .iter()
                    .map(|card| {
                        let definition = index.resolve(card)?;
                        let mut attachments = attachment_groups
                            .remove(card.id.as_str())
                            .unwrap_or_default();
                        attachments.sort_unstable();
                        Ok(UnitSnap {
                            card: index.card_slug(definition).to_owned(),
                            concealed: on_board && card.hidden,
                            attachments,
                            exhausted: card.exhausted,
                            damage: card.red_counter,
                            buff: card.white_counter,
                            might: if on_board { card.effective_might } else { None },
                        })
                    })
                    .collect()
            };
            let mut deck = resolve(&board.deck)?;
            deck.reverse();
            let mut rune_deck = resolve(&board.rune_deck)?;
            rune_deck.reverse();
            snapshot.seats[usize::from(seat)] = SeatSnapshot {
                hand: units(&board.hand, false)?,
                deck,
                rune_deck,
                runes: units(&board.rune_area, false)?,
                base: units(&board.base, true)?,
                battlefield_a: units(&board.battlefield_a, true)?,
                battlefield_b: units(&board.battlefield_b, true)?,
                battlefield_c: units(&board.battlefield_c, true)?,
                battlefield_token: units(&board.battlefield_token, true)?,
                trash: resolve(&board.trash)?,
                banished: resolve(&board.banished)?,
                legend: resolve(&board.legend)?.into_iter().next(),
                champion: resolve(&board.champion)?.into_iter().next(),
                score: board.score,
                legend_xp: board.legend_xp,
                floating_energy: board.floating_energy,
            };
        }
        Ok(snapshot)
    }

    /// Snapshot the kernel world. `duel`/`symbols` are absent during the
    /// mulligan window (no counters can exist yet).
    pub fn from_kernel<R: RngSource + Clone>(
        world: &WorldState,
        zones: Zones,
        index: &CardIndex<'_>,
        duel: Option<&Duel<'_, R>>,
        symbols: Option<&Symbols>,
    ) -> Snapshot {
        let mut snapshot = Snapshot::default();
        let unit = |entity: EntityId, on_board: bool, concealed: bool| -> UnitSnap {
            let state = world.entity(entity);
            let reference = state.map(|state| EntityRef {
                entity,
                incarnation: state.incarnation,
            });
            let counter = |symbol: fn(&Symbols) -> Option<u32>| {
                let value = || ExprHost::counter(duel?, reference?, symbol(symbols?)?);
                i64::from(value().unwrap_or(0))
            };
            let might =
                || ExprHost::derived_stat(duel?, reference?, symbols?.might_stat?).map(i64::from);
            let mut attachments = Vec::new();
            if on_board
                && !concealed
                && let (Some(duel), Some(host), Some(relation), Some(location)) = (
                    duel,
                    reference,
                    symbols.and_then(|symbols| symbols.attached),
                    world.locate(entity),
                )
            {
                for &gear in world.members(location.zone).unwrap_or(&[]) {
                    if let Some(state) = world.entity(gear) {
                        let gear = EntityRef {
                            entity: gear,
                            incarnation: state.incarnation,
                        };
                        if ExprHost::related(duel, relation, gear, host) == Some(true) {
                            attachments.push(index.card_slug(state.definition).to_owned());
                        }
                    }
                }
                attachments.sort_unstable();
            }
            UnitSnap {
                concealed,
                attachments,
                card: state
                    .map(|state| index.card_slug(state.definition).to_owned())
                    .unwrap_or_else(|| "<missing>".to_owned()),
                exhausted: state.is_some_and(|state| state.orientation == EXHAUSTED),
                damage: counter(|symbols| symbols.damage),
                buff: counter(|symbols| symbols.buff),
                might: if on_board { might() } else { None },
            }
        };
        for seat in 0u8..2 {
            let Some(seat_id) = SeatId::new(seat) else {
                continue;
            };
            let members = |role: SeatZone| -> &[EntityId] {
                zones
                    .owned(seat_id, role)
                    .and_then(|zone| world.members(zone))
                    .unwrap_or(&[])
            };
            let units = |role: SeatZone| -> Vec<UnitSnap> {
                members(role)
                    .iter()
                    .map(|&id| unit(id, role == SeatZone::Base, false))
                    .collect()
            };
            let ordered = |role: SeatZone| -> Vec<String> {
                members(role)
                    .iter()
                    .map(|&id| unit(id, false, false).card)
                    .collect()
            };
            let mut trash = ordered(SeatZone::Trash);
            trash.sort();
            let mut banished = ordered(SeatZone::Banish);
            banished.sort();
            snapshot.seats[usize::from(seat)] = SeatSnapshot {
                hand: units(SeatZone::Hand),
                deck: ordered(SeatZone::Deck),
                rune_deck: ordered(SeatZone::RuneDeck),
                runes: units(SeatZone::Runes),
                base: units(SeatZone::Base),
                battlefield_a: Vec::new(),
                battlefield_b: Vec::new(),
                battlefield_c: Vec::new(),
                battlefield_token: Vec::new(),
                trash,
                banished,
                legend: members(SeatZone::Legend)
                    .first()
                    .map(|&id| unit(id, false, false).card),
                champion: members(SeatZone::Champion)
                    .first()
                    .map(|&id| unit(id, false, false).card),
                score: 0,
                legend_xp: 0,
                floating_energy: None,
            };
            if let Some(duel) = duel {
                snapshot.seats[usize::from(seat)].score =
                    duel.turn().scores().points(seat_id).unwrap_or(0);
                snapshot.seats[usize::from(seat)].legend_xp = symbols
                    .and_then(|symbols| symbols.experience_resource)
                    .and_then(|resource| ExprHost::resource_amount(duel, seat_id, resource))
                    .map_or(0, i64::from);
                snapshot.seats[usize::from(seat)].floating_energy = symbols
                    .and_then(|symbols| symbols.energy_resource)
                    .and_then(|resource| ExprHost::resource_amount(duel, seat_id, resource))
                    .map(i64::from);
                snapshot.turn = Some(duel.turn().turn());
                snapshot.active_seat = Some(duel.turn().active().index());
                snapshot.phase = format!("{:?}", duel.turn().phase()).to_lowercase();
                snapshot.winner = duel.turn().winner().map(|seat| seat.index());
            }
        }
        for (field_index, zone) in zones.active_battlefields(world).enumerate() {
            let hidden_zone = zones.concealed.get(field_index).copied().or_else(|| {
                let duel = duel?;
                // The native public back maps the additional battlefield to
                // its concealed zone. The local full-information audit can
                // read the exact face from that kernel zone.
                [0, 1].into_iter().find_map(|viewer| {
                    duel.observe(SeatId::new(viewer)?)?
                        .hidden_backs()
                        .find(|back| back.site == zone)
                        .map(|back| back.private_zone)
                })
            });
            let visible_members = world
                .members(zone)
                .into_iter()
                .flatten()
                .map(|&id| (id, false));
            let concealed_members = hidden_zone
                .and_then(|zone| world.members(zone))
                .into_iter()
                .flatten()
                .map(|&id| (id, true));
            snapshot.global_fields[field_index] = visible_members
                .chain(concealed_members)
                .map(|(id, concealed)| FieldUnit {
                    owner: world.entity(id).map_or(0, |state| state.owner.index()),
                    unit: unit(id, true, concealed),
                })
                .collect();
        }
        snapshot
    }

    /// Project the global battlefield units into the replay's per-seat
    /// `battlefieldA` / `battlefieldB` views. `a_field` is the global field index
    /// that the replay calls battlefield A.
    pub fn with_field_projection(&self, a_field: usize) -> Snapshot {
        let mut projected = self.clone();
        for seat in &mut projected.seats {
            seat.battlefield_a.clear();
            seat.battlefield_b.clear();
            seat.battlefield_c.clear();
        }
        for (field_index, units) in self.global_fields.iter().enumerate() {
            for field in units {
                let seat = &mut projected.seats[usize::from(field.owner)];
                let field_cards = match field_index {
                    2 => &mut seat.battlefield_c,
                    field if field == a_field => &mut seat.battlefield_a,
                    _ => &mut seat.battlefield_b,
                };
                field_cards.push(field.unit.clone());
            }
        }
        projected
    }

    pub fn normalized(&self) -> Snapshot {
        let mut normalized = self.clone();
        for seat in &mut normalized.seats {
            seat.hand.sort();
            seat.runes.sort();
            seat.base.sort();
            seat.battlefield_a.sort();
            seat.battlefield_b.sort();
            seat.battlefield_c.sort();
            seat.battlefield_token.sort();
            seat.trash.sort();
            seat.banished.sort();
        }
        for field in &mut normalized.global_fields {
            field.sort_by(|left, right| {
                left.owner
                    .cmp(&right.owner)
                    .then_with(|| left.unit.cmp(&right.unit))
            });
        }
        normalized
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Symbols {
    pub damage: Option<u32>,
    pub buff: Option<u32>,
    pub might_stat: Option<u32>,
    pub experience_resource: Option<u32>,
    pub attached: Option<u32>,
    pub energy_resource: Option<u32>,
}

impl Symbols {
    pub fn from_pack(pack: &ArchivedGamePack) -> Self {
        let symbol = |namespace: &str, name: &str| -> Option<u32> {
            pack.schema.symbols.iter().find_map(|symbol| {
                let kind = pack.strings.get(symbol.kind.to_native() as usize)?;
                let text = pack.strings.get(symbol.name.to_native() as usize)?;
                (kind.as_str() == namespace && text.as_str().eq_ignore_ascii_case(name))
                    .then(|| symbol.id.to_native())
            })
        };
        Self {
            damage: symbol("counter", "damage"),
            buff: symbol("counter", "buff"),
            might_stat: symbol("stat", "might"),
            experience_resource: symbol("resource", "experience"),
            attached: symbol("relation", "attached"),
            energy_resource: symbol("resource", "energy"),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Difference {
    pub path: String,
    pub expected: String,
    pub actual: String,
}

pub fn diff(expected: &Snapshot, actual: &Snapshot, limit: usize) -> Vec<Difference> {
    let expected = expected.normalized();
    let actual = actual.normalized();
    let mut differences: Vec<Difference> = Vec::new();
    macro_rules! push_diff {
        ($path:expr, $e:expr, $a:expr) => {
            if differences.len() < limit {
                differences.push(Difference {
                    path: $path.to_owned(),
                    expected: $e,
                    actual: $a,
                });
            }
        };
    }
    if expected.turn != actual.turn {
        push_diff!(
            "turn",
            format!("{:?}", expected.turn),
            format!("{:?}", actual.turn)
        );
    }
    if expected.active_seat != actual.active_seat {
        push_diff!(
            "activeSeat",
            format!("{:?}", expected.active_seat),
            format!("{:?}", actual.active_seat)
        );
    }
    if expected.phase != actual.phase {
        push_diff!("phase", expected.phase.clone(), actual.phase.clone());
    }
    if expected.winner != actual.winner {
        push_diff!(
            "winner",
            format!("{:?}", expected.winner),
            format!("{:?}", actual.winner)
        );
    }
    for seat in 0..2 {
        let left = &expected.seats[seat];
        let right = &actual.seats[seat];
        macro_rules! compare_ordered {
            ($name:expr, $a:expr, $b:expr) => {
                if $a != $b {
                    let (expected, actual) = summarize_pair($a, $b);
                    push_diff!(&format!("seats[{seat}].{}", $name), expected, actual);
                }
            };
        }
        macro_rules! compare_units {
            ($name:expr, $a:expr, $b:expr) => {
                if $a != $b {
                    push_diff!(
                        &format!("seats[{seat}].{}", $name),
                        summarize_units($a),
                        summarize_units($b)
                    );
                } else if observed_might_diff($a, $b) != 0 {
                    push_diff!(
                        &format!("seats[{seat}].{}.might", $name),
                        summarize_might($a),
                        summarize_might($b)
                    );
                }
                if attachment_diff($a, $b) != 0 {
                    push_diff!(
                        &format!("seats[{seat}].{}.attachments", $name),
                        summarize_attachments($a),
                        summarize_attachments($b)
                    );
                }
            };
        }
        compare_units!("hand", &left.hand, &right.hand);
        compare_ordered!("deck", &left.deck, &right.deck);
        compare_ordered!("runeDeck", &left.rune_deck, &right.rune_deck);
        compare_units!("runes", &left.runes, &right.runes);
        compare_units!("base", &left.base, &right.base);
        compare_units!("battlefieldA", &left.battlefield_a, &right.battlefield_a);
        compare_units!("battlefieldB", &left.battlefield_b, &right.battlefield_b);
        compare_units!("battlefieldC", &left.battlefield_c, &right.battlefield_c);
        compare_units!(
            "battlefieldToken",
            &left.battlefield_token,
            &right.battlefield_token
        );
        compare_ordered!("trash", &left.trash, &right.trash);
        compare_ordered!("banished", &left.banished, &right.banished);
        if left.legend != right.legend {
            push_diff!(
                &format!("seats[{seat}].legend"),
                format!("{:?}", left.legend),
                format!("{:?}", right.legend)
            );
        }
        if left.champion != right.champion {
            push_diff!(
                &format!("seats[{seat}].champion"),
                format!("{:?}", left.champion),
                format!("{:?}", right.champion)
            );
        }
        if left.score != right.score {
            push_diff!(
                &format!("seats[{seat}].score"),
                left.score.to_string(),
                right.score.to_string()
            );
        }
        if left.legend_xp != right.legend_xp {
            push_diff!(
                &format!("seats[{seat}].legendXp"),
                left.legend_xp.to_string(),
                right.legend_xp.to_string()
            );
        }
        if let (Some(expected), Some(actual)) = (left.floating_energy, right.floating_energy)
            && expected != actual
        {
            push_diff!(
                &format!("seats[{seat}].floatingEnergy"),
                expected.to_string(),
                actual.to_string()
            );
        }
    }
    differences
}

/// Count explicit replay Might observations with no matching native copy.
/// Unobserved copies can have any effective Might.
pub fn observed_might_diff(expected: &[UnitSnap], actual: &[UnitSnap]) -> usize {
    let observed = expected
        .iter()
        .filter_map(|unit| unit.might.map(|might| (unit, might)));
    if observed.clone().next().is_none() {
        return 0;
    }
    let mut native_counts = BTreeMap::new();
    for unit in actual {
        if let Some(might) = unit.might {
            *native_counts.entry((unit, might)).or_insert(0usize) += 1;
        }
    }
    observed
        .filter(|observation| {
            let Some(count) = native_counts
                .get_mut(observation)
                .filter(|count| **count > 0)
            else {
                return true;
            };
            *count -= 1;
            false
        })
        .count()
}

/// Compare equipment groups by host state, preserving distinct copies of the
/// same host and which equipment shares one host.
pub fn attachment_diff(expected: &[UnitSnap], actual: &[UnitSnap]) -> usize {
    let mut counts: BTreeMap<(&UnitSnap, &[String]), isize> = BTreeMap::new();
    for (units, sign) in [(expected, 1), (actual, -1)] {
        for unit in units.iter().filter(|unit| !unit.attachments.is_empty()) {
            *counts.entry((unit, &unit.attachments)).or_default() += sign;
        }
    }
    counts.values().map(|count| count.unsigned_abs()).sum()
}

pub fn observed_energy_diff(expected: &SeatSnapshot, actual: &SeatSnapshot) -> usize {
    usize::from(matches!(
        (expected.floating_energy, actual.floating_energy),
        (Some(expected), Some(actual)) if expected != actual
    ))
}

fn summarize_attachments(units: &[UnitSnap]) -> String {
    let mut groups = units
        .iter()
        .filter(|unit| !unit.attachments.is_empty())
        .map(|unit| format!("{} {:?}", unit.card, unit.attachments))
        .collect::<Vec<_>>();
    groups.sort_unstable();
    summarize_list(&groups)
}

fn summarize_might(units: &[UnitSnap]) -> String {
    let mut observations = units
        .iter()
        .filter_map(|unit| unit.might.map(|might| format!("{}={might}", unit.card)))
        .collect::<Vec<_>>();
    observations.sort();
    summarize_list(&observations)
}

fn summarize_pair(expected: &[String], actual: &[String]) -> (String, String) {
    let first = expected
        .iter()
        .zip(actual)
        .position(|(left, right)| left != right)
        .unwrap_or(expected.len().min(actual.len()));
    let window_start = first.saturating_sub(6);
    let window_end = (first + 9).max(window_start + 1);
    let render = |values: &[String]| -> String {
        let end = window_end.min(values.len());
        let start = window_start.min(end);
        format!("len={} @{first} {:?}", values.len(), &values[start..end])
    };
    (render(expected), render(actual))
}

fn summarize_list(values: &[String]) -> String {
    const LIMIT: usize = 14;
    if values.len() <= LIMIT {
        return format!("{values:?}");
    }
    format!("len={} {:?}…", values.len(), &values[..LIMIT])
}

fn summarize_units(values: &[UnitSnap]) -> String {
    const LIMIT: usize = 14;
    let rendered: Vec<String> = values
        .iter()
        .map(|unit| {
            format!(
                "{}{}{}{}{}",
                unit.card,
                if unit.concealed { "(face-down)" } else { "" },
                if unit.exhausted { "(X)" } else { "" },
                if unit.damage != 0 {
                    format!("d{}", unit.damage)
                } else {
                    String::new()
                },
                if unit.buff != 0 {
                    format!("b{}", unit.buff)
                } else {
                    String::new()
                }
            )
        })
        .collect();
    if rendered.len() <= LIMIT {
        return format!("{rendered:?}");
    }
    format!("len={} {:?}…", rendered.len(), &rendered[..LIMIT])
}

/// Compare board content only (no turn/phase/winner header).
pub fn diff_seats(expected: &Snapshot, actual: &Snapshot, limit: usize) -> Vec<Difference> {
    let mut left = expected.clone();
    let mut right = actual.clone();
    left.turn = None;
    right.turn = None;
    left.active_seat = None;
    right.active_seat = None;
    left.phase = String::new();
    right.phase = String::new();
    left.winner = None;
    right.winner = None;
    diff(&left, &right, limit)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(might: Option<i64>) -> UnitSnap {
        UnitSnap {
            card: "riftbound:test-unit".to_owned(),
            concealed: false,
            attachments: Vec::new(),
            exhausted: false,
            damage: 0,
            buff: 0,
            might,
        }
    }

    #[test]
    fn missing_might_observations_preserve_unit_identity() {
        let unobserved = unit(None);
        let native = unit(Some(3));
        assert_eq!(unobserved, native);
        assert_eq!(unobserved.cmp(&native), Ordering::Equal);
        assert_eq!(observed_might_diff(&[unobserved], &[native]), 0);
    }

    #[test]
    fn observed_might_requires_a_matching_native_copy() {
        let mut expected = Snapshot::default();
        let mut actual = Snapshot::default();
        expected.seats[1].battlefield_b = vec![unit(None), unit(Some(3))];
        actual.seats[1].battlefield_b = vec![unit(Some(4)), unit(Some(3))];
        assert!(diff(&expected, &actual, 10).is_empty());

        expected.seats[1].battlefield_b[0].might = Some(3);
        let differences = diff(&expected, &actual, 10);
        assert_eq!(differences.len(), 1);
        assert_eq!(differences[0].path, "seats[1].battlefieldB.might");
    }

    #[test]
    fn snapshot_diff_checks_concealment_and_distinguishes_attachment_groups() {
        let mut expected = Snapshot::default();
        let mut actual = Snapshot::default();
        expected.seats[0].battlefield_a = vec![unit(None), unit(None)];
        actual.seats[0].battlefield_a = expected.seats[0].battlefield_a.clone();
        expected.seats[0].battlefield_a[0].attachments = vec!["gear-a".into(), "gear-b".into()];
        actual.seats[0].battlefield_a[0].attachments = vec!["gear-a".into()];
        actual.seats[0].battlefield_a[1].attachments = vec!["gear-b".into()];
        let differences = diff(&expected, &actual, 10);
        assert_eq!(differences[0].path, "seats[0].battlefieldA.attachments");
        assert_ne!(
            attachment_diff(
                &expected.seats[0].battlefield_a,
                &actual.seats[0].battlefield_a
            ),
            0
        );

        actual.seats[0].battlefield_a = expected.seats[0].battlefield_a.clone();
        actual.seats[0].battlefield_a[1].concealed = true;
        let differences = diff(&expected, &actual, 10);
        assert_eq!(differences[0].path, "seats[0].battlefieldA");
        assert!(differences[0].actual.contains("(face-down)"));
    }

    #[test]
    fn missing_floating_energy_is_not_an_observed_mismatch() {
        let mut expected = Snapshot::default();
        let mut actual = Snapshot::default();
        actual.seats[0].floating_energy = Some(2);
        assert_eq!(
            observed_energy_diff(&expected.seats[0], &actual.seats[0]),
            0
        );
        assert!(diff(&expected, &actual, 10).is_empty());
        expected.seats[0].floating_energy = Some(0);
        assert_eq!(
            observed_energy_diff(&expected.seats[0], &actual.seats[0]),
            1
        );
        assert_eq!(
            diff(&expected, &actual, 10)[0].path,
            "seats[0].floatingEnergy"
        );
    }

    #[test]
    fn replay_accepts_only_explicit_effective_might() {
        let card = |extra| {
            let mut data = serde_json::json!({"id": "sample", "might": 3, "temporaryMightBuff": 1});
            if let Some(extra) = extra {
                data["effectiveMight"] = serde_json::json!(extra);
            }
            serde_json::from_value::<Card>(data).unwrap()
        };
        assert_eq!(card(None).effective_might, None);
        assert_eq!(card(Some(4)).effective_might, Some(4));
    }
}
