//! Rebuild the recorded opening inside the frozen Rust kernel with a scripted
//! RNG tape, then expose the authoritative state for differential comparison.

use tcg_core::{
    SeatId,
    random::{RngError, RngSource},
};
use tcg_riftbound::{
    duel::Duel,
    setup::{Opening, OpeningProgress, PreparedOpening, SeatZone},
};

use riftatlas_import::pack_index::CardIndex;
use riftatlas_import::recon::Reconstruction;

/// Deterministic tape RNG: returns scripted words, then saturates at `u64::MAX`
/// (which yields the top index for any small range and never triggers the
/// Lemire rejection loop).
#[derive(Clone, Debug)]
pub struct TapeRng {
    tape: Vec<u64>,
    cursor: usize,
    /// Shared word counter so callers can observe consumption across clones.
    calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl TapeRng {
    pub fn new(tape: Vec<u64>) -> Self {
        Self {
            tape,
            cursor: 0,
            calls: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        }
    }

    pub fn cursor(&self) -> usize {
        self.cursor
    }
}

impl RngSource for TapeRng {
    fn next_u64(&mut self) -> Result<u64, RngError> {
        self.calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let word = self.tape.get(self.cursor).copied().unwrap_or(u64::MAX);
        self.cursor += 1;
        Ok(word)
    }
}

#[derive(Clone, Debug)]
pub struct MulliganReceipt {
    pub seat: u8,
    pub request_id: u32,
    pub selected_handles: usize,
    pub planned_count: usize,
    /// Kernel deck order (top-first) tail after this submission, per seat.
    pub kernel_deck_tail: [Vec<String>; 2],
}

pub fn start_opening(
    pack: &'static tcg_pack::PackView<'static>,
    reconstruction: &Reconstruction,
) -> Result<Opening<TapeRng>, String> {
    start_opening_tracked(pack, reconstruction).map(|(opening, _)| opening)
}

/// Start the opening and return the shared word counter for RNG accounting.
pub fn start_opening_tracked(
    pack: &'static tcg_pack::PackView<'static>,
    reconstruction: &Reconstruction,
) -> Result<
    (
        Opening<TapeRng>,
        std::sync::Arc<std::sync::atomic::AtomicUsize>,
    ),
    String,
> {
    let prepared = PreparedOpening::new(pack, reconstruction.deck_specs())
        .map_err(|error| format!("prepared opening: {error}"))?;
    let first = SeatId::new(reconstruction.first_seat)
        .ok_or_else(|| format!("invalid first seat {}", reconstruction.first_seat))?;
    let rng = TapeRng::new(reconstruction.rng_tape.clone());
    let calls = rng.calls.clone();
    let opening = prepared
        .start(Some(first), rng)
        .map_err(|error| format!("opening start: {error}"))?;
    Ok((opening, calls))
}

/// Submit the recorded mulligan selections in the kernel's mandated order
/// (first player first). The kernel asks both seats even for a 0-card mulligan.
pub fn submit_mulligans(
    reconstruction: &Reconstruction,
    index: &CardIndex<'_>,
    opening: &mut Opening<TapeRng>,
) -> Result<Vec<MulliganReceipt>, String> {
    let mut receipts = Vec::new();
    for &seat in &reconstruction.mulligan_order {
        let plan = &reconstruction.seats[usize::from(seat)].mulligan;
        // Physical copy identity matters: the kernel's ballot is in hand member
        // order, which we injected as the recorded opening-hand order. Select the
        // exact positions of the planned cards so duplicate copies are not mixed.
        let hand = &reconstruction.seats[usize::from(seat)].hand;
        let selected_positions: Vec<usize> = hand
            .iter()
            .enumerate()
            .filter(|(_, card)| plan.selected_ids.contains(&card.id))
            .map(|(position, _)| position)
            .collect();
        if selected_positions.len() != plan.selected_ids.len() {
            return Err(format!(
                "seat {seat} planned {} mulligan cards but only {} are in the opening hand",
                plan.selected_ids.len(),
                selected_positions.len()
            ));
        }
        let (actor, request_id) = match opening.advance() {
            OpeningProgress::Mulligan { actor, request_id } => (actor, request_id),
            other => {
                return Err(format!(
                    "kernel advanced past mulligan for seat {seat}: {other:?}"
                ));
            }
        };
        if actor.index() != seat {
            return Err(format!(
                "kernel mulligan actor is seat {} but reconstruction expects seat {seat}",
                actor.index()
            ));
        }
        let view = opening
            .observe(actor)
            .ok_or_else(|| format!("no opening observation for seat {seat}"))?;
        let hand_zone = opening
            .zones()
            .owned(actor, SeatZone::Hand)
            .ok_or_else(|| format!("no hand zone for seat {seat}"))?;
        let observed = view
            .cards_in(hand_zone)
            .ok_or_else(|| format!("hand zone is not visible for seat {seat}"))?;
        let candidates = view.candidates().unwrap_or(&[]);
        let mut handles = Vec::with_capacity(selected_positions.len());
        for position in &selected_positions {
            let card = observed.get(*position).ok_or_else(|| {
                format!("seat {seat} planned mulligan position {position} is outside the real hand")
            })?;
            let handle = candidates
                .get(*position)
                .and_then(|candidate| candidate.subject)
                .unwrap_or(card.handle);
            handles.push(handle);
        }
        let _ = index;
        opening
            .submit_mulligan(actor, request_id, &handles)
            .map_err(|error| format!("submit mulligan seat {seat}: {error}"))?;
        let snapshot = crate::snapshot::Snapshot::from_kernel(
            opening.world(),
            opening.zones(),
            index,
            None::<&Duel<'_, TapeRng>>,
            None,
        );
        let kernel_deck_tail = snapshot.seats.each_ref().map(|seat_state| {
            let deck = &seat_state.deck;
            deck[deck.len().saturating_sub(3)..].to_vec()
        });
        receipts.push(MulliganReceipt {
            seat,
            request_id,
            selected_handles: handles.len(),
            planned_count: plan.count,
            kernel_deck_tail,
        });
    }
    Ok(receipts)
}

/// Finish the (recorded) empty beginning step and hand the world to the duel.
pub fn finish_beginning(
    pack: &'static tcg_pack::PackView<'static>,
    opening: Opening<TapeRng>,
) -> Result<Duel<'static, TapeRng>, String> {
    let mut opening = opening;
    opening
        .finish_empty_beginning()
        .map_err(|error| format!("finish empty beginning: {error}"))?;
    let entry = opening
        .into_first_main()
        .ok_or_else(|| "opening did not reach the first main phase".to_string())?;
    Duel::from_opening(pack, entry).map_err(|error| format!("build duel: {error}"))
}

#[cfg(test)]
mod tests {
    use tcg_core::random::{ScriptedRng, shuffle, uniform_below};

    #[test]
    fn zero_word_two_choice_is_zero() {
        let mut rng = ScriptedRng::new(&[0]);
        assert_eq!(uniform_below(&mut rng, 2), Ok(0));
    }

    #[test]
    fn max_word_reverses_two_choice() {
        let mut rng = ScriptedRng::new(&[u64::MAX]);
        assert_eq!(uniform_below(&mut rng, 2), Ok(1));
    }

    #[test]
    fn max_words_keep_deck_order() {
        let mut values: Vec<u32> = (0..39).collect();
        let original = values.clone();
        let tape = vec![u64::MAX; 64];
        let mut rng = ScriptedRng::new(&tape);
        shuffle(&mut values, &mut rng).unwrap();
        assert_eq!(values, original);
    }

    #[test]
    fn max_word_selects_last_of_three() {
        let mut rng = ScriptedRng::new(&[u64::MAX]);
        assert_eq!(uniform_below(&mut rng, 3), Ok(2));
    }
}
