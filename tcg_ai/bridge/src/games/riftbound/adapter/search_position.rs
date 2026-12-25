//! Owned public-only search forks that advance through the live slot adapter.

use std::collections::BTreeMap;

use tcg_riftbound::duel::{DeterminizationDeck, DuelRules};

use super::{
    Arc, BridgeAction, CARD_ID_OFFSET, CardDefId, ChoiceSchema, FoldingConfig, HashSet, LoadedDeck,
    LoadedPack, MAX_HISTORY, OPP_BELIEF_SLOTS, OppTrackerAlignment, PublicHistoryEvent,
    PublicObsFrame, RiftboundEnvPoolCore, RiftboundEnvSlot, SeatId, StepStatus,
    extract_choice_info, forced_action, step_single_slot,
};

/// Cloneable game position with an independent search session and public history.
#[derive(Clone)]
pub struct SearchPosition {
    slot: RiftboundEnvSlot,
    actor: SeatId,
    pack: &'static LoadedPack,
    rules: Arc<DuelRules<'static>>,
    decks: Arc<[LoadedDeck]>,
    folding: FoldingConfig,
    max_decisions: u32,
    sampled: bool,
}

impl RiftboundEnvPoolCore {
    /// Snapshot active roots without borrowing or mutating the live slots during search.
    pub fn search_positions(&self, slot_ids: &[usize]) -> Result<Vec<SearchPosition>, String> {
        if self.enable_privileged {
            return Err("MCTS requires enable_privileged=False".into());
        }
        if slot_ids.iter().copied().collect::<HashSet<_>>().len() != slot_ids.len() {
            return Err("duplicate slot ID in MCTS roots".into());
        }
        slot_ids
            .iter()
            .map(|&id| {
                let live = self
                    .slots
                    .get(id)
                    .ok_or_else(|| format!("slot index out of range: {id}"))?;
                if live.opening.is_some() {
                    return Err(format!(
                        "slot {id} is in opening mulligan; use direct policy instead of MCTS"
                    ));
                }
                let (Some(session), Some(request), false) =
                    (&live.session, live.pending, live.done)
                else {
                    return Err(format!("slot {id} has no active search decision"));
                };
                let mut slot = RiftboundEnvSlot::new_empty(id);
                slot.deck_indices = live.deck_indices;
                slot.starting_seat = live.starting_seat;
                slot.session = Some(session.clone());
                slot.pending = Some(request);
                slot.cand_to_native.clone_from(&live.cand_to_native);
                slot.done = false;
                slot.total_decisions = live.total_decisions;
                slot.public_frame.clone_from(&live.public_frame);
                slot.history.extend(
                    live.history[live.history.len().saturating_sub(MAX_HISTORY)..]
                        .iter()
                        .map(|event| PublicHistoryEvent {
                            // A simulated opponent may see only the shared identity of an
                            // action from the real history. Later simulated events carry
                            // the new world's actor-visible identities.
                            actor_card_def_idx: if event.actor_seat == request.actor.index() {
                                event.actor_card_def_idx
                            } else {
                                event.public_card_def_idx
                            },
                            ..*event
                        }),
                );
                Ok(SearchPosition {
                    slot,
                    actor: request.actor,
                    pack: self.pack,
                    rules: Arc::clone(&self.rules),
                    decks: Arc::clone(&self.decks),
                    folding: FoldingConfig {
                        record_trace: false,
                        ..self.folding
                    },
                    max_decisions: self.max_decisions_per_game,
                    sampled: false,
                })
            })
            .collect()
    }
}

impl SearchPosition {
    pub fn slot_id(&self) -> usize {
        self.slot.slot_id
    }

    pub fn actor(&self) -> SeatId {
        self.actor
    }

    fn belief_alignment(&self) -> OppTrackerAlignment {
        std::array::from_fn(|index| {
            self.slot.public_frame.deck_tracker_card_id[index + OPP_BELIEF_SLOTS]
                .checked_sub(CARD_ID_OFFSET)
                .map(|definition| CardDefId(u32::from(definition)))
        })
    }

    /// Read the cached frame from the shared public encoder after advancing this fork.
    pub fn encode(&self) -> (PublicObsFrame, OppTrackerAlignment) {
        (self.slot.public_frame.clone(), self.belief_alignment())
    }

    pub fn determinized(&self, belief: &[f32], floor: f32, seed: u64) -> Result<Self, String> {
        let Some(session) = &self.slot.session else {
            return Err("cannot determinize a missing session".into());
        };
        let decklists = self.slot.deck_indices.map(|i| {
            let deck = &self.decks[i];
            DeterminizationDeck {
                main: &deck.main_counts,
                runes: &deck.rune_counts,
                battlefields: &deck.battlefield_counts,
            }
        });
        let weights: BTreeMap<_, _> = self
            .belief_alignment()
            .into_iter()
            .zip(belief.iter().copied())
            .filter_map(|(definition, weight)| Some((definition?, weight)))
            .collect();
        let session = session
            .determinize_for_seat(self.actor, decklists, &weights, floor, seed)
            .map_err(|err| format!("determinization failed: {err:?}"))?;
        let mut position = self.clone();
        position.slot.session = Some(session);
        position.sampled = true;
        Ok(position)
    }

    pub fn apply(&mut self, action: &BridgeAction) -> StepStatus {
        if !self.sampled {
            return StepStatus {
                done: true,
                error: Some("search requires a determinized position".into()),
                ..StepStatus::default()
            };
        }
        let status = step_single_slot(
            &mut self.slot,
            self.pack,
            &self.rules,
            &self.decks,
            action,
            self.folding,
            false,
            self.max_decisions,
        );
        if let Some(request) = self.slot.pending {
            self.actor = request.actor;
        }
        status
    }

    pub fn set_prefix_legality(&self, prefix: &[u16]) -> Result<(Vec<bool>, bool), String> {
        Ok(self.slot.set_prefix_legality(prefix))
    }

    pub fn forced_action(&self) -> Option<BridgeAction> {
        if self.slot.public_frame.choice_meta.schema_kind == 0 {
            return (self.slot.cand_to_native.len() == 1).then_some(BridgeAction::Option(0));
        }
        forced_action(self.slot.session.as_ref()?, self.slot.pending?)
    }

    /// Return the native kind associated with a published candidate index.
    pub fn candidate_kind(&self, index: usize) -> Option<u16> {
        let native = usize::from(*self.slot.cand_to_native.get(index)?);
        let request = self.slot.pending?;
        let view = self.slot.session.as_ref()?.observe(request.actor)?;
        Some(view.candidates()?.get(native)?.kind)
    }

    pub fn accepts_action(&self, action: &BridgeAction) -> bool {
        let (Some(session), Some(request)) = (&self.slot.session, self.slot.pending) else {
            return false;
        };
        let Some(view) = session.observe(request.actor) else {
            return false;
        };
        let (schema, _) = extract_choice_info(&view, Some(request));
        match (schema, action) {
            (ChoiceSchema::Option, BridgeAction::Option(index)) => {
                usize::from(*index) < self.slot.cand_to_native.len()
            }
            (ChoiceSchema::Set { .. }, BridgeAction::Set(items))
            | (ChoiceSchema::Ordered { .. }, BridgeAction::Ordered(items)) => {
                self.slot.set_prefix_legality(items).1
            }
            (ChoiceSchema::Allocate { .. }, BridgeAction::Allocate(items)) => {
                schema.accepts_allocation(&self.slot.cand_to_native, items)
            }
            _ => false,
        }
    }
}
