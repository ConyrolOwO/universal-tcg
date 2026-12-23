//! Resolve names against the format catalogue without inspecting either deck.
use super::*;
use tcg_core::observation::OpaqueHandle;
use tcg_ir::vm::{ChoiceKind, ChoiceRequest, Immediate};
use tcg_pack::ArchivedLegalityStatus;

pub(crate) const OP: &str = "restrict_opposing_named_play";

impl DuelObservation<'_> {
    /// The public declaration survives relocation, but belongs to one incarnation.
    pub fn named_card(&self, handle: OpaqueHandle) -> Option<CardDefId> {
        let source = self.observer.resolve_handle(self.world, handle)?;
        self.facts.named_plays.get(&source).map(|&(card, _)| card)
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    fn legal_names(&self, category: u32) -> Vec<u32> {
        let mut seen = std::collections::BTreeSet::new();
        self.pack
            .cards
            .iter()
            .zip(self.pack.legality.cards.iter())
            .enumerate()
            .filter(|(_, (card, row))| {
                crate::has_type(card, category)
                    && matches!(
                        row.status,
                        ArchivedLegalityStatus::Legal
                            | ArchivedLegalityStatus::Limited1
                            | ArchivedLegalityStatus::Limited2
                    )
                    && seen.insert(card.name_key.to_native())
            })
            .map(|(id, _)| id as u32)
            .collect()
    }

    pub(super) fn name_for_play(
        &self,
        origin: Origin,
        args: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        let [Immediate::Text(name), Immediate::Zone(zone)] = args else {
            return Err(VmError::Malformed("expected name category and active zone"));
        };
        let category = self
            .pack
            .strings
            .get(*name as usize)
            .and_then(|s| {
                self.rules
                    .board_catalog
                    .symbol_lookup
                    .get("card_type", s.as_str())
            })
            .ok_or(VmError::InvalidChoice)?;
        let candidates = self.legal_names(category);
        if candidates.is_empty() {
            return Ok(HostStep::Complete(()));
        }
        let mut payload = ResumePayload([0; 64]);
        payload.0[..4].copy_from_slice(&category.to_le_bytes());
        payload.0[4..8].copy_from_slice(&zone.to_le_bytes());
        Ok(HostStep::NeedChoice {
            request: ChoiceRequest {
                player: origin.actor,
                kind: ChoiceKind::Modes { candidates },
            },
            payload,
        })
    }

    pub(super) fn accept_name(
        &mut self,
        origin: Origin,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<()>, VmError> {
        let ChoiceAnswer::Mode(card) = *answer else {
            return Err(VmError::InvalidChoice);
        };
        let category = u32::from_le_bytes(payload.0[..4].try_into().unwrap());
        let zone = u32::from_le_bytes(payload.0[4..8].try_into().unwrap());
        if !self.legal_names(category).contains(&card) {
            return Err(VmError::InvalidChoice);
        }
        if self.world().resolve_entity(origin.source).is_some() {
            self.facts
                .named_plays
                .insert(origin.source, (CardDefId(card), zone));
        }
        Ok(HostStep::Complete(()))
    }
}
