//! Name a tag from the signed catalogue as a permanent enters. The list of
//! options never depends on either player's hand, deck, or hidden cards.
use super::*;
use crate::board_view::printed_list;
use tcg_core::observation::OpaqueHandle;

pub(super) fn catalogue(pack: &ArchivedGamePack) -> Result<Vec<&str>> {
    let mut tags = std::collections::BTreeSet::new();
    for card in pack.cards.iter() {
        tags.extend(printed_list(pack, card, "tags").ok_or(VmError::InvalidChoice)?);
    }
    if tags.is_empty() || tags.len() > usize::from(u16::MAX) {
        return Err(VmError::InvalidChoice.into());
    }
    Ok(tags.into_iter().collect())
}

impl DuelObservation<'_> {
    pub fn named_tag(&self, handle: OpaqueHandle) -> Option<&str> {
        let source = self.observer.resolve_handle(self.world, handle)?;
        self.facts.named_tags.get(&source).map(String::as_str)
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    /// Names are indexed by the public ballot's aux field.
    pub fn legal_tags(&self) -> &[&str] {
        &self.rules.gear_activations.tags
    }

    pub(super) fn tag_chooser(&self, id: ChainId) -> Option<SeatId> {
        let entry = self
            .turn
            .priority()
            .chain()
            .last()
            .filter(|entry| entry.id == id)?;
        let Item::Deployment(item) = &entry.payload else {
            return None;
        };
        self.rules
            .gear_activations
            .requires_tag(item.definition)
            .then_some(entry.controller)
    }

    pub(super) fn enter_with_tag(
        &mut self,
        id: ChainId,
        actor: SeatId,
        index: usize,
    ) -> Result<()> {
        if self.tag_chooser(id) != Some(actor) {
            return Err(BallotError::StaleRequest.into());
        }
        let tag = self
            .legal_tags()
            .get(index)
            .ok_or(BallotError::InvalidOption)?
            .to_string();
        let ChainProgress::CleaningUp {
            entered: Some(entered),
            ..
        } = self.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)?
        else {
            return Err(BallotError::StaleRequest.into());
        };
        self.facts.named_tags.insert(entered.object, tag);
        Ok(())
    }

    pub(super) fn has_named_tag(&self, source: EntityRef, target: EntityRef) -> bool {
        if !self
            .entity_zone(target)
            .is_some_and(|zone| self.is_board_zone(zone))
        {
            return false;
        }
        let Some(tag) = self.facts.named_tags.get(&source) else {
            return false;
        };
        if let Some(id) = pack_symbol(self.pack, "trait", tag) {
            return self.has_trait(target, id) == Some(true);
        }
        self.card_definition(target)
            .and_then(|def| printed_list(self.pack, &self.pack.cards[def.0 as usize], "tags"))
            .is_some_and(|tags| tags.contains(&tag.as_str()))
    }
}
