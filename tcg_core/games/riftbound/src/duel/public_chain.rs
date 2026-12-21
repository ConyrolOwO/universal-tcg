//! Seat-local projection of publicly announced chain items.

use tcg_core::{
    CardDefId, EntityRef, SeatId, ZoneId,
    observation::{OpaqueHandle, entity_visible_to},
};

use super::{CapturedTrigger, Duel, DuelObservation, Item};
use crate::{
    priority::{ChainEntry, ChainId, Window},
    setup::SeatZone,
    spells::SpellChainItem,
};

impl<R: tcg_core::random::RngSource + Clone> Duel<'_, R> {
    /// Certify an exposed rune for equivalence checks during ordinary priority.
    ///
    /// Busy windows and live effect machinery are conservatively excluded.
    /// The check never resolves a hidden target, source, or scheduled capture.
    pub fn can_fold_public_rune(&self, viewer: SeatId, handle: OpaqueHandle) -> bool {
        let Some(view) = self.observe(viewer) else {
            return false;
        };
        let Some(entity) = view.observer.resolve_handle(view.world, handle) else {
            return false;
        };
        if view.public_handle(entity) != Some(handle)
            || view.priority_request().is_none()
            || self.turn.priority().window() != Window::Main(viewer)
            || !view.chain.is_empty()
            || !self.pending_triggers.is_empty()
            || self.resolving.is_some()
            || self.board_resolution.has_pending()
            || self.token_plays.has_pending()
            || !self.runtime_layers.is_empty()
            || !self.turn_effects.ending.is_empty()
            || !self.turn_effects.death_watchers.is_empty()
            || self.reflexive_play.queue.ready_len() != 0
            || self.reflexive_play.queue.delayed_len() != 0
        {
            return false;
        }
        let zone = self.zones().owned(viewer, SeatZone::Runes);
        let Some(card) = zone
            .and_then(|zone| view.cards_in(zone))
            .and_then(|cards| cards.iter().find(|card| card.handle == handle))
        else {
            return false;
        };
        if card.owner != viewer
            || card.controller != viewer
            || self.rules.runes.domain(card.definition).is_none()
            || self.board.printed_keywords(card.definition) != Some(card.keywords)
            || self
                .board
                .derived(view.world, entity)
                .is_none_or(|derived| {
                    derived.keywords != card.keywords
                        || derived.controller != viewer
                        || derived.owner != viewer
                        || derived.restrictions != 0
                })
        {
            return false;
        }

        let effect_view = self.view();
        self.pack.schema.symbols.iter().all(|symbol| {
            let id = symbol.id.to_native();
            let namespace = self.pack.strings[symbol.kind.to_native() as usize].as_str();
            match namespace {
                "counter" => tcg_ir::eval::ExprHost::counter(&effect_view, entity, id)
                    .is_none_or(|amount| amount == 0),
                "relation" => {
                    self.facts.relation_target(id, entity).is_none()
                        && self.facts.related_sources(id, entity).next().is_none()
                        && tcg_ir::eval::ExprHost::associated_zone(&effect_view, id, entity)
                            .is_none()
                }
                _ => true,
            }
        })
    }
}

/// Kind of a publicly announced chain entry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PublicChainItemKind {
    Spell,
    Deployment,
    Activation,
    Trigger,
    Token,
}

/// Public declarations and current seat-local handles for one chain item.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PublicChainItemView {
    pub chain_id: ChainId,
    pub controller: SeatId,
    pub kind: PublicChainItemKind,
    pub physical_handle: Option<OpaqueHandle>,
    pub source_handle: Option<OpaqueHandle>,
    pub declared_card_def: Option<CardDefId>,
    /// Declaration order is preserved, including repeated targets.
    pub target_handles: Vec<OpaqueHandle>,
    pub target_chain_ids: Vec<ChainId>,
    pub target_zone: Option<ZoneId>,
    pub target_player: Option<SeatId>,
    pub is_scoring_trigger: bool,
    pub is_reflexive: bool,
    /// Mode index, or the first declared mode for spells with multiple picks.
    pub selected_mode: Option<u16>,
}

impl DuelObservation<'_> {
    /// The public chain item offered at an index in this seat's current target ballot.
    pub fn candidate_chain_target(&self, candidate_index: usize) -> Option<ChainId> {
        if !self.observer.is_current(self.world)
            || self.candidates()?.get(candidate_index)?.kind != crate::spells::SELECT_CHAIN_SPELL
        {
            return None;
        }
        let id = self.chain_spell?.candidate_chain_target(candidate_index)?;
        self.chain.iter().any(|entry| entry.id == id).then_some(id)
    }

    /// Report copy-token status for a handle in this seat's current observation.
    pub fn is_copied_token(&self, handle: OpaqueHandle) -> bool {
        self.observer
            .resolve_handle(self.world, handle)
            .is_some_and(|entity| {
                self.public_handle(entity) == Some(handle) && self.facts.is_copied_token(entity)
            })
    }

    /// Project the chain from bottom to top for this observation's viewer.
    pub fn public_chain_items(&self) -> Vec<PublicChainItemView> {
        self.chain
            .iter()
            .map(|entry| self.project_chain_entry(entry))
            .collect()
    }

    pub(super) fn public_chain_item(&self, id: ChainId) -> Option<PublicChainItemView> {
        self.chain
            .iter()
            .find(|entry| entry.id == id)
            .map(|entry| self.project_chain_entry(entry))
    }

    pub(super) fn public_handle(&self, entity: EntityRef) -> Option<OpaqueHandle> {
        let visible = entity_visible_to(
            self.world,
            self.board.viewer,
            entity,
            |seat, card, location, zone| {
                if location.zone == self.hidden_reserve {
                    return Some(false);
                }
                self.visibility.for_entity(seat, card, location, zone)
            },
        );
        visible
            .then(|| self.observer.projected_handle(self.world, entity))
            .flatten()
    }

    pub(super) fn public_source(
        &self,
        entity: EntityRef,
    ) -> (Option<OpaqueHandle>, Option<CardDefId>) {
        let handle = self.public_handle(entity);
        let definition = handle.and_then(|_| {
            self.world
                .resolve_entity(entity)
                .map(|state| state.definition)
        });
        (handle, definition)
    }

    pub(super) fn public_trigger_source(
        &self,
        capture: &CapturedTrigger,
    ) -> (Option<OpaqueHandle>, Option<CardDefId>) {
        let source = capture.donor;
        let handle = self.public_handle(source);
        // A moved donor may still be the same allocation in a public zone.
        // Its current face can only establish a definition it actually shows.
        let live_face = if handle.is_some() {
            self.world.resolve_entity(source)
        } else if capture
            .last_known
            .as_deref()
            .is_none_or(|snapshot| self.public_zone(snapshot.location.zone))
        {
            self.world
                .locate(source.entity)
                .filter(|location| self.public_zone(location.zone))
                .and_then(|_| self.world.bind_entity(source.entity))
                .filter(|&active| self.world.same_object(active, source))
                .and_then(|active| self.world.resolve_entity(active))
        } else {
            None
        };
        let live_public =
            live_face.is_some_and(|state| state.definition == capture.donor_definition);
        let last_known_public = capture.last_known.as_deref().is_some_and(|snapshot| {
            snapshot.entity == source
                && self.public_zone(snapshot.location.zone)
                && snapshot.state.definition == capture.donor_definition
        });
        let definition = if live_public || last_known_public {
            Some(capture.donor_definition)
        } else {
            None
        };
        (handle, definition)
    }

    fn public_zone(&self, zone: ZoneId) -> bool {
        zone != self.hidden_reserve
            && self.world.zone(zone).is_some_and(|spec| {
                // The board, battlefield cards, and public seat zones have all
                // seats in their base visibility mask. Private reveals grant
                // handles above without making the underlying zone public.
                let everyone = (1u16 << self.world.seat_count()) - 1;
                u16::from(spec.visible_to.bits()) & everyone == everyone
            })
    }

    fn public_target_handles(&self, declared: &[EntityRef]) -> Vec<OpaqueHandle> {
        declared
            .iter()
            .filter_map(|&target| self.public_handle(target))
            .collect()
    }

    fn project_chain_entry(&self, entry: &ChainEntry<Item>) -> PublicChainItemView {
        let view = |kind| PublicChainItemView {
            chain_id: entry.id,
            controller: entry.controller,
            kind,
            physical_handle: None,
            source_handle: None,
            declared_card_def: None,
            target_handles: Vec::new(),
            target_chain_ids: Vec::new(),
            target_zone: None,
            target_player: None,
            is_scoring_trigger: false,
            is_reflexive: false,
            selected_mode: None,
        };
        // The paid card, activated ability and queued token have already been
        // announced. A trigger's captured donor has no such public guarantee.
        match &entry.payload {
            Item::Spell(spell) => {
                let handle = self.public_handle(spell.paid.source);
                let declared = spell
                    .finalized(entry.id, entry.controller)
                    .expect("every cast spell has a finalized declaration");
                PublicChainItemView {
                    physical_handle: handle,
                    source_handle: handle,
                    declared_card_def: Some(spell.definition),
                    target_handles: self.public_target_handles(declared.declared_objects),
                    target_chain_ids: (0..spell.execution_count())
                        .filter_map(|execution| spell.chain_target(execution))
                        .map(|target| ChainId::from_declaration(target.item()))
                        .collect(),
                    target_zone: spell.preselected_zone(),
                    target_player: spell.declared_player(),
                    selected_mode: spell.paid.modes.first().copied(),
                    ..view(PublicChainItemKind::Spell)
                }
            }
            Item::Deployment(deployment) => {
                let handle = self.public_handle(deployment.paid.source);
                PublicChainItemView {
                    physical_handle: handle,
                    source_handle: handle,
                    declared_card_def: Some(deployment.definition),
                    target_zone: Some(deployment.destination),
                    ..view(PublicChainItemKind::Deployment)
                }
            }
            Item::Activation(activation) => PublicChainItemView {
                source_handle: self.public_handle(activation.paid.source),
                declared_card_def: Some(activation.definition),
                target_handles: self.public_target_handles(&activation.declared),
                target_zone: activation.move_destination,
                ..view(PublicChainItemKind::Activation)
            },
            Item::Trigger { prepared, declared } => {
                let (source_handle, declared_card_def) =
                    self.public_trigger_source(&prepared.capture);
                let scoring_site = prepared.capture.scoring_site();
                PublicChainItemView {
                    source_handle,
                    declared_card_def,
                    target_handles: self.public_target_handles(declared),
                    target_zone: prepared
                        .declared_field()
                        .map(|field| field.zone)
                        .or(prepared.move_destination)
                        .or(scoring_site),
                    target_player: prepared.player_target(),
                    is_scoring_trigger: scoring_site.is_some(),
                    is_reflexive: prepared.capture.is_reflexive(),
                    selected_mode: prepared.selected_mode(),
                    ..view(PublicChainItemKind::Trigger)
                }
            }
            Item::Token(token) => PublicChainItemView {
                physical_handle: self.public_handle(token.object),
                declared_card_def: Some(token.definition),
                target_chain_ids: vec![token.producer()],
                target_zone: Some(token.destination),
                ..view(PublicChainItemKind::Token)
            },
        }
    }
}
