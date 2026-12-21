//! Text rendering of a seat's observation and its own legal ballot.

use std::collections::{HashMap, HashSet};

use serde_json::{Value, json};
use tcg_core::{
    EntityRef,
    observation::{ObservedCard, OpaqueHandle},
};
use tcg_ir::eval::ExprHost;
use tcg_riftbound::{
    deployment::OptionalDeploymentAnswer,
    duel::{InformationEvent, PublicChainItemKind, PublicPromptContext},
    hidden::HiddenBackHandle,
    predict::PredictActionKind,
    setup::READY,
    spells::{
        SELECT_CHAIN_SPELL, SELECT_ORDERED_DESTINATION, SPELL_CHOOSE_ZONE, SPELL_REPEAT_PAY_ACTION,
        SPELL_REPEAT_SKIP_ACTION, SPELL_TARGET_ACTION,
    },
    triggers::{target_ballot::TriggerActionKind, zone_ballot::CHOOSE_ZONE},
    turn::EXHAUSTED,
};

use super::*;

#[cfg(test)]
#[path = "disclosure_tests.rs"]
mod disclosure_tests;

const SPLIT_AMOUNT: u16 = 0x285;
const OVERFLOW_AMOUNT: u16 = 0x348;
const CHOOSE_REPLAY_DESTINATION: u16 = 0x27f;
const TOKEN_DESTINATION_ACTION: u16 = 261;

impl RiftboundEnvPoolCore {
    /// Describe an active slot using only the current actor's projected information.
    pub fn describe_public_slot(&self, slot_id: usize) -> Result<String, String> {
        self.describe_public_slot_for(slot_id, None)
    }

    /// Project a single seat. Missing or out-of-range seats follow the current actor.
    pub fn describe_public_slot_for(
        &self,
        slot_id: usize,
        viewer_override: Option<usize>,
    ) -> Result<String, String> {
        let slot = self
            .slots
            .get(slot_id)
            .ok_or_else(|| format!("slot index out of range: {slot_id}"))?;
        let seats = [SeatId::new(0).unwrap(), SeatId::new(1).unwrap()];
        let viewer_override = viewer_override.and_then(|index| seats.get(index).copied());
        if let (Some(opening), Some((actor, request_id))) = (&slot.opening, slot.pending_mulligan) {
            // The opening renderer uses its first seat for both observe() and
            // active_seat. Observe as the viewer, then restore the real actor.
            let viewer = viewer_override.unwrap_or(actor);
            let text = super::opening::describe_opening_slot(
                slot,
                self.pack,
                opening,
                (viewer, request_id),
            )?;
            let mut description: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
            description["viewer_seat"] = json!(viewer.index());
            description["active_seat"] = json!(actor.index());
            description["information_events"] = json!([]);
            description["known_deck_positions"] = json!([]);
            for index in 0..seats.len() {
                description["zones"][index]["visible_hand"] = json!([]);
            }
            if viewer != actor {
                description["request_id"] = Value::Null;
                description["choice_schema"] = Value::Null;
                description["candidates"] = json!([]);
                description["set_prefix_legality"] = Value::Null;
                description["prompt_context"] = Value::Null;
            }
            return Ok(description.to_string());
        }
        let session = slot.session.as_ref().ok_or("slot not initialized")?;
        let duel = session.duel();
        let pending = slot.pending.filter(|_| !slot.done);
        let viewer = viewer_override
            .unwrap_or_else(|| pending.map_or_else(|| duel.turn().active(), |req| req.actor));
        let request = pending.filter(|req| req.actor == viewer);
        let view = session
            .observe(viewer)
            .ok_or("public observation unavailable")?;
        let zones = duel.zones();
        let pack = self.pack;
        let mut labels = HashMap::new();
        for seat in seats {
            for (kind, label) in [
                (SeatZone::Hand, "hand"),
                (SeatZone::Deck, "deck"),
                (SeatZone::Base, "base"),
                (SeatZone::Runes, "runes"),
                (SeatZone::Trash, "discard"),
                (SeatZone::Banish, "banish"),
                (SeatZone::Champion, "champion"),
                (SeatZone::Legend, "legend"),
                (SeatZone::Chain, "chain"),
            ] {
                if let Some(zone) = zones.owned(seat, kind) {
                    labels.insert(zone, format!("S{} {label}", seat.index()));
                }
            }
        }
        let battlefields = duel
            .battlefield_control()
            .iter()
            .map(|field| {
                let face = duel
                    .battlefield_sources()
                    .find(|source| source.site == field.site)
                    .and_then(|source| {
                        view.cards_in(zones.battlefield_cards)?.iter().find(|card| {
                            duel.visible_choice_entity(viewer, card.handle) == Some(source.card)
                        })
                    });
                let name = face.map_or_else(
                    || format!("battlefield {}", field.site.0),
                    |card| card_name(pack, card.definition).to_owned(),
                );
                labels.insert(field.site, name.clone());
                json!({
                    "zone_id": field.site.0,
                    "name": name,
                    "card_id": face.map(|card| card_slug(pack, card.definition)),
                    "handle": face.map(|card| card.handle.get()),
                    "controller": field.controller.map(SeatId::index),
                    "scored": seats.map(|seat| duel.turn().scores().has_scored(seat, field.site).unwrap_or(false)),
                })
            })
            .collect::<Vec<_>>();

        // Only hands and deck candidates projected to this viewer may resolve.
        let visible = PublicCards::new(duel, &view, viewer, pack, request, &labels);
        let resources = seats.map(|seat| {
            let value = public_resource_summary(duel, pack, zones, &view, seat);
            json!({
                "seat": seat.index(), "energy": value.energy, "power": value.power,
                "wild_power": value.wild_power, "rune_totals": value.rune_totals,
                "ready_runes": value.ready_runes,
                "power_spell": value.power_spell, "power_gear": value.power_gear,
                "energy_showdown": value.energy_showdown,
            })
        });
        let seat_zones = seats.map(|seat| {
            let count = |kind| {
                zones
                    .owned(seat, kind)
                    .and_then(|zone| view.zone_total(zone))
            };
            let visible_hand = if seat != viewer {
                visible.zone_cards(&view, zones.owned(seat, SeatZone::Hand), false)
            } else {
                Vec::new()
            };
            json!({
                "seat": seat.index(),
                "hand_count": count(SeatZone::Hand),
                "visible_hand": visible_hand,
                "deck_count": count(SeatZone::Deck),
                "rune_deck_count": count(SeatZone::RuneDeck),
                "discard": visible.zone_cards(&view, zones.owned(seat, SeatZone::Trash), false),
                "banish": visible.zone_cards(&view, zones.owned(seat, SeatZone::Banish), false),
                "legend": visible.zone_cards(&view, zones.owned(seat, SeatZone::Legend), false),
                "champion": visible.zone_cards(&view, zones.owned(seat, SeatZone::Champion), false),
                "runes": visible.zone_cards(&view, zones.owned(seat, SeatZone::Runes), false),
            })
        });
        let hand = visible.zone_cards(&view, zones.owned(viewer, SeatZone::Hand), false);
        let mut board: Vec<_> = duel
            .battlefield_control()
            .iter()
            .map(|field| field.site)
            .chain(
                seats
                    .into_iter()
                    .filter_map(|seat| zones.owned(seat, SeatZone::Base)),
            )
            .flat_map(|zone| visible.zone_cards(&view, Some(zone), true))
            .collect();
        // Preserve the same public back identity before, during and after a grant.
        board.extend(view.hidden_cards_with_faces().map(|observed| {
            let back = observed.back;
            let handle = match back.handle {
                HiddenBackHandle::Prior(handle) => format!("back:prior:{}", handle.get()),
                HiddenBackHandle::Placed(handle) => format!("back:placed:{handle}"),
            };
            let mut card = observed.face.map_or_else(
                || json!({"name": "hidden_back"}),
                |def| describe_face(pack, def),
            );
            card["hidden_back"] = json!(true);
            card["revealed_to_viewer"] = json!(observed.face.is_some());
            card["handle"] = json!(handle);
            card["owner"] = json!(back.actor.index());
            card["controller"] = json!(back.actor.index());
            card["zone_id"] = json!(back.site.0);
            card["zone"] = json!(labels.get(&back.site));
            card
        }));
        // Own facedown cards retain their action handles and the host site's label.
        let extra = zones.additional_battlefield(duel.world());
        board.extend(
            zones
                .fields
                .into_iter()
                .zip(zones.concealed)
                .chain(extra.map(|site| (site, ZoneId(site.0 + 1))))
                .flat_map(|(site, concealed)| {
                    view.cards_in(concealed)
                        .unwrap_or_default()
                        .iter()
                        .filter(|card| card.controller == viewer)
                        .map(move |card| (site, card))
                })
                .map(|(site, card)| {
                    let mut face = visible.describe(card, false);
                    face["hidden_back"] = json!(true);
                    face["revealed_to_viewer"] = json!(true);
                    face["zone_id"] = json!(site.0);
                    face["zone"] = json!(labels.get(&site));
                    face
                }),
        );

        let information_events = view
            .information_events()
            .enumerate()
            .map(|(seq, event)| describe_information_event(pack, seq, event))
            .collect::<Vec<_>>();
        let known_deck_positions = view
            .known_deck_positions()
            .into_iter()
            .filter_map(|p| {
                let card = view
                    .cards_in(p.zone)?
                    .iter()
                    .find(|c| c.handle == p.handle)?;
                let mut face = describe_face(pack, card.definition);
                face["seat"] = json!(card.owner.index());
                face["slot"] = json!(p.slot);
                Some(face)
            })
            .collect::<Vec<_>>();

        let priority = duel.turn().priority();
        let chain = view
            .public_chain_items()
            .into_iter()
            .map(|item| {
                let targets: Vec<_> = item
                    .target_handles
                    .into_iter()
                    .map(|handle| visible.reference(Some(handle)))
                    .collect();
                let kind = match item.kind {
                    PublicChainItemKind::Spell => "spell",
                    PublicChainItemKind::Deployment => "deployment",
                    PublicChainItemKind::Activation => "activation",
                    PublicChainItemKind::Trigger => "trigger",
                    PublicChainItemKind::Token => "token",
                };
                json!({
                    "id": item.chain_id.get(), "controller": item.controller.index(),
                    "kind": kind,
                    "source": visible.reference(item.source_handle.or(item.physical_handle)),
                    "name": item.declared_card_def.map(|def| card_name(pack, def)),
                    "card_id": item.declared_card_def.map(|def| card_slug(pack, def)),
                    "targets": targets,
                    "target_chain_ids": item.target_chain_ids.into_iter().map(|id| id.get()).collect::<Vec<_>>(),
                    "target_zone": item.target_zone.map(|zone| zone.0),
                    "target_zone_name": item.target_zone.and_then(|zone| labels.get(&zone)),
                    "target_player": item.target_player.map(SeatId::index),
                    "is_scoring_trigger": item.is_scoring_trigger,
                    "is_reflexive": item.is_reflexive,
                    "selected_mode": item.selected_mode,
                })
            })
            .collect::<Vec<_>>();
        let recent_history = slot.history.iter().rev().take(MAX_HISTORY).rev().map(|event| {
            let card = event.public_card_def_idx.checked_sub(CARD_ID_OFFSET)
                .map(|id| CardDefId(u32::from(id)));
            // The numeric code would also disclose the other player's private Predict decision.
            let private_predict = event.actor_seat != viewer.index()
                && [PredictActionKind::Keep as u16, PredictActionKind::Recycle as u16]
                    .contains(&event.action_kind);
            json!({
                "turn": event.turn, "actor_seat": event.actor_seat, "phase_code": event.phase_code,
                "action_kind": action_name(event.action_kind),
                "kind_code": (!private_predict).then_some(event.action_kind),
                "card_id": card.map(|def| card_slug(pack, def)),
                "name": card.map(|def| card_name(pack, def)),
                "energy": card.is_some().then_some(event.energy_cost),
            })
        }).collect::<Vec<_>>();
        let (schema, candidates, prefix) = request.map_or_else(
            || (Value::Null, Vec::new(), Value::Null),
            |req| describe_ballot(slot, &view, req, &visible),
        );
        let prompt_context = request
            .and_then(|_| session.public_prompt_context(viewer))
            .map(|context| describe_prompt(&visible, context));
        let showdown = priority.showdown().map(|value| {
            json!({
                "zone_id": value.battlefield.0,
                "zone": labels.get(&value.battlefield),
                "attacker": value.attacker.index(),
                "focus": value.focus.map(SeatId::index),
            })
        });
        Ok(json!({
            "done": slot.done, "winner_seat": slot.winner_seat,
            "active_seat": pending.map(|req| req.actor.index()),
            "viewer_seat": viewer.index(),
            "request_id": request.map(|req| req.request.get()),
            "turn_seat": view.active.index(), "turn": view.turn, "phase": format!("{:?}", view.phase),
            "window": format!("{:?}", priority.window()),
            "priority_seat": view.priority.map(SeatId::index),
            "starting_seat": slot.starting_seat.map(SeatId::index),
            "total_decisions": slot.total_decisions,
            "scores": view.points, "resources": resources, "zones": seat_zones, "hand": hand,
            "board": board, "battlefields": battlefields, "chain": chain,
            "information_events": information_events, "known_deck_positions": known_deck_positions,
            "showdown": showdown, "recent_history": recent_history,
            "choice_schema": schema, "prompt_context": prompt_context,
            "candidates": candidates, "set_prefix_legality": prefix,
        }).to_string())
    }

    /// Validate a public ballot action without submitting or advancing the live session.
    pub fn validate_public_action(
        &self,
        slot_id: usize,
        action: &BridgeAction,
    ) -> Result<(), String> {
        let slot = self
            .slots
            .get(slot_id)
            .ok_or_else(|| format!("slot index out of range: {slot_id}"))?;
        if !slot.done && slot.pending_mulligan.is_some() {
            let valid = matches!(
                action,
                BridgeAction::Set(indices) if slot.set_prefix_legality(indices).1
            );
            return valid.then_some(()).ok_or_else(|| {
                format!(
                    "action is outside the opening mulligan Set ballot ({} candidates)",
                    slot.cand_to_native.len()
                )
            });
        }
        let (Some(session), Some(request)) = (&slot.session, slot.pending.filter(|_| !slot.done))
        else {
            return Err("slot has no active request".into());
        };
        let view = session
            .observe(request.actor)
            .ok_or("public observation unavailable")?;
        let (schema, _) = extract_choice_info(&view, Some(request));
        let count = slot.cand_to_native.len();
        let valid = match (schema, action) {
            (ChoiceSchema::Option, BridgeAction::Option(index)) => usize::from(*index) < count,
            (ChoiceSchema::Option, BridgeAction::Amount(value)) => {
                let candidates = view.candidates().unwrap_or_default();
                let mut amounts = slot
                    .cand_to_native
                    .iter()
                    .filter_map(|&index| candidates.get(usize::from(index)))
                    .filter(|c| is_amount(c.kind));
                amounts.any(|c| u32::from(c.aux) == *value)
            }
            (ChoiceSchema::Set { .. }, BridgeAction::Set(indices))
            | (ChoiceSchema::Ordered { .. }, BridgeAction::Ordered(indices)) => {
                slot.set_prefix_legality(indices).1
            }
            (ChoiceSchema::Allocate { .. }, BridgeAction::Allocate(pairs)) => {
                schema.accepts_allocation(&slot.cand_to_native, pairs)
            }
            _ => false,
        };
        valid.then_some(()).ok_or_else(|| {
            format!("action is outside the current {schema:?} ballot ({count} candidates)")
        })
    }
}

fn describe_information_event(pack: &LoadedPack, seq: usize, event: &InformationEvent) -> Value {
    match event {
        InformationEvent::HandRevealed(e) => json!({
            "seq": seq, "kind": "hand_revealed", "item_id": e.item.get(),
            "player": e.player.index(),
            "cards": e.cards.iter().map(|&def| describe_face(pack, def)).collect::<Vec<_>>(),
        }),
        InformationEvent::HandRevealEnded(e) => json!({
            "seq": seq, "kind": "hand_reveal_ended", "item_id": e.item.get(),
            "player": e.player.index(),
        }),
        InformationEvent::FacedownViewingGranted(e) => json!({
            "seq": seq, "kind": "facedown_viewing_granted", "viewer": e.viewer.index(),
            "player": e.player.index(), "turn": e.turn,
        }),
        InformationEvent::DeckTopRevealed { item, player, card }
        | InformationEvent::InspectedDeckCardRevealed { item, player, card } => {
            let kind = if matches!(event, InformationEvent::DeckTopRevealed { .. }) {
                "deck_top_revealed"
            } else {
                "inspected_deck_card_revealed"
            };
            json!({
                "seq": seq, "kind": kind, "item_id": item.get(), "player": player.index(),
                "card": describe_face(pack, *card),
            })
        }
    }
}

fn describe_prompt<R: RngSource + Clone>(
    visible: &PublicCards<'_, R>,
    context: PublicPromptContext,
) -> Value {
    json!({
        "source": visible.reference(context.source_handle),
        "source_chain_id": context.source_chain_id.map(|id| id.get()),
        "name": context.source_card_def.map(|def| card_name(visible.pack, def)),
        "card_id": context.source_card_def.map(|def| card_slug(visible.pack, def)),
        "target_zone": context.target_zone.map(|zone| zone.0),
        "target_zone_name": context.target_zone.and_then(|zone| visible.labels.get(&zone)),
        "already_selected_targets": context.already_selected_handles.into_iter()
            .map(|handle| visible.reference(Some(handle))).collect::<Vec<_>>(),
        "is_trigger_choice": context.is_trigger_choice,
        "is_effect_resolution": context.is_effect_resolution,
    })
}

struct PublicCards<'a, R> {
    duel: &'a Duel<'static, R>,
    pack: &'a LoadedPack,
    viewer: SeatId,
    labels: &'a HashMap<ZoneId, String>,
    by_handle: HashMap<OpaqueHandle, &'a ObservedCard>,
    by_object: HashMap<EntityRef, &'a ObservedCard>,
}

impl<'a, R: RngSource + Clone> PublicCards<'a, R> {
    fn new(
        duel: &'a Duel<'static, R>,
        view: &DuelObservation<'a>,
        viewer: SeatId,
        pack: &'a LoadedPack,
        request: Option<SessionRequest>,
        labels: &'a HashMap<ZoneId, String>,
    ) -> Self {
        let zones = duel.zones();
        let seats = [SeatId::new(0).unwrap(), SeatId::new(1).unwrap()];
        let mut public = seats
            .into_iter()
            .flat_map(|seat| {
                [
                    SeatZone::Hand,
                    SeatZone::Base,
                    SeatZone::Runes,
                    SeatZone::Legend,
                    SeatZone::Champion,
                    SeatZone::Trash,
                    SeatZone::Banish,
                    SeatZone::Chain,
                ]
                .into_iter()
                .filter_map(move |kind| zones.owned(seat, kind))
            })
            .chain(duel.battlefield_control().iter().map(|field| field.site))
            .chain([zones.battlefield_cards])
            .chain(zones.concealed)
            .chain(
                zones
                    .additional_battlefield(duel.world())
                    .map(|site| ZoneId(site.0 + 1)),
            )
            .filter_map(|zone| view.cards_in(zone))
            .flatten()
            .map(|card| (card.handle, card))
            .collect::<HashMap<_, _>>();
        if request.is_some() {
            // A special ballot can name a card inspected by its actor, but does
            // not authorize listing deck cards or sampling the unseen order.
            let candidate_handles = view
                .candidates()
                .unwrap_or_default()
                .iter()
                .flat_map(|candidate| [candidate.subject, candidate.target])
                .flatten()
                .collect::<HashSet<_>>();
            if let Some(cards) = zones
                .owned(viewer, SeatZone::Deck)
                .and_then(|zone| view.cards_in(zone))
            {
                public.extend(
                    cards
                        .iter()
                        .filter(|card| candidate_handles.contains(&card.handle))
                        .map(|card| (card.handle, card)),
                );
            }
        }
        let by_object = public
            .iter()
            .filter_map(|(&handle, &card)| {
                duel.visible_choice_entity(viewer, handle)
                    .map(|object| (object, card))
            })
            .collect();
        Self {
            duel,
            pack,
            viewer,
            labels,
            by_handle: public,
            by_object,
        }
    }

    fn reference(&self, handle: Option<OpaqueHandle>) -> Value {
        handle.map_or(Value::Null, |handle| {
            self.by_handle.get(&handle).map_or_else(
                || json!({"handle": handle.get()}),
                |card| json!({
                    "handle": handle.get(), "card_id": card_slug(self.pack, card.definition),
                    "name": card_name(self.pack, card.definition), "zone_id": card.anchor.zone.0,
                    "zone": self.labels.get(&card.anchor.zone),
                }),
            )
        })
    }

    fn zone_cards(
        &self,
        view: &DuelObservation<'_>,
        zone: Option<ZoneId>,
        on_board: bool,
    ) -> Vec<Value> {
        zone.and_then(|zone| view.cards_in(zone))
            .unwrap_or_default()
            .iter()
            .map(|card| self.describe(card, on_board))
            .collect()
    }

    fn describe(&self, card: &ObservedCard, on_board: bool) -> Value {
        let metadata = self.pack.quick_meta(card.definition);
        let keywords = symbol_names(self.pack, "keyword", |id| {
            u8::try_from(id).is_ok_and(|id| card.keywords.contains(id))
        });
        let mut might = i32::from(metadata.might);
        let mut damage = 0;
        let mut attached_to = Vec::new();
        if on_board && let Some(object) = self.duel.visible_choice_entity(self.viewer, card.handle)
        {
            if metadata.is_unit {
                might = self
                    .pack
                    .might_stat
                    .and_then(|stat| self.duel.derived_stat(object, stat))
                    .unwrap_or(might);
                damage = self
                    .pack
                    .damage_counter
                    .and_then(|counter| self.duel.counter(object, counter))
                    .unwrap_or(0);
            }
            if metadata.is_gear
                && let Some(attach) = self.pack.attached_relation
            {
                attached_to.extend(
                    self.by_object
                        .iter()
                        .filter(|(host, _)| self.duel.related(attach, object, **host) == Some(true))
                        .map(|(_, host)| host.handle.get()),
                );
                attached_to.sort_unstable();
            }
        }
        json!({
            "handle": card.handle.get(), "card_id": card_slug(self.pack, card.definition),
            "name": card_name(self.pack, card.definition), "zone_id": card.anchor.zone.0,
            "zone": self.labels.get(&card.anchor.zone), "card_types": card_types(self.pack, card.definition),
            "owner": card.owner.index(), "controller": card.controller.index(),
            "ready": card.orientation == READY, "exhausted": card.orientation == EXHAUSTED,
            "energy": metadata.energy, "power": metadata.power, "power_domains": metadata.power_domains,
            "base_might": metadata.might, "might": might, "damage": damage,
            "keywords": keywords, "attached_to": attached_to,
        })
    }
}

// A disclosed printing has no physical identity, order, or live board stats.
fn describe_face(pack: &LoadedPack, def: CardDefId) -> Value {
    let metadata = pack.quick_meta(def);
    let archived = pack.view.body.cards.get(def.0 as usize);
    let keywords = symbol_names(pack, "keyword", |id| {
        archived
            .and_then(|def| def.keyword_mask.get((id / 64) as usize))
            .is_some_and(|word| word.to_native() & (1 << (id % 64)) != 0)
    });
    json!({
        "card_id": card_slug(pack, def), "name": card_name(pack, def),
        "card_types": card_types(pack, def), "keywords": keywords,
        "energy": metadata.energy, "power": metadata.power, "power_domains": metadata.power_domains,
        "base_might": metadata.might, "might": metadata.might,
    })
}

fn card_types(pack: &LoadedPack, def: CardDefId) -> Vec<&'static str> {
    let archived = pack.view.body.cards.get(def.0 as usize);
    symbol_names(pack, "card_type", |id| {
        archived
            .and_then(|def| def.card_type_mask.get((id / 64) as usize))
            .is_some_and(|word| word.to_native() & (1 << (id % 64)) != 0)
    })
}

fn card_slug(pack: &LoadedPack, def: CardDefId) -> &str {
    pack.card_ids
        .get(def.0 as usize)
        .map_or("unknown", String::as_str)
}

fn card_name(pack: &LoadedPack, def: CardDefId) -> &str {
    let body = pack.view.body;
    body.cards
        .get(def.0 as usize)
        .and_then(|card| body.strings.get(card.name.to_native() as usize))
        .map_or_else(|| card_slug(pack, def), |name| name.as_str())
}

fn symbol_names(
    pack: &LoadedPack,
    kind: &str,
    includes: impl Fn(u32) -> bool,
) -> Vec<&'static str> {
    let body = pack.view.body;
    let read = |id: usize| body.strings.get(id).map(|value| value.as_str());
    body.schema
        .symbols
        .iter()
        .filter_map(|symbol| {
            (read(symbol.kind.to_native() as usize)? == kind && includes(symbol.id.to_native()))
                .then(|| read(symbol.name.to_native() as usize))
                .flatten()
        })
        .collect()
}

fn is_amount(kind: u16) -> bool {
    matches!(kind, SPLIT_AMOUNT | OVERFLOW_AMOUNT)
}

fn describe_ballot<R: RngSource + Clone>(
    slot: &RiftboundEnvSlot,
    view: &DuelObservation<'_>,
    request: SessionRequest,
    visible: &PublicCards<'_, R>,
) -> (Value, Vec<Value>, Value) {
    let (schema, _) = extract_choice_info(view, Some(request));
    let count = slot.cand_to_native.len();
    let actions = view.candidates().unwrap_or_default();
    let amounts: Vec<_> = slot
        .cand_to_native
        .iter()
        .filter_map(|&index| actions.get(usize::from(index)))
        .filter(|c| is_amount(c.kind))
        .map(|c| c.aux)
        .collect();
    let (mut shape, needs_prefix) = match schema {
        ChoiceSchema::Option if !amounts.is_empty() && count == amounts.len() => (
            json!({"kind": "Amount", "min": amounts.iter().min(), "max": amounts.iter().max(), "allowed_amounts": amounts, "model_encoding": "Option"}),
            false,
        ),
        ChoiceSchema::Option => (json!({"kind": "Option"}), false),
        ChoiceSchema::Set { min, max } => (json!({"kind": "Set", "min": min, "max": max}), true),
        ChoiceSchema::Ordered { min, max } => {
            (json!({"kind": "Ordered", "min": min, "max": max}), true)
        }
        ChoiceSchema::Allocate {
            budget,
            min_each,
            max_each,
            allow_unused,
        } => (
            json!({"kind": "Allocate", "budget": budget, "min_each": min_each, "max_each": max_each, "allow_unused": allow_unused}),
            false,
        ),
    };
    shape["candidate_count"] = json!(count);
    shape["deflect_cap"] = json!(view.spell_target_deflect_cap());
    shape["max_total_stat"] = json!(
        view.spell_target_budget()
            .map(|budget| budget.max_total_stat)
    );
    let candidates = slot
        .cand_to_native
        .iter()
        .copied()
        .enumerate()
        .map(|(idx, native)| {
            let native = usize::from(native);
            let candidate = actions.get(native);
            let kind = candidate.map_or(0, |candidate| candidate.kind);
            let aux = candidate.map_or(0, |candidate| candidate.aux);
            let flags = candidate.map_or(0, |candidate| candidate.flags);
            let cost_ref = candidate.map_or(0, |candidate| candidate.cost_ref);
            let cost = view
                .priority_cost(cost_ref)
                .map(|cost| json!({"energy": cost.energy, "power": cost.power}));
            let destination = (matches!(
                kind,
                0x200
                    ..=0x202
                        | 0x205
                        | 0x207
                        | 0x291
                        | SPELL_CHOOSE_ZONE
                        | CHOOSE_ZONE
                        | SELECT_ORDERED_DESTINATION
                        | CHOOSE_REPLAY_DESTINATION
                        | TOKEN_DESTINATION_ACTION
            ) || (kind == 0x206 && flags & 8 != 0))
                .then(|| u8::try_from(aux).ok())
                .flatten()
                .and_then(|zone| visible.labels.get(&ZoneId(zone)))
                .map(|name| json!({"zone_id": aux, "zone": name}));
            let fallback_deploy = view
                .deployment_payment()
                .and_then(|(_, opts)| opts.get(native))
                .map(|option| match option.answer {
                    OptionalDeploymentAnswer::Pay => "PayOptionalDeployment",
                    OptionalDeploymentAnswer::Skip => "SkipOptionalDeployment",
                });
            let name = if candidate.is_none() {
                fallback_deploy.unwrap_or("SelectReplacement")
            } else {
                ballot_action_name(kind, request.phase)
            };
            let mode = view
                .spell_modal()
                .and_then(|(_, _, names)| names.get(usize::from(aux)));
            json!({
                "idx": idx, "action_kind": name, "kind_code": kind,
                "subject": visible.reference(candidate.and_then(|c| c.subject)),
                "target": visible.reference(candidate.and_then(|c| c.target)),
                "destination": destination, "aux": aux, "flags": flags, "cost_ref": cost_ref,
                "cost": cost, "mode": mode, "amount": is_amount(kind).then_some(aux),
            })
        })
        .collect();
    let prefix = if needs_prefix {
        let (mask, can_stop) = slot.set_prefix_legality(&[]);
        json!({
            "next_indices": mask.iter().enumerate().filter_map(|(i, &valid)| valid.then_some(i)).collect::<Vec<_>>(),
            "can_stop": can_stop,
        })
    } else {
        Value::Null
    };
    (shape, candidates, prefix)
}

fn ballot_action_name(kind: u16, phase: SessionPhase) -> &'static str {
    match phase {
        // 0x22a is also used for destroying a card to pay an object cost.
        SessionPhase::Priority(PriorityPrompt::RevealedHand { .. }) => "PickRevealedHand",
        SessionPhase::Priority(PriorityPrompt::Predict { .. }) => match kind {
            kind if kind == PredictActionKind::Keep as u16 => "PredictKeep",
            kind if kind == PredictActionKind::Recycle as u16 => "PredictRecycle",
            _ => action_name(kind),
        },
        SessionPhase::Priority(PriorityPrompt::ShowOff { .. }) => match kind {
            tcg_riftbound::duel::CHOOSE_SHOW_OFF => "ChooseShowOff",
            tcg_riftbound::duel::SKIP_SHOW_OFF => "SkipShowOff",
            tcg_riftbound::duel::CHOOSE_SHOW_OFF_SECONDARY => "ChooseShowOffSecondary",
            _ => action_name(kind),
        },
        SessionPhase::Priority(PriorityPrompt::OptionalSpellCost { .. })
            if kind == tcg_riftbound::duel::SKIP_OPTIONAL_SPELL_COST =>
        {
            "SkipOptionalSpellCost"
        }
        _ => action_name(kind),
    }
}

fn action_name(kind: u16) -> &'static str {
    match kind {
        0x100 => "ExhaustRune",
        0x101 => "RecycleRune",
        TOKEN_DESTINATION_ACTION => "ChooseTokenDestination",
        0x200 => "PlayUnit",
        0x201 => "PlayGear",
        0x202 => "Move",
        0x203 => "EndTurn",
        0x204 => "Pass",
        0x205 => "Deferred",
        0x206 => "PlaySpell",
        0x207 => "Hide",
        0x208 => "ActivateGear",
        SPELL_TARGET_ACTION => "SelectSpellTarget",
        SPELL_REPEAT_PAY_ACTION => "PaySpellRepeat",
        SPELL_REPEAT_SKIP_ACTION => "SkipSpellRepeat",
        0x224 => "InspectDeckCard",
        0x260 => "LegendResource",
        0x261 => "ContinueDeploymentPayment",
        kind if kind == TriggerActionKind::Accept as u16 => "AcceptTrigger",
        kind if kind == TriggerActionKind::Decline as u16 => "DeclineTrigger",
        kind if kind == TriggerActionKind::Target as u16 => "SelectTriggerTarget",
        CHOOSE_ZONE => "ChooseTriggerZone",
        CHOOSE_REPLAY_DESTINATION => "ChooseReplayDestination",
        0x280 => "PayTriggerFee",
        0x281 => "SkipTriggerFee",
        0x282 => "DetachEquipment",
        0x283 => "KeepEquipment",
        0x284 => "KeepSplitTarget",
        SPLIT_AMOUNT => "AssignSplitAmount",
        0x286 => "SelectOwnHandCard",
        0x287 => "SelectEquipmentHost",
        0x288 => "PayOptionalSpellCost",
        0x28c => "RecycleShownDeckCard",
        0x28d => "OrderShownDeckCard",
        0x290 => "SelectInstructedUnit",
        0x291 => "SelectInstructedUnitDestination",
        0x292 => "SelectInstructedSpell",
        0x295 => "SelectRuneToReady",
        SELECT_CHAIN_SPELL => "SelectChainSpell",
        0x297 => "PayCounterEnergy",
        0x298 => "DeclineCounterEnergy",
        0x299 => "AddCounterEnergy",
        SELECT_ORDERED_DESTINATION => "SelectOrderedDestination",
        SPELL_CHOOSE_ZONE => "ChooseSpellZone",
        0x2c1 => "PerformOptionalMove",
        0x2c2 => "SkipOptionalMove",
        0x340 => "MoveUnit",
        0x341 => "OrderTrigger",
        0x342 => "AcceptTrigger",
        0x343 => "DeclineTrigger",
        0x344 => "ChooseEffect",
        0x345 => "ChooseDamagePriority",
        0x346 => "AllocateCombatDamage",
        0x347 => "ChooseOverflowTarget",
        OVERFLOW_AMOUNT => "ChooseOverflowAmount",
        0x349 => "PayOptionalDeployment",
        0x34a => "SkipOptionalDeployment",
        0x34b => "SelectReplacement",
        0 => "ResolveChoice",
        tcg_riftbound::setup::MULLIGAN_ACTION => "Mulligan",
        _ => "RuleChoice",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tcg_core::{
        EntityState, Location, SeatMask,
        events::{Event, EventKind, IntentKind, TimingFlag},
    };
    use tcg_riftbound::{
        setup::{OpeningProgress, PreparedOpening},
        triggers::{Committed, TriggerSubject},
    };

    #[test]
    fn g5_s132_blitzcrank_optional_ballot_uses_native_names_and_public_source() {
        let Some((pack, decks)) = crate::tests::real_pack_and_decks() else {
            return;
        };
        let mut pool =
            RiftboundEnvPoolCore::new(&pack, &decks, 1, false, FoldingConfig::default()).unwrap();
        let pack = pool.pack;
        let actor = SeatId::new(0).unwrap();
        let rival = SeatId::new(1).unwrap();
        let deck = &pool
            .decks
            .iter()
            .find(|deck| deck.deck_id == "budapest-09")
            .unwrap()
            .spec;
        let mut opening = PreparedOpening::new(&pack.view, [deck, deck])
            .unwrap()
            .start(Some(actor), Xoshiro256PlusPlus::from_seed(202605))
            .unwrap();
        for _ in 0..2 {
            let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
                panic!("expected mulligan");
            };
            opening.submit_mulligan(actor, request_id, &[]).unwrap();
        }
        opening.finish_empty_beginning().unwrap();
        let mut entry = opening.into_first_main().unwrap();
        let field = entry.zones.fields[1];
        let rival_base = entry.zones.owned(rival, SeatZone::Base).unwrap();
        let mut place = |card, owner, zone| {
            let slot = entry.world.members(zone).unwrap().len().try_into().unwrap();
            let entity = entry
                .world
                .add_entity(
                    EntityState {
                        definition: pack.id_to_def[card],
                        owner,
                        controller: owner,
                        ..EntityState::default()
                    },
                    Location { zone, slot },
                )
                .unwrap();
            entry.world.bind_entity(entity).unwrap()
        };
        let blitzcrank = place("riftbound:blitzcrank-impassive", actor, field);
        let ezreal = place("riftbound:ezreal-prodigy", rival, rival_base);
        let names = pack.view.body.strings.as_slice();
        let kind = pack
            .view
            .body
            .schema
            .symbols
            .iter()
            .find_map(|entry| {
                (names[entry.kind.to_native() as usize].as_str() == "event"
                    && names[entry.name.to_native() as usize].as_str() == "play_card")
                    .then(|| u16::try_from(entry.id.to_native()).unwrap())
            })
            .unwrap();
        let mut duel =
            Duel::from_prepared(&pack.view, entry, Arc::clone(&pack.default_rules)).unwrap();
        let captured = duel
            .capture_event(
                &Event {
                    kind: EventKind(kind),
                    intent_kind: IntentKind(kind),
                    actor: Some(actor),
                    cause: None,
                    audience: SeatMask::from_bits(3),
                    timing: TimingFlag::Last,
                    payload: Committed {
                        subject: Some(TriggerSubject {
                            object: blitzcrank,
                            controller: actor,
                        }),
                        to: Some(field),
                        ..Committed::default()
                    },
                    lki: Vec::new(),
                },
                |_, _| 0,
            )
            .unwrap();
        assert_eq!(captured, 1);
        let mut session = RiftboundSession::new(duel);
        let SessionProgress::Choice(request) = session.advance().unwrap() else {
            panic!("Blitzcrank asks whether to place its trigger");
        };
        let slot = &mut pool.slots[0];
        slot.done = false;
        slot.pending = Some(request);
        slot.cand_to_native =
            super::candidate_native_indices(&session, pack, request, pool.folding);
        slot.session = Some(session);
        let described: Value =
            serde_json::from_str(&pool.describe_public_slot(0).unwrap()).unwrap();
        assert_eq!(
            described["prompt_context"]["card_id"],
            "riftbound:blitzcrank-impassive"
        );
        assert_eq!(described["prompt_context"]["is_trigger_choice"], true);
        assert_eq!(
            described["prompt_context"]["source"]["card_id"],
            "riftbound:blitzcrank-impassive"
        );
        assert_eq!(described["candidates"][0]["action_kind"], "AcceptTrigger");
        assert_eq!(described["candidates"][1]["action_kind"], "DeclineTrigger");

        let slot = &mut pool.slots[0];
        let session = slot.session.as_mut().unwrap();
        session
            .submit(actor, request.request, &SessionInput::Option(0))
            .unwrap();
        let SessionProgress::Choice(request) = session.advance().unwrap() else {
            panic!("after accepting, the native session proceeds to target or priority");
        };
        let request = if matches!(
            request.phase,
            SessionPhase::Priority(PriorityPrompt::TriggerTarget(_))
        ) {
            let option = session
                .observe(actor)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .position(|candidate| {
                    candidate
                        .subject
                        .and_then(|handle| session.duel().visible_choice_entity(actor, handle))
                        == Some(ezreal)
                })
                .unwrap();
            session
                .submit(
                    actor,
                    request.request,
                    &SessionInput::Option(option.try_into().unwrap()),
                )
                .unwrap();
            let SessionProgress::Choice(priority) = session.advance().unwrap() else {
                panic!("accepted Blitzcrank trigger enters the chain");
            };
            priority
        } else {
            request
        };
        slot.pending = Some(request);
        slot.cand_to_native = super::candidate_native_indices(session, pack, request, pool.folding);
        let described: Value =
            serde_json::from_str(&pool.describe_public_slot(0).unwrap()).unwrap();
        let item = described["chain"].as_array().unwrap().last().unwrap();
        assert_eq!(item["card_id"], "riftbound:blitzcrank-impassive");
        assert_eq!(item["source"]["card_id"], "riftbound:blitzcrank-impassive");
        assert_eq!(item["targets"][0]["card_id"], "riftbound:ezreal-prodigy");
    }

    #[test]
    fn actor_text_hides_opponent_hand_and_allows_read_only_validation() {
        let Some((pack, decks)) = crate::tests::real_pack_and_decks() else {
            return;
        };
        let mut pool = RiftboundEnvPoolCore::new(
            &pack,
            &decks,
            1,
            false,
            FoldingConfig {
                record_trace: true,
                ..FoldingConfig::default()
            },
        )
        .unwrap();
        let ids = pool.deck_ids();
        let deck = |name| ids.iter().position(|id| id == name).unwrap();
        let first = SeatId::new(0).unwrap();
        pool.reset_all_with_first(
            &[(deck("manila-07"), deck("budapest-09"), 999_999)],
            Some(first),
        )
        .unwrap();
        let slot = &pool.slots[0];
        let request = slot.pending.unwrap();
        let session = slot.session.as_ref().unwrap();
        let zones = session.duel().zones();
        let opponent = SeatId::new(1 - request.actor.index()).unwrap();
        let actor_view = session.observe(request.actor).unwrap();
        let opponent_view = session.observe(opponent).unwrap();
        let opp_hand = zones.owned(opponent, SeatZone::Hand).unwrap();
        let serialized = pool.describe_public_slot(0).unwrap();
        let observation: Value = serde_json::from_str(&serialized).unwrap();
        assert_eq!(observation["starting_seat"], 0);
        assert_eq!(observation["active_seat"], request.actor.index());
        let hand = observation["hand"].as_array().unwrap();
        let actor_hand = zones.owned(request.actor, SeatZone::Hand).unwrap();
        assert_eq!(hand.len(), actor_view.cards_in(actor_hand).unwrap().len());
        assert!(
            hand.iter()
                .all(|card| card["owner"] == request.actor.index())
        );
        let hidden = opponent_view.cards_in(opp_hand).unwrap();
        assert!(!hidden.is_empty());
        assert_eq!(
            observation["zones"][opponent.index() as usize]["hand_count"],
            hidden.len()
        );
        assert!(actor_view.cards_in(opp_hand).unwrap().is_empty());

        // A card name may independently occur in the viewer's zones or on the
        // public board. Check every hand identity that is exclusive to the opponent.
        let visible = (0..session.duel().world().zone_count())
            .map(ZoneId)
            .filter_map(|zone| actor_view.cards_in(zone))
            .flatten()
            .map(|card| card.definition)
            .collect::<HashSet<_>>();
        let exclusive: Vec<_> = hidden
            .iter()
            .filter(|card| !visible.contains(&card.definition))
            .collect();
        assert!(!exclusive.is_empty());
        for card in exclusive {
            let forbidden = serde_json::to_string(card_slug(pool.pack, card.definition)).unwrap();
            assert!(
                !serialized.contains(&forbidden),
                "hidden identity escaped its projection"
            );
        }
        assert!(pool.observe_privileged_batch().is_err());
        assert!(
            pool.validate_public_action(0, &BridgeAction::Option(0))
                .is_ok()
        );
        assert!(
            pool.validate_public_action(0, &BridgeAction::Option(u16::MAX))
                .is_err()
        );
        assert_eq!(serialized, pool.describe_public_slot(0).unwrap());
    }
}
