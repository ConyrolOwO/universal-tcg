//! Exercise the same native ballot and seat projections as the workbench.

use super::*;
use tcg_core::{EntityState, Location};
use tcg_ir::vm::{HostStep, Origin, VmHost, VmIntent};
use tcg_riftbound::predict::PredictDecision;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
type Game = Duel<'static, Xoshiro256PlusPlus>;

fn pool() -> Option<RiftboundEnvPoolCore> {
    let (pack, decks) = crate::tests::real_pack_and_decks()?;
    Some(new_pool(&pack, &decks))
}

// Mindsplitter and Pakaa are not executable in the original tournament archive.
fn candidate_pool() -> Option<RiftboundEnvPoolCore> {
    let (pack, decks) = crate::tests::real_pack_and_decks()?;
    let candidate = std::env::var_os("TCG_B10_PACK_PATH")
        .or_else(|| std::env::var_os("TCG_RIFTBOUND_V136_PACK"))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            pack.with_file_name("riftbound_2026-11-29_standard_v136_cards-batch10-953.tcgpak")
        });
    candidate.exists().then(|| new_pool(&candidate, &decks))
}

fn new_pool(pack: &Path, decks: &Path) -> RiftboundEnvPoolCore {
    RiftboundEnvPoolCore::new(
        pack,
        decks,
        1,
        false,
        FoldingConfig {
            expose_mulligan: true,
            ..FoldingConfig::default()
        },
    )
    .unwrap()
}

fn prepare(pool: &mut RiftboundEnvPoolCore, cards: &[(SeatId, SeatZone, &str)]) -> Game {
    let pack = pool.pack;
    let index = pool
        .decks
        .iter()
        .position(|deck| deck.deck_id == "budapest-ornn")
        .unwrap();
    pool.slots[0].deck_indices = [index; 2];
    let deck = &pool.decks[index].spec;
    let mut opening = PreparedOpening::new(&pack.view, [deck, deck])
        .unwrap()
        .start(Some(A), Xoshiro256PlusPlus::from_seed(83))
        .unwrap();
    for _ in 0..2 {
        let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
            panic!()
        };
        opening.submit_mulligan(actor, request_id, &[]).unwrap();
    }
    opening.finish_empty_beginning().unwrap();
    let mut entry = opening.into_first_main().unwrap();
    for &(owner, kind, id) in cards {
        let zone = entry.zones.owned(owner, kind).unwrap();
        let slot = entry.world.members(zone).unwrap().len() as u16;
        let definition = pack.id_to_def[id];
        let card = &pack.view.body.cards[definition.0 as usize];
        entry
            .world
            .add_entity(
                EntityState {
                    definition,
                    keywords: tcg_core::KeywordBitset::from_words(std::array::from_fn(|i| {
                        card.keyword_mask.get(i).map_or(0, |word| word.to_native())
                    })),
                    owner,
                    controller: owner,
                    orientation: READY,
                    ..EntityState::default()
                },
                Location { zone, slot },
            )
            .unwrap();
    }
    let mut game = Duel::from_prepared(&pack.view, entry, pack.default_rules.clone()).unwrap();
    let hand = game.zones().owned(A, SeatZone::Hand).unwrap();
    let source = game
        .world()
        .bind_entity(game.world().members(hand).unwrap()[0])
        .unwrap();
    for resource in std::iter::once(pack.energy_resource).chain(pack.power_resources) {
        VmHost::emit(
            &mut game,
            Origin {
                actor: A,
                source,
                chain_item: None,
            },
            VmIntent::AddResource {
                player: A,
                resource,
                count: 10,
            },
        )
        .unwrap();
    }
    game
}

fn start(pool: &mut RiftboundEnvPoolCore, game: Game) {
    let slot = &mut pool.slots[0];
    slot.done = false;
    slot.starting_seat = Some(A);
    slot.session = Some(RiftboundSession::new(game));
    let status = advance_and_fold(slot, pool.pack, &pool.decks, pool.folding, false, 128);
    assert!(!status.done, "{:?}", status.error);
}

fn describe(pool: &RiftboundEnvPoolCore, viewer: SeatId) -> Value {
    let desc = pool
        .describe_public_slot_for(0, Some(usize::from(viewer.index())))
        .unwrap();
    let view: Value = serde_json::from_str(&desc).unwrap();
    assert_eq!(view["viewer_seat"], viewer.index());
    if view["active_seat"] != viewer.index() {
        assert!(view["choice_schema"].is_null());
        assert!(view["prompt_context"].is_null());
        assert!(view["set_prefix_legality"].is_null());
        assert_eq!(view["candidates"], json!([]));
    }
    view
}

fn step(pool: &mut RiftboundEnvPoolCore, action: BridgeAction) {
    let status = &pool.step_all(&[action]).unwrap()[0];
    assert!(!status.done, "{:?}", status.error);
}

fn choose(pool: &mut RiftboundEnvPoolCore, kind: &str, card: Option<&str>) {
    let desc: Value = serde_json::from_str(&pool.describe_public_slot(0).unwrap()).unwrap();
    let candidates = desc["candidates"].as_array().unwrap();
    let idx = candidates
        .iter()
        .position(|c| {
            c["action_kind"] == kind && card.is_none_or(|id| c["subject"]["card_id"] == id)
        })
        .unwrap_or_else(|| panic!("expected {kind} {card:?} in {}", desc["candidates"]))
        as u16;
    let action = match desc["choice_schema"]["kind"].as_str().unwrap() {
        "Set" => BridgeAction::Set(vec![idx]),
        "Option" => BridgeAction::Option(idx),
        other => panic!("unexpected schema {other}"),
    };
    step(pool, action);
}

fn settle(pool: &mut RiftboundEnvPoolCore) {
    for _ in 0..12 {
        let desc: Value = serde_json::from_str(&pool.describe_public_slot(0).unwrap()).unwrap();
        if !desc["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c["action_kind"] == "Pass")
        {
            return;
        }
        choose(pool, "Pass", None);
    }
    panic!("priority did not settle")
}

fn ids(cards: &Value) -> Vec<&str> {
    let mut ids: Vec<_> = cards
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["card_id"].as_str().unwrap())
        .collect();
    ids.sort_unstable();
    ids
}

#[test]
fn mulligan_override_keeps_only_viewers_hand_and_never_the_other_ballot() {
    let Some(mut pool) = pool() else { return };
    pool.reset_all_with_first(&[(0, 1, 777)], Some(A)).unwrap();
    let first = describe(&pool, A);
    let waiting = describe(&pool, B);
    assert_eq!(first["candidates"].as_array().unwrap().len(), 4);
    assert_eq!(waiting["hand"].as_array().unwrap().len(), 4);
    assert_eq!(waiting["zones"][0]["visible_hand"], json!([]));
    assert_eq!(
        pool.describe_public_slot(0).unwrap(),
        pool.describe_public_slot_for(0, Some(2)).unwrap()
    );
    step(&mut pool, BridgeAction::Set(vec![]));
    assert_eq!(ids(&describe(&pool, B)["hand"]), ids(&waiting["hand"]));
    assert_eq!(ids(&describe(&pool, A)["hand"]), ids(&first["hand"]));
}

#[test]
fn private_predict_face_is_visible_only_to_its_viewer_even_off_turn() {
    let Some(mut pool) = pool() else { return };
    let mut game = prepare(
        &mut pool,
        &[(B, SeatZone::Base, "riftbound:watchful-sentry")],
    );
    let zone = game.zones().owned(B, SeatZone::Deck).unwrap();
    let top = game.world().members(zone).unwrap()[0];
    let expected = card_slug(pool.pack, game.world().entity(top).unwrap().definition);
    let base = game.zones().owned(B, SeatZone::Base).unwrap();
    let source = game
        .world()
        .bind_entity(game.world().members(base).unwrap()[0])
        .unwrap();
    let origin = Origin {
        actor: B,
        source,
        chain_item: None,
    };
    let HostStep::NeedChoice { payload, .. } =
        VmHost::emit(&mut game, origin, VmIntent::InspectTop { player: B, zone }).unwrap()
    else {
        panic!("expected prediction")
    };
    VmHost::resume_intent(&mut game, origin, payload, &PredictDecision::Keep.answer()).unwrap();
    start(&mut pool, game);
    let known = &describe(&pool, B)["known_deck_positions"];
    assert_eq!(known.as_array().unwrap().len(), 1);
    assert_eq!(known[0]["seat"], 1);
    assert_eq!(known[0]["slot"], 0);
    assert_eq!(known[0]["card_id"], expected);
    let opponent = describe(&pool, A);
    assert_eq!(opponent["known_deck_positions"], json!([]));
    assert_eq!(opponent["zones"][1]["visible_hand"], json!([]));
}

#[test]
fn diana_predict_is_private_until_a_card_is_publicly_revealed() {
    let Some(mut pool) = pool() else { return };
    let game = prepare(&mut pool, &[(A, SeatZone::Base, "riftbound:diana-lunari")]);
    start(&mut pool, game);
    choose(&mut pool, "Move", None);
    choose(&mut pool, "PayTriggerFee", None);
    settle(&mut pool);
    let actor = describe(&pool, A);
    let waiting = describe(&pool, B);
    assert_eq!(waiting["known_deck_positions"], json!([]));
    assert_eq!(waiting["information_events"], json!([]));
    let top = &actor["known_deck_positions"][0]["card_id"];
    assert!(top.is_string());
    for candidate in actor["candidates"].as_array().unwrap() {
        assert_eq!(candidate["subject"]["card_id"], *top);
        assert_eq!(
            candidate["subject"]["name"],
            actor["known_deck_positions"][0]["name"]
        );
        assert!(candidate["subject"]["handle"].is_number());
    }
    choose(&mut pool, "PredictKeep", None);
    let opponent = describe(&pool, B);
    let event = &opponent["information_events"][0];
    assert_eq!(event["kind"], "deck_top_revealed");
    assert_eq!(event["player"], 0);
    assert_eq!(event["card"]["card_id"], *top);
    assert!(event["card"]["name"].is_string());
    assert_eq!(*event, describe(&pool, A)["information_events"][0]);
    assert!(
        opponent["recent_history"]
            .as_array()
            .unwrap()
            .iter()
            .all(|entry| { entry["kind_code"] != PredictActionKind::Keep as u16 })
    );
}

#[test]
fn pakaa_inspected_deck_card_is_public_to_both_viewers() {
    let Some(mut pool) = candidate_pool() else {
        return;
    };
    let game = prepare(
        &mut pool,
        &[(A, SeatZone::Base, "riftbound:pakaa-protector")],
    );
    let deck = game.zones().owned(A, SeatZone::Deck).unwrap();
    let top = game.world().members(deck).unwrap()[0];
    let expected = card_slug(pool.pack, game.world().entity(top).unwrap().definition);
    start(&mut pool, game);
    choose(&mut pool, "Move", None);
    settle(&mut pool);
    let actor = describe(&pool, A);
    let event = &actor["information_events"][0];
    assert_eq!(event["kind"], "inspected_deck_card_revealed");
    assert_eq!(event["card"]["card_id"], expected);
    assert!(event["card"]["name"].is_string());
    assert_eq!(*event, describe(&pool, B)["information_events"][0]);
}

#[test]
fn show_off_reveals_the_facedown_source_and_only_the_selected_hand_card() {
    let Some(mut pool) = pool() else { return };
    let guardian = "riftbound:gutter-guardian";
    let donor = "riftbound:consult-the-past";
    let game = prepare(
        &mut pool,
        &[
            (A, SeatZone::Base, "riftbound:veteran-poro"),
            (A, SeatZone::Hand, guardian),
            (A, SeatZone::Hand, donor),
            (A, SeatZone::Hand, "riftbound:back-off"),
        ],
    );
    start(&mut pool, game);
    choose(&mut pool, "Move", None);
    settle(&mut pool);
    choose(&mut pool, "Hide", Some(guardian));
    assert!(hidden(&describe(&pool, B)).get("card_id").is_none());
    for _ in 0..2 {
        choose(&mut pool, "EndTurn", None);
        settle(&mut pool);
    }
    choose(&mut pool, "PlayUnit", Some(guardian));
    let pending = describe(&pool, B);
    assert_eq!(hidden(&pending)["card_id"], guardian);
    assert_eq!(hidden(&pending)["revealed_to_viewer"], true);
    assert_eq!(pending["zones"][0]["visible_hand"], json!([]));
    choose(&mut pool, "ChooseShowOff", Some(donor));
    settle(&mut pool);
    let shown = describe(&pool, B);
    assert_eq!(ids(&shown["zones"][0]["visible_hand"]), [donor]);
    assert!(shown["zones"][0]["hand_count"].as_u64().unwrap() > 1);
    assert!(!shown.to_string().contains("riftbound:back-off"));
}

#[test]
fn ashe_and_decree_of_strength_use_revealed_hand_choices() {
    for (kind, card) in [
        ("PlayUnit", "riftbound:ashe-focused"),
        ("PlaySpell", "riftbound:decree-of-strength"),
    ] {
        if let Some(pool) = pool() {
            play_revealing_card(pool, kind, card);
        }
    }
}

#[test]
fn sabotage_choices_resolve_only_projected_hand_handles() {
    if let Some(pool) = pool() {
        play_revealing_card(pool, "PlaySpell", "riftbound:sabotage");
    }
}

#[test]
fn mindsplitter_choices_leave_only_the_remaining_public_faces() {
    if let Some(pool) = candidate_pool() {
        play_revealing_card(pool, "PlayUnit", "riftbound:mindsplitter");
    }
}

fn play_revealing_card(mut pool: RiftboundEnvPoolCore, kind: &str, id: &str) {
    let pick = if id == "riftbound:decree-of-strength" {
        "riftbound:consult-the-past"
    } else {
        "riftbound:long-sword"
    };
    let game = prepare(
        &mut pool,
        &[
            (A, SeatZone::Hand, id),
            (B, SeatZone::Hand, pick),
            (B, SeatZone::Hand, pick),
            (B, SeatZone::Hand, "riftbound:watchful-sentry"),
        ],
    );
    start(&mut pool, game);
    assert_eq!(describe(&pool, A)["zones"][1]["visible_hand"], json!([]));
    choose(&mut pool, kind, Some(id));
    settle(&mut pool);
    let actor = describe(&pool, A);
    let target = describe(&pool, B);
    let visible = &actor["zones"][1]["visible_hand"];
    assert_eq!(ids(visible), ids(&target["hand"]));
    assert_eq!(target["zones"][0]["visible_hand"], json!([]));
    let options = actor["candidates"].as_array().unwrap();
    assert!(options.len() >= 2);
    for option in options {
        assert_eq!(option["action_kind"], "PickRevealedHand");
        let subject = &option["subject"];
        let face = visible
            .as_array()
            .unwrap()
            .iter()
            .find(|card| card["handle"] == subject["handle"])
            .unwrap();
        assert!(
            subject["name"]
                .as_str()
                .is_some_and(|name| !name.is_empty())
        );
        assert_eq!(subject["name"], face["name"]);
        assert_eq!(subject["card_id"], face["card_id"]);
    }
    choose(&mut pool, "PickRevealedHand", Some(pick));
    settle(&mut pool);
    if id == "riftbound:mindsplitter" {
        let remaining = describe(&pool, A);
        assert_eq!(
            ids(&remaining["zones"][1]["visible_hand"]),
            ids(&describe(&pool, B)["hand"])
        );
    }
}

fn hidden(desc: &Value) -> &Value {
    desc["board"]
        .as_array()
        .unwrap()
        .iter()
        .find(|card| card["hidden_back"] == true)
        .unwrap()
}

#[test]
fn scuttle_crab_keeps_a_snapshot_and_grants_only_temporary_facedown_access() {
    let Some(mut pool) = pool() else { return };
    let concealed = "riftbound:consult-the-past";
    let game = prepare(
        &mut pool,
        &[
            (A, SeatZone::Base, "riftbound:veteran-poro"),
            (B, SeatZone::Base, "riftbound:scuttle-crab"),
            (A, SeatZone::Hand, concealed),
            (A, SeatZone::Hand, "riftbound:vengeance"),
        ],
    );
    start(&mut pool, game);
    choose(&mut pool, "Move", None);
    settle(&mut pool);
    choose(&mut pool, "Hide", Some(concealed));
    let own = describe(&pool, A);
    assert_eq!(hidden(&own)["card_id"], concealed);
    assert_eq!(hidden(&own)["revealed_to_viewer"], true);
    let before = describe(&pool, B);
    assert_eq!(hidden(&before)["revealed_to_viewer"], false);
    assert!(hidden(&before).get("card_id").is_none());
    assert!(!before.to_string().contains(concealed));
    assert_eq!(before["zones"][0]["visible_hand"], json!([]));
    choose(&mut pool, "PlaySpell", Some("riftbound:vengeance"));
    choose(
        &mut pool,
        "SelectSpellTarget",
        Some("riftbound:scuttle-crab"),
    );
    settle(&mut pool);
    let owner = describe(&pool, B);
    let opponent = describe(&pool, A);
    assert_eq!(owner["active_seat"], 0);
    assert_eq!(owner["hand"], before["hand"]);
    assert_eq!(owner["zones"][0]["visible_hand"], json!([]));
    assert_eq!(hidden(&owner)["handle"], hidden(&before)["handle"]);
    assert_eq!(hidden(&owner)["card_id"], concealed);
    assert_eq!(hidden(&owner)["revealed_to_viewer"], true);
    let events = owner["information_events"].as_array().unwrap();
    assert_eq!(events.len(), 3);
    assert_eq!(events[0]["seq"], 0);
    assert_eq!(events[0]["kind"], "hand_revealed");
    assert_eq!(events[0]["player"], 0);
    assert_eq!(ids(&events[0]["cards"]), ids(&opponent["hand"]));
    for card in events[0]["cards"].as_array().unwrap() {
        assert!(card.get("handle").is_none() && card.get("slot").is_none());
    }
    assert_eq!(events[1]["kind"], "facedown_viewing_granted");
    assert_eq!(events[1]["viewer"], 1);
    assert_eq!(events[1]["player"], 0);
    assert_eq!(events[1]["turn"], owner["turn"]);
    assert_eq!(events[2]["kind"], "hand_reveal_ended");
    assert_eq!(events[2]["item_id"], events[0]["item_id"]);
    assert_eq!(opponent["information_events"].as_array().unwrap().len(), 2);
    assert_eq!(
        opponent["information_events"][1]["kind"],
        "hand_reveal_ended"
    );
    assert_eq!(opponent["information_events"][1]["seq"], 1);
    assert_eq!(opponent["zones"][1]["visible_hand"], json!([]));
    choose(&mut pool, "EndTurn", None);
    let expired = describe(&pool, B);
    assert_ne!(expired["turn"], owner["turn"]);
    assert_eq!(hidden(&expired)["revealed_to_viewer"], false);
    assert!(hidden(&expired).get("card_id").is_none());
    assert_eq!(expired["information_events"], owner["information_events"]);
}
