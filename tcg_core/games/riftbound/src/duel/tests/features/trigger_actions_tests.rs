use std::fs;

use tcg_core::{EntityState, SeatMask, random::Xoshiro256PlusPlus};
use tcg_pack::{
    DeckSpec,
    game_pack::{PackBytes, read_pack},
};

use crate::{
    setup::{Opening, READY},
    triggers::target_ballot::TriggerActionKind,
};

use super::*;
use crate::duel::tests::public_projection_tests::handle as public_handle;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();

fn archive() -> PackBytes {
    let file = fs::read(std::env::var_os("TCG_RIFTBOUND_TRIGGER_BALLOT_PACK").unwrap()).unwrap();
    let mut bytes = PackBytes::with_capacity(file.len());
    bytes.extend_from_slice(&file);
    bytes
}

fn duel<'p>(pack: &PackView<'p>) -> Duel<'p, Xoshiro256PlusPlus> {
    let raw: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../../../tcg_database/games/riftbound/decks/tournament/manila-05.json"
    ))
    .unwrap();
    let deck: DeckSpec = serde_json::from_value(raw["deck"].clone()).unwrap();
    let mut opening = Opening::new(
        pack,
        [&deck, &deck],
        Some(A),
        Xoshiro256PlusPlus::from_seed(1),
    )
    .unwrap();
    for seat in [A, B] {
        let request = opening.observe(seat).unwrap().request_id.unwrap();
        opening.submit_mulligan(seat, request, &[]).unwrap();
    }
    opening.finish_empty_beginning().unwrap();
    Duel::from_opening(pack, opening.into_first_main().unwrap()).unwrap()
}

fn put(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    name: &str,
    owner: SeatId,
    zone: ZoneId,
) -> EntityRef {
    let key = format!("riftbound:{name}");
    let definition = duel
        .pack
        .cards
        .iter()
        .position(|def| duel.pack.strings[def.card_id.to_native() as usize].as_str() == key)
        .map(|index| CardDefId(index as u32))
        .unwrap();
    let slot = duel.entry.world.members(zone).unwrap().len() as u16;
    let id = duel
        .entry
        .world
        .add_entity(
            EntityState {
                definition,
                owner,
                controller: owner,
                orientation: READY,
                keywords: duel.board.printed_keywords(definition).unwrap(),
                ..EntityState::default()
            },
            Location { zone, slot },
        )
        .unwrap();
    duel.entry.world.bind_entity(id).unwrap()
}

fn standard(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

#[test]
#[ignore = "requires the signed V136 candidate at TCG_RIFTBOUND_TRIGGER_BALLOT_PACK"]
fn native_faefolk_accepts_or_declines_in_private_before_resuming_focus() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for (accept, has_target) in [(false, true), (true, true), (true, false)] {
        let mut duel = duel(&pack);
        let zones = duel.zones();
        let field = zones.fields[0];
        let source = put(
            &mut duel,
            "irresistible-faefolk",
            A,
            zones.owned(A, SeatZone::Base).unwrap(),
        );
        let rival = has_target.then(|| {
            put(
                &mut duel,
                "veteran-poro",
                B,
                zones.owned(B, SeatZone::Base).unwrap(),
            )
        });
        let mut movement = duel
            .prepare_move(
                MoveCommand {
                    actor: A,
                    destination: field,
                },
                standard,
            )
            .unwrap();
        let index = movement
            .candidates()
            .iter()
            .position(|candidate| candidate.unit == source)
            .unwrap();
        let MoveCommit::Applied(moved) = duel
            .commit_move(&mut movement, &[index as u16], standard)
            .unwrap()
        else {
            panic!("the Faefolk moves")
        };
        assert!(duel.open_move_showdown(moved, false).unwrap());
        duel.capture_moved(moved).unwrap();
        assert_eq!(duel.pending_triggers().len(), 1);
        duel.begin_trigger_placement().unwrap();
        let PriorityPrompt::TriggerTarget(TriggerTargetPrompt {
            request,
            actor: A,
            stage: TriggerTargetStage::Optional,
        }) = duel.open_priority(standard, &[]).unwrap()
        else {
            panic!("the optional trigger must ask before showing targets")
        };
        let observation = duel.observe(A).unwrap();
        assert_eq!(
            observation.trigger_target(),
            Some((request, TriggerTargetStage::Optional))
        );
        assert_eq!(
            observation
                .candidates()
                .unwrap()
                .iter()
                .map(|choice| (choice.kind, choice.subject))
                .collect::<Vec<_>>(),
            [
                (TriggerActionKind::Accept as u16, None),
                (TriggerActionKind::Decline as u16, None),
            ]
        );
        assert!(duel.observe(B).unwrap().trigger_target().is_none());
        assert!(duel.observe(B).unwrap().candidates().is_none());
        let response = TriggerTargetResponse {
            request,
            option: u16::from(!accept),
        };
        assert!(
            duel.submit_trigger_target(B, response)
                .unwrap_err()
                .downcast_ref::<TriggerTargetError>()
                .is_some_and(|error| matches!(error, TriggerTargetError::WrongSeat))
        );
        let decided = duel.submit_trigger_target(A, response).unwrap();
        assert!(
            duel.submit_trigger_target(A, response)
                .unwrap_err()
                .downcast_ref::<TriggerTargetError>()
                .is_some_and(|error| matches!(error, TriggerTargetError::StaleRequest))
        );
        if !accept || !has_target {
            assert_eq!(
                decided,
                TriggerTargetSubmission::Finished {
                    chain: None,
                    window: Window::ShowdownFocus(A)
                }
            );
            assert!(duel.turn.priority().chain().is_empty());
            if let Some(rival) = rival {
                assert_eq!(
                    duel.entry.world.locate(rival.entity).unwrap().zone,
                    zones.owned(B, SeatZone::Base).unwrap()
                );
            }
            continue;
        }
        let rival = rival.unwrap();
        let TriggerTargetSubmission::Choice(PriorityPrompt::TriggerTarget(TriggerTargetPrompt {
            request: target,
            actor: A,
            stage: TriggerTargetStage::Target,
        })) = decided
        else {
            panic!("accept starts a separate target request")
        };
        let mut session = RiftboundSession::new(duel.clone());
        let SessionProgress::Choice(session_target) = session.advance().unwrap() else {
            panic!("the session exposes the native trigger's target choice");
        };
        assert!(matches!(
            session_target.phase,
            SessionPhase::Priority(PriorityPrompt::TriggerTarget(_))
        ));
        let source = duel.pending_triggers()[0].donor;
        let context = session.public_prompt_context(A).unwrap();
        assert!(context.is_trigger_choice);
        assert_eq!(context.source_card_def, duel.card_definition(source));
        assert_eq!(
            context.source_handle,
            Some(public_handle(session.duel(), A, source))
        );
        assert!(target > request);
        let options = duel.observe(A).unwrap().candidates().unwrap();
        assert!(
            options
                .iter()
                .all(|option| option.kind == TriggerActionKind::Target as u16)
        );
        let chosen = options
            .iter()
            .position(|option| {
                duel.entry.observers[0].resolve_handle(&duel.entry.world, option.subject.unwrap())
                    == Some(rival)
            })
            .unwrap() as u16;
        let TriggerTargetSubmission::Finished {
            chain: Some(chain),
            window: Window::SpellPriority(A),
        } = duel
            .submit_trigger_target(
                A,
                TriggerTargetResponse {
                    request: target,
                    option: chosen,
                },
            )
            .unwrap()
        else {
            panic!("the selected target starts Chain priority")
        };
        duel.rebuild_observers(None).unwrap();
        let chain_items = duel.observe(B).unwrap().public_chain_items();
        let trigger = chain_items.last().unwrap();
        let handle = |object| public_handle(&duel, B, object);
        assert_eq!(trigger.chain_id, chain);
        assert_eq!(trigger.source_handle, Some(handle(source)));
        assert_eq!(trigger.declared_card_def, duel.card_definition(source));
        assert_eq!(trigger.target_handles, [handle(rival)]);
        assert!(!trigger.is_scoring_trigger);
        duel.pass(A).unwrap();
        duel.pass(B).unwrap();
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        assert_eq!(
            duel.advance_effect(32).unwrap(),
            ChainProgress::CleaningUp {
                id: chain,
                entered: None
            }
        );
        assert_eq!(
            duel.finish_chain_cleanup(chain).unwrap(),
            Window::ShowdownFocus(A)
        );
        assert_eq!(duel.entry.world.locate(rival.entity).unwrap().zone, field);
    }
}

fn recurve_attack<'p>(
    pack: &PackView<'p>,
    taxed: bool,
) -> (Duel<'p, Xoshiro256PlusPlus>, EntityRef) {
    let mut duel = duel(pack);
    let field = duel.zones().fields[0];
    let attacker = put(&mut duel, "veteran-poro", A, field);
    let bow = put(&mut duel, "recurve-bow", A, field);
    let free = put(&mut duel, "veteran-poro", B, field);
    if taxed {
        let scout = put(&mut duel, "navori-scout", B, field);
        let deflect = pack_symbol(duel.pack, "keyword", "Deflect").unwrap();
        assert_eq!(duel.view().has_keyword(scout, deflect), Some(true));
    }
    let relation = pack_symbol(duel.pack, "relation", "attached").unwrap();
    duel.facts.set_relation(relation, bow, attacker, true);
    duel.turn
        .priority_mut()
        .open_showdown(field, A, true)
        .unwrap();
    let event = Event {
        kind: EventKind(pack_symbol(duel.pack, "event", "attack").unwrap() as u16),
        intent_kind: IntentKind(0),
        actor: Some(A),
        cause: None,
        audience: SeatMask::from_bits(3),
        timing: TimingFlag::Last,
        payload: Committed {
            subject: Some(TriggerSubject {
                object: attacker,
                controller: A,
            }),
            from: None,
            to: Some(field),
            ..Committed::default()
        },
        lki: Vec::new(),
    };
    assert_eq!(duel.capture_event(&event, |_, _| 0).unwrap(), 1);
    duel.begin_trigger_placement().unwrap();
    (duel, free)
}

#[test]
#[ignore = "requires the signed V136 candidate at TCG_RIFTBOUND_TRIGGER_BALLOT_PACK"]
fn native_recurve_bow_opens_mandatory_targets_without_an_optional_step() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let (mut duel, free) = recurve_attack(&pack, false);
    let PriorityPrompt::TriggerTarget(TriggerTargetPrompt {
        request,
        actor: A,
        stage: TriggerTargetStage::Target,
    }) = duel.open_priority(standard, &[]).unwrap()
    else {
        panic!("Recurve Bow is mandatory")
    };
    let [target] = duel.observe(A).unwrap().candidates().unwrap() else {
        panic!("the single enemy is offered")
    };
    assert_eq!(target.kind, TriggerActionKind::Target as u16);
    assert_eq!(
        duel.entry.observers[0].resolve_handle(&duel.entry.world, target.subject.unwrap()),
        Some(free)
    );
    assert!(duel.observe(B).unwrap().candidates().is_none());
    let TriggerTargetSubmission::Finished {
        chain: Some(chain),
        window: Window::SpellPriority(A),
    } = duel
        .submit_trigger_target(A, TriggerTargetResponse { request, option: 0 })
        .unwrap()
    else {
        panic!("the single mandatory target finalizes placement")
    };
    let item = duel.turn.priority().chain().last().unwrap();
    assert_eq!(item.id, chain);
    let Item::Trigger { declared, .. } = &item.payload else {
        panic!("expected a triggered ability")
    };
    assert_eq!(declared, &[free]);
}

#[test]
#[ignore = "requires the signed V136 candidate at TCG_RIFTBOUND_TRIGGER_BALLOT_PACK"]
fn native_recurve_bow_offers_an_untaxed_target_alongside_a_deflect_unit() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let (mut duel, free) = recurve_attack(&pack, true);
    let PriorityPrompt::TriggerTarget(prompt) = duel.open_priority(standard, &[]).unwrap() else {
        panic!("both legal targets are offered in the ordinary protected ballot");
    };
    let view = duel.observe(A).unwrap();
    let actions = view.candidates().unwrap();
    assert_eq!(actions.len(), 2);
    let observer = &duel.entry.observers[0];
    let option = actions
        .iter()
        .position(|action| {
            observer.resolve_handle(duel.world(), action.subject.unwrap()) == Some(free)
        })
        .unwrap();
    assert_eq!(duel.pending_triggers().len(), 1);
    assert!(duel.turn.priority().chain().is_empty());
    let TriggerTargetSubmission::Finished {
        chain: Some(_),
        window: Window::SpellPriority(A),
    } = duel
        .submit_trigger_target(
            A,
            TriggerTargetResponse {
                request: prompt.request,
                option: option.try_into().unwrap(),
            },
        )
        .unwrap()
    else {
        panic!("the untaxed target announces without a fee ballot");
    };
}
