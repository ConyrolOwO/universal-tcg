use std::fs;

use tcg_core::{SnapshotIdentity, observation::ObservationError, random::ScriptedRng};
use tcg_ir::activation_spec::read_activation_spec;
use tcg_pack::{
    ArchivedSlotStatus, DeckEntry, DeckMeta, DeckSpec,
    game_pack::{PackBytes, read_pack},
};

use super::*;
use crate::{
    ballots::{ACCELERATE, DeferredRule, PriorityActionKind},
    resources::RuneActionKind,
    setup::{Opening, OpeningProgress},
    turn::EXHAUSTED,
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const SNAPSHOT: &str = "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f";
const OPENING: &str = include_str!("../../../setup/tests/v136-seed-1.txt");
const OPENING_2: &str = include_str!("../../../setup/tests/v136-seed-2.txt");

fn archive() -> PackBytes {
    let path = std::env::var_os("TCG_RIFTBOUND_V136_PACK")
        .expect("set TCG_RIFTBOUND_V136_PACK to the frozen V136 Constructed candidate");
    let bytes = fs::read(path).unwrap();
    let mut archive = PackBytes::with_capacity(bytes.len());
    archive.extend_from_slice(&bytes);
    archive
}

fn bashful_deck() -> DeckSpec {
    let entry = |slug, count| DeckEntry {
        card_id: format!("riftbound:{slug}"),
        count,
        preferred_printing_id: None,
    };
    let main = [
        "apprentice-smith",
        "clockwork-keeper",
        "forecaster",
        "icevale-archer",
        "lonely-poro",
        "mournful-witness",
        "mutated-mouser",
        "otterpus",
        "plundering-poro",
        "scuttle-crab",
        "stalwart-poro",
        "steel-paws",
        "watchful-sentry",
    ];
    let fields = [
        "black-flame-altar",
        "void-gate",
        "heisho-shell-of-the-world",
    ];
    DeckSpec {
        game_id: "riftbound".into(),
        name: "V136 Bashful Bloom".into(),
        target_format: Some("standard".into()),
        sections: [
            ("legend", vec![entry("bashful-bloom", 1)]),
            ("chosen_champion", vec![entry("lillia-fae-fawn", 1)]),
            (
                "main",
                main.into_iter().map(|slug| entry(slug, 3)).collect(),
            ),
            (
                "runes",
                ["mind-rune", "calm-rune"]
                    .into_iter()
                    .cycle()
                    .take(12)
                    .map(|slug| entry(slug, 1))
                    .collect(),
            ),
            (
                "battlefields",
                fields.into_iter().map(|slug| entry(slug, 1)).collect(),
            ),
        ]
        .into_iter()
        .map(|(section, cards)| (section.into(), cards))
        .collect(),
        metadata: DeckMeta::default(),
    }
}

fn tape(opening: &str) -> Vec<u64> {
    opening
        .lines()
        .find_map(|line| line.strip_prefix("random|"))
        .unwrap()
        .split(',')
        .map(|pick| {
            let (upper, pick) = pick.split_once(':').unwrap();
            let upper: u128 = upper.parse().unwrap();
            let pick: u128 = pick.parse().unwrap();
            ((((2 * pick) + 1) << 63) / upper) as u64
        })
        .collect()
}

fn open_seed<'p, 'r>(pack: &PackView<'p>, tape: &'r [u64]) -> Duel<'p, ScriptedRng<'r>> {
    open_bashful(pack, tape, Some(A), [(A, &[3, 0]), (B, &[2])])
}

fn open_bashful<'p, 'r>(
    pack: &PackView<'p>,
    tape: &'r [u64],
    first: Option<SeatId>,
    answers: [(SeatId, &[usize]); 2],
) -> Duel<'p, ScriptedRng<'r>> {
    assert_eq!(pack.header.snapshot_id, SNAPSHOT);
    let deck = bashful_deck();
    let mut opening = Opening::new(pack, [&deck, &deck], first, ScriptedRng::new(tape)).unwrap();
    for (seat, picks) in answers {
        let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
            panic!("expected the signed opening mulligan");
        };
        assert_eq!(actor, seat);
        let observed = opening.observe(seat).unwrap();
        let options = observed.candidates().unwrap();
        let selected: Vec<_> = picks
            .iter()
            .map(|&index| options[index].subject.unwrap())
            .collect();
        opening
            .submit_mulligan(seat, request_id, &selected)
            .unwrap();
    }
    opening.finish_empty_beginning().unwrap();
    Duel::from_opening(pack, opening.into_first_main().unwrap()).unwrap()
}

fn ordinary_route(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

fn signed_identity(pack: &PackView<'_>) -> SnapshotIdentity {
    SnapshotIdentity {
        pack_sha256: pack.header.content_sha256,
        ir_abi_version: pack.header.ir_abi_version,
        dialect_abi_version: pack.header.dialect_abi_version,
    }
}

fn options(duel: &Duel<'_, impl RngSource + Clone>, seat: SeatId) -> Vec<(u16, u16, u16)> {
    let view = duel.observe(seat).unwrap();
    let cache = &duel.entry.observers[usize::from(seat.index())];
    let own_base = duel.zones().owned(seat, SeatZone::Base).unwrap();
    view.candidates()
        .unwrap()
        .iter()
        .map(|option| {
            let physical = option.subject.map_or(0, |subject| {
                cache
                    .resolve_handle(duel.world(), subject)
                    .unwrap()
                    .entity
                    .0
                    + 1
            });
            let energy = view.priority_cost(option.cost_ref).map_or(0, |cost| {
                assert_eq!(cost.power, 0);
                assert_eq!(option.aux, u16::from(own_base.0));
                assert_eq!(option.flags & ACCELERATE, 0);
                u16::try_from(cost.energy).unwrap()
            });
            (option.kind, physical, energy)
        })
        .collect()
}

fn request(duel: &mut Duel<'_, impl RngSource + Clone>, seat: SeatId) -> NonZeroU32 {
    let PriorityPrompt::Choice { request, actor } =
        duel.open_priority(ordinary_route, &[]).unwrap()
    else {
        panic!("expected a seat-local priority prompt");
    };
    assert_eq!(actor, seat);
    assert_eq!(
        duel.observe(seat).unwrap().priority_request(),
        Some(request)
    );
    let other = SeatId::new(seat.index() ^ 1).unwrap();
    let other_view = duel.observe(other).unwrap();
    assert!(other_view.priority_request().is_none());
    assert!(other_view.candidates().is_none());
    request
}

fn members(duel: &Duel<'_, impl RngSource + Clone>, seat: SeatId, role: SeatZone) -> Vec<u16> {
    let zone = duel.zones().owned(seat, role).unwrap();
    duel.world()
        .members(zone)
        .unwrap()
        .iter()
        .map(|id| id.0 + 1)
        .collect()
}

#[test]
#[ignore = "requires a real V136 candidate translating Clockwork Keeper at TCG_RIFTBOUND_V136_PACK"]
fn v136_clockwork_private_fee_and_native_completion_in_seed_2() {
    use crate::deployment::OptionalDeploymentAnswer::{Pay, Skip};

    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let tape = tape(OPENING_2);
    for paid in [true, false] {
        let mut duel = open_bashful(&pack, &tape, None, [(B, &[3, 1]), (A, &[])]);
        let main = request(&mut duel, B);
        let unit = PriorityActionKind::PlayUnit as u16;
        let recycle = RuneActionKind::Recycle as u16;
        let exhaust = RuneActionKind::Exhaust as u16;
        let end = PriorityActionKind::EndTurn as u16;
        let pass = PriorityActionKind::Pass as u16;
        assert_eq!(
            options(&duel, B),
            [
                (unit, 65, 2),
                (unit, 61, 2),
                (unit, 62, 2),
                (unit, 68, 2),
                (unit, 76, 2),
                (exhaust, 98, 0),
                (recycle, 98, 0),
                (exhaust, 99, 0),
                (recycle, 99, 0),
                (end, 0, 0)
            ]
        );
        let before = duel.world().snapshot(signed_identity(&pack)).unwrap();
        let pools = duel.resources.clone();
        let declaration = PriorityResponse {
            request: main,
            option: 2,
        };
        let PrioritySubmission::DeploymentPayment(fee) = duel
            .submit_priority(B, declaration, ordinary_route)
            .unwrap()
        else {
            panic!("Clockwork Keeper requires the signed optional payment");
        };
        assert_eq!(
            duel.world().snapshot(signed_identity(&pack)).unwrap(),
            before
        );
        assert_eq!(duel.resources, pools);
        assert_eq!(
            duel.open_priority(ordinary_route, &[]).unwrap(),
            PriorityPrompt::DeploymentPayment {
                request: fee,
                actor: B
            }
        );
        let view = duel.observe(B).unwrap();
        assert!(view.candidates().is_none());
        let (id, fees) = view.deployment_payment().unwrap();
        assert_eq!(id, fee);
        assert_eq!(
            fees.iter()
                .map(|option| (option.answer, option.calm))
                .collect::<Vec<_>>(),
            [(Pay, Some(1)), (Skip, None)]
        );
        assert!(duel.observe(A).unwrap().deployment_payment().is_none());
        let answer = PriorityResponse {
            request: fee,
            option: u16::from(!paid),
        };
        for (actor, response, error) in [
            (A, answer, BallotError::WrongSeat),
            (B, declaration, BallotError::StaleRequest),
            (
                B,
                PriorityResponse {
                    option: 2,
                    ..answer
                },
                BallotError::InvalidOption,
            ),
        ] {
            let received = duel.submit_deployment_payment(actor, response).unwrap_err();
            assert_eq!(received.downcast_ref::<BallotError>(), Some(&error));
        }
        assert_eq!(
            duel.world().snapshot(signed_identity(&pack)).unwrap(),
            before
        );
        assert_eq!(duel.resources, pools);
        let id = duel.submit_deployment_payment(B, answer).unwrap();
        assert!(duel.submit_deployment_payment(B, answer).is_err());
        assert_eq!(members(&duel, B, SeatZone::Chain), [62]);
        assert_eq!(
            members(&duel, B, SeatZone::Runes),
            if paid { &[98][..] } else { &[98, 99][..] }
        );
        let ChainProgress::CleaningUp {
            entered: Some(_), ..
        } = duel
            .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap()
        else {
            panic!("the unit resolves without a response window");
        };
        assert_eq!(members(&duel, B, SeatZone::Base), [62]);

        if paid {
            duel.begin_trigger_placement().unwrap();
            assert_eq!(duel.trigger_placement_options().collect::<Vec<_>>(), [0]);
            let draw = duel
                .place_trigger(
                    B,
                    0,
                    Announcement {
                        accepted: true,
                        targets: Default::default(),
                        payment: None,
                    },
                )
                .unwrap()
                .unwrap();
            assert_eq!(
                duel.finish_trigger_placement().unwrap(),
                Window::SpellPriority(B)
            );
            for (seat, ballot) in [
                (B, vec![(recycle, 98, 0), (pass, 0, 0)]),
                (A, vec![(pass, 0, 0)]),
            ] {
                let player_request = request(&mut duel, seat);
                assert_eq!(options(&duel, seat), ballot);
                duel.submit_priority(
                    seat,
                    PriorityResponse {
                        request: player_request,
                        option: (ballot.len() - 1) as u16,
                    },
                    ordinary_route,
                )
                .unwrap();
            }
            duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
                .unwrap();
            assert_eq!(
                duel.advance_effect(16).unwrap(),
                ChainProgress::CleaningUp {
                    id: draw,
                    entered: None
                }
            );
            assert_eq!(duel.finish_chain_cleanup(draw).unwrap(), Window::Main(B));
            assert_eq!(members(&duel, B, SeatZone::Hand), [65, 61, 68, 76, 63]);
        } else {
            assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(B));
            assert_eq!(members(&duel, B, SeatZone::Hand), [65, 61, 68, 76]);
        }
    }
}

#[test]
#[ignore = "requires an actual V136 candidate translating Forecaster at TCG_RIFTBOUND_V136_PACK"]
fn v136_forecaster_predicts_one_private_physical_card_in_seed_2() {
    use crate::predict::{PredictActionKind, PredictDecision, PredictEventKind};

    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let tape = tape(OPENING_2);
    for recycle in [false, true] {
        let mut duel = open_bashful(&pack, &tape, None, [(B, &[3, 1]), (A, &[])]);
        let priority_request = request(&mut duel, B);
        assert_eq!(
            options(&duel, B)[0],
            (PriorityActionKind::PlayUnit as u16, 65, 2)
        );
        let PrioritySubmission::Deployment(_) = duel
            .submit_priority(
                B,
                PriorityResponse {
                    request: priority_request,
                    option: 0,
                },
                ordinary_route,
            )
            .unwrap()
        else {
            panic!("the original Forecaster must be deployable");
        };
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        assert_eq!(duel.pending_triggers().len(), 1);
        assert_eq!(duel.pending_triggers()[0].origin.source.entity.0 + 1, 65);
        duel.begin_trigger_placement().unwrap();
        let vision = duel
            .place_trigger(
                B,
                0,
                Announcement {
                    accepted: true,
                    targets: Default::default(),
                    payment: None,
                },
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            duel.finish_trigger_placement().unwrap(),
            Window::SpellPriority(B)
        );
        for seat in [B, A] {
            let pass_request = request(&mut duel, seat);
            let option = options(&duel, seat)
                .iter()
                .position(|&(kind, _, _)| kind == PriorityActionKind::Pass as u16)
                .unwrap() as u16;
            duel.submit_priority(
                seat,
                PriorityResponse {
                    request: pass_request,
                    option,
                },
                ordinary_route,
            )
            .unwrap();
        }
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        assert!(matches!(
            duel.advance_effect(32).unwrap(),
            ChainProgress::Effect(Progress::NeedChoice(_))
        ));
        let PriorityPrompt::Predict { request, actor } =
            duel.open_priority(ordinary_route, &[]).unwrap()
        else {
            panic!("the grant requires a private Predict choice");
        };
        assert_eq!(actor, B);
        let zone = duel.zones().owned(B, SeatZone::Deck).unwrap();
        let observer = duel.observe(B).unwrap();
        assert_eq!(observer.predict_request(), Some(request));
        let options = observer.candidates().unwrap();
        assert_eq!(
            options
                .iter()
                .map(|candidate| candidate.kind)
                .collect::<Vec<_>>(),
            [
                PredictActionKind::Keep as u16,
                PredictActionKind::Recycle as u16
            ]
        );
        assert_eq!(observer.choice_schema(), Some(ChoiceSchema::Option));
        let handle = options[0].subject.unwrap();
        assert_eq!(options[1].subject, Some(handle));
        let viewed = duel.entry.observers[1]
            .resolve_handle(duel.world(), handle)
            .unwrap();
        assert_eq!(viewed.entity.0 + 1, 63);
        assert_eq!(observer.known_deck_positions()[0].slot, 0);
        let unknown = duel.observe(A).unwrap();
        assert!(unknown.predict_request().is_none());
        assert!(unknown.predict_events().next().is_none());
        assert!(unknown.candidates().is_none());
        assert!(unknown.cards_in(zone).unwrap().is_empty());
        assert!(unknown.known_deck_positions().is_empty());
        let total = unknown.zone_total(zone);
        let hidden_order = members(&duel, B, SeatZone::Deck);
        assert_eq!(hidden_order[0], 63);
        let answer = PriorityResponse {
            request,
            option: u16::from(recycle),
        };
        assert!(duel.submit_predict(A, answer).is_err());
        assert_eq!(members(&duel, B, SeatZone::Deck), hidden_order);
        let mut progress = duel.submit_predict(B, answer).unwrap();
        assert!(duel.submit_predict(B, answer).is_err());
        if progress == ChainProgress::Effect(Progress::Running) {
            progress = duel.advance_effect(32).unwrap();
        }
        assert_eq!(
            progress,
            ChainProgress::CleaningUp {
                id: vision,
                entered: None
            }
        );
        assert_eq!(duel.finish_chain_cleanup(vision).unwrap(), Window::Main(B));
        let known = duel.observe(B).unwrap();
        let positions = known.known_deck_positions();
        assert_eq!(positions.len(), 1);
        assert_eq!(positions[0].slot, if recycle { 33 } else { 0 });
        assert_eq!(positions[0].handle, handle);
        let actor_events: Vec<_> = known.predict_events().map(|event| event.kind).collect();
        if recycle {
            assert_eq!(
                actor_events,
                [
                    PredictEventKind::Looked,
                    PredictEventKind::Resolved(PredictDecision::Recycle),
                    PredictEventKind::Recycled,
                ],
            );
        } else {
            assert_eq!(
                actor_events,
                [
                    PredictEventKind::Looked,
                    PredictEventKind::Resolved(PredictDecision::Keep)
                ],
            );
        }
        let unknown = duel.observe(A).unwrap();
        assert_eq!(unknown.zone_total(zone), total);
        assert!(unknown.cards_in(zone).unwrap().is_empty());
        assert!(unknown.predict_events().next().is_none());
    }
}

#[test]
#[ignore = "requires the real V136 Constructed candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_native_duel_replays_bashful_seed_1_priority_actions() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let tape = tape(OPENING);
    let mut duel = open_seed(&pack, &tape);
    let snapshot = signed_identity(&pack);
    let unit = PriorityActionKind::PlayUnit as u16;
    let exhaust = RuneActionKind::Exhaust as u16;
    let recycle = RuneActionKind::Recycle as u16;
    let end = PriorityActionKind::EndTurn as u16;

    // Frozen V136 release 6fe85e10ada222758628ce1af115ac8d16e2bd8a3ab8370c1b48ddb4780c0ed9.
    // V1 independently replays these submitted options on the actual Bashful mirror.
    let first = request(&mut duel, A);
    assert_eq!(
        options(&duel, A),
        [
            (unit, 5, 2),
            (unit, 40, 2),
            (unit, 4, 2),
            (unit, 35, 2),
            (unit, 38, 1),
            (exhaust, 44, 0),
            (recycle, 44, 0),
            (exhaust, 48, 0),
            (recycle, 48, 0),
            (end, 0, 0),
        ]
    );
    let hand = duel.zones().owned(B, SeatZone::Hand).unwrap();
    let public = duel.observe(A).unwrap();
    assert!(public.cards_in(hand).unwrap().is_empty());
    assert_eq!(public.zone_total(hand), Some(4));
    let before = duel.world().snapshot(snapshot).unwrap();
    let pools = duel.resources.clone();
    let flow = duel.turn.priority().clone();
    let rejected = [
        (
            B,
            PriorityResponse {
                request: first,
                option: 0,
            },
            BallotError::WrongSeat,
        ),
        (
            A,
            PriorityResponse {
                request: first,
                option: 10,
            },
            BallotError::InvalidOption,
        ),
    ];
    for (seat, reply, expected) in rejected {
        let error = duel
            .submit_priority(seat, reply, ordinary_route)
            .err()
            .unwrap();
        assert_eq!(error.downcast_ref::<BallotError>(), Some(&expected));
    }

    let second = request(&mut duel, A);
    assert_ne!(first, second);
    let stale = PriorityResponse {
        request: first,
        option: 0,
    };
    let error = duel
        .submit_priority(A, stale, ordinary_route)
        .err()
        .unwrap();
    assert_eq!(
        error.downcast_ref::<BallotError>(),
        Some(&BallotError::StaleRequest)
    );
    assert_eq!(duel.world().snapshot(snapshot).unwrap(), before);
    assert_eq!(duel.resources, pools);
    assert_eq!(*duel.turn.priority(), flow);
    assert_eq!(duel.observe(A).unwrap().priority_request(), Some(second));

    let play = PriorityResponse {
        request: second,
        option: 0,
    };
    let PrioritySubmission::Deployment(id) = duel.submit_priority(A, play, ordinary_route).unwrap()
    else {
        panic!("the signed apprentice deployment must commit payment");
    };
    let Item::Deployment(item) = &duel.turn.priority().chain().last().unwrap().payload else {
        panic!("ordinary deployment uses the native Chain");
    };
    let played = item.paid.source;
    assert_eq!(played.entity.0 + 1, 5);
    assert_eq!(
        item.paid.receipt.spent_amount(A, duel.rules.runes.energy()),
        2
    );
    let committed = duel.world().snapshot(snapshot).unwrap();
    let error = duel.submit_priority(A, play, ordinary_route).err().unwrap();
    assert_eq!(
        error.downcast_ref::<BallotError>(),
        Some(&BallotError::StaleRequest)
    );
    assert_eq!(duel.world().snapshot(snapshot).unwrap(), committed);
    assert!(duel.observe(A).unwrap().candidates().is_none());
    assert_eq!(
        duel.open_priority(ordinary_route, &[]).unwrap(),
        PriorityPrompt::Wait(Window::ReadyToResolve(id))
    );

    let ChainProgress::CleaningUp {
        id: resolved,
        entered: Some(_),
    } = duel
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap()
    else {
        panic!("the signed ordinary deployment has no public response window");
    };
    assert_eq!(id, resolved);
    assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(A));
    assert_eq!(members(&duel, A, SeatZone::Base), [5]);
    assert_eq!(members(&duel, A, SeatZone::Hand), [40, 4, 35, 38]);
    assert!(members(&duel, A, SeatZone::Chain).is_empty());
    assert_eq!(members(&duel, A, SeatZone::Runes), [44, 48]);
    for id in [5, 44, 48] {
        let id = tcg_core::EntityId(id - 1);
        assert_eq!(duel.world().entity(id).unwrap().orientation, EXHAUSTED);
    }

    let third = request(&mut duel, A);
    assert_eq!(
        options(&duel, A),
        [(recycle, 44, 0), (recycle, 48, 0), (end, 0, 0)]
    );
    let reply = PriorityResponse {
        request: third,
        option: 0,
    };
    assert!(matches!(
        duel.submit_priority(A, reply, ordinary_route).unwrap(),
        PrioritySubmission::Rune(_)
    ));
    assert_eq!(members(&duel, A, SeatZone::Runes), [48]);
    assert_eq!(
        members(&duel, A, SeatZone::RuneDeck),
        [53, 47, 43, 46, 51, 52, 49, 45, 50, 42, 44]
    );

    let fourth = request(&mut duel, A);
    assert_eq!(options(&duel, A), [(recycle, 48, 0), (end, 0, 0)]);
    let reply = PriorityResponse {
        request: fourth,
        option: 1,
    };
    assert!(matches!(
        duel.submit_priority(A, reply, ordinary_route).unwrap(),
        PrioritySubmission::EndTurn
    ));
    assert_eq!(
        duel.open_priority(ordinary_route, &[]).unwrap(),
        PriorityPrompt::Wait(Window::BetweenTurns)
    );
    assert_eq!(duel.finish_ending().unwrap(), B);
    assert!(duel.awaken(false).unwrap().is_empty());
    duel.finish_beginning().unwrap();
    let count = duel.turn().base_channel_limit();
    assert_eq!(count, 3);
    duel.channel(count, 0).unwrap();
    duel.draw_for_turn().unwrap();
    duel.finish_draw().unwrap();
    assert_eq!(duel.turn().turn(), 2);
    assert_eq!(members(&duel, B, SeatZone::Hand), [91, 97, 63, 61, 94]);
    assert_eq!(members(&duel, B, SeatZone::Runes), [101, 106, 104]);
    assert_eq!(members(&duel, A, SeatZone::Base), [5]);
    assert_eq!(duel.resources, ResourcePools::default());

    request(&mut duel, B);
    let mut expected = vec![
        (unit, 91, 2),
        (unit, 97, 2),
        (unit, 63, 2),
        (unit, 61, 2),
        (unit, 94, 1),
        (unit, 58, 3),
        (exhaust, 101, 0),
        (recycle, 101, 0),
        (exhaust, 106, 0),
        (recycle, 106, 0),
        (exhaust, 104, 0),
        (recycle, 104, 0),
        (end, 0, 0),
    ];
    // The 446-slot package has no native declaration for Clockwork Keeper.
    let keeper = duel
        .world()
        .entity(tcg_core::EntityId(62))
        .unwrap()
        .definition;
    let slots = &pack.body.cards[keeper.0 as usize].slots;
    let start = slots.start.to_native() as usize;
    if pack.body.bytecode.slots[start..start + slots.len.to_native() as usize]
        .iter()
        .any(|slot| matches!(slot.status, ArchivedSlotStatus::Unimplemented))
    {
        expected.remove(2);
    }
    assert_eq!(options(&duel, B), expected);
}

#[test]
#[ignore = "requires the real V136 Constructed candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_native_duel_rejects_hidden_projection_and_hands_off_deferred_activation() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let tape = tape(OPENING);
    let mut duel = open_seed(&pack, &tape);
    let prior = request(&mut duel, A);
    let options_before = options(&duel, A);
    let hidden = duel.zones().owned(B, SeatZone::Hand).unwrap();
    let hidden = duel.world().members(hidden).unwrap()[0];
    let impossible = DeferredAction {
        rule: DeferredRule::Activation,
        source: duel.world().bind_entity(hidden),
        target: None,
        destination: None,
        ticket: 0,
    };
    let error = duel
        .open_priority(ordinary_route, &[impossible])
        .unwrap_err();
    assert_eq!(
        error.downcast_ref::<ObservationError>(),
        Some(&ObservationError::HiddenCandidate(9))
    );
    assert_eq!(duel.observe(A).unwrap().priority_request(), Some(prior));
    assert_eq!(options(&duel, A), options_before);

    let legend = duel.zones().owned(A, SeatZone::Legend).unwrap();
    let legend = duel.world().members(legend).unwrap()[0];
    let legend = duel.world().bind_entity(legend).unwrap();
    let definition = duel.world().resolve_entity(legend).unwrap().definition;
    let slots = &pack.body.cards[definition.0 as usize].slots;
    let start = slots.start.to_native();
    let slot = (start..start + slots.len.to_native())
        .find_map(|slot| read_activation_spec(pack.body, definition, slot).unwrap())
        .unwrap();
    // This focused transport case lets the authoritative caller provide a
    // verified activation with the printed four Energy available.
    duel.resources.set(A, duel.rules.runes.energy(), 4).unwrap();
    let known = DeferredAction {
        source: Some(legend),
        ticket: slot.slot_index,
        ..impossible
    };
    let PriorityPrompt::Choice { request, actor: A } =
        duel.open_priority(ordinary_route, &[known]).unwrap()
    else {
        panic!("deferred activation belongs to its Main actor");
    };
    let view = duel.observe(A).unwrap();
    let shown = view.candidates().unwrap();
    let deferred = shown
        .iter()
        .position(|option| option.kind == PriorityActionKind::Deferred as u16)
        .unwrap();
    let subject = shown[deferred].subject.unwrap();
    assert_eq!(
        duel.entry.observers[0].resolve_handle(duel.world(), subject),
        Some(legend)
    );
    let answer = PriorityResponse {
        request,
        option: deferred as u16,
    };
    let identity = signed_identity(&pack);
    let world = duel.world().snapshot(identity).unwrap();
    let turn = duel.turn.priority().clone();
    let pools = duel.resources.clone();
    assert!(matches!(
        duel.submit_priority(A, answer, ordinary_route).unwrap(),
        PrioritySubmission::Unsupported(action) if action == known
    ));
    assert_eq!(duel.world().snapshot(identity).unwrap(), world);
    assert_eq!(*duel.turn.priority(), turn);
    assert_eq!(duel.resources, pools);
    assert!(duel.observe(A).unwrap().candidates().is_none());
}
