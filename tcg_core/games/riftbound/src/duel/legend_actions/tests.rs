use std::{
    fs,
    io::{BufRead, BufReader},
};

use tcg_core::{EntityId, random::ScriptedRng};
use tcg_pack::{
    DeckSpec, PackView,
    game_pack::{PackBytes, read_pack},
};

use crate::{
    ballots::PriorityActionKind,
    legend_resources::{LEGEND_RESOURCE_ACTION, SpendingScope},
    setup::{Opening, OpeningProgress, READY},
    turn::EXHAUSTED,
};

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();

fn archive() -> PackBytes {
    let path = std::env::var_os("TCG_RIFTBOUND_V136_PACK")
        .expect("set TCG_RIFTBOUND_V136_PACK to the signed 491 or newer candidate");
    let bytes = fs::read(path).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

fn seed_340() -> serde_json::Value {
    let path = std::env::var_os("TCG_RIFTBOUND_OPENING_ORACLE")
        .expect("set TCG_RIFTBOUND_OPENING_ORACLE to the V136 tournament matrix transcript");
    BufReader::new(fs::File::open(path).unwrap())
        .lines()
        .map(|line| serde_json::from_str(&line.unwrap()).unwrap())
        .find(|row: &serde_json::Value| row["seed"] == 340)
        .unwrap()
}

fn first_main<'a>(
    pack: &PackView<'_>,
    witness: &serde_json::Value,
    tape: &'a [u64],
) -> DuelEntry<ScriptedRng<'a>> {
    let decks: [DeckSpec; 2] = [
        include_str!(
            "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-13.json"
        ),
        include_str!(
            "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
        ),
    ]
    .map(|source| {
        serde_json::from_value(
            serde_json::from_str::<serde_json::Value>(source).unwrap()["deck"].clone(),
        )
        .unwrap()
    });
    let mut opening =
        Opening::new(pack, [&decks[0], &decks[1]], None, ScriptedRng::new(tape)).unwrap();
    for step in witness["mulligans"].as_array().unwrap() {
        let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
            panic!("mulligan ballot not available")
        };
        let view = opening.observe(actor).unwrap();
        let handles: Vec<_> = step["answer"]
            .as_array()
            .unwrap()
            .iter()
            .map(|index| {
                view.candidates().unwrap()[index.as_u64().unwrap() as usize]
                    .subject
                    .unwrap()
            })
            .collect();
        opening
            .submit_mulligan(actor, request_id, &handles)
            .unwrap();
    }
    opening.finish_empty_beginning().unwrap();
    opening.into_first_main().unwrap()
}

fn option(duel: &Duel<'_, ScriptedRng<'_>>, action: u16, physical: Option<u16>) -> u16 {
    let view = duel.observe(B).unwrap();
    let cache = &duel.entry.observers[1];
    let choices = view.candidates().expect("B's live private ballot");
    let index = choices
        .iter()
        .position(|candidate| {
            candidate.kind == action
                && candidate
                    .subject
                    .and_then(|handle| cache.resolve_handle(duel.world(), handle))
                    .map(|reference| reference.entity.0 + 1)
                    == physical
        })
        .unwrap();
    u16::try_from(index).unwrap()
}

#[test]
#[ignore = "requires the signed V136 candidate and a read-only tournament first-decision transcript"]
fn seed_340_duel_binds_private_fire_payment_and_preserves_a_prior_pass() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let witness = seed_340();
    let tape: Vec<_> = witness["random"]
        .as_array()
        .unwrap()
        .iter()
        .map(|pick| {
            let upper = u128::from(pick[0].as_u64().unwrap());
            let number = u128::from(pick[1].as_u64().unwrap());
            ((((2 * number) + 1) << 63) / upper) as u64
        })
        .collect();
    let mut duel = Duel::from_opening(&pack, first_main(&pack, &witness, &tape)).unwrap();
    let default_routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let PriorityPrompt::Choice { request, actor: B } =
        duel.open_priority(default_routes, &[]).unwrap()
    else {
        panic!("expected B's first Main")
    };
    let gear = option(&duel, PriorityActionKind::PlayGear as u16, Some(87));
    let answer = PriorityResponse {
        request,
        option: gear,
    };
    let PrioritySubmission::DeploymentResources(resource_request) =
        duel.submit_priority(B, answer, default_routes).unwrap()
    else {
        panic!("Poro Snax should wait for its scoped Power")
    };
    assert_eq!(
        duel.open_priority(default_routes, &[]).unwrap(),
        PriorityPrompt::DeploymentResources {
            request: resource_request,
            actor: B,
        }
    );
    assert!(duel.observe(A).unwrap().candidates().is_none());
    assert_eq!(duel.observe(B).unwrap().candidates().unwrap().len(), 1);
    let fire = option(&duel, LEGEND_RESOURCE_ACTION, Some(57));
    let response = PriorityResponse {
        request: resource_request,
        option: fire,
    };
    let scope = duel
        .rules
        .deployment
        .legend_resources()
        .resource_id(SpendingScope::Gear)
        .unwrap();
    let fire_id = EntityId(56);
    let poro_id = EntityId(86);
    let hand = duel.zones().owned(B, SeatZone::Hand).unwrap();
    assert_eq!(duel.world().entity(fire_id).unwrap().orientation, READY);
    assert_eq!(duel.world().locate(poro_id).unwrap().zone, hand);
    assert_eq!(duel.resources.amount(B, scope), Some(0));
    assert!(duel.submit_deployment_resources(A, response).is_err());
    let PrioritySubmission::LegendResource(receipt) =
        duel.submit_deployment_resources(B, response).unwrap()
    else {
        panic!("expected an immediate Legend receipt")
    };
    assert_eq!(
        (receipt.scope, receipt.source.entity),
        (SpendingScope::Gear, fire_id)
    );
    assert_eq!(duel.world().entity(fire_id).unwrap().orientation, EXHAUSTED);
    assert_eq!(duel.world().locate(poro_id).unwrap().zone, hand);
    assert_eq!(duel.resources.amount(B, scope), Some(1));
    assert!(duel.turn().priority().chain().is_empty());
    assert!(duel.submit_deployment_resources(B, response).is_err());

    let PriorityPrompt::DeploymentResources { request, actor: B } =
        duel.open_priority(default_routes, &[]).unwrap()
    else {
        panic!("only the renewed Continue ballot should be presented")
    };
    assert_ne!(request, resource_request);
    assert!(duel.observe(A).unwrap().candidates().is_none());
    assert_eq!(duel.observe(B).unwrap().candidates().unwrap().len(), 1);
    let continuation = option(&duel, CONTINUE_DEPLOYMENT_PAYMENT, None);
    let PrioritySubmission::Deployment(chain) = duel
        .submit_deployment_resources(
            B,
            PriorityResponse {
                request,
                option: continuation,
            },
        )
        .unwrap()
    else {
        panic!("Continue must commit the deployment")
    };
    assert_eq!(duel.resources.amount(B, scope), Some(0));
    let paid = match &duel.turn().priority().chain()[0].payload {
        Item::Deployment(deployment) => &deployment.paid.receipt,
        _ => panic!("Fire did not go on the Chain"),
    };
    assert_eq!(paid.spent_amount(B, scope), 1);
    let ChainProgress::CleaningUp {
        id,
        entered: Some(entered),
    } = duel
        .begin_chain_resolution(FizzlePolicy::LoseItemIfAllTargetsFail)
        .unwrap()
    else {
        panic!("paid Gear should enter through the archived deployment route")
    };
    assert_eq!(id, chain);
    assert_eq!(entered.object.entity, poro_id);
    assert_eq!(
        duel.world().locate(poro_id).unwrap().zone,
        duel.zones().owned(B, SeatZone::Base).unwrap()
    );

    let mut direct = Duel::from_opening(&pack, first_main(&pack, &witness, &tape)).unwrap();
    let field = direct.zones().fields[0];
    direct
        .turn
        .priority_mut()
        .open_showdown(field, A, false)
        .unwrap();
    assert_eq!(direct.pass(A).unwrap(), Window::ShowdownFocus(B));
    let PriorityPrompt::Choice { request, actor: B } =
        direct.open_priority(default_routes, &[]).unwrap()
    else {
        panic!("B's Focus is an ordinary priority window")
    };
    let activate = option(&direct, LEGEND_RESOURCE_ACTION, Some(57));
    assert!(matches!(
        direct
            .submit_priority(
                B,
                PriorityResponse {
                    request,
                    option: activate
                },
                default_routes
            )
            .unwrap(),
        PrioritySubmission::LegendResource(_)
    ));
    assert_eq!(direct.turn().priority().consecutive_passes(), 1);
    assert!(direct.turn().priority().chain().is_empty());
    assert_eq!(direct.turn().priority().window(), Window::ShowdownFocus(B));
    assert_eq!(direct.pass(B).unwrap(), Window::FinishShowdown);
}
