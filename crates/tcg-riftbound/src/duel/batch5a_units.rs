//! Physical play receipts and independent activation prices.
use super::batch4_burrow::*;
use super::*;
use crate::resources::{RuneDomain, printed_box};

const B: SeatId = SeatId::new(1).unwrap();
const GUIDE: &str = "riftbound:piltovan-guidebot";
const MARAUDER: &str = "riftbound:legion-marauder";

fn might(duel: &Game<'_>, unit: EntityRef) -> i32 {
    duel.view()
        .derived_stat(unit, pack_symbol(duel.pack, "stat", "might").unwrap())
        .unwrap()
}

fn empowerment_options(session: &Session<'_>, unit: EntityRef) -> Vec<(u16, ActionCost)> {
    let view = session.observe(A).unwrap();
    let handle = public_projection_tests::handle(session.duel(), A, unit);
    view.candidates()
        .unwrap()
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            c.kind == PriorityActionKind::ActivateGear as u16 && c.subject == Some(handle)
        })
        .map(|(i, c)| (i as u16, view.priority_cost(c.cost_ref).unwrap()))
        .collect()
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn marauder_quotes_each_empower_payment_and_disables_both_after_either() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (energy, body) in [(0, 0), (1, 0), (0, 1), (2, 2)] {
        let mut duel = funded(&pack, energy, 0, 0);
        let power = duel.rules.runes.power(RuneDomain::Body);
        duel.resources.set(A, power, body).unwrap();
        let base = zone(&duel, SeatZone::Base);
        let unit = place(&mut duel, MARAUDER, A, base);
        let mut session = Session::new(duel);
        let request = next(&mut session);
        assert_eq!(might(session.duel(), unit), 2);
        let options = empowerment_options(&session, unit);
        assert_eq!(
            options.len(),
            usize::from(energy > 0) + usize::from(body > 0)
        );
        for price in [
            ActionCost {
                energy: 1,
                power: 0,
            },
            ActionCost {
                energy: 0,
                power: 1,
            },
        ] {
            if price.energy > energy || price.power > body {
                continue;
            }
            let (i, _) = options.iter().find(|(_, cost)| *cost == price).unwrap();
            let mut trial = session.clone();
            trial
                .submit(A, request.request, &SessionInput::Option(*i))
                .unwrap();
            settle(&mut trial);
            let game = trial.duel();
            assert_eq!(balance(game)[0], energy - price.energy);
            assert_eq!(game.resources.amount(A, power), Some(body - price.power));
            assert_eq!(
                game.counter(unit, game.rules.showdown_members.empowered_counter()),
                Some(1)
            );
            assert_eq!(might(game, unit), 3);
            assert!(empowerment_options(&trial, unit).is_empty());
        }
    }
}

fn play(session: &mut Session<'_>, source: EntityRef, kind: PriorityActionKind) -> SessionRequest {
    let actor = next(session).actor;
    let handle = public_projection_tests::handle(session.duel(), actor, source);
    let base = session.duel().zones().owned(actor, SeatZone::Base).unwrap();
    choose(session, |c| {
        c.kind == kind as u16
            && c.subject == Some(handle)
            && (kind != PriorityActionKind::PlayUnit || c.aux == u16::from(base.0))
    });
    let mut request = settle(session);
    if matches!(
        request.phase,
        SessionPhase::Priority(PriorityPrompt::SpellResources { .. })
    ) {
        choose(session, |a| a.kind == crate::spells::CONTINUE_SPELL_PAYMENT);
        request = settle(session);
    }
    request
}

fn decide(session: &mut Session<'_>, accept: bool) {
    let request = next(session);
    assert!(matches!(
        request.phase,
        SessionPhase::Priority(PriorityPrompt::TriggerTarget(TriggerTargetPrompt {
            stage: TriggerTargetStage::Optional,
            ..
        }))
    ));
    assert_eq!(request.actor, A);
    session
        .submit(
            A,
            request.request,
            &SessionInput::Option(u16::from(!accept)),
        )
        .unwrap();
    settle(session);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn guidebot_observes_other_friendly_cards_and_each_accepted_set_replaces_the_last() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = funded(&pack, 30, 5, 5);
    duel.resources
        .set(A, duel.rules.runes.power(RuneDomain::Mind), 5)
        .unwrap();
    let hand = zone(&duel, SeatZone::Hand);
    let source = place(&mut duel, GUIDE, A, hand);
    let unit = place(&mut duel, MARAUDER, A, hand);
    let spell = place(&mut duel, "riftbound:progress-day", A, hand);
    let gear = place(&mut duel, "riftbound:b-f-sword", A, hand);
    let poro = place(&mut duel, "riftbound:daring-poro", A, hand);
    let enemy = duel.zones().owned(B, SeatZone::Base).unwrap();
    let other = place(&mut duel, GUIDE, B, enemy);
    let mut session = Session::new(duel);
    let request = play(&mut session, source, PriorityActionKind::PlayUnit);
    assert!(matches!(
        request.phase,
        SessionPhase::Priority(PriorityPrompt::Choice { .. })
    ));
    let bot = session.duel().world().bind_entity(source.entity).unwrap();
    let mut expected = 3;
    for (card, kind, accept) in [
        (unit, PriorityActionKind::PlayUnit, true),
        (spell, PriorityActionKind::PlaySpell, true),
        (poro, PriorityActionKind::PlayUnit, false),
        (gear, PriorityActionKind::PlayGear, true),
    ] {
        let printed = printed_box(pack.body, session.duel().card_definition(card).unwrap())
            .unwrap()
            .energy;
        play(&mut session, card, kind);
        decide(&mut session, accept);
        if accept {
            expected = printed as i32;
        }
        assert_eq!(might(session.duel(), bot), expected);
        assert_eq!(might(session.duel(), other), 3);
    }
    choose(&mut session, |c| {
        c.kind == PriorityActionKind::EndTurn as u16
    });
    assert_eq!(settle(&mut session).actor, B);
    assert_eq!(might(session.duel(), bot), 3);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn guidebot_sets_printed_energy_before_buff_even_when_the_play_was_discounted() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = funded(&pack, 12, 2, 0);
    let base = zone(&duel, SeatZone::Base);
    let hand = zone(&duel, SeatZone::Hand);
    let bot = place(&mut duel, GUIDE, A, base);
    place(&mut duel, "riftbound:daring-poro", A, base);
    let daisy = place(&mut duel, "riftbound:daisy", A, hand);
    let printed = printed_box(pack.body, duel.card_definition(daisy).unwrap())
        .unwrap()
        .energy;
    let buff = pack_symbol(pack.body, "counter", "buff").unwrap();
    duel.add_counters(
        Origin {
            source: bot,
            actor: A,
            chain_item: None,
        },
        &[bot],
        buff,
        1,
    )
    .unwrap();
    assert_eq!(might(&duel, bot), 4);
    let mut session = Session::new(duel);
    play(&mut session, daisy, PriorityActionKind::PlayUnit);
    assert!(12 - balance(session.duel())[0] < printed);
    decide(&mut session, true);
    assert_eq!(might(session.duel(), bot), printed as i32 + 1);
}
