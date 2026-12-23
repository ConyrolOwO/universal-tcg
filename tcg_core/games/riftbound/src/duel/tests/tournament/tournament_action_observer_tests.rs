use tcg_pack::game_pack::PackBytes;

use crate::{
    predict::PredictActionKind, resources::RuneDomain,
    triggers::target_ballot::TriggerTargetResponse, turn::EXHAUSTED,
};

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
);
const IRELIA: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-irelia.json"
);
const FIZZLE: FizzlePolicy = FizzlePolicy::KeepIndependentEffects;

fn archive() -> PackBytes {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

fn routes(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

fn field_fixture<'p>(pack: &PackView<'p>, card: &str) -> Duel<'p, Xoshiro256PlusPlus> {
    let original = setup_duel(pack, DECK);
    let selected = original.entry.battlefields[0].definition;
    let original_id = pack.body.cards[selected.0 as usize].card_id.to_native();
    let old_card = pack.body.strings[original_id as usize].as_str();
    let duel = setup_duel(pack, &DECK.replace(old_card, card));
    assert_eq!(
        pack.body.strings[pack.body.cards[duel.entry.battlefields[0].definition.0 as usize]
            .card_id
            .to_native() as usize]
            .as_str(),
        card
    );
    duel
}

fn fund(duel: &mut Duel<'_, Xoshiro256PlusPlus>, actor: SeatId) {
    duel.resources
        .set(actor, duel.rules.runes.energy(), 10)
        .unwrap();
    for domain in RuneDomain::ALL {
        duel.resources
            .set(actor, duel.rules.runes.power(domain), 3)
            .unwrap();
    }
}

fn select_fee(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    actor: SeatId,
    pay: bool,
) -> Option<ChainId> {
    let PriorityPrompt::TriggerFee {
        request,
        actor: chooser,
    } = duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("expected a fee ballot");
    };
    assert_eq!(actor, chooser);
    let other = SeatId::new(actor.index() ^ 1).unwrap();
    assert!(duel.observe(other).unwrap().candidates().is_none());
    let kind = if pay {
        PAY_TRIGGER_FEE
    } else {
        SKIP_TRIGGER_FEE
    };
    let option = duel
        .observe(actor)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|candidate| candidate.kind == kind)
        .unwrap() as u16;
    let response = PriorityResponse { request, option };
    assert!(duel.submit_trigger_fee(other, response).is_err());
    let TriggerTargetSubmission::Finished { chain, .. } =
        duel.submit_trigger_fee(actor, response).unwrap()
    else {
        panic!("fee election finishes registration");
    };
    chain
}

fn start_effect(duel: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) {
    let Window::SpellPriority(actor) = duel.turn.priority().window() else {
        panic!("expected the announced effect's priority");
    };
    let other = SeatId::new(actor.index() ^ 1).unwrap();
    assert_eq!(submit_pass(duel, actor), Window::SpellPriority(other));
    assert_eq!(submit_pass(duel, other), Window::ReadyToResolve(id));
    assert_eq!(
        duel.begin_chain_resolution(FIZZLE).unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
}

fn resolve(duel: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) {
    start_effect(duel, id);
    assert_eq!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    if duel.pending_triggers().is_empty() {
        duel.finish_chain_cleanup(id).unwrap();
    }
}

fn cast_at(duel: &mut Duel<'_, Xoshiro256PlusPlus>, card: &str, target: EntityRef) -> ChainId {
    let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
    let source = place(duel, card, A, hand);
    duel.cast(SpellChoice {
        actor: A,
        source,
        targets: &[vec![target]],
        chain_target: None,
    })
    .unwrap()
}

fn enter_showdown(duel: &mut Duel<'_, Xoshiro256PlusPlus>, unit: EntityRef, site: ZoneId) {
    let mut choice = duel
        .prepare_move(
            MoveCommand {
                actor: A,
                destination: site,
            },
            routes,
        )
        .unwrap();
    let index = choice
        .candidates()
        .iter()
        .position(|candidate| candidate.unit == unit)
        .unwrap();
    let MoveCommit::Applied(receipt) = duel
        .commit_move(&mut choice, &[index as u16], routes)
        .unwrap()
    else {
        panic!("expected a physical move to the site");
    };
    duel.capture_moved(receipt).unwrap();
    assert!(duel.open_move_showdown(receipt, false).unwrap());
}

fn conquer(duel: &mut Duel<'_, Xoshiro256PlusPlus>) {
    assert_eq!(submit_pass(duel, A), Window::ShowdownFocus(B));
    assert_eq!(submit_pass(duel, B), Window::FinishShowdown);
    let conquer = duel.update_showdown_control().unwrap().conquer.unwrap();
    let score = duel
        .score(
            conquer,
            ScorePolicy {
                threshold: THRESHOLD,
                battlefield_prevented: false,
                point_gain_prevented: false,
                replace_point_with_draw: None,
            },
        )
        .unwrap();
    assert!(matches!(score, BattlefieldOutcome::Scored { .. }));
}

#[test]
#[ignore = "requires the signed V136 tournament pack"]
fn v136_rippers_bay_charges_the_actual_receiver_and_only_observes_returns_from_here() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = field_fixture(&pack, "riftbound:ripper-s-bay");
    let zones = duel.zones();
    let site = zones.fields[0];
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let remote = place(&mut duel, "riftbound:veteran-poro", A, base);
    let doomed = place(&mut duel, "riftbound:veteran-poro", A, site);
    let borrowed = place(&mut duel, "riftbound:veteran-poro", B, site);
    duel.entry.world.set_controller(borrowed.entity, A).unwrap();
    fund(&mut duel, A);
    fund(&mut duel, B);
    let rune_deck = zones.owned(B, SeatZone::RuneDeck).unwrap();
    let energy = duel.rules.runes.energy();
    let spell = cast_at(&mut duel, "riftbound:retreat", remote);
    resolve(&mut duel, spell);
    assert!(duel.pending_triggers().is_empty());
    let spell = cast_at(&mut duel, "riftbound:vengeance", doomed);
    resolve(&mut duel, spell);
    assert!(duel.pending_triggers().is_empty());
    let spell = cast_at(&mut duel, "riftbound:retreat", borrowed);
    resolve(&mut duel, spell);
    let [capture] = duel.pending_triggers() else {
        panic!("the real return at Bay creates one fee for the receiving player");
    };
    assert_eq!((capture.chooser, capture.origin.actor), (B, B));
    assert_eq!(
        duel.world().locate(borrowed.entity).unwrap().zone,
        zones.owned(B, SeatZone::Hand).unwrap()
    );
    duel.begin_trigger_placement().unwrap();
    let rune = duel.world().members(rune_deck).unwrap()[0];
    for pay in [false, true] {
        let mut branch = duel.clone();
        let before = branch.resources.amount(B, energy).unwrap();
        let chain = select_fee(&mut branch, B, pay);
        assert_eq!(chain.is_some(), pay);
        if let Some(chain) = chain {
            resolve(&mut branch, chain);
        }
        assert_eq!(
            branch.resources.amount(B, energy),
            Some(before - u32::from(pay))
        );
        let expected = if pay {
            zones.owned(B, SeatZone::Runes).unwrap()
        } else {
            rune_deck
        };
        assert_eq!(
            branch.world().locate(rune).unwrap().zone,
            expected,
            "pay={pay}, rune deck={rune_deck:?}, at runes {:?}, at rune deck {:?}",
            branch
                .world()
                .members(zones.owned(B, SeatZone::Runes).unwrap()),
            branch.world().members(rune_deck)
        );
        if pay {
            assert_eq!(branch.world().entity(rune).unwrap().orientation, EXHAUSTED);
        }
    }
}

#[test]
#[ignore = "requires the signed V136 tournament pack"]
fn v136_diana_can_elect_a_fee_funded_by_scorn_of_the_moon() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let fixture = include_str!(
        "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-16.json"
    );
    let mut duel = setup_duel(
        &pack,
        &fixture.replace("riftbound:abandoned-hall", "riftbound:veiled-temple"),
    );
    let zones = duel.zones();
    let legend = zones.owned(A, SeatZone::Legend).unwrap();
    let runes = zones.owned(A, SeatZone::Runes).unwrap();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let scorn = duel
        .world()
        .bind_entity(duel.world().members(legend).unwrap()[0])
        .unwrap();
    for rune in duel.world().members(runes).unwrap().to_vec() {
        duel.entry.world.set_orientation(rune, EXHAUSTED).unwrap();
    }
    let diana = place(&mut duel, "riftbound:diana-lunari", A, base);
    enter_showdown(&mut duel, diana, zones.fields[0]);
    duel.begin_trigger_placement().unwrap();
    let select = |duel: &mut Duel<'_, Xoshiro256PlusPlus>, kind| {
        let PriorityPrompt::TriggerFee { request, actor: A } =
            duel.open_priority(routes, &[]).unwrap()
        else {
            panic!("expected Diana's pending fee");
        };
        let option = duel
            .observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|candidate| candidate.kind == kind)
            .unwrap();
        duel.submit_trigger_fee(
            A,
            PriorityResponse {
                request,
                option: option as u16,
            },
        )
        .unwrap()
    };
    assert!(matches!(
        select(&mut duel, PAY_TRIGGER_FEE),
        TriggerTargetSubmission::Choice(_)
    ));
    assert_eq!(
        duel.world().resolve_entity(scorn).unwrap().orientation,
        READY
    );
    assert!(matches!(
        select(&mut duel, crate::legend_resources::LEGEND_RESOURCE_ACTION),
        TriggerTargetSubmission::Choice(_)
    ));
    assert_eq!(
        duel.world().resolve_entity(scorn).unwrap().orientation,
        EXHAUSTED
    );
    assert!(matches!(
        select(&mut duel, crate::spells::CONTINUE_SPELL_PAYMENT),
        TriggerTargetSubmission::Finished { chain: Some(_), .. }
    ));
}

#[test]
#[ignore = "requires the signed V136 tournament pack"]
fn v136_diana_predict_is_private_until_the_current_top_is_revealed_and_drawn() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let zones = duel.zones();
    let site = zones.fields[0];
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let deck = zones.owned(A, SeatZone::Deck).unwrap();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let diana = place(&mut duel, "riftbound:diana-lunari", A, base);
    let unit = place(&mut duel, "riftbound:veteran-poro", A, deck);
    let spell = place(&mut duel, "riftbound:discipline", A, deck);
    for (slot, object) in [unit, spell].into_iter().enumerate() {
        duel.entry
            .world
            .move_entity(
                object.entity,
                Location {
                    zone: deck,
                    slot: slot as u16,
                },
                IncarnationChange::Preserve,
            )
            .unwrap();
    }
    fund(&mut duel, A);
    enter_showdown(&mut duel, diana, site);
    assert_eq!(duel.pending_triggers().len(), 1);
    duel.begin_trigger_placement().unwrap();
    let id = select_fee(&mut duel, A, true).unwrap();
    start_effect(&mut duel, id);
    assert!(matches!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::Effect(Progress::NeedChoice(_))
    ));
    let PriorityPrompt::Predict { request, actor: A } = duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("the initial private Predict ballot must be available");
    };
    assert!(duel.observe(B).unwrap().candidates().is_none());
    assert!(duel.observe(B).unwrap().known_deck_positions().is_empty());
    for (recycle, kind, object) in [
        (false, PredictActionKind::Keep, unit),
        (true, PredictActionKind::Recycle, spell),
    ] {
        let mut branch = duel.clone();
        let option = branch
            .observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|candidate| candidate.kind == kind as u16)
            .unwrap() as u16;
        let response = PriorityResponse { request, option };
        assert!(branch.submit_predict(B, response).is_err());
        branch.submit_predict(A, response).unwrap();
        assert_eq!(
            branch.advance_effect(64).unwrap(),
            ChainProgress::CleaningUp { id, entered: None }
        );
        let definition = branch.world().entity(object.entity).unwrap().definition;
        let opponent = branch.observe(B).unwrap();
        assert!(opponent.information_events().any(|event| *event
            == InformationEvent::DeckTopRevealed {
                item: id,
                player: A,
                card: definition,
            }));
        let destination = if recycle { hand } else { deck };
        assert_eq!(
            branch.world().locate(object.entity).unwrap().zone,
            destination
        );
        assert!(
            opponent
                .cards_in(destination)
                .unwrap()
                .iter()
                .any(|card| card.definition == definition)
        );
        branch.finish_chain_cleanup(id).unwrap();
        assert_eq!(branch.turn.priority().window(), Window::ShowdownFocus(A));
    }
}

#[test]
#[ignore = "requires the signed V136 tournament pack"]
fn v136_blade_dancer_consumes_power_and_exhausts_once_then_readies_through_conquer() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let fixture = IRELIA
        .replace("riftbound:targon-s-peak", "riftbound:back-alley-bar")
        .replace("riftbound:sunken-temple", "riftbound:rakelstake");
    let mut duel = setup_duel_without_abandoned_hall(&pack, &fixture);
    let zones = duel.zones();
    let legend_zone = zones.owned(A, SeatZone::Legend).unwrap();
    let legend = duel
        .world()
        .bind_entity(duel.world().members(legend_zone).unwrap()[0])
        .unwrap();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let ally = place(&mut duel, "riftbound:veteran-poro", A, base);
    duel.entry
        .world
        .set_orientation(ally.entity, EXHAUSTED)
        .unwrap();
    fund(&mut duel, A);
    let spell = cast_at(&mut duel, "riftbound:discipline", ally);
    let [capture] = duel.pending_triggers() else {
        panic!("the friendly target declaration produces Blade Dancer's optional fee");
    };
    assert_eq!(capture.origin.source, legend);
    duel.begin_trigger_placement().unwrap();
    let power = duel.rules.runes.power(RuneDomain::Body);
    let before = duel.resources.amount(A, power).unwrap();
    let blade = select_fee(&mut duel, A, true).unwrap();
    assert_eq!(duel.resources.amount(A, power), Some(before - 1));
    assert_eq!(
        duel.world().resolve_entity(legend).unwrap().orientation,
        EXHAUSTED
    );
    assert_eq!(
        duel.world().resolve_entity(ally).unwrap().orientation,
        EXHAUSTED
    );
    resolve(&mut duel, blade);
    assert_eq!(
        duel.world().resolve_entity(ally).unwrap().orientation,
        READY
    );
    resolve(&mut duel, spell);
    let site = zones.fields[0];
    let _other_ally = place(&mut duel, "riftbound:veteran-poro", A, site);
    enter_showdown(&mut duel, ally, site);
    conquer(&mut duel);
    assert_eq!(
        duel.pending_triggers().len(),
        1,
        "{:?}",
        duel.pending_triggers()
            .iter()
            .map(
                |capture| pack.body.strings[pack.body.cards[capture.donor_definition.0 as usize]
                    .card_id
                    .to_native() as usize]
                    .as_str()
            )
            .collect::<Vec<_>>()
    );
    duel.begin_trigger_placement().unwrap();
    let blade = select_fee(&mut duel, A, true).unwrap();
    resolve(&mut duel, blade);
    assert_eq!(
        duel.world().resolve_entity(legend).unwrap().orientation,
        READY
    );
}

#[test]
#[ignore = "requires the signed V136 tournament pack"]
fn v136_veiled_temple_detaches_the_declared_gear_in_place_without_erasing_captured_conquer() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = field_fixture(&pack, "riftbound:veiled-temple");
    let zones = duel.zones();
    let site = zones.fields[0];
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let host = place(&mut duel, "riftbound:veteran-poro", A, site);
    let mover = place(&mut duel, "riftbound:veteran-poro", A, base);
    let armor = place(&mut duel, "riftbound:warmog-s-armor", A, site);
    let attached = pack_symbol(pack.body, "relation", "attached").unwrap();
    // The already-committed attachment is the precondition for the Conquer sequence.
    duel.facts.set_relation(attached, armor, host, true);
    duel.entry
        .world
        .set_orientation(armor.entity, EXHAUSTED)
        .unwrap();
    enter_showdown(&mut duel, mover, site);
    conquer(&mut duel);
    let armor_index = duel
        .pending_triggers()
        .iter()
        .position(|capture| capture.donor == armor)
        .unwrap();
    duel.begin_trigger_placement().unwrap();
    let armor_id = duel
        .place_trigger(
            A,
            armor_index,
            Announcement {
                accepted: true,
                targets: TargetBindings::new(),
                payment: None,
            },
        )
        .unwrap()
        .unwrap();
    let PriorityPrompt::TriggerTarget(accept) = duel.open_priority(routes, &[]).unwrap() else {
        panic!("Temple offers an optional targeted trigger");
    };
    let TriggerTargetSubmission::Choice(PriorityPrompt::TriggerTarget(target)) = duel
        .submit_trigger_target(
            A,
            TriggerTargetResponse {
                request: accept.request,
                option: 0,
            },
        )
        .unwrap()
    else {
        panic!("accepting Temple must offer friendly Gear");
    };
    let candidate = duel
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|candidate| {
            candidate
                .subject
                .and_then(|handle| duel.entry.observers[0].resolve_handle(duel.world(), handle))
                == Some(armor)
        })
        .unwrap() as u16;
    let TriggerTargetSubmission::Finished {
        chain: Some(temple_id),
        ..
    } = duel
        .submit_trigger_target(
            A,
            TriggerTargetResponse {
                request: target.request,
                option: candidate,
            },
        )
        .unwrap()
    else {
        panic!("the named Gear must be declared");
    };
    start_effect(&mut duel, temple_id);
    assert!(matches!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::Effect(Progress::NeedChoice(_))
    ));
    assert_eq!(
        duel.world().resolve_entity(armor).unwrap().orientation,
        READY
    );
    let PriorityPrompt::EquipmentDetach { request, actor: A } =
        duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("committed Equipment exposes the private detach election");
    };
    assert!(
        duel.observe(B)
            .unwrap()
            .detach_equipment_request()
            .is_none()
    );
    assert!(duel.observe(B).unwrap().candidates().is_none());
    let buff = pack_symbol(pack.body, "counter", "buff").unwrap();
    for (option, detach) in [(0, true), (1, false)] {
        let mut branch = duel.clone();
        let response = PriorityResponse { request, option };
        assert!(branch.submit_equipment_detach(B, response).is_err());
        branch.submit_equipment_detach(A, response).unwrap();
        assert_eq!(
            branch.advance_effect(64).unwrap(),
            ChainProgress::CleaningUp {
                id: temple_id,
                entered: None
            }
        );
        assert_eq!(
            branch.facts.relation_target(attached, armor),
            (!detach).then_some(host)
        );
        assert_eq!(branch.world().locate(armor.entity).unwrap().zone, site);
        assert_eq!(branch.view().counter(host, buff), Some(0));
        branch.finish_chain_cleanup(temple_id).unwrap();
        resolve(&mut branch, armor_id);
        assert_eq!(branch.view().counter(host, buff), Some(1));
    }
}
