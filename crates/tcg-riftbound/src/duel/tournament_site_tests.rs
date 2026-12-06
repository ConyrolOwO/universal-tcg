use tcg_pack::game_pack::PackBytes;

use super::*;
use crate::{
    predict::PredictActionKind,
    resources::RuneDomain,
    triggers::target_ballot::{TriggerActionKind, TriggerTargetResponse},
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!("../../../../decks/reference/tournament/budapest-ornn.json");
const FIZZLE: FizzlePolicy = FizzlePolicy::KeepIndependentEffects;

fn archive() -> PackBytes {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

fn at_site<'p>(
    pack: &PackView<'p>,
    card: &str,
    controller: SeatId,
) -> Duel<'p, Xoshiro256PlusPlus> {
    let original = setup_duel(pack, DECK);
    let selected = original.entry.battlefields[0].definition;
    let original_id = pack.body.cards[selected.0 as usize].card_id.to_native();
    let old_card = pack.body.strings[original_id as usize].as_str();
    let deck = DECK.replace(old_card, card);
    let mut duel = setup_duel(pack, &deck);
    let selected = duel.entry.battlefields[0].definition;
    assert_eq!(
        pack.body.strings[pack.body.cards[selected.0 as usize].card_id.to_native() as usize]
            .as_str(),
        card
    );
    duel.fields[0].controller = Some(controller);
    duel.sync_site_controllers();
    duel
}

fn fund(duel: &mut Duel<'_, Xoshiro256PlusPlus>, seat: SeatId) {
    duel.resources
        .set(seat, duel.rules.runes.energy(), 25)
        .unwrap();
    for domain in RuneDomain::ALL {
        duel.resources
            .set(seat, duel.rules.runes.power(domain), 5)
            .unwrap();
    }
}

fn cast(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    actor: SeatId,
    card: &str,
    targets: &[Vec<EntityRef>],
) -> ChainId {
    let hand = duel.zones().owned(actor, SeatZone::Hand).unwrap();
    let source = place(duel, card, actor, hand);
    duel.cast(SpellChoice {
        actor,
        source,
        targets,
        chain_target: None,
    })
    .unwrap()
}

fn pass_to_ready(duel: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) {
    if let Window::SpellPriority(seat) = duel.turn.priority().window() {
        let other = if seat == A { B } else { A };
        assert_eq!(submit_pass(duel, seat), Window::SpellPriority(other));
        assert_eq!(submit_pass(duel, other), Window::ReadyToResolve(id));
    }
    assert_eq!(duel.turn.priority().window(), Window::ReadyToResolve(id));
}

fn resolve(duel: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) {
    pass_to_ready(duel, id);
    assert_eq!(
        duel.begin_chain_resolution(FIZZLE).unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
    assert_eq!(
        duel.advance_effect(32).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
}

fn deploy(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    actor: SeatId,
    card: &str,
    destination: ZoneId,
) -> (ChainId, EntityRef) {
    let hand = duel.zones().owned(actor, SeatZone::Hand).unwrap();
    let source = place(duel, card, actor, hand);
    let id = duel
        .deploy(DeploymentChoice {
            actor,
            source,
            destination,
            accelerate: false,
        })
        .unwrap();
    pass_to_ready(duel, id);
    let ChainProgress::CleaningUp {
        entered: Some(entered),
        ..
    } = duel.begin_chain_resolution(FIZZLE).unwrap()
    else {
        panic!("the physical Unit should enter");
    };
    (id, entered.object)
}

fn selected_trigger(duel: &mut Duel<'_, Xoshiro256PlusPlus>, chooser: SeatId) -> ChainId {
    duel.begin_trigger_placement().unwrap();
    let index = duel.trigger_placement_options().next().unwrap();
    let id = duel
        .place_trigger(
            chooser,
            index,
            Announcement {
                accepted: true,
                targets: TargetBindings::new(),
                payment: None,
            },
        )
        .unwrap()
        .unwrap();
    duel.finish_trigger_placement().unwrap();
    id
}

#[test]
#[ignore = "requires the signed V136 tournament site package at TCG_RIFTBOUND_V136_PACK"]
fn v136_tournament_site_hall_uses_the_spell_actor_and_revalidates_its_site_target() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for relocate in [false, true] {
        let mut duel = at_site(&pack, "riftbound:abandoned-hall", B);
        let zones = duel.zones();
        let site = zones.fields[0];
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let ally = place(&mut duel, "riftbound:veteran-poro", A, site);
        let _enemy = place(&mut duel, "riftbound:veteran-poro", B, site);
        let _off_site = place(&mut duel, "riftbound:veteran-poro", A, base);
        fund(&mut duel, A);
        let might = pack_symbol(pack.body, "stat", "might").unwrap();
        let before = duel.derived_stat(ally, might).unwrap();
        let spell = cast(&mut duel, A, "riftbound:premonition", &[]);
        resolve(&mut duel, spell);
        let [capture] = duel.pending_triggers() else {
            panic!("the caster's completed Spell should offer the site ability");
        };
        assert_eq!((capture.origin.actor, capture.chooser), (A, A));
        duel.begin_trigger_placement().unwrap();
        let route = |_: &WorldState, _: MoveRoute| RouteRule::default();
        let PriorityPrompt::TriggerTarget(prompt) = duel.open_priority(route, &[]).unwrap() else {
            panic!("the site grants its optional trigger to the caster");
        };
        assert_eq!(prompt.actor, A);
        let election = TriggerTargetResponse {
            request: prompt.request,
            option: 0,
        };
        assert!(duel.submit_trigger_target(B, election).is_err());
        let TriggerTargetSubmission::Choice(PriorityPrompt::TriggerTarget(target)) =
            duel.submit_trigger_target(A, election).unwrap()
        else {
            panic!("the accepted trigger declares a target");
        };
        let observation = duel.observe(A).unwrap();
        let [option] = observation.candidates().unwrap() else {
            panic!("only a friendly Unit at the physical site qualifies");
        };
        assert_eq!(option.kind, TriggerActionKind::Target as u16);
        assert_eq!(
            duel.entry.observers[0].resolve_handle(duel.world(), option.subject.unwrap()),
            Some(ally)
        );
        let TriggerTargetSubmission::Finished {
            chain: Some(hall), ..
        } = duel
            .submit_trigger_target(
                A,
                TriggerTargetResponse {
                    request: target.request,
                    option: 0,
                },
            )
            .unwrap()
        else {
            panic!("the ability can enter the Chain");
        };
        if relocate {
            // Change the board before Hall resolves. Flash also captures an
            // independent Hall observer, which has no legal friendly target.
            let flash = cast(&mut duel, A, "riftbound:flash", &[vec![ally]]);
            resolve(&mut duel, flash);
            duel.finish_chain_cleanup(flash).unwrap();
        }
        resolve(&mut duel, hall);
        duel.finish_chain_cleanup(hall).unwrap();
        assert_eq!(
            duel.derived_stat(ally, might),
            Some(before + i32::from(!relocate))
        );
        assert_eq!(
            duel.world().locate(ally.entity).unwrap().zone,
            if relocate { base } else { site }
        );
    }
}

#[test]
#[ignore = "requires the signed V136 tournament site package at TCG_RIFTBOUND_V136_PACK"]
fn v136_tournament_site_valley_commits_the_fee_and_follows_the_same_board_unit() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for leaves_play in [false, true] {
        let mut duel = at_site(&pack, "riftbound:valley-of-idols", A);
        let zones = duel.zones();
        let site = zones.fields[0];
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let _guard = place(&mut duel, "riftbound:veteran-poro", A, site);
        fund(&mut duel, A);
        let (_, unit) = deploy(&mut duel, A, "riftbound:eager-drakehound", site);
        duel.begin_trigger_placement().unwrap();
        let route = |_: &WorldState, _: MoveRoute| RouteRule::default();
        let PriorityPrompt::TriggerFee { request, actor: A } =
            duel.open_priority(route, &[]).unwrap()
        else {
            panic!("the site requires the player's explicit fee");
        };
        let choice = PriorityResponse { request, option: 0 };
        assert!(duel.submit_trigger_fee(B, choice).is_err());
        assert!(duel.observe(B).unwrap().candidates().is_none());
        assert_eq!(
            duel.observe(A).unwrap().candidates().unwrap()[0].kind,
            PAY_TRIGGER_FEE
        );
        let energy = duel.rules.runes.energy();
        let original = duel.resources.amount(A, energy).unwrap();
        let TriggerTargetSubmission::Finished {
            chain: Some(valley),
            ..
        } = duel.submit_trigger_fee(A, choice).unwrap()
        else {
            panic!("the paid fee creates a trigger Chain item");
        };
        assert_eq!(duel.resources.amount(A, energy), Some(original - 1));
        let Item::Trigger { prepared, declared } = &duel.turn.priority().chain()[0].payload else {
            unreachable!()
        };
        assert!(declared.is_empty());
        assert_eq!(
            prepared.payment.as_ref().unwrap().spent_amount(A, energy),
            1
        );
        let live = if leaves_play {
            let hand = zones.owned(A, SeatZone::Hand).unwrap();
            for zone in [hand, base] {
                let slot = duel
                    .world()
                    .members(zone)
                    .unwrap()
                    .len()
                    .try_into()
                    .unwrap();
                duel.entry
                    .world
                    .move_entity(
                        unit.entity,
                        Location { zone, slot },
                        IncarnationChange::Advance,
                    )
                    .unwrap();
            }
            duel.world().bind_entity(unit.entity).unwrap()
        } else {
            let flash = cast(&mut duel, A, "riftbound:flash", &[vec![unit]]);
            resolve(&mut duel, flash);
            duel.finish_chain_cleanup(flash).unwrap();
            unit
        };
        resolve(&mut duel, valley);
        duel.finish_chain_cleanup(valley).unwrap();
        let buff = pack_symbol(pack.body, "counter", "buff").unwrap();
        assert_eq!(
            duel.view().counter(live, buff),
            Some(i32::from(!leaves_play))
        );
    }
}

fn predict(duel: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId, actor: SeatId) {
    let deck = duel.zones().owned(actor, SeatZone::Deck).unwrap();
    let original = duel.world().members(deck).unwrap().to_vec();
    pass_to_ready(duel, id);
    duel.begin_chain_resolution(FIZZLE).unwrap();
    assert!(matches!(
        duel.advance_effect(32).unwrap(),
        ChainProgress::Effect(Progress::NeedChoice(_))
    ));
    let view = duel.observe(actor).unwrap();
    let request = view.predict_request().unwrap();
    let option = view
        .candidates()
        .unwrap()
        .iter()
        .position(|option| option.kind == PredictActionKind::Recycle as u16)
        .unwrap();
    let other = if actor == A { B } else { A };
    assert!(duel.observe(other).unwrap().candidates().is_none());
    assert!(duel.observe(other).unwrap().predict_request().is_none());
    let choice = PriorityResponse {
        request,
        option: option.try_into().unwrap(),
    };
    assert!(duel.submit_predict(other, choice).is_err());
    assert_eq!(
        duel.submit_predict(actor, choice).unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
    assert_eq!(
        duel.advance_effect(32).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    duel.finish_chain_cleanup(id).unwrap();
    let mut expected = original;
    expected.rotate_left(1);
    assert_eq!(duel.world().members(deck).unwrap(), expected);
}

#[test]
#[ignore = "requires the signed V136 tournament site package at TCG_RIFTBOUND_V136_PACK"]
fn v136_tournament_site_rakelstake_tracks_each_players_first_here_in_one_turn() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for opposing_reaction in [false, true] {
        let mut duel = at_site(&pack, "riftbound:rakelstake", A);
        let zones = duel.zones();
        let site = zones.fields[0];
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let _ally = place(&mut duel, "riftbound:veteran-poro", A, site);
        if opposing_reaction {
            place(&mut duel, "riftbound:veteran-poro", B, site);
        }
        for player in [A, B] {
            fund(&mut duel, player);
        }
        let (first, _) = deploy(&mut duel, A, "riftbound:eager-drakehound", base);
        assert!(duel.pending_triggers().is_empty());
        duel.finish_chain_cleanup(first).unwrap();
        deploy(&mut duel, A, "riftbound:eager-drakehound", site);
        let active_trigger = selected_trigger(&mut duel, A);
        let current_turn = duel.turn.turn();
        if opposing_reaction {
            assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
            deploy(&mut duel, B, "riftbound:soulspinner", site);
            let opposing_trigger = selected_trigger(&mut duel, B);
            predict(&mut duel, opposing_trigger, B);
        }
        predict(&mut duel, active_trigger, A);
        assert_eq!(duel.turn.turn(), current_turn);
        if !opposing_reaction {
            let (later, _) = deploy(&mut duel, A, "riftbound:eager-drakehound", site);
            assert!(duel.pending_triggers().is_empty());
            duel.finish_chain_cleanup(later).unwrap();
        }
    }
}

#[test]
#[ignore = "requires the signed V136 tournament site package at TCG_RIFTBOUND_V136_PACK"]
fn v136_tournament_site_back_alley_uses_departure_and_pre_move_battlefield_control() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = at_site(&pack, "riftbound:back-alley-bar", A);
    let zones = duel.zones();
    let site = zones.fields[0];
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let unit = place(&mut duel, "riftbound:veteran-poro", A, site);
    let might = pack_symbol(pack.body, "stat", "might").unwrap();
    let before = duel.derived_stat(unit, might).unwrap();
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let mut move_home = duel
        .prepare_move(
            MoveCommand {
                actor: A,
                destination: base,
            },
            routes,
        )
        .unwrap();
    let [candidate] = move_home.candidates() else {
        panic!("the site contains one ready Unit")
    };
    assert_eq!(candidate.unit, unit);
    let MoveCommit::Applied(moved) = duel.commit_move(&mut move_home, &[0], routes).unwrap() else {
        panic!("real Standard Move leaves the site");
    };
    duel.capture_moved(moved).unwrap();
    let [capture] = duel.pending_triggers() else {
        panic!("leaving the site emits a single observer after relinquishing control");
    };
    assert_eq!(duel.fields[0].controller, None);
    assert_eq!(capture.chooser, A);
    let bar = selected_trigger(&mut duel, A);
    resolve(&mut duel, bar);
    duel.finish_chain_cleanup(bar).unwrap();
    assert_eq!(duel.derived_stat(unit, might), Some(before + 1));
    duel.entry
        .world
        .set_orientation(unit.entity, READY)
        .unwrap();
    let mut enter_site = duel
        .prepare_move(
            MoveCommand {
                actor: A,
                destination: site,
            },
            routes,
        )
        .unwrap();
    let MoveCommit::Applied(moved) = duel.commit_move(&mut enter_site, &[0], routes).unwrap()
    else {
        panic!("Unit moves back from Base");
    };
    duel.capture_moved(moved).unwrap();
    assert!(duel.pending_triggers().is_empty());
}
