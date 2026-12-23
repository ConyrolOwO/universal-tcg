use tcg_pack::game_pack::PackBytes;

use super::*;
use crate::{
    resources::RuneDomain,
    setup::READY,
    triggers::{opponent_ballot::OpponentResponse, target_ballot::TriggerTargetResponse},
    turn::EXHAUSTED,
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
);
const FIZZLE: FizzlePolicy = FizzlePolicy::KeepIndependentEffects;

type Game<'p> = Duel<'p, Xoshiro256PlusPlus>;

fn archive() -> PackBytes {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

fn fixture<'p>(pack: &PackView<'p>) -> Game<'p> {
    let mut game = setup_duel_without_abandoned_hall(
        pack,
        &DECK.replace("riftbound:veiled-temple", "riftbound:kinkou-temple"),
    );
    fund(&mut game, A);
    game
}

fn fund(game: &mut Game<'_>, actor: SeatId) {
    game.resources
        .set(actor, game.rules.runes.energy(), 24)
        .unwrap();
    for domain in RuneDomain::ALL {
        game.resources
            .set(actor, game.rules.runes.power(domain), 5)
            .unwrap();
    }
}

fn zone(game: &Game<'_>, actor: SeatId, location: SeatZone) -> ZoneId {
    game.zones().owned(actor, location).unwrap()
}

fn put(game: &mut Game<'_>, card: &str, actor: SeatId, location: SeatZone) -> EntityRef {
    place(
        game,
        &format!("riftbound:{card}"),
        actor,
        zone(game, actor, location),
    )
}

fn standard(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

fn action(game: &Game<'_>, actor: SeatId, subject: EntityRef, destination: Option<ZoneId>) -> u16 {
    let observer = &game.entry.observers[usize::from(actor.index())];
    observer
        .observe_view()
        .candidates
        .unwrap()
        .iter()
        .position(|candidate| {
            candidate
                .subject
                .and_then(|handle| observer.resolve_handle(game.world(), handle))
                == Some(subject)
                && destination.is_none_or(|zone| candidate.aux == u16::from(zone.0))
        })
        .unwrap()
        .try_into()
        .unwrap()
}

fn enter(
    game: &mut Game<'_>,
    actor: SeatId,
    source: EntityRef,
    destination: ZoneId,
) -> (ChainId, EntityRef) {
    let id = game
        .deploy(DeploymentChoice {
            actor,
            source,
            destination,
            accelerate: false,
        })
        .unwrap();
    let ChainProgress::CleaningUp {
        entered: Some(entered),
        ..
    } = game.begin_chain_resolution(FIZZLE).unwrap()
    else {
        panic!("permanent entered its quoted destination");
    };
    (id, entered.object)
}

fn begin(game: &mut Game<'_>, id: ChainId) -> ChainProgress {
    let Window::SpellPriority(first) = game.turn.priority().window() else {
        panic!("the chain has priority");
    };
    let second = SeatId::new(first.index() ^ 1).unwrap();
    assert_eq!(submit_pass(game, first), Window::SpellPriority(second));
    assert_eq!(submit_pass(game, second), Window::ReadyToResolve(id));
    game.begin_chain_resolution(FIZZLE).unwrap()
}

fn clean(game: &mut Game<'_>, id: ChainId) {
    assert_eq!(
        game.advance_effect(96).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    game.finish_chain_cleanup(id).unwrap();
}

fn announce_plain(game: &mut Game<'_>, actor: SeatId) -> ChainId {
    game.begin_trigger_placement().unwrap();
    let id = game
        .place_trigger(
            actor,
            0,
            Announcement {
                accepted: true,
                targets: tcg_ir::vm::TargetBindings::new(),
                payment: None,
            },
        )
        .unwrap()
        .unwrap();
    game.finish_trigger_placement().unwrap();
    id
}

fn next_beginning(game: &mut Game<'_>, previous: SeatId) {
    game.begin_ending(previous).unwrap();
    game.finish_ending().unwrap();
    game.awaken(false).unwrap();
}

fn finish_beginning(game: &mut Game<'_>) {
    game.finish_beginning().unwrap();
    game.channel(0, 0).unwrap();
    game.draw_for_turn().unwrap();
    game.finish_draw().unwrap();
}

fn hold(game: &mut Game<'_>, actor: SeatId, site: ZoneId) {
    let score = BattlefieldScore {
        actor,
        site,
        kind: UnitScoringKind::Hold,
    };
    assert!(matches!(
        game.score(
            score,
            ScorePolicy {
                threshold: THRESHOLD,
                battlefield_prevented: false,
                point_gain_prevented: false,
                replace_point_with_draw: None,
            }
        )
        .unwrap(),
        BattlefieldOutcome::Scored { .. }
    ));
}

#[test]
#[ignore = "requires the reviewed V136 tournament candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_ashe_returns_the_exact_revealed_card_on_hold_after_leaving_the_board() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = fixture(&pack);
    let ashe = put(&mut game, "ashe-focused", A, SeatZone::Hand);
    let selected = put(&mut game, "discipline", B, SeatZone::Hand);
    let duplicate = put(&mut game, "discipline", B, SeatZone::Banish);
    let other = put(&mut game, "discipline", B, SeatZone::Hand);
    let base = zone(&game, A, SeatZone::Base);
    let (_, ashe) = enter(&mut game, A, ashe, base);
    game.begin_trigger_placement().unwrap();
    let PriorityPrompt::TriggerOpponent { request, .. } =
        game.open_priority(standard, &[]).unwrap()
    else {
        panic!("Ashe declares the opposing player before resolution");
    };
    let trigger = game
        .submit_opponent_trigger(A, OpponentResponse { request, option: 0 })
        .unwrap();
    let chain = game.observe(B).unwrap().public_chain_items();
    assert_eq!(chain[0].chain_id, trigger);
    assert_eq!(chain[0].target_player, Some(B));
    assert_eq!(
        begin(&mut game, trigger),
        ChainProgress::Effect(Progress::Running)
    );
    assert!(matches!(
        game.advance_effect(96).unwrap(),
        ChainProgress::Effect(Progress::NeedChoice(_))
    ));
    let request = game.observe(A).unwrap().revealed_hand_request().unwrap();
    assert!(game.observe(B).unwrap().candidates().is_none());
    let option = action(&game, A, selected, None);
    assert_ne!(option, action(&game, A, other, None));
    game.submit_revealed_hand(A, hand_spell::RevealedHandResponse { request, option })
        .unwrap();
    clean(&mut game, trigger);
    let banish = zone(&game, B, SeatZone::Banish);
    assert_eq!(game.world().locate(selected.entity).unwrap().zone, banish);
    let trash = pack_symbol(pack.body, "zone", "trash").unwrap();
    game.return_to_owners(B, &[ashe], trash).unwrap();
    let sites = game.zones().fields;
    for (index, site) in sites.into_iter().enumerate() {
        game.fields[index].controller = Some(B);
        place(&mut game, "riftbound:watchful-sentry", B, site);
    }
    game.sync_site_controllers();
    next_beginning(&mut game, A);
    for site in sites {
        hold(&mut game, B, site);
    }
    assert_eq!(game.pending_triggers().len(), 1);
    assert_eq!(game.world().locate(selected.entity).unwrap().zone, banish);
    let returned = announce_plain(&mut game, A);
    assert_eq!(
        begin(&mut game, returned),
        ChainProgress::Effect(Progress::Running)
    );
    clean(&mut game, returned);
    assert_eq!(
        game.world().locate(selected.entity).unwrap().zone,
        zone(&game, B, SeatZone::Hand)
    );
    assert_eq!(game.entity_zone(duplicate), Some(banish));
    assert_eq!(
        game.world().locate(ashe.entity).unwrap().zone,
        zone(&game, A, SeatZone::Trash)
    );
}

#[test]
#[ignore = "requires the reviewed V136 tournament candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_prefect_pays_its_physical_banish_before_responses_and_tracks_only_the_gear() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for (accept, leave) in [(false, false), (true, false), (true, true)] {
        let mut game = fixture(&pack);
        let prefect = put(&mut game, "ravenbloom-prefect", A, SeatZone::Base);
        let decoy = put(&mut game, "warmog-s-armor", B, SeatZone::Base);
        next_beginning(&mut game, A);
        finish_beginning(&mut game);
        fund(&mut game, B);
        let source = put(&mut game, "warmog-s-armor", B, SeatZone::Hand);
        let base = zone(&game, B, SeatZone::Base);
        let (_, gear) = enter(&mut game, B, source, base);
        game.begin_trigger_placement().unwrap();
        let fee = game.open_priority(standard, &[]).unwrap();
        let PriorityPrompt::TriggerFee { request, actor: A } = fee else {
            panic!(
                "the fee is offered to the Prefect's controller: {fee:?}, captures {:?}",
                game.pending_triggers()
            );
        };
        let TriggerTargetSubmission::Finished { chain, .. } = game
            .submit_trigger_fee(
                A,
                PriorityResponse {
                    request,
                    option: u16::from(!accept),
                },
            )
            .unwrap()
        else {
            panic!("no separate object target is necessary for the self-Banish fee");
        };
        if !accept {
            assert!(chain.is_none());
            assert_eq!(
                game.entity_zone(prefect),
                Some(zone(&game, A, SeatZone::Base))
            );
            assert_eq!(game.entity_zone(gear), Some(base));
            continue;
        }
        let trigger = chain.unwrap();
        assert_eq!(
            game.world().locate(prefect.entity).unwrap().zone,
            zone(&game, A, SeatZone::Banish)
        );
        assert_eq!(game.entity_zone(gear), Some(base));
        if leave {
            let hand = pack_symbol(pack.body, "zone", "hand").unwrap();
            game.return_to_owners(B, &[gear], hand).unwrap();
        }
        assert_eq!(
            begin(&mut game, trigger),
            ChainProgress::Effect(Progress::Running)
        );
        clean(&mut game, trigger);
        assert_eq!(game.entity_zone(decoy), Some(base));
        assert_eq!(
            game.world().locate(gear.entity).unwrap().zone,
            zone(
                &game,
                B,
                if leave {
                    SeatZone::Hand
                } else {
                    SeatZone::Banish
                }
            )
        );
    }
}

#[test]
#[ignore = "requires the reviewed V136 tournament candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_soulgorger_waives_the_childs_energy_but_keeps_printed_power() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = fixture(&pack);
    let source = put(&mut game, "soulgorger", A, SeatZone::Hand);
    let child = put(&mut game, "elder-dragon", A, SeatZone::Trash);
    let base = zone(&game, A, SeatZone::Base);
    enter(&mut game, A, source, base);
    game.begin_trigger_placement().unwrap();
    let PriorityPrompt::TriggerTarget(offer) = game.open_priority(standard, &[]).unwrap() else {
        panic!("Soulgorger offers its replay before the chain");
    };
    let TriggerTargetSubmission::Finished {
        chain: Some(trigger),
        ..
    } = game
        .submit_trigger_target(
            A,
            TriggerTargetResponse {
                request: offer.request,
                option: 0,
            },
        )
        .unwrap()
    else {
        panic!("the optional unit replay was accepted");
    };
    let energy = game.rules.runes.energy();
    game.resources.set(A, energy, 0).unwrap();
    assert_eq!(
        begin(&mut game, trigger),
        ChainProgress::Effect(Progress::Running)
    );
    assert!(matches!(
        game.advance_effect(96).unwrap(),
        ChainProgress::Effect(Progress::NeedChoice(_))
    ));
    let (request, _) = game.observe(A).unwrap().instructed_unit_request().unwrap();
    let option = action(&game, A, child, None);
    assert_eq!(
        game.observe(A).unwrap().candidates().unwrap()[usize::from(option)].cost_ref,
        4
    );
    game.submit_instructed_unit(A, PriorityResponse { request, option })
        .unwrap();
    assert_eq!(
        game.advance_effect(96).unwrap(),
        ChainProgress::CleaningUp {
            id: trigger,
            entered: None
        }
    );
    game.finish_chain_cleanup(trigger).unwrap();
    let (request, _) = game.observe(A).unwrap().instructed_unit_request().unwrap();
    let instructed_units::InstructedUnitSubmission::Queued(id) = game
        .submit_instructed_unit(A, PriorityResponse { request, option: 0 })
        .unwrap()
    else {
        panic!("the actual child is staged at its destination");
    };
    assert_eq!(game.resources.amount(A, energy), Some(0));
    let ChainProgress::CleaningUp {
        id: resolved,
        entered: Some(entered),
    } = game.begin_chain_resolution(FIZZLE).unwrap()
    else {
        panic!("affordable power-only child entered");
    };
    assert_eq!(id, resolved);
    assert_eq!(entered.object.entity, child.entity);
}

#[test]
#[ignore = "requires the reviewed V136 tournament candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_nami_declares_stun_only_with_paid_calm_and_captures_one_next_unit_on_hold() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for pay in [false, true] {
        let mut game = fixture(&pack);
        let site = game.zones().fields[0];
        game.fields[0].controller = Some(A);
        game.sync_site_controllers();
        let nami = put(&mut game, "nami-headstrong", A, SeatZone::Hand);
        let victim = put(&mut game, "watchful-sentry", B, SeatZone::Base);
        let PriorityPrompt::Choice { request, actor: A } =
            game.open_priority(standard, &[]).unwrap()
        else {
            panic!("main unit play");
        };
        let option = action(&game, A, nami, Some(site));
        let PrioritySubmission::DeploymentPayment(request) = game
            .submit_priority(A, PriorityResponse { request, option }, standard)
            .unwrap()
        else {
            panic!("Nami offers its signed optional Calm cost");
        };
        let id = game
            .submit_deployment_payment(
                A,
                PriorityResponse {
                    request,
                    option: u16::from(!pay),
                },
            )
            .unwrap();
        let ChainProgress::CleaningUp {
            entered: Some(_), ..
        } = game.begin_chain_resolution(FIZZLE).unwrap()
        else {
            panic!("Nami entered the held battlefield");
        };
        assert_eq!(game.pending_triggers().len(), usize::from(pay));
        if pay {
            game.begin_trigger_placement().unwrap();
            let PriorityPrompt::TriggerTarget(pick) = game.open_priority(standard, &[]).unwrap()
            else {
                panic!("the paid Stun declares its enemy now");
            };
            let option = action(&game, A, victim, None);
            let TriggerTargetSubmission::Finished {
                chain: Some(stun), ..
            } = game
                .submit_trigger_target(
                    A,
                    TriggerTargetResponse {
                        request: pick.request,
                        option,
                    },
                )
                .unwrap()
            else {
                panic!("stun entered the chain");
            };
            assert_eq!(
                begin(&mut game, stun),
                ChainProgress::Effect(Progress::Running)
            );
            clean(&mut game, stun);
            assert_eq!(game.can_assign_combat_damage(victim), Some(false));
        } else {
            game.finish_chain_cleanup(id).unwrap();
            assert_eq!(game.can_assign_combat_damage(victim), Some(true));
        }
        next_beginning(&mut game, A);
        finish_beginning(&mut game);
        next_beginning(&mut game, B);
        hold(&mut game, A, site);
        let trigger = announce_plain(&mut game, A);
        assert_eq!(
            begin(&mut game, trigger),
            ChainProgress::Effect(Progress::Running)
        );
        clean(&mut game, trigger);
        finish_beginning(&mut game);
        fund(&mut game, A);
        let first = put(&mut game, "watchful-sentry", A, SeatZone::Hand);
        let second = put(&mut game, "watchful-sentry", A, SeatZone::Hand);
        let base = zone(&game, A, SeatZone::Base);
        let (_, first) = enter(&mut game, A, first, base);
        assert_eq!(
            game.world().resolve_entity(first).unwrap().orientation,
            EXHAUSTED
        );
        let next = announce_plain(&mut game, A);
        assert_eq!(
            begin(&mut game, next),
            ChainProgress::Effect(Progress::Running)
        );
        clean(&mut game, next);
        let buff = pack_symbol(pack.body, "counter", "buff").unwrap();
        assert_eq!(game.counter(first, buff), Some(1));
        assert_eq!(
            game.world().resolve_entity(first).unwrap().orientation,
            READY
        );
        let (id, second) = enter(&mut game, A, second, base);
        game.finish_chain_cleanup(id).unwrap();
        assert_eq!(
            game.world().resolve_entity(second).unwrap().orientation,
            EXHAUSTED
        );
        assert_eq!(game.counter(second, buff), Some(0));
    }
}
