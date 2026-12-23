use crate::{
    hidden::HideChoice,
    resources::RuneDomain,
    spells::{OrderedStrikeResponse, SpellTargetResponse},
    triggers::target_ballot::{TriggerActionKind, TriggerTargetResponse},
};

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
);

fn packet() -> Vec<u8> {
    fs::read(std::env::var_os("TCG_RIFTBOUND_TOURNAMENT_VISIBILITY_PACK").unwrap()).unwrap()
}

fn routes(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

fn own(game: &Duel<'_, Xoshiro256PlusPlus>, zone: SeatZone) -> ZoneId {
    game.zones().owned(A, zone).unwrap()
}

fn play_card(game: &mut Duel<'_, Xoshiro256PlusPlus>, card: &str) -> EntityRef {
    let hand = own(game, SeatZone::Hand);
    place(game, card, A, hand)
}

fn money(game: &mut Duel<'_, Xoshiro256PlusPlus>) {
    game.resources
        .set(A, game.rules.runes.energy(), 16)
        .unwrap();
    game.resources
        .set(A, game.rules.runes.power(RuneDomain::Mind), 4)
        .unwrap();
}

fn occupy(game: &mut Duel<'_, Xoshiro256PlusPlus>, site: ZoneId) {
    game.fields
        .iter_mut()
        .find(|field| field.site == site)
        .unwrap()
        .controller = Some(A);
    game.sync_site_controllers();
    place(game, "riftbound:apprentice-smith", A, site);
}

fn next_turn(game: &mut Duel<'_, Xoshiro256PlusPlus>, seat: SeatId) {
    game.begin_ending(seat).unwrap();
    game.finish_ending().unwrap();
    game.awaken(false).unwrap();
    game.finish_beginning().unwrap();
    game.channel(0, 0).unwrap();
    game.draw_for_turn().unwrap();
    game.finish_draw().unwrap();
}

fn option(game: &Duel<'_, Xoshiro256PlusPlus>, actor: SeatId, target: EntityRef) -> u16 {
    game.observe(actor)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|candidate| {
            candidate.subject.and_then(|handle| {
                game.entry.observers[usize::from(actor.index())]
                    .resolve_handle(game.world(), handle)
            }) == Some(target)
        })
        .unwrap_or_else(|| {
            let candidates: Vec<_> = game
                .observe(actor)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .filter_map(|candidate| {
                    candidate.subject.and_then(|handle| {
                        game.entry.observers[usize::from(actor.index())]
                            .resolve_handle(game.world(), handle)
                    })
                })
                .collect();
            panic!("target {target:?} is absent from {candidates:?}");
        })
        .try_into()
        .unwrap()
}

fn start_effect(game: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) {
    assert_eq!(submit_pass(game, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(game, B), Window::ReadyToResolve(id));
    assert_eq!(
        game.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
}

fn cleanup(game: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) -> Window {
    assert_eq!(
        game.advance_effect(96).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    game.finish_chain_cleanup(id).unwrap_or_else(|error| {
        let pending: Vec<_> = game
            .pending_triggers()
            .iter()
            .map(|trigger| {
                let card = &game.pack.cards[trigger.donor_definition.0 as usize];
                game.pack.strings[card.card_id.to_native() as usize].as_str()
            })
            .collect();
        panic!("{error:?}; pending donors {pending:?}");
    })
}

fn register_trigger(game: &mut Duel<'_, Xoshiro256PlusPlus>) -> ChainId {
    game.begin_trigger_placement().unwrap();
    let id = game
        .place_trigger(
            A,
            0,
            Announcement {
                accepted: true,
                targets: TargetBindings::new(),
                payment: None,
            },
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        game.finish_trigger_placement().unwrap(),
        Window::SpellPriority(A)
    );
    id
}

fn choose_deployment(
    game: &mut Duel<'_, Xoshiro256PlusPlus>,
    source: EntityRef,
    destination: ZoneId,
) -> PrioritySubmission {
    let PriorityPrompt::Choice { request, actor: A } = game.open_priority(routes, &[]).unwrap()
    else {
        panic!("main priority")
    };
    let view = game.observe(A).unwrap();
    let choice =
        view.candidates()
            .unwrap()
            .iter()
            .position(|candidate| {
                candidate.kind == PriorityActionKind::PlayUnit as u16
                    && candidate.aux == u16::from(destination.0)
                    && candidate.subject.and_then(|handle| {
                        game.entry.observers[0].resolve_handle(game.world(), handle)
                    }) == Some(source)
            })
            .unwrap_or_else(|| {
                panic!(
                    "deployment {source:?} to {destination:?} missing from {:?}",
                    view.candidates()
                )
            });
    game.submit_priority(
        A,
        PriorityResponse {
            request,
            option: choice.try_into().unwrap(),
        },
        routes,
    )
    .unwrap()
}

fn enter(game: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) -> EnteredDeployment {
    let ChainProgress::CleaningUp {
        id: actual,
        entered: Some(entry),
    } = game
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap()
    else {
        panic!("permanent enters");
    };
    assert_eq!(actual, id);
    entry
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_VISIBILITY_PACK"]
fn back_off_stuns_live_targets_and_only_hand_casts_draw() {
    let bytes = packet();
    let packet = read_pack(&bytes).unwrap();
    for hidden in [false, true] {
        for lose_target in [false, true] {
            let mut game = setup_duel(&packet, DECK);
            let site = game.zones().fields[0];
            let other_site = game.zones().fields[1];
            occupy(&mut game, site);
            money(&mut game);
            let mut spell = play_card(&mut game, "riftbound:back-off");
            if hidden {
                spell = game
                    .hide(HideChoice {
                        actor: A,
                        source: spell,
                        site,
                    })
                    .unwrap()
                    .record
                    .source;
                next_turn(&mut game, A);
                next_turn(&mut game, B);
            }
            let unit = place(
                &mut game,
                "riftbound:apprentice-smith",
                B,
                if hidden { site } else { other_site },
            );
            let offsite =
                hidden.then(|| place(&mut game, "riftbound:apprentice-smith", B, other_site));
            let hand = own(&game, SeatZone::Hand);
            let PrioritySubmission::SpellTarget(request) =
                choose_visible_spell(&mut game, A, spell)
            else {
                panic!("Back Off must offer a target ballot");
            };
            if let Some(offsite) = offsite {
                let view = game.observe(A).unwrap();
                assert!(view.candidates().unwrap().iter().all(|candidate| {
                    candidate.subject.and_then(|handle| {
                        game.entry.observers[0].resolve_handle(game.world(), handle)
                    }) != Some(offsite)
                }));
            }
            let id = game
                .submit_spell_target(
                    A,
                    SpellTargetResponse {
                        request,
                        options: &[option(&game, A, unit)],
                    },
                )
                .unwrap();
            let before = game.world().members(hand).unwrap().len();
            if lose_target {
                let destination = game.zones().owned(B, SeatZone::Hand).unwrap();
                let slot = game
                    .world()
                    .members(destination)
                    .unwrap()
                    .len()
                    .try_into()
                    .unwrap();
                game.entry
                    .world
                    .move_entity(
                        unit.entity,
                        Location {
                            zone: destination,
                            slot,
                        },
                        IncarnationChange::Advance,
                    )
                    .unwrap();
            }
            start_effect(&mut game, id);
            cleanup(&mut game, id);
            assert_eq!(
                game.world().members(hand).unwrap().len() - before,
                usize::from(!hidden)
            );
            if !lose_target {
                let stun = pack_symbol(game.pack, "action", "assign_combat_damage").unwrap();
                assert_ne!(
                    game.view().effective(unit).unwrap().restrictions & (1 << stun),
                    0
                );
            }
        }
    }
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_VISIBILITY_PACK"]
fn academy_ties_public_hide_to_its_site_and_plays_exhausted_gold() {
    let bytes = packet();
    let packet = read_pack(&bytes).unwrap();
    let mut game = setup_duel(
        &packet,
        &DECK.replace("riftbound:ornn-s-forge", "riftbound:bandle-scouts-academy"),
    );
    let site = game
        .battlefield_sources()
        .find(|site| {
            let state = game.world().resolve_entity(site.card).unwrap();
            packet.body.strings[packet.body.cards[state.definition.0 as usize]
                .card_id
                .to_native() as usize]
                .as_str()
                == "riftbound:bandle-scouts-academy"
        })
        .unwrap()
        .site;
    let unrelated = game
        .zones()
        .fields
        .into_iter()
        .find(|&field| field != site)
        .unwrap();
    occupy(&mut game, unrelated);
    occupy(&mut game, site);
    money(&mut game);
    let unrelated_card = play_card(&mut game, "riftbound:back-off");
    game.hide(HideChoice {
        actor: A,
        source: unrelated_card,
        site: unrelated,
    })
    .unwrap();
    assert!(game.pending_triggers().is_empty());
    let hidden = play_card(&mut game, "riftbound:smoke-and-mirrors");
    game.hide(HideChoice {
        actor: A,
        source: hidden,
        site,
    })
    .unwrap();
    assert_eq!(game.pending_triggers().len(), 1);
    let opponent = &game.entry.observers[usize::from(B.index())];
    let information = game.information_view();
    assert_eq!(information.observed_facedown(opponent).count(), 2);
    assert!(
        information
            .observed_facedown(opponent)
            .all(|card| card.face.is_none())
    );
    let trigger = register_trigger(&mut game);
    start_effect(&mut game, trigger);
    let Window::ReadyToResolve(token) = cleanup(&mut game, trigger) else {
        panic!("Gold queued");
    };
    let gold = enter(&mut game, token);
    assert_eq!(gold.destination, own(&game, SeatZone::Base));
    assert_eq!(gold.orientation, crate::turn::EXHAUSTED);
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_VISIBILITY_PACK"]
fn smoke_and_mirrors_uses_distinct_locations_from_hidden_and_exchanges_atomically() {
    let bytes = packet();
    let packet = read_pack(&bytes).unwrap();
    let mut game = setup_duel(&packet, DECK);
    let site = game.zones().fields[0];
    let base = own(&game, SeatZone::Base);
    occupy(&mut game, site);
    money(&mut game);
    let spell = play_card(&mut game, "riftbound:smoke-and-mirrors");
    let source = game
        .hide(HideChoice {
            actor: A,
            source: spell,
            site,
        })
        .unwrap()
        .record
        .source;
    next_turn(&mut game, A);
    next_turn(&mut game, B);
    let temporary = place(&mut game, "riftbound:sprite", A, site);
    let second = place(&mut game, "riftbound:apprentice-smith", A, base);
    let PrioritySubmission::OrderedStrike(first) = choose_visible_spell(&mut game, A, source)
    else {
        panic!("hidden ordered roles");
    };
    let PrioritySubmission::OrderedStrike(next) = game
        .submit_ordered_strike(
            A,
            OrderedStrikeResponse {
                request: first,
                option: option(&game, A, temporary),
            },
        )
        .unwrap()
    else {
        panic!("second ordered role");
    };
    assert_eq!(game.observe(A).unwrap().candidates().unwrap().len(), 1);
    let PrioritySubmission::Spell(id) = game
        .submit_ordered_strike(
            A,
            OrderedStrikeResponse {
                request: next,
                option: option(&game, A, second),
            },
        )
        .unwrap()
    else {
        panic!("both roles settled");
    };
    let hand = own(&game, SeatZone::Hand);
    let before = game.world().members(hand).unwrap().len();
    start_effect(&mut game, id);
    assert_eq!(
        game.advance_effect(96).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    assert_eq!(game.world().locate(temporary.entity).unwrap().zone, base);
    assert_eq!(game.world().locate(second.entity).unwrap().zone, site);
    assert_eq!(game.world().members(hand).unwrap().len(), before + 1);
    assert_eq!(game.pending_triggers().len(), 1);
    assert_eq!(
        game.pending_triggers()[0].origin.source.entity,
        second.entity
    );
    let movement = register_trigger(&mut game);
    start_effect(&mut game, movement);
    cleanup(&mut game, movement);
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_VISIBILITY_PACK"]
fn tornado_only_empowers_from_hidden_and_finishes_on_the_ending_chain() {
    let bytes = packet();
    let packet = read_pack(&bytes).unwrap();
    let mut game = setup_duel(&packet, DECK);
    let site = game.zones().fields[0];
    let base = own(&game, SeatZone::Base);
    occupy(&mut game, site);
    money(&mut game);
    let normal = play_card(&mut game, "riftbound:tornado-warrior");
    let normal = game
        .deploy(DeploymentChoice {
            actor: A,
            source: normal,
            destination: base,
            accelerate: false,
        })
        .unwrap();
    enter(&mut game, normal);
    game.finish_chain_cleanup(normal).unwrap();
    assert!(game.pending_triggers().is_empty());

    let hidden = play_card(&mut game, "riftbound:tornado-warrior");
    let source = game
        .hide(HideChoice {
            actor: A,
            source: hidden,
            site,
        })
        .unwrap()
        .record
        .source;
    next_turn(&mut game, A);
    next_turn(&mut game, B);
    let target = place(&mut game, "riftbound:long-sword", A, site);
    let PrioritySubmission::RevealUnit(revealed) = choose_deployment(&mut game, source, site)
    else {
        panic!("authenticated Hidden unit");
    };
    enter(&mut game, revealed.chain);
    game.begin_trigger_placement().unwrap();
    let Some(PriorityPrompt::TriggerTarget(prompt)) = game.open_trigger_targets(A, 0).unwrap()
    else {
        panic!("site-local object choice");
    };
    let accept = game
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|candidate| candidate.kind == TriggerActionKind::Accept as u16)
        .unwrap();
    let TriggerTargetSubmission::Choice(PriorityPrompt::TriggerTarget(prompt)) = game
        .submit_trigger_target(
            A,
            TriggerTargetResponse {
                request: prompt.request,
                option: accept.try_into().unwrap(),
            },
        )
        .unwrap()
    else {
        panic!("accepted Hidden trigger offers local permanents");
    };
    let TriggerTargetSubmission::Finished {
        chain: Some(trigger),
        ..
    } = game
        .submit_trigger_target(
            A,
            TriggerTargetResponse {
                request: prompt.request,
                option: option(&game, A, target),
            },
        )
        .unwrap()
    else {
        panic!("optional trigger accepted");
    };
    start_effect(&mut game, trigger);
    cleanup(&mut game, trigger);
    let empowered = pack_symbol(game.pack, "counter", "empowered").unwrap();
    assert_eq!(game.view().counter(target, empowered), Some(1));
    game.begin_ending(A).unwrap();
    let ending = register_trigger(&mut game);
    start_effect(&mut game, ending);
    cleanup(&mut game, ending);
    assert_eq!(game.view().counter(target, empowered), Some(0));
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_VISIBILITY_PACK"]
fn battle_preparations_binds_both_seats_runes_and_keeps_secondary_effect_independent() {
    let bytes = packet();
    let packet = read_pack(&bytes).unwrap();
    let mut game = setup_duel(&packet, DECK);
    money(&mut game);
    let hand = own(&game, SeatZone::Hand);
    let base = own(&game, SeatZone::Base);
    let our_runes = own(&game, SeatZone::Runes);
    let enemy_runes = game.zones().owned(B, SeatZone::Runes).unwrap();
    let ally = place(&mut game, "riftbound:apprentice-smith", A, base);
    let gear = place(&mut game, "riftbound:long-sword", A, hand);
    let mine = place(&mut game, "riftbound:order-rune", A, our_runes);
    let theirs = place(&mut game, "riftbound:order-rune", B, enemy_runes);
    for rune in [mine, theirs] {
        game.entry
            .world
            .set_orientation(rune.entity, crate::turn::EXHAUSTED)
            .unwrap();
    }
    let spell = play_card(&mut game, "riftbound:battle-preparations");
    let PrioritySubmission::ShowOff(donor) = choose_visible_spell(&mut game, A, spell) else {
        panic!("gear disclosure");
    };
    assert_eq!(game.observe(B).unwrap().show_off_request(), None);
    let PrioritySubmission::ShowOff(primary) = game
        .submit_show_off(
            A,
            ShowOffResponse {
                request: donor,
                options: &[option(&game, A, gear)],
            },
        )
        .unwrap()
    else {
        panic!("unit selection");
    };
    let PrioritySubmission::ShowOff(secondary) = game
        .submit_show_off(
            A,
            ShowOffResponse {
                request: primary,
                options: &[option(&game, A, ally)],
            },
        )
        .unwrap()
    else {
        panic!("rune selection");
    };
    let PrioritySubmission::Spell(id) = game
        .submit_show_off(
            A,
            ShowOffResponse {
                request: secondary,
                options: &[option(&game, A, mine), option(&game, A, theirs)],
            },
        )
        .unwrap()
    else {
        panic!("fully paid disclosure");
    };
    let slot = game
        .world()
        .members(hand)
        .unwrap()
        .len()
        .try_into()
        .unwrap();
    game.entry
        .world
        .move_entity(
            ally.entity,
            Location { zone: hand, slot },
            IncarnationChange::Advance,
        )
        .unwrap();
    start_effect(&mut game, id);
    cleanup(&mut game, id);
    for rune in [mine, theirs] {
        assert_eq!(
            game.world().resolve_entity(rune).unwrap().orientation,
            READY
        );
    }
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_VISIBILITY_PACK"]
fn empyrean_privately_orders_disclosed_power_and_draws_in_that_order() {
    let bytes = packet();
    let packet = read_pack(&bytes).unwrap();
    let mut game = setup_duel(&packet, DECK);
    money(&mut game);
    let deck = own(&game, SeatZone::Deck);
    let hand = own(&game, SeatZone::Hand);
    let base = own(&game, SeatZone::Base);
    let original: Vec<_> = game.world().members(deck).unwrap()[..3]
        .iter()
        .map(|&entity| game.world().bind_entity(entity).unwrap())
        .collect();
    let donor = play_card(&mut game, "riftbound:premonition");
    let dragon = play_card(&mut game, "riftbound:the-empyrean");
    let PrioritySubmission::ShowOff(request) = choose_deployment(&mut game, dragon, base) else {
        panic!("optional donor");
    };
    let PrioritySubmission::Deployment(id) = game
        .submit_show_off(
            A,
            ShowOffResponse {
                request,
                options: &[option(&game, A, donor)],
            },
        )
        .unwrap()
    else {
        panic!("dragon paid");
    };
    enter(&mut game, id);
    let trigger = register_trigger(&mut game);
    start_effect(&mut game, trigger);
    assert!(matches!(
        game.advance_effect(96).unwrap(),
        ChainProgress::Effect(Progress::NeedChoice(_))
    ));
    let request = game.observe(A).unwrap().shown_prediction_request().unwrap();
    assert_eq!(game.observe(A).unwrap().candidates().unwrap().len(), 3);
    assert_eq!(game.observe(B).unwrap().shown_prediction_request(), None);
    assert!(
        game.observe(B)
            .unwrap()
            .cards_in(deck)
            .is_none_or(|cards| cards.is_empty())
    );
    let progress = game
        .submit_shown_prediction(
            A,
            ShowOffResponse {
                request,
                options: &[option(&game, A, original[0])],
            },
        )
        .unwrap();
    assert!(matches!(
        progress,
        ChainProgress::Effect(Progress::NeedChoice(_))
    ));
    let request = game.observe(A).unwrap().shown_prediction_request().unwrap();
    game.submit_shown_prediction(
        A,
        ShowOffResponse {
            request,
            options: &[option(&game, A, original[2])],
        },
    )
    .unwrap();
    cleanup(&mut game, trigger);
    let hand = game.world().members(hand).unwrap();
    assert_eq!(
        &hand[hand.len() - 2..],
        &[original[2].entity, original[1].entity]
    );
    assert_eq!(
        game.world().members(deck).unwrap().last(),
        Some(&original[0].entity)
    );
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_VISIBILITY_PACK"]
fn empyrean_does_not_reveal_or_price_a_facedown_donor() {
    let bytes = packet();
    let packet = read_pack(&bytes).unwrap();
    let mut game = setup_duel(&packet, DECK);
    let site = game.zones().fields[0];
    let base = own(&game, SeatZone::Base);
    let deck = own(&game, SeatZone::Deck);
    occupy(&mut game, site);
    money(&mut game);
    let donor = play_card(&mut game, "riftbound:hidden-blade");
    let donor = game
        .hide(HideChoice {
            actor: A,
            source: donor,
            site,
        })
        .unwrap()
        .record
        .source;
    let source = play_card(&mut game, "riftbound:the-empyrean");
    let PrioritySubmission::ShowOff(request) = choose_deployment(&mut game, source, base) else {
        panic!("the friendly back is eligible");
    };
    assert_eq!(game.observe(B).unwrap().show_off_request(), None);
    assert!(
        game.observe(B)
            .unwrap()
            .hidden_cards_with_faces()
            .all(|card| card.face.is_none())
    );
    let PrioritySubmission::Deployment(id) = game
        .submit_show_off(
            A,
            ShowOffResponse {
                request,
                options: &[option(&game, A, donor)],
            },
        )
        .unwrap()
    else {
        panic!("Empyrean entered");
    };
    enter(&mut game, id);
    let trigger = register_trigger(&mut game);
    let before = game.world().members(deck).unwrap().len();
    start_effect(&mut game, trigger);
    cleanup(&mut game, trigger);
    assert_eq!(game.world().members(deck).unwrap().len(), before - 2);
    assert!(
        game.observe(B)
            .unwrap()
            .hidden_cards_with_faces()
            .all(|card| card.face.is_none())
    );
    assert_eq!(game.observe(B).unwrap().information_events().count(), 0);
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_VISIBILITY_PACK"]
fn gutter_guardian_excludes_facedown_donors_and_adds_wild_before_responses() {
    let bytes = packet();
    let packet = read_pack(&bytes).unwrap();
    let mut game = setup_duel(&packet, DECK);
    let site = game.zones().fields[0];
    let base = own(&game, SeatZone::Base);
    occupy(&mut game, site);
    money(&mut game);
    let concealed = play_card(&mut game, "riftbound:back-off");
    game.hide(HideChoice {
        actor: A,
        source: concealed,
        site,
    })
    .unwrap();
    let donor = play_card(&mut game, "riftbound:consult-the-past");
    place(&mut game, "riftbound:apprentice-smith", A, base);
    let source = play_card(&mut game, "riftbound:gutter-guardian");
    let PrioritySubmission::ShowOff(request) = choose_deployment(&mut game, source, base) else {
        panic!("printed Hidden donor");
    };
    assert_eq!(game.observe(A).unwrap().candidates().unwrap().len(), 2);
    let PrioritySubmission::Deployment(id) = game
        .submit_show_off(
            A,
            ShowOffResponse {
                request,
                options: &[option(&game, A, donor)],
            },
        )
        .unwrap()
    else {
        panic!("Guardian paid");
    };
    assert_eq!(game.resources.amount(A, game.rules.runes.wild()), Some(0));
    enter(&mut game, id);
    assert_eq!(game.resources.amount(A, game.rules.runes.wild()), Some(1));
    assert!(game.pending_triggers().is_empty());
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_VISIBILITY_PACK"]
fn gutter_guardian_discloses_its_own_revealing_source_and_only_shows_the_chosen_hand_donor() {
    let bytes = packet();
    let packet = read_pack(&bytes).unwrap();
    let mut game = setup_duel(&packet, DECK);
    let site = game.zones().fields[0];
    let other = game.zones().fields[1];
    occupy(&mut game, site);
    occupy(&mut game, other);
    money(&mut game);
    let hidden_donor = play_card(&mut game, "riftbound:back-off");
    game.hide(HideChoice {
        actor: A,
        source: hidden_donor,
        site: other,
    })
    .unwrap();
    let source = play_card(&mut game, "riftbound:gutter-guardian");
    let source = game
        .hide(HideChoice {
            actor: A,
            source,
            site,
        })
        .unwrap()
        .record
        .source;
    let donor = play_card(&mut game, "riftbound:consult-the-past");
    next_turn(&mut game, A);
    next_turn(&mut game, B);
    let PrioritySubmission::ShowOff(request) = choose_deployment(&mut game, source, site) else {
        panic!("Hidden Guard declared Show Off");
    };
    let opponent = game.observe(B).unwrap();
    assert_eq!(opponent.show_off_request(), None);
    let hidden: Vec<_> = opponent.hidden_cards_with_faces().collect();
    assert!(
        hidden
            .iter()
            .any(|card| card.back.site == other && card.face.is_none())
    );
    assert!(
        hidden
            .iter()
            .any(|card| card.back.site == site && card.face.is_some())
    );
    let PrioritySubmission::RevealUnit(revealed) = game
        .submit_show_off(
            A,
            ShowOffResponse {
                request,
                options: &[option(&game, A, donor)],
            },
        )
        .unwrap()
    else {
        panic!("selected Hidden donor legal");
    };
    assert!(game.show_off_ballot().is_none());
    enter(&mut game, revealed.chain);
    assert_eq!(game.resources.amount(A, game.rules.runes.wild()), Some(1));
    assert!(
        game.observe(B)
            .unwrap()
            .hidden_cards_with_faces()
            .all(|card| card.face.is_none())
    );
}
