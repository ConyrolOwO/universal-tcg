use crate::{
    hidden::HideChoice, resources::RuneDomain, spells::SpellTargetResponse,
    triggers::target_ballot::TriggerTargetResponse,
};

use super::*;

type Game<'p> = Duel<'p, Xoshiro256PlusPlus>;
const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const UNIT: &str = "riftbound:veteran-poro";
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
);

fn bytes() -> Vec<u8> {
    fs::read(std::env::var_os("TCG_RIFTBOUND_TOURNAMENT_BOARD_PACK").unwrap()).unwrap()
}

fn fixture<'p>(pack: &PackView<'p>, battlefield: &str) -> Game<'p> {
    setup_duel(
        pack,
        &DECK
            .replace("riftbound:ornn-s-forge", battlefield)
            .replace("riftbound:veiled-temple", "riftbound:sunken-temple"),
    )
}

fn battlefield(game: &Game<'_>, key: &str, owner: SeatId) -> ZoneId {
    game.battlefield_sources()
        .find(|site| {
            let card = game.world().resolve_entity(site.card).unwrap();
            let definition = &game.pack.cards[card.definition.0 as usize];
            card.owner == owner
                && game.pack.strings[definition.card_id.to_native() as usize].as_str() == key
        })
        .unwrap()
        .site
}

fn owned(game: &Game<'_>, seat: SeatId, zone: SeatZone) -> ZoneId {
    game.zones().owned(seat, zone).unwrap()
}

fn fund(game: &mut Game<'_>) {
    game.resources
        .set(A, game.rules.runes.energy(), 16)
        .unwrap();
    for resource in [
        RuneDomain::Body,
        RuneDomain::Calm,
        RuneDomain::Chaos,
        RuneDomain::Fury,
        RuneDomain::Mind,
        RuneDomain::Order,
    ] {
        game.resources
            .set(A, game.rules.runes.power(resource), 4)
            .unwrap();
    }
}

fn hand(game: &mut Game<'_>, key: &str) -> EntityRef {
    let hand = owned(game, A, SeatZone::Hand);
    place(game, key, A, hand)
}

fn set_control(game: &mut Game<'_>, site: ZoneId, controller: SeatId) {
    game.fields
        .iter_mut()
        .find(|field| field.site == site)
        .unwrap()
        .controller = Some(controller);
    game.sync_site_controllers();
}

fn conceal(game: &mut Game<'_>, key: &str, site: ZoneId) -> EntityRef {
    let source = hand(game, key);
    game.hide(HideChoice {
        source,
        site,
        actor: A,
    })
    .unwrap()
    .record
    .source
}

fn turn(game: &mut Game<'_>, seat: SeatId) {
    game.begin_ending(seat).unwrap();
    game.finish_ending().unwrap();
    game.awaken(false).unwrap();
    game.finish_beginning().unwrap();
    game.channel(0, 0).unwrap();
    game.draw_for_turn().unwrap();
    game.finish_draw().unwrap();
}

fn target_index(game: &Game<'_>, target: EntityRef) -> Option<u16> {
    game.observe(A)
        .unwrap()
        .candidates()?
        .iter()
        .position(|action| {
            action
                .subject
                .and_then(|handle| game.entry.observers[0].resolve_handle(game.world(), handle))
                == Some(target)
        })
        .map(|index| u16::try_from(index).unwrap())
}

fn paid_action(
    game: &mut Game<'_>,
    source: EntityRef,
    kind: PriorityActionKind,
) -> PrioritySubmission {
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let PriorityPrompt::Choice { request, actor: A } = game.open_priority(routes, &[]).unwrap()
    else {
        panic!("main declaration");
    };
    let index =
        game.observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|action| {
                action.kind == kind as u16
                    && action.subject.and_then(|handle| {
                        game.entry.observers[0].resolve_handle(game.world(), handle)
                    }) == Some(source)
            })
            .unwrap();
    game.submit_priority(
        A,
        PriorityResponse {
            request,
            option: u16::try_from(index).unwrap(),
        },
        routes,
    )
    .unwrap()
}

fn resolve(game: &mut Game<'_>, id: ChainId) -> ChainProgress {
    assert_eq!(submit_pass(game, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(game, B), Window::ReadyToResolve(id));
    assert_eq!(
        game.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
    game.advance_effect(96).unwrap()
}

fn finish(game: &mut Game<'_>, id: ChainId) {
    assert_eq!(
        game.advance_effect(96).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    game.finish_chain_cleanup(id).unwrap();
}

fn enter(game: &mut Game<'_>, id: ChainId) -> EntityRef {
    let ChainProgress::CleaningUp {
        id: actual,
        entered: Some(played),
    } = game
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap()
    else {
        panic!("deployment must enter");
    };
    assert_eq!(actual, id);
    played.object
}

fn replace_target(game: &mut Game<'_>, object: EntityRef, seat: SeatId) {
    let zone = owned(game, seat, SeatZone::Hand);
    let slot = game
        .world()
        .members(zone)
        .unwrap()
        .len()
        .try_into()
        .unwrap();
    game.entry
        .world
        .move_entity(
            object.entity,
            Location { zone, slot },
            IncarnationChange::Advance,
        )
        .unwrap();
}

fn might(game: &Game<'_>, unit: EntityRef) -> i32 {
    let stat = pack_symbol(game.pack, "stat", "might").unwrap();
    game.view().derived_stat(unit, stat).unwrap()
}

fn zone_first(game: &mut Game<'_>, spell: EntityRef, field: ZoneId) -> NonZeroU32 {
    let PrioritySubmission::SpellZoneFirst(request) = choose_visible_spell(game, A, spell) else {
        panic!("field-first declaration");
    };
    assert_eq!(
        game.observe(A).unwrap().spell_zone_first_request(),
        Some((request, None))
    );
    assert_eq!(game.observe(B).unwrap().spell_zone_first_request(), None);
    let field_index = game
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|action| action.aux == u16::from(field.0))
        .unwrap();
    let PrioritySubmission::SpellZoneFirst(request) = game
        .submit_spell_zone_first(
            A,
            SpellTargetResponse {
                request,
                options: &[field_index.try_into().unwrap()],
            },
        )
        .unwrap()
    else {
        panic!("field pinned before target");
    };
    assert_eq!(
        game.observe(A).unwrap().spell_zone_first_request(),
        Some((request, Some(field)))
    );
    request
}

fn finish_zone_first(
    game: &mut Game<'_>,
    request: NonZeroU32,
    target: Option<EntityRef>,
) -> ChainId {
    let (_, zone) = game.observe(A).unwrap().spell_zone_first_request().unwrap();
    let zone = zone.expect("the field must be locked before finalizing");
    let options = target.map(|object| target_index(game, object).unwrap());
    let PrioritySubmission::Spell(id) = game
        .submit_spell_zone_first(
            A,
            SpellTargetResponse {
                request,
                options: options.as_slice(),
            },
        )
        .unwrap()
    else {
        panic!("field-first spell finalized");
    };
    assert_eq!(
        game.observe(B)
            .unwrap()
            .public_chain_items()
            .last()
            .unwrap()
            .target_zone,
        Some(zone)
    );
    id
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_BOARD_PACK"]
fn bandle_tree_ages_two_independent_facedown_cards() {
    let raw = bytes();
    let pack = read_pack(&raw).unwrap();
    let name = "riftbound:bandle-tree";
    let mut game = fixture(&pack, name);
    let site = battlefield(&game, name, B);
    set_control(&mut game, site, A);
    place(&mut game, UNIT, A, site);
    fund(&mut game);
    let first = conceal(&mut game, "riftbound:back-off", site);
    turn(&mut game, A);
    turn(&mut game, B);
    fund(&mut game);
    let second = conceal(&mut game, "riftbound:back-off", site);
    let third = hand(&mut game, "riftbound:back-off");
    assert!(
        game.hide(HideChoice {
            actor: A,
            source: third,
            site
        })
        .is_err()
    );
    let back_view: Vec<_> = game.observe(B).unwrap().hidden_cards_with_faces().collect();
    assert_eq!(back_view.len(), 2);
    assert!(
        back_view
            .iter()
            .all(|card| card.face.is_none() && card.back.site == site)
    );
    assert_ne!(back_view[0].back.handle, back_view[1].back.handle);
    let ready = game.concealed_records(A);
    assert_eq!(ready.len(), 1);
    assert_eq!(ready[0].source, first);
    let hostile = place(&mut game, UNIT, B, site);
    let PrioritySubmission::SpellTarget(request) = choose_visible_spell(&mut game, A, first) else {
        panic!("pay only the selected Hidden card");
    };
    let option = target_index(&game, hostile).unwrap();
    let id = game
        .submit_spell_target(
            A,
            SpellTargetResponse {
                request,
                options: &[option],
            },
        )
        .unwrap();
    assert_eq!(
        resolve(&mut game, id),
        ChainProgress::CleaningUp { id, entered: None }
    );
    game.finish_chain_cleanup(id).unwrap();
    let remaining: Vec<_> = game.observe(B).unwrap().hidden_cards_with_faces().collect();
    assert_eq!(remaining.len(), 1);
    assert!(remaining[0].face.is_none());
    turn(&mut game, A);
    turn(&mut game, B);
    assert_eq!(game.concealed_records(A)[0].source, second);
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_BOARD_PACK"]
fn concealed_spells_are_skipped_while_spell_locked() {
    let raw = bytes();
    let pack = read_pack(&raw).unwrap();
    let name = "riftbound:bandle-tree";
    let mut game = fixture(&pack, name);
    let site = battlefield(&game, name, B);
    set_control(&mut game, site, A);
    place(&mut game, UNIT, A, site);
    fund(&mut game);
    let hidden = conceal(&mut game, "riftbound:back-off", site);
    turn(&mut game, A);
    turn(&mut game, B);
    fund(&mut game);
    place(&mut game, UNIT, B, site);
    assert!(
        game.discover_spells(A)
            .unwrap()
            .options
            .iter()
            .any(|opt| opt.source == hidden)
    );
    game.facts.spell_locks[usize::from(A.index())] = true;
    assert!(game.discover_spells(A).unwrap().options.is_empty());
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_BOARD_PACK"]
fn candlelit_sanctum_keeps_the_conquerors_predict_private() {
    let raw = bytes();
    let pack = read_pack(&raw).unwrap();
    let name = "riftbound:the-candlelit-sanctum";
    let mut game = fixture(&pack, name);
    let site = battlefield(&game, name, B);
    place(&mut game, UNIT, A, site);
    set_control(&mut game, site, A);
    assert!(matches!(
        game.score(
            BattlefieldScore {
                actor: A,
                site,
                kind: UnitScoringKind::Conquer
            },
            ScorePolicy {
                threshold: THRESHOLD,
                battlefield_prevented: false,
                point_gain_prevented: false,
                replace_point_with_draw: None
            }
        )
        .unwrap(),
        BattlefieldOutcome::Scored { .. }
    ));
    let deck = owned(&game, A, SeatZone::Deck);
    let original: Vec<_> = game
        .world()
        .members(deck)
        .unwrap()
        .iter()
        .take(3)
        .map(|&id| game.world().bind_entity(id).unwrap())
        .collect();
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
    game.finish_trigger_placement().unwrap();
    assert!(matches!(
        resolve(&mut game, id),
        ChainProgress::Effect(Progress::NeedChoice(_))
    ));
    let request = game.observe(A).unwrap().shown_prediction_request().unwrap();
    assert_eq!(game.observe(A).unwrap().candidates().unwrap().len(), 2);
    assert_eq!(game.observe(B).unwrap().shown_prediction_request(), None);
    assert!(game.observe(B).unwrap().candidates().is_none());
    let option = target_index(&game, original[0]).unwrap();
    game.submit_shown_prediction(
        A,
        ShowOffResponse {
            request,
            options: &[option],
        },
    )
    .unwrap();
    finish(&mut game, id);
    let deck_cards = game.world().members(deck).unwrap();
    assert_eq!(deck_cards[0], original[1].entity);
    assert_eq!(deck_cards[1], original[2].entity);
    assert_eq!(deck_cards.last(), Some(&original[0].entity));
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_BOARD_PACK"]
fn pack_returns_gear_unit_or_facedown_without_disclosing_its_face() {
    let raw = bytes();
    let pack = read_pack(&raw).unwrap();
    for target_kind in [UNIT, "riftbound:long-sword", "riftbound:back-off"] {
        let mut game = fixture(&pack, "riftbound:ornn-s-forge");
        let site = game.zones().fields[0];
        let base = owned(&game, A, SeatZone::Base);
        set_control(&mut game, site, A);
        place(&mut game, UNIT, A, site);
        fund(&mut game);
        let gear = place(&mut game, "riftbound:pack-of-wonders", A, base);
        let target = if target_kind == "riftbound:back-off" {
            conceal(&mut game, target_kind, site)
        } else {
            place(&mut game, target_kind, A, base)
        };
        let PrioritySubmission::EquipmentHost(request) =
            paid_action(&mut game, gear, PriorityActionKind::ActivateGear)
        else {
            panic!("Pack chooses a friendly permanent");
        };
        assert!(target_index(&game, gear).is_none());
        assert!(
            game.observe(B)
                .unwrap()
                .hidden_cards_with_faces()
                .all(|card| card.face.is_none())
        );
        let option = target_index(&game, target).unwrap();
        let id = game
            .submit_equipment_host(A, PriorityResponse { request, option })
            .unwrap();
        assert_ne!(
            game.world().resolve_entity(gear).unwrap().orientation,
            READY
        );
        assert_eq!(
            resolve(&mut game, id),
            ChainProgress::CleaningUp { id, entered: None }
        );
        game.finish_chain_cleanup(id).unwrap();
        assert_eq!(
            game.world().locate(target.entity).unwrap().zone,
            owned(&game, A, SeatZone::Hand)
        );
        assert!(
            game.observe(B)
                .unwrap()
                .hidden_cards_with_faces()
                .next()
                .is_none()
        );
        assert_eq!(game.observe(B).unwrap().information_events().count(), 0);
    }
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_BOARD_PACK"]
fn elnuk_can_choose_self_and_only_a_facedown_play_recycles() {
    let raw = bytes();
    let pack = read_pack(&raw).unwrap();
    for (hidden, lose_target) in [(false, false), (true, false), (true, true)] {
        let mut game = fixture(&pack, "riftbound:ornn-s-forge");
        let site = game.zones().fields[0];
        let base = owned(&game, A, SeatZone::Base);
        set_control(&mut game, site, A);
        let ally = place(&mut game, UNIT, A, site);
        let offsite = place(&mut game, UNIT, A, base);
        fund(&mut game);
        let id = if hidden {
            let source = conceal(&mut game, "riftbound:elnuk-herd", site);
            turn(&mut game, A);
            turn(&mut game, B);
            let PrioritySubmission::RevealUnit(revealed) =
                paid_action(&mut game, source, PriorityActionKind::PlayUnit)
            else {
                panic!("Hidden Unit");
            };
            revealed.chain
        } else {
            let source = hand(&mut game, "riftbound:elnuk-herd");
            game.deploy(DeploymentChoice {
                actor: A,
                source,
                destination: base,
                accelerate: false,
            })
            .unwrap()
        };
        let source = enter(&mut game, id);
        let target = if hidden { ally } else { source };
        let before = might(&game, target);
        game.begin_trigger_placement().unwrap();
        let Some(PriorityPrompt::TriggerTarget(prompt)) = game.open_trigger_targets(A, 0).unwrap()
        else {
            panic!("choose friendly Unit");
        };
        assert_eq!(target_index(&game, offsite).is_none(), hidden);
        let option = target_index(&game, target).unwrap();
        let TriggerTargetSubmission::Finished {
            chain: Some(id), ..
        } = game
            .submit_trigger_target(
                A,
                TriggerTargetResponse {
                    request: prompt.request,
                    option,
                },
            )
            .unwrap()
        else {
            panic!("targeted trigger finalized");
        };
        if lose_target {
            replace_target(&mut game, target, A);
        }
        assert_eq!(
            resolve(&mut game, id),
            ChainProgress::CleaningUp { id, entered: None }
        );
        game.finish_chain_cleanup(id).unwrap();
        if !lose_target {
            assert_eq!(might(&game, target), before + 3);
        }
        if hidden {
            let deck = owned(&game, A, SeatZone::Deck);
            assert_eq!(
                game.world().members(deck).unwrap().last(),
                Some(&source.entity)
            );
        } else {
            assert_eq!(game.entity_zone(source), Some(base));
        }
    }
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_BOARD_PACK"]
fn moonfall_moves_before_live_debuff_and_accepts_empty_decline_or_stale_targets() {
    let raw = bytes();
    let pack = read_pack(&raw).unwrap();
    for (select, decline, stale, already_there) in [
        (false, false, false, false),
        (true, false, false, false),
        (true, true, false, false),
        (true, false, true, false),
        (true, false, false, true),
    ] {
        let mut game = fixture(&pack, "riftbound:ornn-s-forge");
        let [site, other] = game.zones().fields;
        let base = owned(&game, B, SeatZone::Base);
        set_control(&mut game, site, B);
        place(&mut game, UNIT, A, site);
        let local_enemy = place(&mut game, UNIT, B, site);
        let remote_enemy = place(&mut game, UNIT, B, base);
        let initial = might(&game, local_enemy);
        fund(&mut game);
        let source = hand(&mut game, "riftbound:moonfall");
        let request = zone_first(&mut game, source, site);
        assert!(target_index(&game, local_enemy).is_some());
        assert!(target_index(&game, remote_enemy).is_some());
        let target = if already_there {
            local_enemy
        } else {
            remote_enemy
        };
        let id = finish_zone_first(&mut game, request, select.then_some(target));
        if stale {
            replace_target(&mut game, remote_enemy, B);
        }
        let progress = resolve(&mut game, id);
        if select && !stale && !already_there {
            assert!(matches!(
                progress,
                ChainProgress::Effect(Progress::NeedChoice(_))
            ));
            let request = game
                .observe(A)
                .unwrap()
                .optional_zone_move_request()
                .unwrap();
            assert_eq!(game.observe(B).unwrap().optional_zone_move_request(), None);
            assert_eq!(might(&game, local_enemy), initial);
            game.submit_optional_zone_move(
                A,
                PriorityResponse {
                    request,
                    option: u16::from(decline),
                },
            )
            .unwrap();
            finish(&mut game, id);
        } else {
            assert_eq!(progress, ChainProgress::CleaningUp { id, entered: None });
            game.finish_chain_cleanup(id).unwrap();
        }
        assert_eq!(might(&game, local_enemy), initial - 2);
        if !stale {
            let moved = select && !decline && !already_there;
            assert_eq!(
                game.entity_zone(remote_enemy),
                Some(if moved { site } else { base })
            );
            assert_eq!(
                might(&game, remote_enemy),
                initial - if moved { 2 } else { 0 }
            );
        }
        assert_ne!(site, other);
    }
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_BOARD_PACK"]
fn resonating_strike_chooses_locked_site_and_grants_might_even_if_move_is_prohibited() {
    let raw = bytes();
    let pack = read_pack(&raw).unwrap();
    for blocked in [false, true] {
        let mut game = fixture(&pack, "riftbound:ornn-s-forge");
        let [site, other] = game.zones().fields;
        let base = owned(&game, A, SeatZone::Base);
        set_control(&mut game, site, A);
        set_control(&mut game, other, A);
        let local = place(&mut game, UNIT, A, site);
        place(&mut game, UNIT, A, other);
        let mover = place(&mut game, UNIT, A, base);
        let initial = might(&game, mover);
        fund(&mut game);
        let spell = conceal(&mut game, "riftbound:resonating-strike", site);
        turn(&mut game, A);
        turn(&mut game, B);
        let PrioritySubmission::SpellZoneFirst(request) = choose_visible_spell(&mut game, A, spell)
        else {
            panic!("concealed field-first declaration");
        };
        let observation = game.observe(A).unwrap();
        let [choice] = observation.candidates().unwrap() else {
            panic!("only the locked field is selectable");
        };
        assert_eq!(choice.aux, u16::from(site.0));
        let PrioritySubmission::SpellZoneFirst(request) = game
            .submit_spell_zone_first(
                A,
                SpellTargetResponse {
                    request,
                    options: &[0],
                },
            )
            .unwrap()
        else {
            panic!("now choose mover");
        };
        assert!(target_index(&game, local).is_none());
        let id = finish_zone_first(&mut game, request, Some(mover));
        if blocked {
            game.turn_effects.movement_locks.push((A, mover));
        }
        assert_eq!(
            resolve(&mut game, id),
            ChainProgress::CleaningUp { id, entered: None }
        );
        game.finish_chain_cleanup(id).unwrap();
        assert_eq!(
            game.entity_zone(mover),
            Some(if blocked { base } else { site })
        );
        assert_eq!(might(&game, mover), initial + 2);
    }
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_BOARD_PACK"]
fn janna_heals_live_local_friends_with_or_without_moving_an_enemy() {
    let raw = bytes();
    let pack = read_pack(&raw).unwrap();
    for (choose, stale) in [(false, false), (true, false), (true, true)] {
        let mut game = fixture(&pack, "riftbound:ornn-s-forge");
        let site = game.zones().fields[0];
        let base = owned(&game, A, SeatZone::Base);
        set_control(&mut game, site, A);
        let ally = place(&mut game, UNIT, A, site);
        let remote = place(&mut game, UNIT, A, base);
        let enemy = place(&mut game, UNIT, B, site);
        let damage = pack_symbol(game.pack, "counter", "damage").unwrap();
        for unit in [ally, remote, enemy] {
            game.facts.set_counter(unit, damage, 1);
        }
        fund(&mut game);
        let source = hand(&mut game, "riftbound:janna-savior");
        let deploy = game
            .deploy(DeploymentChoice {
                actor: A,
                source,
                destination: site,
                accelerate: false,
            })
            .unwrap();
        enter(&mut game, deploy);
        game.begin_trigger_placement().unwrap();
        let Some(PriorityPrompt::TriggerTarget(prompt)) = game.open_trigger_targets(A, 0).unwrap()
        else {
            panic!("Janna's optional enemy target");
        };
        let target = choose.then(|| target_index(&game, enemy).unwrap());
        let TriggerTargetSubmission::Finished {
            chain: Some(id), ..
        } = game
            .submit_trigger_target_group(
                A,
                TriggerTargetGroupResponse {
                    request: prompt.request,
                    options: target.as_slice(),
                },
            )
            .unwrap()
        else {
            panic!("Janna's trigger announced");
        };
        if stale {
            replace_target(&mut game, enemy, B);
        }
        assert_eq!(
            resolve(&mut game, id),
            ChainProgress::CleaningUp { id, entered: None }
        );
        game.finish_chain_cleanup(id).unwrap();
        assert_eq!(game.view().counter(ally, damage), Some(0));
        assert_eq!(game.view().counter(remote, damage), Some(1));
        if !stale {
            assert_eq!(game.view().counter(enemy, damage), Some(1));
            assert_eq!(
                game.entity_zone(enemy),
                Some(if choose {
                    owned(&game, B, SeatZone::Base)
                } else {
                    site
                })
            );
        }
    }

    let mut game = fixture(&pack, "riftbound:ornn-s-forge");
    let [controlled, hostile] = game.zones().fields;
    let base = owned(&game, A, SeatZone::Base);
    place(&mut game, UNIT, A, controlled);
    place(&mut game, UNIT, B, hostile);
    set_control(&mut game, controlled, A);
    set_control(&mut game, hostile, B);
    fund(&mut game);
    let lower = hand(&mut game, "riftbound:consult-the-past");
    let PrioritySubmission::Spell(lower_id) = choose_visible_spell(&mut game, A, lower) else {
        panic!("lower spell establishes reaction priority");
    };
    let source = hand(&mut game, "riftbound:janna-savior");
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let PriorityPrompt::Choice { request, actor: A } = game.open_priority(routes, &[]).unwrap()
    else {
        panic!("Janna can react above a spell");
    };
    let candidate_fields: Vec<_> = game
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .enumerate()
        .filter_map(|(index, action)| {
            (action.kind == PriorityActionKind::PlayUnit as u16
                && action.subject.and_then(|handle| {
                    game.entry.observers[0].resolve_handle(game.world(), handle)
                }) == Some(source))
            .then_some((u16::try_from(index).unwrap(), action.aux))
        })
        .collect();
    assert_eq!(
        candidate_fields
            .iter()
            .map(|&(_, zone)| zone)
            .collect::<Vec<_>>(),
        [u16::from(base.0), u16::from(controlled.0)]
    );
    let option = candidate_fields[1].0;
    let PrioritySubmission::Deployment(upper) = game
        .submit_priority(A, PriorityResponse { request, option }, routes)
        .unwrap()
    else {
        panic!("signed reaction Unit deployment");
    };
    assert_eq!(game.turn.priority().window(), Window::ReadyToResolve(upper));
    let entered = enter(&mut game, upper);
    assert_eq!(game.entity_zone(entered), Some(controlled));
    assert_eq!(game.turn.priority().chain()[0].id, lower_id);
}
