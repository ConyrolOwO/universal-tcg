use tcg_core::{CardDefId, EntityState};

use crate::{
    hidden::{HiddenCards, HiddenSite, HiddenUnitWindow, HideChoice, HideContext, HideWindow},
    setup::READY,
    spells::{CastSpell, SpellChoice, SpellContext, Spells},
};

use super::*;

fn put(pack: &PackView<'_>, world: &mut WorldState, zone: ZoneId, slug: &str) -> EntityRef {
    put_for(pack, world, A, zone, slug)
}

fn put_for(
    pack: &PackView<'_>,
    world: &mut WorldState,
    owner: SeatId,
    zone: ZoneId,
    slug: &str,
) -> EntityRef {
    let key = format!("riftbound:{slug}");
    let definition = pack
        .body
        .cards
        .iter()
        .position(|def| pack.body.strings[def.card_id.to_native() as usize].as_str() == key)
        .map(|index| CardDefId(index as u32))
        .unwrap();
    let entity = world
        .add_entity(
            EntityState {
                definition,
                owner,
                controller: owner,
                orientation: READY,
                ..EntityState::default()
            },
            Location {
                zone,
                slot: world.members(zone).unwrap().len() as u16,
            },
        )
        .unwrap();
    world.bind_entity(entity).unwrap()
}

#[test]
#[ignore = "requires the signed 519 V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn hide_placement_projects_after_runes_and_before_gear_activations_and_spells() {
    let pack = pack();
    let tape = tape(SEED1);
    let mut entry = open(&pack, &tape, Some(A), [&[3, 0], &[2]]);
    let zones = entry.zones;
    let [local, remote] = zones.fields;
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let runes_zone = zones.owned(A, SeatZone::Runes).unwrap();
    put(&pack, &mut entry.world, local, "veteran-poro");
    let cub = put(&pack, &mut entry.world, hand, "pakaa-cub");
    let dreamroot = put(&pack, &mut entry.world, hand, "blossoming-dreamroot");
    let sword = put(&pack, &mut entry.world, base, "long-sword");
    let consult = put(&pack, &mut entry.world, hand, "consult-the-past");
    for slug in ["order-rune", "order-rune", "mind-rune", "fury-rune"] {
        put(&pack, &mut entry.world, runes_zone, slug);
    }
    let fields = [
        BattlefieldControl {
            site: local,
            controller: Some(A),
        },
        BattlefieldControl {
            site: remote,
            controller: Some(B),
        },
    ];
    let sites = fields.map(HiddenSite::from);
    let turn = TurnFlow::<CastSpell>::from_opening(pack.body, &entry).unwrap();
    let runes = RuneRules::read(&pack, zones).unwrap();
    let mut pools = ResourcePools::default();
    let deployments = Deployments::from_pack(pack.body, zones).unwrap();
    let spells = Spells::from_pack(pack.body, zones).unwrap();
    let movement = Movement::from_archive(pack.body, zones).unwrap();
    let hidden = HiddenCards::from_pack(pack.body, zones).unwrap();
    let model = BoardModel::from_archive(pack.body).unwrap();
    let facts = BoardFacts::default();
    let board = TestBoard {
        board: &model,
        history: turn.history(),
        facts: &facts,
        fields: &fields,
    };
    let spell_board = model.spells(BoardServices {
        history: turn.history(),
        resources: None,
        facts: &facts,
    });
    let spell_options = spells
        .discover(
            &SpellContext {
                world: &mut entry.world,
                pools: &mut pools,
                rune_rules: &runes,
                board: &spell_board,
            },
            turn.priority(),
            A,
        )
        .unwrap()
        .options;
    let hide_options = hidden.options(
        &HideContext {
            world: &mut entry.world,
            pools: &mut pools,
            runes: &runes,
        },
        &HideWindow {
            priority: turn.priority(),
            turn: turn.turn(),
            sites: &sites,
        },
        A,
    );
    assert_eq!(
        hide_options
            .iter()
            .map(|option| (option.choice.source, option.choice.site))
            .collect::<Vec<_>>(),
        [(cub, local), (consult, local)]
    );
    let sword_def = entry.world.resolve_entity(sword).unwrap().definition;
    let sword_slots = &pack.body.cards[sword_def.0 as usize].slots;
    let start = sword_slots.start.to_native();
    let activation = (start..start + sword_slots.len.to_native())
        .find_map(|slot| {
            read_activation_spec(pack.body, sword_def, slot)
                .ok()
                .flatten()
        })
        .unwrap();
    let defer_equip = DeferredAction {
        rule: DeferredRule::Activation,
        source: Some(sword),
        target: None,
        destination: None,
        ticket: activation.slot_index,
    };
    let choices = PriorityChoices {
        deployments: &deployments,
        movement: &movement,
        fields: &fields,
    };
    let PriorityBallotState::Choice(ballot) = choices
        .build_with_private_options(
            &DeploymentContext {
                world: &mut entry.world,
                pools: &mut pools,
                runes: &runes,
                board: &board,
            },
            &turn,
            REQUEST,
            |_, _| RouteRule::default(),
            PriorityPrivateOptions {
                spells: &spell_options,
                hides: &hide_options,
                ..PriorityPrivateOptions::default()
            },
            &[defer_equip],
        )
        .unwrap()
    else {
        panic!("expected a Main ballot")
    };

    let mut order = Vec::new();
    let mut hide_index = None;
    for (index, action) in ballot.trusted_actions().iter().enumerate() {
        let kind = match action {
            PriorityAction::Deploy(option) if option.choice.source == cub => "play_unit",
            PriorityAction::Move(_) => "move",
            PriorityAction::Rune(rune) if rune.kind == RuneActionKind::Exhaust => "tap_rune",
            PriorityAction::Rune(_) => "recycle_rune",
            PriorityAction::Hide(option) if option.choice.source == cub => {
                hide_index = Some(index);
                "hide_card"
            }
            PriorityAction::Deploy(option) if option.choice.source == dreamroot => "play_gear",
            PriorityAction::Unsupported(option) if option.source == Some(sword) => "activate_equip",
            PriorityAction::Spell(option) if option.source == consult => "play_spell",
            PriorityAction::EndTurn => "end_turn",
            _ => continue,
        };
        if !order.contains(&kind) {
            order.push(kind);
        }
    }
    assert_eq!(
        order,
        [
            "play_unit",
            "move",
            "tap_rune",
            "recycle_rune",
            "hide_card",
            "play_gear",
            "activate_equip",
            "play_spell",
            "end_turn"
        ]
    );
    let hide_index = hide_index.unwrap();

    let [mut owner, mut opponent] = [A, B].map(ObservationCache::new);
    for cache in [&mut owner, &mut opponent] {
        cache
            .rebuild(&entry.world, Some(ballot.projection()), |_, _, _, _| None)
            .unwrap();
    }
    assert!(opponent.observe_view().candidates.is_none());
    let projected = owner.observe_view().candidates.unwrap()[hide_index];
    assert_eq!(projected.kind, PriorityActionKind::Hide as u16);
    assert_eq!(projected.aux, u16::from(local.0));
    assert_eq!(
        ballot.cost(projected.cost_ref),
        Some(ActionCost {
            energy: 0,
            power: 1
        })
    );
    assert_eq!(
        owner.resolve_handle(&entry.world, projected.subject.unwrap()),
        Some(cub)
    );
    assert_eq!(
        ballot
            .bind(
                &entry.world,
                Window::Main(A),
                &owner,
                A,
                PriorityResponse {
                    request: REQUEST,
                    option: hide_index as u16
                }
            )
            .unwrap(),
        PriorityAction::Hide(hide_options[0])
    );
}

fn next_main(
    pack: &PackView<'_>,
    entry: &mut DuelEntry<ScriptedRng<'_>>,
    turn: &mut TurnFlow<CastSpell>,
    pools: &mut ResourcePools,
) {
    let victory = NonZeroU32::new(8).unwrap();
    turn.begin_ending(turn.active()).unwrap();
    turn.finish_ending(pools).unwrap();
    turn.awaken(pack.body, &mut entry.world, false).unwrap();
    turn.finish_beginning(victory).unwrap();
    turn.channel(&mut entry.world, turn.base_channel_limit(), 0)
        .unwrap();
    turn.draw(&mut entry.world, &mut entry.rng, victory, false)
        .unwrap();
    turn.finish_draw().unwrap();
}

#[test]
#[ignore = "requires the signed V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn revealed_unit_options_keep_old_window_order_and_only_the_owners_face_handle() {
    let pack = pack();
    let tape = tape(SEED1);
    for expected in [
        Window::Main(A),
        Window::ShowdownFocus(A),
        Window::SpellPriority(A),
    ] {
        let mut entry = open(&pack, &tape, Some(A), [&[3, 0], &[2]]);
        let zones = entry.zones;
        let [local, remote] = zones.fields;
        put(&pack, &mut entry.world, local, "veteran-poro");
        put(&pack, &mut entry.world, remote, "veteran-poro");
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let cub = put(&pack, &mut entry.world, hand, "pakaa-cub");
        let consult = put(&pack, &mut entry.world, hand, "consult-the-past");
        let sword = put(&pack, &mut entry.world, hand, "long-sword");
        let fields = zones.fields.map(|site| BattlefieldControl {
            site,
            controller: Some(A),
        });
        let sites = fields.map(HiddenSite::from);
        let runes = RuneRules::read(&pack, zones).unwrap();
        let mut pools = ResourcePools::default();
        let mut turn = TurnFlow::<CastSpell>::from_opening(pack.body, &entry).unwrap();
        let mut hidden = HiddenCards::from_pack(pack.body, zones).unwrap();
        hidden
            .commit(
                &mut HideContext {
                    world: &mut entry.world,
                    pools: &mut pools,
                    runes: &runes,
                },
                &HideWindow {
                    priority: turn.priority(),
                    turn: turn.turn(),
                    sites: &sites,
                },
                HideChoice {
                    actor: A,
                    source: cub,
                    site: local,
                },
                None,
            )
            .unwrap();
        next_main(&pack, &mut entry, &mut turn, &mut pools);
        let model = BoardModel::from_archive(pack.body).unwrap();
        let facts = BoardFacts::default();
        let spells = Spells::from_pack(pack.body, zones).unwrap();
        if expected == Window::Main(A) {
            next_main(&pack, &mut entry, &mut turn, &mut pools);
        } else {
            put_for(&pack, &mut entry.world, B, local, "harnessed-dragon");
            turn.priority_mut().open_showdown(local, B, false).unwrap();
            if expected == Window::SpellPriority(A) {
                let premonition = put_for(
                    &pack,
                    &mut entry.world,
                    B,
                    zones.owned(B, SeatZone::Hand).unwrap(),
                    "premonition",
                );
                let history = turn.history().clone();
                let rules = model.spells(BoardServices {
                    history: &history,
                    resources: None,
                    facts: &facts,
                });
                pools.set(B, runes.energy(), 10).unwrap();
                pools
                    .set(B, runes.power(crate::resources::RuneDomain::Mind), 3)
                    .unwrap();
                spells
                    .cast(
                        &mut SpellContext {
                            world: &mut entry.world,
                            pools: &mut pools,
                            rune_rules: &runes,
                            board: &rules,
                        },
                        turn.priority_mut(),
                        SpellChoice {
                            actor: B,
                            source: premonition,
                            targets: &[],
                            chain_target: None,
                        },
                    )
                    .unwrap();
            }
            turn.priority_mut().pass(B).unwrap();
        }
        assert_eq!(turn.priority().window(), expected);
        let rune_zone = zones.owned(A, SeatZone::Runes).unwrap();
        put(&pack, &mut entry.world, rune_zone, "mind-rune");
        put(&pack, &mut entry.world, rune_zone, "fury-rune");
        pools.set(A, runes.energy(), 4).unwrap();
        let rules = model.spells(BoardServices {
            history: turn.history(),
            resources: None,
            facts: &facts,
        });
        let spell_options = spells
            .discover(
                &SpellContext {
                    world: &mut entry.world,
                    pools: &mut pools,
                    rune_rules: &runes,
                    board: &rules,
                },
                turn.priority(),
                A,
            )
            .unwrap()
            .options;
        let hides = hidden.options(
            &HideContext {
                world: &mut entry.world,
                pools: &mut pools,
                runes: &runes,
            },
            &HideWindow {
                priority: turn.priority(),
                turn: turn.turn(),
                sites: &sites,
            },
            A,
        );
        let available = HiddenUnitWindow {
            turn: turn.turn(),
            sites: &sites,
            allows_unit: &|_, _| true,
        };
        let reveals = hidden.unit_options(&entry.world, turn.priority(), &available, A);
        let [reveal] = reveals.as_slice() else {
            panic!("one concealed unit has reached its first reveal window")
        };
        assert_eq!(
            (reveal.choice.source, reveal.choice.destination),
            (cub, local)
        );
        let deployments = Deployments::from_pack(pack.body, zones).unwrap();
        let movement = Movement::from_archive(pack.body, zones).unwrap();
        let choices = PriorityChoices {
            deployments: &deployments,
            movement: &movement,
            fields: &fields,
        };
        let board = TestBoard {
            board: &model,
            history: turn.history(),
            facts: &facts,
            fields: &fields,
        };
        let context = DeploymentContext {
            world: &mut entry.world,
            pools: &mut pools,
            runes: &runes,
            board: &board,
        };
        let private = PriorityPrivateOptions {
            spells: &spell_options,
            hides: &hides,
            revealed_units: &reveals,
            ..PriorityPrivateOptions::default()
        };
        let build = |private| {
            choices.build_with_private_options(
                &context,
                &turn,
                REQUEST,
                |_, _| RouteRule::default(),
                private,
                &[],
            )
        };
        let PriorityBallotState::Choice(ballot) = build(private).unwrap() else {
            panic!("priority has a seat")
        };
        let actions = ballot.trusted_actions();
        let index = actions
            .iter()
            .position(|action| *action == PriorityAction::RevealUnit(*reveal))
            .unwrap();
        let spell = actions.iter().position(|action| matches!(action, PriorityAction::Spell(option) if option.source == consult)).unwrap();
        let gear = actions.iter().position(|action| matches!(action, PriorityAction::Deploy(option) if option.choice.source == sword)).unwrap();
        let first_rune = actions
            .iter()
            .position(|action| matches!(action, PriorityAction::Rune(_)))
            .unwrap();
        if expected == Window::Main(A) {
            let hide = actions.iter().position(|action| matches!(action, PriorityAction::Hide(option) if option.choice.source == consult && option.choice.site == remote)).unwrap();
            assert!(first_rune < index && index < hide && hide < gear && gear < spell);
        } else {
            assert!(hides.is_empty());
            assert!(spell < index && index < gear && gear < first_rune);
        }
        let invalid = [crate::hidden::HiddenUnitOption {
            choice: crate::hidden::HiddenUnitChoice {
                actor: B,
                ..reveal.choice
            },
            ..*reveal
        }];
        assert!(matches!(
            build(PriorityPrivateOptions {
                revealed_units: &invalid,
                ..private
            }),
            Err(BallotError::WrongSeat)
        ));

        let [mut owner_cache, mut opponent_cache] = [A, B].map(ObservationCache::new);
        for cache in [&mut owner_cache, &mut opponent_cache] {
            cache
                .rebuild(
                    context.world,
                    Some(ballot.projection()),
                    |seat, object, location, zone| hidden.visibility(seat, object, location, zone),
                )
                .unwrap();
        }
        let option = owner_cache.observe_view().candidates.unwrap()[index];
        assert_eq!(
            (option.kind, option.flags, option.aux),
            (
                PriorityActionKind::PlayUnit as u16,
                REVEALED_UNIT,
                u16::from(local.0)
            )
        );
        assert_eq!(
            ballot.cost(option.cost_ref),
            Some(ActionCost {
                energy: 0,
                power: 0
            })
        );
        assert_eq!(
            owner_cache.resolve_handle(context.world, option.subject.unwrap()),
            Some(cub)
        );
        assert!(opponent_cache.observe_view().candidates.is_none());
        assert!(
            opponent_cache
                .observe_view()
                .cards_in(zones.concealed[0])
                .unwrap()
                .is_empty()
        );
        let response = PriorityResponse {
            request: REQUEST,
            option: index as u16,
        };
        assert!(matches!(
            ballot.bind(context.world, expected, &opponent_cache, B, response),
            Err(BallotError::WrongSeat)
        ));
        assert_eq!(
            ballot
                .bind(context.world, expected, &owner_cache, A, response)
                .unwrap(),
            PriorityAction::RevealUnit(*reveal)
        );
    }
}
