use std::{
    io::{BufRead, BufReader},
    num::NonZeroU32,
    path::PathBuf,
};

use serde_json::Value;

use crate::{
    ballots::{
        ActionCost, GEAR_REACTION, PriorityAction, PriorityActionKind, PriorityBallotState,
        PriorityChoices, PriorityResponse,
    },
    board_view::{BoardFacts, BoardModel, BoardServices},
    duel::Item,
    movement::{BattlefieldControl, Movement, RouteRule},
    setup::OpeningProgress,
    spells::{SpellChoice, SpellContext, Spells},
    turn::TurnFlow,
};

use super::*;

const REQUEST: NonZeroU32 = NonZeroU32::new(17).unwrap();

struct ReactionBoard<'a, 'p> {
    model: &'a BoardModel<'p>,
    services: BoardServices<'a>,
}

impl DeploymentState for ReactionBoard<'_, '_> {
    fn expressions<'s>(&'s self, world: &'s WorldState) -> impl ExprHost + 's {
        self.model.view(world, self.services)
    }

    fn battlefield_controller(&self, _: &WorldState, _: ZoneId) -> Option<SeatId> {
        None
    }
}

fn first_main<'a>(
    pack: &PackView<'_>,
    witness: &Value,
    tape: &'a [u64],
) -> DuelEntry<ScriptedRng<'a>> {
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../tcg_database/games/riftbound/decks/tournament");
    let names = witness["decks"].as_array().unwrap();
    let decks: Vec<DeckSpec> = names
        .iter()
        .map(|name| {
            let path = directory.join(format!("{}.json", name.as_str().unwrap()));
            let fixture: Value = serde_json::from_reader(fs::File::open(path).unwrap()).unwrap();
            serde_json::from_value(fixture["deck"].clone()).unwrap()
        })
        .collect();
    let mut opening =
        Opening::new(pack, [&decks[0], &decks[1]], None, ScriptedRng::new(tape)).unwrap();
    for step in witness["mulligans"].as_array().unwrap() {
        let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
            panic!("expected the signed mulligan");
        };
        let view = opening.observe(actor).unwrap();
        let options = view.candidates().unwrap();
        let picks: Vec<_> = step["answer"]
            .as_array()
            .unwrap()
            .iter()
            .map(|index| options[index.as_u64().unwrap() as usize].subject.unwrap())
            .collect();
        opening.submit_mulligan(actor, request_id, &picks).unwrap();
    }
    opening.finish_empty_beginning().unwrap();
    let entry = opening.into_first_main().unwrap();
    assert_eq!(entry.rng.cursor(), tape.len());
    entry
}

fn tape(opening: &Value) -> Vec<u64> {
    opening["random"]
        .as_array()
        .unwrap()
        .iter()
        .map(|pick| {
            let upper = u128::from(pick[0].as_u64().unwrap());
            let value = u128::from(pick[1].as_u64().unwrap());
            assert!(value < upper && upper > 1);
            (((2 * value + 1) << 63) / upper) as u64
        })
        .collect()
}

#[test]
#[ignore = "requires the signed V136 pack and first-decision tournament oracle JSONL"]
fn v136_reaction_gear_matches_tournament_seeds_83_and_340() {
    let bytes = archived();
    let pack = read_pack(&bytes).unwrap();
    assert_eq!(pack.header.snapshot_id, SNAPSHOT);
    let oracle = std::env::var_os("TCG_RIFTBOUND_OPENING_ORACLE").unwrap();
    let rows = BufReader::new(fs::File::open(oracle).unwrap());
    let mut verified = 0;
    for (index, line) in rows.lines().enumerate().take(340) {
        let seed = index + 1;
        let (slug, physical, energy, power, rune_choices) = match seed {
            83 => (
                "long-sword",
                97,
                2,
                1,
                &[
                    (RuneActionKind::Exhaust, 108),
                    (RuneActionKind::Exhaust, 98),
                    (RuneActionKind::Recycle, 108),
                ][..],
            ),
            340 => (
                "cloth-armor",
                82,
                1,
                0,
                &[(RuneActionKind::Exhaust, 107)][..],
            ),
            _ => continue,
        };
        let witness: Value = serde_json::from_str(&line.unwrap()).unwrap();
        assert_eq!(witness["seed"].as_u64(), Some(seed as u64));
        let main = &witness["first_decision"];
        assert_eq!(main["window"], "main");
        assert_eq!(main["actor"], "B");
        let legacy = main["options"]
            .as_array()
            .unwrap()
            .iter()
            .find(|option| {
                option["value"]["card"] == physical && option["public"]["action"] == "play_gear"
            })
            .unwrap();
        let view = &legacy["public"];
        assert_eq!(view["card_id"], format!("riftbound:{slug}"));
        assert_eq!(view["timing"], "reaction");
        assert_eq!(view["destination"], "B.base");
        assert_eq!(view["energy"], energy);
        assert_eq!(view["power"], power);

        let tape = tape(&witness);
        let mut entry = first_main(&pack, &witness, &tape);
        let zones = entry.zones;
        let mut turn = TurnFlow::<AnnouncedDeployment>::from_opening(pack.body, &entry).unwrap();
        let source = entry.world.bind_entity(EntityId(physical - 1)).unwrap();
        assert_eq!(
            entry.world.resolve_entity(source).unwrap().definition,
            printed(pack.body, slug)
        );
        let base = owned(zones, B, SeatZone::Base);
        let hand = owned(zones, B, SeatZone::Hand);
        let chain = owned(zones, B, SeatZone::Chain);
        let movement = Movement::from_archive(pack.body, zones).unwrap();
        let fields = zones.fields.map(|site| BattlefieldControl {
            site,
            controller: None,
        });
        let runes = RuneRules::read(&pack, zones).unwrap();
        let deployment = Deployments::from_pack(pack.body, zones).unwrap();
        let mut pools = ResourcePools::default();
        let model = BoardModel::from_archive(pack.body).unwrap();
        let mut facts = BoardFacts::default();
        let relation = pack_symbol(pack.body, "relation", "site").unwrap();
        for field in entry.battlefields {
            facts.set_associated_zone(field.card, relation, Some(field.site));
            facts.set_site_controller(field.card, None);
        }
        let history = TurnHistory::from_pack(pack.body, 2).unwrap();
        let board = ReactionBoard {
            model: &model,
            services: BoardServices {
                history: &history,
                resources: None,
                facts: &facts,
            },
        };
        let mut context = DeploymentContext {
            world: &mut entry.world,
            pools: &mut pools,
            runes: &runes,
            board: &board,
        };
        let PriorityBallotState::Choice(ballot) = (PriorityChoices {
            deployments: &deployment,
            movement: &movement,
            fields: &fields,
        })
        .build(&context, &turn, REQUEST, |_, _| RouteRule::default(), &[])
        .unwrap() else {
            panic!("the signed first Main must offer a ballot");
        };
        for cache in &mut entry.observers {
            cache
                .rebuild(context.world, Some(ballot.projection()), |_, _, _, _| None)
                .unwrap();
        }
        assert!(entry.observers[0].observe_view().candidates.is_none());
        let cache = &entry.observers[1];
        let seen = cache.observe_view();
        let options = seen.candidates.unwrap();
        let position = options
            .iter()
            .position(|option| {
                option.kind == PriorityActionKind::PlayGear as u16
                    && option
                        .subject
                        .and_then(|handle| cache.resolve_handle(context.world, handle))
                        == Some(source)
            })
            .unwrap();
        assert_eq!(options[position].flags, GEAR_REACTION);
        assert_eq!(
            ballot.cost(options[position].cost_ref),
            Some(ActionCost { energy, power })
        );
        assert!(
            options[..position]
                .iter()
                .any(|option| option.kind == RuneActionKind::Exhaust as u16)
        );
        assert!(
            !options[position..]
                .iter()
                .any(|option| option.kind == RuneActionKind::Exhaust as u16)
        );
        let answer = PriorityResponse {
            request: REQUEST,
            option: u16::try_from(position).unwrap(),
        };
        let PriorityAction::Deploy(option) = ballot
            .bind(context.world, turn.priority().window(), cache, B, answer)
            .unwrap()
        else {
            panic!("the opaque Gear candidate must bind to the original deployment");
        };
        assert_eq!(option.choice.source, source);
        assert_eq!(option.choice.destination, base);
        assert_eq!(option.timing, Timing::Reaction);

        let receipt = deployment
            .quote(&mut context, turn.priority(), option.choice)
            .unwrap();
        assert_eq!(productions(&receipt), rune_choices);
        assert_eq!(context.world.locate(source.entity).unwrap().zone, hand);
        let id = deployment
            .announce(&mut context, turn.priority_mut(), option.choice)
            .unwrap();
        assert_eq!(turn.priority().window(), Window::ReadyToResolve(id));
        assert_eq!(context.world.locate(source.entity).unwrap().zone, chain);
        let announced = turn
            .priority_mut()
            .begin_resolution(id)
            .unwrap()
            .payload
            .clone();
        assert_eq!(productions(&announced.paid.receipt), rune_choices);
        let entered = deployment
            .finish_entry(&mut context, turn.priority(), id, &announced)
            .unwrap();
        assert_eq!(entered.object.entity, source.entity);
        assert_eq!(entered.destination, base);
        assert_eq!(entered.orientation, READY);
        turn.priority_mut().finish_resolution(id).unwrap();
        assert_eq!(
            turn.priority_mut().finish_cleanup(id).unwrap(),
            Window::Main(B)
        );
        verified += 1;
    }
    assert_eq!(verified, 2);
}

#[test]
#[ignore = "requires the signed V136 archive in TCG_RIFTBOUND_DEPLOYMENT_PACK"]
fn v136_reaction_gear_enters_immediately_in_focus_and_above_lower_spell() {
    let bytes = archived();
    let pack = read_pack(&bytes).unwrap();
    let runes = ["mind-rune"; 9];
    // V136's directed Cloth Armor reproduction sees the Reaction Gear
    // before rune options in both Focus and lower-spell priority.
    for focus in [true, false] {
        let (mut world, zones, source) = directed(&pack, "cloth-armor", false, &runes);
        let a_hand = owned(zones, A, SeatZone::Hand);
        let gear = put(&mut world, pack.body, "seal-of-focus", A, a_hand);
        let mut entry = open(&pack, Xoshiro256PlusPlus::from_seed(1));
        entry.world = world;
        let mut turn = TurnFlow::<Item>::from_opening(pack.body, &entry).unwrap();
        let fields = zones.fields.map(|site| BattlefieldControl {
            site,
            controller: None,
        });
        let movement = Movement::from_archive(pack.body, zones).unwrap();
        let rules = RuneRules::read(&pack, zones).unwrap();
        let deployment = Deployments::from_pack(pack.body, zones).unwrap();
        let mut pools = ResourcePools::default();
        let board = Board([None, None], zones);
        let lower = if focus {
            turn.priority_mut()
                .open_showdown(zones.fields[1], A, false)
                .unwrap();
            assert_eq!(turn.priority().window(), Window::ShowdownFocus(A));
            None
        } else {
            let draw = put(&mut entry.world, pack.body, "progress-day", A, a_hand);
            let model = BoardModel::from_archive(pack.body).unwrap();
            let facts = BoardFacts::default();
            let history = turn.history().clone();
            let board = model.spells(BoardServices {
                history: &history,
                facts: &facts,
                resources: None,
            });
            let spells = Spells::from_pack(pack.body, zones).unwrap();
            let id = spells
                .cast(
                    &mut SpellContext {
                        world: &mut entry.world,
                        pools: &mut pools,
                        rune_rules: &rules,
                        board: &board,
                    },
                    turn.priority_mut(),
                    SpellChoice {
                        actor: A,
                        source: draw,
                        targets: &[],
                        chain_target: None,
                    },
                )
                .unwrap();
            assert_eq!(turn.priority().window(), Window::SpellPriority(A));
            Some(id)
        };
        let mut context = DeploymentContext {
            world: &mut entry.world,
            pools: &mut pools,
            runes: &rules,
            board: &board,
        };
        let PriorityBallotState::Choice(ballot) = (PriorityChoices {
            deployments: &deployment,
            movement: &movement,
            fields: &fields,
        })
        .build(&context, &turn, REQUEST, |_, _| RouteRule::default(), &[])
        .unwrap() else {
            panic!("expected the signed reaction window");
        };
        let actions = ballot.trusted_actions();
        let PriorityAction::Deploy(option) = actions[0] else {
            panic!("Reaction Gear is offered before runes");
        };
        assert_eq!(option.choice.source, source);
        assert_eq!(
            (option.energy, option.power, option.timing),
            (1, 0, Timing::Reaction)
        );
        assert!(!actions.iter().any(
            |action| matches!(action, PriorityAction::Deploy(offer) if offer.choice.source == gear)
        ));
        let id = deployment
            .announce(&mut context, turn.priority_mut(), option.choice)
            .unwrap();
        assert_eq!(turn.priority().window(), Window::ReadyToResolve(id));
        let Item::Deployment(announced) = turn
            .priority_mut()
            .begin_resolution(id)
            .unwrap()
            .payload
            .clone()
        else {
            panic!("the signed Reaction immediately resolves the Gear entry");
        };
        deployment
            .finish_entry(&mut context, turn.priority(), id, &announced)
            .unwrap();
        turn.priority_mut().finish_resolution(id).unwrap();
        let resumed = turn.priority_mut().finish_cleanup(id).unwrap();
        if let Some(lower) = lower {
            assert_eq!(resumed, Window::SpellPriority(A));
            assert_eq!(turn.priority().chain()[0].id, lower);
        } else {
            assert_eq!(resumed, Window::ShowdownFocus(B));
        }
    }
}
