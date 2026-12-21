use std::{
    io::{BufRead, BufReader},
    path::PathBuf,
};

use serde_json::Value;
use tcg_core::random::ScriptedRng;

use crate::resources::RuneDomain;

use super::*;

const NEXT: NonZeroU32 = NonZeroU32::new(10).unwrap();
const SECOND_TARGET: NonZeroU32 = NonZeroU32::new(11).unwrap();
const THIRD: NonZeroU32 = NonZeroU32::new(12).unwrap();
const NO_TARGETS: ChoiceSchema = ChoiceSchema::Set { min: 0, max: 0 };

fn tournament<'a>(
    pack: &tcg_pack::PackView<'_>,
    record: &Value,
    tape: &'a [u64],
) -> DuelEntry<ScriptedRng<'a>> {
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../tcg_database/games/riftbound/decks/tournament");
    let decks: Vec<DeckSpec> = record["decks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|key| {
            let path = directory.join(format!("{}.json", key.as_str().unwrap()));
            let fixture: Value = serde_json::from_reader(fs::File::open(path).unwrap()).unwrap();
            serde_json::from_value(fixture["deck"].clone()).unwrap()
        })
        .collect();
    let mut opening =
        Opening::new(pack, [&decks[0], &decks[1]], None, ScriptedRng::new(tape)).unwrap();
    for step in record["mulligans"].as_array().unwrap() {
        let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
            panic!("expected the signed mulligan");
        };
        let view = opening.observe(actor).unwrap();
        let options = view.candidates().unwrap();
        let answer: Vec<_> = step["answer"]
            .as_array()
            .unwrap()
            .iter()
            .map(|pick| options[pick.as_u64().unwrap() as usize].subject.unwrap())
            .collect();
        opening.submit_mulligan(actor, request_id, &answer).unwrap();
    }
    opening.finish_empty_beginning().unwrap();
    let entry = opening.into_first_main().unwrap();
    assert_eq!(entry.rng.cursor(), tape.len());
    entry
}

fn tape(record: &Value) -> Vec<u64> {
    record["random"]
        .as_array()
        .unwrap()
        .iter()
        .map(|draw| {
            let upper = u128::from(draw[0].as_u64().unwrap());
            let value = u128::from(draw[1].as_u64().unwrap());
            assert!(value < upper && upper > 1);
            (((2 * value + 1) << 63) / upper) as u64
        })
        .collect()
}

fn publish(world: &WorldState, observers: &mut [ObservationCache; 2], ballot: Ballot<'_>) {
    for observer in observers.iter_mut() {
        observer
            .rebuild(world, Some(ballot), |_, _, _, _| None)
            .unwrap();
    }
    let acting = usize::from(ballot.active.index());
    let visible = observers[acting].observe_view();
    assert_eq!(visible.choice_schema, Some(ballot.schema));
    assert_eq!(visible.candidates.unwrap().len(), ballot.actions.len());
    assert!(observers[acting ^ 1].observe_view().candidates.is_none());
}

#[test]
#[ignore = "requires the signed V136 spell archive and first-decision tournament oracle JSONL"]
fn v136_flash_and_bellows_match_tournament_declaration_windows() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let source = std::env::var_os("TCG_RIFTBOUND_OPENING_ORACLE").unwrap();
    let transcript = BufReader::new(fs::File::open(source).unwrap());
    let identity = SnapshotIdentity {
        pack_sha256: pack.header.content_sha256,
        ir_abi_version: pack.header.ir_abi_version,
        dialect_abi_version: pack.header.dialect_abi_version,
    };
    let mut verified = 0;
    for (index, row) in transcript.lines().enumerate().take(119) {
        let (card, actor, timing, base_energy, base_power) = match index + 1 {
            39 => ("riftbound:bellows-breath", B, Timing::Action, 1, 1),
            119 => ("riftbound:flash", A, Timing::Reaction, 2, 0),
            _ => continue,
        };
        let record: Value = serde_json::from_str(&row.unwrap()).unwrap();
        assert_eq!(record["seed"].as_u64(), Some((index + 1) as u64));
        let decision = &record["first_decision"];
        assert_eq!(decision["window"], "main");
        let legacy = decision["options"]
            .as_array()
            .unwrap()
            .iter()
            .find(|quote| quote["public"]["card_id"] == card)
            .unwrap();
        assert_eq!(legacy["public"]["energy"], base_energy);
        assert_eq!(legacy["public"]["power"], base_power);
        let id = u16::try_from(legacy["value"]["card"].as_u64().unwrap() - 1).unwrap();
        let tape = tape(&record);
        let mut entry = tournament(&pack, &record, &tape);
        assert_eq!(entry.first, actor);
        let index = usize::from(actor.index());
        let option_source = entry.world.bind_entity(tcg_core::EntityId(id)).unwrap();
        let hand = entry.zones.owned(actor, SeatZone::Hand).unwrap();
        let board = BoardModel::from_archive(pack.body).unwrap();
        let history = TurnHistory::from_pack(pack.body, 2).unwrap();
        let facts = BoardFacts::default();
        let board = board.spells(BoardServices {
            history: &history,
            facts: &facts,
            resources: None,
        });
        let rules = Spells::from_pack(pack.body, entry.zones).unwrap();
        let runes = RuneRules::read(&pack, entry.zones).unwrap();
        let mut pools = ResourcePools::default();
        let mut priority = Priority::<CastSpell>::new(actor).unwrap();
        let mut context = SpellContext {
            world: &mut entry.world,
            pools: &mut pools,
            rune_rules: &runes,
            board: &board,
        };
        let before = context.world.snapshot(identity).unwrap();
        let discovery = rules.discover(&context, &priority, actor).unwrap();
        let option = SpellOption {
            actor,
            source: option_source,
            origin: SpellOrigin::Hand,
            timing,
            energy: base_energy,
            power: base_power,
        };
        assert!(discovery.options.contains(&option));
        assert!(!discovery.gaps.iter().any(|gap| gap.source == option_source));
        let first = rules
            .begin_declaration(&context, &priority, option, DECLARATION)
            .unwrap();
        let targets = match first {
            SpellDeclaration::Target(targets) if timing == Timing::Reaction => targets,
            SpellDeclaration::Repeat(repeat) => {
                assert_eq!(
                    repeat.options_for(actor),
                    [
                        RepeatDecision::Pay {
                            energy: 1,
                            power: 1
                        },
                        RepeatDecision::Skip
                    ]
                );
                assert!(repeat.options_for(A).is_empty());
                assert_eq!(repeat.projection().actions[0].kind, SPELL_REPEAT_PAY_ACTION);
                assert_eq!(
                    repeat.projection().actions[1].kind,
                    SPELL_REPEAT_SKIP_ACTION
                );
                publish(context.world, &mut entry.observers, repeat.projection());
                let pay = SpellRepeatResponse {
                    request: DECLARATION,
                    option: 0,
                };
                let result = rules.declare_repeat(
                    &context,
                    &priority,
                    &repeat,
                    &entry.observers[index ^ 1],
                    pay,
                    NEXT,
                );
                assert!(matches!(result, Err(SpellError::WrongTargetSeat)));
                let SpellRepeatStep::Pay(first_targets) = rules
                    .declare_repeat(
                        &context,
                        &priority,
                        &repeat,
                        &entry.observers[index],
                        pay,
                        NEXT,
                    )
                    .unwrap()
                else {
                    panic!("the signed paid Repeat must have its own first target group");
                };
                assert_eq!(first_targets.projection().schema, NO_TARGETS);
                publish(
                    context.world,
                    &mut entry.observers,
                    first_targets.projection(),
                );
                let SpellRepeatProgress::Targets(second_targets) = rules
                    .declare_repeat_targets(
                        &context,
                        &priority,
                        &first_targets,
                        &entry.observers[index],
                        SpellTargetResponse {
                            request: NEXT,
                            options: &[],
                        },
                        SECOND_TARGET,
                    )
                    .unwrap()
                else {
                    panic!("V136 asks for a second group even when the first is empty");
                };
                assert_eq!(second_targets.projection().schema, NO_TARGETS);
                publish(
                    context.world,
                    &mut entry.observers,
                    second_targets.projection(),
                );
                let stale = rules.declare_repeat_targets(
                    &context,
                    &priority,
                    &second_targets,
                    &entry.observers[index],
                    SpellTargetResponse {
                        request: NEXT,
                        options: &[],
                    },
                    THIRD,
                );
                assert!(matches!(stale, Err(SpellError::StaleDeclaration)));
                let SpellRepeatProgress::Ready(repeated) = rules
                    .declare_repeat_targets(
                        &context,
                        &priority,
                        &second_targets,
                        &entry.observers[index],
                        SpellTargetResponse {
                            request: SECOND_TARGET,
                            options: &[],
                        },
                        THIRD,
                    )
                    .unwrap()
                else {
                    panic!("V136 finalizes a paid declaration after two target groups");
                };
                assert_eq!(repeated.groups(), &[Vec::<EntityRef>::new(), Vec::new()]);
                assert_eq!(repeated.power_domain(), Some(RuneDomain::Mind));
                assert_eq!(
                    repeated.fee(),
                    RepeatDecision::Pay {
                        energy: 1,
                        power: 1
                    }
                );
                let whole = rules
                    .quote_paid_repeat(&mut context, &priority, &repeated)
                    .unwrap();
                assert_eq!(whole.spent_amount(actor, runes.energy()), 2);
                assert_eq!(whole.spent_amount(actor, runes.power(RuneDomain::Mind)), 2);
                assert_eq!(*context.pools, ResourcePools::default());
                assert_eq!(context.world.snapshot(identity).unwrap(), before);

                publish(context.world, &mut entry.observers, repeat.projection());
                let SpellRepeatStep::Skip(skipped) = rules
                    .declare_repeat(
                        &context,
                        &priority,
                        &repeat,
                        &entry.observers[index],
                        SpellRepeatResponse {
                            request: DECLARATION,
                            option: 1,
                        },
                        NEXT,
                    )
                    .unwrap()
                else {
                    panic!("declining Repeat still requires its first target group");
                };
                skipped
            }
            _ => panic!("unexpected first spell declaration for {card}"),
        };
        publish(context.world, &mut entry.observers, targets.projection());
        assert_eq!(targets.projection().schema, NO_TARGETS);
        let outsider = SeatId::new(actor.index() ^ 1).unwrap();
        let no_targets = || SpellTargetResponse {
            request: targets.request(),
            options: &[],
        };
        let rejected = rules.declare_target(
            &context,
            &priority,
            &targets,
            &entry.observers[index ^ 1],
            outsider,
            no_targets(),
        );
        assert!(matches!(rejected, Err(SpellError::WrongTargetSeat)));
        let ready = rules
            .declare_target(
                &context,
                &priority,
                &targets,
                &entry.observers[index],
                actor,
                no_targets(),
            )
            .unwrap();
        assert_eq!(ready.choice().targets, &[Vec::<EntityRef>::new()]);
        assert_eq!(context.world.snapshot(identity).unwrap(), before);
        assert_eq!(*context.pools, ResourcePools::default());
        assert!(priority.chain().is_empty());
        assert_eq!(
            context.world.locate(option_source.entity).unwrap().zone,
            hand
        );
        let id = rules
            .cast(&mut context, &mut priority, ready.choice())
            .unwrap();
        let item = &priority.chain()[0].payload;
        assert_eq!(
            item.paid.receipt.spent_amount(actor, runes.energy()),
            base_energy
        );
        assert_eq!(
            item.paid
                .receipt
                .spent_amount(actor, runes.power(RuneDomain::Mind)),
            base_power
        );
        assert_eq!(priority.chain()[0].id, id);
        assert_eq!(priority.window(), Window::SpellPriority(actor));
        verified += 1;
    }
    assert_eq!(verified, 2);
}

#[test]
#[ignore = "requires the signed V136 archive at TCG_RIFTBOUND_SPELL_PACK"]
fn v136_paid_repeat_commits_once_and_revalidates_the_later_group() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let mut entry = match_entry(&pack);
    let zones = entry.zones;
    let a_hand = zones.owned(A, SeatZone::Hand).unwrap();
    let a_base = zones.owned(A, SeatZone::Base).unwrap();
    let source = place(pack.body, &mut entry.world, "bellows-breath", A, a_hand);
    let base_unit = place(pack.body, &mut entry.world, "apprentice-smith", A, a_base);
    let in_field = place(
        pack.body,
        &mut entry.world,
        "watchful-sentry",
        B,
        zones.fields[0],
    );
    let far_unit = place(
        pack.body,
        &mut entry.world,
        "watchful-sentry",
        A,
        zones.fields[1],
    );
    let board = BoardModel::from_archive(pack.body).unwrap();
    let history = TurnHistory::from_pack(pack.body, 2).unwrap();
    let facts = BoardFacts::default();
    let board = board.spells(BoardServices {
        history: &history,
        facts: &facts,
        resources: None,
    });
    let rules = Spells::from_pack(pack.body, zones).unwrap();
    let runes = RuneRules::read(&pack, zones).unwrap();
    let mut pools = ResourcePools::default();
    pools.set(A, runes.energy(), 1).unwrap();
    pools.set(A, runes.power(RuneDomain::Mind), 1).unwrap();
    let mut priority = Priority::<CastSpell>::new(A).unwrap();
    let mut context = SpellContext {
        world: &mut entry.world,
        pools: &mut pools,
        rune_rules: &runes,
        board: &board,
    };
    let option = rules
        .discover(&context, &priority, A)
        .unwrap()
        .options
        .into_iter()
        .find(|option| option.source == source)
        .unwrap();
    let SpellDeclaration::Repeat(repeat) = rules
        .begin_declaration(&context, &priority, option, DECLARATION)
        .unwrap()
    else {
        panic!("a base-payable Repeat still asks even when its surcharge is unavailable");
    };
    assert_eq!(repeat.options_for(A), [RepeatDecision::Skip]);

    context.pools.set(A, runes.energy(), 2).unwrap();
    context
        .pools
        .set(A, runes.power(RuneDomain::Mind), 2)
        .unwrap();
    let SpellDeclaration::Repeat(repeat) = rules
        .begin_declaration(&context, &priority, option, DECLARATION)
        .unwrap()
    else {
        panic!("a payable Repeat opens the fee ballot");
    };
    publish(context.world, &mut entry.observers, repeat.projection());
    let SpellRepeatStep::Pay(first) = rules
        .declare_repeat(
            &context,
            &priority,
            &repeat,
            &entry.observers[0],
            SpellRepeatResponse {
                request: DECLARATION,
                option: 0,
            },
            NEXT,
        )
        .unwrap()
    else {
        panic!("the paid branch starts its first declaration");
    };
    assert_eq!(
        first.projection().schema,
        ChoiceSchema::Set { min: 0, max: 3 }
    );
    let announced: Vec<_> = first
        .projection()
        .actions
        .iter()
        .map(|option| option.subject.unwrap())
        .collect();
    assert_eq!(announced, [base_unit, in_field, far_unit]);
    publish(context.world, &mut entry.observers, first.projection());
    let across_fields = rules.declare_repeat_targets(
        &context,
        &priority,
        &first,
        &entry.observers[0],
        SpellTargetResponse {
            request: NEXT,
            options: &[0, 1],
        },
        SECOND_TARGET,
    );
    assert!(matches!(across_fields, Err(SpellError::WrongTargetShape)));
    let SpellRepeatProgress::Targets(second) = rules
        .declare_repeat_targets(
            &context,
            &priority,
            &first,
            &entry.observers[0],
            SpellTargetResponse {
                request: NEXT,
                options: &[1],
            },
            SECOND_TARGET,
        )
        .unwrap()
    else {
        panic!("a valid paid group continues to the second independent group");
    };
    publish(context.world, &mut entry.observers, second.projection());
    let SpellRepeatProgress::Ready(both) = rules
        .declare_repeat_targets(
            &context,
            &priority,
            &second,
            &entry.observers[0],
            SpellTargetResponse {
                request: SECOND_TARGET,
                options: &[2],
            },
            THIRD,
        )
        .unwrap()
    else {
        panic!("the two chosen executions satisfy the signed group constraints");
    };
    assert_eq!(both.groups(), &[vec![in_field], vec![far_unit]]);
    assert_eq!(context.pools.amount(A, runes.energy()), Some(2));
    assert_eq!(
        context.pools.amount(A, runes.power(RuneDomain::Mind)),
        Some(2)
    );
    assert_eq!(context.world.locate(source.entity).unwrap().zone, a_hand);

    let id = rules
        .cast_repeated(&mut context, &mut priority, &both)
        .unwrap();
    assert_eq!(priority.chain().len(), 1);
    let item = priority.chain()[0].payload.clone();
    assert_eq!(item.execution_count(), 2);
    assert_eq!(item.paid.targets[0].objects, [in_field]);
    assert_eq!(item.paid.targets[1].objects, [far_unit]);
    assert_eq!(item.paid.receipt.spent_amount(A, runes.energy()), 2);
    assert_eq!(
        item.paid
            .receipt
            .spent_amount(A, runes.power(RuneDomain::Mind)),
        2
    );
    let spec = read_play_spec(pack.body, item.definition).unwrap().unwrap();
    assert_eq!(
        item.paid
            .receipt
            .component_count(spec.repeat_costs[0].id.index),
        1
    );
    assert_eq!(priority.window(), Window::SpellPriority(A));
    assert!(
        rules
            .cast_repeated(&mut context, &mut priority, &both)
            .is_err()
    );
    assert_eq!(priority.chain().len(), 1);
    assert_eq!(*context.pools, ResourcePools::default());
    let chain = zones.owned(A, SeatZone::Chain).unwrap();
    assert_eq!(context.world.members(chain).unwrap(), &[source.entity]);

    let premature = rules.start_execution(
        &context,
        &priority,
        id,
        &item,
        1,
        FizzlePolicy::KeepIndependentEffects,
    );
    assert!(matches!(
        premature,
        Err(SpellError::Priority(PriorityError::WrongWindow(_)))
    ));
    assert_eq!(priority.pass(A).unwrap(), Window::SpellPriority(B));
    assert_eq!(priority.pass(B).unwrap(), Window::ReadyToResolve(id));
    priority.begin_resolution(id).unwrap();
    let mut first = rules
        .start_resolution(
            &context,
            &priority,
            id,
            &item,
            FizzlePolicy::KeepIndependentEffects,
        )
        .unwrap()
        .unwrap();
    let mut damage = DamageLog::default();
    assert!(matches!(
        first.advance(&mut damage, 32).unwrap(),
        Progress::Complete(_)
    ));
    assert_eq!(damage.0, [(in_field, 1)]);
    let mut unchanged = context.world.clone();
    let mut unchanged_pools = context.pools.clone();
    let live = SpellContext {
        world: &mut unchanged,
        pools: &mut unchanged_pools,
        rune_rules: &runes,
        board: &board,
    };
    let mut second_on_live_board = rules
        .start_execution(
            &live,
            &priority,
            id,
            &item,
            1,
            FizzlePolicy::KeepIndependentEffects,
        )
        .unwrap()
        .unwrap();
    let mut live_damage = DamageLog::default();
    assert!(matches!(
        second_on_live_board.advance(&mut live_damage, 32).unwrap(),
        Progress::Complete(_)
    ));
    assert_eq!(live_damage.0, [(far_unit, 1)]);

    let trash = zones.owned(A, SeatZone::Trash).unwrap();
    context
        .world
        .move_entity(
            far_unit.entity,
            Location {
                zone: trash,
                slot: 0,
            },
            IncarnationChange::Advance,
        )
        .unwrap();
    let mut second = rules
        .start_execution(
            &context,
            &priority,
            id,
            &item,
            1,
            FizzlePolicy::LoseItemIfAllTargetsFail,
        )
        .unwrap()
        .unwrap();
    assert!(matches!(
        second.advance(&mut damage, 32).unwrap(),
        Progress::Complete(_)
    ));
    assert_eq!(damage.0, [(in_field, 1)]);
    assert_eq!(priority.window(), Window::Resolving(id));
    rules
        .discard_resolved(context.world, &item)
        .unwrap()
        .unwrap();
    priority.finish_resolution(id).unwrap();
    assert_eq!(priority.finish_cleanup(id).unwrap(), Window::Main(A));
}

#[derive(Default)]
struct DamageLog(Vec<(EntityRef, i32)>);

impl ExprHost for DamageLog {
    fn entities(&self) -> Vec<EntityRef> {
        Vec::new()
    }
}

impl VmHost for DamageLog {
    fn emit(&mut self, _: Origin, intent: VmIntent) -> Result<HostStep<VmOutcome>, VmError> {
        let VmIntent::DealAllocatedDamage { allocation, .. } = intent else {
            panic!("expected the archived Bellows Breath damage, got {intent:?}");
        };
        let actual_count = i32::try_from(allocation.len()).unwrap();
        self.0.extend(allocation);
        Ok(HostStep::Complete(VmOutcome {
            status: OutcomeStatus::Applied,
            actual_count,
            excess: 0,
            destination: None,
            lki: None,
        }))
    }
}
