use crate::resources::RuneDomain;

use super::*;

const PAYMENT: NonZeroU32 = NonZeroU32::new(20).unwrap();
const CONTINUE: NonZeroU32 = NonZeroU32::new(21).unwrap();
const NEXT_STAGE: NonZeroU32 = NonZeroU32::new(22).unwrap();
const TARGETS: NonZeroU32 = NonZeroU32::new(23).unwrap();

pub(super) fn put_legend(
    entry: &mut DuelEntry<Xoshiro256PlusPlus>,
    pack: &ArchivedGamePack,
    actor: SeatId,
    legend: &str,
) -> EntityRef {
    let zone = entry.zones.owned(actor, SeatZone::Legend).unwrap();
    let trash = entry.zones.owned(actor, SeatZone::Trash).unwrap();
    for old in entry.world.members(zone).unwrap().to_vec() {
        let slot = entry.world.members(trash).unwrap().len() as u16;
        entry
            .world
            .move_entity(
                old,
                Location { zone: trash, slot },
                IncarnationChange::Advance,
            )
            .unwrap();
    }
    place(pack, &mut entry.world, legend, actor, zone)
}

fn project(world: &WorldState, caches: &mut [ObservationCache; 2], ballot: Ballot<'_>) {
    for cache in caches.iter_mut() {
        cache
            .rebuild(world, Some(ballot), |_, _, _, _| None)
            .unwrap();
    }
    let actor = usize::from(ballot.active.index());
    assert_eq!(
        caches[actor].observe_view().choice_schema,
        Some(ballot.schema)
    );
    assert!(caches[actor ^ 1].observe_view().candidates.is_none());
}

#[test]
#[ignore = "requires a V136 pack with signed scoped legends, such as the 502 candidate"]
fn v136_scoped_daughter_and_fire_default_spell_payment() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    for (legend, rune) in [
        ("daughter-of-the-void", "chaos-rune"),
        ("daughter-of-the-void", "mind-rune"),
        ("fire-below-the-mountain", "chaos-rune"),
    ] {
        let mut entry = match_entry(&pack);
        let legend_source = put_legend(&mut entry, pack.body, A, legend);
        let a_hand = entry.zones.owned(A, SeatZone::Hand).unwrap();
        let a_runes = entry.zones.owned(A, SeatZone::Runes).unwrap();
        let bellows = place(pack.body, &mut entry.world, "bellows-breath", A, a_hand);
        place(pack.body, &mut entry.world, rune, A, a_runes);
        let board = BoardModel::from_archive(pack.body).unwrap();
        let history = TurnHistory::from_pack(pack.body, 2).unwrap();
        let facts = BoardFacts::default();
        let board = board.spells(BoardServices {
            history: &history,
            facts: &facts,
            resources: None,
        });
        let spells = Spells::from_pack(pack.body, entry.zones).unwrap();
        let runes = RuneRules::read(&pack, entry.zones).unwrap();
        let mut priority = Priority::<CastSpell>::new(A).unwrap();
        let spell_power = spells.legends.resource_id(SpendingScope::Spell).unwrap();
        let gear_power = spells.legends.resource_id(SpendingScope::Gear).unwrap();
        let mut pools = ResourcePools::default();
        pools.set(B, spell_power, 1).unwrap();
        let mut context = SpellContext {
            world: &mut entry.world,
            pools: &mut pools,
            rune_rules: &runes,
            board: &board,
        };
        let initial = spells.discover(&context, &priority, A).unwrap();
        let offered = initial
            .options
            .into_iter()
            .find(|option| option.source == bellows);
        if legend == "fire-below-the-mountain" {
            assert!(offered.is_none());
            context.pools.set(A, gear_power, 1).unwrap();
            assert!(
                !spells
                    .discover(&context, &priority, A)
                    .unwrap()
                    .options
                    .iter()
                    .any(|option| option.source == bellows)
            );
            assert_eq!(context.pools.amount(A, gear_power), Some(1));
            continue;
        }
        let option = offered.expect("V136 quotes Bellows with only scoped Power plus a Chaos Rune");
        assert_eq!(
            (option.energy, option.power, option.timing),
            (1, 1, Timing::Action)
        );
        let SpellDeclaration::Resources(payment) = spells
            .begin_declaration(&context, &priority, option, PAYMENT)
            .unwrap()
        else {
            panic!("V136 opens resource_payment before Repeat");
        };
        let action = match payment.options_for(A) {
            [SpellResourceOption::Activate(action)] if rune == "chaos-rune" => *action,
            [
                SpellResourceOption::Activate(action),
                SpellResourceOption::Continue,
            ] if rune == "mind-rune" => *action,
            _ => panic!("legacy Continue is offered only when the ordinary pool can continue"),
        };
        assert_eq!(
            (action.source, action.scope),
            (legend_source, SpendingScope::Spell)
        );
        project(context.world, &mut entry.observers, payment.projection());
        let request = |option| SpellResourceResponse {
            request: PAYMENT,
            option,
        };
        let wrong_seat = spells.submit_spell_resource_choice(
            &context,
            &priority,
            &payment,
            &entry.observers[1],
            request(0),
            CONTINUE,
        );
        assert!(matches!(wrong_seat, Err(SpellError::WrongTargetSeat)));
        let repeat = if rune == "chaos-rune" {
            assert!(matches!(
                spells.submit_spell_resource_choice(
                    &context,
                    &priority,
                    &payment,
                    &entry.observers[0],
                    request(1),
                    CONTINUE
                ),
                Err(SpellError::WrongTargetShape)
            ));
            let SpellResourceSelection::Activate(selected) = spells
                .submit_spell_resource_choice(
                    &context,
                    &priority,
                    &payment,
                    &entry.observers[0],
                    request(0),
                    CONTINUE,
                )
                .unwrap()
            else {
                panic!("only a real scoped Add can continue the signed quote");
            };
            let credit = spells
                .commit_spell_resource(&mut context, &mut priority, &payment, selected)
                .unwrap();
            assert_eq!(credit.resource, spell_power);
            assert_eq!(context.pools.amount(A, spell_power), Some(1));
            assert_eq!(priority.window(), Window::Main(A));
            assert!(priority.chain().is_empty());
            let next = spells
                .refresh_spell_resources(&context, &priority, &payment, CONTINUE)
                .unwrap();
            assert_eq!(next.options_for(A), [SpellResourceOption::Continue]);
            project(context.world, &mut entry.observers, next.projection());
            let continuation = SpellResourceResponse {
                request: CONTINUE,
                option: 0,
            };
            spells
                .submit_spell_resource_choice(
                    &context,
                    &priority,
                    &next,
                    &entry.observers[0],
                    continuation,
                    NEXT_STAGE,
                )
                .unwrap()
        } else {
            spells
                .submit_spell_resource_choice(
                    &context,
                    &priority,
                    &payment,
                    &entry.observers[0],
                    request(1),
                    NEXT_STAGE,
                )
                .unwrap()
        };
        let SpellResourceSelection::Continue(declaration) = repeat else {
            panic!("the signed Repeat fee follows Resource Payment");
        };
        let SpellDeclaration::Repeat(repeat) = *declaration else {
            panic!("the signed Repeat fee follows Resource Payment");
        };
        assert_eq!(repeat.options_for(A), [RepeatDecision::Skip]);
        project(context.world, &mut entry.observers, repeat.projection());
        let SpellRepeatStep::Skip(targets) = spells
            .declare_repeat(
                &context,
                &priority,
                &repeat,
                &entry.observers[0],
                SpellRepeatResponse {
                    request: NEXT_STAGE,
                    option: 0,
                },
                TARGETS,
            )
            .unwrap()
        else {
            panic!("declining Repeat opens the signed set");
        };
        project(context.world, &mut entry.observers, targets.projection());
        let ready = spells
            .declare_target(
                &context,
                &priority,
                &targets,
                &entry.observers[0],
                A,
                SpellTargetResponse {
                    request: TARGETS,
                    options: &[],
                },
            )
            .unwrap();
        context.pools.set(A, gear_power, 1).unwrap();
        let cast = spells
            .cast(&mut context, &mut priority, ready.choice())
            .unwrap();
        assert_eq!(priority.window(), Window::SpellPriority(A));
        let item = &priority.chain()[0];
        assert_eq!(item.id, cast);
        assert_eq!(
            item.payload.paid.receipt.spent_amount(A, spell_power),
            u32::from(rune == "chaos-rune")
        );
        assert_eq!(
            item.payload
                .paid
                .receipt
                .spent_amount(A, runes.power(RuneDomain::Mind)),
            u32::from(rune == "mind-rune")
        );
        assert_eq!(context.pools.amount(A, spell_power), Some(0));
        assert_eq!(context.pools.amount(B, spell_power), Some(1));
        assert_eq!(context.pools.amount(A, gear_power), Some(1));
    }
}

#[test]
#[ignore = "requires a V136 pack with signed scoped legends, such as the 502 candidate"]
fn v136_scoped_scorn_funds_only_the_showdown_spell() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let mut entry = match_entry(&pack);
    let scorn = put_legend(&mut entry, pack.body, A, "scorn-of-the-moon");
    let a_hand = entry.zones.owned(A, SeatZone::Hand).unwrap();
    let a_runes = entry.zones.owned(A, SeatZone::Runes).unwrap();
    let incinerate = place(pack.body, &mut entry.world, "incinerate", A, a_hand);
    let defender = place(
        pack.body,
        &mut entry.world,
        "harnessed-dragon",
        B,
        entry.zones.fields[0],
    );
    place(pack.body, &mut entry.world, "mind-rune", A, a_runes);
    let board = BoardModel::from_archive(pack.body).unwrap();
    let history = TurnHistory::from_pack(pack.body, 2).unwrap();
    let facts = BoardFacts::default();
    let board = board.spells(BoardServices {
        history: &history,
        facts: &facts,
        resources: None,
    });
    let spells = Spells::from_pack(pack.body, entry.zones).unwrap();
    let runes = RuneRules::read(&pack, entry.zones).unwrap();
    let scoped = spells.legends.resource_id(SpendingScope::Showdown).unwrap();
    let mut priority = Priority::<CastSpell>::new(A).unwrap();
    let mut pools = ResourcePools::default();
    let mut context = SpellContext {
        world: &mut entry.world,
        pools: &mut pools,
        rune_rules: &runes,
        board: &board,
    };
    assert!(
        !spells
            .discover(&context, &priority, A)
            .unwrap()
            .options
            .iter()
            .any(|option| option.source == incinerate)
    );
    context.pools.set(A, scoped, 1).unwrap();
    assert!(
        !spells
            .discover(&context, &priority, A)
            .unwrap()
            .options
            .iter()
            .any(|option| option.source == incinerate)
    );
    context.pools.set(A, scoped, 0).unwrap();

    priority
        .open_showdown(entry.zones.fields[0], A, false)
        .unwrap();
    let focused = spells
        .discover(&context, &priority, A)
        .unwrap()
        .options
        .into_iter()
        .find(|option| option.source == incinerate)
        .unwrap();
    assert_eq!((focused.energy, focused.power), (2, 0));
    let SpellDeclaration::Resources(payment) = spells
        .begin_declaration(&context, &priority, focused, PAYMENT)
        .unwrap()
    else {
        panic!("the actual Focus spell must obtain scoped Energy before targets");
    };
    project(context.world, &mut entry.observers, payment.projection());
    let response = SpellResourceResponse {
        request: PAYMENT,
        option: 0,
    };
    let SpellResourceSelection::Activate(action) = spells
        .submit_spell_resource_choice(
            &context,
            &priority,
            &payment,
            &entry.observers[0],
            response,
            CONTINUE,
        )
        .unwrap()
    else {
        panic!("the insufficient ordinary Energy leaves only the scoped action");
    };
    assert_eq!(
        (action.source, action.scope),
        (scorn, SpendingScope::Showdown)
    );
    let added = spells
        .commit_spell_resource(&mut context, &mut priority, &payment, action)
        .unwrap();
    assert_eq!(added.resource, scoped);
    assert_eq!(priority.window(), Window::ShowdownFocus(A));
    let refreshed = spells
        .refresh_spell_resources(&context, &priority, &payment, CONTINUE)
        .unwrap();
    assert_eq!(refreshed.options_for(A), [SpellResourceOption::Continue]);
    project(context.world, &mut entry.observers, refreshed.projection());
    let SpellResourceSelection::Continue(declaration) = spells
        .submit_spell_resource_choice(
            &context,
            &priority,
            &refreshed,
            &entry.observers[0],
            SpellResourceResponse {
                request: CONTINUE,
                option: 0,
            },
            TARGETS,
        )
        .unwrap()
    else {
        panic!("V136 declares the direct target after the scoped Add");
    };
    let SpellDeclaration::Target(target) = *declaration else {
        panic!("V136 declares the direct target after the scoped Add");
    };
    assert_eq!(
        target.projection().schema,
        ChoiceSchema::Set { min: 1, max: 1 }
    );
    project(context.world, &mut entry.observers, target.projection());
    let ready = spells
        .declare_target(
            &context,
            &priority,
            &target,
            &entry.observers[0],
            A,
            SpellTargetResponse {
                request: TARGETS,
                options: &[0],
            },
        )
        .unwrap();
    assert_eq!(ready.choice().targets, &[vec![defender]]);
    spells
        .cast(&mut context, &mut priority, ready.choice())
        .unwrap();
    assert_eq!(priority.window(), Window::SpellPriority(A));
    let paid = &priority.chain()[0].payload.paid.receipt;
    assert_eq!(paid.spent_amount(A, scoped), 1);
    assert_eq!(paid.spent_amount(A, runes.energy()), 1);
    assert_eq!(context.pools.amount(A, scoped), Some(0));
}

#[test]
#[ignore = "requires a V136 pack with signed scoped legends, such as the 502 candidate"]
fn v136_scoped_spell_add_preserves_the_existing_pass() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let mut entry = match_entry(&pack);
    let daughter = put_legend(&mut entry, pack.body, B, "daughter-of-the-void");
    let progress = place(
        pack.body,
        &mut entry.world,
        "progress-day",
        A,
        entry.zones.owned(A, SeatZone::Hand).unwrap(),
    );
    let flash = place(
        pack.body,
        &mut entry.world,
        "flash",
        B,
        entry.zones.owned(B, SeatZone::Hand).unwrap(),
    );
    let board = BoardModel::from_archive(pack.body).unwrap();
    let history = TurnHistory::from_pack(pack.body, 2).unwrap();
    let facts = BoardFacts::default();
    let board = board.spells(BoardServices {
        history: &history,
        facts: &facts,
        resources: None,
    });
    let spells = Spells::from_pack(pack.body, entry.zones).unwrap();
    let runes = RuneRules::read(&pack, entry.zones).unwrap();
    let mut priority = Priority::<CastSpell>::new(A).unwrap();
    let mut pools = ResourcePools::default();
    pools.set(A, runes.energy(), 6).unwrap();
    pools.set(A, runes.power(RuneDomain::Mind), 1).unwrap();
    pools.set(B, runes.energy(), 2).unwrap();
    let mut context = SpellContext {
        world: &mut entry.world,
        pools: &mut pools,
        rune_rules: &runes,
        board: &board,
    };
    let lower = spells
        .cast(
            &mut context,
            &mut priority,
            SpellChoice {
                actor: A,
                source: progress,
                targets: &[],
                chain_target: None,
            },
        )
        .unwrap();
    assert_eq!(priority.pass(A).unwrap(), Window::SpellPriority(B));
    let option = spells
        .discover(&context, &priority, B)
        .unwrap()
        .options
        .into_iter()
        .find(|option| option.source == flash)
        .unwrap();
    let SpellDeclaration::Resources(payment) = spells
        .begin_declaration(&context, &priority, option, PAYMENT)
        .unwrap()
    else {
        panic!("the eligible scoped source is available before Flash's target group");
    };
    project(context.world, &mut entry.observers, payment.projection());
    let SpellResourceSelection::Activate(action) = spells
        .submit_spell_resource_choice(
            &context,
            &priority,
            &payment,
            &entry.observers[1],
            SpellResourceResponse {
                request: PAYMENT,
                option: 0,
            },
            CONTINUE,
        )
        .unwrap()
    else {
        panic!("only the owning actor can activate the signed Legend");
    };
    assert_eq!(action.source, daughter);
    spells
        .commit_spell_resource(&mut context, &mut priority, &payment, action)
        .unwrap();
    assert_eq!(priority.consecutive_passes(), 1);
    assert_eq!(priority.window(), Window::SpellPriority(B));
    assert_eq!(priority.chain().len(), 1);
    assert_eq!(priority.chain()[0].id, lower);
    let spell_power = spells.legends.resource_id(SpendingScope::Spell).unwrap();
    assert_eq!(context.pools.amount(B, spell_power), Some(1));
    let refreshed = spells
        .refresh_spell_resources(&context, &priority, &payment, CONTINUE)
        .unwrap();
    project(context.world, &mut entry.observers, refreshed.projection());
    let SpellResourceSelection::Continue(declaration) = spells
        .submit_spell_resource_choice(
            &context,
            &priority,
            &refreshed,
            &entry.observers[1],
            SpellResourceResponse {
                request: CONTINUE,
                option: 0,
            },
            TARGETS,
        )
        .unwrap()
    else {
        panic!("Flash still declares a target set before being announced");
    };
    let SpellDeclaration::Target(targets) = *declaration else {
        panic!("Flash still declares a target set before being announced");
    };
    project(context.world, &mut entry.observers, targets.projection());
    let ready = spells
        .declare_target(
            &context,
            &priority,
            &targets,
            &entry.observers[1],
            B,
            SpellTargetResponse {
                request: TARGETS,
                options: &[],
            },
        )
        .unwrap();
    let response = spells
        .cast(&mut context, &mut priority, ready.choice())
        .unwrap();
    assert_eq!(priority.consecutive_passes(), 0);
    assert_eq!(priority.chain().len(), 2);
    assert_eq!(priority.chain()[1].id, response);
    assert_eq!(context.pools.amount(B, spell_power), Some(1));
}
