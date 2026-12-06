use tcg_ir::{
    static_spec::unconditional_action_restriction,
    vm::{Duration, VmModifier},
};

use super::{
    ordered::{choose_strike, publish_strike, visible_targets},
    *,
};
use crate::resources::RuneDomain;

#[test]
#[ignore = "requires the actual V136 candidate at TCG_RIFTBOUND_SPELL_PACK"]
fn v136_one_two_punch_declares_friendly_then_enemy_and_revalidates_each() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    for retreat_seat in [None, Some(A), Some(B)] {
        let mut entry = match_entry(&pack);
        let zones = entry.zones;
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let rune_zone = zones.owned(A, SeatZone::Runes).unwrap();
        let source = place(pack.body, &mut entry.world, "one-two-punch", A, hand);
        // Match the V136 directed fixture's inverted ownership.
        let friendly = place(
            pack.body,
            &mut entry.world,
            "simian-ancestor",
            B,
            zones.owned(A, SeatZone::Base).unwrap(),
        );
        entry.world.set_controller(friendly.entity, A).unwrap();
        entry
            .world
            .set_orientation(friendly.entity, crate::turn::EXHAUSTED)
            .unwrap();
        let enemy = place(
            pack.body,
            &mut entry.world,
            "navori-scout",
            A,
            zones.fields[0],
        );
        entry.world.set_controller(enemy.entity, B).unwrap();
        let runes = RuneRules::read(&pack, zones).unwrap();
        let spells = Spells::from_pack(pack.body, zones).unwrap();
        let mut pools = ResourcePools::default();
        let mut priority = Priority::<CastSpell>::new(A).unwrap();
        let model = BoardModel::from_archive(pack.body).unwrap();
        let history = TurnHistory::from_pack(pack.body, 2).unwrap();
        let facts = BoardFacts::default();
        let board = model.spells(BoardServices {
            history: &history,
            facts: &facts,
            resources: None,
        });
        let mut context = SpellContext {
            world: &mut entry.world,
            pools: &mut pools,
            rune_rules: &runes,
            board: &board,
        };
        context.pools.set(A, runes.energy(), 3).unwrap();
        assert!(
            spells
                .discover(&context, &priority, A)
                .unwrap()
                .options
                .iter()
                .all(|option| option.source != source)
        );
        context.pools.set(A, runes.energy(), 0).unwrap();
        for _ in 0..3 {
            place(pack.body, context.world, "order-rune", A, rune_zone);
        }
        let choice = spells
            .discover(&context, &priority, A)
            .unwrap()
            .options
            .into_iter()
            .find(|option| option.source == source)
            .unwrap();
        assert_eq!(
            (choice.timing, choice.energy, choice.power),
            (Timing::Action, 3, 0)
        );
        let SpellDeclaration::Ordered(first) = spells
            .begin_declaration(&context, &priority, choice, DECLARATION)
            .unwrap()
        else {
            panic!("expected the first declared role");
        };
        assert_eq!(first.role(), "first");
        let first_view = publish_strike(context.world, &first, A);
        assert_eq!(visible_targets(&first_view, context.world), [(friendly, 0)]);
        assert!(
            publish_strike(context.world, &first, B)
                .observe_view()
                .candidates
                .is_none()
        );
        let raw = [vec![friendly], vec![enemy]];
        assert!(matches!(
            spells.cast(
                &mut context,
                &mut priority,
                SpellChoice {
                    actor: A,
                    source,
                    targets: &raw,
                    chain_target: None
                }
            ),
            Err(SpellError::NeedsRule(SpellGapReason::Declaration))
        ));
        let OrderedStrikeProgress::Targets(second) =
            choose_strike(&spells, &context, &priority, &first, friendly, 0)
        else {
            panic!("expected the opposing role ballot after the friendly choice");
        };
        assert_eq!(second.role(), "second");
        let second_view = publish_strike(context.world, &second, A);
        assert_eq!(visible_targets(&second_view, context.world), [(enemy, 1)]);
        assert!(priority.chain().is_empty());
        assert_eq!(context.world.locate(source.entity).unwrap().zone, hand);
        assert_eq!(context.world.members(rune_zone).unwrap().len(), 3);
        assert_eq!(*context.pools, ResourcePools::default());
        let OrderedStrikeProgress::Ready(prepared) =
            choose_strike(&spells, &context, &priority, &second, enemy, 1)
        else {
            panic!("expected to complete declaration with the opposing choice");
        };
        let quote = spells
            .quote_ordered_strikes(&mut context, &priority, &prepared)
            .unwrap();
        assert_eq!(quote.spent_amount(A, runes.energy()), 3);
        assert_eq!(quote.component_count(ORDERED_DEFLECT_COMPONENT), 1);
        assert_eq!(quote.spent_amount(A, runes.power(RuneDomain::Order)), 1);
        let id = spells
            .cast_ordered_strikes(&mut context, &mut priority, &prepared)
            .unwrap();
        assert_eq!(priority.window(), Window::SpellPriority(A));
        assert_eq!(priority.chain().len(), 1);
        let item = priority.chain()[0].payload.clone();
        assert_eq!(item.execution_count(), 1);
        assert_eq!(item.paid.receipt, quote);
        assert_eq!(item.paid.targets[0].objects, [friendly]);
        assert_eq!(item.paid.targets[1].objects, [enemy]);
        assert_eq!(context.world.members(rune_zone).unwrap().len(), 2);
        if let Some(seat) = retreat_seat {
            let target = if seat == A { friendly } else { enemy };
            let zone = zones
                .owned(if seat == A { B } else { A }, SeatZone::Hand)
                .unwrap();
            let slot = context.world.members(zone).unwrap().len() as u16;
            context
                .world
                .move_entity(
                    target.entity,
                    Location { zone, slot },
                    IncarnationChange::Advance,
                )
                .unwrap();
        }
        priority.pass(A).unwrap();
        priority.pass(B).unwrap();
        priority.begin_resolution(id).unwrap();
        let mut vm = spells
            .start_resolution(
                &context,
                &priority,
                id,
                &item,
                FizzlePolicy::LoseItemIfAllTargetsFail,
            )
            .unwrap()
            .unwrap();
        let mut log = EffectLog::default();
        assert!(matches!(
            vm.advance(&mut log, 128).unwrap(),
            Progress::Complete(_)
        ));
        let origin = Origin {
            actor: A,
            source: item.paid.source,
            chain_item: Some(id.get()),
        };
        let mut effects = log.0.into_iter();
        if retreat_seat != Some(A) {
            assert_eq!(
                effects.next(),
                Some((
                    origin,
                    VmIntent::AddCounters {
                        targets: vec![friendly],
                        counter: pack_symbol(pack.body, "counter", "buff").unwrap(),
                        amount: 1,
                    },
                ))
            );
        }
        if retreat_seat != Some(B) {
            let Some((
                stun_origin,
                VmIntent::AddGroupModifier {
                    targets,
                    layer,
                    modifier: VmModifier::Restriction(restriction),
                    duration: Duration::UntilEndOfTurn,
                },
            )) = effects.next()
            else {
                panic!("expected the enemy combat damage restriction");
            };
            assert_eq!(stun_origin, origin);
            assert_eq!(targets, [enemy]);
            assert_eq!(
                layer,
                pack_symbol(pack.body, "layer", "restrictions").unwrap()
            );
            assert_eq!(
                unconditional_action_restriction(pack.body, restriction)
                    .unwrap()
                    .unwrap()
                    .name,
                "assign_combat_damage"
            );
        }
        assert!(effects.next().is_none());
    }
}

#[derive(Default)]
struct EffectLog(Vec<(Origin, VmIntent)>);

impl ExprHost for EffectLog {
    fn entities(&self) -> Vec<EntityRef> {
        Vec::new()
    }
}

impl VmHost for EffectLog {
    fn emit(&mut self, origin: Origin, intent: VmIntent) -> Result<HostStep<VmOutcome>, VmError> {
        self.0.push((origin, intent));
        Ok(HostStep::Complete(VmOutcome {
            status: OutcomeStatus::Applied,
            actual_count: 1,
            excess: 0,
            destination: None,
            lki: None,
        }))
    }
}
