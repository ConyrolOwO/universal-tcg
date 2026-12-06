use crate::resources::RuneDomain;
use tcg_core::play::PaymentFact;

use super::*;

const IMPLICIT_DAMAGE_SOURCE_502: [u8; 32] = [
    0x2f, 0x4c, 0x1f, 0x63, 0x2e, 0xdc, 0xa7, 0x6d, 0x87, 0x9c, 0xae, 0x25, 0x8e, 0x23, 0xa3, 0xae,
    0xbb, 0x0f, 0x1e, 0x42, 0xc5, 0xd4, 0xf0, 0x43, 0xb6, 0xf7, 0x8c, 0xd7, 0x7c, 0x6b, 0x11, 0x57,
];

fn first_strike(
    spells: &Spells<'_>,
    context: &SpellContext<'_, impl SpellState>,
    priority: &Priority<CastSpell>,
    source: EntityRef,
) -> OrderedStrikeBallot {
    let action = spells
        .discover(context, priority, A)
        .unwrap()
        .options
        .into_iter()
        .find(|option| option.source == source)
        .unwrap();
    let declaration = spells
        .begin_declaration(context, priority, action, DECLARATION)
        .unwrap();
    let SpellDeclaration::Ordered(ballot) = declaration else {
        panic!("expected one ordered role");
    };
    assert_eq!(ballot.role(), "strike_1");
    ballot
}

pub(super) fn publish_strike(
    world: &WorldState,
    ballot: &OrderedStrikeBallot,
    seat: SeatId,
) -> ObservationCache {
    let mut observer = ObservationCache::new(seat);
    observer
        .rebuild(world, Some(ballot.projection()), |_, _, _, _| None)
        .unwrap();
    observer
}

pub(super) fn visible_targets(
    observer: &ObservationCache,
    world: &WorldState,
) -> Vec<(EntityRef, u16)> {
    observer
        .observe_view()
        .candidates
        .unwrap()
        .iter()
        .map(|choice| {
            (
                observer
                    .resolve_handle(world, choice.subject.unwrap())
                    .unwrap(),
                choice.cost_ref,
            )
        })
        .collect()
}

pub(super) fn choose_strike(
    spells: &Spells<'_>,
    context: &SpellContext<'_, impl SpellState>,
    priority: &Priority<CastSpell>,
    ballot: &OrderedStrikeBallot,
    target: EntityRef,
    fee: u16,
) -> OrderedStrikeProgress {
    let observer = publish_strike(context.world, ballot, A);
    assert_eq!(
        observer.observe_view().choice_schema,
        Some(ChoiceSchema::Option)
    );
    let choices = visible_targets(&observer, context.world);
    let index = choices
        .iter()
        .position(|choice| *choice == (target, fee))
        .unwrap();
    assert_eq!(ballot.options_for(A)[index].deflect, fee);
    assert!(ballot.options_for(B).is_empty());
    spells
        .declare_ordered_strike(
            context,
            priority,
            ballot,
            &observer,
            OrderedStrikeResponse {
                request: ballot.request(),
                option: index as u16,
            },
            NonZeroU32::new(ballot.request().get() + 1).unwrap(),
        )
        .unwrap()
}

#[test]
#[ignore = "requires the actual V136 candidate at TCG_RIFTBOUND_SPELL_PACK"]
fn v136_falling_star_reserves_printed_fury_before_each_deflect_and_can_strike_twice() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    for mind in [1, 2] {
        let mut entry = match_entry(&pack);
        let zones = entry.zones;
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let rune_zone = zones.owned(A, SeatZone::Runes).unwrap();
        assert!(entry.world.members(rune_zone).unwrap().is_empty());
        let source = place(pack.body, &mut entry.world, "falling-star", A, hand);
        let enemy = place(
            pack.body,
            &mut entry.world,
            "navori-scout",
            B,
            zones.fields[0],
        );
        for _ in 0..2 {
            place(pack.body, &mut entry.world, "fury-rune", A, rune_zone);
        }
        for _ in 0..mind {
            place(pack.body, &mut entry.world, "mind-rune", A, rune_zone);
        }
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
        if mind == 1 {
            assert!(
                spells
                    .discover(&context, &priority, A)
                    .unwrap()
                    .options
                    .iter()
                    .all(|option| option.source != source)
            );
        }
        let ally = place(pack.body, context.world, "veteran-poro", A, zones.fields[0]);
        let first = first_strike(&spells, &context, &priority, source);
        assert_eq!(first.option().power, 2);
        let opponent = publish_strike(context.world, &first, B);
        assert!(opponent.observe_view().candidates.is_none());
        assert!(matches!(
            spells.declare_ordered_strike(
                &context,
                &priority,
                &first,
                &opponent,
                OrderedStrikeResponse {
                    request: DECLARATION,
                    option: 0
                },
                NonZeroU32::new(10).unwrap(),
            ),
            Err(SpellError::WrongTargetSeat)
        ));
        let raw = [vec![enemy], vec![enemy]];
        assert!(matches!(
            spells.cast(
                &mut context,
                &mut priority,
                SpellChoice {
                    actor: A,
                    source,
                    targets: &raw,
                    chain_target: None
                },
            ),
            Err(SpellError::NeedsRule(SpellGapReason::Declaration))
        ));
        let OrderedStrikeProgress::Targets(second) =
            choose_strike(&spells, &context, &priority, &first, enemy, 1)
        else {
            panic!("expected a second independent strike");
        };
        assert_eq!(second.role(), "strike_2");
        assert!(priority.chain().is_empty());
        assert_eq!(context.world.locate(source.entity).unwrap().zone, hand);
        assert_eq!(context.world.members(rune_zone).unwrap().len(), 2 + mind);
        assert_eq!(*context.pools, ResourcePools::default());
        let observer = publish_strike(context.world, &second, A);
        assert!(matches!(
            spells.declare_ordered_strike(
                &context,
                &priority,
                &second,
                &observer,
                OrderedStrikeResponse {
                    request: first.request(),
                    option: 0
                },
                NonZeroU32::new(11).unwrap(),
            ),
            Err(SpellError::StaleDeclaration)
        ));
        let old_observer = publish_strike(context.world, &first, A);
        assert!(matches!(
            spells.declare_ordered_strike(
                &context,
                &priority,
                &second,
                &old_observer,
                OrderedStrikeResponse {
                    request: second.request(),
                    option: 0
                },
                NonZeroU32::new(11).unwrap(),
            ),
            Err(SpellError::StaleDeclaration)
        ));
        let options = visible_targets(&observer, context.world);
        assert!(options.contains(&(ally, 0)));
        assert_eq!(options.contains(&(enemy, 1)), mind == 2);
        let (final_target, fee) = if mind == 2 { (enemy, 1) } else { (ally, 0) };
        let OrderedStrikeProgress::Ready(prepared) =
            choose_strike(&spells, &context, &priority, &second, final_target, fee)
        else {
            panic!("the second strike closes the declaration");
        };
        let quote = spells
            .quote_ordered_strikes(&mut context, &priority, &prepared)
            .unwrap();
        let deflect = quote
            .stages
            .iter()
            .flatten()
            .find_map(|fact| match fact {
                PaymentFact::Component { id, receipt } if *id == ORDERED_DEFLECT_COMPONENT => {
                    Some(receipt)
                }
                _ => None,
            })
            .unwrap();
        assert_eq!(quote.spent_amount(A, runes.power(RuneDomain::Fury)), 2);
        assert_eq!(deflect.spent_amount(A, runes.power(RuneDomain::Fury)), 0);
        assert_eq!(
            deflect.spent_amount(A, runes.power(RuneDomain::Mind)),
            mind as u32
        );
        assert_eq!(context.world.members(rune_zone).unwrap().len(), 2 + mind);
        let id = spells
            .cast_ordered_strikes(&mut context, &mut priority, &prepared)
            .unwrap();
        assert_eq!(priority.window(), Window::SpellPriority(A));
        assert_eq!(priority.chain().len(), 1);
        let item = priority.chain()[0].payload.clone();
        assert_eq!(item.execution_count(), 1);
        assert_eq!(item.paid.receipt, quote);
        assert_eq!(item.paid.targets[0].objects, [enemy]);
        assert_eq!(item.paid.targets[1].objects, [final_target]);
        assert!(context.world.members(rune_zone).unwrap().is_empty());
        assert!(
            spells
                .cast_ordered_strikes(&mut context, &mut priority, &prepared)
                .is_err()
        );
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
        let mut damage = DamageLog::for_pack(&pack, item.paid.source);
        assert!(matches!(
            vm.advance(&mut damage, 128).unwrap(),
            Progress::Complete(_)
        ));
        assert_eq!(damage.hits, [(enemy, 3), (final_target, 3)]);
    }
}

#[test]
#[ignore = "requires the actual V136 candidate at TCG_RIFTBOUND_SPELL_PACK"]
fn v136_icathian_rain_revalidates_each_signed_role_after_a_response() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let mut entry = match_entry(&pack);
    let zones = entry.zones;
    let source = place(
        pack.body,
        &mut entry.world,
        "icathian-rain",
        A,
        zones.owned(A, SeatZone::Hand).unwrap(),
    );
    let enemy = place(
        pack.body,
        &mut entry.world,
        "navori-scout",
        B,
        zones.fields[0],
    );
    let ally = place(
        pack.body,
        &mut entry.world,
        "veteran-poro",
        A,
        zones.owned(A, SeatZone::Base).unwrap(),
    );
    let other = place(
        pack.body,
        &mut entry.world,
        "veteran-poro",
        B,
        zones.owned(B, SeatZone::Base).unwrap(),
    );
    let runes = RuneRules::read(&pack, zones).unwrap();
    let spells = Spells::from_pack(pack.body, zones).unwrap();
    let mut pools = funded(pack.body);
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
    let mut ballot = first_strike(&spells, &context, &priority, source);
    let all_targets = [enemy, ally, enemy, other, ally, enemy];
    let mut ready = None;
    for (index, target) in all_targets.into_iter().enumerate() {
        assert_eq!(ballot.role(), format!("strike_{}", index + 1));
        match choose_strike(
            &spells,
            &context,
            &priority,
            &ballot,
            target,
            u16::from(target == enemy),
        ) {
            OrderedStrikeProgress::Targets(next) => ballot = next,
            OrderedStrikeProgress::Ready(prepared) => ready = Some(prepared),
        }
    }
    let prepared = ready.unwrap();
    let id = spells
        .cast_ordered_strikes(&mut context, &mut priority, &prepared)
        .unwrap();
    let item = priority.chain()[0].payload.clone();
    assert_eq!(item.execution_count(), 1);
    assert_eq!(
        item.paid
            .targets
            .iter()
            .map(|target| target.objects[0])
            .collect::<Vec<_>>(),
        all_targets
    );
    let deflect = item
        .paid
        .receipt
        .stages
        .iter()
        .flatten()
        .find_map(|fact| match fact {
            PaymentFact::Component { id, receipt } if *id == ORDERED_DEFLECT_COMPONENT => {
                Some(receipt)
            }
            _ => None,
        })
        .unwrap();
    assert_eq!(deflect.spent_amount(A, runes.power(RuneDomain::Body)), 3);
    priority.pass(A).unwrap();
    let b_hand = zones.owned(B, SeatZone::Hand).unwrap();
    let end = context.world.members(b_hand).unwrap().len() as u16;
    context
        .world
        .move_entity(
            enemy.entity,
            Location {
                zone: b_hand,
                slot: end,
            },
            IncarnationChange::Advance,
        )
        .unwrap();
    priority.pass(B).unwrap();
    priority.begin_resolution(id).unwrap();
    let mut vm = spells
        .start_resolution(
            &context,
            &priority,
            id,
            &item,
            FizzlePolicy::KeepIndependentEffects,
        )
        .unwrap()
        .unwrap();
    let mut damage = DamageLog::for_pack(&pack, item.paid.source);
    assert!(matches!(
        vm.advance(&mut damage, 256).unwrap(),
        Progress::Complete(_)
    ));
    assert_eq!(damage.hits, [(ally, 2), (other, 2), (ally, 2)]);
}

struct DamageLog {
    origin: EntityRef,
    source: Option<EntityRef>,
    hits: Vec<(EntityRef, i32)>,
}

impl DamageLog {
    fn for_pack(pack: &tcg_pack::PackView<'_>, origin: EntityRef) -> Self {
        Self {
            origin,
            source: (pack.header.content_sha256 != IMPLICIT_DAMAGE_SOURCE_502).then_some(origin),
            hits: Vec::new(),
        }
    }
}

impl ExprHost for DamageLog {
    fn entities(&self) -> Vec<EntityRef> {
        Vec::new()
    }
}

impl VmHost for DamageLog {
    fn emit(&mut self, origin: Origin, intent: VmIntent) -> Result<HostStep<VmOutcome>, VmError> {
        let VmIntent::DealAllocatedDamage { allocation, source } = intent else {
            panic!("expected archived group damage, got {intent:?}");
        };
        assert_eq!(origin.source, self.origin);
        assert_eq!(source, self.source);
        assert_eq!(allocation.len(), 1);
        self.hits.extend(allocation);
        Ok(HostStep::Complete(VmOutcome {
            status: OutcomeStatus::Applied,
            actual_count: 1,
            excess: 0,
            destination: None,
            lki: None,
        }))
    }
}
