use crate::{EntityState, KeywordBitset, ZoneSpec};

use super::*;

const RESOURCE: ResourceId = ResourceId(1);

struct Fixture {
    world: WorldState,
    pools: ResourcePools,
    active: ZoneId,
    spent: ZoneId,
    queue: ZoneId,
    actor: SeatId,
    source: EntityRef,
    first: EntityRef,
    second: EntityRef,
}

impl Fixture {
    fn new() -> Self {
        let mut world = WorldState::new(2).unwrap();
        let active = world
            .add_zone(ZoneSpec {
                kind: 1,
                ..ZoneSpec::default()
            })
            .unwrap();
        let spent = world
            .add_zone(ZoneSpec {
                kind: 2,
                ..ZoneSpec::default()
            })
            .unwrap();
        let queue = world
            .add_zone(ZoneSpec {
                kind: 3,
                ..ZoneSpec::default()
            })
            .unwrap();
        let [source, first, second] = [0, 1, 2].map(|slot| {
            let state = EntityState {
                keywords: KeywordBitset::from_words([1, 0]),
                ..EntityState::default()
            };
            let id = world
                .add_entity(state, Location { zone: active, slot })
                .unwrap();
            world.bind_entity(id).unwrap()
        });
        let actor = SeatId::new(0).unwrap();
        let mut pools = ResourcePools::default();
        pools.set(actor, RESOURCE, 2).unwrap();
        Self {
            world,
            pools,
            active,
            spent,
            queue,
            actor,
            source,
            first,
            second,
        }
    }

    fn request(&self, costs: CostBundle) -> PlayRequest {
        PlayRequest {
            actor: self.actor,
            source: self.source,
            grant: PlayGrant {
                origin_kinds: vec![1],
                timing: 9,
                delivery: Delivery::Queued { zone: self.queue },
            },
            modes: vec![5],
            targets: Vec::new(),
            costs,
        }
    }

    fn spend(&self, amount: u32) -> Payment {
        Payment::Spend {
            payer: self.actor,
            resource: RESOURCE,
            amount,
        }
    }
}

struct Rules {
    spent: ZoneId,
}

impl PlayPolicy for Rules {
    fn timing_allows(&self, _: &WorldState, _: SeatId, _: EntityRef, timing: u16) -> bool {
        timing == 9
    }

    fn modes_allow(&self, _: &WorldState, _: SeatId, _: EntityRef, modes: &[u16]) -> bool {
        modes == [5]
    }

    fn matches_target(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        filter: u32,
        target: EntityRef,
    ) -> bool {
        if filter == 3 {
            return target == source && world.resolve_entity(target).is_some();
        }
        let allowed = filter == 1
            || filter == 4
                && world
                    .locate(target.entity)
                    .is_some_and(|location| location.zone != self.spent);
        allowed
            && source.entity != target.entity
            && world
                .resolve_entity(target)
                .is_some_and(|entity| entity.controller == actor && entity.keywords.contains(0))
    }

    fn matches_resolution_target(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        filter: u32,
        target: EntityRef,
    ) -> bool {
        let filter = if filter == 4 { 1 } else { filter };
        self.matches_target(world, actor, source, filter, target)
    }

    fn matches_group(
        &self,
        world: &WorldState,
        _: SeatId,
        _: EntityRef,
        constraint: u32,
        targets: &[EntityRef],
    ) -> bool {
        let first = targets
            .first()
            .and_then(|target| world.locate(target.entity));
        constraint == 2
            && targets.iter().all(|target| {
                world.locate(target.entity).map(|location| location.zone)
                    == first.map(|location| location.zone)
            })
    }

    fn pay_objects(
        &self,
        context: &mut PaymentContext<'_>,
        _: SeatId,
        action: u16,
        choices: &[EntityRef],
    ) -> Result<(), PlayError> {
        if action == 10 {
            context.append_shuffled(choices, self.spent)?;
            return Ok(());
        }
        if !matches!(action, 7..=9) {
            return Err(PlayError::UnsupportedPayment(action));
        }
        for &choice in choices {
            match action {
                7 => {
                    context.move_to_end(choice, self.spent)?;
                }
                8 => context.set_orientation(choice, 1)?,
                _ => {
                    let removed = context.move_to_end(choice, self.spent)?;
                    context.retire_entity(removed)?;
                }
            }
        }
        Ok(())
    }

    fn produce(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        ability: u16,
        source: EntityRef,
    ) -> Result<(), PlayError> {
        if ability == 9
            && context
                .world()
                .resolve_entity(source)
                .is_some_and(|entity| entity.orientation == 0)
        {
            context.set_orientation(source, 1)?;
            return context.credit(actor, RESOURCE, 3);
        }
        if ability != 8 {
            return Err(PlayError::UnsupportedPayment(ability));
        }
        context.move_to_end(source, self.spent)?;
        context.credit(actor, RESOURCE, 3)
    }
}

#[test]
fn randomized_object_payment_commits_only_after_delivery() {
    use crate::random::ScriptedRng;

    let mut fixture = Fixture::new();
    let top = fixture
        .world
        .add_entity(
            EntityState::default(),
            Location {
                zone: fixture.spent,
                slot: 0,
            },
        )
        .unwrap();
    let policy = Rules {
        spent: fixture.spent,
    };
    let payment = Payment::Objects {
        action: 10,
        selection: TargetSelection {
            spec: TargetSpec {
                count: [2, 2],
                filter: 1,
                group_constraint: None,
            },
            objects: vec![fixture.first, fixture.second],
        },
    };
    let mut request = fixture.request(CostBundle {
        stages: vec![vec![payment]],
    });
    let mut rng = ScriptedRng::new(&[1]);
    let quoted = quote_play_with_rng(
        &mut fixture.world,
        &mut fixture.pools,
        &policy,
        &request,
        &rng,
    )
    .unwrap();
    assert_eq!(rng.cursor(), 0);
    assert_eq!(fixture.world.members(fixture.spent), Some(&[top][..]));
    request.costs.stages.push(vec![fixture.spend(3)]);
    assert!(matches!(
        play_with_rng(
            &mut fixture.world,
            &mut fixture.pools,
            &policy,
            &request,
            &mut rng
        ),
        Err(PlayError::InsufficientResource { .. })
    ));
    assert_eq!(rng.cursor(), 0);
    assert_eq!(fixture.world.members(fixture.spent), Some(&[top][..]));
    assert!(fixture.world.resolve_entity(fixture.first).is_some());
    request.costs.stages.pop();
    let played = play_with_rng(
        &mut fixture.world,
        &mut fixture.pools,
        &policy,
        &request,
        &mut rng,
    )
    .unwrap();
    assert_eq!(played.receipt, quoted);
    assert_eq!(rng.cursor(), 1);
    assert_eq!(
        fixture.world.members(fixture.spent),
        Some(&[top, fixture.second.entity, fixture.first.entity][..])
    );
    assert!(fixture.world.resolve_entity(fixture.first).is_none());
}

#[test]
fn a_trigger_can_quote_and_pay_from_a_stale_origin() {
    let mut fixture = Fixture::new();
    let policy = Rules {
        spent: fixture.spent,
    };
    fixture.world.retire_entity(fixture.source).unwrap();
    let targets = [TargetSelection {
        spec: TargetSpec {
            count: [1, 1],
            filter: 1,
            group_constraint: None,
        },
        objects: vec![fixture.first],
    }];
    let costs = CostBundle {
        stages: vec![vec![fixture.spend(2)]],
    };
    let request = TriggerPaymentRequest {
        actor: fixture.actor,
        source: fixture.source,
        targets: &targets,
        costs: &costs,
    };
    let quote =
        quote_trigger_payment(&mut fixture.world, &mut fixture.pools, &policy, &request).unwrap();
    assert_eq!(quote.spent_amount(fixture.actor, RESOURCE), 2);
    assert_eq!(fixture.pools.amount(fixture.actor, RESOURCE), Some(2));
    let committed =
        pay_trigger_payment(&mut fixture.world, &mut fixture.pools, &policy, &request).unwrap();
    assert_eq!(committed, quote);
    assert_eq!(fixture.pools.amount(fixture.actor, RESOURCE), Some(0));
    assert_eq!(
        pay_trigger_payment(&mut fixture.world, &mut fixture.pools, &policy, &request),
        Err(PlayError::InsufficientResource {
            payer: fixture.actor,
            resource: RESOURCE,
            required: 2,
            available: 0,
        })
    );
    assert_eq!(fixture.pools.amount(fixture.actor, RESOURCE), Some(0));
    assert!(fixture.world.resolve_entity(fixture.first).is_some());
    assert!(fixture.world.members(fixture.queue).unwrap().is_empty());
}

#[test]
fn a_trigger_checks_the_actor_and_announced_targets_before_payment() {
    let mut fixture = Fixture::new();
    let policy = Rules {
        spent: fixture.spent,
    };
    let unavailable_seat = SeatId::new(2).unwrap();
    let targets = [TargetSelection {
        spec: TargetSpec {
            count: [1, 1],
            filter: 1,
            group_constraint: None,
        },
        objects: vec![fixture.source],
    }];
    let costs = CostBundle {
        stages: vec![vec![fixture.spend(3)]],
    };
    let request = TriggerPaymentRequest {
        actor: unavailable_seat,
        source: fixture.source,
        targets: &targets,
        costs: &costs,
    };
    assert_eq!(
        quote_trigger_payment(&mut fixture.world, &mut fixture.pools, &policy, &request),
        Err(WorldError::SeatUnavailable(unavailable_seat).into())
    );
    let request = TriggerPaymentRequest {
        actor: fixture.actor,
        ..request
    };
    assert_eq!(
        pay_trigger_payment(&mut fixture.world, &mut fixture.pools, &policy, &request),
        Err(PlayError::IllegalTarget(fixture.source))
    );
    assert_eq!(fixture.pools.amount(fixture.actor, RESOURCE), Some(2));
}

#[test]
fn a_trigger_does_not_pay_an_object_cost_with_a_stale_incarnation() {
    let mut fixture = Fixture::new();
    let policy = Rules {
        spent: fixture.spent,
    };
    fixture
        .world
        .move_entity(
            fixture.source.entity,
            Location {
                zone: fixture.spent,
                slot: 0,
            },
            IncarnationChange::Advance,
        )
        .unwrap();
    let current = fixture.world.bind_entity(fixture.source.entity).unwrap();
    let costs = CostBundle {
        stages: vec![
            vec![fixture.spend(2)],
            vec![Payment::Objects {
                action: 8,
                selection: TargetSelection {
                    spec: TargetSpec {
                        count: [1, 1],
                        filter: 3,
                        group_constraint: None,
                    },
                    objects: vec![fixture.source],
                },
            }],
        ],
    };
    let request = TriggerPaymentRequest {
        actor: fixture.actor,
        source: fixture.source,
        targets: &[],
        costs: &costs,
    };
    for attempt in [
        quote_trigger_payment(&mut fixture.world, &mut fixture.pools, &policy, &request),
        pay_trigger_payment(&mut fixture.world, &mut fixture.pools, &policy, &request),
    ] {
        assert_eq!(attempt, Err(PlayError::StaleEntity(fixture.source)));
    }
    assert_eq!(fixture.pools.amount(fixture.actor, RESOURCE), Some(2));
    assert_eq!(
        fixture.world.resolve_entity(current).unwrap().orientation,
        0
    );
}

#[test]
fn a_trigger_restores_earlier_object_costs_when_a_later_stage_fails() {
    let mut fixture = Fixture::new();
    let policy = Rules {
        spent: fixture.spent,
    };
    fixture.world.retire_entity(fixture.source).unwrap();
    let costs = CostBundle {
        stages: vec![
            vec![
                fixture.spend(1),
                Payment::Objects {
                    action: 7,
                    selection: TargetSelection {
                        spec: TargetSpec {
                            count: [1, 1],
                            filter: 1,
                            group_constraint: None,
                        },
                        objects: vec![fixture.first],
                    },
                },
            ],
            vec![fixture.spend(2)],
        ],
    };
    let request = TriggerPaymentRequest {
        actor: fixture.actor,
        source: fixture.source,
        targets: &[],
        costs: &costs,
    };
    assert_eq!(
        pay_trigger_payment(&mut fixture.world, &mut fixture.pools, &policy, &request),
        Err(PlayError::InsufficientResource {
            payer: fixture.actor,
            resource: RESOURCE,
            required: 2,
            available: 1,
        })
    );
    assert_eq!(fixture.pools.amount(fixture.actor, RESOURCE), Some(2));
    assert!(fixture.world.resolve_entity(fixture.first).is_some());
    assert!(fixture.world.members(fixture.spent).unwrap().is_empty());

    fixture.pools.set(fixture.actor, RESOURCE, 3).unwrap();
    let outer = fixture.world.begin().unwrap();
    let quote =
        quote_trigger_payment(&mut fixture.world, &mut fixture.pools, &policy, &request).unwrap();
    assert_eq!(fixture.pools.amount(fixture.actor, RESOURCE), Some(3));
    assert!(fixture.world.resolve_entity(fixture.first).is_some());
    assert!(fixture.world.members(fixture.spent).unwrap().is_empty());
    assert_eq!(
        pay_trigger_payment(&mut fixture.world, &mut fixture.pools, &policy, &request),
        Err(PlayError::OpenSavepoint)
    );
    fixture.world.commit(outer).unwrap();

    let committed =
        pay_trigger_payment(&mut fixture.world, &mut fixture.pools, &policy, &request).unwrap();
    assert_eq!(committed, quote);
    assert_eq!(committed.spent_amount(fixture.actor, RESOURCE), 3);
    assert_eq!(fixture.pools.amount(fixture.actor, RESOURCE), Some(0));
    assert!(fixture.world.resolve_entity(fixture.first).is_none());
    assert_eq!(
        fixture.world.members(fixture.spent),
        Some([fixture.first.entity].as_slice())
    );
}

#[test]
fn using_a_resource_ability_during_payment_restores_orientation_on_quote() {
    let mut fixture = Fixture::new();
    let policy = Rules {
        spent: fixture.spent,
    };
    let request = fixture.request(CostBundle {
        stages: vec![vec![
            Payment::Produce {
                ability: 9,
                source: fixture.first,
            },
            fixture.spend(5),
        ]],
    });
    quote_play(&mut fixture.world, &mut fixture.pools, &policy, &request).unwrap();
    assert_eq!(
        fixture
            .world
            .resolve_entity(fixture.first)
            .unwrap()
            .orientation,
        0
    );
    assert_eq!(fixture.pools.amount(fixture.actor, RESOURCE), Some(2));
    play(&mut fixture.world, &mut fixture.pools, &policy, &request).unwrap();
    assert_eq!(
        fixture
            .world
            .resolve_entity(fixture.first)
            .unwrap()
            .orientation,
        1
    );
    assert_eq!(fixture.pools.amount(fixture.actor, RESOURCE), Some(0));
}

#[test]
fn quote_and_commit_share_ordered_payments_and_receipts() {
    let mut fixture = Fixture::new();
    let policy = Rules {
        spent: fixture.spent,
    };
    let request = fixture.request(CostBundle {
        stages: vec![
            vec![fixture.spend(2)],
            vec![
                Payment::Produce {
                    ability: 8,
                    source: fixture.first,
                },
                fixture.spend(3),
            ],
            vec![Payment::Objects {
                action: 7,
                selection: TargetSelection {
                    spec: TargetSpec {
                        count: [1, 1],
                        filter: 1,
                        group_constraint: None,
                    },
                    objects: vec![fixture.second],
                },
            }],
        ],
    });
    let outer = fixture.world.begin().unwrap();
    let quote = quote_play(&mut fixture.world, &mut fixture.pools, &policy, &request).unwrap();
    assert_eq!(fixture.pools.amount(fixture.actor, RESOURCE), Some(2));
    assert_eq!(fixture.world.members(fixture.active).unwrap().len(), 3);
    assert!(fixture.world.members(fixture.spent).unwrap().is_empty());
    assert_eq!(
        play(&mut fixture.world, &mut fixture.pools, &policy, &request),
        Err(PlayError::OpenSavepoint)
    );
    fixture.world.commit(outer).unwrap();

    let paid = play(&mut fixture.world, &mut fixture.pools, &policy, &request).unwrap();
    assert_eq!(quote, paid.receipt);
    assert_eq!(fixture.pools.amount(fixture.actor, RESOURCE), Some(0));
    assert_eq!(
        fixture.world.members(fixture.spent).unwrap(),
        &[fixture.first.entity, fixture.second.entity]
    );
    assert_eq!(
        fixture.world.members(fixture.queue).unwrap(),
        &[fixture.source.entity]
    );
    assert_eq!(paid.receipt.stages.len(), 3);
    assert!(matches!(
        paid.receipt.stages[1].as_slice(),
        [
            PaymentFact::Produced { amount: 3, .. },
            PaymentFact::Activated { .. },
            PaymentFact::Spent { amount: 3, .. }
        ]
    ));
    assert!(fixture.world.resolve_entity(fixture.source).is_none());
    assert!(fixture.world.resolve_entity(paid.source).is_some());
}

#[test]
fn committed_components_preserve_the_joint_payment_and_the_zero_cost_selection() {
    let mut fixture = Fixture::new();
    let policy = Rules {
        spent: fixture.spent,
    };
    let request = fixture.request(CostBundle {
        stages: vec![vec![
            fixture.spend(2),
            Payment::Component {
                id: 4,
                bundle: CostBundle {
                    stages: vec![vec![
                        Payment::Produce {
                            ability: 9,
                            source: fixture.first,
                        },
                        fixture.spend(3),
                    ]],
                },
            },
            Payment::Component {
                id: 5,
                bundle: CostBundle::default(),
            },
        ]],
    });
    let quote = quote_play(&mut fixture.world, &mut fixture.pools, &policy, &request).unwrap();
    assert_eq!(fixture.pools.amount(fixture.actor, RESOURCE), Some(2));
    assert!(fixture.world.members(fixture.queue).unwrap().is_empty());

    let paid = play(&mut fixture.world, &mut fixture.pools, &policy, &request).unwrap();
    assert_eq!(paid.receipt, quote);
    assert!(paid.receipt.paid_component(4) && paid.receipt.paid_component(5));
    assert!(!paid.receipt.paid_component(6));
    assert_eq!(paid.receipt.spent_amount(fixture.actor, RESOURCE), 5);
    assert_eq!(
        paid.receipt.spent_amount(SeatId::new(1).unwrap(), RESOURCE),
        0
    );
    let [
        PaymentFact::Spent { amount: 2, .. },
        PaymentFact::Component { id: 4, receipt },
        PaymentFact::Component { id: 5, .. },
    ] = paid.receipt.stages[0].as_slice()
    else {
        panic!("expected both selected components after the base spend");
    };
    assert!(matches!(
        receipt.stages[0].as_slice(),
        [
            PaymentFact::Produced { amount: 3, .. },
            PaymentFact::Activated { .. },
            PaymentFact::Spent { amount: 3, .. },
        ]
    ));
    assert_eq!(fixture.pools.amount(fixture.actor, RESOURCE), Some(0));
    assert_eq!(
        fixture
            .world
            .resolve_entity(fixture.first)
            .unwrap()
            .orientation,
        1
    );
}

#[test]
fn failed_payment_in_a_component_reverts_the_entire_play() {
    let mut fixture = Fixture::new();
    let policy = Rules {
        spent: fixture.spent,
    };
    let request = fixture.request(CostBundle {
        stages: vec![
            vec![fixture.spend(2)],
            vec![Payment::Component {
                id: 4,
                bundle: CostBundle {
                    stages: vec![
                        vec![Payment::Produce {
                            ability: 8,
                            source: fixture.first,
                        }],
                        vec![fixture.spend(4)],
                    ],
                },
            }],
        ],
    });
    assert!(matches!(
        play(&mut fixture.world, &mut fixture.pools, &policy, &request),
        Err(PlayError::InsufficientResource {
            required: 4,
            available: 3,
            ..
        })
    ));
    assert_eq!(fixture.pools.amount(fixture.actor, RESOURCE), Some(2));
    assert!(fixture.world.resolve_entity(fixture.first).is_some());
    assert!(fixture.world.members(fixture.spent).unwrap().is_empty());
    assert!(fixture.world.members(fixture.queue).unwrap().is_empty());
}

#[test]
fn consumed_source_and_resource_credit_commit_together_or_rollback_together() {
    let mut fixture = Fixture::new();
    let policy = Rules {
        spent: fixture.spent,
    };
    let objects = TargetSelection {
        spec: TargetSpec {
            count: [1, 1],
            filter: 3,
            group_constraint: None,
        },
        objects: vec![fixture.source],
    };
    let mut request = fixture.request(CostBundle {
        stages: vec![vec![
            Payment::Objects {
                action: 8,
                selection: objects.clone(),
            },
            Payment::Objects {
                action: 9,
                selection: objects,
            },
            Payment::Credit {
                seat: fixture.actor,
                resource: RESOURCE,
                amount: 1,
            },
        ]],
    });
    request.grant.delivery = Delivery::DeferredInPlace;
    assert_eq!(
        play(&mut fixture.world, &mut fixture.pools, &policy, &request),
        Err(PlayError::StaleEntity(fixture.source))
    );
    assert_eq!(fixture.pools.amount(fixture.actor, RESOURCE), Some(2));

    request.grant.delivery = Delivery::ImmediateFromLastKnown;
    fixture
        .pools
        .set(fixture.actor, RESOURCE, u32::MAX)
        .unwrap();
    assert_eq!(
        play(&mut fixture.world, &mut fixture.pools, &policy, &request),
        Err(PlayError::ResourceOverflow {
            seat: fixture.actor,
            resource: RESOURCE
        })
    );
    assert_eq!(
        fixture
            .world
            .resolve_entity(fixture.source)
            .unwrap()
            .orientation,
        0
    );
    assert!(fixture.world.members(fixture.spent).unwrap().is_empty());
    assert_eq!(
        fixture.pools.amount(fixture.actor, RESOURCE),
        Some(u32::MAX)
    );

    fixture.pools.set(fixture.actor, RESOURCE, 0).unwrap();
    let quote = quote_play(&mut fixture.world, &mut fixture.pools, &policy, &request).unwrap();
    assert!(fixture.world.resolve_entity(fixture.source).is_some());
    assert_eq!(fixture.pools.amount(fixture.actor, RESOURCE), Some(0));
    let paid = play(&mut fixture.world, &mut fixture.pools, &policy, &request).unwrap();
    assert_eq!(paid.receipt, quote);
    assert_eq!(paid.source, fixture.source);
    assert!(fixture.world.resolve_entity(paid.source).is_none());
    assert!(fixture.world.entity(fixture.source.entity).is_none());
    assert!(fixture.world.members(fixture.spent).unwrap().is_empty());
    assert_eq!(fixture.pools.amount(fixture.actor, RESOURCE), Some(1));
}

#[test]
fn a_failed_late_stage_restores_resources_and_all_earlier_object_moves() {
    let mut fixture = Fixture::new();
    let policy = Rules {
        spent: fixture.spent,
    };
    let request = fixture.request(CostBundle {
        stages: vec![
            vec![fixture.spend(2)],
            vec![Payment::Produce {
                ability: 8,
                source: fixture.first,
            }],
            vec![fixture.spend(4)],
        ],
    });
    let failure = |result: &PlayError| {
        matches!(
            result,
            PlayError::InsufficientResource {
                required: 4,
                available: 3,
                ..
            }
        )
    };
    assert!(failure(
        &play(&mut fixture.world, &mut fixture.pools, &policy, &request).unwrap_err()
    ));
    assert!(failure(
        &quote_play(&mut fixture.world, &mut fixture.pools, &policy, &request).unwrap_err()
    ));
    assert_eq!(fixture.pools.amount(fixture.actor, RESOURCE), Some(2));
    assert_eq!(
        fixture.world.members(fixture.active).unwrap(),
        &[
            fixture.source.entity,
            fixture.first.entity,
            fixture.second.entity
        ]
    );
    assert!(fixture.world.resolve_entity(fixture.first).is_some());
    assert!(fixture.world.members(fixture.queue).unwrap().is_empty());
}

#[test]
fn a_declaration_only_restriction_does_not_cancel_the_same_object_at_resolution() {
    let mut fixture = Fixture::new();
    let policy = Rules {
        spent: fixture.spent,
    };
    let mut request = fixture.request(CostBundle::default());
    request.targets.push(TargetSelection {
        spec: TargetSpec {
            count: [1, 1],
            filter: 4,
            group_constraint: None,
        },
        objects: vec![fixture.first],
    });
    let active = Location {
        zone: fixture.active,
        slot: 0,
    };
    let spent = Location {
        zone: fixture.spent,
        slot: 0,
    };
    let target = fixture.first;
    fixture
        .world
        .move_entity(target.entity, spent, IncarnationChange::Preserve)
        .unwrap();
    assert_eq!(
        quote_play(&mut fixture.world, &mut fixture.pools, &policy, &request),
        Err(PlayError::IllegalTarget(target))
    );
    fixture
        .world
        .move_entity(target.entity, active, IncarnationChange::Preserve)
        .unwrap();
    let paid = play(&mut fixture.world, &mut fixture.pools, &policy, &request).unwrap();
    fixture
        .world
        .move_entity(target.entity, spent, IncarnationChange::Preserve)
        .unwrap();
    let recheck = |world: &WorldState| {
        revalidate_targets(
            world,
            &policy,
            &paid,
            FizzlePolicy::LoseItemIfAllTargetsFail,
            GroupInvalidPolicy::LoseGroup,
        )
    };
    assert_eq!(
        recheck(&fixture.world),
        CheckedTargets::Resolve(vec![CheckedGroup::Targets(vec![target])])
    );
    fixture
        .world
        .move_entity(target.entity, active, IncarnationChange::Advance)
        .unwrap();
    assert_eq!(recheck(&fixture.world), CheckedTargets::CancelItem);
}

#[test]
fn announcement_and_resolution_reuse_the_filter_group_and_object_version() {
    let mut fixture = Fixture::new();
    let policy = Rules {
        spent: fixture.spent,
    };
    let mut request = fixture.request(CostBundle::default());
    let spec = TargetSpec {
        count: [1, 2],
        filter: 1,
        group_constraint: Some(2),
    };
    request.targets.push(TargetSelection {
        spec,
        objects: vec![fixture.first, fixture.second],
    });
    let paid = play(&mut fixture.world, &mut fixture.pools, &policy, &request).unwrap();
    assert_eq!(
        revalidate_targets(
            &fixture.world,
            &policy,
            &paid,
            FizzlePolicy::LoseItemIfAllTargetsFail,
            GroupInvalidPolicy::LoseGroup
        ),
        CheckedTargets::Resolve(vec![CheckedGroup::Targets(vec![
            fixture.first,
            fixture.second
        ])])
    );
    fixture
        .world
        .move_entity(
            fixture.first.entity,
            Location {
                zone: fixture.spent,
                slot: 0,
            },
            IncarnationChange::Preserve,
        )
        .unwrap();
    assert_eq!(
        revalidate_targets(
            &fixture.world,
            &policy,
            &paid,
            FizzlePolicy::LoseItemIfAllTargetsFail,
            GroupInvalidPolicy::Reselect
        ),
        CheckedTargets::Resolve(vec![CheckedGroup::NeedsReselection {
            spec,
            available: vec![fixture.first, fixture.second]
        }])
    );

    fixture
        .world
        .move_entity(
            fixture.first.entity,
            Location {
                zone: fixture.active,
                slot: 0,
            },
            IncarnationChange::Advance,
        )
        .unwrap();
    fixture
        .world
        .set_keywords(fixture.second.entity, KeywordBitset::default())
        .unwrap();
    assert_eq!(
        revalidate_targets(
            &fixture.world,
            &policy,
            &paid,
            FizzlePolicy::LoseItemIfAllTargetsFail,
            GroupInvalidPolicy::LoseGroup
        ),
        CheckedTargets::CancelItem
    );
    assert_eq!(
        revalidate_targets(
            &fixture.world,
            &policy,
            &paid,
            FizzlePolicy::KeepIndependentEffects,
            GroupInvalidPolicy::LoseGroup
        ),
        CheckedTargets::Resolve(vec![CheckedGroup::Targets(Vec::new())])
    );
}

#[test]
fn same_zone_reselection_keeps_one_maximal_group_per_execution() {
    let mut fixture = Fixture::new();
    let policy = Rules {
        spent: fixture.spent,
    };
    let add_target = |world: &mut WorldState, zone, slot| {
        let entity = world
            .add_entity(
                EntityState {
                    keywords: KeywordBitset::from_words([1, 0]),
                    ..EntityState::default()
                },
                Location { zone, slot },
            )
            .unwrap();
        world.bind_entity(entity).unwrap()
    };
    let third = add_target(&mut fixture.world, fixture.active, 3);
    let uninvolved = add_target(&mut fixture.world, fixture.spent, 0);
    let spec = TargetSpec {
        count: [0, 3],
        filter: 1,
        group_constraint: Some(2),
    };
    let mut request = fixture.request(CostBundle::default());
    request.targets.extend([
        TargetSelection {
            spec,
            objects: vec![fixture.first, fixture.second, third],
        },
        TargetSelection {
            spec,
            objects: vec![fixture.second],
        },
    ]);
    let paid = play(&mut fixture.world, &mut fixture.pools, &policy, &request).unwrap();
    for (slot, target) in [(1, third), (2, fixture.second)] {
        fixture
            .world
            .move_entity(
                target.entity,
                Location {
                    zone: fixture.spent,
                    slot,
                },
                IncarnationChange::Preserve,
            )
            .unwrap();
    }
    let recheck_execution = |world: &WorldState, targets: &[TargetSelection]| {
        revalidate_selected_targets(
            world,
            &policy,
            &paid,
            targets,
            FizzlePolicy::KeepIndependentEffects,
            GroupInvalidPolicy::Reselect,
        )
    };
    let CheckedTargets::Resolve(first) = recheck_execution(&fixture.world, &paid.targets[..1])
    else {
        panic!("first execution should require a repair");
    };
    let ballot = SameZoneReselection::new(&fixture.world, &policy, &paid, &first[0]).unwrap();
    assert_eq!(
        ballot.options(),
        [vec![fixture.first], vec![fixture.second, third]]
    );
    assert_eq!(
        ballot.resolve(&fixture.world, &policy, &[fixture.first]),
        Some(vec![fixture.first])
    );
    assert_eq!(
        ballot.resolve(&fixture.world, &policy, &[third, fixture.second]),
        Some(vec![fixture.second, third])
    );
    for invalid in [
        vec![],
        vec![fixture.second],
        vec![fixture.second, fixture.second],
        vec![fixture.first, fixture.second],
        vec![fixture.second, third, uninvolved],
    ] {
        assert_eq!(ballot.resolve(&fixture.world, &policy, &invalid), None);
    }
    assert_eq!(
        recheck_execution(&fixture.world, &paid.targets[1..]),
        CheckedTargets::Resolve(vec![CheckedGroup::Targets(vec![fixture.second])])
    );

    fixture
        .world
        .move_entity(
            third.entity,
            Location {
                zone: fixture.active,
                slot: 1,
            },
            IncarnationChange::Advance,
        )
        .unwrap();
    fixture
        .world
        .move_entity(
            third.entity,
            Location {
                zone: fixture.spent,
                slot: 2,
            },
            IncarnationChange::Advance,
        )
        .unwrap();
    let new_third = fixture.world.bind_entity(third.entity).unwrap();
    assert_ne!(new_third, third);
    for invalid in [
        vec![fixture.second, third],
        vec![fixture.second, new_third],
        vec![fixture.second],
    ] {
        assert_eq!(ballot.resolve(&fixture.world, &policy, &invalid), None);
    }
    let CheckedTargets::Resolve(first) = recheck_execution(&fixture.world, &paid.targets[..1])
    else {
        panic!("survivors remain split across two zones");
    };
    assert_eq!(
        SameZoneReselection::new(&fixture.world, &policy, &paid, &first[0])
            .unwrap()
            .options(),
        [vec![fixture.first], vec![fixture.second]]
    );
}

#[test]
fn stat_budget_reselection_accepts_each_inclusion_maximal_set_in_original_order() {
    let mut fixture = Fixture::new();
    let policy = Rules {
        spent: fixture.spent,
    };
    let [two, one, negative, too_heavy, unannounced] = [3, 4, 5, 6, 7].map(|slot| {
        let entity = fixture
            .world
            .add_entity(
                EntityState {
                    keywords: KeywordBitset::from_words([1, 0]),
                    ..EntityState::default()
                },
                Location {
                    zone: fixture.active,
                    slot,
                },
            )
            .unwrap();
        fixture.world.bind_entity(entity).unwrap()
    });
    let request = fixture.request(CostBundle::default());
    let paid = play(&mut fixture.world, &mut fixture.pools, &policy, &request).unwrap();
    let spec = TargetSpec {
        count: [0, u16::MAX],
        filter: 1,
        group_constraint: Some(2),
    };
    let group = CheckedGroup::NeedsReselection {
        spec,
        available: vec![fixture.first, fixture.second, two, one, negative, too_heavy],
    };
    let weight = |target| {
        [
            (fixture.first, 3),
            (fixture.second, 2),
            (two, 2),
            (one, 1),
            (negative, -4),
            (too_heavy, 6),
        ]
        .into_iter()
        .find_map(|(entity, weight)| (entity == target).then_some(weight))
    };
    let ballot =
        StatBudgetReselection::new(&fixture.world, &policy, &paid, &group, 5, false, weight)
            .unwrap();
    assert_eq!(
        ballot
            .candidates()
            .iter()
            .map(|candidate| candidate.weight)
            .collect::<Vec<_>>(),
        [3, 2, 2, 1, 0],
    );
    assert_eq!(
        ballot.resolve(
            &fixture.world,
            &policy,
            &[negative, two, fixture.first],
            weight
        ),
        Some(vec![fixture.first, two, negative]),
    );
    assert_eq!(
        ballot.resolve(
            &fixture.world,
            &policy,
            &[one, negative, fixture.first],
            weight
        ),
        Some(vec![fixture.first, one, negative]),
    );
    for invalid in [
        vec![],
        vec![fixture.first, two],
        vec![one, negative],
        vec![fixture.first, fixture.second, two, negative],
        vec![fixture.first, two, negative, unannounced],
        vec![fixture.first, negative, negative],
        vec![too_heavy],
    ] {
        assert_eq!(
            ballot.resolve(&fixture.world, &policy, &invalid, weight),
            None
        );
    }

    let changed = |target| {
        if target == too_heavy {
            Some(1)
        } else {
            weight(target)
        }
    };
    assert_eq!(
        ballot.resolve(
            &fixture.world,
            &policy,
            &[fixture.first, one, negative],
            changed
        ),
        None
    );
    assert_eq!(
        ballot.resolve(
            &fixture.world,
            &policy,
            &[fixture.first, one, negative, too_heavy],
            changed
        ),
        None
    );
    assert!(
        StatBudgetReselection::new(&fixture.world, &policy, &paid, &group, 5, false, |_| None)
            .is_none()
    );
}

#[test]
fn stat_budget_reselection_respects_zone_and_rejects_returned_incarnations() {
    let mut fixture = Fixture::new();
    let policy = Rules {
        spent: fixture.spent,
    };
    let entity = fixture
        .world
        .add_entity(
            EntityState {
                keywords: KeywordBitset::from_words([1, 0]),
                ..EntityState::default()
            },
            Location {
                zone: fixture.spent,
                slot: 0,
            },
        )
        .unwrap();
    let other_zone = fixture.world.bind_entity(entity).unwrap();
    let request = fixture.request(CostBundle::default());
    let paid = play(&mut fixture.world, &mut fixture.pools, &policy, &request).unwrap();
    let group = CheckedGroup::NeedsReselection {
        spec: TargetSpec {
            count: [0, u16::MAX],
            filter: 1,
            group_constraint: Some(2),
        },
        available: vec![fixture.first, fixture.second, other_zone],
    };
    let weight = |target| Some(if target == fixture.first { 4 } else { 0 });
    let ballot =
        StatBudgetReselection::new(&fixture.world, &policy, &paid, &group, 4, true, weight)
            .unwrap();
    assert_eq!(
        ballot.resolve(&fixture.world, &policy, &[other_zone], weight),
        Some(vec![other_zone]),
    );
    assert_eq!(
        ballot.resolve(
            &fixture.world,
            &policy,
            &[fixture.first, other_zone],
            weight
        ),
        None
    );
    assert_eq!(
        ballot.resolve(
            &fixture.world,
            &policy,
            &[fixture.first, fixture.second],
            weight
        ),
        Some(vec![fixture.first, fixture.second]),
    );
    for (zone, slot) in [(fixture.spent, 1), (fixture.active, 1)] {
        fixture
            .world
            .move_entity(
                fixture.second.entity,
                Location { zone, slot },
                IncarnationChange::Advance,
            )
            .unwrap();
    }
    assert_eq!(
        ballot.resolve(
            &fixture.world,
            &policy,
            &[fixture.first, fixture.second],
            weight
        ),
        None
    );
    let returned = fixture.world.bind_entity(fixture.second.entity).unwrap();
    assert_eq!(
        ballot.resolve(&fixture.world, &policy, &[fixture.first, returned], weight),
        None
    );
    assert!(
        StatBudgetReselection::new(&fixture.world, &policy, &paid, &group, 4, true, |_| Some(5))
            .is_none()
    );
    assert!(
        StatBudgetReselection::new(
            &fixture.world,
            &policy,
            &paid,
            &CheckedGroup::Targets(Vec::new()),
            4,
            true,
            weight
        )
        .is_none()
    );
}
