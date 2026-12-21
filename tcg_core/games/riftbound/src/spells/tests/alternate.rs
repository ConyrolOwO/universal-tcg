use tcg_ir::vm::{
    ChoiceAnswer, ChoiceKind, PrefixInspection, PrefixRemainder, PrefixSelection, ResumePayload,
    SelectionVisibility,
};

use super::*;
use crate::resources::RuneDomain;

#[test]
#[ignore = "requires a signed V136 packet with Lightning Rush, such as the 522 candidate"]
fn v136_lightning_rush_from_trash_quotes_rainbow_and_keeps_the_paid_exit() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    for countered in [false, true] {
        let mut entry = match_entry(&pack);
        let zones = entry.zones;
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let b_hand = zones.owned(B, SeatZone::Hand).unwrap();
        let trash = zones.owned(A, SeatZone::Trash).unwrap();
        let b_trash = zones.owned(B, SeatZone::Trash).unwrap();
        let banish = zones.owned(A, SeatZone::Banish).unwrap();
        let chain = zones.owned(A, SeatZone::Chain).unwrap();
        let deck = zones.owned(A, SeatZone::Deck).unwrap();
        let from_hand = place(pack.body, &mut entry.world, "lightning-rush", A, hand);
        let source = place(pack.body, &mut entry.world, "lightning-rush", A, trash);
        let wrong_trash = place(pack.body, &mut entry.world, "lightning-rush", A, b_trash);
        let no_grant = place(pack.body, &mut entry.world, "progress-day", A, trash);
        let defy = place(pack.body, &mut entry.world, "defy", B, b_hand);
        let model = BoardModel::from_archive(pack.body).unwrap();
        let history = TurnHistory::from_pack(pack.body, 2).unwrap();
        let facts = BoardFacts::default();
        let board = model.spells(BoardServices {
            history: &history,
            facts: &facts,
            resources: None,
        });
        let runes = RuneRules::read(&pack, zones).unwrap();
        let rules = Spells::from_pack(pack.body, zones).unwrap();
        let mut pools = ResourcePools::default();
        let body = runes.power(RuneDomain::Body);
        pools.set(A, runes.energy(), 2).unwrap();
        pools.set(A, body, 1).unwrap();
        let b_funded = funded(pack.body);
        for resource in [runes.energy(), runes.power(RuneDomain::Calm)] {
            pools
                .set(B, resource, b_funded.amount(B, resource).unwrap())
                .unwrap();
        }
        let mut context = SpellContext {
            world: &mut entry.world,
            pools: &mut pools,
            rune_rules: &runes,
            board: &board,
        };
        let mut priority = Priority::<CastSpell>::new(A).unwrap();
        context.pools.set(A, body, 0).unwrap();
        assert!(
            rules
                .discover(&context, &priority, A)
                .unwrap()
                .options
                .iter()
                .all(|option| option.source != source)
        );
        context.pools.set(A, body, 1).unwrap();
        assert!(matches!(
            rules.cast(
                &mut context,
                &mut priority,
                SpellChoice {
                    actor: A,
                    source: wrong_trash,
                    targets: &[],
                    chain_target: None,
                }
            ),
            Err(SpellError::InvalidSource)
        ));
        let discovery = rules.discover(&context, &priority, A).unwrap();
        assert!(
            discovery
                .options
                .iter()
                .all(|option| option.source != wrong_trash && option.source != no_grant)
        );
        assert!(discovery.gaps.iter().all(|gap| gap.source != no_grant));
        let mut lightning = discovery
            .options
            .into_iter()
            .filter(|option| option.source == source || option.source == from_hand);
        let hand_option = lightning.next().unwrap();
        let flow_option = lightning.next().unwrap();
        assert!(lightning.next().is_none());
        assert_eq!(
            (hand_option.source, hand_option.origin),
            (from_hand, SpellOrigin::Hand)
        );
        assert_eq!((hand_option.energy, hand_option.power), (1, 0));
        assert_eq!(
            (
                flow_option.source,
                flow_option.origin,
                flow_option.timing,
                flow_option.energy,
                flow_option.power
            ),
            (source, SpellOrigin::Trash, Timing::Main, 2, 1)
        );
        let wrong = SpellOption {
            origin: SpellOrigin::Hand,
            ..flow_option
        };
        assert!(matches!(
            rules.begin_declaration(&context, &priority, wrong, DECLARATION),
            Err(SpellError::StaleDeclaration)
        ));
        let SpellDeclaration::Ready(declaration) = rules
            .begin_declaration(&context, &priority, flow_option, DECLARATION)
            .unwrap()
        else {
            panic!("the signed affordable Flow route needs no further selection");
        };
        let quoted = rules
            .quote(&mut context, &priority, declaration.choice())
            .unwrap();
        assert_eq!(quoted.spent_amount(A, body), 1);
        assert_eq!(quoted.spent_amount(A, runes.energy()), 2);
        assert_eq!(quoted.spent_amount(A, runes.wild()), 0);
        assert_eq!(context.pools.amount(A, body), Some(1));
        assert_eq!(context.world.locate(source.entity).unwrap().zone, trash);
        let id = rules
            .cast(&mut context, &mut priority, declaration.choice())
            .unwrap();
        let cast = priority.chain()[0].payload.clone();
        assert_eq!(cast.origin(), SpellOrigin::Trash);
        assert_eq!(cast.exit_replacement(), Some(banish));
        assert_eq!(cast.paid.receipt, quoted);
        assert_eq!(cast.paid.source.entity, source.entity);
        assert_eq!(context.world.locate(source.entity).unwrap().zone, chain);
        assert_eq!(priority.pass(A).unwrap(), Window::SpellPriority(B));
        if countered {
            let upper = rules
                .cast(
                    &mut context,
                    &mut priority,
                    SpellChoice {
                        actor: B,
                        source: defy,
                        targets: &[],
                        chain_target: Some(id),
                    },
                )
                .unwrap();
            assert_eq!(priority.pass(B).unwrap(), Window::SpellPriority(A));
            assert_eq!(priority.pass(A).unwrap(), Window::ReadyToResolve(upper));
            let item = priority.begin_resolution(upper).unwrap().payload.clone();
            let mut vm = rules
                .start_resolution(
                    &context,
                    &priority,
                    upper,
                    &item,
                    FizzlePolicy::KeepIndependentEffects,
                )
                .unwrap()
                .unwrap();
            let mut host = CounterHost {
                world: context.world,
                rules: &rules,
                priority: &mut priority,
                removed: None,
            };
            assert!(matches!(
                vm.advance(&mut host, 32).unwrap(),
                Progress::Complete(_)
            ));
            let (countered_id, moved) = host.removed.unwrap();
            assert_eq!(countered_id, id);
            assert_eq!(moved.entity, source.entity);
            assert_eq!(host.priority.chain().len(), 1);
            assert_eq!(host.priority.chain()[0].id, upper);
            priority.finish_resolution(upper).unwrap();
            rules.discard_resolved(context.world, &item).unwrap();
            assert_eq!(priority.finish_cleanup(upper).unwrap(), Window::Main(A));
        } else {
            assert_eq!(priority.pass(B).unwrap(), Window::ReadyToResolve(id));
            priority.begin_resolution(id).unwrap();
            let mut vm = rules
                .start_resolution(
                    &context,
                    &priority,
                    id,
                    &cast,
                    FizzlePolicy::KeepIndependentEffects,
                )
                .unwrap()
                .unwrap();
            let mut host = PrefixHost {
                pack: pack.body,
                world: context.world,
                deck,
                hand,
                trash,
                source: cast.paid.source,
            };
            let Progress::NeedChoice(ballot) = vm.advance(&mut host, 32).unwrap() else {
                panic!("the signed resolution must privately inspect before the move");
            };
            assert_eq!(ballot.request.player, A);
            assert!(matches!(
                ballot.request.kind,
                ChoiceKind::Entities {
                    min: 0,
                    max: 1,
                    visibility: SelectionVisibility::PrivateSearch,
                    ..
                },
            ));
            let answer = ChoiceAnswer::Entities(Vec::new());
            assert!(matches!(
                vm.resume(&mut host, ballot.ticket, B, &answer),
                Err(VmError::InvalidChoice),
            ));
            let resumed = vm.resume(&mut host, ballot.ticket, A, &answer).unwrap();
            if resumed == Progress::Running {
                assert!(matches!(
                    vm.advance(&mut host, 32).unwrap(),
                    Progress::Complete(_)
                ));
            } else {
                assert!(matches!(resumed, Progress::Complete(_)));
            }
            priority.finish_resolution(id).unwrap();
            let moved = rules
                .discard_resolved(context.world, &cast)
                .unwrap()
                .unwrap();
            assert_eq!(moved.entity, source.entity);
            assert_eq!(priority.finish_cleanup(id).unwrap(), Window::Main(A));
        }
        assert_eq!(context.world.locate(source.entity).unwrap().zone, banish);
        assert_eq!(context.world.locate(from_hand.entity).unwrap().zone, hand);
    }
}

#[test]
#[ignore = "requires the actual V136 Onslaught alternate grant at TCG_RIFTBOUND_SPELL_PACK"]
fn v136_onslaught_from_trash_keeps_its_own_target_and_energy_quote() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let mut entry = match_entry(&pack);
    let zones = entry.zones;
    let trash = zones.owned(A, SeatZone::Trash).unwrap();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let banish = zones.owned(A, SeatZone::Banish).unwrap();
    let source = place(pack.body, &mut entry.world, "onslaught", A, trash);
    let ally = place(pack.body, &mut entry.world, "navori-scout", A, base);
    let model = BoardModel::from_archive(pack.body).unwrap();
    let history = TurnHistory::from_pack(pack.body, 2).unwrap();
    let facts = BoardFacts::default();
    let board = model.spells(BoardServices {
        history: &history,
        facts: &facts,
        resources: None,
    });
    let runes = RuneRules::read(&pack, zones).unwrap();
    let rules = Spells::from_pack(pack.body, zones).unwrap();
    let mut pools = ResourcePools::default();
    pools.set(A, runes.energy(), 4).unwrap();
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
    assert_eq!(
        (option.origin, option.timing, option.energy, option.power),
        (SpellOrigin::Trash, Timing::Main, 4, 0)
    );
    let SpellDeclaration::Target(ballot) = rules
        .begin_declaration(&context, &priority, option, DECLARATION)
        .unwrap()
    else {
        panic!("Onslaught needs a target even with the alternate grant");
    };
    let mut observer = ObservationCache::new(A);
    observer
        .rebuild(context.world, Some(ballot.projection()), |_, _, _, _| None)
        .unwrap();
    let choices = observer.observe_view().candidates.unwrap();
    assert_eq!(choices.len(), 1);
    assert_eq!(
        observer.resolve_handle(context.world, choices[0].subject.unwrap()),
        Some(ally)
    );
    let prepared = rules
        .declare_target(
            &context,
            &priority,
            &ballot,
            &observer,
            A,
            SpellTargetResponse {
                request: DECLARATION,
                options: &[0],
            },
        )
        .unwrap();
    assert_eq!(context.pools.amount(A, runes.energy()), Some(4));
    let id = rules
        .cast(&mut context, &mut priority, prepared.choice())
        .unwrap();
    let item = priority.chain()[0].payload.clone();
    assert_eq!(item.paid.receipt.spent_amount(A, runes.energy()), 4);
    assert_eq!(item.paid.targets[0].objects, [ally]);
    priority.pass(A).unwrap();
    priority.pass(B).unwrap();
    priority.begin_resolution(id).unwrap();
    let mut vm = rules
        .start_resolution(
            &context,
            &priority,
            id,
            &item,
            FizzlePolicy::LoseItemIfAllTargetsFail,
        )
        .unwrap()
        .unwrap();
    let mut host = MightLog(None);
    assert!(matches!(
        vm.advance(&mut host, 32).unwrap(),
        Progress::Complete(_)
    ));
    assert_eq!(host.0, Some((ally, 6)));
    priority.finish_resolution(id).unwrap();
    rules.discard_resolved(context.world, &item).unwrap();
    assert_eq!(priority.finish_cleanup(id).unwrap(), Window::Main(A));
    assert_eq!(context.world.locate(source.entity).unwrap().zone, banish);
}

struct MightLog(Option<(EntityRef, i32)>);

impl ExprHost for MightLog {
    fn entities(&self) -> Vec<EntityRef> {
        Vec::new()
    }
}

impl VmHost for MightLog {
    fn emit(&mut self, _: Origin, intent: VmIntent) -> Result<HostStep<VmOutcome>, VmError> {
        let VmIntent::AddModifier {
            target,
            modifier: tcg_ir::vm::VmModifier::AddStat { amount, .. },
            ..
        } = intent
        else {
            panic!("expected Onslaught's signed Might addition")
        };
        assert!(self.0.replace((target, amount)).is_none());
        Ok(HostStep::Complete(VmOutcome {
            status: OutcomeStatus::Applied,
            actual_count: 1,
            excess: 0,
            destination: None,
            lki: None,
        }))
    }
}

struct PrefixHost<'a> {
    pack: &'a ArchivedGamePack,
    world: &'a mut WorldState,
    deck: ZoneId,
    hand: ZoneId,
    trash: ZoneId,
    source: EntityRef,
}

impl ExprHost for PrefixHost<'_> {
    fn entities(&self) -> Vec<EntityRef> {
        self.world
            .entities()
            .filter_map(|(id, _)| self.world.bind_entity(id))
            .collect()
    }

    fn zone(&self, kind: u32, owner: Option<SeatId>) -> Option<ZoneId> {
        (0..self.world.zone_count()).map(ZoneId).find(|&id| {
            self.world
                .zone(id)
                .is_some_and(|zone| zone.owner == owner && u32::from(zone.kind) == kind)
        })
    }
}

impl VmHost for PrefixHost<'_> {
    fn emit(&mut self, origin: Origin, intent: VmIntent) -> Result<HostStep<VmOutcome>, VmError> {
        assert_eq!(origin.source, self.source);
        let VmIntent::InspectPrefix {
            player,
            zone,
            max_count,
            selection,
            filter,
            selected_to,
            remainder,
        } = intent
        else {
            panic!("expected the signed private prefix effect")
        };
        assert_eq!(
            (player, zone, max_count, selected_to),
            (A, self.deck, 3, self.hand)
        );
        assert_eq!(selection, PrefixSelection::LookThenOptionalDrawOne);
        assert_eq!(remainder, PrefixRemainder::ToZone(self.trash));
        let prefix = PrefixInspection::capture(
            self.world, self.pack, player, zone, max_count, selection, &filter,
        )?
        .expect("fixture deck has a prefix");
        Ok(HostStep::NeedChoice {
            request: prefix
                .request()
                .expect("fixture prefix permits a private optional draw"),
            payload: prefix.payload(),
        })
    }

    fn resume_intent(
        &mut self,
        origin: Origin,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> Result<HostStep<VmOutcome>, VmError> {
        assert_eq!(origin.source, self.source);
        let resolved = PrefixInspection::from_payload(payload)
            .ok_or(VmError::InvalidChoice)?
            .resolve(self.world, Some(answer))?;
        assert!(resolved.selected.is_none() && !resolved.reveal_selected);
        assert_eq!(resolved.remainder.len(), 3);
        for card in resolved.remainder {
            let slot = self.world.members(self.trash).unwrap().len() as u16;
            self.world
                .move_entity(
                    card.entity,
                    Location {
                        zone: self.trash,
                        slot,
                    },
                    IncarnationChange::Advance,
                )
                .unwrap();
        }
        Ok(HostStep::Complete(VmOutcome {
            status: OutcomeStatus::Applied,
            actual_count: 0,
            excess: 0,
            destination: None,
            lki: None,
        }))
    }
}
