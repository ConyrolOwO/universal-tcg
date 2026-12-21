use tcg_core::{
    derived::{LayerDuration, LayerOp, LayerPredicate, LayerRule},
    play::PaymentFact,
};
use tcg_ir::vm::Orientation;

use super::*;
use crate::{
    battlefield_effects::{
        BattlefieldEffects, DeathBatch, DeathProgress, DeathTurn, OrdinaryBattlefieldEffects,
    },
    combat_apply::CombatState,
    turn::EXHAUSTED,
};

fn pick_object(
    rules: &Spells<'_>,
    context: &SpellContext<'_, impl SpellState>,
    priority: &Priority<CastSpell>,
    source: EntityRef,
    selection: PaidSpellObject,
) -> PreparedObjectSpell {
    let actor = priority.window().seat().unwrap();
    let option = rules
        .discover(context, priority, actor)
        .unwrap()
        .options
        .into_iter()
        .find(|option| option.source == source)
        .unwrap();
    assert_eq!(
        (option.energy, option.power, option.timing),
        (1, 0, Timing::Reaction)
    );
    let SpellDeclaration::ObjectCost(ballot) = rules
        .begin_declaration(context, priority, option, DECLARATION)
        .unwrap()
    else {
        panic!("the signed play has a mandatory object cost");
    };
    assert_eq!(ballot.action(), selection.action);
    let opponent = if actor == A { B } else { A };
    let mut observers = [
        ObservationCache::new(actor),
        ObservationCache::new(opponent),
    ];
    for observer in &mut observers {
        observer
            .rebuild(context.world, Some(ballot.projection()), |_, _, _, _| None)
            .unwrap();
    }
    assert!(observers[1].observe_view().candidates.is_none());
    let view = observers[0].observe_view();
    assert_eq!(view.choice_schema, Some(ChoiceSchema::Option));
    let choices = view.candidates.unwrap();
    assert_eq!(choices.len(), 1);
    assert_eq!(choices[0].aux, selection.action as u16);
    assert_eq!(
        observers[0].resolve_handle(context.world, choices[0].subject.unwrap()),
        Some(selection.object)
    );
    let reply = || SpellObjectResponse {
        request: DECLARATION,
        option: 0,
    };
    let next = NonZeroU32::new(10).unwrap();
    assert!(matches!(
        rules.declare_spell_object(context, priority, &ballot, &observers[1], reply(), next),
        Err(SpellError::WrongTargetSeat)
    ));
    let SpellDeclaration::ObjectReady(ready) = rules
        .declare_spell_object(context, priority, &ballot, &observers[0], reply(), next)
        .unwrap()
    else {
        panic!("the fixture needs no extra resource activation");
    };
    assert_eq!(ready.chosen_object(), selection);
    ready
}

#[test]
#[ignore = "requires a signed V136 packet with the additional spell costs"]
fn v136_life_from_stone_exhausts_its_own_unit_before_response_priority() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let mut entry = match_entry(&pack);
    let zones = entry.zones;
    let hand = zones.owned(B, SeatZone::Hand).unwrap();
    let base = zones.owned(B, SeatZone::Base).unwrap();
    let own = place(pack.body, &mut entry.world, "navori-scout", B, base);
    let exhausted = place(pack.body, &mut entry.world, "veteran-poro", B, base);
    entry
        .world
        .set_orientation(exhausted.entity, EXHAUSTED)
        .unwrap();
    place(
        pack.body,
        &mut entry.world,
        "laurent-bladekeeper",
        A,
        zones.owned(A, SeatZone::Base).unwrap(),
    );
    let source = place(pack.body, &mut entry.world, "life-from-stone", B, hand);
    let progress = place(
        pack.body,
        &mut entry.world,
        "progress-day",
        A,
        zones.owned(A, SeatZone::Hand).unwrap(),
    );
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
    let mut pools = funded(pack.body);
    pools.set(B, runes.energy(), 1).unwrap();
    let mut context = SpellContext {
        world: &mut entry.world,
        pools: &mut pools,
        rune_rules: &runes,
        board: &board,
    };
    let mut priority = Priority::<CastSpell>::new(A).unwrap();
    let lower = rules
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
    assert!(matches!(
        rules.cast(
            &mut context,
            &mut priority,
            SpellChoice {
                actor: B,
                source,
                targets: &[],
                chain_target: None,
            }
        ),
        Err(SpellError::NeedsRule(SpellGapReason::Declaration))
    ));
    let selection = PaidSpellObject {
        object: own,
        action: SpellObjectAction::Exhaust,
    };
    let prepared = pick_object(&rules, &context, &priority, source, selection);
    assert_eq!(
        context.world.resolve_entity(own).unwrap().orientation,
        READY
    );
    assert_eq!(context.pools.amount(B, runes.energy()), Some(1));
    let SpellObjectPayment::Spell(id) = rules
        .commit_object_spell(&mut context, &mut priority, prepared)
        .unwrap()
    else {
        panic!("exhaust pays inside the native announcement");
    };
    assert_eq!(
        context.world.resolve_entity(own).unwrap().orientation,
        EXHAUSTED
    );
    assert_eq!(context.world.locate(own.entity).unwrap().zone, base);
    assert_eq!(priority.window(), Window::SpellPriority(B));
    assert_eq!(
        priority
            .chain()
            .iter()
            .map(|entry| entry.id)
            .collect::<Vec<_>>(),
        [lower, id]
    );
    let item = priority.chain()[1].payload.clone();
    assert_object_receipt(&item, selection, B, runes.energy());
    priority.pass(B).unwrap();
    assert_eq!(priority.pass(A).unwrap(), Window::ReadyToResolve(id));
    priority.begin_resolution(id).unwrap();
    assert_draw_then_channel(&rules, &context, &priority, id, &item, zones, 1);
}

#[test]
#[ignore = "requires a signed V136 packet with Sacrifice and Zhonya's Hourglass"]
fn v136_sacrifice_checks_live_might_and_finishes_real_destroy_or_replacement() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    for (protected, flow) in [(false, false), (true, false), (false, true)] {
        let mut entry = match_entry(&pack);
        let zones = entry.zones;
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let trash = zones.owned(A, SeatZone::Trash).unwrap();
        let ally = place(pack.body, &mut entry.world, "laurent-bladekeeper", A, base);
        let weak = place(pack.body, &mut entry.world, "navori-scout", A, base);
        let enemy = place(
            pack.body,
            &mut entry.world,
            "navori-scout",
            B,
            zones.fields[0],
        );
        let origin = if flow { trash } else { hand };
        let source = place(pack.body, &mut entry.world, "sacrifice", A, origin);
        let gear: Vec<_> = (0..usize::from(protected) * 2)
            .map(|_| place(pack.body, &mut entry.world, "zhonya-s-hourglass", A, base))
            .collect();
        let model = BoardModel::from_archive(pack.body).unwrap();
        let index = pack_symbol(pack.body, "stat", "might").unwrap() as u8;
        let layer = pack_symbol(pack.body, "layer", "set_might").unwrap() as u8;
        let set = |target, value| LayerRule {
            layer,
            timestamp: 0,
            source: None,
            duration: LayerDuration::Ongoing,
            predicate: LayerPredicate::Entity(target),
            operation: LayerOp::SetStat { index, value },
        };
        model
            .replace_rules(vec![set(ally, 4), set(weak, 4), set(enemy, 6)])
            .unwrap();
        let history = TurnHistory::from_pack(pack.body, 2).unwrap();
        let mut facts = BoardFacts::default();
        if flow {
            facts.temporary_flow.insert((A, source));
        }
        let runes = RuneRules::read(&pack, zones).unwrap();
        let rules = Spells::from_pack(pack.body, zones).unwrap();
        let mut pools = ResourcePools::default();
        pools.set(A, runes.energy(), 1).unwrap();
        let mut priority = Priority::<CastSpell>::new(A).unwrap();
        let selection = PaidSpellObject {
            object: ally,
            action: SpellObjectAction::Destroy,
        };

        let pending_spell = {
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
            assert!(
                rules
                    .discover(&context, &priority, A)
                    .unwrap()
                    .options
                    .iter()
                    .all(|option| option.source != source)
            );
            model
                .replace_rules(vec![set(ally, 5), set(weak, 4), set(enemy, 6)])
                .unwrap();
            let prepared = pick_object(&rules, &context, &priority, source, selection);
            assert_eq!(context.pools.amount(A, runes.energy()), Some(1));
            let SpellObjectPayment::Destroy(pending) = rules
                .commit_object_spell(&mut context, &mut priority, prepared)
                .unwrap()
            else {
                panic!("Sacrifice waits for the signed death continuation");
            };
            assert_eq!(context.pools.amount(A, runes.energy()), Some(0));
            assert_eq!(context.world.locate(source.entity).unwrap().zone, origin);
            assert!(priority.chain().is_empty());
            pending
        };
        let effects = BattlefieldEffects::from_archive(pack.body, zones).unwrap();
        let mut state = CombatState {
            world: &mut entry.world,
            facts: &mut facts,
            model: &model,
            history: &history,
            pools: Some(&pools),
        };
        let turn = DeathTurn {
            active: A,
            turn: 1,
            registrations: &[],
            hourglass_order: &gear,
        };
        let batch = DeathBatch::Destroy {
            actor: pending_spell.option().actor,
            source: Some(pending_spell.option().source),
            cards: &[pending_spell.target()],
        };
        let progress = effects
            .begin_deaths(&mut state, batch, turn, &OrdinaryBattlefieldEffects)
            .unwrap();
        let receipt = match progress {
            DeathProgress::Applied(receipt) if !protected => receipt,
            DeathProgress::Awaiting(replacement) if protected => {
                assert_eq!(replacement.chooser(), A);
                assert_eq!(replacement.options_for(A).len(), 2);
                assert!(replacement.options_for(B).is_empty());
                assert_eq!(state.world.locate(ally.entity).unwrap().zone, base);
                assert_eq!(state.world.locate(source.entity).unwrap().zone, origin);
                assert!(priority.chain().is_empty());
                let choice = replacement.options_for(A)[0];
                let DeathProgress::Applied(receipt) = effects
                    .resume_deaths(
                        &mut state,
                        turn,
                        &OrdinaryBattlefieldEffects,
                        &replacement,
                        A,
                        choice,
                    )
                    .unwrap()
                else {
                    panic!("one selected Hourglass settles the mandatory death replacement");
                };
                assert_eq!(receipt.replacements[0].choice.target, ally);
                assert_eq!(
                    state.world.locate(choice.source.entity).unwrap().zone,
                    trash
                );
                assert_eq!(
                    state.world.resolve_entity(ally).unwrap().orientation,
                    EXHAUSTED
                );
                receipt
            }
            _ => panic!("unexpected native Sacrifice death outcome"),
        };
        assert_eq!(
            state.world.locate(ally.entity).unwrap().zone,
            if protected { base } else { trash }
        );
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
        let id = rules
            .complete_spell_destroy(&mut context, &mut priority, &pending_spell, &receipt)
            .unwrap();
        assert!(matches!(
            rules.complete_spell_destroy(&mut context, &mut priority, &pending_spell, &receipt),
            Err(SpellError::StaleDeclaration)
        ));
        assert_eq!(priority.window(), Window::SpellPriority(A));
        assert_eq!(priority.chain().len(), 1);
        let item = priority.chain()[0].payload.clone();
        assert_eq!(
            item.origin(),
            if flow {
                SpellOrigin::Trash
            } else {
                SpellOrigin::Hand
            }
        );
        assert_eq!(context.pools.amount(A, runes.energy()), Some(0));
        assert_object_receipt(&item, selection, A, runes.energy());
        priority.pass(A).unwrap();
        priority.pass(B).unwrap();
        priority.begin_resolution(id).unwrap();
        assert_draw_then_channel(&rules, &context, &priority, id, &item, zones, 2);
        let exited = rules
            .discard_resolved(context.world, &item)
            .unwrap()
            .unwrap();
        let exit = if flow {
            zones.owned(A, SeatZone::Banish).unwrap()
        } else {
            trash
        };
        assert_eq!(context.world.locate(exited.entity).unwrap().zone, exit);
    }
}

fn assert_object_receipt(
    item: &CastSpell,
    cost: PaidSpellObject,
    actor: SeatId,
    energy: ResourceId,
) {
    assert_eq!(item.object_cost(), Some(cost));
    assert!(item.paid.targets.is_empty());
    let [printed, object] = &item.paid.receipt.stages[..] else {
        panic!("the printed resources precede the elected board object");
    };
    assert_eq!(
        printed,
        &[PaymentFact::Spent {
            payer: actor,
            resource: energy,
            amount: 1
        }]
    );
    assert_eq!(object, &[cost.payment_fact()]);
}

#[test]
#[ignore = "requires the signed V136 Life from Stone and Scorn of the Moon"]
fn v136_life_from_stone_locks_the_unit_before_a_scoped_resource_prompt() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let mut entry = match_entry(&pack);
    let zones = entry.zones;
    let legend = super::scoped::put_legend(&mut entry, pack.body, A, "scorn-of-the-moon");
    let life = place(
        pack.body,
        &mut entry.world,
        "life-from-stone",
        A,
        zones.owned(A, SeatZone::Hand).unwrap(),
    );
    let ally = place(
        pack.body,
        &mut entry.world,
        "navori-scout",
        A,
        zones.fields[0],
    );
    let history = TurnHistory::from_pack(pack.body, 2).unwrap();
    let facts = BoardFacts::default();
    let model = BoardModel::from_archive(pack.body).unwrap();
    let board = model.spells(BoardServices {
        history: &history,
        facts: &facts,
        resources: None,
    });
    let runes = RuneRules::read(&pack, zones).unwrap();
    let spells = Spells::from_pack(pack.body, zones).unwrap();
    let mut priority = Priority::<CastSpell>::new(A).unwrap();
    priority.open_showdown(zones.fields[0], A, false).unwrap();
    let mut pools = ResourcePools::default();
    let mut context = SpellContext {
        world: &mut entry.world,
        pools: &mut pools,
        rune_rules: &runes,
        board: &board,
    };
    let action = spells
        .discover(&context, &priority, A)
        .unwrap()
        .options
        .into_iter()
        .find(|option| option.source == life)
        .unwrap();
    let continuation = |id| NonZeroU32::new(id).unwrap();
    let SpellDeclaration::ObjectCost(object) = spells
        .begin_declaration(&context, &priority, action, DECLARATION)
        .unwrap()
    else {
        panic!("the verified unit choice precedes resource payment");
    };
    let mut cache = ObservationCache::new(A);
    cache
        .rebuild(context.world, Some(object.projection()), |_, _, _, _| None)
        .unwrap();
    let SpellDeclaration::Resources(payment) = spells
        .declare_spell_object(
            &context,
            &priority,
            &object,
            &cache,
            SpellObjectResponse {
                request: DECLARATION,
                option: 0,
            },
            continuation(10),
        )
        .unwrap()
    else {
        panic!("Scorn supplies the required Showdown Energy");
    };
    assert_eq!(
        context.world.resolve_entity(ally).unwrap().orientation,
        READY
    );
    cache
        .rebuild(context.world, Some(payment.projection()), |_, _, _, _| None)
        .unwrap();
    let SpellResourceSelection::Activate(ability) = spells
        .submit_spell_resource_choice(
            &context,
            &priority,
            &payment,
            &cache,
            SpellResourceResponse {
                request: continuation(10),
                option: 0,
            },
            continuation(11),
        )
        .unwrap()
    else {
        panic!("with no regular Energy the next step must activate Scorn");
    };
    assert_eq!(ability.source, legend);
    let added = spells
        .commit_spell_resource(&mut context, &mut priority, &payment, ability)
        .unwrap();
    assert_eq!(
        context.world.resolve_entity(ally).unwrap().orientation,
        READY
    );
    let payment = spells
        .refresh_spell_resources(&context, &priority, &payment, continuation(11))
        .unwrap();
    assert_eq!(payment.options_for(A), [SpellResourceOption::Continue]);
    cache
        .rebuild(context.world, Some(payment.projection()), |_, _, _, _| None)
        .unwrap();
    let SpellResourceSelection::Continue(declaration) = spells
        .submit_spell_resource_choice(
            &context,
            &priority,
            &payment,
            &cache,
            SpellResourceResponse {
                request: continuation(11),
                option: 0,
            },
            continuation(12),
        )
        .unwrap()
    else {
        panic!("resuming payment keeps the elected unit");
    };
    let SpellDeclaration::ObjectReady(prepared) = *declaration else {
        panic!("resuming payment keeps the elected unit");
    };
    let SpellObjectPayment::Spell(_) = spells
        .commit_object_spell(&mut context, &mut priority, prepared)
        .unwrap()
    else {
        panic!("the paid exhaust must announce");
    };
    let selection = PaidSpellObject {
        object: ally,
        action: SpellObjectAction::Exhaust,
    };
    assert_object_receipt(&priority.chain()[0].payload, selection, A, added.resource);
    assert_eq!(
        context.world.resolve_entity(ally).unwrap().orientation,
        EXHAUSTED
    );
}

fn assert_draw_then_channel(
    rules: &Spells<'_>,
    context: &SpellContext<'_, impl SpellState>,
    priority: &Priority<CastSpell>,
    id: ChainId,
    item: &CastSpell,
    zones: Zones,
    draws: i32,
) {
    let actor = item.paid.actor;
    let board = context.board.expressions(context.world);
    let mut vm = rules
        .start_resolution(
            context,
            priority,
            id,
            item,
            FizzlePolicy::KeepIndependentEffects,
        )
        .unwrap()
        .unwrap();
    let mut host = DrawAndChannel {
        board,
        intents: Vec::new(),
    };
    assert!(matches!(
        vm.advance(&mut host, 64).unwrap(),
        Progress::Complete(_)
    ));
    assert!(
        matches!(
            &host.intents[..],
            [VmIntent::Draw { player, count }, VmIntent::MovePrefix {
                player: channel, from, to, count: 1, orientation: Orientation::Exhausted
            }] if (*player, *count, *channel) == (actor, draws, actor)
                && Some(*from) == zones.owned(actor, SeatZone::RuneDeck)
                && Some(*to) == zones.owned(actor, SeatZone::Runes)
        ),
        "signed body delivered {:?}",
        host.intents
    );
}

struct DrawAndChannel<B> {
    board: B,
    intents: Vec<VmIntent>,
}

impl<B: ExprHost> ExprHost for DrawAndChannel<B> {
    fn entities(&self) -> Vec<EntityRef> {
        self.board.entities()
    }

    fn zone(&self, kind: u32, owner: Option<SeatId>) -> Option<ZoneId> {
        self.board.zone(kind, owner)
    }
}

impl<B: ExprHost> VmHost for DrawAndChannel<B> {
    fn emit(&mut self, _: Origin, intent: VmIntent) -> Result<HostStep<VmOutcome>, VmError> {
        self.intents.push(intent);
        Ok(HostStep::Complete(VmOutcome {
            status: OutcomeStatus::Applied,
            actual_count: 1,
            excess: 0,
            destination: None,
            lki: None,
        }))
    }
}
