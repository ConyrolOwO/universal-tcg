use std::num::NonZeroU32;

use tcg_core::observation::ObservationCache;
use tcg_ir::{
    replacement_spec::TurnReplacement,
    vm::{HostStep, Origin, Progress, Vm, VmHost, VmIntent, VmOutcome},
};

use super::*;
use crate::{
    battlefield_effects::{
        BattlefieldEffects, DeathBatch, DeathProgress, DeathTurn, OrdinaryBattlefieldEffects,
        ReplacementKind,
    },
    board_view::{BoardFacts, BoardModel, BoardServices},
    combat_apply::CombatState,
    priority::Priority,
};

/// Recompute controller from the surviving incumbent so the test exercises
/// entry after the original condition has become false.
struct DeclaredField<'a, 'p> {
    model: &'a BoardModel<'p>,
    services: BoardServices<'a>,
    site: ZoneId,
    incumbent: EntityRef,
}

impl DeploymentState for DeclaredField<'_, '_> {
    fn expressions<'a>(&'a self, world: &'a WorldState) -> impl ExprHost + 'a {
        self.model.view(world, self.services)
    }

    fn battlefield_controller(&self, world: &WorldState, site: ZoneId) -> Option<SeatId> {
        (site == self.site
            && world
                .locate(self.incumbent.entity)
                .is_some_and(|placed| placed.zone == site)
            && world.resolve_entity(self.incumbent).is_some())
        .then_some(A)
    }
}

#[test]
#[ignore = "requires the signed V136 535 candidate at TCG_RIFTBOUND_DEPLOYMENT_PACK"]
fn v136_cruel_patron_retains_the_declared_field_after_a_paid_death_or_replacement() {
    let bytes = archived();
    let pack = read_pack(&bytes).unwrap();
    assert_eq!(pack.header.snapshot_id, SNAPSHOT);
    for replacement in [
        None,
        Some(ReplacementKind::Hourglass),
        Some(ReplacementKind::Banish),
    ] {
        let (mut world, zones, source) = directed(&pack, "cruel-patron", false, &["order-rune"; 4]);
        let base = owned(zones, A, SeatZone::Base);
        let hand = owned(zones, A, SeatZone::Hand);
        let trash = owned(zones, A, SeatZone::Trash);
        let banish = owned(zones, A, SeatZone::Banish);
        let rune_zone = owned(zones, A, SeatZone::Runes);
        let field = zones.fields[1];
        let other = world.members(base).unwrap()[0];
        world
            .move_entity(
                other,
                Location {
                    zone: banish,
                    slot: 0,
                },
                IncarnationChange::Advance,
            )
            .unwrap();
        let target = put(&mut world, pack.body, "combat-chef", A, field);
        let mut facts = BoardFacts::default();
        let history = TurnHistory::from_pack(pack.body, 2).unwrap();
        let model = BoardModel::from_archive(pack.body).unwrap();
        let effects = BattlefieldEffects::from_archive(pack.body, zones).unwrap();
        let mut registrations = Vec::new();
        let gear = replacement.map(|_| {
            let hourglass = put(&mut world, pack.body, "zhonya-s-hourglass", A, base);
            let chain = owned(zones, A, SeatZone::Chain);
            let smite = put(&mut world, pack.body, "smite", A, chain);
            let state = CombatState {
                world: &mut world,
                facts: &mut facts,
                model: &model,
                history: &history,
                pools: None,
            };
            apply_signed_smite(
                pack.body,
                &effects,
                state,
                smite,
                target,
                &mut registrations,
            );
            let slot = world.members(trash).unwrap().len() as u16;
            world
                .move_entity(
                    smite.entity,
                    Location { zone: trash, slot },
                    IncarnationChange::Advance,
                )
                .unwrap();
            hourglass
        });
        let order: Vec<_> = gear.into_iter().collect();
        let runes = RuneRules::read(&pack, zones).unwrap();
        let rules = Deployments::from_pack(pack.body, zones).unwrap();
        let mut pools = ResourcePools::default();
        let mut priority = Priority::<AnnouncedDeployment>::new(A).unwrap();
        let choice = DeploymentChoice {
            actor: A,
            source,
            destination: field,
            accelerate: false,
        };
        let request = NonZeroU32::new(9).unwrap();
        let pending_deploy = {
            let board = DeclaredField {
                model: &model,
                services: BoardServices {
                    history: &history,
                    facts: &facts,
                    resources: None,
                },
                site: field,
                incumbent: target,
            };
            let mut context = DeploymentContext {
                world: &mut world,
                pools: &mut pools,
                runes: &runes,
                board: &board,
            };
            let options = rules.options(&context, &priority, A);
            let option = options
                .iter()
                .find(|option| option.choice == choice)
                .unwrap();
            assert_eq!(
                (option.kind, option.timing, option.energy, option.power),
                (DeploymentKind::Unit, Timing::Main, 4, 0)
            );
            assert!(options.iter().all(|option| option.choice.source != source
                || option.choice.destination != zones.fields[0]));
            assert!(matches!(
                rules.announce(&mut context, &mut priority, choice),
                Err(DeploymentError::ObjectPaymentRequired)
            ));
            let ballot = rules
                .object_payment(&context, &priority, choice, request)
                .unwrap()
                .unwrap();
            let mut own = ObservationCache::new(A);
            let mut opposing = ObservationCache::new(B);
            for view in [&mut own, &mut opposing] {
                view.rebuild(context.world, Some(ballot.projection()), |_, _, _, _| None)
                    .unwrap();
            }
            assert!(opposing.observe_view().candidates.is_none());
            let candidates = own.observe_view().candidates.unwrap();
            assert_eq!(candidates.len(), 1);
            assert_eq!(
                own.resolve_handle(context.world, candidates[0].subject.unwrap()),
                Some(target)
            );
            assert!(matches!(
                rules.declare_deployment_object(
                    &context,
                    &priority,
                    &ballot,
                    &opposing,
                    DeploymentObjectResponse { request, option: 0 }
                ),
                Err(DeploymentError::InvalidObjectPayment)
            ));
            let ready = rules
                .declare_deployment_object(
                    &context,
                    &priority,
                    &ballot,
                    &own,
                    DeploymentObjectResponse { request, option: 0 },
                )
                .unwrap();
            assert_eq!((ready.choice(), ready.target()), (choice, target));
            assert!(
                context
                    .world
                    .members(rune_zone)
                    .unwrap()
                    .iter()
                    .all(|&rune| context.world.entity(rune).unwrap().orientation == READY)
            );
            let pending = rules
                .commit_deployment_object(&mut context, &priority, ready)
                .unwrap();
            assert_eq!((pending.choice(), pending.target()), (choice, target));
            assert!(priority.chain().is_empty());
            assert_eq!(context.world.locate(source.entity).unwrap().zone, hand);
            assert!(
                context
                    .world
                    .members(rune_zone)
                    .unwrap()
                    .iter()
                    .all(|&rune| context.world.entity(rune).unwrap().orientation == EXHAUSTED)
            );
            pending
        };
        let turn = DeathTurn {
            active: A,
            turn: 1,
            registrations: &registrations,
            hourglass_order: &order,
        };
        let mut state = CombatState {
            world: &mut world,
            facts: &mut facts,
            model: &model,
            history: &history,
            pools: Some(&pools),
        };
        let progress = effects
            .begin_deaths(
                &mut state,
                DeathBatch::Destroy {
                    actor: A,
                    source: Some(source),
                    cards: &[target],
                },
                turn,
                &OrdinaryBattlefieldEffects,
            )
            .unwrap();
        let deaths = match (replacement, progress) {
            (None, DeathProgress::Applied(receipt)) => receipt,
            (Some(replacement), DeathProgress::Awaiting(pending)) => {
                assert_eq!(pending.chooser(), A);
                assert_eq!(pending.options_for(A).len(), 2);
                assert!(pending.options_for(B).is_empty());
                assert!(priority.chain().is_empty());
                assert_eq!(state.world.locate(source.entity).unwrap().zone, hand);
                assert_eq!(state.world.locate(target.entity).unwrap().zone, field);
                let answer = pending
                    .options_for(A)
                    .iter()
                    .find(|choice| choice.kind == replacement)
                    .copied()
                    .unwrap();
                let DeathProgress::Applied(receipt) = effects
                    .resume_deaths(
                        &mut state,
                        turn,
                        &OrdinaryBattlefieldEffects,
                        &pending,
                        A,
                        answer,
                    )
                    .unwrap()
                else {
                    panic!("one V136 replacement completes this death");
                };
                assert_eq!(receipt.replacements[0].choice.kind, replacement);
                receipt
            }
            _ => panic!("unexpected Cruel Patron death step"),
        };
        let paid_to = match replacement {
            None => trash,
            Some(ReplacementKind::Hourglass | ReplacementKind::AttachedRecall) => base,
            Some(ReplacementKind::Banish) => banish,
            Some(_) => panic!("fixture has no elective legend replacement"),
        };
        assert_eq!(state.world.locate(target.entity).unwrap().zone, paid_to);
        if let Some(gear) = gear {
            assert_eq!(
                state.world.locate(gear.entity).unwrap().zone,
                if replacement == Some(ReplacementKind::Hourglass) {
                    trash
                } else {
                    base
                }
            );
        }
        let board = DeclaredField {
            model: &model,
            services: BoardServices {
                history: &history,
                facts: &facts,
                resources: None,
            },
            site: field,
            incumbent: target,
        };
        let mut context = DeploymentContext {
            world: &mut world,
            pools: &mut pools,
            runes: &runes,
            board: &board,
        };
        assert_eq!(
            context.board.battlefield_controller(context.world, field),
            None
        );
        assert!(context.world.members(field).unwrap().is_empty());
        let id = rules
            .complete_deployment_destroy(&mut context, &mut priority, &pending_deploy, &deaths)
            .unwrap();
        assert_eq!(priority.window(), Window::ReadyToResolve(id));
        assert!(
            rules
                .complete_deployment_destroy(&mut context, &mut priority, &pending_deploy, &deaths)
                .is_err()
        );
        let item = priority.begin_resolution(id).unwrap().payload.clone();
        assert_eq!(item.destination, field);
        assert_eq!(item.object_cost(), Some(target));
        assert!(item.paid.targets.is_empty());
        assert_eq!(item.paid.receipt.spent_amount(A, runes.energy()), 4);
        assert_eq!(
            item.paid.receipt.stages.last().unwrap(),
            &[tcg_core::play::PaymentFact::Objects {
                action: 0x22a,
                selected: vec![target],
            }]
        );
        let entered = rules
            .finish_entry(&mut context, &priority, id, &item)
            .unwrap();
        assert_eq!(
            (
                entered.object.entity,
                entered.destination,
                entered.orientation
            ),
            (source.entity, field, EXHAUSTED)
        );
        assert_eq!(context.world.members(field).unwrap(), &[source.entity]);
        priority.finish_resolution(id).unwrap();
        assert_eq!(priority.finish_cleanup(id).unwrap(), Window::Main(A));
    }
}

fn apply_signed_smite<'a, 'p>(
    pack: &'p ArchivedGamePack,
    effects: &BattlefieldEffects<'p>,
    state: CombatState<'a, 'p>,
    source: EntityRef,
    target: EntityRef,
    registrations: &mut Vec<TurnReplacement>,
) {
    let card = state.world.resolve_entity(source).unwrap().definition;
    let slots = &pack.cards[card.0 as usize].slots;
    let start = slots.start.to_native();
    let slot = (start..start + slots.len.to_native())
        .find(|&slot| {
            RuleProgram::new(pack, slot)
                .unwrap()
                .root()
                .is_some_and(|root| root.tag.to_native() == symbol_tag("resolve"))
        })
        .unwrap();
    let spec = read_play_spec(pack, card).unwrap().unwrap();
    let targets = TargetBindings::from([(spec.targets[0].bind.index, vec![target])]);
    let mut vm = Vm::new(
        pack,
        card,
        slot,
        Origin {
            actor: A,
            source,
            chain_item: None,
        },
        targets,
        Vec::new(),
    )
    .unwrap();
    let mut host = SmiteHost {
        effects,
        state,
        registrations,
    };
    assert!(matches!(
        vm.advance(&mut host, 32).unwrap(),
        Progress::Complete(_)
    ));
    let damage = pack_symbol(pack, "counter", "damage").unwrap();
    assert_eq!(host.state.view().counter(target, damage), Some(3));
    assert_eq!(host.registrations.len(), 1);
}

struct SmiteHost<'a, 'p> {
    effects: &'a BattlefieldEffects<'p>,
    state: CombatState<'a, 'p>,
    registrations: &'a mut Vec<TurnReplacement>,
}

impl ExprHost for SmiteHost<'_, '_> {
    fn entities(&self) -> Vec<EntityRef> {
        self.state.view().entities()
    }

    fn has_card_type(&self, entity: EntityRef, kind: u32) -> Option<bool> {
        self.state.view().has_card_type(entity, kind)
    }

    fn entity_zone(&self, entity: EntityRef) -> Option<ZoneId> {
        self.state.view().entity_zone(entity)
    }

    fn zone_kind(&self, zone: ZoneId) -> Option<u32> {
        self.state.view().zone_kind(zone)
    }
}

impl VmHost for SmiteHost<'_, '_> {
    fn emit(&mut self, origin: Origin, intent: VmIntent) -> Result<HostStep<VmOutcome>, VmError> {
        match intent {
            VmIntent::RegisterTurnReplacement(registration) => {
                self.registrations.push(registration.bind(origin, 1));
                Ok(HostStep::Complete(VmOutcome {
                    status: tcg_ir::vm::OutcomeStatus::Applied,
                    actual_count: 1,
                    excess: 0,
                    destination: None,
                    lki: None,
                }))
            }
            other => {
                let damage = self
                    .effects
                    .apply(
                        &mut self.state,
                        origin.actor,
                        &other,
                        &OrdinaryBattlefieldEffects,
                    )
                    .map_err(|error| VmError::HostFailure(error.to_string()))?;
                Ok(HostStep::Complete(damage.vm_outcome()))
            }
        }
    }
}
