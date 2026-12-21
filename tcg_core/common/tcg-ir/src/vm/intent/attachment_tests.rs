use tcg_core::{EntityId, EntityRef, Incarnation, SeatId, ZoneId};
use tcg_pack::{CardDefId, CellValue, SchemaSymbol, SlotKind, read_pack};

use crate::{
    eval::{EvalContext, ExprHost},
    vm::{
        Bindings, HostStep, Origin, OutcomeStatus, Progress, TargetBindings, Vm, VmError, VmHost,
        VmOutcome,
        tests::{Body, packed},
    },
};

use super::{AttachmentEligibility, VmIntent};

struct Host {
    live: Vec<(EntityRef, u32, SeatId)>,
    edge: Option<(u32, EntityRef, EntityRef)>,
    request: Option<(Origin, VmIntent)>,
}

impl ExprHost for Host {
    fn entities(&self) -> Vec<EntityRef> {
        self.live.iter().map(|&(item, _, _)| item).collect()
    }

    fn entity_zone(&self, entity: EntityRef) -> Option<ZoneId> {
        self.live
            .iter()
            .any(|&(item, _, _)| item == entity)
            .then_some(ZoneId(0))
    }

    fn has_card_type(&self, entity: EntityRef, kind: u32) -> Option<bool> {
        self.live
            .iter()
            .find(|&&(item, _, _)| item == entity)
            .map(|&(_, actual, _)| actual == kind)
    }

    fn controller(&self, entity: EntityRef) -> Option<SeatId> {
        self.live
            .iter()
            .find(|&&(item, _, _)| item == entity)
            .map(|&(_, _, controller)| controller)
    }

    fn related(&self, relation: u32, source: EntityRef, host: EntityRef) -> Option<bool> {
        Some(self.edge == Some((relation, source, host)))
    }
}

impl VmHost for Host {
    fn emit(&mut self, origin: Origin, intent: VmIntent) -> Result<HostStep<VmOutcome>, VmError> {
        let VmIntent::Attach {
            relation,
            attachment,
            host,
            eligibility,
        } = intent
        else {
            return Err(VmError::HostFailure(
                "expected one attachment request".into(),
            ));
        };
        assert!(self.request.replace((origin, intent)).is_none());
        let applied = eligibility == AttachmentEligibility::Eligible;
        if applied {
            self.edge = Some((relation, attachment, host));
        }
        Ok(HostStep::Complete(VmOutcome {
            status: if applied {
                OutcomeStatus::Applied
            } else {
                OutcomeStatus::Fizzled
            },
            actual_count: i32::from(applied),
            excess: 0,
            destination: None,
            lki: None,
        }))
    }
}

#[test]
fn attachment_intent_rechecks_both_incarnations_and_the_captured_controller() {
    let mut body = Body::default();
    let source = body.node("self", &[]);
    let target = body.node("target", &[("bind", CellValue::String(1))]);
    let actor = body.node("actor", &[]);
    let source_kind = body.node("card_type", &[("card_type", CellValue::Symbol(1))]);
    let target_kind = body.node("card_type", &[("card_type", CellValue::Symbol(2))]);
    let controlled = body.node("controlled_by", &[("player", actor)]);
    let filters = body.list([target_kind, controlled]);
    let target_filter = body.node("all", &[("filters", filters)]);
    let CellValue::Node(links) = body.node(
        "related_from",
        &[("relation", CellValue::Symbol(0)), ("entity", source)],
    ) else {
        unreachable!();
    };
    let intent = body.node(
        "attach",
        &[
            ("relation", CellValue::Symbol(0)),
            ("attachment", source),
            ("host", target),
            ("attachment_filter", source_kind),
            ("host_filter", target_filter),
        ],
    );
    let emit = body.instruction(
        crate::Opcode::EmitIntent,
        &[("intent", intent), ("bind", CellValue::Null)],
    );
    let root = body.root([emit]);
    let bytes = packed(
        vec![(body, root, SlotKind::Effect, None)],
        &[
            "fixture",
            "recipient",
            "relation",
            "mounted",
            "card_type",
            "component",
            "carrier",
        ],
        [(2, 3, 19), (4, 5, 8), (4, 6, 9)]
            .map(|(kind, name, id)| SchemaSymbol {
                kind,
                name,
                id,
                arg_kinds: Vec::new(),
            })
            .to_vec(),
    );
    let pack = read_pack(&bytes).unwrap().body;
    let [source, target, previous] = [1, 2, 3].map(|id| EntityRef {
        entity: EntityId(id),
        incarnation: Incarnation(5),
    });
    let actor = SeatId::default();
    let other = SeatId::new(1).unwrap();
    let refreshed = |entity| EntityRef {
        incarnation: Incarnation(6),
        ..entity
    };
    let origin = Origin {
        actor,
        source,
        chain_item: Some(1),
    };
    for (current_source, current_target, controller, expected) in [
        (source, target, actor, AttachmentEligibility::Eligible),
        (
            source,
            target,
            other,
            AttachmentEligibility::HostInvalidated,
        ),
        (
            source,
            refreshed(target),
            actor,
            AttachmentEligibility::HostInvalidated,
        ),
        (
            refreshed(source),
            target,
            actor,
            AttachmentEligibility::AttachmentUnavailable,
        ),
        (
            refreshed(source),
            refreshed(target),
            actor,
            AttachmentEligibility::HostInvalidated,
        ),
    ] {
        let initial = Some((19, source, previous));
        let mut host = Host {
            live: vec![
                (current_source, 8, other),
                (current_target, 9, controller),
                (previous, 9, actor),
            ],
            edge: initial,
            request: None,
        };
        let targets = TargetBindings::from([(1, vec![target])]);
        let mut vm = Vm::new(pack, CardDefId(0), 0, origin, targets.clone(), Vec::new()).unwrap();
        assert_eq!(vm.advance(&mut host, 16).unwrap(), Progress::Complete(None));
        assert_eq!(
            host.request,
            Some((
                origin,
                VmIntent::Attach {
                    relation: 19,
                    attachment: source,
                    host: target,
                    eligibility: expected
                }
            ))
        );
        if expected == AttachmentEligibility::Eligible {
            assert_eq!(host.edge, Some((19, source, target)));
            let context = EvalContext {
                program: crate::RuleProgram::new(pack, 0).unwrap(),
                pack,
                host: &host,
                registers: &Bindings::default(),
                inputs: &Bindings::default(),
                targets: &targets,
                actor,
                source,
            };
            assert!(context.filter(links, target).unwrap());
            assert!(!context.filter(links, previous).unwrap());
        } else {
            assert_eq!(host.edge, initial);
        }
    }
}
