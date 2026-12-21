use tcg_core::WorldState;
use tcg_pack::game_pack::{
    BytecodePool, CardDef, CellValue, ExprNode, ExprNodePool, GamePack, InstructionWord,
    OperandCell, PackBytes, PackIdentity, PayloadTag, SchemaArgKind, SchemaSymbol, SlotDef,
    SlotKind, SlotStatus, Span, encode_pack, read_pack,
};

use super::*;

#[derive(Default)]
pub(super) struct Body {
    instructions: Vec<InstructionWord>,
    nodes: Vec<ExprNode>,
    cells: Vec<OperandCell>,
}

impl Body {
    fn fields(&mut self, fields: impl IntoIterator<Item = (u32, CellValue)>) -> Span {
        let start = self.cells.len() as u32;
        self.cells.extend(
            fields
                .into_iter()
                .map(|(key, value)| OperandCell { key, value }),
        );
        Span {
            start,
            len: self.cells.len() as u32 - start,
        }
    }

    pub(super) fn list(&mut self, items: impl IntoIterator<Item = CellValue>) -> CellValue {
        CellValue::List(self.fields(items.into_iter().map(|item| (0, item))))
    }

    pub(super) fn node(&mut self, tag: &str, fields: &[(&str, CellValue)]) -> CellValue {
        let fields = self.fields(
            fields
                .iter()
                .map(|(name, value)| (symbol_tag(name), *value)),
        );
        let index = self.nodes.len() as u32;
        self.nodes.push(ExprNode {
            tag: symbol_tag(tag),
            fields,
        });
        CellValue::Node(index)
    }

    pub(super) fn instruction(
        &mut self,
        opcode: Opcode,
        fields: &[(&str, CellValue)],
    ) -> CellValue {
        let fields = self.fields(
            fields
                .iter()
                .map(|(name, value)| (symbol_tag(name), *value)),
        );
        let index = self.instructions.len() as u32;
        self.instructions.push(InstructionWord {
            opcode: opcode as u16,
            fields,
        });
        CellValue::Instruction(index)
    }

    pub(super) fn constant(&mut self, value: i64) -> CellValue {
        self.node("constant", &[("value", CellValue::Int(value))])
    }

    pub(super) fn root(&mut self, body: impl IntoIterator<Item = CellValue>) -> u32 {
        let body = self.list(body);
        let CellValue::Node(root) = self.node("resolve", &[("body", body)]) else {
            unreachable!()
        };
        root
    }
}

pub(super) fn packed(
    parts: Vec<(Body, u32, SlotKind, Option<u32>)>,
    strings: &[&str],
    symbols: Vec<SchemaSymbol>,
) -> PackBytes {
    let slot_count = parts.len() as u32;
    let mut pack = GamePack {
        cards: vec![CardDef {
            card_id: 0,
            name: 0,
            name_key: 0,
            layout: 0,
            gameplay_sha256: [0; 32],
            payload_schema: 0,
            payload_root: 0,
            payload: ExprNodePool {
                nodes: vec![ExprNode {
                    tag: PayloadTag::Object as u32,
                    fields: Span::default(),
                }],
                operands: Vec::new(),
            },
            base_stats: Vec::new(),
            keyword_mask: Vec::new(),
            card_type_mask: Vec::new(),
            play_slot: None,
            slots: Span {
                start: 0,
                len: slot_count,
            },
        }],
        strings: strings.iter().map(|value| value.to_string()).collect(),
        bytecode: BytecodePool::default(),
        ..GamePack::default()
    };
    pack.schema.symbols = symbols;
    for (part, root, kind, binding) in parts {
        pack.bytecode.slots.push(SlotDef {
            name: binding.unwrap_or(0),
            kind,
            binding,
            status: SlotStatus::Executable,
            root: Some(root),
            instructions: Span {
                start: pack.bytecode.instructions.len() as u32,
                len: part.instructions.len() as u32,
            },
            nodes: Span {
                start: pack.expressions.nodes.len() as u32,
                len: part.nodes.len() as u32,
            },
            operands: Span {
                start: pack.expressions.operands.len() as u32,
                len: part.cells.len() as u32,
            },
        });
        pack.bytecode.instructions.extend(part.instructions);
        pack.expressions.nodes.extend(part.nodes);
        pack.expressions.operands.extend(part.cells);
    }
    encode_pack(
        &PackIdentity {
            game_id: "fixture".into(),
            snapshot_id: "fixture-snapshot".into(),
            ir_abi_version: 1,
            dialect_abi_version: 1,
        },
        &pack,
    )
    .unwrap()
}

fn entity(world: &mut WorldState, zone: ZoneId, slot: u16) -> EntityRef {
    let id = world
        .add_entity(
            tcg_core::EntityState::default(),
            tcg_core::Location { zone, slot },
        )
        .unwrap();
    world.bind_entity(id).unwrap()
}

fn choice(progress: Progress) -> Ballot {
    match progress {
        Progress::NeedChoice(ballot) => ballot,
        other => panic!("expected a ballot, received {other:?}"),
    }
}

fn draw(body: &mut Body, amount: CellValue) -> CellValue {
    let actor = body.node("actor", &[]);
    let draw = body.node("draw", &[("player", actor), ("count", amount)]);
    body.instruction(
        Opcode::EmitIntent,
        &[("intent", draw), ("bind", CellValue::Null)],
    )
}

fn selection_pack(ordered: bool) -> PackBytes {
    const PICKED: CellValue = CellValue::String(1);
    const MEMBER: CellValue = CellValue::String(2);
    const VICTIM: CellValue = CellValue::String(3);
    const OUTCOME: CellValue = CellValue::String(4);
    const RETURNED: CellValue = CellValue::String(5);
    const CALLEE: CellValue = CellValue::String(6);

    let mut effect = Body::default();
    let actor = effect.node("actor", &[]);
    let filter = effect.node("any", &[]);
    let range = effect.list([CellValue::Unsigned(1), CellValue::Unsigned(2)]);
    let group = effect.node("same_zone", &[]);
    let mut fields = vec![
        ("player", actor),
        ("filter", filter),
        ("count", range),
        ("group_constraint", group),
        (
            "visibility",
            CellValue::Unsigned(u64::from(symbol_tag("public"))),
        ),
        ("bind", PICKED),
    ];
    if ordered {
        fields.push(("ordered", CellValue::Bool(true)));
    }
    let select = effect.instruction(Opcode::SelectCards, &fields);

    let item = effect.node("register", &[("name", MEMBER)]);
    let argument = effect.node("entity", &[("value", item)]);
    let arguments = effect.list([argument]);
    let call = effect.instruction(
        Opcode::CallSubroutine,
        &[("name", CALLEE), ("args", arguments), ("bind", RETURNED)],
    );
    let returned = effect.node("register", &[("name", RETURNED)]);
    let one = effect.constant(1);
    let equal = effect.node("equal", &[]);
    let comparison = effect.node(
        "compare",
        &[("comparison", equal), ("left", returned), ("right", one)],
    );
    let draw = draw(&mut effect, returned);
    let then = effect.list([draw]);
    let otherwise = effect.list([]);
    let branch = effect.instruction(
        Opcode::Branch,
        &[
            ("condition", comparison),
            ("then", then),
            ("else", otherwise),
        ],
    );
    let iteration = effect.list([call, branch]);
    let picked = effect.node("register", &[("name", PICKED)]);
    let foreach = effect.instruction(
        Opcode::ForEach,
        &[("entities", picked), ("bind", MEMBER), ("body", iteration)],
    );
    let root = effect.root([select, foreach]);

    let mut callee = Body::default();
    let victim = callee.node("input", &[("name", VICTIM)]);
    let members = callee.list([victim]);
    let entities = callee.node("entities", &[("entities", members)]);
    let destroy = callee.node("destroy", &[("cards", entities)]);
    let emit = callee.instruction(
        Opcode::EmitIntent,
        &[("intent", destroy), ("bind", OUTCOME)],
    );
    let actual = callee.node("outcome_actual_count", &[("outcome", OUTCOME)]);
    let value = callee.node("int", &[("value", actual)]);
    let exit = callee.instruction(Opcode::Return, &[("value", value)]);
    let parameter = callee.node(
        "parameters",
        &[
            ("name", VICTIM),
            (
                "register_type",
                CellValue::Unsigned(u64::from(symbol_tag("entity"))),
            ),
        ],
    );
    let parameters = callee.list([parameter]);
    let body = callee.list([emit, exit]);
    let CellValue::Node(subroot) = callee.node(
        "subroutine",
        &[
            ("parameters", parameters),
            (
                "return_type",
                CellValue::Unsigned(u64::from(symbol_tag("int"))),
            ),
            ("body", body),
        ],
    ) else {
        unreachable!()
    };

    packed(
        vec![
            (effect, root, SlotKind::Effect, None),
            (callee, subroot, SlotKind::Subroutine, Some(6)),
        ],
        &[
            "fixture", "picked", "member", "victim", "outcome", "returned", "followup",
        ],
        Vec::new(),
    )
}

fn dialect_pack() -> PackBytes {
    let mut body = Body::default();
    let argument = body.node("int", &[("value", CellValue::Int(5))]);
    let arguments = body.list([argument]);
    let operation = body.instruction(
        Opcode::DialectOp,
        &[("op_id", CellValue::Unsigned(42)), ("imm_args", arguments)],
    );
    let amount = body.constant(2);
    let draw = draw(&mut body, amount);
    let root = body.root([operation, draw]);
    packed(
        vec![(body, root, SlotKind::Effect, None)],
        &["fixture", "dialect_op", "custom"],
        vec![SchemaSymbol {
            id: 42,
            kind: 1,
            name: 2,
            arg_kinds: vec![SchemaArgKind::Int as u8],
        }],
    )
}

fn intent_replacement_pack() -> PackBytes {
    let mut body = Body::default();
    let actor = body.node("actor", &[]);
    let count = body.constant(2);
    let initial_draw = body.node("draw", &[("player", actor), ("count", count)]);
    let receipt = CellValue::String(1);
    let start = body.instruction(
        Opcode::EmitIntent,
        &[("intent", initial_draw), ("bind", receipt)],
    );
    let actual_count = body.node("outcome_actual_count", &[("outcome", receipt)]);
    let followup = draw(&mut body, actual_count);
    let root = body.root([start, followup]);
    packed(
        vec![(body, root, SlotKind::Effect, None)],
        &["fixture", "receipt"],
        Vec::new(),
    )
}

struct Host {
    world: WorldState,
    discard: ZoneId,
    intents: Vec<VmIntent>,
    starts: usize,
    resumes: usize,
    defer_first_draw: bool,
}

impl Host {
    fn new() -> Self {
        let mut world = WorldState::new(2).unwrap();
        let discard = world.add_zone(tcg_core::ZoneSpec::default()).unwrap();
        Self {
            world,
            discard,
            intents: Vec::new(),
            starts: 0,
            resumes: 0,
            defer_first_draw: false,
        }
    }
}

impl ExprHost for Host {
    fn entities(&self) -> Vec<EntityRef> {
        self.world
            .entities()
            .map(|(id, state)| EntityRef {
                entity: id,
                incarnation: state.incarnation,
            })
            .collect()
    }

    fn entity_zone(&self, entity: EntityRef) -> Option<ZoneId> {
        self.world.resolve_entity(entity)?;
        self.world
            .locate(entity.entity)
            .map(|location| location.zone)
    }
}

impl VmHost for Host {
    fn emit(&mut self, origin: Origin, intent: VmIntent) -> Result<HostStep<VmOutcome>, VmError> {
        if self.defer_first_draw {
            assert_eq!(
                intent,
                VmIntent::Draw {
                    player: origin.actor,
                    count: 2
                }
            );
            self.defer_first_draw = false;
            return Ok(HostStep::NeedChoice {
                request: ChoiceRequest {
                    player: origin.actor,
                    kind: ChoiceKind::Modes {
                        candidates: vec![15],
                    },
                },
                payload: ResumePayload::from_prefix(&[2]).unwrap(),
            });
        }
        let actual_count = match &intent {
            VmIntent::Destroy { cards } => {
                for card in cards {
                    let slot = self.world.members(self.discard).unwrap().len() as u16;
                    self.world
                        .move_entity(
                            card.entity,
                            tcg_core::Location {
                                zone: self.discard,
                                slot,
                            },
                            tcg_core::IncarnationChange::Advance,
                        )
                        .unwrap();
                }
                cards.len() as i32
            }
            VmIntent::Draw { count, .. } => *count,
            other => panic!("unexpected intent {other:?}"),
        };
        self.intents.push(intent);
        Ok(HostStep::Complete(VmOutcome {
            status: OutcomeStatus::Applied,
            actual_count,
            excess: 0,
            destination: None,
            lki: None,
        }))
    }

    fn resume_intent(
        &mut self,
        _origin: Origin,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> Result<HostStep<VmOutcome>, VmError> {
        assert_eq!(payload.0[0], 2);
        assert_eq!(answer, &ChoiceAnswer::Mode(15));
        self.resumes += 1;
        Ok(HostStep::Complete(VmOutcome {
            status: OutcomeStatus::Replaced,
            actual_count: 1,
            excess: 0,
            destination: None,
            lki: None,
        }))
    }

    fn start_dialect(
        &mut self,
        origin: Origin,
        op: u16,
        arguments: &[Immediate],
    ) -> Result<HostStep<()>, VmError> {
        assert_eq!(op, 42);
        assert_eq!(arguments, [Immediate::Int(5)]);
        self.starts += 1;
        Ok(HostStep::NeedChoice {
            request: ChoiceRequest {
                player: origin.actor,
                kind: ChoiceKind::Modes {
                    candidates: vec![11],
                },
            },
            payload: ResumePayload::from_prefix(&[5]).unwrap(),
        })
    }

    fn resume_dialect(
        &mut self,
        origin: Origin,
        op: u16,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> Result<HostStep<()>, VmError> {
        assert_eq!(op, 42);
        self.resumes += 1;
        match (payload.0[0], answer) {
            (5, ChoiceAnswer::Mode(11)) => Ok(HostStep::NeedChoice {
                request: ChoiceRequest {
                    player: origin.actor,
                    kind: ChoiceKind::Modes {
                        candidates: vec![12],
                    },
                },
                payload: ResumePayload::from_prefix(&[6]).unwrap(),
            }),
            (6, ChoiceAnswer::Mode(12)) => Ok(HostStep::Complete(())),
            other => panic!("unexpected continuation {other:?}"),
        }
    }
}

#[test]
fn a_suspended_intent_binds_only_the_completed_outcome() {
    let mut host = Host::new();
    host.defer_first_draw = true;
    let zone = host.world.add_zone(tcg_core::ZoneSpec::default()).unwrap();
    let source = entity(&mut host.world, zone, 0);
    let origin = Origin {
        actor: SeatId::default(),
        source,
        chain_item: None,
    };
    let bytes = intent_replacement_pack();
    let pack = read_pack(&bytes).unwrap().body;
    let mut vm = Vm::new(
        pack,
        CardDefId(0),
        0,
        origin,
        TargetBindings::new(),
        Vec::new(),
    )
    .unwrap();

    let ballot = choice(vm.advance(&mut host, 100).unwrap());
    assert!(host.intents.is_empty());
    assert!(matches!(
        vm.resume(
            &mut host,
            ballot.ticket,
            origin.actor,
            &ChoiceAnswer::Mode(14)
        ),
        Err(VmError::InvalidChoice)
    ));
    assert_eq!(host.resumes, 0);
    vm.resume(
        &mut host,
        ballot.ticket,
        origin.actor,
        &ChoiceAnswer::Mode(15),
    )
    .unwrap();
    assert_eq!(
        vm.advance(&mut host, 100).unwrap(),
        Progress::Complete(None)
    );
    assert_eq!(host.resumes, 1);
    assert_eq!(
        host.intents,
        [VmIntent::Draw {
            player: origin.actor,
            count: 1
        }]
    );
}

#[test]
fn selecting_and_iterating_preserves_subroutine_inputs_returns_and_outcomes() {
    let mut host = Host::new();
    let zone = host.world.add_zone(tcg_core::ZoneSpec::default()).unwrap();
    let other_zone = host.world.add_zone(tcg_core::ZoneSpec::default()).unwrap();
    let first = entity(&mut host.world, zone, 0);
    let second = entity(&mut host.world, zone, 1);
    let other = entity(&mut host.world, other_zone, 0);
    let origin = Origin {
        actor: SeatId::default(),
        source: first,
        chain_item: None,
    };
    let bytes = selection_pack(false);
    let pack = read_pack(&bytes).unwrap().body;
    let mut vm = Vm::new(
        pack,
        CardDefId(0),
        0,
        origin,
        TargetBindings::new(),
        Vec::new(),
    )
    .unwrap();

    let ballot = choice(vm.advance(&mut host, 100).unwrap());
    let invalid = vm.resume(
        &mut host,
        ballot.ticket,
        origin.actor,
        &ChoiceAnswer::Entities(vec![first, other]),
    );
    assert!(matches!(invalid, Err(VmError::InvalidChoice)));
    assert_eq!(choice(vm.step(&mut host).unwrap()), ballot);
    assert!(host.intents.is_empty());
    assert_eq!(
        vm.resume(
            &mut host,
            ballot.ticket,
            origin.actor,
            &ChoiceAnswer::Entities(vec![first, second]),
        )
        .unwrap(),
        Progress::Running
    );
    assert_eq!(
        vm.advance(&mut host, 100).unwrap(),
        Progress::Complete(None)
    );
    assert_eq!(
        host.intents,
        [
            VmIntent::Destroy { cards: vec![first] },
            VmIntent::Draw {
                player: origin.actor,
                count: 1
            },
            VmIntent::Destroy {
                cards: vec![second]
            },
            VmIntent::Draw {
                player: origin.actor,
                count: 1
            },
        ]
    );
    assert!(host.world.resolve_entity(first).is_none());
    assert!(host.world.resolve_entity(second).is_none());
    assert!(host.world.resolve_entity(other).is_some());
}

#[test]
fn ordered_selection_retains_answer_order_across_a_snapshot() {
    use tcg_core::choice::ChoiceSchema;

    let mut host = Host::new();
    let zone = host.world.add_zone(tcg_core::ZoneSpec::default()).unwrap();
    let first = entity(&mut host.world, zone, 0);
    let second = entity(&mut host.world, zone, 1);
    let origin = Origin {
        actor: SeatId::default(),
        source: first,
        chain_item: None,
    };
    let bytes = selection_pack(true);
    let archive = read_pack(&bytes).unwrap();
    let mut vm = Vm::new(
        archive.body,
        CardDefId(0),
        0,
        origin,
        TargetBindings::new(),
        Vec::new(),
    )
    .unwrap();
    let ballot = choice(vm.advance(&mut host, 100).unwrap());
    assert_eq!(
        ballot.request.kind.schema(),
        ChoiceSchema::Ordered { min: 1, max: 2 }
    );

    let saved = vm.snapshot(&archive).unwrap();
    let mut restored = Vm::restore(&archive, &saved).unwrap();
    let answer = ChoiceAnswer::Entities(vec![second, first]);
    restored
        .resume(&mut host, ballot.ticket, origin.actor, &answer)
        .unwrap();
    assert_eq!(
        restored.advance(&mut host, 100).unwrap(),
        Progress::Complete(None)
    );
    assert_eq!(
        host.world.members(host.discard).unwrap(),
        &[second.entity, first.entity]
    );
}

#[test]
fn dialect_continuations_retry_invalid_answers_without_restarting() {
    assert_eq!(size_of::<ResumePayload>(), 64);
    assert!(ResumePayload::from_prefix(&[0; 65]).is_none());

    let mut host = Host::new();
    let zone = host.world.add_zone(tcg_core::ZoneSpec::default()).unwrap();
    let source = entity(&mut host.world, zone, 0);
    let origin = Origin {
        actor: SeatId::default(),
        source,
        chain_item: None,
    };
    let bytes = dialect_pack();
    let pack = read_pack(&bytes).unwrap().body;
    let mut vm = Vm::new(
        pack,
        CardDefId(0),
        0,
        origin,
        TargetBindings::new(),
        Vec::new(),
    )
    .unwrap();

    let first = choice(vm.advance(&mut host, 100).unwrap());
    assert_eq!((host.starts, host.resumes), (1, 0));
    assert!(matches!(
        vm.resume(
            &mut host,
            first.ticket,
            origin.actor,
            &ChoiceAnswer::Mode(12)
        ),
        Err(VmError::InvalidChoice)
    ));
    assert!(matches!(
        vm.resume(
            &mut host,
            first.ticket,
            SeatId::new(1).unwrap(),
            &ChoiceAnswer::Mode(11)
        ),
        Err(VmError::InvalidChoice)
    ));
    assert_eq!(choice(vm.advance(&mut host, 100).unwrap()), first);
    assert_eq!((host.starts, host.resumes), (1, 0));
    assert!(host.intents.is_empty());

    let second = choice(
        vm.resume(
            &mut host,
            first.ticket,
            origin.actor,
            &ChoiceAnswer::Mode(11),
        )
        .unwrap(),
    );
    assert_ne!(second.ticket, first.ticket);
    assert!(matches!(
        vm.resume(
            &mut host,
            first.ticket,
            origin.actor,
            &ChoiceAnswer::Mode(12)
        ),
        Err(VmError::InvalidChoice)
    ));
    assert_eq!((host.starts, host.resumes), (1, 1));
    vm.resume(
        &mut host,
        second.ticket,
        origin.actor,
        &ChoiceAnswer::Mode(12),
    )
    .unwrap();
    assert_eq!(
        vm.advance(&mut host, 100).unwrap(),
        Progress::Complete(None)
    );
    assert_eq!((host.starts, host.resumes), (1, 2));
    assert_eq!(
        host.intents,
        [VmIntent::Draw {
            player: origin.actor,
            count: 2
        }]
    );
}
