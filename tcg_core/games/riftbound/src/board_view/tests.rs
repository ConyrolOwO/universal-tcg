use std::{fs, num::NonZeroU16, sync::OnceLock};

use tcg_core::{
    EntityState, IncarnationChange, Location, SeatMask, ZoneSpec,
    derived::{LayerDuration, LayerOp, LayerPredicate},
    play::PaymentReceipt,
};
use tcg_ir::{
    eval::EvalContext,
    play_spec::{
        PlaySpecRef,
        completed_play::{CompletedPlay, CompletedPlayKind},
        read_play_spec,
    },
    trigger_spec::read_trigger_spec,
    vm::{
        Bindings, Duration, HostStep, Origin, OutcomeStatus, Progress, TargetBindings, Vm, VmError,
        VmHost, VmIntent, VmModifier, VmOutcome,
    },
};
use tcg_pack::{
    PackView,
    game_pack::{PackBytes, read_pack},
};

use crate::pack_symbol;

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const SNAPSHOT: &str = "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f";

fn archive() -> PackView<'static> {
    static BYTES: OnceLock<PackBytes> = OnceLock::new();
    let view = read_pack(BYTES.get_or_init(|| {
        let source =
            std::env::var_os("TCG_RIFTBOUND_V136_PACK").expect("set V136 Constructed archive path");
        let file = fs::read(source).unwrap();
        let mut bytes = PackBytes::with_capacity(file.len());
        bytes.extend_from_slice(&file);
        bytes
    }))
    .unwrap();
    assert_eq!(
        (view.header.game_id, view.header.snapshot_id),
        ("riftbound", SNAPSHOT)
    );
    view
}

fn symbol(pack: &ArchivedGamePack, namespace: &str, name: &str) -> u32 {
    pack_symbol(pack, namespace, name).unwrap()
}

fn id(pack: &ArchivedGamePack, key: &str) -> CardDefId {
    CardDefId(
        pack.cards
            .iter()
            .position(|card| pack.strings[card.card_id.to_native() as usize].as_str() == key)
            .unwrap() as u32,
    )
}

fn add_zone(
    world: &mut WorldState,
    pack: &ArchivedGamePack,
    name: &str,
    owner: Option<SeatId>,
) -> ZoneId {
    world
        .add_zone(ZoneSpec {
            kind: symbol(pack, "zone", name) as u8,
            owner,
            visible_to: SeatMask::from_bits(3),
        })
        .unwrap()
}

fn place(
    world: &mut WorldState,
    model: &BoardModel<'_>,
    card: CardDefId,
    side: SeatId,
    zone: ZoneId,
) -> EntityRef {
    let slot = world.members(zone).unwrap().len() as u16;
    let entity = world
        .add_entity(
            EntityState {
                definition: card,
                owner: side,
                controller: side,
                keywords: model.printed_keywords(card).unwrap(),
                ..EntityState::default()
            },
            Location { zone, slot },
        )
        .unwrap();
    world.bind_entity(entity).unwrap()
}

fn evaluate<H: ExprHost>(
    spec: &PlaySpecRef<'_>,
    pack: &ArchivedGamePack,
    view: &H,
    source: EntityRef,
    target: EntityRef,
) -> (bool, bool, bool) {
    let context = EvalContext {
        program: spec.program(),
        pack,
        host: view,
        registers: &Bindings::default(),
        inputs: &Bindings::default(),
        targets: &TargetBindings::default(),
        actor: A,
        source,
    };
    let group = context
        .group(spec.targets[0].group_constraint.unwrap().index, &[target])
        .unwrap();
    (
        spec.targets[0]
            .matches_announcement(&context, target)
            .unwrap(),
        spec.targets[0]
            .matches_resolution(&context, target)
            .unwrap(),
        group,
    )
}

fn layer(pack: &ArchivedGamePack, name: &str, target: EntityRef, operation: LayerOp) -> LayerRule {
    LayerRule {
        layer: symbol(pack, "layer", name) as u8,
        timestamp: 0,
        source: None,
        duration: LayerDuration::Ongoing,
        predicate: LayerPredicate::Entity(target),
        operation,
    }
}

struct Capture<'a, 'p> {
    view: BoardView<'a, 'p>,
    intents: Vec<VmIntent>,
}

impl ExprHost for Capture<'_, '_> {
    fn entities(&self) -> Vec<EntityRef> {
        self.view.entities()
    }

    fn is_live(&self, entity: EntityRef) -> bool {
        self.view.is_live(entity)
    }

    fn same_allocation(&self, candidate: EntityRef, earlier: EntityRef) -> bool {
        self.view.same_allocation(candidate, earlier)
    }

    fn entity_zone(&self, entity: EntityRef) -> Option<ZoneId> {
        self.view.entity_zone(entity)
    }

    fn zone_kind(&self, zone: ZoneId) -> Option<u32> {
        self.view.zone_kind(zone)
    }

    fn has_card_type(&self, entity: EntityRef, card_type: u32) -> Option<bool> {
        self.view.has_card_type(entity, card_type)
    }
}

impl VmHost for Capture<'_, '_> {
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

fn student_trigger(
    pack: &ArchivedGamePack,
    model: &BoardModel<'_>,
    world: &WorldState,
    services: BoardServices<'_>,
    student: EntityRef,
    feral: EntityRef,
) -> LayerRule {
    let card = world.resolve_entity(student).unwrap().definition;
    let slots = &pack.cards[card.0 as usize].slots;
    let start = slots.start.to_native();
    let trigger = (start..start + slots.len.to_native())
        .find_map(|slot| read_trigger_spec(pack, card, slot).unwrap())
        .unwrap();
    let receipt = CompletedPlay {
        actor: B,
        object: feral,
        definition: world.resolve_entity(feral).unwrap().definition,
        kind: CompletedPlayKind::Card {
            ordinal: NonZeroU16::new(1).unwrap(),
            payment: &PaymentReceipt::default(),
        },
    };
    assert!(
        trigger
            .event
            .completed_play
            .as_ref()
            .unwrap()
            .matches(pack, world, student, &receipt)
            .unwrap()
    );
    let mut capture = Capture {
        view: model.view(world, services),
        intents: Vec::new(),
    };
    let mut vm = Vm::new(
        pack,
        card,
        trigger.slot_index,
        Origin {
            actor: B,
            source: student,
            chain_item: None,
        },
        TargetBindings::default(),
        Vec::new(),
    )
    .unwrap();
    assert!(matches!(
        vm.advance(&mut capture, 30).unwrap(),
        Progress::Complete(_)
    ));
    let [
        VmIntent::AddModifier {
            target,
            layer,
            modifier: VmModifier::AddStat { stat, amount },
            duration: Duration::UntilEndOfTurn,
        },
    ] = &capture.intents[..]
    else {
        panic!("unexpected Ravenbloom modifier: {:?}", capture.intents);
    };
    assert_eq!(
        (*target, *stat, *amount),
        (student, symbol(pack, "stat", "might"), 1)
    );
    LayerRule {
        layer: *layer as u8,
        timestamp: 1,
        source: None,
        duration: LayerDuration::Until(2),
        predicate: LayerPredicate::Entity(*target),
        operation: LayerOp::AddStat {
            index: *stat as u8,
            amount: *amount,
        },
    }
}

#[test]
#[ignore = "requires the real V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn v136_board_view_gust_rechecks_actual_live_might() {
    let archive = archive();
    let pack = archive.body;
    let model = BoardModel::from_archive(pack).unwrap();
    let mut world = WorldState::new(2).unwrap();
    let hand = add_zone(&mut world, pack, "hand", Some(A));
    let field = add_zone(&mut world, pack, "battlefield", None);
    let base = add_zone(&mut world, pack, "base", Some(B));
    let trash = add_zone(&mut world, pack, "trash", Some(B));
    let gust = id(pack, "riftbound:gust");
    let source = place(&mut world, &model, gust, A, hand);
    let unit = place(
        &mut world,
        &model,
        id(pack, "riftbound:ravenbloom-student"),
        B,
        field,
    );
    let peer = place(
        &mut world,
        &model,
        id(pack, "riftbound:laurent-bladekeeper"),
        B,
        field,
    );
    let feral = place(
        &mut world,
        &model,
        id(pack, "riftbound:feral-strength"),
        B,
        trash,
    );
    let spec = read_play_spec(pack, gust).unwrap().unwrap();
    let history = TurnHistory::from_pack(pack, 2).unwrap();
    let mut facts = BoardFacts::default();
    facts.set_counter(unit, symbol(pack, "counter", "buff"), 1);
    let services = BoardServices {
        history: &history,
        facts: &facts,
        resources: None,
    };
    let might = symbol(pack, "stat", "might");
    let ganking = symbol(pack, "keyword", "Ganking");

    assert_eq!(
        model.view(&world, services).derived_stat(unit, might),
        Some(2)
    );
    let buff = layer(
        pack,
        "add_might",
        unit,
        LayerOp::AddStat {
            index: might as u8,
            amount: 1,
        },
    );
    model.replace_rules(vec![buff.clone()]).unwrap();
    let view = model.view(&world, services);
    assert_eq!(view.entities(), [source, unit, peer, feral]);
    assert_eq!(view.zone_members(field), Some(vec![unit, peer]));
    assert_eq!(view.derived_stat(unit, might), Some(3));
    assert_eq!(view.derived_stat(source, might), None);
    assert_eq!(view.has_keyword(peer, ganking), Some(true));
    assert_eq!(
        evaluate(
            &spec,
            pack,
            &model.spells(services).expressions(&world),
            source,
            unit
        ),
        (true, true, true)
    );

    let modifier = student_trigger(pack, &model, &world, services, unit, feral);
    model
        .replace_rules(vec![
            buff,
            modifier,
            layer(
                pack,
                "keywords",
                peer,
                LayerOp::Keyword {
                    keyword: ganking as u8,
                    present: false,
                },
            ),
        ])
        .unwrap();
    let view = model.view(&world, services);
    assert_eq!(view.derived_stat(unit, might), Some(4));
    assert_eq!(view.has_keyword(peer, ganking), Some(false));
    assert_eq!(
        evaluate(&spec, pack, &view, source, unit),
        (false, false, false)
    );

    let branch_world = world.clone();
    let branch = model.clone();
    assert_eq!(
        branch
            .view(&branch_world, services)
            .derived_stat(unit, might),
        Some(4)
    );
    branch.set_time(2);
    assert_eq!(
        branch
            .view(&branch_world, services)
            .derived_stat(unit, might),
        Some(3)
    );
    assert_eq!(
        model.view(&world, services).derived_stat(unit, might),
        Some(4)
    );
    branch.replace_rules(Vec::new()).unwrap();
    assert_eq!(
        branch
            .view(&branch_world, services)
            .has_keyword(peer, ganking),
        Some(true)
    );
    assert_eq!(
        model.view(&world, services).has_keyword(peer, ganking),
        Some(false)
    );

    model.set_time(2);
    assert_eq!(
        evaluate(&spec, pack, &model.view(&world, services), source, unit),
        (true, true, true)
    );
    world
        .move_entity(
            unit.entity,
            Location {
                zone: base,
                slot: 0,
            },
            IncarnationChange::Preserve,
        )
        .unwrap();
    assert_eq!(
        evaluate(&spec, pack, &model.view(&world, services), source, unit),
        (false, false, true)
    );
}

#[test]
#[ignore = "requires the real V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn v136_board_view_decree_uses_domains_control_history_and_incarnations() {
    let archive = archive();
    let pack = archive.body;
    let model = BoardModel::from_archive(pack).unwrap();
    let mut world = WorldState::new(2).unwrap();
    let hand = add_zone(&mut world, pack, "hand", Some(A));
    let field = add_zone(&mut world, pack, "battlefield", None);
    let other_field = add_zone(&mut world, pack, "battlefield", None);
    let locations = add_zone(&mut world, pack, "battlefields", None);
    let decree = id(pack, "riftbound:decree-of-discord");
    let order = id(pack, "riftbound:laurent-duelist");
    let card = place(&mut world, &model, decree, A, hand);
    let friendly = place(&mut world, &model, order, A, field);
    let enemy = place(&mut world, &model, order, B, field);
    let mech = place(&mut world, &model, id(pack, "riftbound:mech"), B, field);
    let yi = place(
        &mut world,
        &model,
        id(pack, "riftbound:master-yi-honed"),
        B,
        field,
    );
    let site = place(
        &mut world,
        &model,
        id(pack, "riftbound:heisho-shell-of-the-world"),
        A,
        locations,
    );
    let spec = read_play_spec(pack, decree).unwrap().unwrap();
    let mut history = TurnHistory::from_pack(pack, 2).unwrap();
    let payment = PaymentReceipt::default();
    history
        .record_play(
            pack,
            &world,
            &CompletedPlay {
                actor: A,
                object: card,
                definition: decree,
                kind: CompletedPlayKind::Card {
                    ordinal: NonZeroU16::new(1).unwrap(),
                    payment: &payment,
                },
            },
            None,
        )
        .unwrap();
    let mut facts = BoardFacts::default();
    let marked = symbol(pack, "counter", "damage");
    let attachment = symbol(pack, "relation", "attached");
    let association = symbol(pack, "relation", "site");
    facts.set_counter(enemy, marked, 2);
    facts.set_relation(attachment, mech, enemy, true);
    facts.set_associated_zone(site, association, Some(field));
    let mut resources = ResourcePools::default();
    let energy = symbol(pack, "resource", "energy");
    resources.set(A, ResourceId(energy as u8), 2).unwrap();
    let services = BoardServices {
        history: &history,
        facts: &facts,
        resources: Some(&resources),
    };
    let view = model.view(&world, services);
    let count = symbol(pack, "metric", "turn_played_card_type_entries");
    let played = symbol(pack, "history", "turn_finalized_physical_plays");

    assert_eq!(view.owner(friendly), Some(A));
    assert_eq!(view.controller(friendly), Some(A));
    assert_eq!(view.printed_domains(enemy), Some(&["order"][..]));
    assert_eq!(view.resource_amount(A, energy), Some(2));
    assert_eq!(view.resource_amount(B, energy), Some(0));
    assert_eq!(view.counter(enemy, marked), Some(2));
    assert_eq!(view.counter(friendly, marked), Some(0));
    assert_eq!(view.counter(friendly, u32::MAX), None);
    assert_eq!(view.player_metric(A, count), Some(1));
    assert_eq!(view.has_player_history(A, played, card), Some(false));
    assert_eq!(view.has_player_history(A, played, friendly), Some(true));
    assert_eq!(view.related(attachment, mech, enemy), Some(true));
    assert_eq!(view.associated_zone(association, site), Some(field));
    assert_eq!(view.zone(symbol(pack, "zone", "battlefield"), None), None);
    assert_eq!(
        view.has_trait(mech, symbol(pack, "trait", "Mech")),
        Some(true)
    );
    assert_eq!(
        view.has_trait(yi, symbol(pack, "trait", "champion")),
        Some(true)
    );
    assert_eq!(
        evaluate(&spec, pack, &view, card, friendly),
        (false, false, true)
    );
    assert_eq!(
        evaluate(&spec, pack, &view, card, enemy),
        (true, true, true)
    );

    model
        .replace_rules(vec![layer(pack, "traits", friendly, LayerOp::Control(B))])
        .unwrap();
    let view = model.view(&world, services);
    assert_eq!(view.controller(friendly), Some(B));
    assert_eq!(view.owner(friendly), Some(A));
    assert_eq!(
        evaluate(&spec, pack, &view, card, friendly),
        (true, true, true)
    );
    assert!(!evaluate(&spec, pack, &view, card, mech).0);

    world.set_orientation(enemy.entity, EXHAUSTED).unwrap();
    assert_eq!(
        model.view(&world, services).orientation(enemy),
        Some(Orientation::Exhausted)
    );
    world
        .move_entity(
            enemy.entity,
            Location {
                zone: other_field,
                slot: 0,
            },
            IncarnationChange::Advance,
        )
        .unwrap();
    let replacement = world.bind_entity(enemy.entity).unwrap();
    let view = model.view(&world, services);
    assert!(!view.is_live(enemy));
    assert!(view.same_allocation(replacement, enemy));
    assert_eq!(view.entity_zone(replacement), Some(other_field));
    assert_eq!(view.counter(enemy, marked), None);
    assert_eq!(view.counter(replacement, marked), Some(0));
    assert_eq!(view.related(attachment, mech, replacement), Some(false));
    facts.retain_live(&world);
    assert!(facts.counters.is_empty());
    assert!(facts.related.is_empty());
}
