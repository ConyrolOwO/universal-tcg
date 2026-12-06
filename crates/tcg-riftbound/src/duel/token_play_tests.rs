use std::fs;

use tcg_core::random::Xoshiro256PlusPlus;
use tcg_ir::vm::TargetBindings;
use tcg_pack::{DeckSpec, read_pack};

use super::*;
use crate::{
    history::TurnHistory,
    priority::{Priority, Timing},
    setup::{Opening, OpeningProgress},
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();

fn pack_bytes() -> Vec<u8> {
    fs::read(std::env::var_os("TCG_RIFTBOUND_TOKEN_PACK").expect("set TCG_RIFTBOUND_TOKEN_PACK"))
        .unwrap()
}

fn open(pack: &PackView<'_>) -> DuelEntry<Xoshiro256PlusPlus> {
    assert_eq!(
        pack.header.snapshot_id,
        "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f"
    );
    let data: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../decks/reference/tournament/budapest-ornn.json"
    ))
    .unwrap();
    let deck: DeckSpec = serde_json::from_value(data["deck"].clone()).unwrap();
    let mut opening = Opening::new(
        pack,
        [&deck, &deck],
        Some(A),
        Xoshiro256PlusPlus::from_seed(1),
    )
    .unwrap();
    for actor in [A, B] {
        let OpeningProgress::Mulligan { request_id, .. } = opening.advance() else {
            panic!("expected opening choice");
        };
        opening.submit_mulligan(actor, request_id, &[]).unwrap();
    }
    opening.finish_empty_beginning().unwrap();
    opening.into_first_main().unwrap()
}

fn definition(pack: &ArchivedGamePack, id: &str) -> CardDefId {
    let index = pack
        .cards
        .iter()
        .position(|card| pack.strings[card.card_id.to_native() as usize].as_str() == id)
        .unwrap();
    CardDefId(u32::try_from(index).unwrap())
}

fn effect(pack: &ArchivedGamePack, definition: CardDefId, binding: &str) -> u32 {
    let slots = &pack.cards[definition.0 as usize].slots;
    let start = slots.start.to_native();
    (start..start + slots.len.to_native())
        .find(|&slot| {
            pack.bytecode.slots[slot as usize]
                .binding
                .as_ref()
                .is_some_and(|value| pack.strings[value.to_native() as usize].as_str() == binding)
        })
        .unwrap()
}

struct FixedQueue<'a, 'p> {
    pack: &'p ArchivedGamePack,
    world: &'a mut WorldState,
    zones: Zones,
    producer: ChainId,
    pending: TokenPlays,
    requested: Vec<VmIntent>,
}

impl ExprHost for FixedQueue<'_, '_> {
    fn entities(&self) -> Vec<EntityRef> {
        self.world
            .entities()
            .filter_map(|(id, _)| self.world.bind_entity(id))
            .collect()
    }

    fn zone(&self, kind: u32, owner: Option<SeatId>) -> Option<ZoneId> {
        (pack_symbol(self.pack, "zone", "base") == Some(kind))
            .then(|| self.zones.owned(owner?, SeatZone::Base))
            .flatten()
    }
}

impl tcg_ir::vm::VmHost for FixedQueue<'_, '_> {
    fn emit(
        &mut self,
        origin: Origin,
        intent: VmIntent,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        assert_eq!(origin.chain_item, Some(self.producer.get()));
        let request = TokenRequest::from_intent(&intent, None).unwrap();
        let queued = self
            .pending
            .enqueue(
                self.pack,
                self.world,
                self.zones,
                self.producer,
                request,
                false,
            )
            .unwrap();
        self.requested.push(intent);
        Ok(HostStep::Complete(queued))
    }
}

#[test]
#[ignore = "requires a signed V136 521 or later packet with the Sprite Fountain slot"]
fn v136_fixed_unit_and_gear_tokens_resolve_after_the_producer_in_queue_order() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    for (producer_card, binding, template_card, count, kind, ready) in [
        (
            "riftbound:sprite-fountain",
            "rules-play-sprite",
            "riftbound:sprite",
            1u16,
            DeploymentKind::Unit,
            true,
        ),
        (
            "riftbound:trove-golem",
            "rules-0",
            "riftbound:gold",
            4u16,
            DeploymentKind::Gear,
            false,
        ),
    ] {
        let mut entry = open(&pack);
        let rules = BoardModel::from_archive(pack.body).unwrap();
        let zone = entry.zones.owned(A, SeatZone::Base).unwrap();
        let chain = entry.zones.owned(A, SeatZone::Chain).unwrap();
        let definition = definition(pack.body, producer_card);
        let token = self::definition(pack.body, template_card);
        let physical = entry
            .world
            .add_entity(
                EntityState {
                    definition,
                    owner: A,
                    controller: A,
                    orientation: READY,
                    keywords: rules.printed_keywords(definition).unwrap(),
                    ..EntityState::default()
                },
                Location { zone, slot: 0 },
            )
            .unwrap();
        let source = entry.world.bind_entity(physical).unwrap();
        let mut priority = Priority::<Option<QueuedTokenPlay>>::new(A).unwrap();
        let producer = priority.announce_immediate(A, Timing::Main, None).unwrap();
        priority.begin_resolution(producer).unwrap();
        let mut host = FixedQueue {
            pack: pack.body,
            world: &mut entry.world,
            zones: entry.zones,
            producer,
            pending: TokenPlays::default(),
            requested: Vec::new(),
        };
        let mut vm = Vm::new(
            pack.body,
            definition,
            effect(pack.body, definition, binding),
            Origin {
                actor: A,
                source,
                chain_item: Some(producer.get()),
            },
            TargetBindings::new(),
            Vec::new(),
        )
        .unwrap();
        assert!(matches!(
            vm.advance(&mut host, 32).unwrap(),
            Progress::Complete(_)
        ));
        assert_eq!(
            host.requested,
            [match kind {
                DeploymentKind::Unit => VmIntent::PlayUnitTokens {
                    player: A,
                    token_card: token,
                    count,
                    destination: VmTokenDestination::Fixed(zone),
                    ready,
                },
                DeploymentKind::Gear => VmIntent::QueueTokenPlays {
                    player: A,
                    token_card: token,
                    count,
                    destination: zone,
                    ready,
                },
            }]
        );
        let pending = host.world.members(chain).unwrap().to_vec();
        assert_eq!(pending.len(), usize::from(count));
        assert_eq!(host.world.members(zone).unwrap(), [source.entity]);
        assert_eq!(priority.window(), Window::Resolving(producer));
        assert!(
            host.pending
                .promote(|token| {
                    priority.resolve_queued_after_cleanup(producer, token.actor, Some(token))
                })
                .is_err()
        );
        assert_eq!(host.world.members(chain).unwrap(), pending);
        priority.finish_resolution(producer).unwrap();
        let mut cleanup = producer;
        let mut history = TurnHistory::from_pack(pack.body, 2).unwrap();
        for physical in pending.iter().copied() {
            let child = host
                .pending
                .promote(|token| {
                    priority.resolve_queued_after_cleanup(cleanup, token.actor, Some(token))
                })
                .unwrap()
                .unwrap();
            assert_eq!(priority.window(), Window::ReadyToResolve(child));
            let queued = priority.begin_resolution(child).unwrap().payload.unwrap();
            assert_eq!(queued.producer(), producer);
            assert_eq!(queued.object.entity, physical);
            let enqueued = host.world.resolve_entity(queued.object).unwrap();
            assert_eq!(
                (enqueued.owner, enqueued.controller, enqueued.orientation),
                (A, A, EXHAUSTED)
            );
            let arrived = queued.enter(host.world, entry.zones, false).unwrap();
            assert_eq!(arrived.entry.kind, kind);
            assert_eq!(arrived.entry.object.entity, physical);
            assert_ne!(arrived.entry.object, queued.object);
            assert_eq!(host.world.locate(physical).unwrap().zone, zone);
            assert_eq!(
                arrived.entry.orientation,
                if ready { READY } else { EXHAUSTED }
            );
            assert!(matches!(
                arrived.completed_play().kind,
                CompletedPlayKind::Token
            ));
            history
                .record_play(pack.body, host.world, &arrived.completed_play(), Some(zone))
                .unwrap();
            assert!(matches!(
                queued.enter(host.world, entry.zones, false),
                Err(TokenPlayError::StaleToken(_))
            ));
            priority.finish_resolution(child).unwrap();
            cleanup = child;
        }
        assert_eq!(
            host.pending
                .promote(|_: QueuedTokenPlay| Ok::<_, TokenPlayError>(()))
                .unwrap(),
            None
        );
        assert_eq!(host.world.members(chain).unwrap(), []);
        assert_eq!(host.world.members(zone).unwrap()[1..], pending);
        assert_eq!(priority.finish_cleanup(cleanup).unwrap(), Window::Main(A));
        let entries = pack_symbol(pack.body, "metric", "turn_played_card_type_entries").unwrap();
        assert_eq!(history.player_metric(A, entries), Some(0));
    }
}

#[test]
#[ignore = "requires the signed V136 Sprite token template"]
fn v136_fixed_token_uses_live_restriction_without_requiring_field_control() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let mut entry = open(&pack);
    let zones = entry.zones;
    let field = zones.fields[0];
    let sprite = definition(pack.body, "riftbound:sprite");
    let mut priority = Priority::<()>::new(A).unwrap();
    let chain_id = priority.announce_immediate(A, Timing::Main, ()).unwrap();
    let intent = |destination, token_card| VmIntent::PlayUnitTokens {
        player: A,
        token_card,
        count: 1,
        destination,
        ready: true,
    };
    assert!(matches!(
        TokenRequest::from_intent(&intent(VmTokenDestination::ChooseLegal, sprite), None),
        Err(TokenPlayError::DestinationChoice)
    ));
    let wrong = zones.owned(B, SeatZone::Base).unwrap();
    let mut pending = TokenPlays::default();
    let request = |zone, token| {
        TokenRequest::from_intent(&intent(VmTokenDestination::Fixed(zone), token), None).unwrap()
    };
    assert!(matches!(
        pending.enqueue(pack.body, &mut entry.world, zones, chain_id, request(wrong, sprite), false),
        Err(TokenPlayError::InvalidDestination(zone)) if zone == wrong
    ));
    assert!(matches!(
        pending.enqueue(
            pack.body,
            &mut entry.world,
            zones,
            chain_id,
            request(field, definition(pack.body, "riftbound:navori-scout")),
            false,
        ),
        Err(TokenPlayError::InvalidTemplate(_))
    ));
    let chain = zones.owned(A, SeatZone::Chain).unwrap();
    assert_eq!(
        pending
            .enqueue(
                pack.body,
                &mut entry.world,
                zones,
                chain_id,
                request(field, sprite),
                true
            )
            .unwrap()
            .actual_count,
        0,
    );
    assert!(entry.world.members(chain).unwrap().is_empty());
    let fields = [
        BattlefieldControl {
            site: field,
            controller: Some(B),
        },
        BattlefieldControl {
            site: zones.fields[1],
            controller: None,
        },
    ];
    assert_eq!(
        pending
            .enqueue(
                pack.body,
                &mut entry.world,
                zones,
                chain_id,
                request(field, sprite),
                false
            )
            .unwrap()
            .actual_count,
        1,
    );
    let token = pending.promote(Ok::<_, TokenPlayError>).unwrap().unwrap();
    let entered = token.enter(&mut entry.world, zones, false).unwrap();
    assert_eq!(entered.contested_field(&fields, None), Some(field));
    assert_eq!(entered.contested_field(&fields, Some(field)), None);
    let history = TurnHistory::from_pack(pack.body, 2).unwrap();
    let board = BoardModel::from_archive(pack.body).unwrap();
    let facts = BoardFacts::default();
    let view = board.view(
        &entry.world,
        BoardServices {
            history: &history,
            resources: None,
            facts: &facts,
        },
    );
    assert_eq!(
        view.derived_stat(
            entered.entry.object,
            pack_symbol(pack.body, "stat", "might").unwrap()
        ),
        Some(3)
    );
    assert_eq!(
        view.has_keyword(
            entered.entry.object,
            pack_symbol(pack.body, "keyword", "Temporary").unwrap()
        ),
        Some(true)
    );
}
