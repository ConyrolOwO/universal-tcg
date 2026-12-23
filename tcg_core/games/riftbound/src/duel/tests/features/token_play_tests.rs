use std::fs;

use tcg_core::random::Xoshiro256PlusPlus;
use tcg_ir::vm::{TargetBindings, VmValue};
use tcg_pack::{DeckSpec, read_pack};

use super::*;
use crate::{
    history::TurnHistory,
    priority::{Priority, Timing},
    resources::RuneDomain,
    setup::{Opening, OpeningProgress},
    spells::{CastSpell, SpellContext, SpellDeclaration},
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
        "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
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

struct EffectQueue<'a, 'p> {
    pack: &'p ArchivedGamePack,
    world: &'a mut WorldState,
    zones: Zones,
    producer: ChainId,
    pending: TokenPlays,
    requested: Vec<VmIntent>,
}

impl ExprHost for EffectQueue<'_, '_> {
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

impl tcg_ir::vm::VmHost for EffectQueue<'_, '_> {
    fn emit(
        &mut self,
        origin: Origin,
        intent: VmIntent,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        assert_eq!(origin.chain_item, Some(self.producer.get()));
        let queued = if let Some(request) = TokenChoiceRequest::from_intent(&intent, None) {
            self.pending.enqueue_choose_legal(
                self.pack,
                self.world,
                self.zones,
                self.producer,
                request,
            )
        } else {
            self.pending.enqueue(
                self.pack,
                self.world,
                self.zones,
                self.producer,
                TokenRequest::from_intent(&intent, None).unwrap(),
                false,
            )
        }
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
        let mut host = EffectQueue {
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
#[ignore = "requires the signed V136 Walking Roost and Bird slots"]
fn v136_walking_roost_opponent_places_its_physical_bird_after_the_parent() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    for (choice, permitted) in [(0, true), (1, true), (0, false)] {
        let mut entry = open(&pack);
        let zones = entry.zones;
        let source_zone = zones.owned(A, SeatZone::Base).unwrap();
        let base = zones.owned(B, SeatZone::Base).unwrap();
        let field = zones.fields[0];
        let chain = zones.owned(B, SeatZone::Chain).unwrap();
        let card = definition(pack.body, "riftbound:walking-roost");
        let bird = definition(pack.body, "riftbound:bird");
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
        let contested = [
            BattlefieldControl {
                site: field,
                controller: Some(A),
            },
            fields[1],
        ];
        let rules = BoardModel::from_archive(pack.body).unwrap();
        let source = entry
            .world
            .add_entity(
                EntityState {
                    definition: card,
                    owner: A,
                    controller: A,
                    orientation: EXHAUSTED,
                    keywords: rules.printed_keywords(card).unwrap(),
                    ..Default::default()
                },
                Location {
                    zone: source_zone,
                    slot: 0,
                },
            )
            .unwrap();
        let source = entry.world.bind_entity(source).unwrap();
        let mut priority = Priority::<Option<QueuedTokenPlay>>::new(A).unwrap();
        let producer = priority.announce_immediate(A, Timing::Main, None).unwrap();
        priority.begin_resolution(producer).unwrap();
        let mut host = EffectQueue {
            pack: pack.body,
            world: &mut entry.world,
            zones,
            producer,
            pending: TokenPlays::default(),
            requested: Vec::new(),
        };
        let origin = Origin {
            actor: A,
            source,
            chain_item: Some(producer.get()),
        };
        let mut vm = Vm::new(
            pack.body,
            card,
            effect(pack.body, card, "rules-choose-opponent"),
            origin,
            TargetBindings::new(),
            vec![VmValue::Player(B)],
        )
        .unwrap();
        assert!(matches!(
            vm.advance(&mut host, 32).unwrap(),
            Progress::Complete(_)
        ));
        assert_eq!(
            host.requested,
            [VmIntent::PlayUnitTokens {
                player: B,
                token_card: bird,
                count: 1,
                destination: VmTokenDestination::ChooseLegal,
                ready: false,
            }]
        );
        let [physical] = host.world.members(chain).unwrap() else {
            panic!("the Bird is queued before the ability resolves");
        };
        let physical = *physical;
        let object = host.world.bind_entity(physical).unwrap();
        let queued = host.world.resolve_entity(object).unwrap();
        assert_eq!(
            (
                queued.definition,
                queued.owner,
                queued.controller,
                queued.orientation
            ),
            (bird, B, B, EXHAUSTED)
        );
        assert_eq!(priority.window(), Window::Resolving(producer));
        let request = NonZeroU32::new(11).unwrap();
        assert!(matches!(
            host.pending.prepare_destination(
                TokenPlacementContext {
                    world: host.world,
                    zones,
                    fields: &fields,
                    additional_fields: &[],
                    window: priority.window(),
                    accelerations: &[],
                },
                request,
                |_, _| true
            ),
            Err(TokenPlayError::InvalidProducer)
        ));
        priority.finish_resolution(producer).unwrap();
        let window = Window::CleaningUp(producer);
        assert_eq!(priority.window(), window);
        let context = TokenPlacementContext {
            world: host.world,
            zones,
            fields: &fields,
            additional_fields: &[],
            window,
            accelerations: &[],
        };
        let ballot = host
            .pending
            .prepare_destination(context, request, |seat, site| {
                assert_eq!((seat, site), (B, field));
                permitted
            })
            .unwrap();
        let expected = [base, field][choice];
        if let Some(ballot) = ballot {
            assert!(permitted);
            assert_eq!((ballot.actor(), ballot.request()), (B, request));
            assert_eq!(ballot.options_for(B), [base, field]);
            assert!(ballot.options_for(A).is_empty());
            let mut defender = ObservationCache::new(B);
            let mut attacker = ObservationCache::new(A);
            for viewer in [&mut attacker, &mut defender] {
                viewer
                    .rebuild(host.world, Some(ballot.projection()), |_, _, _, _| None)
                    .unwrap();
            }
            assert!(attacker.observe_view().candidates.is_none());
            let view = defender.observe_view();
            assert_eq!(view.choice_schema, Some(ChoiceSchema::Option));
            for (candidate, zone) in view.candidates.unwrap().iter().zip([base, field]) {
                assert_eq!(candidate.aux, u16::from(zone.0));
                assert_eq!(
                    defender.resolve_handle(host.world, candidate.subject.unwrap()),
                    Some(object)
                );
            }
            let response = TokenDestinationResponse {
                request,
                option: choice as u16,
            };
            assert_eq!(
                host.pending.choose_destination(
                    TokenPlacementContext {
                        world: host.world,
                        zones,
                        fields: &fields,
                        additional_fields: &[],
                        window,
                        accelerations: &[],
                    },
                    &ballot,
                    &attacker,
                    response,
                    |_, _| true,
                ),
                Err(TokenPlayError::WrongDestinationSeat)
            );
            assert_eq!(
                host.pending.choose_destination(
                    TokenPlacementContext {
                        world: host.world,
                        zones,
                        fields: &contested,
                        additional_fields: &[],
                        window,
                        accelerations: &[],
                    },
                    &ballot,
                    &defender,
                    response,
                    |_, _| true,
                ),
                Err(TokenPlayError::StaleDestinationChoice)
            );
            assert_eq!(host.pending.promote(Ok::<_, TokenPlayError>).unwrap(), None);
            host.pending
                .choose_destination(
                    TokenPlacementContext {
                        world: host.world,
                        zones,
                        fields: &fields,
                        additional_fields: &[],
                        window,
                        accelerations: &[],
                    },
                    &ballot,
                    &defender,
                    response,
                    |_, _| true,
                )
                .unwrap();
        } else {
            assert!(!permitted);
        }
        assert_eq!(host.world.locate(physical).unwrap().zone, chain);
        let child = host
            .pending
            .promote(|token| {
                priority.resolve_queued_after_cleanup(producer, token.actor, Some(token))
            })
            .unwrap()
            .unwrap();
        assert_eq!(priority.window(), Window::ReadyToResolve(child));
        let token = priority.begin_resolution(child).unwrap().payload.unwrap();
        assert_eq!(
            (
                token.producer(),
                token.object,
                token.actor,
                token.destination
            ),
            (producer, object, B, expected)
        );
        let entered = token.enter(host.world, zones, false).unwrap();
        assert_eq!(entered.entry.object.entity, physical);
        assert_ne!(entered.entry.object, object);
        assert_eq!(entered.entry.orientation, EXHAUSTED);
        assert_eq!(host.world.locate(physical).unwrap().zone, expected);
        let played = entered.completed_play();
        assert_eq!((played.actor, played.definition), (B, bird));
        assert!(matches!(played.kind, CompletedPlayKind::Token));
        assert_eq!(entered.contested_field(&fields, None), None);
        priority.finish_resolution(child).unwrap();
        assert_eq!(priority.finish_cleanup(child).unwrap(), Window::Main(A));
        let history = TurnHistory::from_pack(pack.body, 2).unwrap();
        let facts = BoardFacts::default();
        let board = rules.view(
            host.world,
            BoardServices {
                history: &history,
                resources: None,
                facts: &facts,
            },
        );
        assert_eq!(
            board.derived_stat(
                played.object,
                pack_symbol(pack.body, "stat", "might").unwrap()
            ),
            Some(1)
        );
        assert_eq!(
            board.has_keyword(
                played.object,
                pack_symbol(pack.body, "keyword", "Deflect").unwrap()
            ),
            Some(true)
        );
        if choice == 1 {
            assert_bird_deflect(&pack, host.world, zones, played.object);
        }
    }
}

fn assert_bird_deflect(pack: &PackView<'_>, world: &mut WorldState, zones: Zones, bird: EntityRef) {
    let spells = Spells::from_pack(pack.body, zones).unwrap();
    let runes = RuneRules::read(pack, zones).unwrap();
    let rules = BoardModel::from_archive(pack.body).unwrap();
    let history = TurnHistory::from_pack(pack.body, 2).unwrap();
    let facts = BoardFacts::default();
    let board = rules.spells(BoardServices {
        history: &history,
        facts: &facts,
        resources: None,
    });
    let priority = Priority::<CastSpell>::new(A).unwrap();
    let mut pools = ResourcePools::default();
    pools.set(A, runes.energy(), 9).unwrap();
    pools.set(A, runes.power(RuneDomain::Fury), 2).unwrap();
    pools.set(A, runes.wild(), 2).unwrap();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let slot = world.members(hand).unwrap().len() as u16;
    let card = definition(pack.body, "riftbound:falling-star");
    let source = world
        .add_entity(
            EntityState {
                definition: card,
                owner: A,
                controller: A,
                keywords: rules.printed_keywords(card).unwrap(),
                ..Default::default()
            },
            Location { zone: hand, slot },
        )
        .unwrap();
    let source = world.bind_entity(source).unwrap();
    let context = SpellContext {
        world,
        pools: &mut pools,
        rune_rules: &runes,
        board: &board,
    };
    let option = spells
        .discover(&context, &priority, A)
        .unwrap()
        .options
        .into_iter()
        .find(|option| option.source == source)
        .unwrap();
    let SpellDeclaration::Ordered(ballot) = spells
        .begin_declaration(&context, &priority, option, NonZeroU32::new(1).unwrap())
        .unwrap()
    else {
        panic!("Falling Star opens the first ordered spell role");
    };
    let mut observer = ObservationCache::new(A);
    observer
        .rebuild(context.world, Some(ballot.projection()), |_, _, _, _| None)
        .unwrap();
    let candidate = observer
        .observe_view()
        .candidates
        .unwrap()
        .iter()
        .copied()
        .find(|candidate| {
            candidate
                .subject
                .and_then(|handle| observer.resolve_handle(context.world, handle))
                == Some(bird)
        })
        .unwrap();
    assert_eq!(candidate.cost_ref, 1);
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

#[test]
#[ignore = "requires signed V136 Lillia movement and Sprite token rules"]
fn v136_lillia_sprite_opens_a_showdown_after_entering_the_abandoned_site() {
    use crate::{
        ballots::PriorityActionKind,
        duel::{RiftboundSession, SessionInput, SessionProgress},
    };

    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = Duel::from_opening(&pack, open(&pack)).unwrap();
    let site = duel.zones().fields[0];
    let base = duel.zones().owned(A, SeatZone::Base).unwrap();
    let lillia = duel
        .entry
        .world
        .add_entity(
            EntityState {
                definition: definition(pack.body, "riftbound:lillia-fae-fawn"),
                owner: A,
                controller: A,
                orientation: READY,
                ..EntityState::default()
            },
            Location {
                zone: site,
                slot: 0,
            },
        )
        .unwrap();
    duel.fields[0].controller = Some(A);
    duel.sync_site_controllers();
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let mut movement = duel
        .prepare_move(
            MoveCommand {
                actor: A,
                destination: base,
            },
            routes,
        )
        .unwrap();
    let MoveCommit::Applied(receipt) = duel.commit_move(&mut movement, &[0], routes).unwrap()
    else {
        panic!("Lillia must be able to return to her base");
    };
    duel.capture_moved(receipt).unwrap();
    assert_eq!(duel.world().locate(lillia).unwrap().zone, base);
    assert_eq!(duel.battlefield_control()[0].controller, None);
    let mut session = RiftboundSession::new(duel);
    for actor in [A, B] {
        let SessionProgress::Choice(request) = session.advance().unwrap() else {
            panic!("Lillia's movement trigger must open responses");
        };
        assert_eq!(request.actor, actor);
        let pass = session
            .observe(actor)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|action| action.kind == PriorityActionKind::Pass as u16)
            .unwrap();
        session
            .submit(actor, request.request, &SessionInput::Option(pass as u16))
            .unwrap();
    }
    assert!(matches!(
        session.advance().unwrap(),
        SessionProgress::Choice(_)
    ));
    let duel = session.duel();
    assert_eq!(duel.turn().priority().window(), Window::ShowdownFocus(A));
    let showdown = duel.turn().priority().showdown().unwrap();
    assert_eq!((showdown.battlefield, showdown.attacker), (site, A));
    let [sprite] = duel.world().members(site).unwrap() else {
        panic!("the token must enter the battlefield vacated by Lillia");
    };
    assert_eq!(
        duel.world().entity(*sprite).unwrap().definition,
        definition(pack.body, "riftbound:sprite")
    );
}
