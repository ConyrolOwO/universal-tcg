use std::{fs, num::NonZeroU32, sync::OnceLock};

use tcg_core::{
    EntityState, IncarnationChange,
    events::{Event, EventKind, IntentKind, LkiSnapshot, TimingFlag},
    play::ResourcePools,
    random::Xoshiro256PlusPlus,
};
use tcg_ir::{
    eval::ExprHost,
    vm::{HostStep, Origin, OutcomeStatus, Progress, VmError, VmHost, VmOutcome},
};
use tcg_pack::{
    ArchivedGamePack, DeckSpec, PackView,
    game_pack::{PackBytes, read_pack},
};

use crate::{
    hidden::{HiddenSite, HideChoice, HideContext, HideWindow},
    movement::BattlefieldControl,
    pack_symbol,
    priority::Priority,
    resources::RuneRules,
    setup::{Opening, READY},
    triggers::{
        Committed, TriggerError, TriggerSubject, Triggers,
        opponent_ballot::{
            OpponentBallot, OpponentBallotContext, OpponentBallotError, OpponentPlacement,
            OpponentRequest, OpponentResponse,
        },
    },
    turn::EXHAUSTED,
};

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const BOTH: SeatMask = SeatMask::from_bits(3);
const SNAPSHOT: &str = "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f";

fn archive() -> PackView<'static> {
    static BYTES: OnceLock<PackBytes> = OnceLock::new();
    let view = read_pack(BYTES.get_or_init(|| {
        let archive = std::env::var_os("TCG_RIFTBOUND_INFORMATION_PACK").unwrap();
        let bytes = fs::read(archive).unwrap();
        let mut aligned = PackBytes::with_capacity(bytes.len());
        aligned.extend_from_slice(&bytes);
        aligned
    }))
    .unwrap();
    assert_eq!(
        (view.header.game_id, view.header.snapshot_id),
        ("riftbound", SNAPSHOT)
    );
    view
}

fn native_layout(pack: &PackView<'_>) -> (WorldState, Zones) {
    let raw: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../tcg_database/games/riftbound/decks/tournament/manila-05.json"
    ))
    .unwrap();
    let deck: DeckSpec = serde_json::from_value(raw["deck"].clone()).unwrap();
    let mut opening = Opening::new(
        pack,
        [&deck, &deck],
        Some(B),
        Xoshiro256PlusPlus::from_seed(1),
    )
    .unwrap();
    for seat in [B, A] {
        let request = opening.observe(seat).unwrap().request_id.unwrap();
        opening.submit_mulligan(seat, request, &[]).unwrap();
    }
    opening.finish_empty_beginning().unwrap();
    let first = opening.into_first_main().unwrap();
    let mut world = WorldState::new(2).unwrap();
    for id in 0..first.world.zone_count() {
        world
            .add_zone(first.world.zone(ZoneId(id)).unwrap())
            .unwrap();
    }
    (world, first.zones)
}

fn definition(pack: &ArchivedGamePack, slug: &str) -> CardDefId {
    let key = format!("riftbound:{slug}");
    CardDefId(
        pack.cards
            .iter()
            .position(|card| pack.strings[card.card_id.to_native() as usize].as_str() == key)
            .unwrap() as u32,
    )
}

fn put(
    pack: &ArchivedGamePack,
    world: &mut WorldState,
    zone: ZoneId,
    seat: SeatId,
    slug: &str,
    orientation: u8,
) -> EntityRef {
    let entity = world
        .add_entity(
            EntityState {
                definition: definition(pack, slug),
                owner: seat,
                controller: seat,
                orientation,
                ..Default::default()
            },
            Location {
                zone,
                slot: world.members(zone).unwrap().len() as u16,
            },
        )
        .unwrap();
    world.bind_entity(entity).unwrap()
}

fn begin_resolution<T>(priority: &mut Priority<T>, id: ChainId) {
    while let Some(seat) = priority.window().seat() {
        priority.pass(seat).unwrap();
    }
    priority.begin_resolution(id).unwrap();
}

fn opposed_sites(zones: Zones) -> [HiddenSite; 2] {
    zones.fields.map(|site| {
        HiddenSite::from(BattlefieldControl {
            site,
            controller: Some(B),
        })
    })
}

fn rebuild(observer: &mut ObservationCache, world: &WorldState, view: &InformationView<'_, '_>) {
    observer
        .rebuild(world, None, |seat, entity, location, spec| {
            view.visibility(seat, entity, location, spec)
        })
        .unwrap();
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_INFORMATION_PACK"]
fn v136_hand_snapshot_and_viewing_permission_keep_existing_and_future_back_aliases() {
    let pack = archive();
    let (mut world, zones) = native_layout(&pack);
    let runes = RuneRules::read(&pack, zones).unwrap();
    let mut pools = ResourcePools::default();
    let mut scopes = InformationScopes::default();
    let mut hidden = HiddenCards::from_pack(pack.body, zones).unwrap();
    let mut observer = ObservationCache::new(A);
    let mut owner = ObservationCache::new(B);
    let mut priority = Priority::<()>::new(B).unwrap();
    let sites = opposed_sites(zones);
    let hand = zones.owned(B, SeatZone::Hand).unwrap();
    let rune_zone = zones.owned(B, SeatZone::Runes).unwrap();
    let deck = zones.owned(B, SeatZone::Deck).unwrap();
    let consult = put(pack.body, &mut world, hand, B, "consult-the-past", READY);
    let blade = put(pack.body, &mut world, hand, B, "hidden-blade", READY);
    let poro = put(pack.body, &mut world, hand, B, "veteran-poro", READY);
    let later = put(pack.body, &mut world, deck, B, "pakaa-cub", READY);
    put(pack.body, &mut world, rune_zone, B, "mind-rune", EXHAUSTED);
    put(pack.body, &mut world, rune_zone, B, "order-rune", EXHAUSTED);

    hidden
        .commit(
            &mut HideContext {
                world: &mut world,
                pools: &mut pools,
                runes: &runes,
            },
            &HideWindow {
                priority: &priority,
                turn: 12,
                sites: &sites,
            },
            HideChoice {
                actor: B,
                source: consult,
                site: zones.fields[0],
            },
            None,
        )
        .unwrap();
    let pre = scopes.view(&world, &hidden, priority.window(), 12);
    rebuild(&mut observer, &world, &pre);
    let pre_card = pre.observed_facedown(&observer).next().unwrap();
    assert_eq!(pre_card.face, None);

    priority.begin_trigger_placement().unwrap();
    let item = priority.place_trigger(A, ()).unwrap();
    priority.finish_trigger_placement().unwrap();
    begin_resolution(&mut priority, item);
    let reveal = VmIntent::RevealZoneForResolution {
        zone: hand,
        audience: Audience::All,
    };
    assert_eq!(
        scopes.apply(&world, zones, Window::Main(B), 12, &reveal),
        Err(InformationError::WrongWindow)
    );
    let mut exact = vec![
        definition(pack.body, "hidden-blade"),
        definition(pack.body, "veteran-poro"),
    ];
    exact.sort_unstable_by_key(|def| def.0);
    assert_eq!(
        scopes
            .apply(&world, zones, priority.window(), 12, &reveal)
            .unwrap(),
        InformationChange::HandRevealed(HandRevealed {
            item,
            player: B,
            audience: BOTH,
            cards: exact
        })
    );
    for (card, zone, slot) in [(poro, deck, 1), (later, hand, 1), (poro, hand, 2)] {
        world
            .move_entity(
                card.entity,
                Location { zone, slot },
                IncarnationChange::Preserve,
            )
            .unwrap();
        scopes.prune_departures(&world);
    }
    let live = scopes.view(&world, &hidden, priority.window(), 12);
    rebuild(&mut observer, &world, &live);
    let temporary = observer.observe_view().cards_in(hand).unwrap();
    assert_eq!(temporary.len(), 1);
    assert_eq!(
        temporary[0].definition,
        definition(pack.body, "hidden-blade")
    );
    assert_eq!(temporary[0].anchor.slot, None);

    let grant = VmIntent::GrantControlledZoneVisibilityUntilTurnEnd {
        zone_kind: pack_symbol(pack.body, "zone", "concealed").unwrap(),
        controller: B,
        viewer: A,
    };
    assert_eq!(
        scopes
            .apply(&world, zones, priority.window(), 12, &grant)
            .unwrap(),
        InformationChange::FacedownViewingGranted(FacedownViewingGranted {
            viewer: A,
            player: B,
            turn: 12
        })
    );
    assert_eq!(
        scopes
            .apply(&world, zones, priority.window(), 12, &grant)
            .unwrap(),
        InformationChange::AlreadyGranted
    );
    let live = scopes.view(&world, &hidden, priority.window(), 12);
    rebuild(&mut observer, &world, &live);
    let known = live.observed_facedown(&observer).next().unwrap();
    assert_eq!(
        (known.back, known.face),
        (
            pre_card.back,
            Some(definition(pack.body, "consult-the-past"))
        )
    );
    priority.finish_resolution(item).unwrap();
    assert_eq!(
        scopes.close_hand_reveals(priority.window()).unwrap(),
        vec![HandRevealEnded {
            item,
            player: B,
            audience: BOTH
        }]
    );
    assert!(
        scopes
            .close_hand_reveals(priority.window())
            .unwrap()
            .is_empty()
    );
    priority.finish_cleanup(item).unwrap();
    assert_eq!(priority.window(), Window::Main(B));

    hidden
        .commit(
            &mut HideContext {
                world: &mut world,
                pools: &mut pools,
                runes: &runes,
            },
            &HideWindow {
                priority: &priority,
                turn: 12,
                sites: &sites,
            },
            HideChoice {
                actor: B,
                source: blade,
                site: zones.fields[1],
            },
            None,
        )
        .unwrap();
    let live = scopes.view(&world, &hidden, priority.window(), 12);
    rebuild(&mut observer, &world, &live);
    assert!(observer.observe_view().cards_in(hand).unwrap().is_empty());
    let known: Vec<_> = live.observed_facedown(&observer).collect();
    assert_eq!(
        known.iter().map(|card| card.face).collect::<Vec<_>>(),
        vec![
            Some(definition(pack.body, "consult-the-past")),
            Some(definition(pack.body, "hidden-blade"))
        ]
    );

    priority.finish_main(B).unwrap();
    priority.begin_turn(A).unwrap();
    scopes.expire_turn(13);
    let expired = scopes.view(&world, &hidden, priority.window(), 13);
    let expired_backs: Vec<_> = expired.observed_facedown(&observer).collect();
    assert_eq!(
        expired_backs
            .iter()
            .map(|card| (card.back, card.face))
            .collect::<Vec<_>>(),
        known
            .iter()
            .map(|card| (card.back, None))
            .collect::<Vec<_>>()
    );
    rebuild(&mut observer, &world, &expired);
    rebuild(&mut owner, &world, &expired);
    for site in zones.concealed {
        assert!(observer.observe_view().cards_in(site).unwrap().is_empty());
        assert_eq!(owner.observe_view().cards_in(site).unwrap().len(), 1);
    }
}

struct DeathHost<'a> {
    world: &'a WorldState,
    intents: Vec<(Origin, VmIntent)>,
}

impl ExprHost for DeathHost<'_> {
    fn entities(&self) -> Vec<EntityRef> {
        self.world
            .entities()
            .filter_map(|(id, _)| self.world.bind_entity(id))
            .collect()
    }

    fn card_definition(&self, entity: EntityRef) -> Option<CardDefId> {
        self.world
            .resolve_entity(entity)
            .map(|state| state.definition)
    }

    fn entity_zone(&self, entity: EntityRef) -> Option<ZoneId> {
        self.world.resolve_entity(entity)?;
        self.world
            .locate(entity.entity)
            .map(|location| location.zone)
    }

    fn zone_kind(&self, zone: ZoneId) -> Option<u32> {
        self.world.zone(zone).map(|zone| u32::from(zone.kind))
    }

    fn zone(&self, kind: u32, owner: Option<SeatId>) -> Option<ZoneId> {
        (0..self.world.zone_count()).map(ZoneId).find(|&zone| {
            self.world
                .zone(zone)
                .is_some_and(|spec| u32::from(spec.kind) == kind && spec.owner == owner)
        })
    }

    fn opponent(&self, player: SeatId) -> Option<SeatId> {
        (self.world.seat_count() == 2 && player.index() < 2)
            .then(|| SeatId::new(player.index() ^ 1))
            .flatten()
    }
}

impl VmHost for DeathHost<'_> {
    fn emit(&mut self, origin: Origin, intent: VmIntent) -> Result<HostStep<VmOutcome>, VmError> {
        self.intents.push((origin, intent));
        Ok(HostStep::Complete(VmOutcome {
            status: OutcomeStatus::Applied,
            actual_count: 1,
            excess: 0,
            destination: None,
            lki: None,
        }))
    }
}

#[test]
#[ignore = "requires signed Scuttle Crab at TCG_RIFTBOUND_INFORMATION_PACK"]
fn v136_scuttle_death_requires_private_opponent_before_chain_and_executes_archived_order() {
    let pack = archive();
    let (mut world, zones) = native_layout(&pack);
    let source = put(
        pack.body,
        &mut world,
        zones.fields[0],
        A,
        "scuttle-crab",
        READY,
    );
    let trash = zones.owned(A, SeatZone::Trash).unwrap();
    let hand = zones.owned(B, SeatZone::Hand).unwrap();
    let prior = LkiSnapshot {
        entity: source,
        state: *world.resolve_entity(source).unwrap(),
        location: world.locate(source.entity).unwrap(),
        derived: None,
    };
    world
        .move_entity(
            source.entity,
            Location {
                zone: trash,
                slot: 0,
            },
            IncarnationChange::Advance,
        )
        .unwrap();
    let event = Event {
        kind: EventKind(pack_symbol(pack.body, "event", "unit_dies").unwrap() as u16),
        intent_kind: IntentKind(0),
        actor: Some(B),
        cause: None,
        audience: BOTH,
        timing: TimingFlag::Last,
        payload: Committed {
            subject: Some(TriggerSubject {
                object: source,
                controller: A,
            }),
            from: Some(zones.fields[0]),
            to: Some(trash),
            ..Committed::default()
        },
        lki: vec![prior],
    };
    let mut host = DeathHost {
        world: &world,
        intents: vec![],
    };
    let mut priority = Priority::new(B).unwrap();
    let triggers = Triggers::from_archive(pack.body).unwrap();
    let pending = triggers
        .capture(&world, &host, &event, B, |_, _| 0)
        .unwrap();
    assert_eq!(pending.len(), 1);
    assert!(matches!(
        triggers.prepare(pending[0].clone(), &host, OpponentBallot::announcement()),
        Err(TriggerError::InvalidPlayerTarget)
    ));
    assert!(matches!(
        triggers.prepare_with_player(
            pending[0].clone(),
            &host,
            OpponentBallot::announcement(),
            Some(A)
        ),
        Err(TriggerError::InvalidPlayerTarget)
    ));
    priority.begin_trigger_placement().unwrap();
    let context = OpponentBallotContext {
        world: &world,
        host: &host,
        placement: OpponentPlacement {
            pending: &pending,
            active: B,
            window: priority.window(),
        },
    };
    let request = NonZeroU32::new(19).unwrap();
    let ballot = OpponentBallot::offer(
        &triggers,
        &context,
        OpponentRequest {
            request,
            index: 0,
            chooser: A,
        },
    )
    .unwrap()
    .unwrap();
    let mut a = ObservationCache::new(A);
    let mut b = ObservationCache::new(B);
    for observer in [&mut a, &mut b] {
        observer
            .rebuild(&world, Some(ballot.projection()), |_, _, _, _| None)
            .unwrap();
    }
    assert!(priority.chain().is_empty());
    assert!(b.observe_view().candidates.is_none());
    let offered = a.observe_view().candidates.unwrap();
    assert_eq!(offered.len(), 1);
    assert_eq!(offered[0].aux, u16::from(B.index()));
    assert_eq!((offered[0].subject, offered[0].target), (None, None));
    let correct = OpponentResponse { request, option: 0 };
    assert!(matches!(
        ballot.bind(&triggers, &context, &b, B, correct),
        Err(OpponentBallotError::WrongSeat)
    ));
    assert!(matches!(
        ballot.bind(
            &triggers,
            &context,
            &a,
            A,
            OpponentResponse {
                request: NonZeroU32::new(18).unwrap(),
                option: 0
            }
        ),
        Err(OpponentBallotError::StaleRequest)
    ));
    let opponent = ballot.bind(&triggers, &context, &a, A, correct).unwrap();
    assert_eq!(opponent, B);
    let prepared = triggers
        .prepare_with_player(
            pending[0].clone(),
            &host,
            OpponentBallot::announcement(),
            Some(opponent),
        )
        .unwrap()
        .unwrap();
    let item = priority.place_trigger(A, prepared.clone()).unwrap();
    priority.finish_trigger_placement().unwrap();
    assert_eq!(priority.chain()[0].payload.player_target(), Some(B));
    begin_resolution(&mut priority, item);
    let mut vm = prepared.start(pack.body, item.get()).unwrap();
    assert!(matches!(
        vm.advance(&mut host, 50).unwrap(),
        Progress::Complete(_)
    ));
    let experience = pack_symbol(pack.body, "resource", "experience").unwrap();
    let expected = [
        VmIntent::RevealZoneForResolution {
            zone: hand,
            audience: Audience::All,
        },
        VmIntent::GrantControlledZoneVisibilityUntilTurnEnd {
            zone_kind: pack_symbol(pack.body, "zone", "concealed").unwrap(),
            controller: B,
            viewer: A,
        },
        VmIntent::AddResource {
            player: A,
            resource: experience,
            count: 1,
        },
    ];
    assert_eq!(
        host.intents,
        expected.map(|intent| (
            Origin {
                actor: A,
                source,
                chain_item: Some(item.get())
            },
            intent
        ))
    );
}
