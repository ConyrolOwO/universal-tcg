use std::{collections::BTreeMap, fs};

use tcg_core::{
    EntityId, EntityState,
    play::PaymentFact,
    random::{ScriptedRng, Xoshiro256PlusPlus},
};
use tcg_pack::{
    DeckEntry, DeckMeta, DeckSpec, PackView,
    game_pack::{PackBytes, read_pack},
};

use super::*;
use crate::{
    history::TurnHistory,
    resources::RuneActionKind,
    setup::{DuelEntry, Opening},
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const SNAPSHOT: &str = "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f";

fn archived() -> PackBytes {
    let file = std::env::var_os("TCG_RIFTBOUND_DEPLOYMENT_PACK")
        .expect("set TCG_RIFTBOUND_DEPLOYMENT_PACK to the archived V136 candidate");
    let data = fs::read(file).unwrap();
    let mut archive = PackBytes::with_capacity(data.len());
    archive.extend_from_slice(&data);
    archive
}

fn legal_deck() -> DeckSpec {
    let card = |slug, count| DeckEntry {
        card_id: format!("riftbound:{slug}"),
        count,
        preferred_printing_id: None,
    };
    let fillers = [
        "playful-phantom",
        "clockwork-keeper",
        "forecaster",
        "icevale-archer",
        "lonely-poro",
        "mournful-witness",
        "mutated-mouser",
        "otterpus",
        "plundering-poro",
        "scuttle-crab",
        "stalwart-poro",
        "steel-paws",
        "watchful-sentry",
    ];
    let sections = [
        ("legend", vec![card("bashful-bloom", 1)]),
        ("chosen_champion", vec![card("lillia-fae-fawn", 1)]),
        (
            "main",
            fillers.into_iter().map(|slug| card(slug, 3)).collect(),
        ),
        (
            "runes",
            ["mind-rune", "calm-rune"]
                .into_iter()
                .cycle()
                .take(12)
                .map(|slug| card(slug, 1))
                .collect(),
        ),
        (
            "battlefields",
            [
                "black-flame-altar",
                "void-gate",
                "heisho-shell-of-the-world",
            ]
            .into_iter()
            .map(|slug| card(slug, 1))
            .collect(),
        ),
    ];
    DeckSpec {
        game_id: "riftbound".into(),
        name: "Bashful Bloom V136".into(),
        target_format: Some("standard".into()),
        sections: BTreeMap::from_iter(sections.map(|(key, cards)| (key.into(), cards))),
        metadata: DeckMeta::default(),
    }
}

fn open<R: tcg_core::random::RngSource + Clone>(pack: &PackView<'_>, rng: R) -> DuelEntry<R> {
    let deck = legal_deck();
    let mut opening = Opening::new(pack, [&deck, &deck], Some(A), rng).unwrap();
    for seat in [A, B] {
        let request = opening.observe(seat).unwrap().request_id.unwrap();
        opening.submit_mulligan(seat, request, &[]).unwrap();
    }
    opening.finish_empty_beginning().unwrap();
    opening.into_first_main().unwrap()
}

fn owned(zones: Zones, player: SeatId, role: SeatZone) -> ZoneId {
    zones.owned(player, role).unwrap()
}

fn printed(pack: &ArchivedGamePack, slug: &str) -> CardDefId {
    let key = format!("riftbound:{slug}");
    let index = pack
        .cards
        .iter()
        .position(|card| pack.strings[card.card_id.to_native() as usize].as_str() == key)
        .unwrap();
    CardDefId(index as u32)
}

fn put(
    world: &mut WorldState,
    pack: &ArchivedGamePack,
    slug: &str,
    owner: SeatId,
    zone: ZoneId,
) -> EntityRef {
    let slot = world.members(zone).unwrap().len() as u16;
    let entity = world
        .add_entity(
            EntityState {
                definition: printed(pack, slug),
                owner,
                controller: owner,
                orientation: READY,
                ..EntityState::default()
            },
            Location { zone, slot },
        )
        .unwrap();
    world.bind_entity(entity).unwrap()
}

/// Layout and physical counters matching V1's `create_published_targeted_match`
/// V136 fixture, release 6fe85e10ada22… with a chosen Lillia when specified.
fn directed(
    pack: &PackView<'_>,
    slug: &str,
    champion: bool,
    runes: &[&str],
) -> (WorldState, Zones, EntityRef) {
    let entry = open(pack, Xoshiro256PlusPlus::from_seed(1));
    let zones = entry.zones;
    let mut world = WorldState::new(2).unwrap();
    for id in 0..entry.world.zone_count() {
        world
            .add_zone(entry.world.zone(ZoneId(id)).unwrap())
            .unwrap();
    }
    for (slug, seat, zone) in [
        ("black-flame-altar", A, zones.battlefield_cards),
        ("ornn-s-forge", B, zones.battlefield_cards),
        ("herald-of-the-arcane", A, owned(zones, A, SeatZone::Legend)),
        ("defender-of-tomorrow", B, owned(zones, B, SeatZone::Legend)),
    ] {
        put(&mut world, pack.body, slug, seat, zone);
    }
    for seat in [A, B] {
        for slug in [
            "veteran-poro",
            "laurent-bladekeeper",
            "harnessed-dragon",
            "veteran-poro",
        ] {
            put(
                &mut world,
                pack.body,
                slug,
                seat,
                owned(zones, seat, SeatZone::Deck),
            );
        }
        for _ in 0..4 {
            put(
                &mut world,
                pack.body,
                "order-rune",
                seat,
                owned(zones, seat, SeatZone::RuneDeck),
            );
        }
    }
    for seat in [A, B] {
        put(
            &mut world,
            pack.body,
            "veteran-poro",
            seat,
            owned(zones, seat, SeatZone::Base),
        );
    }
    put(
        &mut world,
        pack.body,
        "harnessed-dragon",
        B,
        zones.fields[0],
    );
    let origin = owned(
        zones,
        A,
        if champion {
            SeatZone::Champion
        } else {
            SeatZone::Hand
        },
    );
    let source = put(&mut world, pack.body, slug, A, origin);
    assert_eq!(source.entity.0 + 1, 24);
    for slug in runes {
        put(
            &mut world,
            pack.body,
            slug,
            A,
            owned(zones, A, SeatZone::Runes),
        );
    }
    (world, zones, source)
}

struct Board([Option<SeatId>; 2], Zones);

struct View<'a>(&'a WorldState);

impl ExprHost for View<'_> {
    fn is_live(&self, entity: EntityRef) -> bool {
        self.0.resolve_entity(entity).is_some()
    }
    fn entities(&self) -> Vec<EntityRef> {
        self.0
            .entities()
            .filter_map(|(id, _)| self.0.bind_entity(id))
            .collect()
    }
    fn entity_zone(&self, entity: EntityRef) -> Option<ZoneId> {
        self.0.resolve_entity(entity)?;
        self.0.locate(entity.entity).map(|at| at.zone)
    }
    fn zone(&self, kind: u32, owner: Option<SeatId>) -> Option<ZoneId> {
        (0..self.0.zone_count()).map(ZoneId).find(|&id| {
            self.0
                .zone(id)
                .is_some_and(|zone| u32::from(zone.kind) == kind && zone.owner == owner)
        })
    }
}

impl DeploymentState for Board {
    fn expressions<'s>(&'s self, world: &'s WorldState) -> impl ExprHost + 's {
        View(world)
    }
    fn battlefield_controller(&self, _: &WorldState, zone: ZoneId) -> Option<SeatId> {
        self.1
            .fields
            .iter()
            .position(|&field| field == zone)
            .and_then(|index| self.0[index])
    }
}

fn productions(receipt: &PaymentReceipt) -> Vec<(RuneActionKind, u16)> {
    receipt
        .stages
        .iter()
        .flatten()
        .filter_map(|fact| match fact {
            PaymentFact::Activated { ability, source } => Some((
                RuneActionKind::from_code(*ability).unwrap(),
                source.entity.0 + 1,
            )),
            _ => None,
        })
        .collect()
}

#[test]
#[ignore = "requires the real V136 archive in TCG_RIFTBOUND_DEPLOYMENT_PACK"]
fn v136_chosen_lillia_and_normal_gear_enter_after_unanswerable_chain() {
    let bytes = archived();
    let pack = read_pack(&bytes).unwrap();
    assert_eq!(pack.header.snapshot_id, SNAPSHOT);
    let lillia_runes = [
        "mind-rune",
        "mind-rune",
        "mind-rune",
        "order-rune",
        "mind-rune",
        "mind-rune",
    ];
    // Final V1 fact digests at the first post-deployment Main ballot.
    for (slug, champion, accelerate, ready, energy, rune_names, digest) in [
        (
            "lillia-fae-fawn",
            true,
            false,
            EXHAUSTED,
            3,
            lillia_runes.as_slice(),
            "22d36f54b55a58b1c4f4658f432f974032e265b200686d3a5ad88a877fc2a0cc",
        ),
        (
            "lillia-fae-fawn",
            true,
            true,
            READY,
            4,
            lillia_runes.as_slice(),
            "2ffff96504174d9a23cc65b314ee789fac05dc9422d74de9b4d26f3adfd8b788",
        ),
        (
            "hextech-formula",
            false,
            false,
            EXHAUSTED,
            2,
            ["mind-rune", "mind-rune", "order-rune"].as_slice(),
            "fa5efe1c71647e85222025da9da9c6a24f1f633341382875f1b5612806431952",
        ),
        (
            "energy-conduit",
            false,
            false,
            READY,
            3,
            ["mind-rune", "mind-rune", "mind-rune", "order-rune"].as_slice(),
            "145ad278d469fce0915656d57e9be5f65d56204c14be4d12b1852d21f8f851d3",
        ),
        (
            "apprentice-smith",
            false,
            false,
            EXHAUSTED,
            2,
            ["calm-rune", "calm-rune", "order-rune"].as_slice(),
            "bcad4fac0718750d41cc5e17bf2336809b4e6f98e2faaf450999d5754da1765a",
        ),
    ] {
        let (mut world, zones, source) = directed(&pack, slug, champion, rune_names);
        let runes = RuneRules::read(&pack, zones).unwrap();
        let board = Board([Some(B), None], zones);
        let mut pools = ResourcePools::default();
        let mut priority = Priority::<AnnouncedDeployment>::new(A).unwrap();
        let rules = Deployments::from_pack(pack.body, zones).unwrap();
        let mut context = DeploymentContext {
            world: &mut world,
            pools: &mut pools,
            runes: &runes,
            board: &board,
        };
        let choice = DeploymentChoice {
            actor: A,
            source,
            destination: owned(zones, A, SeatZone::Base),
            accelerate,
        };
        let options = rules.options(&context, &priority, A);
        let option = options
            .iter()
            .find(|option| option.choice == choice)
            .unwrap_or_else(|| panic!("missing native option for {slug} ({digest})"));
        assert_eq!(
            (option.energy, option.power),
            (energy, u32::from(accelerate))
        );
        assert!(rules.options(&context, &priority, B).is_empty());
        let wrong = DeploymentChoice {
            destination: zones.fields[0],
            ..choice
        };
        assert!(matches!(
            rules.quote(&mut context, &priority, wrong),
            Err(DeploymentError::InvalidDestination)
        ));
        let quote = rules.quote(&mut context, &priority, choice).unwrap();
        assert!(context.world.resolve_entity(source).is_some());
        assert_eq!(*context.pools, ResourcePools::default());
        let id = rules.announce(&mut context, &mut priority, choice).unwrap();
        assert_eq!(id.get(), 1);
        assert_eq!(priority.window(), Window::ReadyToResolve(id));
        assert!(rules.options(&context, &priority, A).is_empty());
        let item = &priority.chain()[0].payload;
        let definition = printed(pack.body, slug);
        let expected_kind = if matches!(slug, "hextech-formula" | "energy-conduit") {
            DeploymentKind::Gear
        } else {
            DeploymentKind::Unit
        };
        assert_eq!(item.kind, expected_kind);
        assert_eq!(item.definition, definition);
        assert_eq!(
            item.placement.origin,
            owned(
                zones,
                A,
                if champion {
                    SeatZone::Champion
                } else {
                    SeatZone::Hand
                }
            )
        );
        assert_eq!(
            context.world.locate(source.entity).unwrap().zone,
            owned(zones, A, SeatZone::Chain)
        );
        assert_eq!(item.paid.receipt, quote);
        assert_eq!(item.paid.receipt.spent_amount(A, runes.energy()), energy);
        assert_eq!(
            item.paid
                .receipt
                .spent_amount(A, runes.power(RuneDomain::Mind)),
            u32::from(accelerate)
        );
        let mut expected = (25..25 + energy as u16)
            .map(|id| (RuneActionKind::Exhaust, id))
            .collect::<Vec<_>>();
        if accelerate {
            expected.push((RuneActionKind::Recycle, 25));
            let spec = read_play_spec(pack.body, definition).unwrap().unwrap();
            let component = spec.entry_after_cost.unwrap().cost.index;
            assert_eq!(quote.component_count(component), 1);
        }
        assert_eq!(productions(&quote), expected);
        let mut history = TurnHistory::from_pack(pack.body, 2).unwrap();
        history
            .record_play(
                pack.body,
                context.world,
                &item.completed_play(NonZeroU16::MIN),
                Some(item.destination),
            )
            .unwrap();
        assert_eq!(
            history.player_metric(
                A,
                pack_symbol(pack.body, "metric", "turn_played_card_type_entries").unwrap()
            ),
            Some(1)
        );
        assert!(
            rules
                .finish_entry(&mut context, &priority, id, item)
                .is_err()
        );
        priority.begin_resolution(id).unwrap();
        let item = &priority.chain()[0].payload;
        let entered = rules
            .finish_entry(&mut context, &priority, id, item)
            .unwrap();
        assert_eq!(entered.destination, choice.destination);
        assert_eq!(entered.from, owned(zones, A, SeatZone::Chain));
        assert_eq!(entered.object.entity, source.entity);
        assert!(context.world.resolve_entity(item.paid.source).is_none());
        assert_eq!(
            context
                .world
                .resolve_entity(entered.object)
                .unwrap()
                .orientation,
            ready
        );
        assert!(
            rules
                .finish_entry(&mut context, &priority, id, item)
                .is_err()
        );
        assert_eq!(
            context.world.locate(source.entity).unwrap().zone,
            choice.destination
        );
        assert!(context.world.members(entered.from).unwrap().is_empty());
        priority.finish_resolution(id).unwrap();
        assert_eq!(priority.finish_cleanup(id).unwrap(), Window::Main(A));
    }
}

#[test]
#[ignore = "requires the real V136 archive in TCG_RIFTBOUND_DEPLOYMENT_PACK"]
fn v136_printed_base_rules_unit_and_controlled_battlefield() {
    let bytes = archived();
    let pack = read_pack(&bytes).unwrap();
    let picks = include_str!("../setup/tests/v136-seed-1.txt")
        .lines()
        .find_map(|line| line.strip_prefix("random|"))
        .unwrap();
    let words = picks
        .split(',')
        .map(|pick| {
            let (limit, value) = pick.split_once(':').unwrap();
            let limit: u128 = limit.parse().unwrap();
            let value: u128 = value.parse().unwrap();
            ((((value * 2) + 1) << 63) / limit) as u64
        })
        .collect::<Vec<_>>();
    let entry = open(&pack, ScriptedRng::new(&words));
    let mut world = entry.world;
    let zones = entry.zones;
    let base = owned(zones, A, SeatZone::Base);
    let runes = RuneRules::read(&pack, zones).unwrap();
    let rules = Deployments::from_pack(pack.body, zones).unwrap();
    let board = Board([Some(A), None], zones);
    let mut pools = ResourcePools::default();
    pools.set(A, runes.energy(), 9).unwrap();
    pools.set(A, runes.power(RuneDomain::Calm), 3).unwrap();
    let mut priority = Priority::<AnnouncedDeployment>::new(A).unwrap();
    let source = world.bind_entity(EntityId(4)).unwrap();
    assert_eq!(
        world.resolve_entity(source).unwrap().definition,
        printed(pack.body, "playful-phantom")
    );
    let mut context = DeploymentContext {
        world: &mut world,
        pools: &mut pools,
        runes: &runes,
        board: &board,
    };
    let choices = rules.options(&context, &priority, A);
    let destinations = choices
        .iter()
        .filter(|choice| choice.choice.source == source)
        .map(|option| option.choice.destination)
        .collect::<Vec<_>>();
    assert_eq!(destinations, [base, zones.fields[0]]);
    let choice = DeploymentChoice {
        actor: A,
        source,
        destination: base,
        accelerate: false,
    };
    let id = rules.announce(&mut context, &mut priority, choice).unwrap();
    assert_eq!(id.get(), 1);
    assert_eq!(priority.window(), Window::ReadyToResolve(id));
    let receipt = &priority.chain()[0].payload.paid.receipt;
    assert_eq!(receipt.spent_amount(A, runes.energy()), 5);
    assert!(productions(receipt).is_empty());
    priority.begin_resolution(id).unwrap();
    let entry = rules
        .finish_entry(&mut context, &priority, id, &priority.chain()[0].payload)
        .unwrap();
    assert_eq!(
        (
            entry.object.entity.0 + 1,
            entry.destination,
            entry.orientation
        ),
        (5, base, EXHAUSTED)
    );
}
