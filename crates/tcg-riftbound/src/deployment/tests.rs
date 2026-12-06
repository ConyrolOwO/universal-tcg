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

#[path = "tests/default_discounts.rs"]
mod default_discounts;
#[path = "tests/dual_permanents.rs"]
mod dual_permanents;
#[path = "tests/normal_deploy_gear.rs"]
mod normal_deploy_gear;
#[path = "tests/object_cost.rs"]
mod object_cost;
#[path = "tests/reaction.rs"]
mod reaction;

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

struct ClockworkBoard {
    base: Board,
    calm: std::cell::Cell<u32>,
}

impl DeploymentState for ClockworkBoard {
    fn expressions<'s>(&'s self, world: &'s WorldState) -> impl ExprHost + 's {
        self.base.expressions(world)
    }

    fn battlefield_controller(&self, world: &WorldState, zone: ZoneId) -> Option<SeatId> {
        self.base.battlefield_controller(world, zone)
    }

    fn clockwork_calm_price(&self, _: &WorldState, _: DeploymentChoice) -> u32 {
        self.calm.get()
    }
}

fn local_move(world: &mut WorldState, source: EntityRef, zone: ZoneId) -> EntityRef {
    let slot = world.members(zone).unwrap().len() as u16;
    world
        .move_entity(
            source.entity,
            Location { zone, slot },
            IncarnationChange::Advance,
        )
        .unwrap();
    world.bind_entity(source.entity).unwrap()
}

fn clockwork_world(
    pack: &PackView<'_>,
    calm: bool,
    rebate: bool,
) -> (WorldState, Zones, EntityRef) {
    // The read-only oracle fixture first stocked these Runes, then returned
    // them to Rune Deck before adding the two physical payment witnesses.
    let initial = if rebate {
        "ezreal-prodigy"
    } else {
        "clockwork-keeper"
    };
    let initial_runes = if rebate {
        ["mind-rune", "mind-rune", "mind-rune", "order-rune"].as_slice()
    } else {
        ["calm-rune", "calm-rune", "order-rune"].as_slice()
    };
    let (mut world, zones, initial_source) = directed(pack, initial, false, initial_runes);
    let site = owned(zones, A, SeatZone::Runes);
    let library = owned(zones, A, SeatZone::RuneDeck);
    for id in world.members(site).unwrap().to_vec() {
        let reference = world.bind_entity(id).unwrap();
        local_move(&mut world, reference, library);
    }
    let source = if rebate {
        local_move(&mut world, initial_source, owned(zones, A, SeatZone::Base));
        put(
            &mut world,
            pack.body,
            "clockwork-keeper",
            A,
            owned(zones, A, SeatZone::Hand),
        )
    } else {
        initial_source
    };
    for slug in [if calm { "calm-rune" } else { "body-rune" }, "body-rune"] {
        put(&mut world, pack.body, slug, A, site);
    }
    (world, zones, source)
}

#[test]
#[ignore = "requires a signed Clockwork V136 archive in TCG_RIFTBOUND_DEPLOYMENT_PACK"]
fn v136_clockwork_optional_ballots_and_signed_draw_capture() {
    let bytes = archived();
    let pack = read_pack(&bytes).unwrap();
    assert_eq!(pack.header.snapshot_id, SNAPSHOT);
    let definition = printed(pack.body, "clockwork-keeper");
    let spec = read_play_spec(pack.body, definition).unwrap().unwrap();
    let component = spec.repeat_costs[0].id.index;
    let slots = &pack.body.cards[definition.0 as usize].slots;
    let draw = (slots.start.to_native()..slots.start.to_native() + slots.len.to_native())
        .filter_map(|index| {
            tcg_ir::trigger_spec::read_trigger_spec(pack.body, definition, index)
                .ok()
                .flatten()
        })
        .find(|trigger| trigger.event.event.name == "completed_play_before_observers")
        .unwrap();
    let filter = draw.event.completed_play.as_ref().unwrap();

    // V136 oracle `tcg-v136-clockwork-optional-oracle.log`, pinned release
    // 6fe85e10… . The test supplies the measured Ezreal rebate through the board
    // policy without substituting a different card or archived trigger body.
    for (calm, rebate, answer, quoted, digest) in [
        (
            true,
            false,
            OptionalDeploymentAnswer::Pay,
            Some(1),
            "eab25a17cab45efc8d58cb6e249b0829b2e8f96faa153897e4963c436d1c450a",
        ),
        (
            true,
            false,
            OptionalDeploymentAnswer::Skip,
            None,
            "3ed66b09a358ad7159ba4ef2643cbc813e87220696a2e0fd71bfa1e83973efdf",
        ),
        (
            false,
            false,
            OptionalDeploymentAnswer::Skip,
            None,
            "8a4892a576014e764647ba134b5fb1fd880a5dece50195ea6ed9aebe68fa002a",
        ),
        (
            false,
            true,
            OptionalDeploymentAnswer::Pay,
            Some(0),
            "9a1e134c4536cbb2f5903e2bb6dcf6d29a9828592d3ecc61c22885bd4dad934c",
        ),
    ] {
        let (mut world, zones, source) = clockwork_world(&pack, calm, rebate);
        let rules = Deployments::from_pack(pack.body, zones).unwrap();
        let runes = RuneRules::read(&pack, zones).unwrap();
        let board = ClockworkBoard {
            base: Board([None, Some(B)], zones),
            calm: std::cell::Cell::new(u32::from(!rebate)),
        };
        let mut pools = ResourcePools::default();
        let mut priority = Priority::<AnnouncedDeployment>::new(A).unwrap();
        let choice = DeploymentChoice {
            actor: A,
            source,
            destination: owned(zones, A, SeatZone::Base),
            accelerate: false,
        };
        let mut context = DeploymentContext {
            world: &mut world,
            pools: &mut pools,
            runes: &runes,
            board: &board,
        };
        let found = rules
            .options(&context, &priority, A)
            .into_iter()
            .find(|option| option.choice == choice)
            .unwrap_or_else(|| panic!("missing signed source {digest}"));
        assert_eq!((found.energy, found.power), (2, 0));
        let pending = rules
            .optional_payment(&context, &priority, choice)
            .unwrap()
            .unwrap();
        let expected_pay = OptionalDeploymentOption {
            answer: OptionalDeploymentAnswer::Pay,
            calm: Some(u32::from(!rebate)),
        };
        let skip = OptionalDeploymentOption {
            answer: OptionalDeploymentAnswer::Skip,
            calm: None,
        };
        let expected = if calm || rebate {
            vec![expected_pay, skip]
        } else {
            vec![skip]
        };
        assert_eq!(pending.options_for(A), expected);
        assert!(pending.options_for(B).is_empty());
        assert_eq!(pending.choice(), choice);
        let field = owned(zones, A, SeatZone::Runes);
        let library = owned(zones, A, SeatZone::RuneDeck);
        let before = context.world.members(field).unwrap().to_vec();
        let library_before = context.world.members(library).unwrap().to_vec();
        assert!(matches!(
            rules.announce(&mut context, &mut priority, choice),
            Err(DeploymentError::OptionalPaymentRequired)
        ));
        assert!(matches!(
            rules.submit_optional_payment(&mut context, &mut priority, &pending, B, answer),
            Err(DeploymentError::InvalidOptionalPayment)
        ));
        if !calm && !rebate {
            assert!(matches!(
                rules.submit_optional_payment(
                    &mut context,
                    &mut priority,
                    &pending,
                    A,
                    OptionalDeploymentAnswer::Pay
                ),
                Err(DeploymentError::InvalidOptionalPayment)
            ));
        }
        assert_eq!(
            context.world.locate(source.entity).unwrap().zone,
            owned(zones, A, SeatZone::Hand)
        );
        assert_eq!(context.world.members(field).unwrap(), before);
        assert_eq!(*context.pools, ResourcePools::default());
        assert!(priority.chain().is_empty());

        let id = rules
            .submit_optional_payment(&mut context, &mut priority, &pending, A, answer)
            .unwrap();
        assert_eq!(priority.window(), Window::ReadyToResolve(id));
        let item = &priority.chain()[0].payload;
        let unit = item.paid.source;
        assert_eq!(
            context.world.locate(source.entity).unwrap().zone,
            owned(zones, A, SeatZone::Chain)
        );
        assert_eq!(item.optional_calm_paid, quoted);
        let pay = matches!(answer, OptionalDeploymentAnswer::Pay);
        let receipt = &item.paid.receipt;
        assert_eq!(receipt.component_count(component), usize::from(pay));
        assert_eq!(receipt.spent_amount(A, runes.energy()), 2);
        assert_eq!(
            receipt.spent_amount(A, runes.power(RuneDomain::Calm)),
            quoted.unwrap_or_default()
        );
        let legacy_runes = if rebate { [30, 31] } else { [28, 29] };
        let mut productions_expected = legacy_runes
            .map(|id| (RuneActionKind::Exhaust, id))
            .to_vec();
        let mut expected_trailing = library_before;
        if quoted == Some(1) {
            expected_trailing.push(before[0]);
            productions_expected.push((RuneActionKind::Recycle, legacy_runes[0]));
        }
        assert_eq!(productions(receipt), productions_expected);
        assert_eq!(context.world.members(library).unwrap(), expected_trailing);
        assert_eq!(
            filter
                .matches_with_receipt(
                    pack.body,
                    context.world,
                    unit,
                    &item.completed_play(NonZeroU16::MIN),
                    item.placement
                )
                .unwrap(),
            pay
        );
        priority.begin_resolution(id).unwrap();
        let entered = rules
            .finish_entry(&mut context, &priority, id, &priority.chain()[0].payload)
            .unwrap();
        assert_eq!(
            (entered.object.entity, entered.orientation),
            (source.entity, EXHAUSTED)
        );
        priority.finish_resolution(id).unwrap();
        assert_eq!(priority.finish_cleanup(id).unwrap(), Window::Main(A));
        assert!(matches!(
            rules.submit_optional_payment(&mut context, &mut priority, &pending, A, answer),
            Err(DeploymentError::InvalidSource)
        ));
    }
}

#[test]
#[ignore = "requires a signed Clockwork V136 archive in TCG_RIFTBOUND_DEPLOYMENT_PACK"]
fn v136_clockwork_unaffordable_or_stale_continuation_applies_no_payment() {
    let bytes = archived();
    let pack = read_pack(&bytes).unwrap();
    let (mut world, zones, source) = clockwork_world(&pack, true, false);
    let rules = Deployments::from_pack(pack.body, zones).unwrap();
    let runes = RuneRules::read(&pack, zones).unwrap();
    let board = ClockworkBoard {
        base: Board([None, None], zones),
        calm: std::cell::Cell::new(1),
    };
    let mut pools = ResourcePools::default();
    let mut priority = Priority::<AnnouncedDeployment>::new(A).unwrap();
    let field = owned(zones, A, SeatZone::Runes);
    let deck = owned(zones, A, SeatZone::RuneDeck);
    put(&mut world, pack.body, "body-rune", A, field);
    let choice = DeploymentChoice {
        actor: A,
        source,
        destination: owned(zones, A, SeatZone::Base),
        accelerate: false,
    };
    let mut context = DeploymentContext {
        world: &mut world,
        pools: &mut pools,
        runes: &runes,
        board: &board,
    };
    let pending = rules
        .optional_payment(&context, &priority, choice)
        .unwrap()
        .unwrap();
    let calm = context
        .world
        .bind_entity(context.world.members(field).unwrap()[0])
        .unwrap();
    local_move(context.world, calm, deck);
    let after_external_move = context.world.members(field).unwrap().to_vec();
    assert!(matches!(
        rules.submit_optional_payment(
            &mut context,
            &mut priority,
            &pending,
            A,
            OptionalDeploymentAnswer::Pay
        ),
        Err(DeploymentError::Unaffordable)
    ));
    assert_eq!(context.world.members(field).unwrap(), after_external_move);
    for &rune in &after_external_move {
        assert_eq!(context.world.entity(rune).unwrap().orientation, READY);
    }
    assert_eq!(*context.pools, ResourcePools::default());
    assert_eq!(priority.window(), Window::Main(A));
    assert!(context.world.resolve_entity(source).is_some());
    board.calm.set(0);
    assert!(matches!(
        rules.submit_optional_payment(
            &mut context,
            &mut priority,
            &pending,
            A,
            OptionalDeploymentAnswer::Pay
        ),
        Err(DeploymentError::InvalidOptionalPayment)
    ));
    assert_eq!(*context.pools, ResourcePools::default());
    assert!(priority.chain().is_empty());
    board.calm.set(1);
    rules
        .submit_optional_payment(
            &mut context,
            &mut priority,
            &pending,
            A,
            OptionalDeploymentAnswer::Skip,
        )
        .unwrap();
    assert_eq!(priority.chain()[0].payload.optional_calm_paid, None);
}
