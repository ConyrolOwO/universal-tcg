use std::fs;

use tcg_core::{
    EntityId, EntityState, Location, SeatMask, ZoneSpec,
    play::{PaymentFact, quote_play},
};
use tcg_pack::game_pack::{PackBytes, read_pack};

use super::*;
use crate::priority::Window;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const SNAPSHOT: &str = "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f";

#[test]
fn v5_overlap_maximizes_ready_survivors_for_fixed_recycle() {
    let mut checked = 0;
    // All 5-rune readiness/recycle masks, both orders, all payable energy deficits.
    for ready in 0..32 {
        let available = (0..5)
            .map(|i| LiveRune {
                source: EntityRef {
                    entity: EntityId(i),
                    incarnation: Default::default(),
                },
                ready: ready & (1 << i) != 0,
                domain: RuneDomain::Body,
            })
            .collect::<Vec<_>>();
        let live = available
            .iter()
            .filter(|r| r.ready)
            .map(|r| r.source)
            .collect::<Vec<_>>();
        for mask in 0..32 {
            let mut recycle = available
                .iter()
                .filter(|r| mask & (1 << r.source.entity.0) != 0)
                .map(|r| r.source)
                .collect::<Vec<_>>();
            for _ in 0..2 {
                recycle.reverse();
                let recycled_ready = live.iter().filter(|r| recycle.contains(r)).count();
                for energy in 0..=live.len() {
                    let mut taps = live[..energy].to_vec();
                    overlap_exhaustions(&available, &recycle, &mut taps);
                    checked += 1;
                    assert_eq!(taps.len(), energy);
                    assert!(taps.windows(2).all(|p| p[0] < p[1]));
                    assert!(taps.iter().all(|r| live.contains(r)));
                    let survivors = live
                        .iter()
                        .filter(|r| !recycle.contains(r) && !taps.contains(r))
                        .count();
                    assert_eq!(survivors, live.len() - energy.max(recycled_ready));
                    let auto = auto::taps(&available, &recycle, energy);
                    assert_eq!(auto.len(), energy.max(recycled_ready));
                    assert!(
                        auto.iter()
                            .enumerate()
                            .all(|(i, r)| live.contains(r) && !auto[..i].contains(r))
                    );
                    assert!(
                        live.iter()
                            .filter(|r| recycle.contains(r))
                            .all(|r| auto.contains(r))
                    );
                    let float = auto.len() - energy;
                    let ready = live
                        .iter()
                        .filter(|r| !auto.contains(r) && !recycle.contains(r))
                        .count();
                    assert_eq!(float + ready, live.len() - energy);
                }
            }
        }
    }
    assert_eq!(checked, 7168);
}

#[test]
#[ignore = "requires the real V136 Constructed archive in TCG_RIFTBOUND_RESOURCE_PACK"]
fn v5_overlap_trigger_fee_keeps_recycle_order_and_payment_receipt() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for version in [
        PaymentVersion::Legacy,
        PaymentVersion::Overlap,
        PaymentVersion::Auto,
    ] {
        for reversed in [false, true] {
            let mut fixture = Fixture::new(pack.body);
            assert_eq!(fixture.runes.payment_version(), PaymentVersion::Legacy);
            fixture.runes = fixture.runes.with_payment_version(version);
            let overlap = version != PaymentVersion::Legacy;
            let source = fixture.add("sprite-fountain", A, fixture.a_unrelated);
            for slug in ["body-rune", "body-rune", "calm-rune", "mind-rune"] {
                fixture.add_rune(slug, A, true);
            }
            let mut pools = ResourcePools::default();
            let cost = BoxCost {
                energy: 2,
                power: PowerRequirement::OneOf {
                    amount: 2,
                    domains: DomainList::from([RuneDomain::Calm, RuneDomain::Mind]),
                },
            };
            let mut bundle = fixture
                .runes
                .quote_box(&fixture.world, &pools, A, &cost)
                .unwrap();
            // Two explicit choices with identical residual colors but different
            // rune-deck order must remain distinct, including trigger records.
            if reversed {
                bundle.stages[0].swap(2, 3);
            }
            let mut preview = fixture.world.clone();
            let staged = fixture
                .runes
                .stage_trigger_cost(&mut preview, &pools, A, source, &bundle)
                .unwrap();
            let paid = fixture
                .runes
                .pay_trigger_cost(&mut fixture.world, &mut pools, A, source, &bundle)
                .unwrap();
            assert_eq!(pools, staged);
            for zone in [fixture.runes.zones[0].board, fixture.runes.zones[0].deck] {
                assert_eq!(preview.members(zone), fixture.world.members(zone));
            }
            let taps = if overlap { [4, 5] } else { [2, 3] };
            let deck = if reversed { [5, 4] } else { [4, 5] };
            assert_eq!(fixture.positions(A), (vec![2, 3], deck.to_vec()));
            let expected = taps
                .map(|n| (RuneActionKind::Exhaust, n))
                .into_iter()
                .chain(deck.map(|n| (RuneActionKind::Recycle, n)))
                .collect::<Vec<_>>();
            assert_eq!(productions(&paid), expected);
        }
    }
}

#[test]
#[ignore = "requires the real V136 Constructed archive in TCG_RIFTBOUND_RESOURCE_PACK"]
fn v5_auto_floating_energy_and_coloured_reservation_are_atomic() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut f = Fixture::new(pack.body);
    f.runes = f.runes.with_payment_version(PaymentVersion::Auto);
    let source = f.add("sprite-fountain", A, f.a_unrelated);
    for slug in [
        "calm-rune",
        "mind-rune",
        "mind-rune",
        "mind-rune",
        "body-rune",
    ] {
        f.add_rune(slug, A, true);
    }
    let mut pools = ResourcePools::default();
    pools.set(A, f.runes.energy(), 1).unwrap();
    pools.set(A, f.runes.power(RuneDomain::Body), 1).unwrap();
    let cost = BoxCost {
        energy: 1,
        power: PowerRequirement::Adjusted {
            printed: 1,
            domains: DomainList::single(RuneDomain::Calm),
            rainbow: 3,
            deflect_credit: 0,
        },
    };
    let quote = f.runes.quote_box(&f.world, &pools, A, &cost).unwrap();
    let mut preview = f.world.clone();
    let balance = f
        .runes
        .stage_trigger_cost(&mut preview, &pools, A, source, &quote)
        .unwrap();
    let receipt = f
        .runes
        .pay_trigger_cost(&mut f.world, &mut pools, A, source, &quote)
        .unwrap();
    assert_eq!(balance, pools);
    assert_eq!(pools.amount(A, f.runes.energy()), Some(3));
    assert_eq!(pools.amount(A, f.runes.power(RuneDomain::Body)), Some(0));
    assert_eq!(f.positions(A), (vec![5, 6], vec![2, 3, 4]));
    assert_eq!(productions(&receipt).len(), 6);
    assert!(f.runes.quote_box(&f.world, &pools, A, &cost).is_none());
}

#[test]
#[ignore = "requires the real V136 Constructed archive in TCG_RIFTBOUND_RESOURCE_PACK"]
fn v5_auto_preserves_mind_for_progress_day_unless_it_is_the_source() {
    use tcg_core::random::Xoshiro256PlusPlus;

    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    assert_eq!(pack.header.snapshot_id, SNAPSHOT);
    let deck = crate::setup::tests::deck();
    let rng = Xoshiro256PlusPlus::from_seed(17);
    let opening = crate::setup::Opening::new(&pack, [&deck, &deck], Some(A), rng).unwrap();
    let zones = opening.zones();
    let mut world = WorldState::new(2).unwrap();
    for id in 0..opening.world().zone_count() {
        world
            .add_zone(opening.world().zone(ZoneId(id)).unwrap())
            .unwrap();
    }
    let mut f = Fixture {
        pack: pack.body,
        world,
        runes: RuneRules::read(&pack, zones).unwrap().configured(
            pack.body,
            zones,
            PaymentVersion::Auto,
        ),
        a_hand: zones.owned(A, SeatZone::Hand).unwrap(),
        a_chain: zones.owned(A, SeatZone::Chain).unwrap(),
        a_unrelated: zones.owned(A, SeatZone::Base).unwrap(),
        b_unrelated: zones.owned(B, SeatZone::Base).unwrap(),
    };
    let day = f.add("progress-day", A, f.a_hand);
    let next = printed_box(pack.body, definition(pack.body, "progress-day")).unwrap();
    f.add_rune("mind-rune", A, true);
    f.add_rune("body-rune", A, true);
    let mut pools = ResourcePools::default();
    pools.set(A, f.runes.energy(), 4).unwrap();
    let mut power = PowerRequirement::None;
    power.adjust_rainbow(1, 0);
    let fee = BoxCost { energy: 0, power };
    // Without a follow-up hint the first rune (Mind) wins the tie.
    for source in [Some(day), None] {
        let quote = f
            .runes
            .quote_box_for(&f.world, &pools, A, &fee, source)
            .unwrap();
        let mut preview = f.world.clone();
        let left = f
            .runes
            .stage_trigger_cost(&mut preview, &pools, A, day, &quote)
            .unwrap();
        assert_eq!(
            f.runes.quote_box(&preview, &left, A, &next).is_some(),
            source.is_none()
        );
    }
}

fn archive() -> PackBytes {
    let file = std::env::var_os("TCG_RIFTBOUND_RESOURCE_PACK")
        .expect("set TCG_RIFTBOUND_RESOURCE_PACK to the actual V136 candidate");
    let data = fs::read(file).unwrap();
    let mut bytes = PackBytes::with_capacity(data.len());
    bytes.extend_from_slice(&data);
    bytes
}

fn definition(pack: &ArchivedGamePack, slug: &str) -> CardDefId {
    let key = format!("riftbound:{slug}");
    let (index, _) = pack
        .cards
        .iter()
        .enumerate()
        .find(|(_, card)| pack.strings[card.card_id.to_native() as usize].as_str() == key)
        .expect("legacy card exists in the candidate");
    CardDefId(index as u32)
}

struct Fixture<'a> {
    pack: &'a ArchivedGamePack,
    world: WorldState,
    runes: RuneRules,
    a_hand: ZoneId,
    a_chain: ZoneId,
    a_unrelated: ZoneId,
    b_unrelated: ZoneId,
}

impl<'a> Fixture<'a> {
    fn new(pack: &'a ArchivedGamePack) -> Self {
        let mut world = WorldState::new(2).unwrap();
        let mut add = |owner, kind, visible_to| {
            let kind = pack_symbol(pack, "zone", kind).unwrap() as u8;
            world
                .add_zone(ZoneSpec {
                    kind,
                    owner: Some(owner),
                    visible_to,
                })
                .unwrap()
        };
        let public = SeatMask::from_bits(3);
        let zones = [A, B].map(|owner| RuneZones {
            board: add(owner, "runes", public),
            deck: add(owner, "rune_deck", SeatMask::EMPTY),
        });
        let a_hand = add(A, "hand", SeatMask::one(A));
        let a_chain = add(A, "chain", public);
        let a_unrelated = add(A, "base", public);
        let b_unrelated = add(B, "base", public);
        let runes = RuneRules::read_zones(pack, zones).unwrap();
        Self {
            pack,
            world,
            runes,
            a_hand,
            a_chain,
            a_unrelated,
            b_unrelated,
        }
    }

    fn add(&mut self, slug: &str, owner: SeatId, zone: ZoneId) -> EntityRef {
        let slot = self.world.members(zone).unwrap().len() as u16;
        let entity = self
            .world
            .add_entity(
                EntityState {
                    definition: definition(self.pack, slug),
                    owner,
                    controller: owner,
                    orientation: READY,
                    ..EntityState::default()
                },
                Location { zone, slot },
            )
            .unwrap();
        self.world.bind_entity(entity).unwrap()
    }

    fn add_rune(&mut self, slug: &str, owner: SeatId, board: bool) -> EntityRef {
        let zones = self.runes.zones[usize::from(owner.index())];
        self.add(slug, owner, if board { zones.board } else { zones.deck })
    }

    fn request(&self, source: EntityRef, costs: CostBundle) -> PlayRequest {
        PlayRequest {
            actor: A,
            source,
            grant: PlayGrant {
                origin_kinds: vec![self.world.zone(self.a_hand).unwrap().kind],
                timing: pack_symbol(self.pack, "timing", "action").unwrap() as u16,
                delivery: Delivery::Queued { zone: self.a_chain },
            },
            modes: Vec::new(),
            targets: Vec::new(),
            costs,
        }
    }

    fn positions(&self, seat: SeatId) -> (Vec<u16>, Vec<u16>) {
        let zones = self.runes.zones[usize::from(seat.index())];
        let ids = |zone| {
            self.world
                .members(zone)
                .unwrap()
                .iter()
                .map(|id| id.0 + 1)
                .collect()
        };
        (ids(zones.board), ids(zones.deck))
    }
}

struct BoxPolicy<'a>(&'a RuneRules);

impl PlayPolicy for BoxPolicy<'_> {
    fn timing_allows(&self, _: &WorldState, _: SeatId, _: EntityRef, _: u16) -> bool {
        true
    }
    fn modes_allow(&self, _: &WorldState, _: SeatId, _: EntityRef, modes: &[u16]) -> bool {
        modes.is_empty()
    }
    fn matches_target(
        &self,
        _: &WorldState,
        _: SeatId,
        _: EntityRef,
        _: u32,
        _: EntityRef,
    ) -> bool {
        false
    }
    fn matches_group(
        &self,
        _: &WorldState,
        _: SeatId,
        _: EntityRef,
        _: u32,
        _: &[EntityRef],
    ) -> bool {
        false
    }
    fn produce(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        ability: u16,
        source: EntityRef,
    ) -> Result<(), PlayError> {
        self.0
            .produce(context, actor, ability, source)
            .ok_or(PlayError::UnsupportedPayment(ability))?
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

// Released V136 oracle 6fe85e10… `create_published_spell_match`, seed 17.
// After Progress Day: A passes, B exhausts rune 8 and then recycles it.
// Legacy final state a9abaadd84905ec482f0a8e8b9cf3fdd965da798b9f14a646dc804827ea62957.
#[test]
#[ignore = "requires the real V136 Constructed archive in TCG_RIFTBOUND_RESOURCE_PACK"]
fn v136_progress_day_and_manual_chain_resources() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    assert_eq!(pack.header.snapshot_id, SNAPSHOT);
    let mut fixture = Fixture::new(pack.body);
    fixture.add("black-flame-altar", A, fixture.a_unrelated);
    fixture.add("void-gate", B, fixture.b_unrelated);
    fixture.add("defender-of-tomorrow", A, fixture.a_unrelated);
    fixture.add("wuju-bladesman-starter", B, fixture.b_unrelated);
    let progress = fixture.add("progress-day", A, fixture.a_hand);
    for index in 0..6 {
        fixture.add_rune("mind-rune", A, index == 0);
        fixture.add_rune("body-rune", A, index < 5);
        fixture.add_rune("body-rune", B, true);
        fixture.add_rune("body-rune", B, false);
    }
    let mut pools = ResourcePools::default();
    let mut priority = Priority::new(A).unwrap();
    let id = fixture.world.resolve_entity(progress).unwrap().definition;
    let cost = printed_box(pack.body, id).unwrap();
    assert_eq!(
        cost,
        BoxCost {
            energy: 6,
            power: PowerRequirement::OneOf {
                amount: 1,
                domains: DomainList::single(RuneDomain::Mind)
            }
        }
    );
    let bundle = fixture
        .runes
        .quote_box(&fixture.world, &pools, A, &cost)
        .unwrap();
    let request = fixture.request(progress, bundle);
    let policy = BoxPolicy(&fixture.runes);
    let initial = fixture.positions(A);
    let quote = quote_play(&mut fixture.world, &mut pools, &policy, &request).unwrap();
    assert_eq!(fixture.positions(A), initial);
    assert_eq!(
        fixture.world.resolve_entity(progress).unwrap().orientation,
        READY
    );
    assert_eq!(pools, ResourcePools::default());
    let paid = play(&mut fixture.world, &mut pools, &policy, &request).unwrap();
    assert_eq!(paid.receipt, quote);
    let expected = [6, 7, 11, 15, 19, 23]
        .map(|id| (RuneActionKind::Exhaust, id))
        .into_iter()
        .chain([(RuneActionKind::Recycle, 6)])
        .collect::<Vec<_>>();
    assert_eq!(productions(&paid.receipt), expected);
    assert_eq!(paid.receipt.spent_amount(A, fixture.runes.energy()), 6);
    assert_eq!(
        paid.receipt
            .spent_amount(A, fixture.runes.power(RuneDomain::Mind)),
        1
    );
    assert_eq!(
        fixture.positions(A),
        (vec![7, 11, 15, 19, 23], vec![10, 14, 18, 22, 26, 27, 6])
    );
    assert_eq!(pools, ResourcePools::default());

    let item = priority.announce(A, Timing::Action, paid.source).unwrap();
    assert_eq!(priority.pass(A).unwrap(), Window::SpellPriority(B));
    assert_eq!(priority.consecutive_passes(), 1);
    let mut options = Vec::new();
    fixture
        .runes
        .actions(&fixture.world, &priority, A, &mut options);
    assert!(options.is_empty());
    fixture
        .runes
        .actions(&fixture.world, &priority, B, &mut options);
    let expected_ids = [8, 12, 16, 20, 24, 28];
    let expected = expected_ids
        .into_iter()
        .flat_map(|id| {
            [
                (RuneActionKind::Exhaust as u16, id),
                (RuneActionKind::Recycle as u16, id),
            ]
        })
        .collect::<Vec<_>>();
    assert_eq!(
        options
            .iter()
            .map(|action| (action.kind, action.subject.unwrap().entity.0 + 1))
            .collect::<Vec<_>>(),
        expected
    );
    let target = options[0].subject.unwrap();
    let exhaust = RuneAction {
        source: target,
        kind: RuneActionKind::Exhaust,
    };
    assert!(matches!(
        fixture
            .runes
            .commit(&mut fixture.world, &mut pools, &mut priority, A, exhaust),
        Err(PlayError::Timing)
    ));
    let paid = fixture
        .runes
        .commit(&mut fixture.world, &mut pools, &mut priority, B, exhaust)
        .unwrap();
    assert_eq!(productions(&paid), vec![(RuneActionKind::Exhaust, 8)]);
    assert_eq!(priority.consecutive_passes(), 0);
    assert_eq!(priority.window(), Window::SpellPriority(B));
    assert_eq!(
        fixture.world.resolve_entity(target).unwrap().orientation,
        EXHAUSTED
    );
    assert_eq!(pools.amount(B, fixture.runes.energy()), Some(1));
    assert!(
        fixture
            .runes
            .commit(&mut fixture.world, &mut pools, &mut priority, B, exhaust)
            .is_err()
    );
    options.clear();
    fixture
        .runes
        .actions(&fixture.world, &priority, B, &mut options);
    assert_eq!(
        (options[0].kind, options[0].subject),
        (RuneActionKind::Recycle as u16, Some(target))
    );
    assert_eq!(options.len(), 11);

    let recycle = RuneAction {
        source: target,
        kind: RuneActionKind::Recycle,
    };
    let paid = fixture
        .runes
        .commit(&mut fixture.world, &mut pools, &mut priority, B, recycle)
        .unwrap();
    assert_eq!(productions(&paid), vec![(RuneActionKind::Recycle, 8)]);
    let body = fixture.runes.power(RuneDomain::Body);
    assert_eq!(pools.amount(B, body), Some(1));
    assert_eq!(pools.amount(B, fixture.runes.energy()), Some(1));
    assert_eq!(
        fixture.positions(B),
        (vec![12, 16, 20, 24, 28], vec![9, 13, 17, 21, 25, 29, 8])
    );
    assert!(fixture.world.resolve_entity(target).is_none());
    assert_eq!(priority.window(), Window::SpellPriority(B));
    assert_eq!(priority.chain()[0].id, item);
    assert_eq!(priority.consecutive_passes(), 0);
    assert_eq!(priority.pass(B).unwrap(), Window::SpellPriority(A));
    assert_eq!(priority.pass(A).unwrap(), Window::ReadyToResolve(item));
}

// V136 `create_published_targeted_match` with the six physical runes changed
// to Mind, Order, Body, Body, Body, Body before the interaction began.
// Selected the printed Hostile Takeover and its enemy Harnessed Dragon target.
// The payment fact digest was b7326b4a49f3992fdbce0cae5f66c372f32b4d16954f0376dac88d653125bb3e.
#[test]
#[ignore = "requires the real V136 Constructed archive in TCG_RIFTBOUND_RESOURCE_PACK"]
fn v136_hostile_takeover_mixed_domain_box_fee_and_atomic_rollback() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut fixture = Fixture::new(pack.body);
    for (slug, owner) in [
        ("black-flame-altar", A),
        ("ornn-s-forge", B),
        ("herald-of-the-arcane", A),
        ("defender-of-tomorrow", B),
    ] {
        fixture.add(
            slug,
            owner,
            if owner == A {
                fixture.a_unrelated
            } else {
                fixture.b_unrelated
            },
        );
    }
    for (owner, spare) in [(A, fixture.a_unrelated), (B, fixture.b_unrelated)] {
        for slug in [
            "veteran-poro",
            "laurent-bladekeeper",
            "harnessed-dragon",
            "veteran-poro",
        ] {
            fixture.add(slug, owner, spare);
        }
        for _ in 0..4 {
            fixture.add_rune("order-rune", owner, false);
        }
    }
    fixture.add("veteran-poro", A, fixture.a_unrelated);
    fixture.add("veteran-poro", B, fixture.b_unrelated);
    fixture.add("harnessed-dragon", B, fixture.b_unrelated);
    let spell = fixture.add("hostile-takeover", A, fixture.a_hand);
    for slug in [
        "mind-rune",
        "order-rune",
        "body-rune",
        "body-rune",
        "body-rune",
        "body-rune",
    ] {
        fixture.add_rune(slug, A, true);
    }
    let mut pools = ResourcePools::default();
    let id = fixture.world.resolve_entity(spell).unwrap().definition;
    let cost = printed_box(pack.body, id).unwrap();
    assert_eq!(
        cost,
        BoxCost {
            energy: 5,
            power: PowerRequirement::OneOf {
                amount: 2,
                domains: DomainList::from([RuneDomain::Mind, RuneDomain::Order])
            }
        }
    );
    let bundle = fixture
        .runes
        .quote_box(&fixture.world, &pools, A, &cost)
        .unwrap();
    let mut request = fixture.request(spell, bundle);
    request.costs.stages.push(vec![Payment::Spend {
        payer: A,
        resource: fixture.runes.wild(),
        amount: 1,
    }]);
    let positions = fixture.positions(A);
    let policy = BoxPolicy(&fixture.runes);
    assert!(matches!(
        play(&mut fixture.world, &mut pools, &policy, &request),
        Err(PlayError::InsufficientResource { .. })
    ));
    assert_eq!(fixture.positions(A), positions);
    assert_eq!(pools, ResourcePools::default());
    for legacy in 25..=30 {
        assert_eq!(
            fixture
                .world
                .entity(EntityId(legacy - 1))
                .unwrap()
                .orientation,
            READY
        );
    }
    assert_eq!(
        fixture.world.locate(spell.entity).unwrap().zone,
        fixture.a_hand
    );
    request.costs.stages.pop();
    let paid = play(&mut fixture.world, &mut pools, &policy, &request).unwrap();
    let expected = (25..=29)
        .map(|id| (RuneActionKind::Exhaust, id))
        .chain([(RuneActionKind::Recycle, 25), (RuneActionKind::Recycle, 26)])
        .collect::<Vec<_>>();
    assert_eq!(productions(&paid.receipt), expected);
    assert_eq!(paid.receipt.spent_amount(A, fixture.runes.energy()), 5);
    assert_eq!(
        paid.receipt
            .spent_amount(A, fixture.runes.power(RuneDomain::Mind)),
        1
    );
    assert_eq!(
        paid.receipt
            .spent_amount(A, fixture.runes.power(RuneDomain::Order)),
        1
    );
    assert_eq!(
        fixture.positions(A),
        (vec![27, 28, 29, 30], vec![9, 10, 11, 12, 25, 26])
    );
    for (legacy, orientation) in [
        (27, EXHAUSTED),
        (28, EXHAUSTED),
        (29, EXHAUSTED),
        (30, READY),
    ] {
        assert_eq!(
            fixture
                .world
                .entity(EntityId(legacy - 1))
                .unwrap()
                .orientation,
            orientation
        );
    }
    assert_eq!(pools, ResourcePools::default());
}
