use std::{fs, num::NonZeroU32};

use tcg_core::{
    EntityState, KeywordBitset, SeatId, SnapshotIdentity, ZoneId,
    play::{FizzlePolicy, ResourceId, ResourcePools},
    random::Xoshiro256PlusPlus,
};
use tcg_ir::vm::{HostStep, OutcomeStatus, Progress, VmHost, VmIntent, VmOutcome};
use tcg_pack::{DeckSpec, read_pack};

use super::*;
mod alternate;
mod object_cost;
mod ordered;
mod ordered_pair;
mod scoped;
mod special;
use crate::{
    board_view::{BoardFacts, BoardModel, BoardServices},
    history::TurnHistory,
    main_deck::{self, DeckAction, DeckRequest},
    points::ScoreTrack,
    priority::Window,
    setup::{DuelEntry, Opening, OpeningProgress, READY},
};

const DECLARATION: NonZeroU32 = NonZeroU32::new(9).unwrap();

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();

struct Board<'p> {
    pack: &'p ArchivedGamePack,
    current_might: i32,
}

impl SpellState for Board<'_> {
    fn expressions<'s>(&'s self, world: &'s WorldState) -> impl ExprHost + 's {
        BoardView { board: self, world }
    }
}

struct BoardView<'a, 'p> {
    board: &'a Board<'p>,
    world: &'a WorldState,
}

impl ExprHost for BoardView<'_, '_> {
    fn entities(&self) -> Vec<EntityRef> {
        self.world
            .entities()
            .filter_map(|(id, _)| self.world.bind_entity(id))
            .collect()
    }
    fn entity_zone(&self, entity: EntityRef) -> Option<ZoneId> {
        self.world
            .resolve_entity(entity)
            .and_then(|_| self.world.locate(entity.entity))
            .map(|pos| pos.zone)
    }
    fn zone_kind(&self, zone: ZoneId) -> Option<u32> {
        self.world.zone(zone).map(|spec| u32::from(spec.kind))
    }
    fn has_card_type(&self, entity: EntityRef, kind: u32) -> Option<bool> {
        self.world
            .resolve_entity(entity)
            .map(|source| has_type(&self.board.pack.cards[source.definition.0 as usize], kind))
    }
    fn derived_stat(&self, _: EntityRef, stat: u32) -> Option<i32> {
        (pack_symbol(self.board.pack, "stat", "might") == Some(stat))
            .then_some(self.board.current_might)
    }
}

fn place(
    pack: &ArchivedGamePack,
    world: &mut WorldState,
    slug: &str,
    seat: SeatId,
    zone: ZoneId,
) -> EntityRef {
    let id = format!("riftbound:{slug}");
    let index = pack
        .cards
        .iter()
        .position(|card| pack.strings[card.card_id.to_native() as usize].as_str() == id)
        .unwrap();
    let card = &pack.cards[index];
    let keywords = KeywordBitset::from_words(std::array::from_fn(|word| {
        card.keyword_mask
            .get(word)
            .map_or(0, |word| word.to_native())
    }));
    let slot = world.members(zone).unwrap().len() as u16;
    let physical = world
        .add_entity(
            EntityState {
                definition: CardDefId(index as u32),
                owner: seat,
                controller: seat,
                orientation: READY,
                keywords,
                ..EntityState::default()
            },
            Location { zone, slot },
        )
        .unwrap();
    world.bind_entity(physical).unwrap()
}

struct DrawHost<'w> {
    world: &'w mut WorldState,
    zones: Zones,
    scores: &'w mut ScoreTrack,
    rng: &'w mut Xoshiro256PlusPlus,
    draws: u32,
}

impl ExprHost for DrawHost<'_> {
    fn entities(&self) -> Vec<EntityRef> {
        self.world
            .entities()
            .filter_map(|(id, _)| self.world.bind_entity(id))
            .collect()
    }
}

impl VmHost for DrawHost<'_> {
    fn emit(&mut self, _: Origin, intent: VmIntent) -> Result<HostStep<VmOutcome>, VmError> {
        let VmIntent::Draw { player, count } = intent else {
            panic!("unexpected archived spell intent: {intent:?}")
        };
        let outcome = main_deck::take(
            self.world,
            self.scores,
            self.rng,
            self.zones,
            DeckRequest {
                player,
                action: DeckAction::Draw,
                count: count as u32,
                check_victory_after: false,
                victory_threshold: NonZeroU32::new(8).unwrap(),
                prevent_burn_out_points: false,
            },
        )
        .unwrap();
        self.draws += outcome.count;
        Ok(HostStep::Complete(VmOutcome {
            status: OutcomeStatus::Applied,
            actual_count: outcome.count as i32,
            excess: 0,
            destination: self.zones.owned(player, SeatZone::Hand),
            lki: None,
        }))
    }
}

fn pack_bytes() -> Vec<u8> {
    fs::read(std::env::var_os("TCG_RIFTBOUND_SPELL_PACK").expect("set TCG_RIFTBOUND_SPELL_PACK"))
        .unwrap()
}

fn match_entry(pack: &tcg_pack::PackView<'_>) -> DuelEntry<Xoshiro256PlusPlus> {
    assert_eq!(
        pack.header.snapshot_id,
        "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f"
    );
    let raw: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
    ))
    .unwrap();
    let deck: DeckSpec = serde_json::from_value(raw["deck"].clone()).unwrap();
    let mut opening = Opening::new(
        pack,
        [&deck, &deck],
        Some(A),
        Xoshiro256PlusPlus::from_seed(2402),
    )
    .unwrap();
    for seat in [A, B] {
        let OpeningProgress::Mulligan { request_id, .. } = opening.advance() else {
            panic!("missing mulligan")
        };
        opening.submit_mulligan(seat, request_id, &[]).unwrap();
    }
    opening.into_beginning().unwrap()
}

fn funded(pack: &ArchivedGamePack) -> ResourcePools {
    let mut pools = ResourcePools::default();
    for seat in [A, B] {
        for name in [
            "energy",
            "power_calm",
            "power_mind",
            "power_fury",
            "power_body",
            "power_chaos",
            "power_order",
        ] {
            let resource = ResourceId(pack_symbol(pack, "resource", name).unwrap() as u8);
            pools.set(seat, resource, 9).unwrap();
        }
    }
    pools
}

#[test]
#[ignore = "requires the actual V136 candidate at TCG_RIFTBOUND_SPELL_PACK"]
fn v136_native_spell_declaration_replays_main_targets_then_spell_priority() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let mut entry = match_entry(&pack);
    let zones = entry.zones;
    let a_hand = zones.owned(A, SeatZone::Hand).unwrap();
    let b_hand = zones.owned(B, SeatZone::Hand).unwrap();
    let a_base = zones.owned(A, SeatZone::Base).unwrap();
    let b_base = zones.owned(B, SeatZone::Base).unwrap();
    let a_chain = zones.owned(A, SeatZone::Chain).unwrap();
    let mut place_at = |slug, seat, zone| place(pack.body, &mut entry.world, slug, seat, zone);
    let gust = place_at("gust", A, a_hand);
    let discipline = place_at("discipline", A, a_hand);
    let progress = place_at("progress-day", A, a_hand);
    let other_gust = place_at("gust", B, b_hand);
    let smith = place_at("apprentice-smith", B, zones.fields[1]);
    let dragon = place_at("harnessed-dragon", B, zones.fields[0]);
    let sentry = place_at("watchful-sentry", A, zones.fields[0]);
    let b_poro = place_at("veteran-poro", B, b_base);
    let a_poro = place_at("veteran-poro", A, a_base);
    let mut pools = funded(pack.body);
    let before_pools = pools.clone();
    let model = BoardModel::from_archive(pack.body).unwrap();
    let facts = BoardFacts::default();
    let history = TurnHistory::from_pack(pack.body, 2).unwrap();
    let board = model.spells(BoardServices {
        history: &history,
        resources: None,
        facts: &facts,
    });
    let mut priority = Priority::<CastSpell>::new(A).unwrap();
    let runes = RuneRules::read(&pack, zones).unwrap();
    let rules = Spells::from_pack(pack.body, zones).unwrap();
    let identity = SnapshotIdentity {
        pack_sha256: pack.header.content_sha256,
        ir_abi_version: pack.header.ir_abi_version,
        dialect_abi_version: pack.header.dialect_abi_version,
    };
    let before = entry.world.snapshot(identity).unwrap();
    let mut context = SpellContext {
        world: &mut entry.world,
        pools: &mut pools,
        rune_rules: &runes,
        board: &board,
    };

    // Frozen V136 independently replays the ordinary Gust, Discipline and
    // Progress Day declarations. Always-normal payment has no extra ballot.
    let discovery = rules.discover(&context, &priority, A).unwrap();
    let physical = [gust, discipline, progress];
    let rows: Vec<_> = discovery
        .options
        .into_iter()
        .filter(|o| physical.contains(&o.source))
        .collect();
    assert_eq!(
        rows.iter()
            .map(|o| (o.source, o.timing, o.energy, o.power))
            .collect::<Vec<_>>(),
        [
            (gust, Timing::Reaction, 1, 0),
            (discipline, Timing::Reaction, 2, 0),
            (progress, Timing::Main, 6, 1)
        ]
    );
    assert!(
        rules
            .discover(&context, &priority, B)
            .unwrap()
            .options
            .is_empty()
    );
    let SpellDeclaration::Target(gust_bill) = rules
        .begin_declaration(&context, &priority, rows[0], DECLARATION)
        .unwrap()
    else {
        panic!("Gust must declare a target before paying");
    };
    let SpellDeclaration::Target(discipline_bill) = rules
        .begin_declaration(&context, &priority, rows[1], DECLARATION)
        .unwrap()
    else {
        panic!("Discipline must declare a target before paying");
    };
    let SpellDeclaration::Ready(progress_ready) = rules
        .begin_declaration(&context, &priority, rows[2], DECLARATION)
        .unwrap()
    else {
        panic!("Progress Day proceeds straight to the native chain");
    };
    assert!(progress_ready.choice().targets.is_empty());
    assert_eq!(context.world.snapshot(identity).unwrap(), before);
    assert_eq!(*context.pools, before_pools);
    assert!(priority.chain().is_empty());

    let expected = [
        (
            &discipline_bill,
            &[a_poro, b_poro, dragon, sentry, smith][..],
        ),
        (&gust_bill, &[sentry, smith][..]),
    ];
    for (bill, values) in expected {
        assert_eq!(
            bill.projection().schema,
            ChoiceSchema::Set { min: 1, max: 1 }
        );
        for cache in &mut entry.observers {
            cache
                .rebuild(context.world, Some(bill.projection()), |_, _, _, _| None)
                .unwrap();
        }
        let actor = &entry.observers[0];
        assert!(entry.observers[1].observe_view().candidates.is_none());
        let objects: Vec<_> = actor
            .observe_view()
            .candidates
            .unwrap()
            .iter()
            .map(|action| {
                assert_eq!(action.kind, SPELL_TARGET_ACTION);
                actor
                    .resolve_handle(context.world, action.subject.unwrap())
                    .unwrap()
            })
            .collect();
        assert_eq!(objects, values);
    }
    let one = || SpellTargetResponse {
        request: DECLARATION,
        options: &[1],
    };
    let wrong_seat = rules.declare_target(
        &context,
        &priority,
        &gust_bill,
        &entry.observers[1],
        B,
        one(),
    );
    assert!(matches!(wrong_seat, Err(SpellError::WrongTargetSeat)));
    let wrong_count = SpellTargetResponse {
        request: DECLARATION,
        options: &[0, 1],
    };
    let invalid = rules.declare_target(
        &context,
        &priority,
        &gust_bill,
        &entry.observers[0],
        A,
        wrong_count,
    );
    assert!(matches!(invalid, Err(SpellError::WrongTargetShape)));
    assert_eq!(context.world.snapshot(identity).unwrap(), before);
    assert_eq!(*context.pools, before_pools);

    context
        .world
        .set_orientation(sentry.entity, crate::turn::EXHAUSTED)
        .unwrap();
    let rejected = rules.declare_target(
        &context,
        &priority,
        &gust_bill,
        &entry.observers[0],
        A,
        one(),
    );
    assert!(matches!(rejected, Err(SpellError::StaleDeclaration)));
    // A ready Energy Conduit raises resource_payment (Activate or Continue)
    // before declare_targets in the signed V136 reproduction.
    let conduit = place(pack.body, context.world, "energy-conduit", A, a_base);
    let choice_gap = rules.discover(&context, &priority, A).unwrap();
    assert!(
        !choice_gap
            .options
            .iter()
            .any(|option| option.source == gust)
    );
    assert!(choice_gap.gaps.contains(&SpellGap {
        source: gust,
        reason: SpellGapReason::PaymentChoice,
    }));
    assert!(matches!(
        rules.begin_declaration(&context, &priority, rows[0], DECLARATION),
        Err(SpellError::NeedsRule(SpellGapReason::PaymentChoice))
    ));
    assert!(priority.chain().is_empty());
    assert_eq!(*context.pools, before_pools);
    context
        .world
        .set_orientation(conduit.entity, crate::turn::EXHAUSTED)
        .unwrap();
    entry.observers[0]
        .rebuild(context.world, Some(gust_bill.projection()), |_, _, _, _| {
            None
        })
        .unwrap();
    let chosen = rules
        .declare_target(
            &context,
            &priority,
            &gust_bill,
            &entry.observers[0],
            A,
            one(),
        )
        .unwrap();
    assert_eq!(chosen.choice().targets, &[vec![smith]]);
    let quoted = rules
        .quote(&mut context, &priority, chosen.choice())
        .unwrap();
    assert_eq!(quoted.spent_amount(A, runes.energy()), 1);
    assert_eq!(*context.pools, before_pools);
    assert_eq!(context.world.locate(gust.entity).unwrap().zone, a_hand);
    let id = rules
        .cast(&mut context, &mut priority, chosen.choice())
        .unwrap();
    assert_eq!(priority.window(), Window::SpellPriority(A));
    assert_eq!(priority.chain()[0].id, id);
    assert_eq!(context.world.locate(gust.entity).unwrap().zone, a_chain);
    assert_eq!(priority.chain()[0].payload.paid.targets[0].objects, [smith]);
    let reactions = rules.discover(&context, &priority, A).unwrap();
    assert!(
        reactions
            .options
            .iter()
            .any(|option| option.source == discipline)
    );
    assert!(
        !reactions
            .options
            .iter()
            .any(|option| option.source == progress || option.source == other_gust)
    );
    assert_eq!(priority.pass(A).unwrap(), Window::SpellPriority(B));
    let opposing = rules.discover(&context, &priority, B).unwrap();
    assert!(
        opposing
            .options
            .iter()
            .any(|option| option.source == other_gust)
    );
}

#[test]
#[ignore = "requires the actual V136 candidate at TCG_RIFTBOUND_SPELL_PACK"]
fn progress_day_and_gust_use_the_archive_chain_and_native_draw() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let mut entry = match_entry(&pack);
    let a_hand = entry.zones.owned(A, SeatZone::Hand).unwrap();
    let b_hand = entry.zones.owned(B, SeatZone::Hand).unwrap();
    let progress = place(pack.body, &mut entry.world, "progress-day", A, a_hand);
    let gust = place(pack.body, &mut entry.world, "gust", B, b_hand);
    let target = place(
        pack.body,
        &mut entry.world,
        "navori-scout",
        A,
        entry.zones.fields[0],
    );
    let mut pools = funded(pack.body);
    let resource = |name| ResourceId(pack_symbol(pack.body, "resource", name).unwrap() as u8);
    let runes = RuneRules::read(&pack, entry.zones).unwrap();
    let rules = Spells::from_pack(pack.body, entry.zones).unwrap();
    let mut board = Board {
        pack: pack.body,
        current_might: 3,
    };
    let mut priority = Priority::<CastSpell>::new(A).unwrap();
    let mut scores = ScoreTrack::new(2, &entry.zones.fields).unwrap();
    let progress_choice = || SpellChoice {
        actor: A,
        source: progress,
        targets: &[],
        chain_target: None,
    };
    let expected_hand = entry.world.members(a_hand).unwrap().len() + 3;
    {
        let mut context = SpellContext {
            world: &mut entry.world,
            pools: &mut pools,
            rune_rules: &runes,
            board: &board,
        };
        let quote = rules
            .quote(&mut context, &priority, progress_choice())
            .unwrap();
        assert_eq!(quote.spent_amount(A, resource("energy")), 6);
        assert_eq!(quote.spent_amount(A, resource("power_mind")), 1);
        assert_eq!(context.world.locate(progress.entity).unwrap().zone, a_hand);
        let lower = rules
            .cast(&mut context, &mut priority, progress_choice())
            .unwrap();
        assert_eq!(priority.window(), Window::SpellPriority(A));
        assert_eq!(priority.pass(A).unwrap(), Window::SpellPriority(B));
        let targets = [vec![target]];
        let gust = rules
            .cast(
                &mut context,
                &mut priority,
                SpellChoice {
                    actor: B,
                    source: gust,
                    targets: &targets,
                    chain_target: None,
                },
            )
            .unwrap();
        assert!(lower < gust);
    }
    board.current_might = 4;
    priority.pass(B).unwrap();
    let Window::ReadyToResolve(top) = priority.pass(A).unwrap() else {
        panic!("Gust must be ready")
    };
    let upper = priority.begin_resolution(top).unwrap().payload.clone();
    {
        let context = SpellContext {
            world: &mut entry.world,
            pools: &mut pools,
            rune_rules: &runes,
            board: &board,
        };
        assert!(
            rules
                .start_resolution(
                    &context,
                    &priority,
                    top,
                    &upper,
                    FizzlePolicy::LoseItemIfAllTargetsFail
                )
                .unwrap()
                .is_none()
        );
    }
    let upper = priority.finish_resolution(top).unwrap().payload;
    rules
        .discard_resolved(&mut entry.world, &upper)
        .unwrap()
        .unwrap();
    assert_eq!(
        priority.finish_cleanup(top).unwrap(),
        Window::SpellPriority(A)
    );
    assert_eq!(
        entry.world.locate(target.entity).unwrap().zone,
        entry.zones.fields[0]
    );
    priority.pass(A).unwrap();
    let Window::ReadyToResolve(top) = priority.pass(B).unwrap() else {
        panic!("Progress Day must be ready")
    };
    let lower = priority.begin_resolution(top).unwrap().payload.clone();
    let mut vm = {
        let context = SpellContext {
            world: &mut entry.world,
            pools: &mut pools,
            rune_rules: &runes,
            board: &board,
        };
        rules
            .start_resolution(
                &context,
                &priority,
                top,
                &lower,
                FizzlePolicy::KeepIndependentEffects,
            )
            .unwrap()
            .unwrap()
    };
    {
        let mut host = DrawHost {
            world: &mut entry.world,
            zones: entry.zones,
            scores: &mut scores,
            rng: &mut entry.rng,
            draws: 0,
        };
        assert!(matches!(
            vm.advance(&mut host, 20).unwrap(),
            Progress::Complete(_)
        ));
        assert_eq!(host.draws, 4);
    }
    let lower = priority.finish_resolution(top).unwrap().payload;
    rules
        .discard_resolved(&mut entry.world, &lower)
        .unwrap()
        .unwrap();
    assert_eq!(priority.finish_cleanup(top).unwrap(), Window::Main(A));
    assert_eq!(entry.world.members(a_hand).unwrap().len(), expected_hand);
}

#[test]
#[ignore = "requires the actual V136 counter candidate at TCG_RIFTBOUND_SPELL_PACK"]
fn defy_uses_the_original_lower_item_and_returns_it_to_its_owner() {
    let bytes = pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let mut entry = match_entry(&pack);
    let a_hand = entry.zones.owned(A, SeatZone::Hand).unwrap();
    let b_hand = entry.zones.owned(B, SeatZone::Hand).unwrap();
    let source = place(pack.body, &mut entry.world, "gust", B, a_hand);
    entry.world.set_controller(source.entity, A).unwrap();
    let defy = place(pack.body, &mut entry.world, "defy", B, b_hand);
    let target = place(
        pack.body,
        &mut entry.world,
        "navori-scout",
        A,
        entry.zones.fields[0],
    );
    let board = Board {
        pack: pack.body,
        current_might: 3,
    };
    let runes = RuneRules::read(&pack, entry.zones).unwrap();
    let rules = Spells::from_pack(pack.body, entry.zones).unwrap();
    let mut pools = funded(pack.body);
    let mut priority = Priority::<CastSpell>::new(A).unwrap();
    let mut context = SpellContext {
        world: &mut entry.world,
        pools: &mut pools,
        rune_rules: &runes,
        board: &board,
    };
    let targets = [vec![target]];
    let lower = rules
        .cast(
            &mut context,
            &mut priority,
            SpellChoice {
                actor: A,
                source,
                targets: &targets,
                chain_target: None,
            },
        )
        .unwrap();
    priority.pass(A).unwrap();
    let upper = rules
        .cast(
            &mut context,
            &mut priority,
            SpellChoice {
                actor: B,
                source: defy,
                targets: &[],
                chain_target: Some(lower),
            },
        )
        .unwrap();
    priority.pass(B).unwrap();
    assert_eq!(priority.pass(A).unwrap(), Window::ReadyToResolve(upper));
    let item = priority.begin_resolution(upper).unwrap().payload.clone();
    let mut vm = rules
        .start_resolution(
            &context,
            &priority,
            upper,
            &item,
            FizzlePolicy::LoseItemIfAllTargetsFail,
        )
        .unwrap()
        .unwrap();
    let mut host = CounterHost {
        world: context.world,
        rules: &rules,
        priority: &mut priority,
        removed: None,
    };
    assert!(matches!(
        vm.advance(&mut host, 20).unwrap(),
        Progress::Complete(_)
    ));
    let (removed, moved) = host.removed.unwrap();
    assert_eq!(removed, lower);
    assert_eq!(moved.entity, source.entity);
    assert_eq!(host.world.resolve_entity(moved).unwrap().controller, B);
    assert_eq!(
        host.world.locate(moved.entity).unwrap().zone,
        entry.zones.owned(B, SeatZone::Trash).unwrap()
    );
    assert_eq!(
        host.world.locate(target.entity).unwrap().zone,
        entry.zones.fields[0]
    );
    let resolved = priority.finish_resolution(upper).unwrap().payload;
    rules.discard_resolved(&mut entry.world, &resolved).unwrap();
    assert_eq!(priority.finish_cleanup(upper).unwrap(), Window::Main(A));
}

struct CounterHost<'a, 'p> {
    world: &'a mut WorldState,
    rules: &'a Spells<'p>,
    priority: &'a mut Priority<CastSpell>,
    removed: Option<(ChainId, EntityRef)>,
}

impl ExprHost for CounterHost<'_, '_> {
    fn entities(&self) -> Vec<EntityRef> {
        Vec::new()
    }
}

impl VmHost for CounterHost<'_, '_> {
    fn emit(&mut self, _: Origin, intent: VmIntent) -> Result<HostStep<VmOutcome>, VmError> {
        let Some(CounterResult::Removed {
            entry,
            moved: Some(moved),
        }) = self
            .rules
            .counter(self.world, self.priority, &intent, |_, _| false)
            .unwrap()
        else {
            panic!("expected actual lower spell removal, got {intent:?}")
        };
        self.removed = Some((entry.id, moved));
        Ok(HostStep::Complete(VmOutcome {
            status: OutcomeStatus::Applied,
            actual_count: 1,
            excess: 0,
            destination: self
                .world
                .locate(moved.entity)
                .map(|location| location.zone),
            lki: None,
        }))
    }
}
