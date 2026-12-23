use crate::{
    points::{PointAward, PointReason},
    resources::RuneDomain,
    spells::{OrderedStrikeResponse, SpellTargetResponse},
};
use tcg_ir::vm::VmMoveRoute;

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
);

fn pack() -> Vec<u8> {
    fs::read(std::env::var_os("TCG_RIFTBOUND_TOURNAMENT_PLACEMENT_PACK").unwrap()).unwrap()
}

fn setup<'p>(pack: &PackView<'p>, field: &str) -> (Duel<'p, Xoshiro256PlusPlus>, ZoneId) {
    let duel = setup_duel(pack, &DECK.replace("riftbound:ornn-s-forge", field));
    let site = duel
        .battlefield_sources()
        .find(|entry| {
            let state = duel.world().resolve_entity(entry.card).unwrap();
            let card = &pack.body.cards[state.definition.0 as usize];
            pack.body.strings[card.card_id.to_native() as usize].as_str() == field
        })
        .unwrap()
        .site;
    (duel, site)
}

fn routes(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

fn set_control(duel: &mut Duel<'_, Xoshiro256PlusPlus>, site: ZoneId, controller: SeatId) {
    duel.fields
        .iter_mut()
        .find(|field| field.site == site)
        .unwrap()
        .controller = Some(controller);
    duel.sync_site_controllers();
}

fn own(duel: &Duel<'_, Xoshiro256PlusPlus>, kind: SeatZone) -> ZoneId {
    duel.zones().owned(A, kind).unwrap()
}

fn fund(duel: &mut Duel<'_, Xoshiro256PlusPlus>, domain: Option<RuneDomain>) {
    duel.resources
        .set(A, duel.rules.runes.energy(), 16)
        .unwrap();
    if let Some(domain) = domain {
        duel.resources
            .set(A, duel.rules.runes.power(domain), 8)
            .unwrap();
    }
}

fn printed(duel: &Duel<'_, Xoshiro256PlusPlus>, card: EntityRef) -> crate::resources::BoxCost {
    let definition = duel.world().resolve_entity(card).unwrap().definition;
    crate::resources::printed_box(duel.pack, definition).unwrap()
}

fn printed_power(duel: &Duel<'_, Xoshiro256PlusPlus>, card: EntityRef) -> RuneDomain {
    let crate::resources::PowerRequirement::OneOf { domains, .. } = printed(duel, card).power
    else {
        panic!("expected a printed power requirement");
    };
    domains[0]
}

fn enter_deployment(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    source: EntityRef,
    destination: ZoneId,
) -> Result<(ChainId, EnteredDeployment)> {
    let id = duel.deploy(DeploymentChoice {
        actor: A,
        source,
        destination,
        accelerate: false,
    })?;
    let ChainProgress::CleaningUp {
        entered: Some(entered),
        ..
    } = duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)?
    else {
        panic!("deployment should finish its physical entry")
    };
    Ok((id, entered))
}

fn deploy(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    source: EntityRef,
    destination: ZoneId,
) -> Result<EnteredDeployment> {
    let (id, entry) = enter_deployment(duel, source, destination)?;
    duel.finish_chain_cleanup(id)?;
    Ok(entry)
}

fn resolve(duel: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) -> Window {
    assert_eq!(submit_pass(duel, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(duel, B), Window::ReadyToResolve(id));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert_eq!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    duel.finish_chain_cleanup(id).unwrap()
}

fn advance(duel: &mut Duel<'_, Xoshiro256PlusPlus>, seat: SeatId, next: SeatId) {
    start_beginning(duel, seat, next);
    finish_beginning(duel);
}

fn start_beginning(duel: &mut Duel<'_, Xoshiro256PlusPlus>, seat: SeatId, next: SeatId) {
    duel.begin_ending(seat).unwrap();
    assert_eq!(duel.finish_ending().unwrap(), next);
    duel.awaken(false).unwrap();
}

fn finish_beginning(duel: &mut Duel<'_, Xoshiro256PlusPlus>) {
    duel.finish_beginning().unwrap();
    duel.channel(0, 0).unwrap();
    duel.draw_for_turn().unwrap();
    duel.finish_draw().unwrap();
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_PLACEMENT_PACK"]
fn rockfall_rejects_unit_plays_and_keeps_native_move_routes() {
    let bytes = pack();
    let pack = read_pack(&bytes).unwrap();
    let (mut duel, site) = setup(&pack, "riftbound:rockfall-path");
    set_control(&mut duel, site, A);
    fund(&mut duel, None);
    let hand = own(&duel, SeatZone::Hand);
    let base = own(&duel, SeatZone::Base);
    let hand_unit = place(&mut duel, "riftbound:apprentice-smith", A, hand);
    let base_unit = place(&mut duel, "riftbound:apprentice-smith", A, base);
    assert!(deploy(&mut duel, hand_unit, site).is_err());
    assert_eq!(duel.world().locate(hand_unit.entity).unwrap().zone, hand);
    let movement = duel
        .prepare_move(
            MoveCommand {
                actor: A,
                destination: site,
            },
            routes,
        )
        .unwrap();
    assert!(
        movement
            .candidates()
            .iter()
            .any(|route| route.unit == base_unit)
    );
    assert_eq!(
        deploy(&mut duel, hand_unit, base).unwrap().destination,
        base
    );
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_PLACEMENT_PACK"]
fn rockfall_removes_free_site_placement_and_fizzles_concealed_fixed_placement() {
    let bytes = pack();
    let pack = read_pack(&bytes).unwrap();
    for concealed in [false, true] {
        let (mut duel, site) = setup(&pack, "riftbound:rockfall-path");
        set_control(&mut duel, site, A);
        place(&mut duel, "riftbound:apprentice-smith", A, site);
        let hand = own(&duel, SeatZone::Hand);
        let base = own(&duel, SeatZone::Base);
        let mut source = place(&mut duel, "riftbound:sprite-call", A, hand);
        fund(&mut duel, Some(RuneDomain::Mind));
        if concealed {
            let receipt = duel
                .hide(crate::hidden::HideChoice {
                    actor: A,
                    source,
                    site,
                })
                .unwrap();
            source = receipt.record.source;
            advance(&mut duel, A, B);
            advance(&mut duel, B, A);
        }
        let PrioritySubmission::Spell(id) = choose_visible_spell(&mut duel, A, source) else {
            panic!("the battlefield restricts unit placement, not casting the spell");
        };
        let before = duel.world().members(base).unwrap().len();
        let next = resolve(&mut duel, id);
        if concealed {
            assert_eq!(next, Window::Main(A));
            assert_eq!(duel.world().members(base).unwrap().len(), before);
            assert_eq!(duel.world().members(site).unwrap().len(), 1);
        } else {
            let Window::ReadyToResolve(token) = next else {
                panic!("the sole legal token destination is the base");
            };
            let ChainProgress::CleaningUp {
                entered: Some(entry),
                ..
            } = duel
                .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
                .unwrap()
            else {
                panic!("Sprite resolves to the base");
            };
            assert_eq!(entry.destination, base);
            duel.finish_chain_cleanup(token).unwrap();
        }
    }
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_PLACEMENT_PACK"]
fn vilemaw_lair_blocks_native_and_instructed_routes_to_base() {
    let bytes = pack();
    let pack = read_pack(&bytes).unwrap();
    let (mut duel, site) = setup(&pack, "riftbound:vilemaw-s-lair");
    let base = own(&duel, SeatZone::Base);
    let unit = place(&mut duel, "riftbound:apprentice-smith", A, site);
    let movement = duel.prepare_move(
        MoveCommand {
            actor: A,
            destination: base,
        },
        routes,
    );
    assert!(
        movement.is_err()
            || movement
                .unwrap()
                .candidates()
                .iter()
                .all(|route| route.unit != unit)
    );
    duel.relocate_units(
        A,
        [VmMoveRoute {
            entity: unit,
            destination: base,
        }],
    )
    .unwrap();
    assert_eq!(duel.world().locate(unit.entity).unwrap().zone, site);
    let another = duel
        .zones()
        .fields
        .into_iter()
        .find(|&field| field != site)
        .unwrap();
    duel.relocate_units(
        A,
        [VmMoveRoute {
            entity: unit,
            destination: another,
        }],
    )
    .unwrap();
    assert_eq!(duel.world().locate(unit.entity).unwrap().zone, another);
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_PLACEMENT_PACK"]
fn exile_readies_entry_at_its_controller_site_and_leaves_base_exhausted() {
    let bytes = pack();
    let pack = read_pack(&bytes).unwrap();
    let template = include_str!(
        "../../../../../../../tcg_database/games/riftbound/decks/tournament/manila-riven.json"
    );
    let mut duel = setup_duel(
        &pack,
        &template.replace("riftbound:rakelstake", "riftbound:seat-of-power"),
    );
    let site = duel.zones().fields[0];
    set_control(&mut duel, site, A);
    fund(&mut duel, None);
    let hand = own(&duel, SeatZone::Hand);
    let base = own(&duel, SeatZone::Base);
    let field_unit = place(&mut duel, "riftbound:apprentice-smith", A, hand);
    let base_unit = place(&mut duel, "riftbound:apprentice-smith", A, hand);
    let field_unit = deploy(&mut duel, field_unit, site).unwrap();
    let base_unit = deploy(&mut duel, base_unit, base).unwrap();
    assert_eq!(
        duel.world()
            .resolve_entity(field_unit.object)
            .unwrap()
            .orientation,
        READY
    );
    assert_eq!(
        duel.world()
            .resolve_entity(base_unit.object)
            .unwrap()
            .orientation,
        crate::turn::EXHAUSTED
    );

    let vanguard = place(&mut duel, "riftbound:recruit-the-vanguard", A, hand);
    fund(&mut duel, None);
    let PrioritySubmission::Spell(spell) = choose_visible_spell(&mut duel, A, vanguard) else {
        panic!("Vanguard goes directly to spell priority");
    };
    assert_eq!(resolve(&mut duel, spell), Window::CleaningUp(spell));
    let exhausted = crate::turn::EXHAUSTED;
    for (destination, orientation) in [
        (site, READY),
        (base, exhausted),
        (site, READY),
        (base, exhausted),
    ] {
        let view = duel.observe(A).unwrap();
        let (request, sites) = view.token_destination().unwrap();
        let option = sites.iter().position(|&site| site == destination).unwrap();
        let Window::ReadyToResolve(token) = duel
            .submit_token_destination(
                A,
                token_play::TokenDestinationResponse {
                    request,
                    option: option.try_into().unwrap(),
                },
            )
            .unwrap()
        else {
            panic!("placement queues the Recruit");
        };
        let ChainProgress::CleaningUp {
            entered: Some(entry),
            ..
        } = duel
            .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap()
        else {
            panic!("Recruit enters");
        };
        assert_eq!(entry.destination, destination);
        assert_eq!(entry.orientation, orientation);
        duel.finish_chain_cleanup(token).unwrap();
    }
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_PLACEMENT_PACK"]
fn monument_preserves_control_and_opens_scoring_on_the_third_personal_turn() {
    let bytes = pack();
    let pack = read_pack(&bytes).unwrap();
    let (mut duel, site) = setup(&pack, "riftbound:forgotten-monument");
    set_control(&mut duel, site, A);
    let score = |kind| BattlefieldScore {
        actor: A,
        site,
        kind,
    };
    let policy = ScorePolicy {
        threshold: THRESHOLD,
        battlefield_prevented: false,
        point_gain_prevented: false,
        replace_point_with_draw: None,
    };
    let conquer = score(UnitScoringKind::Conquer);
    assert_eq!(
        duel.score(conquer, policy).unwrap(),
        BattlefieldOutcome::Prevented(conquer)
    );
    let hold = score(UnitScoringKind::Hold);
    advance(&mut duel, A, B);
    start_beginning(&mut duel, B, A);
    assert_eq!(
        duel.score(hold, policy).unwrap(),
        BattlefieldOutcome::Prevented(hold)
    );
    finish_beginning(&mut duel);
    advance(&mut duel, A, B);
    start_beginning(&mut duel, B, A);
    assert!(matches!(
        duel.score(hold, policy).unwrap(),
        BattlefieldOutcome::Scored { .. }
    ));
    assert_eq!(duel.turn.scores().points(A).unwrap(), 1);
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_PLACEMENT_PACK"]
fn forge_tracks_first_finalized_gear_globally_and_resets_next_turn() {
    let bytes = pack();
    let pack = read_pack(&bytes).unwrap();
    let (mut duel, site) = setup(&pack, "riftbound:ornn-s-forge");
    let base = own(&duel, SeatZone::Base);
    let hand = own(&duel, SeatZone::Hand);
    let first = place(&mut duel, "riftbound:mask-of-foresight", A, hand);
    let second = place(&mut duel, "riftbound:mask-of-foresight", A, hand);
    let energy = duel.rules.runes.energy();
    place(&mut duel, "riftbound:watchful-sentry", A, site);
    set_control(&mut duel, site, A);
    fund(&mut duel, None);
    let before = duel.resources.amount(A, energy).unwrap();
    deploy(&mut duel, first, base).unwrap();
    let once = duel.resources.amount(A, energy).unwrap();
    deploy(&mut duel, second, base).unwrap();
    let twice = duel.resources.amount(A, energy).unwrap();
    assert_eq!(once - twice, before - once + 1);
    advance(&mut duel, A, B);
    advance(&mut duel, B, A);
    let third = place(&mut duel, "riftbound:mask-of-foresight", A, hand);
    fund(&mut duel, None);
    deploy(&mut duel, third, base).unwrap();
    assert_eq!(duel.resources.amount(A, energy).unwrap(), once);
}

fn opponents_score(duel: &mut Duel<'_, Xoshiro256PlusPlus>, amount: u32) {
    duel.turn
        .scores_mut()
        .gain_points(
            PointAward {
                actor: B,
                amount,
                reason: PointReason::CardEffect,
                site: None,
            },
            false,
            false,
        )
        .unwrap();
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_PLACEMENT_PACK"]
fn find_your_center_requotes_live_opponent_score_draws_and_channels_exhausted() {
    let bytes = pack();
    let pack = read_pack(&bytes).unwrap();
    for (opponent, rebate) in [(4, 0), (5, 2)] {
        let (mut duel, _) = setup(&pack, "riftbound:ornn-s-forge");
        opponents_score(&mut duel, opponent);
        let hand = own(&duel, SeatZone::Hand);
        let runes = own(&duel, SeatZone::Runes);
        let source = place(&mut duel, "riftbound:find-your-center", A, hand);
        fund(&mut duel, None);
        let cost = printed(&duel, source);
        let before = duel.resources.amount(A, duel.rules.runes.energy()).unwrap();
        let id = duel
            .cast(SpellChoice {
                actor: A,
                source,
                targets: &[],
                chain_target: None,
            })
            .unwrap();
        assert_eq!(
            before - duel.resources.amount(A, duel.rules.runes.energy()).unwrap(),
            cost.energy - rebate
        );
        let hand_before = duel.world().members(hand).unwrap().len();
        let runes_before = duel.world().members(runes).unwrap().len();
        resolve(&mut duel, id);
        assert_eq!(duel.world().members(hand).unwrap().len(), hand_before + 1);
        let runes = duel.world().members(runes).unwrap();
        assert_eq!(runes.len(), runes_before + 1);
        assert_eq!(
            duel.world()
                .entity(runes[runes_before])
                .unwrap()
                .orientation,
            crate::turn::EXHAUSTED
        );
    }
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_PLACEMENT_PACK"]
fn poppy_paragon_readies_and_grants_experience_only_when_opponent_nears_victory() {
    let bytes = pack();
    let pack = read_pack(&bytes).unwrap();
    for (opponent, orientation, experience) in [(4, crate::turn::EXHAUSTED, 0), (5, READY, 3)] {
        let (mut duel, _) = setup(&pack, "riftbound:ornn-s-forge");
        opponents_score(&mut duel, opponent);
        let hand = own(&duel, SeatZone::Hand);
        let base = own(&duel, SeatZone::Base);
        let source = place(&mut duel, "riftbound:poppy-paragon", A, hand);
        fund(&mut duel, Some(RuneDomain::Body));
        let (deployment, entry) = enter_deployment(&mut duel, source, base).unwrap();
        if experience > 0 {
            duel.begin_trigger_placement().unwrap();
            let id = duel
                .place_trigger(
                    A,
                    0,
                    Announcement {
                        accepted: true,
                        targets: TargetBindings::new(),
                        payment: None,
                    },
                )
                .unwrap()
                .unwrap();
            assert_eq!(
                duel.finish_trigger_placement().unwrap(),
                Window::SpellPriority(A)
            );
            resolve(&mut duel, id);
        } else {
            duel.finish_chain_cleanup(deployment).unwrap();
        }
        assert_eq!(
            duel.world()
                .resolve_entity(entry.object)
                .unwrap()
                .orientation,
            orientation
        );
        let resource = pack_symbol(duel.pack, "resource", "experience").unwrap();
        assert_eq!(
            duel.resources
                .amount(A, ResourceId(resource.try_into().unwrap())),
            Some(experience)
        );
    }
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_PLACEMENT_PACK"]
fn sandswept_tomb_quotes_actual_friendly_target_and_later_ordered_role() {
    let bytes = pack();
    let pack = read_pack(&bytes).unwrap();
    let (mut duel, site) = setup(&pack, "riftbound:sandswept-tomb");
    let base = own(&duel, SeatZone::Base);
    let hand = own(&duel, SeatZone::Hand);
    let ally = place(&mut duel, "riftbound:apprentice-smith", A, site);
    let foe = place(&mut duel, "riftbound:apprentice-smith", B, site);
    place(&mut duel, "riftbound:apprentice-smith", A, base);
    let spell = place(&mut duel, "riftbound:brawl", A, hand);
    fund(&mut duel, None);
    let PrioritySubmission::SpellTarget(request) = choose_visible_spell(&mut duel, A, spell) else {
        panic!("Tomb rebate should enable Brawl");
    };
    let view = duel.observe(A).unwrap();
    let choices = view.candidates().unwrap();
    assert_eq!(choices.len(), 1);
    let cache = &duel.entry.observers[0];
    assert_eq!(
        cache.resolve_handle(duel.world(), choices[0].subject.unwrap()),
        Some(ally)
    );
    let id = duel
        .submit_spell_target(
            A,
            SpellTargetResponse {
                request,
                options: &[0],
            },
        )
        .unwrap();
    resolve(&mut duel, id);
    assert_eq!(
        duel.resources
            .amount(A, duel.rules.runes.power(RuneDomain::Body)),
        Some(0)
    );

    let falling = place(&mut duel, "riftbound:falling-star", A, hand);
    let domain = printed_power(&duel, falling);
    duel.resources
        .set(A, duel.rules.runes.power(domain), 1)
        .unwrap();
    let PrioritySubmission::OrderedStrike(first) = choose_visible_spell(&mut duel, A, falling)
    else {
        panic!("first ordered role remains payable through another target");
    };
    let view = duel.observe(A).unwrap();
    let index = view
        .candidates()
        .unwrap()
        .iter()
        .position(|candidate| {
            candidate
                .subject
                .and_then(|handle| duel.entry.observers[0].resolve_handle(duel.world(), handle))
                == Some(foe)
        })
        .unwrap();
    let next = duel
        .submit_ordered_strike(
            A,
            OrderedStrikeResponse {
                request: first,
                option: index.try_into().unwrap(),
            },
        )
        .unwrap();
    assert!(matches!(next, PrioritySubmission::OrderedStrike(_)));
    let view = duel.observe(A).unwrap();
    let choices = view.candidates().unwrap();
    assert_eq!(choices.len(), 1);
    assert_eq!(
        duel.entry.observers[0].resolve_handle(duel.world(), choices[0].subject.unwrap()),
        Some(ally)
    );
}
