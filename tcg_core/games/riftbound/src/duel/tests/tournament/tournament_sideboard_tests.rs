use crate::{
    hidden::HideChoice,
    resources::{RuneDomain, printed_box},
    spells::{RepeatDecision, SpellRepeatResponse, SpellTargetResponse},
};

use super::*;

type Game<'p> = Duel<'p, Xoshiro256PlusPlus>;
const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const UNIT: &str = "riftbound:veteran-poro";
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
);
const FIZZLE: FizzlePolicy = FizzlePolicy::KeepIndependentEffects;

fn bytes() -> Vec<u8> {
    fs::read(std::env::var_os("TCG_RIFTBOUND_TOURNAMENT_SIDEBOARD_PACK").unwrap()).unwrap()
}

fn game<'p>(pack: &PackView<'p>) -> Game<'p> {
    setup_duel(
        pack,
        &DECK.replace("riftbound:veiled-temple", "riftbound:sunken-temple"),
    )
}

fn zone(game: &Game<'_>, seat: SeatId, area: SeatZone) -> ZoneId {
    game.zones().owned(seat, area).unwrap()
}

fn hand(game: &mut Game<'_>, seat: SeatId, card: &str) -> EntityRef {
    let hand = zone(game, seat, SeatZone::Hand);
    place(game, card, seat, hand)
}

fn fund(game: &mut Game<'_>, seat: SeatId, energy: u32) {
    game.resources
        .set(seat, game.rules.runes.energy(), energy)
        .unwrap();
    for domain in RuneDomain::ALL {
        game.resources
            .set(seat, game.rules.runes.power(domain), 8)
            .unwrap();
    }
}

fn control(game: &mut Game<'_>, site: ZoneId, seat: SeatId) {
    game.fields
        .iter_mut()
        .find(|field| field.site == site)
        .unwrap()
        .controller = Some(seat);
    game.sync_site_controllers();
}

fn routes(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

fn candidate(game: &Game<'_>, actor: SeatId, target: EntityRef) -> Option<u16> {
    game.observe(actor)
        .unwrap()
        .candidates()?
        .iter()
        .position(|action| {
            action.subject.and_then(|handle| {
                game.entry.observers[usize::from(actor.index())]
                    .resolve_handle(game.world(), handle)
            }) == Some(target)
        })
        .map(|index| index.try_into().unwrap())
}

fn end_turn(game: &mut Game<'_>, actor: SeatId) {
    game.begin_ending(actor).unwrap();
    game.finish_ending().unwrap();
    game.awaken(false).unwrap();
}

fn finish_beginning(game: &mut Game<'_>) {
    game.finish_beginning().unwrap();
    game.channel(0, 0).unwrap();
    game.draw_for_turn().unwrap();
    game.finish_draw().unwrap();
}

fn resolve(game: &mut Game<'_>, id: ChainId, actor: SeatId) {
    let other = if actor == A { B } else { A };
    assert_eq!(submit_pass(game, actor), Window::SpellPriority(other));
    assert_eq!(submit_pass(game, other), Window::ReadyToResolve(id));
    assert_eq!(
        game.begin_chain_resolution(FIZZLE).unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
    assert_eq!(
        game.advance_effect(96).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
}

fn cast(game: &mut Game<'_>, actor: SeatId, source: EntityRef, target: EntityRef) -> ChainId {
    let PrioritySubmission::SpellTarget(request) = choose_visible_spell(game, actor, source) else {
        panic!("ordinary named target");
    };
    let option = candidate(game, actor, target).unwrap();
    game.submit_spell_target(
        actor,
        SpellTargetResponse {
            request,
            options: &[option],
        },
    )
    .unwrap()
}

fn attack(game: &mut Game<'_>, actor: SeatId, site: ZoneId) {
    let mut move_group = game
        .prepare_move(
            MoveCommand {
                actor,
                destination: site,
            },
            routes,
        )
        .unwrap();
    let MoveCommit::Applied(receipt) = game.commit_move(&mut move_group, &[0], routes).unwrap()
    else {
        panic!("advance the attacker through an ordinary move");
    };
    game.capture_moved(receipt).unwrap();
    assert!(game.open_move_showdown(receipt, false).unwrap());
}

fn damage(game: &Game<'_>, target: EntityRef) -> i32 {
    let counter = pack_symbol(game.pack, "counter", "damage").unwrap();
    game.view().counter(target, counter).unwrap_or(0)
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_SIDEBOARD_PACK"]
fn crescent_strike_places_collateral_only_at_the_declared_field_when_primary_leaves() {
    let raw = bytes();
    let pack = read_pack(&raw).unwrap();
    for (leaves, relocates) in [(false, false), (true, false), (false, true)] {
        let mut game = game(&pack);
        let [selected, remote] = game.zones().fields;
        fund(&mut game, A, 18);
        let source = hand(&mut game, A, "riftbound:crescent-strike");
        let primary = place(&mut game, "riftbound:navori-scout", B, selected);
        let collateral = place(&mut game, UNIT, B, selected);
        let friend = place(&mut game, UNIT, A, selected);
        let away = place(&mut game, UNIT, B, remote);
        control(&mut game, selected, B);
        control(&mut game, remote, B);
        let PrioritySubmission::SpellZoneFirst(request) =
            choose_visible_spell(&mut game, A, source)
        else {
            panic!("the field is chosen before enemy targets");
        };
        let fields = game.observe(A).unwrap().candidates().unwrap();
        assert_eq!(fields.len(), 2);
        let option = fields
            .iter()
            .position(|choice| choice.aux == u16::from(selected.0))
            .unwrap()
            .try_into()
            .unwrap();
        let PrioritySubmission::SpellZoneFirst(request) = game
            .submit_spell_zone_first(
                A,
                SpellTargetResponse {
                    request,
                    options: &[option],
                },
            )
            .unwrap()
        else {
            panic!("choose an enemy at the selected field");
        };
        assert!(candidate(&game, A, away).is_none());
        assert!(candidate(&game, A, friend).is_none());
        assert!(candidate(&game, A, collateral).is_some());
        let option = candidate(&game, A, primary).unwrap();
        assert_eq!(
            game.observe(A).unwrap().candidates().unwrap()[usize::from(option)].cost_ref,
            1
        );
        let PrioritySubmission::Spell(id) = game
            .submit_spell_zone_first(
                A,
                SpellTargetResponse {
                    request,
                    options: &[option],
                },
            )
            .unwrap()
        else {
            panic!("paid Crescent");
        };
        if leaves || relocates {
            let (destination, incarnation) = if leaves {
                (zone(&game, B, SeatZone::Hand), IncarnationChange::Advance)
            } else {
                (remote, IncarnationChange::Preserve)
            };
            crate::combat_apply::move_to(&mut game.entry.world, primary, destination, incarnation)
                .unwrap();
        }
        resolve(&mut game, id, A);
        assert_eq!(damage(&game, collateral), 1);
        assert_eq!(damage(&game, friend), 0);
        assert_eq!(damage(&game, away), 0);
        if !leaves {
            assert_eq!(damage(&game, primary), if relocates { 0 } else { 4 });
        }
    }
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_SIDEBOARD_PACK"]
fn existential_dread_stuns_then_recalls_the_same_attacker_with_repeat() {
    let raw = bytes();
    let pack = read_pack(&raw).unwrap();
    let mut game = game(&pack);
    let site = game.zones().fields[0];
    let enemy_base = zone(&game, B, SeatZone::Base);
    let attacker = place(&mut game, UNIT, B, enemy_base);
    let distant = game.zones().fields[1];
    let offsite_enemy = place(&mut game, UNIT, B, distant);
    let defender = place(&mut game, UNIT, A, site);
    control(&mut game, site, A);
    end_turn(&mut game, A);
    finish_beginning(&mut game);
    attack(&mut game, B, site);
    assert_eq!(submit_pass(&mut game, B), Window::ShowdownFocus(A));
    fund(&mut game, A, 20);
    let source = hand(&mut game, A, "riftbound:existential-dread");
    let PrioritySubmission::SpellRepeat(request) = choose_visible_spell(&mut game, A, source)
    else {
        panic!("Repeat is elected before target declarations");
    };
    let (_, repeats) = game.observe(A).unwrap().spell_repeat().unwrap();
    let option = repeats
        .iter()
        .position(|decision| {
            matches!(
                decision,
                RepeatDecision::Pay {
                    energy: 2,
                    power: 0
                }
            )
        })
        .unwrap()
        .try_into()
        .unwrap();
    let PrioritySubmission::SpellTarget(request) = game
        .submit_spell_repeat(A, SpellRepeatResponse { request, option })
        .unwrap()
    else {
        panic!("the first execution has its own target request");
    };
    assert!(candidate(&game, A, defender).is_none());
    assert!(candidate(&game, A, offsite_enemy).is_none());
    let option = candidate(&game, A, attacker).unwrap();
    let SpellRepeatSubmission::Target(request) = game
        .submit_spell_repeat_target(
            A,
            SpellTargetResponse {
                request,
                options: &[option],
            },
        )
        .unwrap()
    else {
        panic!("the second execution also declares a target");
    };
    let option = candidate(&game, A, attacker).unwrap();
    let SpellRepeatSubmission::Spell(id) = game
        .submit_spell_repeat_target(
            A,
            SpellTargetResponse {
                request,
                options: &[option],
            },
        )
        .unwrap()
    else {
        panic!("both repeat instances paid");
    };
    assert_eq!(submit_pass(&mut game, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(&mut game, B), Window::ReadyToResolve(id));
    assert_eq!(
        game.begin_chain_resolution(FIZZLE).unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
    for _ in 0..4 {
        if game.advance_effect(96).unwrap() == (ChainProgress::CleaningUp { id, entered: None }) {
            break;
        }
    }
    assert_eq!(game.turn.priority().window(), Window::CleaningUp(id));
    assert_eq!(
        game.world().locate(attacker.entity).unwrap().zone,
        zone(&game, B, SeatZone::Hand)
    );
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_SIDEBOARD_PACK"]
fn decree_of_insight_waives_deflect_for_enemy_body_only() {
    let raw = bytes();
    let pack = read_pack(&raw).unwrap();
    let mut game = game(&pack);
    let site = game.zones().fields[0];
    let body = place(&mut game, "riftbound:deadbloom-predator", B, site);
    let friendly = place(&mut game, "riftbound:deadbloom-predator", A, site);
    let wrong_domain = place(&mut game, "riftbound:navori-scout", B, site);
    let source = hand(&mut game, A, "riftbound:decree-of-insight");
    let state = game.world().resolve_entity(source).unwrap();
    let printed = printed_box(game.pack, state.definition).unwrap();
    let (energy, might) = (
        game.rules.runes.energy(),
        pack_symbol(game.pack, "stat", "might").unwrap(),
    );
    let before = game.view().derived_stat(body, might).unwrap();
    fund(&mut game, A, printed.energy);
    let deflect = pack_symbol(game.pack, "keyword", "Deflect").unwrap();
    assert_eq!(game.has_keyword(body, deflect), Some(true));
    let body_definition = game.world().resolve_entity(body).unwrap().definition;
    let printing = &game.pack.cards[body_definition.0 as usize];
    assert!(crate::spells::printed_deflect(game.pack, printing).unwrap() > 0);
    let PrioritySubmission::SpellTarget(request) = choose_visible_spell(&mut game, A, source)
    else {
        panic!("printed cost is payable despite Defender's Deflect");
    };
    assert!(candidate(&game, A, friendly).is_none());
    assert!(candidate(&game, A, wrong_domain).is_none());
    let option = candidate(&game, A, body).unwrap();
    assert_eq!(
        game.observe(A).unwrap().candidates().unwrap()[usize::from(option)].cost_ref,
        0
    );
    let id = game
        .submit_spell_target(
            A,
            SpellTargetResponse {
                request,
                options: &[option],
            },
        )
        .unwrap();
    assert_eq!(game.resources.amount(A, energy), Some(0));
    resolve(&mut game, id, A);
    game.finish_chain_cleanup(id).unwrap();
    assert_eq!(game.view().derived_stat(body, might), Some(before - 5));
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_SIDEBOARD_PACK"]
fn decree_of_rage_remains_on_chain_after_legal_defy_selection() {
    let raw = bytes();
    let pack = read_pack(&raw).unwrap();
    let mut game = game(&pack);
    let site = game.zones().fields[0];
    let calm = place(&mut game, "riftbound:navori-scout", B, site);
    let source = hand(&mut game, A, "riftbound:decree-of-rage");
    let defy = hand(&mut game, B, "riftbound:defy");
    fund(&mut game, A, 16);
    fund(&mut game, B, 16);
    let rage = cast(&mut game, A, source, calm);
    assert_eq!(submit_pass(&mut game, A), Window::SpellPriority(B));
    let PrioritySubmission::ChainSpell(request) = choose_visible_spell(&mut game, B, defy) else {
        panic!("uncounterable cards still appear on Defy's target ballot");
    };
    let PrioritySubmission::Spell(defy) = game
        .submit_chain_spell(B, PriorityResponse { request, option: 0 })
        .unwrap()
    else {
        panic!("Defy is legally announced against Rage");
    };
    resolve(&mut game, defy, B);
    game.finish_chain_cleanup(defy).unwrap();
    assert!(
        game.turn
            .priority()
            .chain()
            .iter()
            .any(|entry| entry.id == rage)
    );
    resolve(&mut game, rage, A);
    assert_eq!(damage(&game, calm), 4);
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_SIDEBOARD_PACK"]
fn noxus_saboteur_blocks_only_opposing_hidden_reveals_at_its_current_site() {
    let raw = bytes();
    let pack = read_pack(&raw).unwrap();
    let mut game = game(&pack);
    let [site, away] = game.zones().fields;
    let base = zone(&game, B, SeatZone::Base);
    let saboteur = place(&mut game, "riftbound:noxus-saboteur", B, base);
    place(&mut game, UNIT, A, site);
    place(&mut game, UNIT, A, away);
    control(&mut game, site, A);
    control(&mut game, away, A);
    fund(&mut game, A, 16);
    let at_site = hand(&mut game, A, "riftbound:consult-the-past");
    let elsewhere = hand(&mut game, A, "riftbound:consult-the-past");
    let at_site = game
        .hide(HideChoice {
            actor: A,
            source: at_site,
            site,
        })
        .unwrap()
        .record
        .source;
    let elsewhere = game
        .hide(HideChoice {
            actor: A,
            source: elsewhere,
            site: away,
        })
        .unwrap()
        .record
        .source;
    end_turn(&mut game, A);
    finish_beginning(&mut game);
    attack(&mut game, B, site);
    assert_eq!(submit_pass(&mut game, B), Window::ShowdownFocus(A));
    assert!(matches!(
        game.open_priority(routes, &[]).unwrap(),
        PriorityPrompt::Choice { actor: A, .. }
    ));
    assert!(candidate(&game, A, at_site).is_none());
    assert!(candidate(&game, A, elsewhere).is_some());
    let private = game.entity_zone(at_site).unwrap();
    assert!(game.zones().is_concealed(game.world(), private));
    assert!(
        game.observe(B)
            .unwrap()
            .hidden_cards_with_faces()
            .all(|card| card.face.is_none())
    );
    crate::combat_apply::move_to(
        &mut game.entry.world,
        saboteur,
        base,
        IncarnationChange::Advance,
    )
    .unwrap();
    assert!(matches!(
        game.open_priority(routes, &[]).unwrap(),
        PriorityPrompt::Choice { actor: A, .. }
    ));
    assert!(candidate(&game, A, at_site).is_some());
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_SIDEBOARD_PACK"]
fn leblanc_suppresses_friendly_temporary_until_she_leaves_the_same_battlefield() {
    let raw = bytes();
    let pack = read_pack(&raw).unwrap();
    for (same_site, leaves) in [(true, false), (false, false), (true, true)] {
        let mut game = game(&pack);
        let site = game.zones().fields[0];
        let base = zone(&game, A, SeatZone::Base);
        let source = place(&mut game, "riftbound:leblanc-everywhere-at-once", A, site);
        let sprite = place(
            &mut game,
            "riftbound:sprite",
            A,
            if same_site { site } else { base },
        );
        control(&mut game, site, A);
        let backline = pack_symbol(game.pack, "keyword", "Backline").unwrap();
        assert_eq!(game.has_keyword(source, backline), Some(true));
        if leaves {
            crate::combat_apply::move_to(
                &mut game.entry.world,
                source,
                base,
                IncarnationChange::Preserve,
            )
            .unwrap();
        }
        end_turn(&mut game, A);
        finish_beginning(&mut game);
        end_turn(&mut game, B);
        game.capture_beginning().unwrap();
        let captured = game
            .pending_triggers()
            .iter()
            .any(|trigger| trigger.origin.source == sprite);
        assert_eq!(captured, !same_site || leaves);
        if captured {
            game.begin_trigger_placement().unwrap();
            let id = game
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
            game.finish_trigger_placement().unwrap();
            resolve(&mut game, id, A);
            game.finish_chain_cleanup(id).unwrap();
            assert!(!game.is_live(sprite));
        } else {
            assert!(game.is_live(sprite));
        }
    }
}
