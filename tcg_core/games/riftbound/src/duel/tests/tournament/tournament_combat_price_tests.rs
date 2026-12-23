use super::*;
use crate::{resources::RuneDomain, spells::SpellTargetResponse};

type Game<'p> = Duel<'p, Xoshiro256PlusPlus>;
const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
);

fn bytes() -> Vec<u8> {
    fs::read(std::env::var_os("TCG_RIFTBOUND_TOURNAMENT_COMBAT_PRICE_PACK").unwrap()).unwrap()
}

fn fixture<'p>(pack: &PackView<'p>) -> Game<'p> {
    setup_duel(
        pack,
        &DECK.replace("riftbound:veiled-temple", "riftbound:sunken-temple"),
    )
}

fn place_owned(game: &mut Game<'_>, seat: SeatId, zone: SeatZone, card: &str) -> EntityRef {
    let zone = game.zones().owned(seat, zone).unwrap();
    place(game, card, seat, zone)
}

fn routes(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

fn index(game: &Game<'_>, actor: SeatId, source: EntityRef) -> u16 {
    game.observe(actor)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|candidate| {
            candidate.subject.and_then(|handle| {
                game.entry.observers[usize::from(actor.index())]
                    .resolve_handle(game.world(), handle)
            }) == Some(source)
        })
        .expect("visible source or target")
        .try_into()
        .unwrap()
}

fn quote(game: &mut Game<'_>, actor: SeatId, source: EntityRef) -> (u32, u32) {
    assert!(
        matches!(game.open_priority(routes, &[]).unwrap(), PriorityPrompt::Choice { actor: seat, .. } if seat == actor)
    );
    let option = usize::from(index(game, actor, source));
    let view = game.observe(actor).unwrap();
    let action = &view.candidates().unwrap()[option];
    let cost = view.priority_cost(action.cost_ref).expect("spell price");
    (cost.energy, cost.power)
}

fn move_attack(game: &mut Game<'_>, destination: ZoneId, members: &[EntityRef]) {
    let mut movement = game
        .prepare_move(
            MoveCommand {
                actor: A,
                destination,
            },
            routes,
        )
        .unwrap();
    let choices = members
        .iter()
        .map(|unit| {
            movement
                .candidates()
                .iter()
                .position(|candidate| candidate.unit == *unit)
                .unwrap()
                .try_into()
                .unwrap()
        })
        .collect::<Vec<_>>();
    let MoveCommit::Applied(receipt) = game.commit_move(&mut movement, &choices, routes).unwrap()
    else {
        panic!("native combat move");
    };
    game.capture_moved(receipt).unwrap();
    assert!(game.open_move_showdown(receipt, false).unwrap());
}

fn spell_target(
    game: &mut Game<'_>,
    actor: SeatId,
    spell: EntityRef,
    target: EntityRef,
) -> ChainId {
    let PrioritySubmission::SpellTarget(request) = choose_visible_spell(game, actor, spell) else {
        panic!("ordinary spell target");
    };
    let option = index(game, actor, target);
    game.submit_spell_target(
        actor,
        SpellTargetResponse {
            request,
            options: &[option],
        },
    )
    .unwrap()
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_COMBAT_PRICE_PACK"]
fn vex_adjusts_both_real_quotes_only_while_present_at_the_contested_site() {
    let raw = bytes();
    let pack = read_pack(&raw).unwrap();
    for (vex_attacks, contest, leaves) in [
        (true, true, false),
        (false, true, false),
        (true, false, false),
        (true, true, true),
    ] {
        let mut game = fixture(&pack);
        let [contested, empty] = game.zones().fields;
        let vex = place_owned(&mut game, A, SeatZone::Base, "riftbound:vex-cheerless");
        let ally = place_owned(&mut game, A, SeatZone::Base, "riftbound:veteran-poro");
        place(&mut game, "riftbound:navori-scout", B, contested);
        let peer = place_owned(&mut game, B, SeatZone::Base, "riftbound:veteran-poro");
        let shown = place_owned(&mut game, A, SeatZone::Hand, "riftbound:discipline");
        let floor = place_owned(&mut game, A, SeatZone::Hand, "riftbound:hunker-down");
        let opposing = place_owned(&mut game, B, SeatZone::Hand, "riftbound:discipline");
        game.fields[0].controller = Some(B);
        game.sync_site_controllers();
        let energy = game.rules.runes.energy();
        let fury = game.rules.runes.power(RuneDomain::Fury);
        game.resources.set(A, energy, 8).unwrap();
        game.resources.set(B, energy, 8).unwrap();
        game.resources.set(B, fury, 1).unwrap();
        assert_eq!(quote(&mut game, A, shown), (2, 0));
        let members = if vex_attacks {
            vec![ally, vex]
        } else {
            vec![ally]
        };
        move_attack(&mut game, if contest { contested } else { empty }, &members);
        if leaves {
            let base = game.zones().owned(A, SeatZone::Base).unwrap();
            crate::combat_apply::move_to(
                &mut game.entry.world,
                vex,
                base,
                IncarnationChange::Preserve,
            )
            .unwrap();
        }
        let applies = vex_attacks && contest && !leaves;
        assert_eq!(quote(&mut game, A, shown), (2 - u32::from(applies), 0));
        assert_eq!(quote(&mut game, A, floor), (1, 0));
        assert_eq!(submit_pass(&mut game, A), Window::ShowdownFocus(B));
        assert_eq!(
            quote(&mut game, B, opposing),
            (2 + u32::from(applies), u32::from(applies))
        );
        let id = spell_target(&mut game, B, opposing, peer);
        assert_eq!(
            game.resources.amount(B, energy),
            Some(6 - u32::from(applies))
        );
        assert_eq!(game.resources.amount(B, fury), Some(1 - u32::from(applies)));
        assert_eq!(game.turn.priority().chain().last().unwrap().id, id);
    }
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_COMBAT_PRICE_PACK"]
fn vex_keeps_the_enemy_typed_requirement_and_spends_leftover_friendly_credit_on_deflect() {
    let raw = bytes();
    let pack = read_pack(&raw).unwrap();
    let mut game = fixture(&pack);
    let field = game.zones().fields[0];
    let vex = place_owned(&mut game, A, SeatZone::Base, "riftbound:vex-cheerless");
    let foe = place(&mut game, "riftbound:navori-scout", B, field);
    let aid = place_owned(&mut game, A, SeatZone::Hand, "riftbound:discipline");
    let defensive = place_owned(&mut game, B, SeatZone::Hand, "riftbound:defy");
    game.fields[0].controller = Some(B);
    game.sync_site_controllers();
    let energy = game.rules.runes.energy();
    let calm = game.rules.runes.power(RuneDomain::Calm);
    let fury = game.rules.runes.power(RuneDomain::Fury);
    game.resources.set(A, energy, 1).unwrap();
    game.resources.set(B, energy, 2).unwrap();
    game.resources.set(B, calm, 1).unwrap();
    game.resources.set(B, fury, 1).unwrap();
    move_attack(&mut game, field, &[vex]);
    let lower = spell_target(&mut game, A, aid, foe);
    assert_eq!(game.resources.amount(A, energy), Some(0));
    assert_eq!(submit_pass(&mut game, A), Window::SpellPriority(B));
    assert_eq!(quote(&mut game, B, defensive), (2, 2));
    let PrioritySubmission::ChainSpell(request) = choose_visible_spell(&mut game, B, defensive)
    else {
        panic!("Defy's lower card is selectable");
    };
    let PrioritySubmission::Spell(upper) = game
        .submit_chain_spell(B, PriorityResponse { request, option: 0 })
        .unwrap()
    else {
        panic!("Defy pays typed and additional Rainbow Power");
    };
    assert!(upper > lower);
    assert_eq!(game.resources.amount(B, energy), Some(0));
    assert_eq!(game.resources.amount(B, calm), Some(0));
    assert_eq!(game.resources.amount(B, fury), Some(0));
}
