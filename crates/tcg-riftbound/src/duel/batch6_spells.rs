//! Sideboard spells through the same public declarations and costs as a live match.
use super::{batch5a_spells::*, *};
use crate::{hidden::HideChoice, resources::RuneDomain};

const PORO: &str = "riftbound:veteran-poro";
const GEAR: &str = "riftbound:cloth-armor";
const DUST: &str = "riftbound:turn-to-dust";
const HELM: &str = "riftbound:helm-of-suppression";
const BARRAGE: &str = "riftbound:cannon-barrage";
const REBEL: &str = "riftbound:kai-sa-rebel";
const FACEBREAKER: &str = "riftbound:facebreaker";

fn funded<'p>(pack: &PackView<'p>) -> Game<'p> {
    let mut game = setup_duel(pack, DECK);
    for player in [A, B] {
        game.resources
            .set(player, game.rules.runes.energy(), 12)
            .unwrap();
        for domain in RuneDomain::ALL {
            game.resources
                .set(player, game.rules.runes.power(domain), 2)
                .unwrap();
        }
    }
    game
}

fn spell(game: &mut Game<'_>, seat: SeatId, key: &str) -> EntityRef {
    let hand = game.zones().owned(seat, SeatZone::Hand).unwrap();
    place(game, key, seat, hand)
}

fn choose_play(session: &mut Session<'_>, card: EntityRef) {
    let request = next(session);
    let handle = public_projection_tests::handle(session.duel(), request.actor, card);
    choose(session, |a| {
        a.kind == PriorityActionKind::PlaySpell as u16 && a.subject == Some(handle)
    });
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn turn_to_dust_marks_enemy_gear_until_its_controllers_next_beginning() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let base = game.zones().owned(B, SeatZone::Base).unwrap();
    let gear = place(&mut game, GEAR, B, base);
    let other = place(&mut game, GEAR, B, base);
    let source = spell(&mut game, A, DUST);
    let mut session = Session::new(game);
    select(&mut session, source);
    select(&mut session, gear);
    settle(&mut session);
    let temporary = pack_symbol(pack.body, "keyword", "Temporary").unwrap();
    assert_eq!(session.duel().has_keyword(gear, temporary), Some(true));
    assert_eq!(session.duel().has_keyword(other, temporary), Some(false));
    choose(&mut session, |a| {
        a.kind == PriorityActionKind::EndTurn as u16
    });
    settle(&mut session);
    let game = session.duel();
    assert!(game.is_live(other));
    assert_eq!(
        game.world().locate(gear.entity).unwrap().zone,
        game.zones().owned(B, SeatZone::Trash).unwrap()
    );
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn cannon_barrage_only_hits_all_enemy_combatants_and_can_be_cast_in_peace() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for fighting in [false, true] {
        let mut game = funded(&pack);
        let zones = game.zones();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let enemies = [0, 1].map(|_| place(&mut game, "riftbound:tryndamere-barbarian", A, base));
        let dormant = place(&mut game, PORO, A, zones.fields[1]);
        let defender = place(&mut game, PORO, B, zones.fields[0]);
        let source = spell(&mut game, if fighting { B } else { A }, BARRAGE);
        if fighting {
            attack(&mut game, 2);
        }
        let mut session = Session::new(game);
        if fighting {
            pass(&mut session);
        }
        select(&mut session, source);
        settle(&mut session);
        let game = session.duel();
        for unit in [dormant, defender, enemies[0], enemies[1]] {
            assert_eq!(
                game.counter(unit, game.rules.combat.damage_counter()),
                Some(if fighting && enemies.contains(&unit) {
                    2
                } else {
                    0
                })
            );
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn helm_of_suppression_taxes_only_opposing_spells_and_adds_only_power_when_empowered() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (copies, empower) in [(0, false), (1, false), (1, true), (2, true)] {
        let mut game = funded(&pack);
        let base = game.zones().owned(A, SeatZone::Base).unwrap();
        let helm = place(&mut game, HELM, A, base);
        if copies == 0 {
            game.entry.world.retire_entity(helm).unwrap();
        }
        if copies == 2 {
            place(&mut game, HELM, A, base);
        }
        let mine = spell(&mut game, A, BARRAGE);
        let theirs = spell(&mut game, B, BARRAGE);
        let energy = game.rules.runes.energy();
        let body = game.rules.runes.power(RuneDomain::Body);
        let calm = game.rules.runes.power(RuneDomain::Calm);
        for domain in RuneDomain::ALL {
            game.resources
                .set(
                    B,
                    game.rules.runes.power(domain),
                    u32::from(matches!(domain, RuneDomain::Body | RuneDomain::Calm)),
                )
                .unwrap();
        }
        let mut session = Session::new(game);
        if empower {
            next(&mut session);
            let handle = public_projection_tests::handle(session.duel(), A, helm);
            choose(&mut session, |a| {
                a.kind == PriorityActionKind::ActivateGear as u16 && a.subject == Some(handle)
            });
            settle(&mut session);
            let game = session.duel();
            assert_eq!(game.resources.amount(A, energy), Some(8));
            assert_eq!(game.resources.amount(A, calm), Some(1));
            assert_eq!(
                game.counter(helm, game.rules.showdown_members.empowered_counter()),
                Some(1)
            );
        }
        select(&mut session, mine);
        pass(&mut session);
        select(&mut session, theirs);
        let chain = session.duel().turn.priority().chain();
        let Item::Spell(own) = &chain[0].payload else {
            panic!()
        };
        assert_eq!(own.paid.receipt.spent_amount(A, energy), 2);
        let Item::Spell(enemy) = &chain[1].payload else {
            panic!()
        };
        assert_eq!(enemy.paid.receipt.spent_amount(B, energy), 2 + copies);
        assert_eq!(enemy.paid.receipt.spent_amount(B, body), 1);
        assert_eq!(enemy.paid.receipt.spent_amount(B, calm), u32::from(empower));
        settle(&mut session);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn kaisa_rebel_disarms_one_local_enemy_and_grants_reaction_only_here() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for here in [false, true] {
        let mut game = funded(&pack);
        let zones = game.zones();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let defender = place(&mut game, PORO, B, zones.fields[0]);
        let remote = place(&mut game, PORO, B, zones.fields[1]);
        let gear = place(&mut game, GEAR, A, base);
        place(&mut game, if here { REBEL } else { PORO }, A, base);
        if !here {
            place(&mut game, REBEL, A, zones.fields[1]);
        }
        let main = spell(&mut game, A, DUST);
        let action = spell(&mut game, A, "riftbound:thwonk");
        let reaction = spell(&mut game, A, BARRAGE);
        let might = pack_symbol(pack.body, "stat", "might").unwrap();
        let original = game.derived_stat(defender, might).unwrap();
        attack(&mut game, 1);
        let mut session = Session::new(game);
        if here {
            let req = next(&mut session);
            assert!(
                matches!(
                    req.phase,
                    SessionPhase::Priority(PriorityPrompt::TriggerTarget(_))
                ),
                "{req:?}"
            );
            assert_eq!(session.observe(A).unwrap().candidates().unwrap().len(), 1);
            select(&mut session, defender);
            settle(&mut session);
            assert_eq!(
                session.duel().derived_stat(defender, might),
                Some(original - 1)
            );
            assert_eq!(session.duel().derived_stat(remote, might), Some(original));
        }
        assert_eq!(offered(&mut session, main), here);
        select(&mut session, reaction);
        assert_eq!(offered(&mut session, action), here);
        assert_eq!(offered(&mut session, main), here);
        if here {
            select(&mut session, main);
            select(&mut session, gear);
            assert_eq!(session.duel().turn.priority().chain().len(), 2);
            settle(&mut session);
            assert_eq!(
                session.duel().has_keyword(
                    gear,
                    pack_symbol(pack.body, "keyword", "Temporary").unwrap()
                ),
                Some(true)
            );
        }
    }
}

pub(super) fn advance_turn(game: &mut Game<'_>, player: SeatId) {
    game.begin_ending(player).unwrap();
    game.finish_ending().unwrap();
    game.awaken(false).unwrap();
    game.finish_beginning().unwrap();
    game.channel(game.turn.base_channel_limit(), 0).unwrap();
    game.draw_for_turn().unwrap();
    game.finish_draw().unwrap();
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn facebreaker_requires_opposing_units_at_one_site_and_concealment_locks_the_pair() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (concealed, tax) in [(false, 0), (true, 0), (true, 1)] {
        let mut game = funded(&pack);
        let [site, other] = game.zones().fields;
        let first = place(&mut game, PORO, A, site);
        let ally = place(&mut game, PORO, A, site);
        game.fields[0].controller = Some(A);
        game.sync_site_controllers();
        let mut source = spell(&mut game, A, FACEBREAKER);
        if concealed {
            source = game
                .hide(HideChoice {
                    actor: A,
                    source,
                    site,
                })
                .unwrap()
                .record
                .source;
            advance_turn(&mut game, A);
            advance_turn(&mut game, B);
        }
        let remote = place(&mut game, PORO, B, other);
        assert!(!offered(&mut Session::new(game.clone()), source));
        place(&mut game, PORO, A, other);
        assert_eq!(offered(&mut Session::new(game.clone()), source), !concealed);
        let opponent = place(&mut game, PORO, B, site);
        if tax != 0 {
            let enemy_base = game.zones().owned(B, SeatZone::Base).unwrap();
            place(&mut game, HELM, B, enemy_base);
            game.resources
                .set(A, game.rules.runes.energy(), tax)
                .unwrap();
        }
        let mut session = Session::new(game);
        choose_play(&mut session, source);
        let req = next(&mut session);
        let view = session.observe(A).unwrap();
        let options = view.candidates().unwrap();
        assert_eq!(options.len(), if concealed { 3 } else { 5 });
        let find = |card| {
            options
                .iter()
                .position(|c| {
                    c.subject == Some(public_projection_tests::handle(session.duel(), A, card))
                })
                .unwrap() as u16
        };
        let (i, j, k) = (find(first), find(ally), find(opponent));
        if !concealed {
            let invalid = SessionInput::Set(vec![i, find(remote)]);
            assert!(session.submit(A, req.request, &invalid).is_err());
        }
        assert!(
            session
                .submit(A, req.request, &SessionInput::Set(vec![i, j]))
                .is_err()
        );
        session
            .submit(A, req.request, &SessionInput::Set(vec![i, k]))
            .unwrap();
        let game = session.duel();
        let Item::Spell(played) = &game.turn.priority().chain()[0].payload else {
            panic!()
        };
        assert_eq!(
            played
                .paid
                .receipt
                .spent_amount(A, game.rules.runes.energy()),
            if concealed { tax } else { 2 }
        );
        settle(&mut session);
        let game = session.duel();
        assert_eq!(game.can_assign_combat_damage(first), Some(false));
        assert_eq!(game.can_assign_combat_damage(opponent), Some(false));
        assert_eq!(game.can_assign_combat_damage(ally), Some(true));
        assert_eq!(game.can_assign_combat_damage(remote), Some(true));
    }
}
