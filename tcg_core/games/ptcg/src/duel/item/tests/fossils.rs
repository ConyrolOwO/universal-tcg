use super::*;
use crate::printed::Element;

const FOSSIL: EntityId = EntityId(2);

fn choose(duel: &mut Game, select: impl Fn(&Decision) -> bool) {
    duel.advance().unwrap();
    let menu = duel.pending.as_ref().unwrap();
    let index = menu.decisions.iter().position(select).unwrap();
    duel.submit(menu.seat, menu.id, DuelAnswer::Option(index as u16))
        .unwrap();
}

fn played(name: &str) -> Game {
    let mut duel = fixture(name);
    let id = duel.definition(FOSSIL).unwrap();
    assert!(!duel.pool.is_basic_pokemon(id));
    let mut invalid = [by_name(&duel.pool, "基本超能量"); 60];
    invalid[0] = id;
    assert!(duel.pool.validate_deck(&invalid).is_err());
    assert!(duel.pokemon(FOSSIL).is_err());
    play_first_trainer(&mut duel);
    duel.advance().unwrap();
    let card = duel.pokemon(FOSSIL).unwrap();
    assert_eq!(
        (card.hp, card.stage, card.element, card.prizes),
        (60, 0, Element::Colorless, 1)
    );
    assert!(card.attacks.is_empty());
    duel.inflict_status(FOSSIL, 31).unwrap();
    assert_eq!(duel.combat.conditions[2].flags, 0);
    duel
}

fn activate(duel: &mut Game) {
    duel.pending = None;
    duel.move_cards(A, ZoneKind::Active, ZoneKind::Bench, &[EntityId(0)])
        .unwrap();
    duel.move_cards(A, ZoneKind::Bench, ZoneKind::Active, &[FOSSIL])
        .unwrap();
    duel.advance().unwrap();
    assert!(
        !duel
            .pending
            .as_ref()
            .unwrap()
            .decisions
            .iter()
            .any(|d| matches!(d, Decision::Retreat { .. }))
    );
}

#[test]
#[ignore = "requires the Simplified Chinese Standard archive at TCG_PTCG_STANDARD_PACK"]
fn fossils_are_items_until_played_and_obey_the_same_evolution_clock() {
    for name in ["古老的甲壳化石", "古老的贝壳化石"] {
        let mut duel = played(name);
        assert!(
            !duel
                .pending
                .as_ref()
                .unwrap()
                .decisions
                .iter()
                .any(|d| matches!(d, Decision::Evolve { .. } | Decision::PlayItem(EntityId(4))))
        );
        for _ in 0..2 {
            choose(&mut duel, |d| matches!(d, Decision::EndTurn));
        }
        let top = if name == "古老的贝壳化石" {
            choose(&mut duel, |d| matches!(d, Decision::PlayItem(EntityId(4))));
            assert_eq!(respond(&mut duel), DuelWindow::ItemSearch);
            assert_eq!(respond(&mut duel), DuelWindow::ItemSearch);
            EntityId(5)
        } else {
            choose(&mut duel, |d| {
                matches!(d, Decision::Evolve { target: FOSSIL, .. })
            });
            EntityId(4)
        };
        assert_eq!(duel.members(A, ZoneKind::Bench), [EntityId(1), top]);
        assert!(duel.pokemon(FOSSIL).is_err());
        assert_eq!(duel.observe(B).unwrap().evolution_stacks.len(), 1);
    }
}

#[test]
#[ignore = "requires the Simplified Chinese Standard archive at TCG_PTCG_STANDARD_PACK"]
fn discard_promotes_without_retreat_or_prizes_and_cleans_up() {
    let mut duel = played("古老的背盖化石");
    duel.attach_basic(A, ZoneKind::Hand, EntityId(4), FOSSIL)
        .unwrap();
    activate(&mut duel);
    assert!(duel.guard_effects(duel.active(B).unwrap(), FOSSIL).unwrap());
    duel.damage[2] = 30;
    choose(&mut duel, |d| {
        matches!(
            d,
            Decision::DiscardFossil {
                replacement: Some(EntityId(1)),
                ..
            }
        )
    });
    assert_eq!(duel.active(A).unwrap(), EntityId(1));
    assert!(!duel.turn.retreated);
    assert_eq!(duel.members(B, ZoneKind::Prize).len(), 6);
    assert_eq!(duel.members(A, ZoneKind::Discard), [EntityId(4), FOSSIL]);
    assert_eq!(duel.damage[2], 0);
    assert_eq!(duel.energy[4].host(), None);
    assert!(duel.pokemon(FOSSIL).is_err());
    assert_eq!(respond(&mut duel), DuelWindow::Main);
}

#[test]
#[ignore = "requires the Simplified Chinese Standard archive at TCG_PTCG_STANDARD_PACK"]
fn knockout_awards_a_prize_and_discarding_the_last_fossil_loses() {
    let mut duel = played("古老的背盖化石");
    duel.pending = None;
    duel.damage[2] = 60;
    assert!(duel.resolve_main_knockouts().unwrap());
    assert!(matches!(duel.turn.phase, Phase::Prizes(B, 1)));
    assert!(duel.members(A, ZoneKind::Discard).contains(&FOSSIL));

    let mut duel = played("古老的背盖化石");
    activate(&mut duel);
    duel.pending = None;
    let bench = duel.members(A, ZoneKind::Bench).to_vec();
    duel.move_cards(A, ZoneKind::Bench, ZoneKind::Discard, &bench)
        .unwrap();
    choose(&mut duel, |d| {
        matches!(
            d,
            Decision::DiscardFossil {
                replacement: None,
                ..
            }
        )
    });
    assert_eq!(
        duel.advance().unwrap(),
        DuelProgress::Finished(DuelResult {
            winner: B,
            reason: WinReason::NoPokemon
        })
    );
}

#[test]
#[ignore = "requires the Simplified Chinese Standard archive at TCG_PTCG_STANDARD_PACK"]
fn printed_guards_distinguish_attack_damage_abilities_and_friendly_effects() {
    let mut feather = played("古老的羽毛化石");
    feather.bench_strike(B, FOSSIL, 50).unwrap();
    assert_eq!(feather.damage[2], 0);
    choose(&mut feather, |d| {
        matches!(d, Decision::DiscardFossil { .. })
    });
    assert_eq!(feather.members(A, ZoneKind::Discard), [FOSSIL]);
    let mut armor = played("古老的甲壳化石");
    armor.bench_strike(B, FOSSIL, 50).unwrap();
    assert_eq!(armor.damage[2], 20);
    let mut amber = played("古老的秘密琥珀");
    let active = amber.definition(amber.active(B).unwrap()).unwrap();
    let Some(CardRules::Pokemon(source)) = amber.rules.get_mut(&active) else {
        panic!()
    };
    source.ability = abilities::Ability::CheckupDamage(20, 1);
    amber.ability_checkup(A).unwrap();
    assert_eq!((amber.damage[2], amber.damage[1]), (0, 20));
    amber.bench_strike(B, FOSSIL, 10).unwrap();
    assert_eq!(amber.damage[2], 10);
}

#[test]
#[ignore = "requires the Simplified Chinese Standard archive at TCG_PTCG_STANDARD_PACK"]
fn root_and_shell_limit_the_opponent_only_in_the_active_spot() {
    let mut duel = played("古老的根状化石");
    duel.turn.number = 3;
    let attacker = duel.active(B).unwrap();
    let attack = duel.pokemon(attacker).unwrap().attacks[0];
    let mut energy = vec![Element::Wild; usize::from(attack.total)];
    assert!(duel.attack_payable(B, attacker, attack, &energy).unwrap());
    activate(&mut duel);
    assert!(!duel.attack_payable(B, attacker, attack, &energy).unwrap());
    energy.push(Element::Wild);
    assert!(duel.attack_payable(B, attacker, attack, &energy).unwrap());
    let mut duel = played("古老的贝壳化石");
    assert!(duel.can_play_stadium(B, stadium::Stadium::Beach).unwrap());
    activate(&mut duel);
    assert!(!duel.can_play_stadium(B, stadium::Stadium::Beach).unwrap());
    assert!(duel.can_play_stadium(A, stadium::Stadium::Beach).unwrap());
}
