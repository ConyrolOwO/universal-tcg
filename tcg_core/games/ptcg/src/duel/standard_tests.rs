//! Coverage probes distinguish an executable attack path from official rulings.
use super::*;
use crate::{
    DeckError, RandomAction, Setup, SetupAnswer, SetupChoiceKind, SetupProgress, combat::*,
};
use std::{num::NonZeroU16, sync::OnceLock};
use tcg_pack::{PackBytes, read_pack};

#[derive(Clone)]
struct Fixed {
    heads: bool,
}
impl SetupRandom for Fixed {
    fn choose(&mut self, action: RandomAction, upper: NonZeroU16) -> Result<u16, RngError> {
        if self.heads && action == RandomAction::CoinFlip {
            self.heads = false;
            return Ok(0);
        }
        Ok(upper.get() - 1)
    }
}
type Match = Duel<'static, Fixed>;

fn snapshot() -> PackView<'static> {
    static DATA: OnceLock<PackBytes> = OnceLock::new();
    read_pack(DATA.get_or_init(|| {
        let bytes = std::fs::read(std::env::var_os("TCG_PTCG_STANDARD_PACK").unwrap()).unwrap();
        let mut aligned = PackBytes::with_capacity(bytes.len());
        aligned.extend_from_slice(&bytes);
        aligned
    }))
    .unwrap()
}

fn fixture(pool: &ReproductionPool<'static>, view: &PackView<'static>) -> Match {
    let by_name = |name| {
        pool.definitions()
            .find(|&id| pool.name(id) == Some(name))
            .unwrap()
    };
    let mut deck = [by_name("基本水能量"); 60];
    deck[0] = pool.definition("ptcg:cn-csv7c-063").unwrap();
    deck[1] = pool.definition("ptcg:cn-csv4c-020").unwrap();
    deck[2] = by_name("妮莫");
    deck[3] = by_name("伤药");
    deck[15] = deck[1];
    deck[16] = by_name("伤药");
    deck[17] = deck[2];
    let mut setup =
        Setup::new(pool.clone(), [&deck, &deck], Some(A), Fixed { heads: true }).unwrap();
    while let SetupProgress::AwaitingChoice { seat, id, kind } = setup.advance().unwrap() {
        let subject = setup.observe(seat).unwrap().choice.unwrap().options[0]
            .subject
            .unwrap();
        let answer = match kind {
            SetupChoiceKind::Active => SetupAnswer::Active(subject),
            SetupChoiceKind::Bench => SetupAnswer::Bench(vec![subject]),
            _ => unreachable!(),
        };
        setup.submit(seat, id, answer).unwrap()
    }
    let mut duel = Duel::from_first_main(setup.into_first_main().unwrap(), view).unwrap();
    duel.transact(|game| {
        game.turn.number = 3;
        for owner in SEATS {
            let host = game.active(owner)?;
            for i in 0..2 {
                let card = *game.members(owner, ZoneKind::Hand).last().unwrap();
                game.move_cards(owner, ZoneKind::Hand, ZoneKind::Attached, &[card])?;
                game.energy[entity_index(card)] = EnergyEdge::new(host, i);
            }
            game.damage[entity_index(host)] = 10;
        }
        Ok(())
    })
    .unwrap();
    duel
}

fn resolve(game: &mut Match) {
    resolve_branch(game, true);
}

fn resolve_branch(game: &mut Match, maximum: bool) {
    for _ in 0..130 {
        let DuelProgress::AwaitingChoice { seat, id, window } = game.advance().unwrap() else {
            return;
        };
        if window == DuelWindow::Main {
            return;
        }
        let choice = game.observe(seat).unwrap().choice.unwrap();
        assert!(game.observe(opponent(seat)).unwrap().choice.is_none());
        let answer = match choice.schema {
            ChoiceSchema::Option => DuelAnswer::Option(if maximum {
                0
            } else {
                choice.options.len() as u16 - 1
            }),
            ChoiceSchema::Set { min, max } => {
                let count = if maximum {
                    max.min(choice.options.len() as u16)
                } else {
                    min
                };
                assert!(count >= min);
                DuelAnswer::Set((0..count).collect())
            }
            _ => unreachable!(),
        };
        game.submit(seat, id, answer).unwrap();
    }
    panic!("unresolved attack")
}

#[test]
fn special_conditions_preserve_poison_and_burn_only() {
    let mut c = Condition::default();
    c.inflict(BURN | POISON | SLEEP);
    assert!(!c.can_retreat(2));
    c.inflict(PARALYSIS);
    assert!(!c.can_attack(2, 0));
    c.inflict(CONFUSION);
    assert_eq!(c.flags, BURN | POISON | CONFUSION);
    assert!(c.can_retreat(2) && c.can_attack(2, 0));
}

#[test]
#[ignore = "requires TCG_PTCG_STANDARD_PACK"]
fn standard_rejects_missing_scripts_and_aggregates_same_name_printings() {
    let view = snapshot();
    let pool = ReproductionPool::standard(&view).unwrap();
    assert!(ReproductionPool::from_pack(&view).is_err());
    let ids: Vec<_> = pool
        .definitions()
        .filter(|&id| pool.name(id) == Some("皮卡丘"))
        .take(2)
        .collect();
    let energy = pool
        .definitions()
        .find(|&id| pool.name(id) == Some("基本水能量"))
        .unwrap();
    let mut deck = [energy; 60];
    assert!(pool.validate_deck(&deck).is_err());
    deck[..4].fill(ids[0]);
    pool.validate_deck(&deck).unwrap();
    deck[4] = pool
        .definitions()
        .find(|&id| pool.name(id) == Some("富裕能量"))
        .unwrap();
    pool.validate_deck(&deck).unwrap();
    deck[5] = deck[4];
    assert!(
        pool.validate_deck(&deck).is_err(),
        "ACE SPEC is a shared once-per-deck limit"
    );
    deck[5] = energy;
    deck[4] = ids[1];
    assert!(pool.validate_deck(&deck).is_err());
    deck[4] = CardDefId(view.body.cards.len() as u32);
    assert!(matches!(
        pool.validate_deck(&deck),
        Err(DeckError::OutsidePool(_))
    ));
}

#[test]
#[ignore = "requires TCG_PTCG_STANDARD_PACK"]
fn checkup_resolves_both_knockouts_before_promotion() {
    let pool = ReproductionPool::standard(&snapshot()).unwrap();
    let mut game = fixture(&pool, &snapshot());
    for seat in SEATS {
        let active = game.active(seat).unwrap();
        game.damage[entity_index(active)] = game.pokemon(active).unwrap().hp - 10;
        game.combat.conditions[entity_index(active)].inflict(POISON);
    }
    game.turn.phase = Phase::Checkup;
    resolve(&mut game);
    assert_eq!(game.turn.actor, B);
    for seat in SEATS {
        assert_eq!(game.members(seat, ZoneKind::Prize).len(), 5);
        assert_eq!(game.members(seat, ZoneKind::Discard).len(), 3);
        assert_eq!(game.members(seat, ZoneKind::Active).len(), 1);
        assert!(game.members(seat, ZoneKind::Bench).is_empty());
        assert!(game.observe(seat).unwrap().status.is_empty());
    }
}

#[test]
#[ignore = "requires TCG_PTCG_STANDARD_PACK"]
fn all_standard_attacks_reach_new_decision_or_finish() {
    let view = snapshot();
    let pool = ReproductionPool::standard(&view).unwrap();
    let mut count = 0;
    let mut units = 0;
    for id in pool.definitions() {
        let rules = CardRules::from_archive(
            view.body,
            &view.body.cards[id.0 as usize],
            pool.name(id).unwrap(),
        )
        .unwrap();
        let CardRules::Pokemon(ref pokemon) = rules else {
            continue;
        };
        units += 1;
        for (i, attack) in pokemon.attacks.iter().enumerate() {
            // Isolate each archived attack from evolution and cost prerequisites.
            for maximum in [true, false] {
                let mut duel = fixture(&pool, &view);
                duel.random.heads = maximum;
                let active = duel.active(A).unwrap();
                duel.rules
                    .insert(duel.definition(active).unwrap(), rules.clone());
                duel.transact(|game| game.attack(A, active, i as u16))
                    .unwrap_or_else(|err| {
                        panic!("{} · {}: {err:?}", pool.name(id).unwrap(), attack.name)
                    });
                resolve_branch(&mut duel, maximum);
                for seat in SEATS {
                    let obs = duel.observe(seat).unwrap();
                    assert_eq!(
                        obs.board
                            .zones
                            .iter()
                            .map(|z| usize::from(z.total))
                            .sum::<usize>(),
                        120
                    );
                    for owner in SEATS {
                        for zone in [ZoneKind::Deck, ZoneKind::Prize] {
                            assert!(
                                obs.board
                                    .cards_in(duel.zones.get(owner, zone).unwrap())
                                    .unwrap()
                                    .is_empty()
                            );
                        }
                    }
                }
            }
            count += 1;
        }
    }
    assert_eq!((units, count), (2192, 3350));
    println!("resolved {count} attacks on {units} distinct Pokémon");
}

#[test]
#[ignore = "requires TCG_PTCG_STANDARD_PACK"]
fn special_energy_is_recomputed_and_never_pays_two_types_at_once() {
    use super::special::Special::*;
    use crate::printed::Element::*;
    let view = snapshot();
    let pool = ReproductionPool::standard(&view).unwrap();
    let mut game = fixture(&pool, &view);
    let source = game.active(A).unwrap();
    let mut attack = game.pokemon(source).unwrap().attacks[0];
    attack.total = 2;
    attack.cost = [0, 0, 0, 0, 1, 1, 0, 0];
    assert!(!attack.can_pay([Wild, Grass].into_iter()));
    assert!(attack.can_pay([Wild, Fire].into_iter()));
    let first = game.members(A, ZoneKind::Hand)[0];
    let def = game.definition(first).unwrap();
    game.rules.insert(def, CardRules::Special(Luminous));
    game.transact(|g| g.attach_energy(A, ZoneKind::Hand, first, source))
        .unwrap();
    assert_eq!(game.provided_energy(A, source, first).unwrap(), Wild);
    game.inflict_status(source, PARALYSIS | POISON).unwrap();
    let next = game.members(A, ZoneKind::Hand)[0];
    let def = game.definition(next).unwrap();
    game.rules.insert(def, CardRules::Special(Therapeutic));
    game.transact(|g| g.attach_energy(A, ZoneKind::Hand, next, source))
        .unwrap();
    assert_eq!(game.provided_energy(A, source, first).unwrap(), Colorless);
    game.inflict_status(source, CONFUSION | BURN).unwrap();
    assert_eq!(
        game.combat.conditions[entity_index(source)].flags,
        POISON | BURN
    );
    game.transact(|g| g.discard_energy(A, &[next])).unwrap();
    assert_eq!(game.provided_energy(A, source, first).unwrap(), Wild);
}

#[test]
#[ignore = "requires TCG_PTCG_STANDARD_PACK"]
fn stadium_changes_both_sides_and_returns_to_its_owner() {
    use super::stadium::Stadium::*;
    let view = snapshot();
    let pool = ReproductionPool::standard(&view).unwrap();
    let mut game = fixture(&pool, &view);
    let active = game.active(A).unwrap();
    let original = game.retreat_cost(A, active).unwrap();
    let first = game.members(A, ZoneKind::Hand)[0];
    let next = game.members(B, ZoneKind::Hand)[1];
    game.rules.insert(
        game.definition(first).unwrap(),
        CardRules::Stadium(Wasteland),
    );
    game.rules
        .insert(game.definition(next).unwrap(), CardRules::Stadium(Jungle));
    game.transact(|g| g.play_stadium(A, first)).unwrap();
    assert_eq!(game.retreat_cost(A, active).unwrap(), original + 1);
    assert!(game.transact(|g| g.play_stadium(A, next)).is_err());
    game.turn.actor = B;
    game.turn.stadium_played = false;
    game.transact(|g| g.play_stadium(B, next)).unwrap();
    assert_eq!(game.retreat_cost(A, active).unwrap(), original);
    assert!(game.members(A, ZoneKind::Discard).contains(&first));
    for seat in SEATS {
        assert_eq!(game.checkup_counters(seat, POISON).unwrap(), 30);
    }
}

#[test]
#[ignore = "requires TCG_PTCG_STANDARD_PACK"]
fn energy_from_private_deck_goes_to_chosen_bench_and_search_ends() {
    let view = snapshot();
    let pool = ReproductionPool::standard(&view).unwrap();
    let mut game = fixture(&pool, &view);
    let active = game.active(A).unwrap();
    let bench = game.members(A, ZoneKind::Bench)[0];
    let id = game.definition(active).unwrap();
    let CardRules::Pokemon(p) = game.rules.get_mut(&id).unwrap() else {
        panic!()
    };
    p.attacks[0].technique = Technique::parse("attach_deck_up_field", 1, 5).unwrap();
    game.transact(|g| g.attack(A, active, 0)).unwrap();
    let pick = |g: &mut Match, i| {
        let phase = g.advance().unwrap();
        let DuelProgress::AwaitingChoice { seat, id, window } = phase else {
            panic!()
        };
        assert_eq!(seat, A);
        assert_eq!(window, DuelWindow::AttackChoice);
        assert!(g.observe(B).unwrap().choice.is_none());
        g.submit(A, id, DuelAnswer::Set(vec![i])).unwrap();
    };
    pick(&mut game, 0);
    pick(&mut game, 1);
    assert_eq!(game.attached(A, bench).len(), 1);
    assert!(
        game.members(A, ZoneKind::Deck)
            .iter()
            .all(|&card| game.known[entity_index(card)] == SeatMask::EMPTY)
    );
}

#[test]
#[ignore = "requires TCG_PTCG_STANDARD_PACK"]
fn legacy_reduces_only_prizes_for_opposing_attack_damage() {
    let view = snapshot();
    let pool = ReproductionPool::standard(&view).unwrap();
    for by_attack in [true, false] {
        let mut game = fixture(&pool, &view);
        let source = game.active(A).unwrap();
        let target = game.active(B).unwrap();
        let first = game.members(B, ZoneKind::Hand)[0];
        game.rules.insert(
            game.definition(first).unwrap(),
            CardRules::Special(special::Special::Legacy),
        );
        game.transact(|g| g.attach_energy(B, ZoneKind::Hand, first, target))
            .unwrap();
        let def = game.definition(source).unwrap();
        let CardRules::Pokemon(p) = game.rules.get_mut(&def).unwrap() else {
            panic!()
        };
        p.attacks[0].technique = if by_attack {
            Technique::Hit
        } else {
            Technique::Place(40)
        };
        p.attacks[0].damage = if by_attack { 400 } else { 0 };
        game.transact(|g| g.attack(A, source, 0)).unwrap();
        resolve(&mut game);
        assert_eq!(
            game.members(A, ZoneKind::Prize).len(),
            if by_attack { 6 } else { 5 }
        );
        assert!(game.members(B, ZoneKind::Discard).contains(&first));
    }
}
