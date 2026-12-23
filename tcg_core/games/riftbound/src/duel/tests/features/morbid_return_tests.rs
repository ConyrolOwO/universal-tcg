use tcg_pack::game_pack::PackBytes;

use super::*;
use crate::spells::SpellTargetResponse;

#[derive(Clone, Copy, Eq, PartialEq)]
enum LeaveAndReturn {
    Never,
    BeforeDeclaration,
    BeforeResolution,
}

fn leave_and_return(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    original: EntityRef,
    banish: ZoneId,
    trash: ZoneId,
) -> EntityRef {
    let world = &mut duel.entry.world;
    for zone in [banish, trash] {
        let slot = world.members(zone).unwrap().len() as u16;
        world
            .move_entity(
                original.entity,
                Location { zone, slot },
                IncarnationChange::Advance,
            )
            .unwrap();
    }
    assert!(world.resolve_entity(original).is_none());
    world.bind_entity(original.entity).unwrap()
}

#[test]
#[ignore = "requires the real signed V136 Morbid Return at TCG_RIFTBOUND_V136_PACK"]
fn v136_morbid_return_keeps_trash_order_and_locks_the_declared_incarnation() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    let pack = read_pack(&aligned).unwrap();
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    for departure in [
        LeaveAndReturn::Never,
        LeaveAndReturn::BeforeDeclaration,
        LeaveAndReturn::BeforeResolution,
    ] {
        let mut duel = setup_duel(
            &pack,
            include_str!(
                "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
            ),
        );
        let zones = duel.zones();
        let hand = zones.owned(a, SeatZone::Hand).unwrap();
        let trash = zones.owned(a, SeatZone::Trash).unwrap();
        let banish = zones.owned(a, SeatZone::Banish).unwrap();
        let enemy_trash = zones.owned(b, SeatZone::Trash).unwrap();
        let enemy_hand = zones.owned(b, SeatZone::Hand).unwrap();
        let spell = place(&mut duel, "riftbound:morbid-return", a, hand);
        let next = place(&mut duel, "riftbound:laurent-bladekeeper", a, trash);
        let target = place(&mut duel, "riftbound:navori-scout", a, trash);
        let gear = place(&mut duel, "riftbound:cloth-armor", a, trash);
        let next = leave_and_return(&mut duel, next, banish, trash);
        let opponent = place(&mut duel, "riftbound:veteran-poro", b, enemy_trash);
        let private = place(&mut duel, "riftbound:veteran-poro", b, enemy_hand);
        let energy = duel.rules.runes.energy();
        duel.resources.set(a, energy, 2).unwrap();
        let PrioritySubmission::SpellTarget(request) = choose_visible_spell(&mut duel, a, spell)
        else {
            panic!("Morbid Return must declare from the caster's actual Trash");
        };
        let own = duel.observe(a).unwrap();
        assert_eq!(
            own.choice_schema(),
            Some(ChoiceSchema::Set { min: 1, max: 1 })
        );
        let offers: Vec<_> = own
            .candidates()
            .unwrap()
            .iter()
            .map(|candidate| {
                duel.entry.observers[0]
                    .resolve_handle(duel.world(), candidate.subject.unwrap())
                    .unwrap()
            })
            .collect();
        assert_eq!(offers, [target, next]);
        assert!(duel.observe(b).unwrap().candidates().is_none());
        let answer = || SpellTargetResponse {
            request,
            options: &[0],
        };
        assert!(duel.submit_spell_target(b, answer()).is_err());

        if departure == LeaveAndReturn::BeforeDeclaration {
            let returned = leave_and_return(&mut duel, target, banish, trash);
            assert!(duel.submit_spell_target(a, answer()).is_err());
            assert!(duel.world().resolve_entity(returned).is_some());
            assert_eq!(duel.resources.amount(a, energy), Some(2));
            assert_eq!(duel.world().locate(spell.entity).unwrap().zone, hand);
            assert!(duel.turn.priority().chain().is_empty());
            continue;
        }

        let id = duel.submit_spell_target(a, answer()).unwrap();
        assert_eq!(duel.resources.amount(a, energy), Some(0));
        assert_eq!(submit_pass(&mut duel, a), Window::SpellPriority(b));
        assert_eq!(submit_pass(&mut duel, b), Window::ReadyToResolve(id));
        let returned = (departure == LeaveAndReturn::BeforeResolution)
            .then(|| leave_and_return(&mut duel, target, banish, trash));
        let fizzle = FizzlePolicy::KeepIndependentEffects;
        if duel.begin_chain_resolution(fizzle).unwrap() == ChainProgress::Effect(Progress::Running)
        {
            assert_eq!(
                duel.advance_effect(32).unwrap(),
                ChainProgress::CleaningUp { id, entered: None }
            );
        }
        assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(a));
        assert_eq!(duel.world().locate(spell.entity).unwrap().zone, trash);
        if let Some(returned) = returned {
            assert!(duel.world().resolve_entity(returned).is_some());
            assert_eq!(duel.world().locate(target.entity).unwrap().zone, trash);
        } else {
            assert_eq!(duel.world().locate(target.entity).unwrap().zone, hand);
        }
        assert!(duel.world().resolve_entity(target).is_none());
        for (card, zone) in [
            (gear, trash),
            (next, trash),
            (opponent, enemy_trash),
            (private, enemy_hand),
        ] {
            assert_eq!(duel.world().locate(card.entity).unwrap().zone, zone);
        }
    }
}
