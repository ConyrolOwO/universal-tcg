use super::batch4_burrow::A;
use super::batch5b_ezreal::put;
use super::batch6_units::{B, funded, might};
use super::*;
use crate::turn::EXHAUSTED;

#[test]
#[ignore = "requires the reviewed V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn rb_ours_012_legend_spends_xp_and_exhausts_after_a_valid_target() {
    use sha2::{Digest, Sha256};
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let historical = matches!(
        format!("{:x}", Sha256::digest(&bytes[..])).as_str(),
        "8f59d925655fdef79ba48efbac7a568d3abad360273e3655dff6ab53fd2636d3"
            | "e0c68a1d63a4d1262b54bf38b156037392967efa8746250c9f7412f74014744e"
            | "588ca7dbbe3fa487b72980bb571ee3b38947127dbc535befb314b9b9e7518950"
            | "51708094d8192304e0289fc9bb7061c9d1998acef25b606db4da7aef32a5198e"
            | "76e06590ce99230951bee7c9ce7011c25aa9090e5735299fd06565d27cbe0980"
    );
    for (cost, invalidate) in [(1, false), (2, false), (2, true)] {
        let mut game = funded(&pack);
        let xp = tcg_core::play::ResourceId(
            pack_symbol(game.pack, "resource", "experience").unwrap() as u8,
        );
        let source = put(&mut game, "voidreaver", A, SeatZone::Legend);
        let field = game.zones().fields[0];
        let unit = place(&mut game, "riftbound:daring-poro", A, field);
        let enemy = place(&mut game, "riftbound:daring-poro", B, field);
        game.entry
            .world
            .set_orientation(unit.entity, EXHAUSTED)
            .unwrap();
        game.entry
            .world
            .set_orientation(enemy.entity, EXHAUSTED)
            .unwrap();
        let before = might(&game, unit);
        let options = |game: &Duel<'_, Xoshiro256PlusPlus>| {
            game.discover_gear_activations(A)
                .unwrap()
                .into_iter()
                .filter(|a| a.source == source)
                .collect::<Vec<_>>()
        };
        game.resources.set(A, xp, 0).unwrap();
        assert!(options(&game).is_empty());
        game.resources.set(A, xp, cost).unwrap();
        let choices = options(&game);
        if historical {
            assert!(choices.is_empty());
            continue;
        }
        assert_eq!(choices.len(), cost as usize);
        let choice = choices[cost as usize - 1];
        let candidates = game.activation_targets(choice).unwrap().unwrap();
        assert!(candidates.contains(&unit));
        assert_eq!(candidates.contains(&enemy), cost == 1);
        let id = game.activate_gear_with_target(choice, Some(unit)).unwrap();
        assert_eq!(game.resources.amount(A, xp), Some(0));
        assert_eq!(
            game.world().resolve_entity(source).unwrap().orientation,
            EXHAUSTED
        );
        if invalidate {
            game.entry
                .world
                .set_orientation(unit.entity, READY)
                .unwrap();
        }
        assert_eq!(submit_pass(&mut game, A), Window::SpellPriority(B));
        assert_eq!(submit_pass(&mut game, B), Window::ReadyToResolve(id));
        let mut progress = game
            .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        if !invalidate {
            assert_eq!(progress, ChainProgress::Effect(Progress::Running));
            progress = game.advance_effect(96).unwrap();
        }
        assert_eq!(progress, ChainProgress::CleaningUp { id, entered: None });
        assert_eq!(might(&game, unit), before + i32::from(cost == 1));
        let location = if cost == 2 && !invalidate {
            game.zones().owned(A, SeatZone::Base).unwrap()
        } else {
            field
        };
        assert_eq!(game.entity_zone(unit), Some(location));
        assert_eq!(
            game.world().resolve_entity(unit).unwrap().orientation,
            if invalidate { READY } else { EXHAUSTED }
        );
    }
}
