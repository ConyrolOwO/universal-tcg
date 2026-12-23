use tcg_ir::vm::VmValue;
use tcg_pack::game_pack::PackBytes;

use super::*;
use crate::resources::RuneDomain;

fn resolve_flash(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    caster: SeatId,
    other: SeatId,
    card: EntityRef,
    recipient: EntityRef,
    resumed: Window,
) {
    duel.resources
        .set(caster, duel.rules.runes.energy(), 2)
        .unwrap();
    duel.resources
        .set(caster, duel.rules.runes.power(RuneDomain::Mind), 1)
        .unwrap();
    let spell = duel
        .cast(SpellChoice {
            actor: caster,
            source: card,
            targets: &[vec![recipient]],
            chain_target: None,
        })
        .unwrap();
    assert_eq!(submit_pass(duel, caster), Window::SpellPriority(other));
    assert_eq!(submit_pass(duel, other), Window::ReadyToResolve(spell));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert_eq!(
        duel.advance_effect(32).unwrap(),
        ChainProgress::CleaningUp {
            id: spell,
            entered: None
        }
    );
    assert_eq!(duel.finish_chain_cleanup(spell).unwrap(), resumed);
    let base = duel.zones().owned(caster, SeatZone::Base).unwrap();
    assert_eq!(duel.world().locate(recipient.entity).unwrap().zone, base);
    assert!(duel.world().resolve_entity(recipient).is_some());
}

#[test]
#[ignore = "requires the real signed V136 Mask of Foresight at TCG_RIFTBOUND_V136_PACK"]
fn v136_mask_checks_friendly_company_as_each_combat_role_is_gained() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    let pack = read_pack(&aligned).unwrap();
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let might = pack_symbol(pack.body, "stat", "might").unwrap();
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let fizzle = FizzlePolicy::KeepIndependentEffects;

    for (actor, group, relocate) in [
        (a, false, false),
        (a, true, false),
        (b, false, false),
        (a, false, true),
        (a, true, true),
    ] {
        let mut duel = setup_duel(
            &pack,
            include_str!(
                "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
            ),
        );
        let zones = duel.zones();
        let site = zones.fields[0];
        let a_base = zones.owned(a, SeatZone::Base).unwrap();
        let b_base = zones.owned(b, SeatZone::Base).unwrap();
        let a_hand = zones.owned(a, SeatZone::Hand).unwrap();
        let a_runes = zones.owned(a, SeatZone::Runes).unwrap();
        let friendly_zone = if actor == a { a_base } else { site };
        let opposing_zone = if actor == a { site } else { b_base };
        let friendly = place(&mut duel, "riftbound:veteran-poro", a, friendly_zone);
        let companion = place(&mut duel, "riftbound:veteran-poro", a, a_base);
        let opposing = place(&mut duel, "riftbound:veteran-poro", b, opposing_zone);
        let mask = place(&mut duel, "riftbound:mask-of-foresight", a, a_hand);
        let flash = relocate.then(|| place(&mut duel, "riftbound:flash", a, a_hand));
        duel.fields[0].controller = Some(if actor == a { b } else { a });
        for _ in 0..2 {
            place(&mut duel, "riftbound:calm-rune", a, a_runes);
        }

        let played = duel
            .deploy(DeploymentChoice {
                actor: a,
                source: mask,
                destination: a_base,
                accelerate: false,
            })
            .unwrap();
        let ChainProgress::CleaningUp {
            id,
            entered: Some(entry),
        } = duel.begin_chain_resolution(fizzle).unwrap()
        else {
            panic!("Mask must enter its controller's Base as ordinary Gear");
        };
        assert_eq!(
            (id, entry.object.entity, entry.destination),
            (played, mask.entity, a_base)
        );
        assert_eq!(duel.finish_chain_cleanup(played).unwrap(), Window::Main(a));
        assert!(duel.pending_triggers().is_empty());

        if actor == b {
            duel.begin_ending(a).unwrap();
            assert_eq!(duel.finish_ending().unwrap(), b);
            duel.awaken(false).unwrap();
            duel.finish_beginning().unwrap();
            duel.channel(duel.turn.base_channel_limit(), 0).unwrap();
            duel.draw_for_turn().unwrap();
            duel.finish_draw().unwrap();
        }
        let friendly_might = duel.derived_stat(friendly, might).unwrap();
        let opposing_might = duel.derived_stat(opposing, might).unwrap();
        let movers = if actor == b {
            &[opposing][..]
        } else if group {
            &[friendly, companion][..]
        } else {
            &[friendly][..]
        };
        let mut movement = duel
            .prepare_move(
                MoveCommand {
                    actor,
                    destination: site,
                },
                routes,
            )
            .unwrap();
        let picks = movement
            .candidates()
            .iter()
            .enumerate()
            .filter(|(_, candidate)| movers.contains(&candidate.unit))
            .map(|(index, _)| u16::try_from(index).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(picks.len(), movers.len());
        let MoveCommit::Applied(moved) = duel.commit_move(&mut movement, &picks, routes).unwrap()
        else {
            panic!("ordinary movement must reach the occupied battlefield");
        };
        duel.capture_moved(moved).unwrap();
        assert!(duel.pending_triggers().is_empty());
        assert!(duel.open_move_showdown(moved, false).unwrap());
        assert_eq!(duel.world().locate(friendly.entity).unwrap().zone, site);
        assert_eq!(duel.world().locate(opposing.entity).unwrap().zone, site);
        assert_eq!(duel.derived_stat(friendly, might), Some(friendly_might));

        if group {
            assert!(duel.pending_triggers().is_empty());
            assert_eq!(duel.turn.priority().window(), Window::ShowdownFocus(actor));
            if let Some(flash) = flash {
                resolve_flash(&mut duel, a, b, flash, companion, Window::ShowdownFocus(b));
                assert_eq!(duel.world().locate(friendly.entity).unwrap().zone, site);
            }
        } else {
            let [trigger] = duel.pending_triggers() else {
                panic!("Mask must observe the lone friendly role before {actor:?}'s Focus");
            };
            assert_eq!(
                (trigger.donor, trigger.origin.source, trigger.origin.actor),
                (entry.object, entry.object, a)
            );
            assert_eq!(trigger.event, duel.event_kind("combat_role_alone").unwrap());
            assert_eq!(trigger.captures, [VmValue::Entity(friendly)]);
            duel.begin_trigger_placement().unwrap();
            let trigger = duel
                .place_trigger(
                    a,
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
                Window::SpellPriority(a)
            );
            if let Some(flash) = flash {
                resolve_flash(&mut duel, a, b, flash, friendly, Window::SpellPriority(a));
            }
            assert_eq!(submit_pass(&mut duel, a), Window::SpellPriority(b));
            assert_eq!(submit_pass(&mut duel, b), Window::ReadyToResolve(trigger));
            assert_eq!(
                duel.begin_chain_resolution(fizzle).unwrap(),
                ChainProgress::Effect(Progress::Running)
            );
            assert_eq!(
                duel.advance_effect(32).unwrap(),
                ChainProgress::CleaningUp {
                    id: trigger,
                    entered: None
                }
            );
            assert_eq!(
                duel.finish_chain_cleanup(trigger).unwrap(),
                Window::ShowdownFocus(actor)
            );
        }

        assert_eq!(
            duel.derived_stat(friendly, might),
            Some(friendly_might + i32::from(!group))
        );
        assert_eq!(duel.derived_stat(opposing, might), Some(opposing_might));
        assert!(duel.pending_triggers().is_empty());
    }
}
