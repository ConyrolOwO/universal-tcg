use tcg_pack::game_pack::PackBytes;

use crate::turn::EXHAUSTED;

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!("../../../../decks/reference/tournament/budapest-ornn.json");

fn archive() -> PackBytes {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

fn routes(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

fn route_for<'m>(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    movement: &'m mut PreparedMove,
    unit: EntityRef,
) -> &'m MoveReceipt {
    let index = movement
        .candidates()
        .iter()
        .position(|route| route.unit == unit)
        .unwrap();
    let MoveCommit::Applied(receipt) = duel.commit_move(movement, &[index as u16], routes).unwrap()
    else {
        panic!("the declared movement must commit")
    };
    duel.capture_moved(receipt).unwrap();
    receipt
}

fn resolve_untargeted(duel: &mut Duel<'_, Xoshiro256PlusPlus>, name: &str, source: EntityRef) {
    let [capture] = duel.pending_triggers() else {
        panic!("expected one receipt for {name}")
    };
    assert_eq!(capture.origin.source, source);
    assert_eq!(Some(capture.event), duel.event_kind(name));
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
    resolve_next_spell(duel, id);
}

fn resolve_next_spell(duel: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) {
    assert_eq!(submit_pass(duel, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(duel, B), Window::ReadyToResolve(id));
    assert_eq!(
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
    assert_eq!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    if duel.pending_triggers().is_empty() {
        duel.finish_chain_cleanup(id).unwrap();
    }
}

#[test]
#[ignore = "requires the signed V136 Akali, Silent candidate"]
fn v136_akali_observes_a_move_and_loses_protection_only_in_combat() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, DECK);
    let zones = duel.zones();
    let field = zones.fields[0];
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let akali = place(&mut duel, "riftbound:akali-silent", A, base);
    let enemy_spell = place(
        &mut duel,
        "riftbound:discipline",
        B,
        zones.owned(B, SeatZone::Hand).unwrap(),
    );
    let flash = place(
        &mut duel,
        "riftbound:flash",
        A,
        zones.owned(A, SeatZone::Hand).unwrap(),
    );
    place(&mut duel, "riftbound:veteran-poro", B, field);
    duel.fields[0].controller = Some(B);
    duel.sync_site_controllers();
    let might = pack_symbol(pack.body, "stat", "might").unwrap();
    assert_eq!(duel.derived_stat(akali, might), Some(4));
    assert!(!duel.view().allows_target(B, enemy_spell, akali));

    let mut movement = duel
        .prepare_move(
            MoveCommand {
                actor: A,
                destination: field,
            },
            routes,
        )
        .unwrap();
    let receipt = route_for(&mut duel, &mut movement, akali);
    assert!(!duel.view().allows_target(B, enemy_spell, akali));
    resolve_untargeted(&mut duel, "move", akali);
    assert_eq!(duel.derived_stat(akali, might), Some(6));
    assert!(duel.open_move_showdown(receipt, false).unwrap());
    assert!(duel.view().allows_target(B, enemy_spell, akali));

    duel.resources.set(A, duel.rules.runes.energy(), 2).unwrap();
    let flash = duel
        .cast(SpellChoice {
            actor: A,
            source: flash,
            targets: &[vec![akali]],
            chain_target: None,
        })
        .unwrap();
    resolve_next_spell(&mut duel, flash);
    assert_eq!(duel.world().locate(akali.entity).unwrap().zone, base);
    assert!(!duel.view().allows_target(B, enemy_spell, akali));
    assert_eq!(duel.derived_stat(akali, might), Some(6));
    assert!(duel.pending_triggers().is_empty());
}

#[test]
#[ignore = "requires the signed V136 Jhin, Murderous Artist candidate"]
fn v136_jhin_adds_energy_and_flexible_power_without_using_the_chain() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for instructed in [false, true] {
        let mut duel = setup_duel(&pack, DECK);
        let zones = duel.zones();
        let [enemy_field, source_field] = zones.fields;
        let jhin = place(
            &mut duel,
            "riftbound:jhin-murderous-artist",
            A,
            source_field,
        );
        duel.fields[1].controller = Some(A);
        let energy = duel.rules.runes.energy();
        let wild = duel.rules.runes.wild();
        assert_eq!(duel.resources.amount(A, energy), Some(0));
        if instructed {
            duel.resources.set(A, energy, 2).unwrap();
            let flash = place(
                &mut duel,
                "riftbound:flash",
                A,
                zones.owned(A, SeatZone::Hand).unwrap(),
            );
            let id = duel
                .cast(SpellChoice {
                    actor: A,
                    source: flash,
                    targets: &[vec![jhin]],
                    chain_target: None,
                })
                .unwrap();
            resolve_next_spell(&mut duel, id);
            assert_eq!(
                duel.world().locate(jhin.entity).unwrap().zone,
                zones.owned(A, SeatZone::Base).unwrap()
            );
            assert_eq!(
                duel.world().resolve_entity(jhin).unwrap().orientation,
                READY
            );
        } else {
            let mut movement = duel
                .prepare_move(
                    MoveCommand {
                        actor: A,
                        destination: enemy_field,
                    },
                    routes,
                )
                .unwrap();
            route_for(&mut duel, &mut movement, jhin);
            assert_eq!(duel.world().locate(jhin.entity).unwrap().zone, enemy_field);
            assert_eq!(
                duel.world().resolve_entity(jhin).unwrap().orientation,
                EXHAUSTED
            );
        }
        assert_eq!(duel.resources.amount(A, energy), Some(1));
        assert_eq!(duel.resources.amount(A, wild), Some(1));
        assert!(duel.turn.priority().chain().is_empty());
        assert!(duel.pending_triggers().is_empty());
    }
}

#[test]
#[ignore = "requires the signed V136 Irelia, Fervent candidate"]
fn v136_irelia_observes_finalized_targets_and_actual_ready_separately() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, DECK);
    let zones = duel.zones();
    let irelia = place(
        &mut duel,
        "riftbound:irelia-fervent",
        A,
        zones.owned(A, SeatZone::Base).unwrap(),
    );
    duel.entry
        .world
        .set_orientation(irelia.entity, EXHAUSTED)
        .unwrap();
    let might = pack_symbol(pack.body, "stat", "might").unwrap();
    let printed = duel.derived_stat(irelia, might).unwrap();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    for choose_and_ready in [true, false] {
        let upstage = place(&mut duel, "riftbound:upstage-comedy", A, hand);
        duel.resources.set(A, duel.rules.runes.energy(), 2).unwrap();
        let id = duel
            .cast(SpellChoice {
                actor: A,
                source: upstage,
                targets: &[vec![irelia]],
                chain_target: None,
            })
            .unwrap();
        resolve_untargeted(&mut duel, "target_declared", irelia);
        assert_eq!(
            duel.derived_stat(irelia, might),
            Some(printed + if choose_and_ready { 1 } else { 3 })
        );
        resolve_next_spell(&mut duel, id);
        if choose_and_ready {
            resolve_untargeted(&mut duel, "orientation_changed", irelia);
            assert_eq!(duel.derived_stat(irelia, might), Some(printed + 2));
        } else {
            assert!(duel.pending_triggers().is_empty());
        }
        assert_eq!(
            duel.world().resolve_entity(irelia).unwrap().orientation,
            READY
        );
    }

    let opposing = place(
        &mut duel,
        "riftbound:irelia-fervent",
        B,
        zones.owned(B, SeatZone::Base).unwrap(),
    );
    duel.entry
        .world
        .set_orientation(opposing.entity, EXHAUSTED)
        .unwrap();
    let printed = duel.derived_stat(opposing, might).unwrap();
    let upstage = place(&mut duel, "riftbound:upstage-comedy", A, hand);
    duel.resources.set(A, duel.rules.runes.energy(), 2).unwrap();
    let wild = duel.rules.runes.wild();
    duel.resources.set(A, wild, 1).unwrap();
    let id = duel
        .cast(SpellChoice {
            actor: A,
            source: upstage,
            targets: &[vec![opposing]],
            chain_target: None,
        })
        .unwrap();
    assert_eq!(duel.resources.amount(A, wild), Some(0));
    assert!(duel.pending_triggers().is_empty());
    resolve_next_spell(&mut duel, id);
    assert!(duel.pending_triggers().is_empty());
    assert_eq!(
        duel.world().resolve_entity(opposing).unwrap().orientation,
        READY
    );
    assert_eq!(duel.derived_stat(opposing, might), Some(printed));
}
