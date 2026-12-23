use tcg_pack::game_pack::PackBytes;

use crate::turn::EXHAUSTED;

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
);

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
#[ignore = "requires the signed V136 Portable Portal candidate"]
fn v136_portable_portal_grants_ganking_only_to_friendly_units_on_its_field() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, DECK);
    let [held, destination] = duel.zones().fields;
    let portal = place(&mut duel, "riftbound:portable-portal", A, held);
    let friendly = place(&mut duel, "riftbound:veteran-poro", A, held);
    let enemy = place(&mut duel, "riftbound:veteran-poro", B, held);
    let ganking = pack_symbol(pack.body, "keyword", "Ganking").unwrap();
    assert_eq!(duel.has_keyword(friendly, ganking), Some(true));
    assert_eq!(duel.has_keyword(enemy, ganking), Some(false));
    let command = MoveCommand {
        actor: A,
        destination,
    };
    assert!(
        duel.prepare_move(command, routes)
            .unwrap()
            .candidates()
            .iter()
            .any(|candidate| candidate.unit == friendly)
    );

    let trash = pack_symbol(pack.body, "zone", "trash").unwrap();
    duel.return_to_owners(A, &[portal], trash).unwrap();
    assert_eq!(duel.has_keyword(friendly, ganking), Some(false));
    assert!(duel.prepare_move(command, routes).is_err());
}

#[test]
#[ignore = "requires the signed V136 Windswept Hillock candidate"]
fn v136_windswept_hillock_grants_ganking_to_both_sides_on_its_site() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let initial = setup_duel(&pack, DECK);
    let chosen = initial.battlefield_sources().next().unwrap().definition;
    let original = pack.body.cards[chosen.0 as usize].card_id.to_native();
    let fixture = DECK.replace(
        pack.body.strings[original as usize].as_str(),
        "riftbound:windswept-hillock",
    );
    let mut duel = setup_duel(&pack, &fixture);
    let [hillock, other] = duel.zones().fields;
    let ganking = pack_symbol(pack.body, "keyword", "Ganking").unwrap();
    for seat in [A, B] {
        let unit = place(&mut duel, "riftbound:veteran-poro", seat, hillock);
        assert_eq!(duel.has_keyword(unit, ganking), Some(true));
    }
    let unrelated = place(&mut duel, "riftbound:veteran-poro", A, other);
    assert_eq!(duel.has_keyword(unrelated, ganking), Some(false));
}

#[test]
#[ignore = "requires the signed V136 Twilight Shroud candidate"]
fn v136_twilight_shroud_protects_only_its_target_until_turn_end() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, DECK);
    let zones = duel.zones();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let protected = place(&mut duel, "riftbound:veteran-poro", A, base);
    let other = place(&mut duel, "riftbound:veteran-poro", A, base);
    let shroud = place(
        &mut duel,
        "riftbound:twilight-shroud",
        A,
        zones.owned(A, SeatZone::Hand).unwrap(),
    );
    let friendly = place(
        &mut duel,
        "riftbound:discipline",
        A,
        zones.owned(A, SeatZone::Hand).unwrap(),
    );
    let enemy = place(
        &mut duel,
        "riftbound:gust",
        B,
        zones.owned(B, SeatZone::Hand).unwrap(),
    );
    let might = pack_symbol(pack.body, "stat", "might").unwrap();
    let before = duel.derived_stat(protected, might).unwrap();
    assert!(duel.allows_target(B, enemy, protected));

    duel.resources.set(A, duel.rules.runes.energy(), 1).unwrap();
    let id = duel
        .cast(SpellChoice {
            actor: A,
            source: shroud,
            targets: &[vec![protected]],
            chain_target: None,
        })
        .unwrap();
    resolve_next_spell(&mut duel, id);
    assert_eq!(duel.derived_stat(protected, might), Some(before + 1));
    assert!(!duel.allows_target(B, enemy, protected));
    assert!(duel.allows_target(B, enemy, other));
    assert!(duel.allows_target(A, friendly, protected));

    duel.begin_ending(A).unwrap();
    assert_eq!(duel.finish_ending().unwrap(), B);
    assert_eq!(duel.derived_stat(protected, might), Some(before));
    assert!(duel.allows_target(B, enemy, protected));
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
