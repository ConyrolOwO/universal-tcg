//! Wave 6 minimal host and card IR regressions (RB-OURS-022..025).
use super::batch4_burrow::{A, Session, next, zone};
use super::batch5b_ezreal::put;
use super::batch6_units::{B, act, choose, funded, settle};
use super::*;
use crate::{resources::RuneDomain, setup::READY, turn::EXHAUSTED};
use tcg_ir::activation_spec::read_activation_spec;
use tcg_ir::play_spec::TimingRef;
use tcg_pack::{ArchivedSlotKind, ArchivedSlotStatus, symbol_tag};

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn rb_ours_022_deadly_flourish_guards_departed_target_and_spawns_gold_on_kill() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    use super::archived_packs::*;
    if matches!(
        pack.header.content_sha256,
        TOURNAMENT
            | BATCH10
            | WAVE_ONE
            | WAVE_TWO
            | MERGED_952
            | WAVE_THREE
            | MERGED_993
            | MERGED_1055
            | MERGED_1106
    ) {
        return;
    }

    // Case 1 (CR 359.3.e.1–2): Target leaves play in the reaction window before resolution.
    // Must settle cleanly without VM "received 0" failure and without spawning Gold.
    let mut game = funded(&pack);
    let site = game.zones().fields[0];
    let spell = put(&mut game, "deadly-flourish", A, SeatZone::Hand);
    let gust = put(&mut game, "gust", B, SeatZone::Hand);
    let enemy = put(&mut game, "daring-poro", B, SeatZone::Base);
    crate::combat_apply::move_to(
        &mut game.entry.world,
        enemy,
        site,
        IncarnationChange::Preserve,
    )
    .unwrap();
    let base_a = zone(&game, SeatZone::Base);
    let before_base = game.zone_members(base_a).unwrap().len();

    let mut s = Session::new(game);
    act(&mut s, spell, PriorityActionKind::PlaySpell, None);
    let req = settle(&mut s);
    assert_eq!(req.actor, A);
    s.submit(A, req.request, &SessionInput::Set(vec![0]))
        .unwrap();
    // Seat A passes reaction focus; Seat B reacts with `gust` to bounce `enemy` to hand.
    choose(&mut s, |c| c.kind == 0x204);
    let gust_h = public_projection_tests::handle(s.duel(), B, gust);
    choose(&mut s, |c| c.kind == 0x206 && c.subject == Some(gust_h));
    let req = next(&mut s);
    assert_eq!(req.actor, B);
    s.submit(B, req.request, &SessionInput::Set(vec![0]))
        .unwrap();
    // Resolve `gust` and then `deadly-flourish` with 0 surviving targets.
    for _ in 0..8 {
        let req = next(&mut s);
        if s.duel().turn.priority().window() == Window::Main(A) {
            assert_eq!(req.actor, A);
            break;
        }
        choose(&mut s, |c| c.kind == 0x204);
    }
    let b_hand = s.duel().zones().owned(B, SeatZone::Hand).unwrap();
    assert_eq!(s.duel().world().locate(enemy.entity).unwrap().zone, b_hand);
    assert_eq!(s.duel().turn.priority().window(), Window::Main(A));
    assert_eq!(
        s.duel().zone_members(base_a).unwrap().len(),
        before_base,
        "departed target must not spawn Gold token"
    );

    // Case 2 (Positive): Target remains at battlefield and dies to 4 damage -> plays exhausted Gold token.
    let mut game = funded(&pack);
    let site = game.zones().fields[0];
    let spell = put(&mut game, "deadly-flourish", A, SeatZone::Hand);
    let enemy = put(&mut game, "daring-poro", B, SeatZone::Base);
    crate::combat_apply::move_to(
        &mut game.entry.world,
        enemy,
        site,
        IncarnationChange::Preserve,
    )
    .unwrap();
    let base_a = zone(&game, SeatZone::Base);
    let before_base = game.zone_members(base_a).unwrap();

    let mut s = Session::new(game);
    act(&mut s, spell, PriorityActionKind::PlaySpell, None);
    let req = settle(&mut s);
    s.submit(A, req.request, &SessionInput::Set(vec![0]))
        .unwrap();
    for _ in 0..4 {
        let _ = next(&mut s);
        if s.duel().turn.priority().window() == Window::Main(A) {
            break;
        }
        choose(&mut s, |c| c.kind == 0x204);
    }
    settle(&mut s);
    let b_trash = s.duel().zones().owned(B, SeatZone::Trash).unwrap();
    assert_eq!(s.duel().world().locate(enemy.entity).unwrap().zone, b_trash);
    let after_base = s.duel().zone_members(base_a).unwrap();
    assert_eq!(after_base.len(), before_base.len() + 1);
    let gold = *after_base
        .iter()
        .find(|id| !before_base.contains(id))
        .unwrap();
    assert_eq!(
        s.duel().world().entity(gold.entity).unwrap().orientation,
        EXHAUSTED
    );
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn rb_ours_023_riven_broken_blade_guards_departed_self_before_buff_read() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    use super::archived_packs::*;
    if matches!(
        pack.header.content_sha256,
        TOURNAMENT
            | BATCH10
            | WAVE_ONE
            | WAVE_TWO
            | MERGED_952
            | WAVE_THREE
            | MERGED_993
            | MERGED_1055
            | MERGED_1106
    ) {
        return;
    }
    let buff_counter = pack_symbol(pack.body, "counter", "buff").unwrap();

    // Case 1 (CR 389.1 / CR 705): Riven with a buff becomes exhausted, places rules-ready (or rules-stun)
    // onto the chain, and leaves play via `retreat` before trigger resolution -> settles cleanly without VM error.
    for pick_last_mode in [false, true] {
        let mut game = funded(&pack);
        let site = game.zones().fields[0];
        let riven = put(&mut game, "riven-broken-blade", A, SeatZone::Base);
        let retreat = put(&mut game, "retreat", A, SeatZone::Hand);
        game.entry
            .world
            .set_orientation(riven.entity, READY)
            .unwrap();
        game.facts.set_counter(riven, buff_counter, 1);
        let foe = put(&mut game, "daring-poro", B, SeatZone::Base);
        crate::combat_apply::move_to(
            &mut game.entry.world,
            foe,
            site,
            IncarnationChange::Preserve,
        )
        .unwrap();

        let mut s = Session::new(game);
        // Standard Move exhausts Riven and triggers her modal exhausted ability.
        choose(&mut s, |c| c.kind == 0x202 && c.aux == u16::from(site.0));
        let req = next(&mut s);
        s.submit(A, req.request, &SessionInput::Set(vec![0]))
            .unwrap();
        let req = next(&mut s);
        assert_eq!(req.phase, SessionPhase::TriggerOrder);
        let count = s.observe(A).unwrap().candidates().unwrap().len();
        assert!(count >= 2);
        let mode_idx = if pick_last_mode {
            (count - 1) as u16
        } else {
            1
        };
        s.submit(A, req.request, &SessionInput::Option(mode_idx))
            .unwrap();
        let next_req = next(&mut s);
        if matches!(
            next_req.phase,
            SessionPhase::Priority(PriorityPrompt::TriggerTarget(_))
        ) {
            choose(&mut s, |c| c.kind == 0x272);
        }
        // In reaction window, Seat A casts `retreat` targeting Riven to bounce her to hand before her trigger resolves.
        let retreat_h = public_projection_tests::handle(s.duel(), A, retreat);
        choose(&mut s, |c| c.kind == 0x206 && c.subject == Some(retreat_h));
        let req = next(&mut s);
        let riven_h = public_projection_tests::handle(s.duel(), A, riven);
        let pick = s
            .observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|c| c.subject == Some(riven_h))
            .unwrap() as u16;
        s.submit(A, req.request, &SessionInput::Set(vec![pick]))
            .unwrap();
        for _ in 0..8 {
            let _ = next(&mut s);
            if s.duel().turn.priority().chain().is_empty() {
                break;
            }
            choose(&mut s, |c| c.kind == 0x204);
        }
        let a_hand = s.duel().zones().owned(A, SeatZone::Hand).unwrap();
        assert_eq!(s.duel().world().locate(riven.entity).unwrap().zone, a_hand);
        assert!(
            s.duel().turn.priority().chain().is_empty(),
            "Riven trigger must settle cleanly when Riven departed before resolution"
        );
    }

    // Case 2 (Positive): Riven stays on board with buff -> rules-ready readies Riven.
    let mut game = funded(&pack);
    let site = game.zones().fields[0];
    let riven = put(&mut game, "riven-broken-blade", A, SeatZone::Base);
    game.entry
        .world
        .set_orientation(riven.entity, READY)
        .unwrap();
    game.facts.set_counter(riven, buff_counter, 1);

    let mut s = Session::new(game);
    choose(&mut s, |c| c.kind == 0x202 && c.aux == u16::from(site.0));
    let req = next(&mut s);
    s.submit(A, req.request, &SessionInput::Set(vec![0]))
        .unwrap();
    let req = next(&mut s);
    assert_eq!(req.phase, SessionPhase::TriggerOrder);
    let last_mode = (s.observe(A).unwrap().candidates().unwrap().len() - 1) as u16;
    s.submit(A, req.request, &SessionInput::Option(last_mode))
        .unwrap();
    for _ in 0..2 {
        choose(&mut s, |c| c.kind == 0x204);
    }
    let _ = next(&mut s);
    assert_eq!(
        s.duel().world().entity(riven.entity).unwrap().orientation,
        READY,
        "in-play buffed Riven must become ready when rules-ready resolves"
    );
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn rb_ours_024_standard_gear_and_legend_activations_execute_and_respect_prior_wave_six() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    use super::archived_packs::*;
    if matches!(
        pack.header.content_sha256,
        TOURNAMENT
            | BATCH10
            | WAVE_ONE
            | WAVE_TWO
            | MERGED_952
            | WAVE_THREE
            | MERGED_993
            | MERGED_1055
            | MERGED_1106
    ) {
        return;
    }

    // 1. Catalogue audit: every non-resource activated ability across all 1,106 cards is registered.
    let game = funded(&pack);
    let mut unregistered = Vec::new();
    for (idx, card) in pack.body.cards.iter().enumerate() {
        let def = CardDefId(idx as u32);
        let slug = pack.body.strings[card.card_id.to_native() as usize].as_str();
        let start = card.slots.start.to_native();
        for slot in start..start + card.slots.len.to_native() {
            let entry = &pack.body.bytecode.slots[slot as usize];
            if !matches!(entry.kind, ArchivedSlotKind::Effect)
                || !matches!(entry.status, ArchivedSlotStatus::Executable)
            {
                continue;
            }
            let Some(spec) = read_activation_spec(pack.body, def, slot).unwrap() else {
                continue;
            };
            if matches!(spec.timing, TimingRef::ImmediateNamed(t) if t.name == "resource_ability")
                || spec.body.is_empty()
                || spec.body.iter().all(|&op| {
                    spec.program().opcode(op).ok() == Some(tcg_pack::Opcode::EmitIntent)
                        && spec
                            .program()
                            .instruction_fields(op)
                            .ok()
                            .and_then(|f| {
                                f.iter()
                                    .find(|c| c.key.to_native() == symbol_tag("intent"))
                                    .map(|c| &c.value)
                            })
                            .is_some_and(|v| {
                                matches!(v, tcg_ir::ArchivedCellValue::Node(n)
                                    if spec.program().node(n.to_native()).is_ok_and(|nd| nd.tag.to_native() == symbol_tag("add_resource")))
                            })
                })
            {
                continue;
            }
            let slot_u16 = u16::try_from(slot).unwrap();
            let in_gear = game
                .rules
                .gear_activations
                .granted_slot(pack.body, slot, spec.id.index)
                == Some(slot_u16);
            let in_granted_eq = game.rules.granted_equipment.handles(slot_u16);
            if !in_gear && !in_granted_eq {
                unregistered.push(format!("{slug}:{slot}"));
            }
        }
    }
    assert!(
        unregistered.is_empty(),
        "all non-resource activated abilities across 1,106 cards must be registered, missing: {unregistered:?}"
    );

    // 2. bloodharbor-ripper: negative when 0 friendly battlefield units; positive bounces unit & plays Gold;
    //    and PriorWaveSix suppresses 0x208.
    let make_ripper_board = |at_battlefield: bool, prior_w6: bool| {
        let mut game = funded(&pack);
        if prior_w6 {
            Arc::get_mut(&mut game.rules)
                .unwrap()
                .enable_compat(crate::compat::ReplayCompatEra::PRIOR_WAVE_SIX);
        }
        let legend_zone = game.zones().owned(A, SeatZone::Legend).unwrap();
        for old in game.zone_members(legend_zone).unwrap() {
            game.entry.world.retire_entity(old).unwrap();
        }
        let ripper = put(&mut game, "bloodharbor-ripper", A, SeatZone::Base);
        crate::combat_apply::move_to(
            &mut game.entry.world,
            ripper,
            legend_zone,
            IncarnationChange::Preserve,
        )
        .unwrap();
        game.entry
            .world
            .set_orientation(ripper.entity, READY)
            .unwrap();
        let ally = put(&mut game, "daring-poro", A, SeatZone::Base);
        if at_battlefield {
            let site = game.zones().fields[0];
            crate::combat_apply::move_to(
                &mut game.entry.world,
                ally,
                site,
                IncarnationChange::Preserve,
            )
            .unwrap();
        }
        (game, ripper, ally)
    };

    // Negative: ally is in Base (not at a battlefield) -> 0x208 not offered.
    {
        let (game, ripper, _) = make_ripper_board(false, false);
        let mut s = Session::new(game);
        let _ = settle(&mut s);
        let ripper_h = public_projection_tests::handle(s.duel(), A, ripper);
        assert!(
            !s.observe(A)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .any(|c| c.kind == 0x208 && c.subject == Some(ripper_h)),
            "bloodharbor-ripper must not offer 0x208 without a friendly unit at a battlefield"
        );
    }

    // PriorWaveSix isolation: ally at battlefield, prior_wave_six_replay = true -> 0x208 suppressed.
    {
        let (legacy, ripper, _) = make_ripper_board(true, true);
        let mut s = Session::new(legacy);
        let _ = settle(&mut s);
        let ripper_h = public_projection_tests::handle(s.duel(), A, ripper);
        assert!(
            !s.observe(A)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .any(|c| c.kind == 0x208 && c.subject == Some(ripper_h)),
            "prior_wave_six_replay must preserve historical activation ballot"
        );
    }

    let (game, ripper, ally) = make_ripper_board(true, false);
    let base_a = zone(&game, SeatZone::Base);
    let hand_a = zone(&game, SeatZone::Hand);
    let before_base = game.zone_members(base_a).unwrap();
    let mut s = Session::new(game);
    let _ = settle(&mut s);
    let ripper_h = public_projection_tests::handle(s.duel(), A, ripper);
    choose(&mut s, |c| c.kind == 0x208 && c.subject == Some(ripper_h));
    let ally_h = public_projection_tests::handle(s.duel(), A, ally);
    choose(&mut s, |c| {
        c.kind == SELECT_EQUIPMENT_HOST && c.subject == Some(ally_h)
    });
    for _ in 0..4 {
        let _ = next(&mut s);
        if s.duel().turn.priority().window() == Window::Main(A) {
            break;
        }
        choose(&mut s, |c| c.kind == 0x204);
    }
    settle(&mut s);
    assert_eq!(s.duel().world().locate(ally.entity).unwrap().zone, hand_a);
    let after_base = s.duel().zone_members(base_a).unwrap();
    assert_eq!(after_base.len(), before_base.len() + 1);

    // 3. garbage-grabber: negative with 2 trash cards; positive with 3 trash cards recycles BEFORE reaction window!
    let mut game = funded(&pack);
    let grabber = put(&mut game, "garbage-grabber", A, SeatZone::Base);
    game.entry
        .world
        .set_orientation(grabber.entity, READY)
        .unwrap();
    let _t1 = put(&mut game, "daring-poro", A, SeatZone::Trash);
    let _t2 = put(&mut game, "daring-poro", A, SeatZone::Trash);
    let mut s = Session::new(game.clone());
    let _ = settle(&mut s);
    let gh = public_projection_tests::handle(s.duel(), A, grabber);
    assert!(
        !s.observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .any(|c| c.kind == 0x208 && c.subject == Some(gh)),
        "garbage-grabber requires at least 3 cards in trash"
    );
    drop(s);

    let _t3 = put(&mut game, "daring-poro", A, SeatZone::Trash);
    let _top_draw = put(&mut game, "first-mate", A, SeatZone::Deck);
    let trash_a = zone(&game, SeatZone::Trash);
    let hand_before = game
        .zone_members(zone(&game, SeatZone::Hand))
        .unwrap()
        .len();
    let mut s = Session::new(game);
    let _ = settle(&mut s);
    let gh = public_projection_tests::handle(s.duel(), A, grabber);
    choose(&mut s, |c| c.kind == 0x208 && c.subject == Some(gh));
    let req = next(&mut s);
    assert!(matches!(
        req.phase,
        SessionPhase::Priority(PriorityPrompt::EquipmentCost { .. })
    ));
    s.submit(A, req.request, &SessionInput::Set(vec![0, 1, 2]))
        .unwrap();
    let _ = next(&mut s);
    // CR 404.1.a / CR 405.1: Trash cards are ALREADY recycled into Main Deck before reaction window resolves!
    assert!(
        s.duel().zone_members(trash_a).unwrap().is_empty(),
        "garbage-grabber must recycle 3 trash cards during cost payment before reaction window"
    );
    assert!(!s.duel().turn.priority().chain().is_empty());
    for _ in 0..4 {
        let _ = next(&mut s);
        if s.duel().turn.priority().window() == Window::Main(A) {
            break;
        }
        choose(&mut s, |c| c.kind == 0x204);
    }
    settle(&mut s);
    assert_eq!(
        s.duel()
            .zone_members(zone(s.duel(), SeatZone::Hand))
            .unwrap()
            .len(),
        hand_before + 1
    );
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn rb_ours_025_explicit_deflect_accepts_domain_power_seal_and_isolates_history() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    use super::archived_packs::*;
    if matches!(
        pack.header.content_sha256,
        TOURNAMENT
            | BATCH10
            | WAVE_ONE
            | WAVE_TWO
            | MERGED_952
            | WAVE_THREE
            | MERGED_993
            | MERGED_1055
            | MERGED_1106
    ) {
        return;
    }

    for (seal_ready, prior_w6, expect_2d9) in [
        (true, false, true),
        (false, false, false),
        (true, true, false),
    ] {
        let mut game = funded(&pack);
        if prior_w6 {
            Arc::get_mut(&mut game.rules)
                .unwrap()
                .enable_compat(crate::compat::ReplayCompatEra::PRIOR_WAVE_SIX);
        }
        for d in RuneDomain::ALL {
            game.resources.set(A, game.rules.runes.power(d), 0).unwrap();
        }
        let wild = game.rules.runes.wild();
        game.resources.set(A, wild, 0).unwrap();
        let tracker = put(&mut game, "bilgewater-tracker", A, SeatZone::Hand);
        let seal = put(&mut game, "seal-of-rage", A, SeatZone::Base);
        game.entry
            .world
            .set_orientation(seal.entity, if seal_ready { READY } else { EXHAUSTED })
            .unwrap();
        let enemy = put(&mut game, "steel-paws", B, SeatZone::Base);

        let mut s = Session::new(game);
        s.enable_explicit_deflect().unwrap();
        let _ = settle(&mut s);
        let tracker_h = public_projection_tests::handle(s.duel(), A, tracker);
        let base_a = u16::from(zone(s.duel(), SeatZone::Base).0);
        choose(&mut s, |c| {
            c.kind == 0x200 && c.subject == Some(tracker_h) && c.aux == base_a
        });
        let req = next(&mut s);
        let enemy_h = public_projection_tests::handle(s.duel(), A, enemy);
        let idx = s
            .observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|c| c.subject == Some(enemy_h))
            .unwrap() as u16;
        s.submit(A, req.request, &SessionInput::Set(vec![idx]))
            .unwrap();
        let req = next(&mut s);
        let seal_h = public_projection_tests::handle(s.duel(), A, seal);
        let has_2d9 = s
            .observe(req.actor)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .any(|c| c.kind == 0x2d9 && c.subject == Some(seal_h));
        assert_eq!(
            has_2d9, expect_2d9,
            "seal_ready={seal_ready} prior_w6={prior_w6}"
        );
        if expect_2d9 {
            choose(&mut s, |c| c.kind == 0x2d9 && c.subject == Some(seal_h));
            let _ = next(&mut s);
            assert_eq!(
                s.duel().world().entity(seal.entity).unwrap().orientation,
                EXHAUSTED
            );
            assert!(!s.duel().turn.priority().chain().is_empty());
        }
    }
}
