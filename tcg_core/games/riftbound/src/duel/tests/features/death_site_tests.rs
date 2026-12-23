use super::*;

fn read_cohort() -> tcg_pack::game_pack::PackBytes {
    let path = std::env::var_os("TCG_RIFTBOUND_DEATH_SITE_PACK").unwrap();
    let bytes = fs::read(path).unwrap();
    let mut aligned = tcg_pack::game_pack::PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

fn death_duel<'p>(pack: &PackView<'p>) -> Duel<'p, Xoshiro256PlusPlus> {
    setup_duel(
        pack,
        include_str!(
            "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
        ),
    )
}

fn destroy(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    actor: SeatId,
    source: EntityRef,
    cards: Vec<EntityRef>,
) {
    let result = tcg_ir::vm::VmHost::emit(
        duel,
        Origin {
            actor,
            source,
            chain_item: None,
        },
        VmIntent::Destroy { cards },
    )
    .unwrap();
    assert!(matches!(result, HostStep::Complete(_)));
}

fn resolve_trigger(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    actor: SeatId,
    targets: TargetBindings,
    accepted: bool,
) {
    use crate::triggers::Announcement;
    duel.begin_trigger_placement().unwrap();
    let id = duel
        .place_trigger(
            actor,
            0,
            Announcement {
                accepted,
                targets,
                payment: None,
            },
        )
        .unwrap();
    duel.finish_trigger_placement().unwrap();
    let Some(id) = id else {
        return;
    };
    let Window::SpellPriority(first) = duel.turn().priority().window() else {
        panic!("expected trigger priority");
    };
    duel.pass(first).unwrap();
    let other = SeatId::new(1 - first.index()).unwrap();
    assert_eq!(duel.pass(other).unwrap(), Window::ReadyToResolve(id));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    let progress = duel.advance_effect(64).unwrap();
    assert_eq!(progress, ChainProgress::CleaningUp { id, entered: None });
    let mut window = duel.finish_chain_cleanup(id).unwrap();
    while let Window::ReadyToResolve(token) = window {
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        window = duel.finish_chain_cleanup(token).unwrap();
    }
}

#[test]
#[ignore = "requires the exact 553-slot V136 candidate"]
fn actual_v136_living_death_watchers_use_before_exit_and_reserve_once() {
    let bytes = read_cohort();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = death_duel(&pack);
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let zones = duel.zones();
    let site = zones.fields[0];
    let base = zones.owned(a, SeatZone::Base).unwrap();
    let nasus = place(&mut duel, "riftbound:nasus-guardian-of-knowledge", a, site);
    let viktor = place(&mut duel, "riftbound:viktor-leader", a, base);
    let first = [
        place(&mut duel, "riftbound:veteran-poro", b, site),
        place(&mut duel, "riftbound:veteran-poro", b, site),
        place(&mut duel, "riftbound:veteran-poro", b, zones.fields[1]),
    ];
    let rune_deck = zones.owned(a, SeatZone::RuneDeck).unwrap();
    let top = duel.world().members(rune_deck).unwrap()[0];
    destroy(&mut duel, b, nasus, first.to_vec());
    assert_eq!(duel.pending_triggers().len(), 1);
    let captured = &duel.pending_triggers()[0];
    assert_eq!(captured.origin.source, nasus);
    assert!(captured.usage.is_none());
    resolve_trigger(&mut duel, a, TargetBindings::new(), true);
    assert_eq!(
        duel.world().locate(top).unwrap().zone,
        zones.owned(a, SeatZone::Runes).unwrap()
    );
    assert_eq!(
        duel.world().entity(top).unwrap().orientation,
        crate::turn::EXHAUSTED
    );
    let late = place(&mut duel, "riftbound:veteran-poro", b, site);
    destroy(&mut duel, a, nasus, vec![late]);
    assert!(duel.pending_triggers().is_empty());
    let hand = zones.owned(a, SeatZone::Hand).unwrap();
    for zone in [hand, site] {
        let slot = duel.world().members(zone).unwrap().len() as u16;
        duel.entry
            .world
            .move_entity(
                nasus.entity,
                Location { zone, slot },
                IncarnationChange::Advance,
            )
            .unwrap();
    }
    let reentered = duel.world().bind_entity(nasus.entity).unwrap();
    assert_ne!(nasus, reentered);
    let after_reentry = place(&mut duel, "riftbound:veteran-poro", b, site);
    destroy(&mut duel, a, reentered, vec![after_reentry]);
    assert_eq!(duel.pending_triggers().len(), 1);
    assert_eq!(duel.pending_triggers()[0].origin.source, reentered);
    resolve_trigger(&mut duel, a, TargetBindings::new(), true);

    let peer = place(&mut duel, "riftbound:veteran-poro", a, base);
    let recruit = place(&mut duel, "riftbound:recruit", a, base);
    let recruit_definition = duel.world().resolve_entity(recruit).unwrap().definition;
    let tagged = place(&mut duel, "riftbound:veteran-poro", a, base);
    duel.facts.set_trait(
        tagged,
        pack_symbol(pack.body, "trait", "Recruit").unwrap(),
        Some(true),
    );
    destroy(&mut duel, b, viktor, vec![peer, recruit, tagged]);
    assert_eq!(duel.pending_triggers().len(), 1);
    assert_eq!(duel.pending_triggers()[0].origin.source, viktor);
    resolve_trigger(&mut duel, a, TargetBindings::new(), true);
    let recruits: Vec<_> = duel
        .world()
        .members(base)
        .unwrap()
        .iter()
        .copied()
        .filter(|object| duel.world().entity(*object).unwrap().definition == recruit_definition)
        .collect();
    assert_eq!(recruits.len(), 1);
    assert_eq!(
        duel.world().entity(recruits[0]).unwrap().orientation,
        crate::turn::EXHAUSTED
    );
}

#[test]
#[ignore = "requires the exact 553-slot V136 candidate"]
fn actual_v136_own_deathknell_preserves_the_departed_source_site() {
    let bytes = read_cohort();
    let pack = read_pack(&bytes).unwrap();
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    for dies_at_field in [false, true] {
        let mut duel = death_duel(&pack);
        let zones = duel.zones();
        let base = zones.owned(a, SeatZone::Base).unwrap();
        let site = zones.fields[0];
        let kog = place(
            &mut duel,
            "riftbound:kog-maw-caustic",
            a,
            if dies_at_field { site } else { base },
        );
        let friend = place(&mut duel, "riftbound:veteran-poro", a, site);
        let foe = place(&mut duel, "riftbound:veteran-poro", b, site);
        let remote = place(&mut duel, "riftbound:veteran-poro", b, zones.fields[1]);
        destroy(&mut duel, b, foe, vec![kog]);
        assert_eq!(duel.pending_triggers().len(), 1);
        assert_eq!(
            duel.pending_triggers()[0].captures,
            [tcg_ir::vm::VmValue::Zone(if dies_at_field {
                site
            } else {
                base
            })]
        );
        resolve_trigger(&mut duel, a, TargetBindings::new(), true);
        for (seat, card) in [(a, friend), (b, foe)] {
            assert_eq!(
                duel.world().locate(card.entity).unwrap().zone,
                if dies_at_field {
                    zones.owned(seat, SeatZone::Trash).unwrap()
                } else {
                    site
                }
            );
        }
        assert_eq!(
            duel.world().locate(remote.entity).unwrap().zone,
            zones.fields[1]
        );
    }
    for accept in [false, true] {
        let mut duel = death_duel(&pack);
        let zones = duel.zones();
        let local = zones.owned(a, SeatZone::Base).unwrap();
        let spirit = place(&mut duel, "riftbound:mournful-spirit", a, local);
        let gear = place(&mut duel, "riftbound:long-sword", a, local);
        let remote = place(&mut duel, "riftbound:veteran-poro", b, zones.fields[0]);
        destroy(&mut duel, b, remote, vec![spirit]);
        let offers = duel
            .rules
            .triggers
            .target_offers(
                &duel.pending_triggers()[0],
                &duel.view(),
                &TargetBindings::new(),
            )
            .unwrap();
        assert!(offers[0].candidates.contains(&gear));
        assert!(!offers[0].candidates.contains(&remote));
        assert!(!offers[0].candidates.contains(&spirit));
        let targets = if accept {
            [(offers[0].bind, vec![gear])].into()
        } else {
            TargetBindings::new()
        };
        resolve_trigger(&mut duel, a, targets, accept);
        assert_eq!(
            duel.world().locate(gear.entity).unwrap().zone,
            if accept {
                zones.owned(a, SeatZone::Trash).unwrap()
            } else {
                local
            }
        );
    }
}
