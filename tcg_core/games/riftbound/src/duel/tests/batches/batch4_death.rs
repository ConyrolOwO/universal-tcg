//! Ready entry observes a committed death, including costs and opposing effects.
use super::*;
use crate::turn::EXHAUSTED;
use tcg_ir::vm::VmHost;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/major/budapest-lunar-05-mordekaiser.json"
);

fn play<'p>(mut duel: Duel<'p, Xoshiro256PlusPlus>, ready: bool) {
    let zones = duel.zones();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let unit = place(&mut duel, "riftbound:lingering-animus", A, hand);
    duel.resources.set(A, duel.rules.runes.energy(), 2).unwrap();
    let mut session = RiftboundSession::new(duel);
    for i in 0..6 {
        let SessionProgress::Choice(request) = session.advance().unwrap() else {
            panic!("expected a decision")
        };
        let game = session.duel();
        if game.world().locate(unit.entity).unwrap().zone == base {
            let entered = game.world().bind_entity(unit.entity).unwrap();
            assert_eq!(
                game.world().resolve_entity(entered).unwrap().orientation,
                if ready { READY } else { EXHAUSTED }
            );
            return;
        }
        let view = session.observe(request.actor).unwrap();
        let index = view
            .candidates()
            .unwrap()
            .iter()
            .position(|action| {
                if i == 0 {
                    action.kind == PriorityActionKind::PlayUnit as u16
                        && action.aux == u16::from(base.0)
                        && action
                            .subject
                            .and_then(|handle| game.visible_choice_entity(A, handle))
                            == Some(unit)
                } else {
                    action.kind == PriorityActionKind::Pass as u16
                }
            })
            .unwrap_or_else(|| panic!("missing action {request:?}"));
        session
            .submit(
                request.actor,
                request.request,
                &SessionInput::Option(index as u16),
            )
            .unwrap();
    }
    panic!("unit did not enter")
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn lingering_animus_counts_only_this_turns_friendly_unit_and_gear_deaths() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (owner, card) in [
        (A, "riftbound:veteran-poro"),
        (A, "riftbound:cloth-armor"),
        (B, "riftbound:veteran-poro"),
        (B, "riftbound:cloth-armor"),
    ] {
        let mut duel = setup_duel(&pack, DECK);
        let base = duel.zones().owned(owner, SeatZone::Base).unwrap();
        let victim = place(&mut duel, card, owner, base);
        let enemy = duel.zones().owned(B, SeatZone::Base).unwrap();
        let source = place(&mut duel, "riftbound:veteran-poro", B, enemy);
        duel.emit(
            Origin {
                source,
                actor: B,
                chain_item: None,
            },
            VmIntent::Destroy {
                cards: vec![victim],
            },
        )
        .unwrap();
        assert!(!duel.is_live(victim));
        play(duel.clone(), owner == A);
        duel.turn.history_mut().start_turn();
        play(duel, false);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn lingering_animus_ignores_returns_banishment_and_an_empty_turn() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, DECK);
    play(duel.clone(), false);
    for zone in ["hand", "banish"] {
        let field = duel.zones().fields[0];
        let unit = place(&mut duel, "riftbound:veteran-poro", A, field);
        let kind = pack_symbol(duel.pack, "zone", zone).unwrap();
        duel.return_to_owners(A, &[unit], kind).unwrap();
        assert!(!duel.is_live(unit));
        play(duel.clone(), false);
    }
}
