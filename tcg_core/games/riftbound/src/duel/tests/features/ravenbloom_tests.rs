use tcg_pack::game_pack::PackBytes;

use super::*;
use crate::resources::RuneDomain;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();

fn resolve(duel: &mut Duel<'_, Xoshiro256PlusPlus>, actor: SeatId, id: ChainId) {
    let next = if actor == A { B } else { A };
    assert_eq!(submit_pass(duel, actor), Window::SpellPriority(next));
    assert_eq!(submit_pass(duel, next), Window::ReadyToResolve(id));
    assert_eq!(
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
    assert_eq!(
        duel.advance_effect(32).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
}

#[test]
#[ignore = "requires the real signed V136 Ravenbloom Student and Progress Day at TCG_RIFTBOUND_V136_PACK"]
fn v136_ravenbloom_observes_a_completed_spell_and_its_bonus_expires() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    let pack = read_pack(&aligned).unwrap();
    let might = pack_symbol(pack.body, "stat", "might").unwrap();

    for countered in [false, true] {
        let mut duel = setup_duel(
            &pack,
            include_str!(
                "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
            ),
        );
        let zones = duel.zones();
        let a_hand = zones.owned(A, SeatZone::Hand).unwrap();
        let a_base = zones.owned(A, SeatZone::Base).unwrap();
        let a_trash = zones.owned(A, SeatZone::Trash).unwrap();
        let b_base = zones.owned(B, SeatZone::Base).unwrap();
        let student = place(&mut duel, "riftbound:ravenbloom-student", A, a_base);
        let rival =
            (!countered).then(|| place(&mut duel, "riftbound:ravenbloom-student", B, b_base));
        let spell = place(&mut duel, "riftbound:progress-day", A, a_hand);
        let original = duel.derived_stat(student, might).unwrap();
        duel.resources.set(A, duel.rules.runes.energy(), 6).unwrap();
        duel.resources
            .set(A, duel.rules.runes.power(RuneDomain::Mind), 1)
            .unwrap();
        let PrioritySubmission::Spell(id) = choose_visible_spell(&mut duel, A, spell) else {
            panic!("Progress Day must enter the Chain first");
        };
        assert!(duel.pending_triggers().is_empty());
        assert_eq!(duel.completed_ordinals, [0, 0]);

        if countered {
            let b_hand = zones.owned(B, SeatZone::Hand).unwrap();
            let wall = place(&mut duel, "riftbound:wind-wall", B, b_hand);
            duel.resources
                .set(B, duel.rules.runes.energy(), 10)
                .unwrap();
            duel.resources
                .set(B, duel.rules.runes.power(RuneDomain::Calm), 8)
                .unwrap();
            assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
            let counter = duel
                .cast(SpellChoice {
                    actor: B,
                    source: wall,
                    targets: &[],
                    chain_target: Some(id),
                })
                .unwrap();
            resolve(&mut duel, B, counter);
            assert_eq!(duel.finish_chain_cleanup(counter).unwrap(), Window::Main(A));
            assert_eq!(duel.world().members(a_trash).unwrap(), &[spell.entity]);
            assert_eq!(duel.completed_ordinals, [0, 1]);
            assert!(duel.pending_triggers().is_empty());
            assert_eq!(duel.derived_stat(student, might), Some(original));
            continue;
        }

        resolve(&mut duel, A, id);
        assert_eq!(duel.world().members(a_trash).unwrap(), &[spell.entity]);
        assert_eq!(duel.derived_stat(student, might), Some(original));
        assert_eq!(duel.completed_ordinals, [1, 0]);
        let [capture] = duel.pending_triggers() else {
            panic!("only the caster's Ravenbloom observes the completed spell before Main resumes");
        };
        assert_eq!((capture.donor, capture.origin.actor), (student, A));
        duel.begin_trigger_placement().unwrap();
        let ability = duel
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
        resolve(&mut duel, A, ability);
        assert_eq!(duel.finish_chain_cleanup(ability).unwrap(), Window::Main(A));
        assert_eq!(duel.completed_ordinals, [1, 0]);
        assert_eq!(duel.derived_stat(student, might), Some(original + 1));
        assert_eq!(duel.derived_stat(rival.unwrap(), might), Some(original));
        duel.begin_ending(A).unwrap();
        assert_eq!(duel.finish_ending().unwrap(), B);
        assert_eq!(duel.derived_stat(student, might), Some(original));
    }
}
