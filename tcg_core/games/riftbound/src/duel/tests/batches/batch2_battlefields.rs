use super::batch2_archive as archive;

use super::*;
use crate::{predict::PredictActionKind, resources::RuneDomain};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/major/baltimore-10k-08-nasus.json"
);
type Session<'p> = RiftboundSession<'p, Xoshiro256PlusPlus>;

fn at_site<'p>(
    pack: &PackView<'p>,
    site: &str,
    controller: Option<SeatId>,
) -> Duel<'p, Xoshiro256PlusPlus> {
    let slot = setup_duel(pack, DECK).entry.battlefields[0].definition;
    let replaced = pack.body.cards[slot.0 as usize].card_id.to_native();
    let mut duel = setup_duel(
        pack,
        &DECK.replace(pack.body.strings[replaced as usize].as_str(), site),
    );
    duel.fields[0].controller = controller;
    duel.sync_site_controllers();
    if let Some(seat) = controller {
        let zone = duel.zones().fields[0];
        place(&mut duel, "riftbound:veteran-poro", seat, zone);
    }
    let energy = duel.rules.runes.energy();
    duel.resources.set(A, energy, 8).unwrap();
    for domain in RuneDomain::ALL {
        duel.resources
            .set(A, duel.rules.runes.power(domain), 8)
            .unwrap();
    }
    duel
}

fn next(session: &mut Session<'_>) -> SessionRequest {
    let SessionProgress::Choice(request) = session.advance().unwrap() else {
        panic!("expected a live session")
    };
    request
}

fn choose(session: &mut Session<'_>, request: SessionRequest, subject: Option<EntityRef>) {
    let view = session.observe(request.actor).unwrap();
    let index =
        view.candidates()
            .unwrap()
            .iter()
            .position(|choice| match subject {
                Some(object) => {
                    choice.subject.and_then(|handle| {
                        view.observer.resolve_handle(session.duel().world(), handle)
                    }) == Some(object)
                        && (!matches!(
                            request.phase,
                            SessionPhase::Priority(PriorityPrompt::Choice { .. })
                        ) || choice.kind == PriorityActionKind::PlaySpell as u16)
                }
                None => choice.kind == PriorityActionKind::Pass as u16,
            })
            .unwrap() as u16;
    let answer = match view.choice_schema().unwrap() {
        ChoiceSchema::Option => SessionInput::Option(index),
        ChoiceSchema::Set { .. } => SessionInput::Set(vec![index]),
        other => panic!("unexpected ballot {other:?}"),
    };
    session
        .submit(request.actor, request.request, &answer)
        .unwrap();
}

fn resolve(session: &mut Session<'_>) -> SessionRequest {
    for _ in 0..8 {
        let request = next(session);
        if !matches!(
            request.phase,
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
        ) || !matches!(
            session.duel().turn.priority().window(),
            Window::SpellPriority(_)
        ) {
            return request;
        }
        choose(session, request, None);
    }
    panic!("the chain must settle");
}

fn elect(session: &mut Session<'_>, pay: bool) {
    let request = next(session);
    assert!(matches!(
        request.phase,
        SessionPhase::Priority(PriorityPrompt::SpellRepeat { actor: A, .. })
    ));
    assert!(session.observe(B).unwrap().spell_repeat().is_none());
    let (_, choices) = session.observe(A).unwrap().spell_repeat().unwrap();
    let index = choices
        .iter()
        .position(|d| matches!(d, RepeatDecision::Pay { .. }) == pay)
        .unwrap() as u16;
    assert!(
        session
            .submit(B, request.request, &SessionInput::Option(index))
            .is_err()
    );
    session
        .submit(A, request.request, &SessionInput::Option(index))
        .unwrap();
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn forgotten_library_checks_controller_and_spent_energy_after_spell_resolution() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for (controller, discount, recycle) in [
        (None, 0, false),
        (Some(A), 1, false),
        (Some(B), 0, false),
        (Some(A), 0, true),
        (Some(A), 0, false),
    ] {
        let mut duel = at_site(&pack, "riftbound:forgotten-library", controller);
        let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
        let deck = duel.zones().owned(A, SeatZone::Deck).unwrap();
        let spell = place(&mut duel, "riftbound:consult-the-past", A, hand);
        let top_after_draw = duel.world().members(deck).unwrap()[2];
        duel.facts.grant_next_card_discount(A, discount, 0);
        let mut session = Session::new(duel);
        let play = next(&mut session);
        choose(&mut session, play, Some(spell));
        assert!(session.duel().pending_triggers().is_empty());
        let request = resolve(&mut session);
        let expected = controller == Some(A) && discount == 0;
        assert_eq!(
            matches!(
                request.phase,
                SessionPhase::Priority(PriorityPrompt::Predict { actor: A, .. })
            ),
            expected
        );
        assert_eq!(
            session.duel().world().members(deck).unwrap()[0],
            top_after_draw
        );
        if expected {
            assert!(
                session
                    .observe(B)
                    .unwrap()
                    .predict_events()
                    .next()
                    .is_none()
            );
            let view = session.observe(A).unwrap();
            let candidates = view.candidates().unwrap();
            assert_eq!(candidates[0].kind, PredictActionKind::Keep as u16);
            assert_eq!(candidates[1].kind, PredictActionKind::Recycle as u16);
            session
                .submit(
                    A,
                    request.request,
                    &SessionInput::Option(u16::from(recycle)),
                )
                .unwrap();
            let cards = session.duel().world().members(deck).unwrap();
            assert_eq!(
                cards[if recycle { cards.len() - 1 } else { 0 }],
                top_after_draw
            );
        }
    }
}

pub(super) fn held<'p>(pack: &PackView<'p>) -> Duel<'p, Xoshiro256PlusPlus> {
    let mut duel = at_site(pack, "riftbound:the-academy", Some(A));
    duel.begin_ending(A).unwrap();
    assert_eq!(duel.finish_ending().unwrap(), B);
    duel.awaken(false).unwrap();
    duel.finish_beginning().unwrap();
    duel.channel(duel.turn().base_channel_limit(), 0).unwrap();
    duel.draw_for_turn().unwrap();
    duel.finish_draw().unwrap();
    duel.begin_ending(B).unwrap();
    assert_eq!(duel.finish_ending().unwrap(), A);
    let mut session = Session::new(duel);
    let request = resolve(&mut session);
    assert_eq!(request.actor, A);
    let mut duel = session.duel().clone();
    assert_eq!(duel.facts.next_spell_repeats, [1, 0]);
    duel.invalidate_priority_ballot();
    duel.resources.set(A, duel.rules.runes.energy(), 8).unwrap();
    for domain in RuneDomain::ALL {
        duel.resources
            .set(A, duel.rules.runes.power(domain), 8)
            .unwrap();
    }
    duel
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn the_academy_charges_the_printed_box_once_even_after_a_discount_and_consumes_on_skip() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for pay in [true, false] {
        let mut duel = held(&pack);
        let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
        let spell = place(&mut duel, "riftbound:consult-the-past", A, hand);
        let followup = place(&mut duel, "riftbound:stupefy", A, hand);
        let before = duel.world().members(hand).unwrap().len();
        let energy = duel.rules.runes.energy();
        duel.facts.grant_next_card_discount(A, 1, 0);
        let mut session = Session::new(duel);
        let play = resolve(&mut session);
        choose(&mut session, play, Some(spell));
        elect(&mut session, pay);
        let next_play = resolve(&mut session);
        assert_eq!(
            session.duel().world().members(hand).unwrap().len(),
            before + if pay { 3 } else { 1 }
        );
        assert_eq!(
            session.duel().resources.amount(A, energy),
            Some(if pay { 1 } else { 5 })
        );
        choose(&mut session, next_play, Some(followup));
        assert!(matches!(
            next(&mut session).phase,
            SessionPhase::Priority(PriorityPrompt::SpellTarget { .. })
        ));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn the_academy_requotes_a_spell_staged_by_fizz_with_its_original_permission() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for (available, pay) in [(8, false), (8, true), (3, false)] {
        let mut duel = held(&pack);
        let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
        let base = duel.zones().owned(A, SeatZone::Base).unwrap();
        let trash = duel.zones().owned(A, SeatZone::Trash).unwrap();
        let deck = duel.zones().owned(A, SeatZone::Deck).unwrap();
        let energy = duel.rules.runes.energy();
        duel.resources.set(A, energy, available).unwrap();
        let runes = duel.zones().owned(A, SeatZone::Runes).unwrap();
        for rune in duel.world().members(runes).unwrap().to_vec() {
            duel.entry
                .world
                .set_orientation(rune, crate::turn::EXHAUSTED)
                .unwrap();
        }
        let source = place(&mut duel, "riftbound:fizz-trickster", A, hand);
        let spell = place(&mut duel, "riftbound:stupefy", A, trash);
        let target = place(&mut duel, "riftbound:veteran-poro", A, base);
        duel.deploy(DeploymentChoice {
            actor: A,
            source,
            destination: base,
            accelerate: false,
        })
        .unwrap();
        let before = duel.world().members(hand).unwrap().len();
        let mut session = Session::new(duel);
        let trigger = resolve(&mut session);
        assert!(matches!(
            trigger.phase,
            SessionPhase::Priority(PriorityPrompt::TriggerTarget(_))
        ));
        session
            .submit(A, trigger.request, &SessionInput::Option(0))
            .unwrap();
        let offer = resolve(&mut session);
        assert!(matches!(
            offer.phase,
            SessionPhase::Priority(PriorityPrompt::InstructedSpellPlay { actor: A, .. })
        ));
        choose(&mut session, offer, Some(spell));
        let repeat = next(&mut session);
        assert!(matches!(
            repeat.phase,
            SessionPhase::Priority(PriorityPrompt::SpellRepeat { actor: A, .. })
        ));
        let (_, choices) = session.observe(A).unwrap().spell_repeat().unwrap();
        assert_eq!(choices.len(), if available == 3 { 1 } else { 2 });
        elect(&mut session, pay);
        for _ in 0..=usize::from(pay) {
            let request = next(&mut session);
            choose(&mut session, request, Some(target));
        }
        resolve(&mut session);
        let duel = session.duel();
        assert_eq!(
            duel.resources.amount(A, energy),
            Some(available - 3 - u32::from(pay))
        );
        assert_eq!(
            duel.world().members(hand).unwrap().len(),
            before + 1 + usize::from(pay)
        );
        assert_eq!(duel.world().locate(spell.entity).unwrap().zone, deck);
        assert_eq!(duel.facts.next_spell_repeats, [0, 0]);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn the_academy_and_printed_repeat_choose_targets_and_pay_independently() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for (granted, printed) in [(true, true), (true, false), (false, true), (false, false)] {
        let mut duel = held(&pack);
        let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
        let base = duel.zones().owned(A, SeatZone::Base).unwrap();
        let spell = place(&mut duel, "riftbound:feral-strength", A, hand);
        let might = pack_symbol(pack.body, "stat", "might").unwrap();
        let targets = [0, 1, 2].map(|_| place(&mut duel, "riftbound:veteran-poro", A, base));
        let before = duel.derived_stat(targets[0], might).unwrap();
        let mut session = Session::new(duel);
        let play = resolve(&mut session);
        choose(&mut session, play, Some(spell));
        elect(&mut session, granted);
        elect(&mut session, printed);
        let total = 1 + usize::from(granted) + usize::from(printed);
        for target in targets.iter().take(total) {
            let request = next(&mut session);
            assert!(session.duel().turn.priority().chain().is_empty());
            choose(&mut session, request, Some(*target));
        }
        let duel = session.duel();
        assert_eq!(duel.turn.priority().chain().len(), 1);
        assert_eq!(
            duel.resources.amount(A, duel.rules.runes.energy()),
            Some(8 - total as u32 * 2)
        );
        resolve(&mut session);
        for (index, target) in targets.iter().enumerate() {
            assert_eq!(
                session.duel().derived_stat(*target, might),
                Some(before + if index < total { 2 } else { 0 })
            );
        }
    }
}

fn choose_aux(session: &mut Session<'_>, aux: u16) {
    let request = next(session);
    let view = session.observe(A).unwrap();
    let index = view
        .candidates()
        .unwrap()
        .iter()
        .position(|choice| choice.aux == aux)
        .unwrap() as u16;
    session
        .submit(A, request.request, &SessionInput::Option(index))
        .unwrap();
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn the_academy_enforces_each_executions_stat_budget_independently() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = held(&pack);
    let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
    let base = duel.zones().owned(B, SeatZone::Base).unwrap();
    let destination = duel.zones().owned(B, SeatZone::Hand).unwrap();
    let spell = place(&mut duel, "riftbound:decree-of-discord", A, hand);
    let units = [0, 1].map(|_| place(&mut duel, "riftbound:loyal-poro", B, base));
    let mut session = Session::new(duel);
    let play = next(&mut session);
    choose(&mut session, play, Some(spell));
    elect(&mut session, true);
    for unit in units {
        let request = next(&mut session);
        let view = session.observe(A).unwrap();
        assert_eq!(view.spell_target_budget().unwrap().max_total_stat, 5);
        assert_eq!(
            view.candidates()
                .unwrap()
                .iter()
                .map(|action| action.aux)
                .collect::<Vec<_>>(),
            [3, 3]
        );
        assert_eq!(
            session.set_prefix_legality(request, &[0], 2),
            (vec![false, false], true)
        );
        assert!(
            session
                .submit(A, request.request, &SessionInput::Set(vec![0, 1]))
                .is_err()
        );
        choose(&mut session, request, Some(unit));
    }
    resolve(&mut session);
    for unit in units {
        assert_eq!(
            session.duel().world().locate(unit.entity).unwrap().zone,
            destination
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn the_academy_keeps_pairs_at_one_site_per_execution() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = held(&pack);
    let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
    let spell = place(&mut duel, "riftbound:switcheroo", A, hand);
    let fields = duel.zones().fields;
    let units = [fields[0], fields[1]].map(|zone| {
        [
            place(&mut duel, "riftbound:veteran-poro", A, zone),
            place(&mut duel, "riftbound:loyal-poro", A, zone),
        ]
    });
    let might = pack_symbol(pack.body, "stat", "might").unwrap();
    let before = units[0].map(|unit| duel.derived_stat(unit, might).unwrap());
    assert_ne!(before[0], before[1]);
    let mut session = Session::new(duel);
    let play = next(&mut session);
    choose(&mut session, play, Some(spell));
    elect(&mut session, true);
    for pair in units {
        let request = next(&mut session);
        let view = session.observe(A).unwrap();
        let options = view.candidates().unwrap();
        let index = |target| {
            options
                .iter()
                .position(|action| {
                    action
                        .subject
                        .and_then(|handle| session.duel().visible_choice_entity(A, handle))
                        == Some(target)
                })
                .unwrap() as u16
        };
        let mut illegal = [index(units[0][0]), index(units[1][0])];
        illegal.sort_unstable();
        let mut legal = pair.map(index);
        legal.sort_unstable();
        assert!(
            session
                .submit(A, request.request, &SessionInput::Set(illegal.to_vec()))
                .is_err()
        );
        session
            .submit(A, request.request, &SessionInput::Set(legal.to_vec()))
            .unwrap();
    }
    resolve(&mut session);
    for pair in units {
        assert_eq!(
            pair.map(|unit| session.duel().derived_stat(unit, might).unwrap()),
            [before[1], before[0]]
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn the_academy_repeats_independent_destination_and_field_first_choices() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for field_first in [true, false] {
        let mut duel = held(&pack);
        let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
        let base = duel.zones().owned(B, SeatZone::Base).unwrap();
        let spell = place(
            &mut duel,
            if field_first {
                "riftbound:crescent-strike"
            } else {
                "riftbound:charm"
            },
            A,
            hand,
        );
        let fields = [duel.zones().fields[0], duel.zones().fields[1]];
        let targets = fields.map(|zone| {
            place(
                &mut duel,
                "riftbound:veteran-poro",
                B,
                if field_first { zone } else { base },
            )
        });
        let mut session = Session::new(duel);
        let play = next(&mut session);
        choose(&mut session, play, Some(spell));
        elect(&mut session, true);
        for (site, target) in fields.into_iter().zip(targets) {
            if field_first {
                choose_aux(&mut session, u16::from(site.0));
            }
            let request = next(&mut session);
            choose(&mut session, request, Some(target));
            if !field_first {
                choose_aux(&mut session, u16::from(site.0));
            }
        }
        resolve(&mut session);
        for (site, target) in fields.into_iter().zip(targets) {
            let expected = if field_first {
                session.duel().zones().owned(B, SeatZone::Trash).unwrap()
            } else {
                site
            };
            assert_eq!(
                session.duel().world().locate(target.entity).unwrap().zone,
                expected
            );
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn the_academy_allows_the_same_mode_for_two_independently_selected_units() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = held(&pack);
    let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
    let base = duel.zones().owned(A, SeatZone::Base).unwrap();
    let spell = place(&mut duel, "riftbound:mesmerize", A, hand);
    let targets = [0, 1].map(|_| place(&mut duel, "riftbound:veteran-poro", A, base));
    let mut session = Session::new(duel);
    let play = next(&mut session);
    choose(&mut session, play, Some(spell));
    elect(&mut session, true);
    for object in targets {
        choose_aux(&mut session, 0);
        let request = next(&mut session);
        choose(&mut session, request, Some(object));
    }
    resolve(&mut session);
    for object in targets {
        assert_eq!(
            session.duel().world().locate(object.entity).unwrap().zone,
            hand
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn the_academy_locks_independent_show_off_runes_before_payment() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = held(&pack);
    let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
    let base = duel.zones().owned(A, SeatZone::Base).unwrap();
    let spell = place(&mut duel, "riftbound:battle-preparations", A, hand);
    let donor = place(&mut duel, "riftbound:long-sword", A, hand);
    let units = [0, 1].map(|_| place(&mut duel, "riftbound:veteran-poro", A, base));
    let might = pack_symbol(pack.body, "stat", "might").unwrap();
    let before = duel.derived_stat(units[0], might).unwrap();
    let runes = [A, B].map(|owner| {
        let zone = duel.zones().owned(owner, SeatZone::Runes).unwrap();
        let rune = place(&mut duel, "riftbound:order-rune", owner, zone);
        duel.entry
            .world
            .set_orientation(rune.entity, crate::turn::EXHAUSTED)
            .unwrap();
        rune
    });
    let mut session = Session::new(duel);
    let play = next(&mut session);
    choose(&mut session, play, Some(spell));
    let show = next(&mut session);
    choose(&mut session, show, Some(donor));
    elect(&mut session, true);
    for unit in units {
        let request = next(&mut session);
        choose(&mut session, request, Some(unit));
    }
    for rune in runes {
        let request = next(&mut session);
        assert!(matches!(
            request.phase,
            SessionPhase::Priority(PriorityPrompt::ShowOff {
                step: ShowOffStep::Secondary,
                ..
            })
        ));
        assert!(session.duel().turn.priority().chain().is_empty());
        assert!(session.observe(B).unwrap().show_off_request().is_none());
        choose(&mut session, request, Some(rune));
    }
    assert_eq!(session.duel().turn.priority().chain().len(), 1);
    resolve(&mut session);
    for (unit, rune) in units.into_iter().zip(runes) {
        assert_eq!(session.duel().derived_stat(unit, might), Some(before + 2));
        assert_eq!(
            session
                .duel()
                .world()
                .resolve_entity(rune)
                .unwrap()
                .orientation,
            READY
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn the_academy_heisho_waives_the_entire_spell_in_either_target_order() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for reverse in [false, true] {
        let mut duel = at_site(&pack, "riftbound:heisho-shell-of-the-world", Some(A));
        let fields = [duel.zones().fields[0], duel.zones().fields[1]];
        let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
        let spell = place(&mut duel, "riftbound:crescent-strike", A, hand);
        let targets = fields.map(|zone| place(&mut duel, "riftbound:pouty-poro", B, zone));
        // Isolate the repeat payment from all other available Power sources.
        let runes = duel.zones().owned(A, SeatZone::Runes).unwrap();
        let deck = duel.zones().owned(A, SeatZone::RuneDeck).unwrap();
        for id in duel.world().members(runes).unwrap().to_vec() {
            let slot = duel.world().members(deck).unwrap().len() as u16;
            duel.entry
                .world
                .move_entity(
                    id,
                    Location { zone: deck, slot },
                    IncarnationChange::Advance,
                )
                .unwrap();
        }
        for domain in RuneDomain::ALL {
            duel.resources
                .set(A, duel.rules.runes.power(domain), 0)
                .unwrap();
        }
        let wild = duel.rules.runes.wild();
        duel.resources.set(A, wild, 2).unwrap();
        duel.facts.next_spell_repeats = [1, 0];
        let mut session = Session::new(duel);
        let play = next(&mut session);
        choose(&mut session, play, Some(spell));
        elect(&mut session, true);
        for i in if reverse { [1, 0] } else { [0, 1] } {
            choose_aux(&mut session, u16::from(fields[i].0));
            let request = next(&mut session);
            choose(&mut session, request, Some(targets[i]));
        }
        assert_eq!(session.duel().resources.amount(A, wild), Some(0));
        let Item::Spell(item) = &session.duel().turn.priority().chain()[0].payload else {
            panic!("expected one spell");
        };
        assert_eq!(item.execution_count(), 2);
        assert_eq!(
            item.paid
                .receipt
                .component_count(crate::spells::ORDERED_DEFLECT_COMPONENT),
            0
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn the_academy_combines_rainbow_flow_power_with_printed_domain_repeat() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for has_fury in [false, true] {
        let mut duel = held(&pack);
        let zones = duel.zones();
        let trash = zones.owned(A, SeatZone::Trash).unwrap();
        let banish = zones.owned(A, SeatZone::Banish).unwrap();
        let base_a = zones.owned(A, SeatZone::Base).unwrap();
        let fields = [zones.fields[0], zones.fields[1]];
        // Remove runes so payment depends purely on exact floating pools.
        let runes = zones.owned(A, SeatZone::Runes).unwrap();
        let rune_deck = zones.owned(A, SeatZone::RuneDeck).unwrap();
        for id in duel.world().members(runes).unwrap().to_vec() {
            let slot = duel.world().members(rune_deck).unwrap().len() as u16;
            duel.entry
                .world
                .move_entity(
                    id,
                    Location {
                        zone: rune_deck,
                        slot,
                    },
                    IncarnationChange::Advance,
                )
                .unwrap();
        }
        let energy = duel.rules.runes.energy();
        let mind = duel.rules.runes.power(RuneDomain::Mind);
        let fury = duel.rules.runes.power(RuneDomain::Fury);
        duel.resources.set(A, energy, 4).unwrap();
        for domain in RuneDomain::ALL {
            duel.resources
                .set(A, duel.rules.runes.power(domain), 0)
                .unwrap();
        }
        duel.resources
            .set(A, mind, if has_fury { 1 } else { 2 })
            .unwrap();
        duel.resources.set(A, fury, u32::from(has_fury)).unwrap();
        let spell = place(&mut duel, "riftbound:shuriken-flip", A, trash);
        let enemy = place(&mut duel, "riftbound:tryndamere-barbarian", B, fields[1]);
        let mover = place(&mut duel, "riftbound:veteran-poro", A, base_a);
        let mut session = Session::new(duel);
        let play = next(&mut session);
        choose(&mut session, play, Some(spell));
        let repeat = next(&mut session);
        let (_, choices) = session.observe(A).unwrap().spell_repeat().unwrap();
        assert_eq!(choices.len(), if has_fury { 2 } else { 1 });
        let pick = choices
            .iter()
            .position(|choice| matches!(choice, RepeatDecision::Pay { .. }) == has_fury)
            .unwrap() as u16;
        session
            .submit(A, repeat.request, &SessionInput::Option(pick))
            .unwrap();
        let destinations = if has_fury {
            vec![fields[0], fields[1]]
        } else {
            vec![fields[0]]
        };
        for destination in destinations {
            let dmg_req = next(&mut session);
            choose(&mut session, dmg_req, Some(enemy));
            let mover_req = next(&mut session);
            choose(&mut session, mover_req, Some(mover));
            choose_aux(&mut session, u16::from(destination.0));
        }
        let Item::Spell(item) = &session.duel().turn.priority().chain()[0].payload else {
            panic!("expected shuriken-flip on chain");
        };
        assert_eq!(item.execution_count(), if has_fury { 2 } else { 1 });
        resolve(&mut session);
        let duel = session.duel();
        assert_eq!(
            duel.resources.amount(A, energy),
            Some(if has_fury { 0 } else { 1 })
        );
        assert_eq!(
            duel.resources.amount(A, mind),
            Some(if has_fury { 0 } else { 1 })
        );
        assert_eq!(duel.resources.amount(A, fury), Some(0));
        assert_eq!(
            duel.counter(enemy, duel.rules.combat.damage_counter()),
            Some(if has_fury { 4 } else { 2 })
        );
        assert_eq!(
            duel.world().locate(mover.entity).unwrap().zone,
            if has_fury { fields[1] } else { fields[0] }
        );
        assert_eq!(duel.world().locate(spell.entity).unwrap().zone, banish);
    }
}
