use tcg_ir::vm::{Duration, VmModifier};
use tcg_pack::game_pack::PackBytes;

use super::*;
use crate::{
    resources::RuneDomain,
    spells::{OrderedStrikeGroupResponse, OrderedStrikeResponse, SpellTargetResponse},
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
);

fn archive() -> PackBytes {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

fn fund(duel: &mut Duel<'_, Xoshiro256PlusPlus>, actor: SeatId) {
    duel.resources
        .set(actor, duel.rules.runes.energy(), 12)
        .unwrap();
    for domain in RuneDomain::ALL {
        duel.resources
            .set(actor, duel.rules.runes.power(domain), 8)
            .unwrap();
    }
}

fn strengthen(duel: &mut Duel<'_, Xoshiro256PlusPlus>, targets: &[EntityRef]) {
    let stat = pack_symbol(duel.pack, "stat", "might").unwrap();
    let layer = pack_symbol(duel.pack, "layer", "add_might").unwrap();
    duel.add_board_modifiers(
        targets,
        layer,
        VmModifier::AddStat { stat, amount: 20 },
        Duration::Static,
    )
    .unwrap();
}

fn spell(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    card: &str,
    actor: SeatId,
    targets: Vec<EntityRef>,
) -> ChainId {
    let hand = duel.zones().owned(actor, SeatZone::Hand).unwrap();
    let source = place(duel, card, actor, hand);
    let other = if actor == A { B } else { A };
    let id = duel
        .cast(SpellChoice {
            actor,
            source,
            targets: &[targets],
            chain_target: None,
        })
        .unwrap();
    assert_eq!(submit_pass(duel, actor), Window::SpellPriority(other));
    assert_eq!(submit_pass(duel, other), Window::ReadyToResolve(id));
    assert_eq!(
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
    assert_eq!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    id
}

#[test]
#[ignore = "requires the reviewed V136 damage batch at TCG_RIFTBOUND_V136_PACK"]
fn v136_void_gate_bonuses_each_hit_only_at_its_physical_battlefield() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let fixture = DECK.replace("riftbound:abandoned-hall", "riftbound:void-gate");
    let mut duel = setup_duel(&pack, &fixture);
    let gate = duel
        .battlefield_sources()
        .find(|source| {
            let card = &pack.body.cards[source.definition.0 as usize];
            pack.body.strings[card.card_id.to_native() as usize].as_str() == "riftbound:void-gate"
        })
        .expect("the signed seed must select Void Gate")
        .site;
    let near = place(&mut duel, "riftbound:veteran-poro", B, gate);
    let base = duel.zones().owned(B, SeatZone::Base).unwrap();
    let far = place(&mut duel, "riftbound:veteran-poro", B, base);
    strengthen(&mut duel, &[near, far]);
    let damage = pack_symbol(pack.body, "counter", "damage").unwrap();
    fund(&mut duel, A);
    let id = spell(&mut duel, "riftbound:singularity", A, vec![near, far]);
    assert_eq!(duel.counter(near, damage), Some(7));
    assert_eq!(duel.counter(far, damage), Some(6));
    assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(A));
}

#[test]
#[ignore = "requires the reviewed V136 damage batch at TCG_RIFTBOUND_V136_PACK"]
fn v136_ki_barrier_consumes_exactly_seven_damage_and_expires() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let field = duel.zones().fields[0];
    let target = place(&mut duel, "riftbound:veteran-poro", B, field);
    strengthen(&mut duel, &[target]);
    fund(&mut duel, A);
    let damage = pack_symbol(pack.body, "counter", "damage").unwrap();
    let guard = spell(&mut duel, "riftbound:ki-barrier", A, vec![target]);
    assert_eq!(duel.finish_chain_cleanup(guard).unwrap(), Window::Main(A));
    for expected in [0, 5] {
        fund(&mut duel, A);
        let id = spell(&mut duel, "riftbound:singularity", A, vec![target]);
        assert_eq!(duel.counter(target, damage), Some(expected));
        duel.finish_chain_cleanup(id).unwrap();
    }
    let guard = spell(&mut duel, "riftbound:ki-barrier", A, vec![target]);
    duel.finish_chain_cleanup(guard).unwrap();
    duel.begin_ending(A).unwrap();
    duel.finish_ending().unwrap();
    assert!(duel.damage_effects.shields.is_empty());
}

fn target_option(duel: &Duel<'_, Xoshiro256PlusPlus>, target: EntityRef) -> u16 {
    let view = duel.observe(A).unwrap();
    view.candidates()
        .unwrap()
        .iter()
        .position(|candidate| {
            candidate
                .subject
                .and_then(|handle| duel.entry.observers[0].resolve_handle(duel.world(), handle))
                == Some(target)
        })
        .unwrap()
        .try_into()
        .unwrap()
}

#[test]
#[ignore = "requires the reviewed V136 damage batch at TCG_RIFTBOUND_V136_PACK"]
fn v136_elder_dragon_declares_one_target_per_location_and_skips_moved_units() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
    let own = duel.zones().owned(A, SeatZone::Base).unwrap();
    let opposing = duel.zones().owned(B, SeatZone::Base).unwrap();
    let site = duel.zones().fields[0];
    let first = place(&mut duel, "riftbound:veteran-poro", B, opposing);
    let spare = place(&mut duel, "riftbound:veteran-poro", B, opposing);
    let moved = place(&mut duel, "riftbound:veteran-poro", B, site);
    let elder = place(&mut duel, "riftbound:elder-dragon", A, hand);
    strengthen(&mut duel, &[first, spare, moved]);
    fund(&mut duel, A);
    let deploy = duel
        .deploy(DeploymentChoice {
            actor: A,
            source: elder,
            destination: own,
            accelerate: false,
        })
        .unwrap();
    assert!(matches!(
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap(),
        ChainProgress::CleaningUp {
            entered: Some(_),
            ..
        }
    ));
    assert_eq!(duel.pending_triggers().len(), 1);
    duel.begin_trigger_placement().unwrap();
    let PriorityPrompt::TriggerTarget(prompt) = duel.open_trigger_targets(A, 0).unwrap().unwrap()
    else {
        panic!("the first populated enemy location must offer a choice");
    };
    let first_index = target_option(&duel, first);
    let spare_index = target_option(&duel, spare);
    assert!(duel.observe(B).unwrap().candidates().is_none());
    assert!(
        duel.submit_trigger_target_group(
            A,
            TriggerTargetGroupResponse {
                request: prompt.request,
                options: &[first_index, spare_index],
            }
        )
        .is_err()
    );
    let TriggerTargetSubmission::Choice(PriorityPrompt::TriggerTarget(next)) = duel
        .submit_trigger_target_group(
            A,
            TriggerTargetGroupResponse {
                request: prompt.request,
                options: &[first_index],
            },
        )
        .unwrap()
    else {
        panic!("a second enemy location must offer an independent choice");
    };
    let moved_index = target_option(&duel, moved);
    let TriggerTargetSubmission::Finished {
        chain: Some(id), ..
    } = duel
        .submit_trigger_target_group(
            A,
            TriggerTargetGroupResponse {
                request: next.request,
                options: &[moved_index],
            },
        )
        .unwrap()
    else {
        panic!("the declaration must place one trigger on the chain");
    };
    assert_ne!(id, deploy);
    let slot = duel.world().members(opposing).unwrap().len() as u16;
    duel.entry
        .world
        .move_entity(
            moved.entity,
            Location {
                zone: opposing,
                slot,
            },
            IncarnationChange::Preserve,
        )
        .unwrap();
    assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(&mut duel, B), Window::ReadyToResolve(id));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert_eq!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    duel.finish_chain_cleanup(id).unwrap();
    let trash = duel.zones().owned(B, SeatZone::Trash).unwrap();
    assert_eq!(duel.world().locate(first.entity).unwrap().zone, trash);
    assert_eq!(duel.entity_zone(spare), Some(opposing));
    assert_eq!(duel.entity_zone(moved), Some(opposing));
}

fn alpha_declaration(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    source: EntityRef,
    dealer: EntityRef,
    targets: &[EntityRef],
    max: u16,
) -> ChainId {
    let PrioritySubmission::OrderedStrike(first) = choose_visible_spell(duel, A, source) else {
        panic!("the damage dealer must be declared first");
    };
    let dealer = target_option(duel, dealer);
    let PrioritySubmission::OrderedStrike(group) = duel
        .submit_ordered_strike(
            A,
            OrderedStrikeResponse {
                request: first,
                option: dealer,
            },
        )
        .unwrap()
    else {
        panic!("the selected dealer must open the recipient group");
    };
    assert_eq!(
        duel.observe(A).unwrap().choice_schema(),
        Some(ChoiceSchema::Set { min: 1, max })
    );
    assert!(duel.observe(B).unwrap().candidates().is_none());
    let options = targets
        .iter()
        .map(|&unit| target_option(duel, unit))
        .collect::<Vec<_>>();
    let PrioritySubmission::Spell(id) = duel
        .submit_ordered_strike_group(
            A,
            OrderedStrikeGroupResponse {
                request: group,
                options: &options,
            },
        )
        .unwrap()
    else {
        panic!("the paid split strike must be on the chain");
    };
    id
}

#[test]
#[ignore = "requires the reviewed V136 damage batch at TCG_RIFTBOUND_V136_PACK"]
fn v136_alpha_strike_dealer_might_caps_public_recipient_set() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
    let own = duel.zones().owned(A, SeatZone::Base).unwrap();
    let opposing = duel.zones().owned(B, SeatZone::Base).unwrap();
    let site = duel.zones().fields[0];
    let dealer = place(&mut duel, "riftbound:veteran-poro", A, own);
    let first = place(&mut duel, "riftbound:veteran-poro", B, site);
    let second = place(&mut duel, "riftbound:veteran-poro", B, site);
    let outside = place(&mut duel, "riftbound:veteran-poro", B, opposing);
    let source = place(&mut duel, "riftbound:alpha-strike", A, hand);
    strengthen(&mut duel, &[dealer]);
    fund(&mut duel, A);
    let id = alpha_declaration(&mut duel, source, dealer, &[first, second], 2);
    let entry = duel
        .turn
        .priority()
        .chain()
        .iter()
        .find(|entry| entry.id == id)
        .unwrap();
    let Item::Spell(spell) = &entry.payload else {
        panic!("a spell must be on chain")
    };
    assert_eq!(spell.paid.targets[0].objects, [dealer]);
    assert_eq!(spell.paid.targets[1].objects, [first, second]);
    assert!(!spell.paid.targets[1].objects.contains(&outside));
}

#[test]
#[ignore = "requires the reviewed V136 damage batch at TCG_RIFTBOUND_V136_PACK"]
fn v136_alpha_strike_retargets_and_awards_experience_per_kill() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let fixture = include_str!(
        "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
    );
    let mut duel = setup_duel_without_abandoned_hall(&pack, fixture);
    let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
    let own = duel.zones().owned(A, SeatZone::Base).unwrap();
    let site = duel.zones().fields[0];
    let dealer = place(&mut duel, "riftbound:veteran-poro", A, own);
    let first = place(&mut duel, "riftbound:veteran-poro", B, site);
    let second = place(&mut duel, "riftbound:veteran-poro", B, site);
    let omitted = place(&mut duel, "riftbound:veteran-poro", B, site);
    let source = place(&mut duel, "riftbound:alpha-strike", A, hand);
    let stat = pack_symbol(duel.pack, "stat", "might").unwrap();
    let layer = pack_symbol(duel.pack, "layer", "add_might").unwrap();
    for (unit, might) in [(dealer, 4), (first, 1), (second, 1)] {
        let current = duel.view().derived_stat(unit, stat).unwrap();
        duel.add_board_modifiers(
            &[unit],
            layer,
            VmModifier::AddStat {
                stat,
                amount: might - current,
            },
            Duration::Static,
        )
        .unwrap();
    }
    fund(&mut duel, A);
    let id = alpha_declaration(&mut duel, source, dealer, &[first, second, omitted], 3);
    duel.add_board_modifiers(
        &[dealer],
        layer,
        VmModifier::AddStat { stat, amount: -2 },
        Duration::Static,
    )
    .unwrap();
    assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(&mut duel, B), Window::ReadyToResolve(id));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert!(matches!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::Effect(Progress::NeedChoice(_))
    ));
    let view = duel.observe(A).unwrap();
    let request = view.split_damage_request().unwrap();
    assert_eq!(
        view.choice_schema(),
        Some(ChoiceSchema::Set { min: 2, max: 2 })
    );
    assert!(duel.observe(B).unwrap().split_damage_request().is_none());
    let options = [target_option(&duel, second), target_option(&duel, first)];
    assert!(
        duel.submit_split_damage(
            B,
            SpellTargetResponse {
                request,
                options: &options
            }
        )
        .is_err()
    );
    let mut branch = duel.clone();
    for game in [&mut duel, &mut branch] {
        let progress = game
            .submit_split_damage(
                A,
                SpellTargetResponse {
                    request,
                    options: &options,
                },
            )
            .unwrap();
        if progress == ChainProgress::Effect(Progress::Running) {
            assert_eq!(
                game.advance_effect(64).unwrap(),
                ChainProgress::CleaningUp { id, entered: None }
            );
        } else {
            assert_eq!(progress, ChainProgress::CleaningUp { id, entered: None });
        }
        assert!(game.finish_chain_cleanup(id).is_err());
        assert_eq!(game.pending_triggers().len(), 2);
        let experience = ResourceId(
            pack_symbol(game.pack, "resource", "experience")
                .unwrap()
                .try_into()
                .unwrap(),
        );
        assert_eq!(game.resources.amount(A, experience), Some(0));
        game.begin_trigger_placement().unwrap();
        let one = game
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
        let two = game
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
            game.finish_trigger_placement().unwrap(),
            Window::SpellPriority(A)
        );
        for (child, gained) in [(two, 1), (one, 2)] {
            assert_eq!(submit_pass(game, A), Window::SpellPriority(B));
            assert_eq!(submit_pass(game, B), Window::ReadyToResolve(child));
            game.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
                .unwrap();
            assert_eq!(
                game.advance_effect(64).unwrap(),
                ChainProgress::CleaningUp {
                    id: child,
                    entered: None
                }
            );
            game.finish_chain_cleanup(child).unwrap();
            assert_eq!(game.resources.amount(A, experience), Some(gained));
        }
        let trash = game.zones().owned(B, SeatZone::Trash).unwrap();
        assert_eq!(game.world().locate(first.entity).unwrap().zone, trash);
        assert_eq!(game.world().locate(second.entity).unwrap().zone, trash);
        assert_eq!(game.entity_zone(omitted), Some(site));
    }
}
