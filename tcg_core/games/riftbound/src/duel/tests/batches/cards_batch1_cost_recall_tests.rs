use tcg_pack::game_pack::PackBytes;

use super::*;
use crate::{
    battlefield_effects::ReplacementKind, deployment::DeploymentObjectResponse,
    resources::RuneDomain, spells::SpellTargetResponse, turn::EXHAUSTED,
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
);
const FIZZLE: FizzlePolicy = FizzlePolicy::KeepIndependentEffects;

type TestDuel<'p> = Duel<'p, Xoshiro256PlusPlus>;

fn archive() -> PackBytes {
    let path = std::env::var_os("TCG_RIFTBOUND_V136_PACK")
        .or_else(|| std::env::var_os("TCG_RIFTBOUND_CARDS_BATCH1_PACK"))
        .or_else(|| std::env::var_os("TCG_RIFTBOUND_BATCH1_PACK"))
        .expect("set TCG_RIFTBOUND_V136_PACK");
    let bytes = fs::read(path).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

fn fund(duel: &mut TestDuel<'_>, seat: SeatId, energy: u32) {
    duel.resources
        .set(seat, duel.rules.runes.energy(), energy)
        .unwrap();
    for domain in RuneDomain::ALL {
        duel.resources
            .set(seat, duel.rules.runes.power(domain), 5)
            .unwrap();
    }
}

fn routes(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

fn pick(
    duel: &mut TestDuel<'_>,
    seat: SeatId,
    kind: PriorityActionKind,
    source: EntityRef,
    destination: Option<ZoneId>,
) -> PrioritySubmission {
    let PriorityPrompt::Choice { request, actor } = duel.open_priority(routes, &[]).unwrap() else {
        panic!("expected priority action");
    };
    assert_eq!(actor, seat);
    let view = duel.observe(seat).unwrap();
    let option = view
        .candidates()
        .unwrap()
        .iter()
        .position(|option| {
            option.kind == kind as u16
                && destination.is_none_or(|zone| option.aux == u16::from(zone.0))
                && option
                    .subject
                    .and_then(|handle| view.observer.resolve_handle(duel.world(), handle))
                    == Some(source)
        })
        .unwrap()
        .try_into()
        .unwrap();
    duel.submit_priority(seat, PriorityResponse { request, option }, routes)
        .unwrap()
}

fn cast_retreat(
    duel: &mut TestDuel<'_>,
    seat: SeatId,
    source: EntityRef,
    target: EntityRef,
    illegal: EntityRef,
) -> ChainId {
    let PrioritySubmission::SpellTarget(request) =
        pick(duel, seat, PriorityActionKind::PlaySpell, source, None)
    else {
        panic!("Tactical Retreat must offer the friendly-unit target ballot");
    };
    let other = if seat == A { B } else { A };
    assert!(duel.observe(other).unwrap().candidates().is_none());
    let view = duel.observe(seat).unwrap();
    let objects: Vec<_> = view
        .candidates()
        .unwrap()
        .iter()
        .filter_map(|option| option.subject)
        .filter_map(|handle| view.observer.resolve_handle(duel.world(), handle))
        .collect();
    assert!(!objects.contains(&illegal));
    let option =
        u16::try_from(objects.iter().position(|&entity| entity == target).unwrap()).unwrap();
    let selected = [option];
    let response = || SpellTargetResponse {
        request,
        options: &selected,
    };
    assert!(duel.submit_spell_target(other, response()).is_err());
    duel.submit_spell_target(seat, response()).unwrap()
}

fn begin_spell(duel: &mut TestDuel<'_>, priority: SeatId, id: ChainId) -> ChainProgress {
    let other = if priority == A { B } else { A };
    assert_eq!(submit_pass(duel, priority), Window::SpellPriority(other));
    assert_eq!(submit_pass(duel, other), Window::ReadyToResolve(id));
    let started = duel.begin_chain_resolution(FIZZLE).unwrap();
    if started == ChainProgress::Effect(Progress::Running) {
        duel.advance_effect(128).unwrap()
    } else {
        started
    }
}

fn resolve_spell(duel: &mut TestDuel<'_>, priority: SeatId, id: ChainId) {
    assert_eq!(
        begin_spell(duel, priority, id),
        ChainProgress::CleaningUp { id, entered: None },
    );
    duel.finish_chain_cleanup(id).unwrap();
}

fn end_turn(duel: &mut TestDuel<'_>) {
    let active = duel.turn.active();
    duel.begin_ending(active).unwrap();
    duel.finish_ending().unwrap();
    duel.awaken(false).unwrap();
    duel.finish_beginning().unwrap();
    duel.channel(0, 0).unwrap();
    duel.draw_for_turn().unwrap();
    duel.finish_draw().unwrap();
}

fn cast_at(duel: &mut TestDuel<'_>, seat: SeatId, card: &str, target: EntityRef) -> ChainId {
    let hand = duel.zones().owned(seat, SeatZone::Hand).unwrap();
    let source = place(duel, card, seat, hand);
    duel.cast(SpellChoice {
        actor: seat,
        source,
        targets: &[vec![target]],
        chain_target: None,
    })
    .unwrap()
}

#[test]
#[ignore = "requires the Batch 1 candidate at TCG_RIFTBOUND_V136_PACK"]
fn batch1_skystrike_quotes_optional_gear_bounce_and_returns_to_owner() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for (funds, take_discount) in [(3, true), (5, false)] {
        let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
        let zones = duel.zones();
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let enemy_hand = zones.owned(B, SeatZone::Hand).unwrap();
        let enemy_base = zones.owned(B, SeatZone::Base).unwrap();
        let runes = zones.owned(A, SeatZone::Runes).unwrap();
        let rune_deck = zones.owned(A, SeatZone::RuneDeck).unwrap();
        for rune in duel.world().members(runes).unwrap().to_vec() {
            let slot = u16::try_from(duel.world().members(rune_deck).unwrap().len()).unwrap();
            duel.entry
                .world
                .move_entity(
                    rune,
                    Location {
                        zone: rune_deck,
                        slot,
                    },
                    IncarnationChange::Advance,
                )
                .unwrap();
        }
        let source = place(&mut duel, "riftbound:skystrike-squadron", A, hand);
        let borrowed = place(&mut duel, "riftbound:mask-of-foresight", B, base);
        duel.entry.world.set_controller(borrowed.entity, A).unwrap();
        place(&mut duel, "riftbound:mask-of-foresight", B, enemy_base);
        place(&mut duel, "riftbound:mask-of-foresight", A, hand);
        place(&mut duel, "riftbound:harnessed-dragon", A, base);
        fund(&mut duel, A, funds);
        let PrioritySubmission::DeploymentObject(request) = pick(
            &mut duel,
            A,
            PriorityActionKind::PlayUnit,
            source,
            Some(base),
        ) else {
            panic!("Skystrike should offer a cost election");
        };
        let view = duel.observe(A).unwrap();
        let choices: Vec<_> = view
            .candidates()
            .unwrap()
            .iter()
            .map(|option| {
                (
                    option
                        .subject
                        .and_then(|handle| view.observer.resolve_handle(duel.world(), handle)),
                    option.flags,
                )
            })
            .collect();
        if take_discount {
            assert_eq!(choices, [(Some(borrowed), 3)]);
        } else {
            assert_eq!(choices, [(None, 5), (Some(borrowed), 3)]);
        }
        assert!(duel.observe(B).unwrap().candidates().is_none());
        let response = DeploymentObjectResponse { request, option: 0 };
        assert!(duel.submit_deployment_object(B, response).is_err());
        let energy = duel.rules.runes.energy();
        assert_eq!(duel.resources.amount(A, energy), Some(funds));
        if take_discount {
            let mut stale = duel.clone();
            stale
                .entry
                .world
                .set_controller(borrowed.entity, B)
                .unwrap();
            assert!(stale.submit_deployment_object(A, response).is_err());
            assert_eq!(stale.resources.amount(A, energy), Some(funds));
            assert!(stale.turn.priority().chain().is_empty());
        }
        let PrioritySubmission::Deployment(id) =
            duel.submit_deployment_object(A, response).unwrap()
        else {
            panic!("the election commits one deployment");
        };
        assert_eq!(duel.resources.amount(A, energy), Some(0));
        assert_eq!(
            duel.world().locate(borrowed.entity).unwrap().zone,
            if take_discount { enemy_hand } else { base },
        );
        assert_eq!(
            duel.world().resolve_entity(borrowed).is_none(),
            take_discount
        );
        assert!(duel.submit_deployment_object(A, response).is_err());
        let ChainProgress::CleaningUp {
            entered: Some(entered),
            ..
        } = duel.begin_chain_resolution(FIZZLE).unwrap()
        else {
            panic!("the committed Unit enters normally");
        };
        assert_eq!(entered.object.entity, source.entity);
        assert_eq!(duel.entity_zone(entered.object), Some(base));
        assert_eq!(
            duel.world()
                .resolve_entity(entered.object)
                .unwrap()
                .orientation,
            EXHAUSTED
        );
        duel.finish_chain_cleanup(id).unwrap();

        end_turn(&mut duel);
        fund(&mut duel, B, 5);
        let vengeance = place(&mut duel, "riftbound:vengeance", B, enemy_hand);
        let PrioritySubmission::SpellTarget(_) =
            pick(&mut duel, B, PriorityActionKind::PlaySpell, vengeance, None)
        else {
            panic!("the opposing spell must use the usual Deflect target ballot");
        };
        let view = duel.observe(B).unwrap();
        let skystrike = view
            .candidates()
            .unwrap()
            .iter()
            .find(|option| {
                option
                    .subject
                    .and_then(|handle| view.observer.resolve_handle(duel.world(), handle))
                    == Some(entered.object)
            })
            .unwrap();
        assert_eq!(skystrike.cost_ref, 1);
    }
}

#[test]
#[ignore = "requires the Batch 1 candidate at TCG_RIFTBOUND_V136_PACK"]
fn batch1_tactical_retreat_applies_once_and_can_be_ordered_against_smite() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let zones = duel.zones();
    let field = zones.fields[0];
    let base = zones.owned(B, SeatZone::Base).unwrap();
    let target = place(&mut duel, "riftbound:harnessed-dragon", B, field);
    let riven = place(&mut duel, "riftbound:riven-deserter", B, base);
    let enemy = place(
        &mut duel,
        "riftbound:harnessed-dragon",
        A,
        zones.owned(A, SeatZone::Base).unwrap(),
    );
    let retreat = place(
        &mut duel,
        "riftbound:tactical-retreat",
        B,
        zones.owned(B, SeatZone::Hand).unwrap(),
    );
    fund(&mut duel, A, 15);
    fund(&mut duel, B, 2);

    let smite = cast_at(&mut duel, A, "riftbound:smite", target);
    resolve_spell(&mut duel, A, smite);
    let damage = duel.rules.combat.damage_counter();
    assert_eq!(duel.counter(target, damage), Some(3));

    let destroy = cast_at(&mut duel, A, "riftbound:vengeance", target);
    assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
    let protect = cast_retreat(&mut duel, B, retreat, target, enemy);
    assert_eq!(duel.resources.amount(B, duel.rules.runes.energy()), Some(0));
    resolve_spell(&mut duel, B, protect);

    let progress = begin_spell(&mut duel, A, destroy);
    assert!(matches!(
        progress,
        ChainProgress::Effect(Progress::NeedChoice(_))
    ));
    let PriorityPrompt::DeathReplacement { request, actor: B } =
        duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("the protected unit's controller chooses the first replacement");
    };
    assert!(duel.observe(A).unwrap().death_replacement().is_none());
    let observation = duel.observe(B).unwrap();
    let (ticket, options) = observation.death_replacement().unwrap();
    assert_eq!(ticket, request);
    assert_eq!(options.len(), 2);
    assert!(
        options
            .iter()
            .any(|option| option.kind == ReplacementKind::Banish)
    );
    let option = u16::try_from(
        options
            .iter()
            .position(|option| {
                option.kind == ReplacementKind::RegisteredRecall && option.target == target
            })
            .unwrap(),
    )
    .unwrap();
    let response = PriorityResponse { request, option };
    assert!(duel.submit_death_replacement(A, response).is_err());
    let mut progress = duel.submit_death_replacement(B, response).unwrap();
    if progress == ChainProgress::Effect(Progress::Running) {
        progress = duel.advance_effect(128).unwrap();
    }
    assert_eq!(
        progress,
        ChainProgress::CleaningUp {
            id: destroy,
            entered: None
        }
    );

    assert_eq!(duel.entity_zone(target), Some(base));
    assert_eq!(duel.counter(target, damage), Some(0));
    assert_eq!(
        duel.world().resolve_entity(target).unwrap().orientation,
        EXHAUSTED
    );

    let [trigger] = duel.pending_triggers() else {
        panic!("Riven observes Tactical Retreat exhausting the unit");
    };
    assert_eq!(trigger.donor, riven);
    duel.begin_trigger_placement().unwrap();
    let trigger = duel
        .place_trigger(
            B,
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
        Window::SpellPriority(B)
    );
    resolve_spell(&mut duel, B, trigger);

    let second = cast_at(&mut duel, A, "riftbound:vengeance", target);
    resolve_spell(&mut duel, A, second);
    assert_eq!(
        duel.world().locate(target.entity).unwrap().zone,
        zones.owned(B, SeatZone::Banish).unwrap(),
        "Smite still applies when the same unit would die again",
    );
}

#[test]
#[ignore = "requires the Batch 1 candidate at TCG_RIFTBOUND_V136_PACK"]
fn batch1_tactical_retreat_revalidates_a_target_that_leaves_the_board() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let zones = duel.zones();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let field = zones.fields[0];
    let target = place(&mut duel, "riftbound:pit-crew", A, field);
    let enemy = place(&mut duel, "riftbound:pit-crew", B, field);
    let retreat = place(&mut duel, "riftbound:tactical-retreat", A, hand);
    fund(&mut duel, A, 9);
    fund(&mut duel, B, 1);
    let protect = cast_retreat(&mut duel, A, retreat, target, enemy);
    assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
    let gust = cast_at(&mut duel, B, "riftbound:gust", target);
    resolve_spell(&mut duel, B, gust);
    assert_eq!(duel.world().locate(target.entity).unwrap().zone, hand);
    assert!(duel.world().resolve_entity(target).is_none());
    resolve_spell(&mut duel, A, protect);
    let returned = duel.world().bind_entity(target.entity).unwrap();
    let deploy = duel
        .deploy(DeploymentChoice {
            actor: A,
            source: returned,
            destination: base,
            accelerate: false,
        })
        .unwrap();
    let ChainProgress::CleaningUp {
        entered: Some(entered),
        ..
    } = duel.begin_chain_resolution(FIZZLE).unwrap()
    else {
        panic!("the returned Unit enters in a new incarnation");
    };
    duel.finish_chain_cleanup(deploy).unwrap();
    let destroy = cast_at(&mut duel, A, "riftbound:vengeance", entered.object);
    resolve_spell(&mut duel, A, destroy);
    assert_eq!(
        duel.world().locate(target.entity).unwrap().zone,
        zones.owned(A, SeatZone::Trash).unwrap()
    );
}

#[test]
#[ignore = "requires the Batch 1 candidate at TCG_RIFTBOUND_V136_PACK"]
fn batch1_tactical_retreat_expires_at_turn_end() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let zones = duel.zones();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let enemy_base = zones.owned(B, SeatZone::Base).unwrap();
    let target = place(&mut duel, "riftbound:harnessed-dragon", A, base);
    let enemy = place(&mut duel, "riftbound:harnessed-dragon", B, enemy_base);
    let retreat = place(
        &mut duel,
        "riftbound:tactical-retreat",
        A,
        zones.owned(A, SeatZone::Hand).unwrap(),
    );
    fund(&mut duel, A, 2);
    let protect = cast_retreat(&mut duel, A, retreat, target, enemy);
    resolve_spell(&mut duel, A, protect);
    end_turn(&mut duel);

    fund(&mut duel, B, 5);
    let destroy = cast_at(&mut duel, B, "riftbound:vengeance", target);
    resolve_spell(&mut duel, B, destroy);
    assert_eq!(
        duel.world().locate(target.entity).unwrap().zone,
        zones.owned(A, SeatZone::Trash).unwrap(),
    );
}
