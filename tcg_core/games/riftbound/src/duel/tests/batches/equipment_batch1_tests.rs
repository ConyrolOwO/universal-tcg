use crate::resources::RuneDomain;

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
);
const SHADY: &str = "riftbound:shady-spectacles";

fn candidate(duel: &Duel<'_, Xoshiro256PlusPlus>, card: EntityRef, kind: u16) -> u16 {
    duel.observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|action| {
            action.kind == kind
                && action
                    .subject
                    .and_then(|handle| duel.entry.observers[0].resolve_handle(duel.world(), handle))
                    == Some(card)
        })
        .unwrap()
        .try_into()
        .unwrap()
}

fn choose_equip(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    gear: EntityRef,
    host: EntityRef,
) -> ChainId {
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let PriorityPrompt::Choice { request, actor: A } = duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("expected priority on main");
    };
    let response = PriorityResponse {
        request,
        option: candidate(duel, gear, PriorityActionKind::ActivateGear as u16),
    };
    let PrioritySubmission::EquipmentHost(request) =
        duel.submit_priority(A, response, routes).unwrap()
    else {
        panic!("expected Equip host choice");
    };
    let response = PriorityResponse {
        request,
        option: candidate(duel, host, equipment::SELECT_EQUIPMENT_HOST),
    };
    duel.submit_equipment_host(A, response).unwrap()
}

fn batch1_pack_bytes() -> Vec<u8> {
    let path = std::env::var_os("TCG_RIFTBOUND_V136_PACK")
        .or_else(|| std::env::var_os("TCG_RIFTBOUND_BATCH1_PACK"))
        .expect("set TCG_RIFTBOUND_V136_PACK");
    fs::read(path).unwrap()
}

#[test]
#[ignore = "requires the signed Batch 1 pack at TCG_RIFTBOUND_V136_PACK"]
fn batch1_shady_spectacles_chooses_after_attachment_and_copy_outlives_donor() {
    let bytes = batch1_pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let zones = duel.zones();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let enemy_base = zones.owned(B, SeatZone::Base).unwrap();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let gear = place(&mut duel, SHADY, A, base);
    let host = place(&mut duel, "riftbound:veteran-poro", A, base);
    let donor = place(&mut duel, "riftbound:elder-dragon", A, base);
    place(&mut duel, "riftbound:veteran-poro", B, enemy_base);
    place(&mut duel, "riftbound:veteran-poro", A, hand);
    let might = pack_symbol(duel.pack, "stat", "might").unwrap();
    let original = duel.card_definition(host).unwrap();
    let printed_might = duel.derived_stat(host, might).unwrap();
    let copied = duel.card_definition(donor).unwrap();
    let copied_might = duel.derived_stat(donor, might).unwrap();
    let energy = duel.rules.runes.energy();
    let power = duel.rules.runes.power(RuneDomain::Order);
    duel.resources.set(A, energy, 1).unwrap();
    duel.resources.set(A, power, 1).unwrap();

    let id = choose_equip(&mut duel, gear, host);
    assert_eq!(duel.resources.amount(A, energy), Some(0));
    assert_eq!(duel.resources.amount(A, power), Some(0));
    assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(&mut duel, B), Window::ReadyToResolve(id));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert!(matches!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::Effect(Progress::NeedChoice(_))
    ));
    let relation = duel.rules.action_observers.attached.unwrap();
    assert_eq!(duel.facts.relation_target(relation, gear), Some(host));
    assert_eq!(duel.card_definition(host), Some(original));
    let PriorityPrompt::ControlledUnit { request, actor: A } = duel
        .open_priority(|_, _| RouteRule::default(), &[])
        .unwrap()
    else {
        panic!("the attachment copy chooses another friendly unit");
    };
    assert!(duel.observe(B).unwrap().candidates().is_none());
    assert_eq!(duel.observe(A).unwrap().candidates().unwrap().len(), 1);
    let response = PriorityResponse {
        request,
        option: candidate(&duel, donor, controlled_unit_choice::SELECT_CONTROLLED_UNIT),
    };
    assert!(duel.submit_controlled_unit(B, response).is_err());
    duel.submit_controlled_unit(A, response).unwrap();
    assert_eq!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(A));
    assert_eq!(duel.card_definition(host), Some(copied));
    let handle = duel.entry.observers[1]
        .projected_handle(duel.world(), host)
        .unwrap();
    assert!(
        duel.observe(B)
            .unwrap()
            .cards_in(base)
            .unwrap()
            .iter()
            .any(|card| { card.handle == handle && card.definition == copied })
    );
    assert_eq!(duel.derived_stat(host, might), Some(copied_might));
    assert_eq!(
        duel.world().resolve_entity(host).unwrap().definition,
        original
    );

    let trash = pack_symbol(duel.pack, "zone", "trash").unwrap();
    duel.return_to_owners(A, &[donor], trash).unwrap();
    assert_eq!(duel.card_definition(host), Some(copied));
    duel.return_to_owners(A, &[gear], trash).unwrap();
    assert_eq!(duel.card_definition(host), Some(original));
    assert_eq!(duel.derived_stat(host, might), Some(printed_might));
}

#[test]
#[ignore = "requires the signed Batch 1 pack at TCG_RIFTBOUND_V136_PACK"]
fn batch1_blighted_battleaxe_remembers_unequipped_conquer_and_detaches_before_damage() {
    let bytes = batch1_pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let fixture = DECK
        .replace("riftbound:seat-of-power", "riftbound:vilemaw-s-lair")
        .replace("riftbound:veiled-temple", "riftbound:startipped-peak");
    for conquered in [false, true] {
        let mut duel = setup_duel(&pack, &fixture);
        let zones = duel.zones();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let trash = zones.owned(A, SeatZone::Trash).unwrap();
        let site = zones.fields[0];
        let host = place(
            &mut duel,
            "riftbound:veteran-poro",
            A,
            if conquered { site } else { base },
        );
        let gear = place(&mut duel, "riftbound:blighted-battleaxe", A, base);

        if conquered {
            duel.fields[0].controller = Some(A);
            let outcome = duel
                .score(
                    BattlefieldScore {
                        actor: A,
                        site,
                        kind: UnitScoringKind::Conquer,
                    },
                    ScorePolicy {
                        threshold: NonZeroU32::new(8).unwrap(),
                        battlefield_prevented: false,
                        point_gain_prevented: false,
                        replace_point_with_draw: None,
                    },
                )
                .unwrap();
            assert!(matches!(outcome, BattlefieldOutcome::Scored { .. }));
            assert!(duel.pending_triggers().is_empty());
        }

        let might = pack_symbol(duel.pack, "stat", "might").unwrap();
        let printed = duel.derived_stat(host, might).unwrap();
        let energy = duel.rules.runes.energy();
        let power = duel.rules.runes.power(RuneDomain::Fury);
        duel.resources.set(A, energy, 1).unwrap();
        duel.resources.set(A, power, 1).unwrap();
        let equip = choose_equip(&mut duel, gear, host);
        assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
        assert_eq!(submit_pass(&mut duel, B), Window::ReadyToResolve(equip));
        let fizzle = FizzlePolicy::KeepIndependentEffects;
        duel.begin_chain_resolution(fizzle).unwrap();
        assert!(matches!(
            duel.advance_effect(64).unwrap(),
            ChainProgress::CleaningUp { id, entered: None } if id == equip
        ));
        assert_eq!(duel.finish_chain_cleanup(equip).unwrap(), Window::Main(A));
        assert_eq!(duel.derived_stat(host, might), Some(printed + 4));

        duel.begin_ending(A).unwrap();
        let relation = duel.rules.action_observers.attached.unwrap();
        if conquered {
            assert!(duel.pending_triggers().is_empty());
            assert_eq!(duel.facts.relation_target(relation, gear), Some(host));
            continue;
        }

        let [ending] = duel.pending_triggers() else {
            panic!("the equipped non-conqueror has one ending trigger");
        };
        assert_eq!((ending.donor, ending.origin.source), (gear, host));
        duel.begin_trigger_placement().unwrap();
        let damage = duel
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
        assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
        assert_eq!(submit_pass(&mut duel, B), Window::ReadyToResolve(damage));
        duel.begin_chain_resolution(fizzle).unwrap();
        assert!(matches!(
            duel.advance_effect(64).unwrap(),
            ChainProgress::CleaningUp { id, entered: None } if id == damage
        ));
        assert_eq!(duel.facts.relation_target(relation, gear), None);
        assert_eq!(duel.derived_stat(host, might), Some(printed));
        duel.finish_chain_cleanup(damage).unwrap();
        assert_eq!(duel.world().locate(host.entity).unwrap().zone, trash);
        assert_eq!(duel.entity_zone(gear), Some(base));
    }
}

#[test]
#[ignore = "requires the signed V136 or Batch 1 pack at TCG_RIFTBOUND_V136_PACK"]
fn v136_ornn_deck_inspection_includes_dual_type_patched_porobot() {
    let bytes = batch1_pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let zones = duel.zones();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let deck = zones.owned(A, SeatZone::Deck).unwrap();
    let ornn = place(&mut duel, "riftbound:ornn-blacksmith", A, hand);

    // Exact top-4 prefix from RiftAtlas ZYSVS7BZCLLF Turn 4:
    // Patched Porobot (Gear + Unit dual-type), Scuttle Crab (Unit), Charm (Spell), Pit Crew (Unit).
    let prefix = [
        place(&mut duel, "riftbound:patched-porobot", A, deck),
        place(&mut duel, "riftbound:scuttle-crab", A, deck),
        place(&mut duel, "riftbound:charm", A, deck),
        place(&mut duel, "riftbound:pit-crew", A, deck),
    ];
    for (slot, card) in prefix.iter().enumerate() {
        duel.entry
            .world
            .move_entity(
                card.entity,
                Location {
                    zone: deck,
                    slot: slot as u16,
                },
                IncarnationChange::Preserve,
            )
            .unwrap();
    }
    let energy = duel.rules.runes.energy();
    let calm = duel.rules.runes.power(RuneDomain::Calm);
    duel.resources.set(A, energy, 5).unwrap();
    duel.resources.set(A, calm, 1).unwrap();

    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let PriorityPrompt::Choice { request, actor: A } = duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("expected main priority to play Ornn");
    };
    let option =
        duel.observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|action| {
                action.kind == PriorityActionKind::PlayUnit as u16
                    && action.aux == u16::from(base.0)
                    && action.subject.and_then(|handle| {
                        duel.entry.observers[0].resolve_handle(duel.world(), handle)
                    }) == Some(ornn)
            })
            .unwrap()
            .try_into()
            .unwrap();
    let PrioritySubmission::Deployment(deploy) = duel
        .submit_priority(A, PriorityResponse { request, option }, routes)
        .unwrap()
    else {
        panic!("Ornn should commit a deployment once resources are ready");
    };
    let ChainProgress::CleaningUp {
        entered: Some(entered),
        ..
    } = duel
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap()
    else {
        panic!("Ornn should enter the base normally");
    };
    assert_eq!(entered.object.entity, ornn.entity);
    assert!(duel.finish_chain_cleanup(deploy).is_err());
    assert_eq!(duel.pending_triggers().len(), 1);
    assert_eq!(duel.pending_triggers()[0].origin.source, entered.object);
    duel.begin_trigger_placement().unwrap();
    let trigger = duel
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
    assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(&mut duel, B), Window::ReadyToResolve(trigger));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert!(matches!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::Effect(Progress::NeedChoice(_))
    ));

    let request = duel.observe(A).unwrap().deck_inspection_request().unwrap();
    assert!(duel.observe(B).unwrap().deck_inspection_request().is_none());
    let view = duel.observe(A).unwrap();
    let [eligible] = view.candidates().unwrap() else {
        panic!("exactly Patched Porobot must be eligible as a Gear among the top 4 cards");
    };
    assert_eq!(eligible.kind, deck_inspection::INSPECT_DECK_CARD);
    assert_eq!(
        view.observer
            .resolve_handle(duel.world(), eligible.subject.unwrap()),
        Some(prefix[0])
    );

    duel.submit_deck_inspection(
        A,
        DeckInspectionResponse {
            request,
            options: &[0],
        },
    )
    .unwrap();
    assert!(matches!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::CleaningUp { id, entered: None } if id == trigger
    ));
    duel.finish_chain_cleanup(trigger).unwrap();

    assert_eq!(duel.world().locate(prefix[0].entity).unwrap().zone, hand);
    let bottom = duel.world().members(deck).unwrap();
    let tail: Vec<_> = bottom[bottom.len() - 3..].to_vec();
    for rest in &prefix[1..] {
        assert!(
            tail.contains(&rest.entity),
            "non-selected inspected cards must recycle to the bottom of the deck"
        );
    }
}
