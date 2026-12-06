use tcg_core::{CardDefId, EntityState};

use crate::{
    hidden::{HiddenCards, HiddenSite, HideContext, HideWindow},
    setup::READY,
    spells::{CastSpell, SpellContext, Spells},
};

use super::*;

fn put(pack: &PackView<'_>, world: &mut WorldState, zone: ZoneId, slug: &str) -> EntityRef {
    let key = format!("riftbound:{slug}");
    let definition = pack
        .body
        .cards
        .iter()
        .position(|def| pack.body.strings[def.card_id.to_native() as usize].as_str() == key)
        .map(|index| CardDefId(index as u32))
        .unwrap();
    let entity = world
        .add_entity(
            EntityState {
                definition,
                owner: A,
                controller: A,
                orientation: READY,
                ..EntityState::default()
            },
            Location {
                zone,
                slot: world.members(zone).unwrap().len() as u16,
            },
        )
        .unwrap();
    world.bind_entity(entity).unwrap()
}

#[test]
#[ignore = "requires the signed 519 V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn hide_placement_projects_after_runes_and_before_gear_activations_and_spells() {
    let pack = pack();
    let tape = tape(SEED1);
    let mut entry = open(&pack, &tape, Some(A), [&[3, 0], &[2]]);
    let zones = entry.zones;
    let [local, remote] = zones.fields;
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let runes_zone = zones.owned(A, SeatZone::Runes).unwrap();
    put(&pack, &mut entry.world, local, "veteran-poro");
    let cub = put(&pack, &mut entry.world, hand, "pakaa-cub");
    let dreamroot = put(&pack, &mut entry.world, hand, "blossoming-dreamroot");
    let sword = put(&pack, &mut entry.world, base, "long-sword");
    let consult = put(&pack, &mut entry.world, hand, "consult-the-past");
    for slug in ["order-rune", "order-rune", "mind-rune", "fury-rune"] {
        put(&pack, &mut entry.world, runes_zone, slug);
    }
    let fields = [
        BattlefieldControl {
            site: local,
            controller: Some(A),
        },
        BattlefieldControl {
            site: remote,
            controller: Some(B),
        },
    ];
    let sites = fields.map(HiddenSite::from);
    let turn = TurnFlow::<CastSpell>::from_opening(pack.body, &entry).unwrap();
    let runes = RuneRules::read(&pack, zones).unwrap();
    let mut pools = ResourcePools::default();
    let deployments = Deployments::from_pack(pack.body, zones).unwrap();
    let spells = Spells::from_pack(pack.body, zones).unwrap();
    let movement = Movement::from_archive(pack.body, zones).unwrap();
    let hidden = HiddenCards::from_pack(pack.body, zones).unwrap();
    let model = BoardModel::from_archive(pack.body).unwrap();
    let facts = BoardFacts::default();
    let board = TestBoard {
        board: &model,
        history: turn.history(),
        facts: &facts,
        fields: &fields,
    };
    let spell_board = model.spells(BoardServices {
        history: turn.history(),
        resources: None,
        facts: &facts,
    });
    let spell_options = spells
        .discover(
            &SpellContext {
                world: &mut entry.world,
                pools: &mut pools,
                rune_rules: &runes,
                board: &spell_board,
            },
            turn.priority(),
            A,
        )
        .unwrap()
        .options;
    let hide_options = hidden.options(
        &HideContext {
            world: &mut entry.world,
            pools: &mut pools,
            runes: &runes,
        },
        &HideWindow {
            priority: turn.priority(),
            turn: turn.turn(),
            sites: &sites,
        },
        A,
    );
    assert_eq!(
        hide_options
            .iter()
            .map(|option| (option.choice.source, option.choice.site))
            .collect::<Vec<_>>(),
        [(cub, local), (consult, local)]
    );
    let sword_def = entry.world.resolve_entity(sword).unwrap().definition;
    let sword_slots = &pack.body.cards[sword_def.0 as usize].slots;
    let start = sword_slots.start.to_native();
    let activation = (start..start + sword_slots.len.to_native())
        .find_map(|slot| {
            read_activation_spec(pack.body, sword_def, slot)
                .ok()
                .flatten()
        })
        .unwrap();
    let defer_equip = DeferredAction {
        rule: DeferredRule::Activation,
        source: Some(sword),
        target: None,
        destination: None,
        ticket: activation.slot_index,
    };
    let choices = PriorityChoices {
        deployments: &deployments,
        movement: &movement,
        fields: &fields,
    };
    let PriorityBallotState::Choice(ballot) = choices
        .build_with_private_options(
            &DeploymentContext {
                world: &mut entry.world,
                pools: &mut pools,
                runes: &runes,
                board: &board,
            },
            &turn,
            REQUEST,
            |_, _| RouteRule::default(),
            PriorityPrivateOptions {
                spells: &spell_options,
                hides: &hide_options,
            },
            &[defer_equip],
        )
        .unwrap()
    else {
        panic!("expected a Main ballot")
    };

    let mut order = Vec::new();
    let mut hide_index = None;
    for (index, action) in ballot.trusted_actions().iter().enumerate() {
        let kind = match action {
            PriorityAction::Deploy(option) if option.choice.source == cub => "play_unit",
            PriorityAction::Move(_) => "move",
            PriorityAction::Rune(rune) if rune.kind == RuneActionKind::Exhaust => "tap_rune",
            PriorityAction::Rune(_) => "recycle_rune",
            PriorityAction::Hide(option) if option.choice.source == cub => {
                hide_index = Some(index);
                "hide_card"
            }
            PriorityAction::Deploy(option) if option.choice.source == dreamroot => "play_gear",
            PriorityAction::Unsupported(option) if option.source == Some(sword) => "activate_equip",
            PriorityAction::Spell(option) if option.source == consult => "play_spell",
            PriorityAction::EndTurn => "end_turn",
            _ => continue,
        };
        if !order.contains(&kind) {
            order.push(kind);
        }
    }
    assert_eq!(
        order,
        [
            "play_unit",
            "move",
            "tap_rune",
            "recycle_rune",
            "hide_card",
            "play_gear",
            "activate_equip",
            "play_spell",
            "end_turn"
        ]
    );
    let hide_index = hide_index.unwrap();

    let [mut owner, mut opponent] = [A, B].map(ObservationCache::new);
    for cache in [&mut owner, &mut opponent] {
        cache
            .rebuild(&entry.world, Some(ballot.projection()), |_, _, _, _| None)
            .unwrap();
    }
    assert!(opponent.observe_view().candidates.is_none());
    let projected = owner.observe_view().candidates.unwrap()[hide_index];
    assert_eq!(projected.kind, PriorityActionKind::Hide as u16);
    assert_eq!(projected.aux, u16::from(local.0));
    assert_eq!(
        ballot.cost(projected.cost_ref),
        Some(ActionCost {
            energy: 0,
            power: 1
        })
    );
    assert_eq!(
        owner.resolve_handle(&entry.world, projected.subject.unwrap()),
        Some(cub)
    );
    assert_eq!(
        ballot
            .bind(
                &entry.world,
                Window::Main(A),
                &owner,
                A,
                PriorityResponse {
                    request: REQUEST,
                    option: hide_index as u16
                }
            )
            .unwrap(),
        PriorityAction::Hide(hide_options[0])
    );
}
