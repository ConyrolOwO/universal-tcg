use crate::{
    resources::{PowerRequirement, RuneDomain, printed_box},
    turn::EXHAUSTED,
};
use tcg_ir::vm::{VmHost, VmIntent};

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();

#[test]
#[ignore = "requires the signed 689-slot tournament pack at TCG_RIFTBOUND_V136_PACK"]
fn poro_snax_is_destroyed_as_a_cost_before_its_draw_resolves() {
    let raw = std::fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&raw).unwrap();
    let mut duel = fixture(&pack);
    let base = duel.zones().owned(A, SeatZone::Base).unwrap();
    let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
    let trash = duel.zones().owned(A, SeatZone::Trash).unwrap();
    let source = place(&mut duel, "riftbound:poro-snax", A, base);
    for pool in [
        duel.rules.runes.energy(),
        duel.rules.runes.power(RuneDomain::Calm),
    ] {
        duel.resources.set(A, pool, 1).unwrap();
    }

    let hand_size = duel.world().members(hand).unwrap().len();
    let id = activate(&mut duel, source, 1, 1);
    assert_eq!(duel.world().locate(source.entity).unwrap().zone, trash);
    assert_eq!(duel.world().members(hand).unwrap().len(), hand_size);
    assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(&mut duel, B), Window::ReadyToResolve(id));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    duel.advance_effect(96).unwrap();
    duel.finish_chain_cleanup(id).unwrap();
    assert_eq!(duel.world().members(hand).unwrap().len(), hand_size + 1);
}

fn fixture<'p>(pack: &PackView<'p>) -> Duel<'p, Xoshiro256PlusPlus> {
    setup_duel(
        pack,
        include_str!(
            "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
        ),
    )
}

fn deploy_gear(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    pack: &PackView<'_>,
    card: &str,
) -> EntityRef {
    let zones = duel.zones();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let source = place(duel, card, A, hand);
    let printed = printed_box(
        pack.body,
        duel.world().resolve_entity(source).unwrap().definition,
    )
    .unwrap();
    duel.resources
        .set(A, duel.rules.runes.energy(), printed.energy)
        .unwrap();
    if let PowerRequirement::OneOf { amount, domains } = printed.power {
        duel.resources
            .set(A, duel.rules.runes.power(domains[0]), amount)
            .unwrap();
    }
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let deployed = duel
        .deploy(DeploymentChoice {
            actor: A,
            source,
            destination: base,
            accelerate: false,
        })
        .unwrap();
    let ChainProgress::CleaningUp {
        entered: Some(entered),
        ..
    } = duel
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap()
    else {
        panic!("the signed Gear enters the base");
    };
    assert_eq!(
        duel.finish_chain_cleanup(deployed).unwrap(),
        Window::Main(A)
    );
    entered.object
}

fn activate(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    source: EntityRef,
    energy: u32,
    power: u32,
) -> ChainId {
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let PriorityPrompt::Choice { request, actor: A } = duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("Main offers the Gear activation");
    };
    let view = duel.observe(A).unwrap();
    let (option, candidate) =
        view.candidates()
            .unwrap()
            .iter()
            .enumerate()
            .find(|(_, candidate)| {
                candidate.kind == PriorityActionKind::ActivateGear as u16
                    && candidate.subject.and_then(|handle| {
                        duel.entry.observers[0].resolve_handle(duel.world(), handle)
                    }) == Some(source)
            })
            .unwrap();
    assert_eq!(candidate.target, None);
    assert_eq!(
        view.priority_cost(candidate.cost_ref),
        Some(ActionCost { energy, power })
    );
    assert!(duel.observe(B).unwrap().candidates().is_none());
    let response = PriorityResponse {
        request,
        option: u16::try_from(option).unwrap(),
    };
    let before = duel.resources.clone();
    assert!(duel.submit_priority(B, response, routes).is_err());
    assert_eq!(duel.resources, before);
    let PrioritySubmission::Activation(id) = duel.submit_priority(A, response, routes).unwrap()
    else {
        panic!("the submitted activation enters the ordinary Chain");
    };
    let paid = duel.resources.clone();
    assert_eq!(duel.turn.priority().window(), Window::SpellPriority(A));
    assert!(duel.submit_priority(A, response, routes).is_err());
    assert_eq!(duel.resources, paid);
    let top = duel.turn.priority().chain().last().unwrap();
    assert_eq!(top.controller, A);
    let public = top.payload.finalized(id, top.controller).unwrap();
    assert_eq!(public.kind, ChainEntryKind::Activated);
    assert!(public.declared_objects.is_empty());
    assert_eq!(top.payload.physical_card(), None);
    id
}

#[test]
#[ignore = "requires the signed V136 548 Gear activations"]
fn v136_rage_amplifier_pays_then_empowers_its_own_live_aura() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = fixture(&pack);
    let zones = duel.zones();
    let friendly = place(
        &mut duel,
        "riftbound:laurent-bladekeeper",
        A,
        zones.owned(A, SeatZone::Base).unwrap(),
    );
    let enemy = place(
        &mut duel,
        "riftbound:laurent-bladekeeper",
        B,
        zones.fields[0],
    );
    let might = pack_symbol(pack.body, "stat", "might").unwrap();
    let initial = duel.view().derived_stat(friendly, might).unwrap();
    let enemy_might = duel.view().derived_stat(enemy, might);
    let gear = deploy_gear(&mut duel, &pack, "riftbound:rage-amplifier");
    let energy = duel.rules.runes.energy();
    let fury = duel.rules.runes.power(RuneDomain::Fury);
    duel.resources.set(A, energy, 6).unwrap();
    assert!(duel.discover_gear_activations(A).unwrap().is_empty());
    duel.resources.set(A, fury, 1).unwrap();
    assert_eq!(duel.view().derived_stat(friendly, might), Some(initial + 1));
    let id = activate(&mut duel, gear, 6, 1);
    assert!(duel.discover_gear_activations(A).unwrap().is_empty());
    let Item::Activation(item) = &duel.turn.priority().chain()[0].payload else {
        panic!("expected paid ability");
    };
    assert_eq!(item.paid.receipt.spent_amount(A, energy), 6);
    assert_eq!(item.paid.receipt.spent_amount(A, fury), 1);
    assert_eq!(
        duel.world().resolve_entity(gear).unwrap().orientation,
        READY
    );
    let counter = pack_symbol(pack.body, "counter", "empowered").unwrap();
    assert_eq!(duel.view().counter(gear, counter), Some(0));
    assert_eq!(duel.view().derived_stat(friendly, might), Some(initial + 1));
    submit_pass(&mut duel, A);
    assert_eq!(submit_pass(&mut duel, B), Window::ReadyToResolve(id));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert_eq!(
        duel.advance_effect(32).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(A));
    assert_eq!(duel.view().counter(gear, counter), Some(1));
    assert_eq!(duel.view().derived_stat(friendly, might), Some(initial + 2));
    assert_eq!(duel.view().derived_stat(enemy, might), enemy_might);
    duel.resources.set(A, energy, 6).unwrap();
    duel.resources.set(A, fury, 1).unwrap();
    assert!(duel.discover_gear_activations(A).unwrap().is_empty());
}

#[test]
#[ignore = "requires the signed V136 548 Gear activations"]
fn v136_treasure_trove_pays_and_exhausts_then_only_destroys_its_original_incarnation() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    for (return_source, reenter) in [(false, false), (true, false), (true, true)] {
        let mut duel = fixture(&pack);
        let zones = duel.zones();
        let gear = deploy_gear(&mut duel, &pack, "riftbound:treasure-trove");
        let chaos = duel.rules.runes.power(RuneDomain::Chaos);
        duel.resources.set(A, chaos, 1).unwrap();
        let id = activate(&mut duel, gear, 0, 1);
        let Item::Activation(item) = &duel.turn.priority().chain()[0].payload else {
            panic!("expected paid ability");
        };
        assert_eq!(item.paid.receipt.spent_amount(A, chaos), 1);
        assert_eq!(
            duel.world().resolve_entity(gear).unwrap().orientation,
            EXHAUSTED
        );
        assert_eq!(
            duel.world().locate(gear.entity).unwrap().zone,
            zones.owned(A, SeatZone::Base).unwrap()
        );
        let paid = duel.resources.clone();
        submit_pass(&mut duel, A);
        if return_source {
            let zone = zones.owned(A, SeatZone::Hand).unwrap();
            let slot = duel.world().members(zone).unwrap().len() as u16;
            duel.entry
                .world
                .move_entity(
                    gear.entity,
                    Location { zone, slot },
                    IncarnationChange::Advance,
                )
                .unwrap();
            assert!(duel.world().resolve_entity(gear).is_none());
            if reenter {
                let zone = zones.owned(A, SeatZone::Base).unwrap();
                let slot = duel.world().members(zone).unwrap().len() as u16;
                duel.entry
                    .world
                    .move_entity(
                        gear.entity,
                        Location { zone, slot },
                        IncarnationChange::Advance,
                    )
                    .unwrap();
                assert_ne!(duel.world().bind_entity(gear.entity).unwrap(), gear);
            }
        }
        assert_eq!(submit_pass(&mut duel, B), Window::ReadyToResolve(id));
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        if !return_source {
            let hand = zones.owned(A, SeatZone::Hand).unwrap();
            let runes = zones.owned(A, SeatZone::Runes).unwrap();
            let before_hand = duel.world().members(hand).unwrap().len();
            let before_runes = duel.world().members(runes).unwrap().len();
            assert_eq!(
                duel.advance_effect(64).unwrap(),
                ChainProgress::CleaningUp { id, entered: None }
            );
            let [left] = duel.pending_triggers() else {
                panic!("the real activation creates one signed departure for the Gear");
            };
            assert_eq!((left.donor, left.chooser), (gear, A));
            assert_eq!(
                duel.world().locate(gear.entity).unwrap().zone,
                zones.owned(A, SeatZone::Trash).unwrap()
            );
            assert!(duel.world().resolve_entity(gear).is_none());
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
            submit_pass(&mut duel, A);
            assert_eq!(submit_pass(&mut duel, B), Window::ReadyToResolve(trigger));
            duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
                .unwrap();
            assert_eq!(
                duel.advance_effect(64).unwrap(),
                ChainProgress::CleaningUp {
                    id: trigger,
                    entered: None
                }
            );
            assert_eq!(duel.finish_chain_cleanup(trigger).unwrap(), Window::Main(A));
            assert_eq!(duel.world().members(hand).unwrap().len(), before_hand + 1);
            let row = duel.world().members(runes).unwrap();
            assert_eq!(row.len(), before_runes + 1);
            assert_eq!(
                duel.world().entity(row[before_runes]).unwrap().orientation,
                EXHAUSTED
            );
            assert_eq!(duel.resources, paid);
            continue;
        }
        let (_, mut vm) = duel.resolving.take().unwrap();
        let mut host = DestroyProbe {
            board: duel.view(),
            origin: None,
            targets: None,
        };
        assert!(matches!(
            vm.advance(&mut host, 32).unwrap(),
            Progress::Complete(_)
        ));
        assert_eq!(
            host.origin,
            Some(Origin {
                actor: A,
                source: gear,
                chain_item: Some(id.get())
            })
        );
        assert!(host.targets.unwrap().is_empty());
        assert_eq!(duel.resources, paid);
    }
}

struct DestroyProbe<'a, 'p> {
    board: BoardView<'a, 'p>,
    origin: Option<Origin>,
    targets: Option<Vec<EntityRef>>,
}

impl ExprHost for DestroyProbe<'_, '_> {
    fn entities(&self) -> Vec<EntityRef> {
        self.board.entities()
    }
    fn entity_zone(&self, entity: EntityRef) -> Option<ZoneId> {
        self.board.entity_zone(entity)
    }
    fn zone_kind(&self, zone: ZoneId) -> Option<u32> {
        self.board.zone_kind(zone)
    }
    fn has_card_type(&self, entity: EntityRef, kind: u32) -> Option<bool> {
        self.board.has_card_type(entity, kind)
    }
}

impl VmHost for DestroyProbe<'_, '_> {
    fn emit(
        &mut self,
        origin: Origin,
        intent: VmIntent,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        let VmIntent::Destroy { cards } = intent else {
            panic!("Treasure Trove emits the typed Destroy request");
        };
        assert!(self.origin.is_none());
        self.origin = Some(origin);
        let count = cards.len() as i32;
        self.targets = Some(cards);
        Ok(HostStep::Complete(applied(count, None)))
    }
}
