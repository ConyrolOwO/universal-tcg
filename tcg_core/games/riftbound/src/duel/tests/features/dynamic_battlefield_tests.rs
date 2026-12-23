use tcg_pack::game_pack::PackBytes;

use super::*;
use crate::resources::RuneDomain;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const BARON: &str = "riftbound:baron-nashor";

fn empty_route(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

fn play_baron(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    card: EntityRef,
    declared_destination: ZoneId,
) -> EnteredDeployment {
    duel.resources
        .set(A, duel.rules.runes.energy(), 10)
        .unwrap();
    duel.resources
        .set(A, duel.rules.runes.power(RuneDomain::Chaos), 3)
        .unwrap();
    let PriorityPrompt::Choice { request, actor: A } =
        duel.open_priority(empty_route, &[]).unwrap()
    else {
        panic!("the main ballot must offer Baron Nashor")
    };
    let cache = &duel.entry.observers[0];
    let option = duel
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|action| {
            action.kind == PriorityActionKind::PlayUnit as u16
                && action.aux == u16::from(declared_destination.0)
                && action
                    .subject
                    .and_then(|handle| cache.resolve_handle(duel.world(), handle))
                    == Some(card)
        })
        .unwrap();
    let PrioritySubmission::Deployment(id) = duel
        .submit_priority(
            A,
            PriorityResponse {
                request,
                option: option.try_into().unwrap(),
            },
            empty_route,
        )
        .unwrap()
    else {
        panic!("the main ballot should announce a Unit")
    };
    let ChainProgress::CleaningUp {
        id: resolved,
        entered: Some(entered),
    } = duel
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap()
    else {
        panic!("the unit must enter during resolution")
    };
    assert_eq!(resolved, id);
    assert_eq!(entered.object.entity, card.entity);
    duel.finish_chain_cleanup(id).unwrap();
    entered
}

#[test]
#[ignore = "requires the signed V136 Baron Nashor and Baron Pit candidate"]
fn v136_baron_nashor_creates_a_real_site_and_opens_routes_to_it() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    let pack = read_pack(&aligned).unwrap();
    let mut duel = setup_duel(
        &pack,
        include_str!(
            "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
        ),
    );
    let zones = duel.zones();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let enemy_base = zones.owned(B, SeatZone::Base).unwrap();
    let might = pack_symbol(pack.body, "stat", "might").unwrap();
    let ally = place(&mut duel, "riftbound:veteran-poro", A, zones.fields[0]);
    let enemy = place(&mut duel, "riftbound:veteran-poro", B, enemy_base);
    let source = place(&mut duel, BARON, A, hand);
    let friendly_targeter = place(&mut duel, "riftbound:gust", A, hand);
    let enemy_targeter = place(
        &mut duel,
        "riftbound:gust",
        B,
        zones.owned(B, SeatZone::Hand).unwrap(),
    );
    assert_eq!(duel.battlefield_sources().count(), 2);
    let ally_might = duel.derived_stat(ally, might).unwrap();
    let enemy_might = duel.derived_stat(enemy, might).unwrap();

    let entered = play_baron(&mut duel, source, base);
    let pit = duel.battlefield_sources().nth(2).unwrap();
    assert_eq!(duel.battlefield_control().len(), 3);
    assert_eq!(pit.site, entered.destination);
    assert_eq!(
        duel.world().locate(entered.object.entity).unwrap().zone,
        pit.site
    );
    assert_eq!(
        duel.pack.strings[duel.pack.cards[pit.definition.0 as usize]
            .card_id
            .to_native() as usize]
            .as_str(),
        "riftbound:baron-pit"
    );
    assert!(
        duel.world()
            .members(zones.concealed_at(duel.world(), pit.site).unwrap())
            .is_some()
    );
    assert_eq!(duel.derived_stat(entered.object, might), Some(12));
    assert_eq!(duel.derived_stat(ally, might), Some(ally_might + 2));
    assert_eq!(duel.derived_stat(enemy, might), Some(enemy_might));
    assert!(
        duel.view()
            .allows_target(A, friendly_targeter, entered.object)
    );
    assert!(!duel.view().allows_target(B, enemy_targeter, entered.object));

    assert_eq!(submit_pass(&mut duel, A), Window::ShowdownFocus(B));
    assert_eq!(submit_pass(&mut duel, B), Window::FinishShowdown);
    duel.finish_showdown().unwrap();
    assert!(
        duel.prepare_move(
            MoveCommand {
                actor: A,
                destination: pit.site
            },
            empty_route
        )
        .unwrap()
        .candidates()
        .iter()
        .any(|route| route.unit == ally)
    );

    let second = place(&mut duel, BARON, A, hand);
    let second = play_baron(&mut duel, second, base);
    assert_eq!(second.destination, base);
    assert_eq!(duel.battlefield_sources().count(), 3);
    assert_eq!(duel.derived_stat(ally, might), Some(ally_might + 4));
}
