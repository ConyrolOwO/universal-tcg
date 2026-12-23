use super::*;
use tcg_ir::vm::AttachmentEligibility;

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn rb_ours_013_live_ganking_granted_by_attachment_is_a_move_permission() {
    const DECK: &str = include_str!(
        "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
    );
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let actor = SeatId::new(0).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let [here, destination] = duel.zones().fields;
    let host = place(&mut duel, "riftbound:veteran-poro", actor, here);
    let peer = place(&mut duel, "riftbound:veteran-poro", actor, here);
    let gear = place(&mut duel, "riftbound:blade-of-the-exile", actor, here);
    let ganking = pack_symbol(pack.body, "keyword", "Ganking").unwrap();
    let relation = duel.rules.action_observers.attached.unwrap();
    let command = MoveCommand { actor, destination };
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    assert!(duel.prepare_move(command, routes).is_err());
    duel.apply_attachment(actor, relation, gear, host, AttachmentEligibility::Eligible)
        .unwrap();
    assert_eq!(duel.has_keyword(host, ganking), Some(true));
    assert_eq!(duel.has_keyword(peer, ganking), Some(false));
    if historical_pack(&bytes) {
        assert!(duel.prepare_move(command, routes).is_err());
        return;
    }
    let movement = duel.prepare_move(command, routes).unwrap();
    assert_eq!(movement.candidates().len(), 1);
    assert_eq!(movement.candidates()[0].unit, host);
    duel.detach_equipment(actor, relation, gear, host).unwrap();
    assert!(duel.prepare_move(command, routes).is_err());
}

fn historical_pack(bytes: &[u8]) -> bool {
    use sha2::{Digest, Sha256};
    matches!(
        format!("{:x}", Sha256::digest(bytes)).as_str(),
        "8f59d925655fdef79ba48efbac7a568d3abad360273e3655dff6ab53fd2636d3"
            | "e0c68a1d63a4d1262b54bf38b156037392967efa8746250c9f7412f74014744e"
            | "588ca7dbbe3fa487b72980bb571ee3b38947127dbc535befb314b9b9e7518950"
            | "51708094d8192304e0289fc9bb7061c9d1998acef25b606db4da7aef32a5198e"
            | "76e06590ce99230951bee7c9ce7011c25aa9090e5735299fd06565d27cbe0980"
    )
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn rb_ours_014_return_fee_counts_the_token_but_only_real_cards_stay_in_hand() {
    const DECK: &str = include_str!(
        "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
    );
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let actor = SeatId::new(0).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let field = duel.zones().fields[0];
    let hand = duel.zones().owned(actor, SeatZone::Hand).unwrap();
    let before = duel.zone_members(hand).unwrap().len();
    let token = place(&mut duel, "riftbound:recruit", actor, field);
    let real = place(&mut duel, "riftbound:veteran-poro", actor, field);
    assert_eq!(duel.is_token(token), Some(true));
    let hand_kind = pack_symbol(pack.body, "zone", "hand").unwrap();
    let result = duel
        .return_to_owners(actor, &[token, real], hand_kind)
        .unwrap();
    assert_eq!(result.actual_count, 2);
    let old = historical_pack(&bytes);
    assert_eq!(duel.world().bind_entity(token.entity).is_some(), old);
    let returned = duel.world().bind_entity(real.entity).unwrap();
    assert_eq!(duel.entity_zone(returned), Some(hand));
    assert_eq!(
        duel.zone_members(hand).unwrap().len(),
        before + 1 + usize::from(old)
    );
}
