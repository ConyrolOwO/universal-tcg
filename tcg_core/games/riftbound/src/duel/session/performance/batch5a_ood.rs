const DECKS: [&str; 10] = [
    "city/guangzhou-1212-01-vex",
    "city/guangzhou-1212-05-master-yi",
    "city/qingdao-sp-b-02-sett",
    "city/qingdao-sp-b-04-vex",
    "city/qingdao-sp-b-05-sett",
    "city/qingdao-sp-b-07-kaisa",
    "city/qingdao-sp-c-03-sett",
    "city/qingdao-sp-c-04-master-yi",
    "city/qingdao-sp-c-07-vex",
    "city/shenzhen-1212-08-vex",
];

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn city_lists_complete_random_legal_sessions() {
    super::ood::run_random_sessions(&DECKS, 731_000);
}
