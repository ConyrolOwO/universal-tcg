const DECKS: [&str; 9] = [
    "major/budapest-lunar-06-azir",
    "major/budapest-lunar-07-azir",
    "major/lasvegas-rc-04-azir",
    "major/qingdao-ro-04-azir",
    "major/qingdao-ro-06-azir",
    "major/runesrift-9k-01-azir",
    "major/runesrift-9k-07-azir",
    "city/guangzhou-1212-04-azir",
    "city/qingdao-sp-b-03-azir",
];

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn azir_ood_lists_complete_random_legal_sessions() {
    super::ood::run_random_sessions(&DECKS, 713_000);
}
