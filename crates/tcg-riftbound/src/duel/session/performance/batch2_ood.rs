const DECKS: [&str; 12] = [
    "major/baltimore-10k-01-kaisa",
    "major/baltimore-10k-08-nasus",
    "major/convergence-v-06-nasus",
    "major/lasvegas-rc-01-kennen",
    "major/qingdao-ro-02-diana",
    "major/qingdao-ro-07-lillia",
    "major/runesrift-9k-02-fiora",
    "city/guangzhou-1212-08-diana",
    "city/qingdao-sp-a-01-diana",
    "city/qingdao-sp-a-07-kaisa",
    "city/shanghai-1212-01-fiora",
    "city/shenzhen-1212-04-diana",
];

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn newly_unlocked_ood_lists_complete_random_legal_sessions() {
    super::ood::run_random_sessions(&DECKS, 709_000);
}
