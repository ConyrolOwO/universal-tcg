const DECKS: [&str; 8] = [
    "major/baltimore-10k-05-reksai",
    "major/baltimore-10k-06-reksai",
    "major/baltimore-10k-07-reksai",
    "major/budapest-lunar-05-mordekaiser",
    "major/lasvegas-rc-03-reksai",
    "city/guangzhou-1212-07-reksai",
    "city/qingdao-sp-c-08-reksai",
    "city/shenzhen-1212-03-mordekaiser",
];

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn reksai_and_mordekaiser_ood_lists_complete_random_legal_sessions() {
    super::ood::run_random_sessions(&DECKS, 723_000);
}
