#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn zed_and_ezreal_complete_two_games_each() {
    super::ood::run_random_sessions(
        &["city/qingdao-sp-a-08-zed", "city/shenzhen-1212-01-ezreal"],
        741_000,
    );
}
