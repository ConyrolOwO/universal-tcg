use super::*;

#[test]
#[ignore = "requires the signed V136 518+ candidate at TCG_RIFTBOUND_DEPLOYMENT_PACK"]
fn v136_patched_porobot_is_played_as_a_unit_and_keeps_both_printed_types() {
    let bytes = archived();
    let pack = read_pack(&bytes).unwrap();
    let (mut world, zones, source) =
        directed(&pack, "patched-porobot", false, &["mind-rune", "mind-rune"]);
    let board = Board([Some(A), Some(B)], zones);
    let runes = RuneRules::read(&pack, zones).unwrap();
    let deployments = Deployments::from_pack(pack.body, zones).unwrap();
    let mut priority = Priority::<AnnouncedDeployment>::new(A).unwrap();
    let mut pools = ResourcePools::default();
    let mut context = DeploymentContext {
        world: &mut world,
        pools: &mut pools,
        runes: &runes,
        board: &board,
    };
    let base = owned(zones, A, SeatZone::Base);
    let options: Vec<_> = deployments
        .options(&context, &priority, A)
        .into_iter()
        .filter(|option| option.choice.source == source)
        .collect();
    assert_eq!(options.len(), 2);
    assert_eq!(options[0].choice.destination, base);
    assert_eq!(options[1].choice.destination, zones.fields[0]);
    assert!(options.iter().all(|option| {
        option.kind == DeploymentKind::Unit && option.energy == 2 && option.power == 0
    }));
    let id = deployments
        .announce(&mut context, &mut priority, options[0].choice)
        .unwrap();
    priority.begin_resolution(id).unwrap();
    let entered = deployments
        .finish_entry(&mut context, &priority, id, &priority.chain()[0].payload)
        .unwrap();
    assert_eq!(
        (entered.object.entity, entered.orientation),
        (source.entity, EXHAUSTED)
    );
    let definition = &pack.body.cards[usize::try_from(entered.definition.0).unwrap()];
    for card_type in ["unit", "gear"] {
        let kind = pack_symbol(pack.body, "card_type", card_type).unwrap();
        assert!(has_type(definition, kind));
    }
}
