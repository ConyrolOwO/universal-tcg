use super::*;

#[test]
#[ignore = "requires the signed 502 V136 candidate at TCG_RIFTBOUND_DEPLOYMENT_PACK"]
fn v136_normal_deploy_gear_enters_either_active_field_and_leaves_priority_in_main() {
    let bytes = archived();
    let pack = read_pack(&bytes).unwrap();
    assert_eq!(pack.header.snapshot_id, SNAPSHOT);
    for (slug, energy, power, names) in [
        ("blossoming-dreamroot", 2, 0, ["mind-rune", "mind-rune"]),
        ("banner-of-conquest", 1, 1, ["fury-rune", "mind-rune"]),
    ] {
        for field_index in 0..2 {
            let (mut world, zones, source) = directed(&pack, slug, false, &names);
            let destination = zones.fields[field_index];
            let destination_count = world.members(destination).unwrap().len();
            let own_base = owned(zones, A, SeatZone::Base);
            let hand = owned(zones, A, SeatZone::Hand);
            let board = Board([Some(B), None], zones);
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
            let choice = DeploymentChoice {
                actor: A,
                source,
                destination,
                accelerate: false,
            };
            let options = deployments.options(&context, &priority, A);
            assert_eq!(
                options
                    .iter()
                    .filter(|option| option.choice.source == source)
                    .map(|option| (
                        option.choice.destination,
                        option.kind,
                        option.timing,
                        option.energy,
                        option.power
                    ))
                    .collect::<Vec<_>>(),
                zones
                    .fields
                    .map(|site| (site, DeploymentKind::Gear, Timing::Main, energy, power)),
            );
            for illegal in [
                own_base,
                owned(zones, B, SeatZone::Base),
                zones.concealed[0],
            ] {
                assert!(matches!(
                    deployments.quote(
                        &mut context,
                        &priority,
                        DeploymentChoice {
                            destination: illegal,
                            ..choice
                        }
                    ),
                    Err(DeploymentError::InvalidDestination),
                ));
            }
            assert_eq!(context.world.locate(source.entity).unwrap().zone, hand);
            let quote = deployments.quote(&mut context, &priority, choice).unwrap();
            assert_eq!(quote.spent_amount(A, runes.energy()), energy);
            assert_eq!(quote.spent_amount(A, runes.power(RuneDomain::Fury)), power);
            let id = deployments
                .announce(&mut context, &mut priority, choice)
                .unwrap();
            assert_eq!(priority.window(), Window::ReadyToResolve(id));
            assert!(priority.showdown().is_none());
            priority.begin_resolution(id).unwrap();
            let item = &priority.chain()[0].payload;
            let entered = deployments
                .finish_entry(&mut context, &priority, id, item)
                .unwrap();
            assert_eq!(
                (
                    entered.object.entity,
                    entered.orientation,
                    entered.destination
                ),
                (source.entity, READY, destination)
            );
            assert_eq!(
                context.world.members(destination).unwrap().len(),
                destination_count + 1
            );
            assert_eq!(
                context
                    .world
                    .resolve_entity(entered.object)
                    .unwrap()
                    .controller,
                A
            );
            assert_eq!(
                context.world.locate(entered.object.entity).unwrap().zone,
                destination
            );
            priority.finish_resolution(id).unwrap();
            assert_eq!(priority.finish_cleanup(id).unwrap(), Window::Main(A));
            assert!(priority.showdown().is_none());
        }
    }
}
