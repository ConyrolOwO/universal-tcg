use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
);

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_FORGE_PACK"]
fn forge_grants_current_controllers_legend_two_targets_and_keeps_the_paid_pair() {
    let source = "riftbound:forge-of-the-fluft";
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_TOURNAMENT_FORGE_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    for (existing, lose_control, lose_host) in [
        (None, false, false),
        (Some(false), false, false),
        (Some(true), false, false),
        (None, true, false),
        (None, false, true),
    ] {
        let mut game = setup_duel(&pack, &DECK.replace("riftbound:ornn-s-forge", source));
        let forge = game
            .battlefield_sources()
            .find(|site| {
                let definition = &game.pack.cards[site.definition.0 as usize];
                game.pack.strings[definition.card_id.to_native() as usize].as_str() == source
            })
            .unwrap();
        let site = forge.site;
        let field = game
            .fields
            .iter()
            .position(|entry| entry.site == site)
            .unwrap();
        let base = game.zones().owned(A, SeatZone::Base).unwrap();
        let foe_base = game.zones().owned(B, SeatZone::Base).unwrap();
        let legend_zone = game.zones().owned(A, SeatZone::Legend).unwrap();
        let legend = game
            .world()
            .bind_entity(game.world().members(legend_zone).unwrap()[0])
            .unwrap();
        let host = place(&mut game, "riftbound:veteran-poro", A, site);
        let previous = place(&mut game, "riftbound:veteran-poro", A, base);
        let hostile = place(&mut game, "riftbound:veteran-poro", B, foe_base);
        let gear_zone = if existing == Some(true) { site } else { base };
        let gear = place(&mut game, "riftbound:long-sword", A, gear_zone);
        let hostile_equipment = place(&mut game, "riftbound:long-sword", B, foe_base);
        let non_equipment = place(&mut game, "riftbound:pack-of-wonders", A, base);
        game.entry
            .world
            .set_orientation(gear.entity, crate::turn::EXHAUSTED)
            .unwrap();
        let attached = pack_symbol(game.pack, "relation", "attached").unwrap();
        if let Some(same) = existing {
            game.facts
                .set_relation(attached, gear, if same { host } else { previous }, true);
        }
        assert!(game.discover_granted_equipment(A).unwrap().is_empty());
        game.fields[field].controller = Some(A);
        game.sync_site_controllers();
        let [choice] = game
            .discover_granted_equipment(A)
            .unwrap()
            .try_into()
            .unwrap();
        assert_eq!(choice.source, legend);
        let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
        let PriorityPrompt::Choice { request, actor: A } = game.open_priority(routes, &[]).unwrap()
        else {
            panic!("main activation request");
        };
        let option = game
            .observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|candidate| {
                candidate.kind == PriorityActionKind::ActivateGear as u16
                    && candidate.aux == choice.slot
                    && candidate.subject.and_then(|handle| {
                        game.entry.observers[0].resolve_handle(game.world(), handle)
                    }) == Some(legend)
            })
            .unwrap()
            .try_into()
            .unwrap();
        let PrioritySubmission::GrantedAttachment(request) = game
            .submit_priority(A, PriorityResponse { request, option }, routes)
            .unwrap()
        else {
            panic!("choose a friendly Unit");
        };
        assert_eq!(
            game.observe(A).unwrap().granted_attachment_request(),
            Some((request, false))
        );
        assert_eq!(game.observe(B).unwrap().granted_attachment_request(), None);
        assert!(candidate(&game, hostile).is_none());
        let option = candidate(&game, host).unwrap();
        let PrioritySubmission::GrantedAttachment(selection) = game
            .submit_granted_attachment(A, PriorityResponse { request, option })
            .unwrap()
        else {
            panic!("choose friendly Equipment after the Unit");
        };
        assert_eq!(
            game.world().resolve_entity(legend).unwrap().orientation,
            READY
        );
        assert_eq!(
            game.observe(A).unwrap().granted_attachment_request(),
            Some((selection, true))
        );
        assert!(candidate(&game, hostile_equipment).is_none());
        assert!(candidate(&game, non_equipment).is_none());
        let option = candidate(&game, gear).unwrap();
        assert!(
            game.submit_granted_attachment(A, PriorityResponse { request, option })
                .is_err()
        );
        let PrioritySubmission::Activation(id) = game
            .submit_granted_attachment(
                A,
                PriorityResponse {
                    request: selection,
                    option,
                },
            )
            .unwrap()
        else {
            panic!("the actual Legend pays at finalization");
        };
        game.rebuild_observers(None).unwrap();
        let chain = game.observe(B).unwrap().public_chain_items();
        let activation = chain.last().unwrap();
        let handle = |object| super::public_projection_tests::handle(&game, B, object);
        assert_eq!(activation.chain_id, id);
        assert_eq!(activation.kind, PublicChainItemKind::Activation);
        assert_eq!(activation.source_handle, Some(handle(legend)));
        assert_eq!(activation.declared_card_def, Some(forge.definition));
        assert_eq!(activation.target_handles, [handle(host), handle(gear)]);
        assert_ne!(
            game.world().resolve_entity(legend).unwrap().orientation,
            READY
        );
        if lose_control {
            game.fields[field].controller = Some(B);
            game.sync_site_controllers();
        }
        if lose_host {
            let hand = game.zones().owned(A, SeatZone::Hand).unwrap();
            crate::combat_apply::move_to(
                &mut game.entry.world,
                host,
                hand,
                IncarnationChange::Advance,
            )
            .unwrap();
        }
        assert_eq!(submit_pass(&mut game, A), Window::SpellPriority(B));
        assert_eq!(submit_pass(&mut game, B), Window::ReadyToResolve(id));
        let fizzle = FizzlePolicy::KeepIndependentEffects;
        if !lose_host {
            assert_eq!(
                game.begin_chain_resolution(fizzle).unwrap(),
                ChainProgress::Effect(Progress::Running)
            );
            assert_eq!(
                game.advance_effect(64).unwrap(),
                ChainProgress::CleaningUp { id, entered: None }
            );
        } else {
            assert_eq!(
                game.begin_chain_resolution(fizzle).unwrap(),
                ChainProgress::CleaningUp { id, entered: None }
            );
        }
        game.finish_chain_cleanup(id).unwrap();
        assert_eq!(
            game.world().resolve_entity(gear).unwrap().orientation,
            crate::turn::EXHAUSTED
        );
        assert_eq!(
            game.facts.relation_target(attached, gear),
            (!lose_host).then_some(host)
        );
        assert_eq!(
            game.entity_zone(gear),
            Some(if lose_host { base } else { site })
        );
        assert_eq!(
            game.facts.attached_this_turn.contains(&gear),
            existing != Some(true) && !lose_host
        );
    }
}

fn candidate(game: &Duel<'_, Xoshiro256PlusPlus>, entity: EntityRef) -> Option<u16> {
    game.observe(A)
        .unwrap()
        .candidates()?
        .iter()
        .position(|candidate| {
            candidate
                .subject
                .and_then(|handle| game.entry.observers[0].resolve_handle(game.world(), handle))
                == Some(entity)
        })
        .map(|index| index.try_into().unwrap())
}
