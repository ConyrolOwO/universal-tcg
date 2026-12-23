use crate::{
    resources::RuneDomain, spells::SpellTargetResponse,
    triggers::target_ballot::TriggerTargetResponse,
};

use super::*;

type Game<'p> = Duel<'p, Xoshiro256PlusPlus>;
const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/manila-15.json"
);
const FIZZLE: FizzlePolicy = FizzlePolicy::KeepIndependentEffects;

fn bytes() -> Vec<u8> {
    fs::read(std::env::var_os("TCG_RIFTBOUND_TOURNAMENT_REFLECTION_PACK").unwrap()).unwrap()
}

fn zone(game: &Game<'_>, seat: SeatId, kind: SeatZone) -> ZoneId {
    game.zones().owned(seat, kind).unwrap()
}

fn place_in_hand(game: &mut Game<'_>, card: &str) -> EntityRef {
    let hand = zone(game, A, SeatZone::Hand);
    place(game, card, A, hand)
}

fn target_index(game: &Game<'_>, target: EntityRef) -> Option<u16> {
    game.observe(A)
        .unwrap()
        .candidates()?
        .iter()
        .position(|action| {
            action
                .subject
                .and_then(|handle| game.entry.observers[0].resolve_handle(game.world(), handle))
                == Some(target)
        })
        .map(|index| index.try_into().unwrap())
}

fn resolve(game: &mut Game<'_>, id: ChainId) {
    assert_eq!(submit_pass(game, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(game, B), Window::ReadyToResolve(id));
    assert_eq!(
        game.begin_chain_resolution(FIZZLE).unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
    assert_eq!(
        game.advance_effect(80).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
}

fn enter_copy(game: &mut Game<'_>, producer: ChainId) -> EntityRef {
    let Window::ReadyToResolve(token) = game.finish_chain_cleanup(producer).unwrap() else {
        panic!("Reflection plays before its reflexive copy trigger");
    };
    let ChainProgress::CleaningUp {
        entered: Some(entered),
        ..
    } = game.begin_chain_resolution(FIZZLE).unwrap()
    else {
        panic!("token enters ready");
    };
    assert_eq!(game.turn.priority().window(), Window::CleaningUp(token));
    assert_eq!(
        game.world()
            .resolve_entity(entered.object)
            .unwrap()
            .orientation,
        READY
    );
    entered.object
}

fn card<'p>(game: &Game<'p>, entity: EntityRef) -> &'p str {
    let definition = game.world().resolve_entity(entity).unwrap().definition;
    game.pack.strings[game.pack.cards[definition.0 as usize].card_id.to_native() as usize].as_str()
}

fn choose_spell(game: &mut Game<'_>, source: EntityRef, target: EntityRef) -> ChainId {
    let PrioritySubmission::SpellTarget(request) = choose_visible_spell(game, A, source) else {
        panic!("declared target before the spell");
    };
    let option = target_index(game, target).unwrap();
    game.submit_spell_target(
        A,
        SpellTargetResponse {
            request,
            options: &[option],
        },
    )
    .unwrap()
}

fn plain_trigger(game: &mut Game<'_>) -> ChainId {
    game.begin_trigger_placement().unwrap();
    let id = game
        .place_trigger(
            A,
            0,
            Announcement {
                accepted: true,
                targets: TargetBindings::new(),
                payment: None,
            },
        )
        .unwrap()
        .unwrap();
    game.finish_trigger_placement().unwrap();
    id
}

fn begin_next_turn(game: &mut Game<'_>, actor: SeatId) {
    game.begin_ending(actor).unwrap();
    game.finish_ending().unwrap();
    game.awaken(false).unwrap();
}

fn finish_opening_turn(game: &mut Game<'_>) {
    game.finish_beginning().unwrap();
    game.channel(0, 0).unwrap();
    game.draw_for_turn().unwrap();
    game.finish_draw().unwrap();
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_REFLECTION_PACK"]
fn mirror_image_keeps_physical_reflection_and_copies_printed_characteristics_after_priority() {
    let bytes = bytes();
    let pack = read_pack(&bytes).unwrap();
    for leave in [false, true] {
        let mut game = setup_duel_without_abandoned_hall(&pack, DECK);
        let base = zone(&game, A, SeatZone::Base);
        let hand = zone(&game, A, SeatZone::Hand);
        let site = game.zones().fields[1];
        let donor = place(&mut game, "riftbound:soaring-scout", A, site);
        let might = pack_symbol(game.pack, "stat", "might").unwrap();
        let temporary = pack_symbol(game.pack, "keyword", "Temporary").unwrap();
        let printed = game.view().derived_stat(donor, might).unwrap();
        game.resources
            .set(A, game.rules.runes.energy(), 20)
            .unwrap();
        for domain in [RuneDomain::Calm, RuneDomain::Mind, RuneDomain::Order] {
            game.resources
                .set(A, game.rules.runes.power(domain), 8)
                .unwrap();
        }
        let discipline = place_in_hand(&mut game, "riftbound:discipline");
        let boost = choose_spell(&mut game, discipline, donor);
        resolve(&mut game, boost);
        game.finish_chain_cleanup(boost).unwrap();
        assert!(game.view().derived_stat(donor, might).unwrap() > printed);

        let source = place_in_hand(&mut game, "riftbound:mirror-image");
        let play = choose_spell(&mut game, source, donor);
        resolve(&mut game, play);
        let token = enter_copy(&mut game, play);
        assert_eq!(card(&game, token), "riftbound:reflection");
        assert_eq!(game.view().derived_stat(token, might), Some(0));
        assert_eq!(game.entity_zone(token), Some(base));
        assert_eq!(game.has_keyword(token, temporary), Some(false));
        let copy = plain_trigger(&mut game);
        if leave {
            crate::combat_apply::move_to(
                &mut game.entry.world,
                donor,
                hand,
                IncarnationChange::Advance,
            )
            .unwrap();
        }
        resolve(&mut game, copy);
        game.finish_chain_cleanup(copy).unwrap();
        assert_eq!(
            card(&game, token),
            if leave {
                "riftbound:reflection"
            } else {
                "riftbound:soaring-scout"
            }
        );
        assert_eq!(
            game.view().derived_stat(token, might),
            Some(if leave { 0 } else { printed })
        );
        assert_eq!(game.has_keyword(token, temporary), Some(true));
        assert_eq!(
            game.world().resolve_entity(token).unwrap().orientation,
            READY
        );
        assert!(
            game.pending_triggers().is_empty(),
            "copying triggers no donor play effects"
        );

        begin_next_turn(&mut game, A);
        finish_opening_turn(&mut game);
        begin_next_turn(&mut game, B);
        game.capture_beginning().unwrap();
        let expire = plain_trigger(&mut game);
        resolve(&mut game, expire);
        assert!(game.world().bind_entity(token.entity).is_none());
        if leave {
            game.finish_chain_cleanup(expire).unwrap();
        } else {
            let runes = zone(&game, A, SeatZone::Runes);
            let before = game.world().members(runes).unwrap().len();
            let deathknell = plain_trigger(&mut game);
            resolve(&mut game, deathknell);
            game.finish_chain_cleanup(deathknell).unwrap();
            assert_eq!(game.world().members(runes).unwrap().len(), before + 1);
        }
    }
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_TOURNAMENT_REFLECTION_PACK"]
fn deceiver_pays_discard_and_exhaust_then_copies_another_unit_at_the_scored_site() {
    let bytes = bytes();
    let pack = read_pack(&bytes).unwrap();
    for (hold, decline, loss) in [
        (false, false, false),
        (false, true, false),
        (true, false, true),
    ] {
        let mut game = setup_duel_without_abandoned_hall(&pack, DECK);
        let site = game.zones().fields[0];
        let base = zone(&game, A, SeatZone::Base);
        game.fields[0].controller = Some(A);
        game.sync_site_controllers();
        let legend_zone = zone(&game, A, SeatZone::Legend);
        let legend = game
            .world()
            .bind_entity(game.world().members(legend_zone).unwrap()[0])
            .unwrap();
        assert_eq!(card(&game, legend), "riftbound:deceiver");
        let local = place(&mut game, "riftbound:veteran-poro", A, site);
        let distant = place(&mut game, "riftbound:veteran-poro", A, base);
        let fodder = place_in_hand(&mut game, "riftbound:discipline");
        if hold {
            begin_next_turn(&mut game, A);
            finish_opening_turn(&mut game);
            begin_next_turn(&mut game, B);
        }
        let kind = if hold {
            UnitScoringKind::Hold
        } else {
            UnitScoringKind::Conquer
        };
        let policy = ScorePolicy {
            threshold: THRESHOLD,
            battlefield_prevented: false,
            point_gain_prevented: false,
            replace_point_with_draw: None,
        };
        assert!(matches!(
            game.score(
                BattlefieldScore {
                    actor: A,
                    site,
                    kind
                },
                policy
            )
            .unwrap(),
            BattlefieldOutcome::Scored { .. }
        ));
        game.begin_trigger_placement().unwrap();
        let Some(PriorityPrompt::TriggerObjectFee { request, actor: A }) =
            game.open_trigger_fee(A, 0).unwrap()
        else {
            panic!("one combined discard-or-decline ballot");
        };
        assert!(game.observe(B).unwrap().candidates().is_none());
        let option = if decline {
            game.observe(A)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .position(|candidate| candidate.kind == SKIP_TRIGGER_FEE)
                .unwrap()
                .try_into()
                .unwrap()
        } else {
            target_index(&game, fodder).unwrap()
        };
        let TriggerTargetSubmission::Finished { chain, .. } = game
            .submit_trigger_object_fee(A, PriorityResponse { request, option })
            .unwrap()
        else {
            panic!("commit the signed trigger fee directly");
        };
        if decline {
            assert!(chain.is_none());
            assert_eq!(
                game.world().resolve_entity(legend).unwrap().orientation,
                READY
            );
            assert_eq!(
                game.entity_zone(fodder),
                Some(zone(&game, A, SeatZone::Hand))
            );
            continue;
        }
        assert_ne!(
            game.world().resolve_entity(legend).unwrap().orientation,
            READY
        );
        assert_eq!(
            game.world().locate(fodder.entity).unwrap().zone,
            zone(&game, A, SeatZone::Trash)
        );
        let play = chain.unwrap();
        resolve(&mut game, play);
        let token = enter_copy(&mut game, play);
        assert_eq!(card(&game, token), "riftbound:reflection");
        assert_eq!(game.entity_zone(token), Some(site));
        game.begin_trigger_placement().unwrap();
        let Some(PriorityPrompt::TriggerTarget(prompt)) = game.open_trigger_targets(A, 0).unwrap()
        else {
            panic!("Deceiver picks another Unit from the scored battlefield");
        };
        assert!(target_index(&game, token).is_none());
        assert!(target_index(&game, distant).is_none());
        let option = target_index(&game, local).unwrap();
        let TriggerTargetSubmission::Finished {
            chain: Some(copy), ..
        } = game
            .submit_trigger_target(
                A,
                TriggerTargetResponse {
                    request: prompt.request,
                    option,
                },
            )
            .unwrap()
        else {
            panic!("chosen Unit is the donor after priority");
        };
        if loss {
            crate::combat_apply::move_to(
                &mut game.entry.world,
                local,
                base,
                IncarnationChange::Preserve,
            )
            .unwrap();
        }
        resolve(&mut game, copy);
        game.finish_chain_cleanup(copy).unwrap();
        assert_eq!(
            card(&game, token),
            if loss {
                "riftbound:reflection"
            } else {
                "riftbound:veteran-poro"
            }
        );
        let temporary = pack_symbol(game.pack, "keyword", "Temporary").unwrap();
        assert_eq!(game.has_keyword(token, temporary), Some(true));
    }
}
