use super::*;
use crate::{
    ballots::SPELL_CONCEALED,
    resources::{PowerRequirement, RuneDomain, printed_box},
    spells::{ORDERED_DEFLECT_COMPONENT, SpellOrigin, SpellTargetResponse},
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
);

fn routes(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

fn advance_turn(duel: &mut Duel<'_, Xoshiro256PlusPlus>, ending: SeatId) {
    duel.begin_ending(ending).unwrap();
    duel.finish_ending().unwrap();
    duel.awaken(false).unwrap();
    duel.finish_beginning().unwrap();
    duel.channel(duel.turn.base_channel_limit(), 0).unwrap();
    duel.draw_for_turn().unwrap();
    duel.finish_draw().unwrap();
}

fn occupy(duel: &mut Duel<'_, Xoshiro256PlusPlus>, actor: SeatId, index: usize) -> EntityRef {
    let site = duel.zones().fields[index];
    let unit = place(duel, "riftbound:watchful-sentry", actor, site);
    duel.fields[index].controller = Some(actor);
    duel.sync_site_controllers();
    unit
}

fn cover(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    actor: SeatId,
    card: &str,
    site: ZoneId,
) -> crate::hidden::HideReceipt {
    let hand = duel.zones().owned(actor, SeatZone::Hand).unwrap();
    let source = place(duel, card, actor, hand);
    let mind = duel.rules.runes.power(RuneDomain::Mind);
    duel.resources.set(actor, mind, 1).unwrap();
    duel.hide(crate::hidden::HideChoice {
        actor,
        source,
        site,
    })
    .unwrap()
}

fn resolve_spell(duel: &mut Duel<'_, Xoshiro256PlusPlus>, actor: SeatId, item: ChainId) -> Window {
    let other = if actor == A { B } else { A };
    assert_eq!(submit_pass(duel, actor), Window::SpellPriority(other));
    assert_eq!(submit_pass(duel, other), Window::ReadyToResolve(item));
    let done = ChainProgress::CleaningUp {
        id: item,
        entered: None,
    };
    let first = duel
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    if first != done {
        assert_eq!(first, ChainProgress::Effect(Progress::Running));
        assert_eq!(duel.advance_effect(80).unwrap(), done);
    }
    duel.finish_chain_cleanup(item).unwrap()
}

fn funds(duel: &mut Duel<'_, Xoshiro256PlusPlus>, actor: SeatId, source: EntityRef) {
    let definition = duel.world().resolve_entity(source).unwrap().definition;
    let cost = printed_box(duel.pack, definition).unwrap();
    duel.resources
        .set(actor, duel.rules.runes.energy(), cost.energy)
        .unwrap();
    if let PowerRequirement::OneOf { amount, domains } = cost.power {
        duel.resources
            .set(actor, duel.rules.runes.power(domains[0]), amount)
            .unwrap();
    }
}

#[test]
#[ignore = "requires signed V136 Momentary Companion at TCG_RIFTBOUND_V136_PACK"]
fn v136_off_turn_momentary_companion_expires_without_granting_its_next_incarnation() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(
        &pack,
        include_str!(
            "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
        ),
    );
    let zones = duel.zones();
    let site = zones.fields[0];
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let trash = zones.owned(A, SeatZone::Trash).unwrap();
    let temporary = pack_symbol(pack.body, "keyword", "Temporary").unwrap();
    occupy(&mut duel, A, 0);
    let hidden = cover(&mut duel, A, "riftbound:momentary-companion", site)
        .record
        .source;
    advance_turn(&mut duel, A);
    let reaction = place(
        &mut duel,
        "riftbound:discipline",
        B,
        zones.owned(B, SeatZone::Hand).unwrap(),
    );
    let friend = place(
        &mut duel,
        "riftbound:watchful-sentry",
        B,
        zones.owned(B, SeatZone::Base).unwrap(),
    );
    funds(&mut duel, B, reaction);
    let lower = duel
        .cast(SpellChoice {
            actor: B,
            source: reaction,
            targets: &[vec![friend]],
            chain_target: None,
        })
        .unwrap();
    assert_eq!(submit_pass(&mut duel, B), Window::SpellPriority(A));
    let [option]: [crate::hidden::HiddenUnitOption; 1] =
        duel.discover_revealed_units(A).try_into().unwrap();
    assert_eq!(option.choice.source, hidden);
    let reveal = duel.reveal_unit(option).unwrap();
    assert_eq!(
        duel.turn.priority().window(),
        Window::ReadyToResolve(reveal.chain)
    );
    let ChainProgress::CleaningUp {
        entered: Some(entered),
        ..
    } = duel
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap()
    else {
        panic!("the revealed Companion must enter");
    };
    assert_eq!(
        duel.view().has_keyword(entered.object, temporary),
        Some(false)
    );
    let place_trigger = |duel: &mut Duel<'_, Xoshiro256PlusPlus>| {
        assert_eq!(duel.pending_triggers().len(), 1);
        assert_eq!(duel.pending_triggers()[0].donor, entered.object);
        duel.begin_trigger_placement().unwrap();
        let chain = duel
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
        let Window::SpellPriority(actor) = duel.finish_trigger_placement().unwrap() else {
            panic!("the Companion trigger must open a response window");
        };
        resolve_spell(duel, actor, chain)
    };
    let Window::SpellPriority(actor) = place_trigger(&mut duel) else {
        panic!("the lower spell still awaits resolution");
    };
    assert_eq!(
        duel.view().has_keyword(entered.object, temporary),
        Some(true)
    );

    let mut returned = duel.clone();
    let in_hand = crate::combat_apply::move_to(
        &mut returned.entry.world,
        entered.object,
        hand,
        IncarnationChange::Advance,
    )
    .unwrap();
    let replayed = crate::combat_apply::move_to(
        &mut returned.entry.world,
        in_hand,
        base,
        IncarnationChange::Advance,
    )
    .unwrap();
    assert_ne!(entered.object, replayed);
    assert_eq!(
        returned.view().has_keyword(replayed, temporary),
        Some(false)
    );

    assert_eq!(resolve_spell(&mut duel, actor, lower), Window::Main(B));
    duel.begin_ending(B).unwrap();
    duel.finish_ending().unwrap();
    duel.awaken(false).unwrap();
    assert_eq!(duel.capture_beginning().unwrap(), 1);
    place_trigger(&mut duel);
    let departed = duel.world().bind_entity(entered.object.entity).unwrap();
    assert_eq!(duel.entity_zone(departed), Some(trash));
    assert_eq!(duel.view().has_keyword(departed, temporary), Some(false));
}

#[test]
#[ignore = "requires the signed V136 Hidden Blade at TCG_RIFTBOUND_V136_PACK"]
fn v136_abandoning_a_site_sends_its_hidden_card_to_the_owners_trash() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(
        &pack,
        include_str!(
            "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
        ),
    );
    let site = duel.zones().fields[0];
    let holder = occupy(&mut duel, A, 0);
    let hidden = cover(&mut duel, A, "riftbound:hidden-blade", site)
        .record
        .source;
    let base = duel.zones().owned(A, SeatZone::Base).unwrap();
    let trash = duel.zones().owned(A, SeatZone::Trash).unwrap();
    let mut movement = duel
        .prepare_move(
            MoveCommand {
                actor: A,
                destination: base,
            },
            routes,
        )
        .unwrap();
    let index = movement
        .candidates()
        .iter()
        .position(|candidate| candidate.unit == holder)
        .unwrap();
    let options = [u16::try_from(index).unwrap()];
    assert!(matches!(
        duel.commit_move(&mut movement, &options, routes).unwrap(),
        MoveCommit::Applied(_)
    ));
    let revealed = duel.world().bind_entity(hidden.entity).unwrap();
    assert_ne!(revealed, hidden);
    assert_eq!(duel.entity_zone(revealed), Some(trash));
    assert_eq!(
        duel.world().resolve_entity(revealed).unwrap().orientation,
        READY
    );
    assert_eq!(duel.battlefield_control()[0].controller, None);
    assert_eq!(duel.observe(B).unwrap().hidden_backs().count(), 0);
    assert!(matches!(
        duel.commit_move(&mut movement, &options, routes).unwrap(),
        MoveCommit::Replayed(_)
    ));
    assert_eq!(duel.world().bind_entity(hidden.entity), Some(revealed));
}

#[test]
#[ignore = "requires the signed V136 Hidden Blade, Pouty Poro and Flash at TCG_RIFTBOUND_V136_PACK"]
fn v136_hidden_blade_reveal_pays_deflect_and_rechecks_the_original_battlefield() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    for (flash, other_field) in [(false, false), (true, false), (false, true)] {
        let mut duel = setup_duel_without_abandoned_hall(
            &pack,
            include_str!(
                "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
            ),
        );
        let zones = duel.zones();
        let site = zones.fields[0];
        let hidden = zones.concealed[0];
        let chain = zones.owned(A, SeatZone::Chain).unwrap();
        let rune_deck = zones.owned(A, SeatZone::RuneDeck).unwrap();
        let runes = zones.owned(A, SeatZone::Runes).unwrap();
        let base = zones.owned(B, SeatZone::Base).unwrap();
        let b_deck = zones.owned(B, SeatZone::Deck).unwrap();
        let b_hand = zones.owned(B, SeatZone::Hand).unwrap();
        let holder = occupy(&mut duel, A, 0);
        let cover = cover(&mut duel, A, "riftbound:hidden-blade", site);
        let source = cover.record.source;
        duel.open_priority(routes, &[]).unwrap();
        assert!(
            !duel
                .observe(A)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .any(|action| {
                    action.kind == PriorityActionKind::PlaySpell as u16
                        && action.flags & SPELL_CONCEALED != 0
                })
        );

        advance_turn(&mut duel, A);
        advance_turn(&mut duel, B);
        let poro = place(&mut duel, "riftbound:pouty-poro", B, site);
        place(&mut duel, "riftbound:veteran-poro", B, zones.fields[1]);
        for rune in duel.world().members(runes).unwrap().to_vec() {
            let slot = duel.world().members(rune_deck).unwrap().len() as u16;
            duel.entry
                .world
                .move_entity(
                    rune,
                    Location {
                        zone: rune_deck,
                        slot,
                    },
                    IncarnationChange::Advance,
                )
                .unwrap();
        }
        let fee = place(&mut duel, "riftbound:mind-rune", A, runes);
        for domain in RuneDomain::ALL {
            duel.resources
                .set(A, duel.rules.runes.power(domain), 0)
                .unwrap();
        }
        duel.resources.set(A, duel.rules.runes.energy(), 0).unwrap();
        let PriorityPrompt::Choice { request, actor: A } = duel.open_priority(routes, &[]).unwrap()
        else {
            panic!("the controller should have Main priority");
        };
        let view = duel.observe(A).unwrap();
        let hidden_handle = view.cards_in(hidden).unwrap()[0].handle;
        let (option, action) = view
            .candidates()
            .unwrap()
            .iter()
            .enumerate()
            .find(|(_, action)| {
                action.kind == PriorityActionKind::PlaySpell as u16
                    && action.subject == Some(hidden_handle)
            })
            .unwrap();
        assert_eq!(action.flags, 2 | SPELL_CONCEALED);
        assert_eq!(action.aux, u16::from(site.0));
        let cost = view.priority_cost(action.cost_ref).unwrap();
        assert_eq!((cost.energy, cost.power), (0, 0));
        assert!(duel.observe(B).unwrap().candidates().is_none());
        assert!(
            duel.observe(B)
                .unwrap()
                .cards_in(hidden)
                .unwrap()
                .is_empty()
        );

        let response = PriorityResponse {
            request,
            option: option as u16,
        };
        assert!(duel.submit_priority(B, response, routes).is_err());
        let PrioritySubmission::SpellTarget(request) =
            duel.submit_priority(A, response, routes).unwrap()
        else {
            panic!("the ordinary target ballot should precede reveal");
        };
        assert!(duel.observe(B).unwrap().hidden_backs().next().is_some());
        assert!(duel.observe(B).unwrap().cards_in(chain).unwrap().is_empty());
        let view = duel.observe(A).unwrap();
        let options: Vec<_> = view
            .candidates()
            .unwrap()
            .iter()
            .map(|action| {
                let target = duel.entry.observers[0]
                    .resolve_handle(duel.world(), action.subject.unwrap())
                    .unwrap();
                (target, action.cost_ref)
            })
            .collect();
        assert_eq!(options, [(holder, 0), (poro, 1)]);
        let answer = || SpellTargetResponse {
            request,
            options: &[1],
        };
        assert!(duel.submit_spell_target(B, answer()).is_err());
        assert!(duel.is_live(source));
        assert_eq!(duel.world().locate(fee.entity).unwrap().zone, runes);
        let item = duel.submit_spell_target(A, answer()).unwrap();
        assert!(duel.submit_spell_target(A, answer()).is_err());
        assert!(!duel.is_live(source));
        assert!(duel.observe(B).unwrap().hidden_backs().next().is_none());
        assert_eq!(duel.observe(B).unwrap().cards_in(chain).unwrap().len(), 1);
        assert_eq!(duel.turn.priority().window(), Window::SpellPriority(A));
        let Item::Spell(cast) = &duel.turn.priority().chain()[0].payload else {
            unreachable!()
        };
        assert_eq!(
            cast.origin(),
            SpellOrigin::Concealed {
                site,
                private_zone: hidden
            }
        );
        assert_eq!(cast.paid.source.entity, source.entity);
        assert_eq!(
            cast.paid.receipt.component_count(ORDERED_DEFLECT_COMPONENT),
            1
        );
        assert_eq!(
            cast.paid.receipt.spent_amount(A, duel.rules.runes.energy()),
            0
        );
        assert_eq!(duel.world().locate(fee.entity).unwrap().zone, rune_deck);

        if flash {
            assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
            let reply = place(&mut duel, "riftbound:flash", B, b_hand);
            funds(&mut duel, B, reply);
            let response = duel
                .cast(SpellChoice {
                    actor: B,
                    source: reply,
                    targets: &[vec![poro]],
                    chain_target: None,
                })
                .unwrap();
            assert_eq!(
                resolve_spell(&mut duel, B, response),
                Window::SpellPriority(A)
            );
            assert!(
                duel.is_live(poro),
                "Flash preserves this board entity reference"
            );
            assert_eq!(duel.world().locate(poro.entity).unwrap().zone, base);
        }
        if other_field {
            // Isolate the locked location check with a target that still
            // qualifies for the archive's generic battlefield filter.
            let zone = zones.fields[1];
            let slot = duel.world().members(zone).unwrap().len() as u16;
            duel.entry
                .world
                .move_entity(
                    poro.entity,
                    Location { zone, slot },
                    IncarnationChange::Preserve,
                )
                .unwrap();
            assert!(duel.is_live(poro));
        }
        let escaped = flash || other_field;
        let deck_before = duel.world().members(b_deck).unwrap().len();
        let hand_before = duel.world().members(b_hand).unwrap().len();
        assert_eq!(resolve_spell(&mut duel, A, item), Window::Main(A));
        assert_eq!(
            duel.world().members(b_deck).unwrap().len(),
            deck_before - if escaped { 0 } else { 2 }
        );
        assert_eq!(
            duel.world().members(b_hand).unwrap().len(),
            hand_before + if escaped { 0 } else { 2 }
        );
        let destination = if flash {
            base
        } else if other_field {
            zones.fields[1]
        } else {
            zones.owned(B, SeatZone::Trash).unwrap()
        };
        assert_eq!(duel.world().locate(poro.entity).unwrap().zone, destination);
        assert_eq!(duel.world().locate(fee.entity).unwrap().zone, rune_deck);
    }
}

#[test]
#[ignore = "requires signed V136 Hidden Blade and Zhonya's Hourglass at TCG_RIFTBOUND_V136_PACK"]
fn v136_hidden_hourglass_enters_its_site_and_recalls_before_the_lower_blade() {
    use crate::ballots::{GEAR_CONCEALED, GEAR_REACTION};

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, DECK);
    let zones = duel.zones();
    let a_site = zones.fields[0];
    let b_site = zones.fields[1];
    let b_hidden = zones.concealed[1];
    let b_base = zones.owned(B, SeatZone::Base).unwrap();
    let b_chain = zones.owned(B, SeatZone::Chain).unwrap();
    let b_trash = zones.owned(B, SeatZone::Trash).unwrap();
    let b_hand = zones.owned(B, SeatZone::Hand).unwrap();

    occupy(&mut duel, A, 0);
    let blade = cover(&mut duel, A, "riftbound:hidden-blade", a_site)
        .record
        .source;
    advance_turn(&mut duel, A);
    occupy(&mut duel, B, 1);
    // Frozen V136 bans Hourglass in deck registration. The directed board
    // uses its genuine signed definition from outside the submitted list.
    let cover = cover(&mut duel, B, "riftbound:zhonya-s-hourglass", b_site);
    let hourglass = cover.record.source;
    let original_back = duel
        .observe(A)
        .unwrap()
        .hidden_backs()
        .next()
        .unwrap()
        .handle;
    advance_turn(&mut duel, B);
    let borrowed = place(&mut duel, "riftbound:harnessed-dragon", A, a_site);
    duel.entry.world.set_controller(borrowed.entity, B).unwrap();

    let PrioritySubmission::SpellTarget(request) = choose_visible_spell(&mut duel, A, blade) else {
        panic!("Hidden Blade should open a declaration before its reveal");
    };
    let index = duel
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|action| {
            duel.entry.observers[0].resolve_handle(duel.world(), action.subject.unwrap())
                == Some(borrowed)
        })
        .unwrap();
    let lower = duel
        .submit_spell_target(
            A,
            SpellTargetResponse {
                request,
                options: &[index as u16],
            },
        )
        .unwrap();
    assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
    let PriorityPrompt::Choice { request, actor: B } = duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("Hourglass should be offered in the response window");
    };
    let view = duel.observe(B).unwrap();
    let handle = view.cards_in(b_hidden).unwrap()[0].handle;
    let (option, action) = view
        .candidates()
        .unwrap()
        .iter()
        .enumerate()
        .find(|(_, action)| {
            action.kind == PriorityActionKind::PlayGear as u16 && action.subject == Some(handle)
        })
        .unwrap();
    assert_eq!(action.flags, GEAR_REACTION | GEAR_CONCEALED);
    assert_eq!(action.aux, u16::from(b_site.0));
    let cost = view.priority_cost(action.cost_ref).unwrap();
    assert_eq!((cost.energy, cost.power), (0, 0));
    assert!(duel.observe(A).unwrap().candidates().is_none());
    assert!(
        duel.observe(A)
            .unwrap()
            .cards_in(b_hidden)
            .unwrap()
            .is_empty()
    );
    let answer = PriorityResponse {
        request,
        option: option as u16,
    };
    assert!(duel.submit_priority(A, answer, routes).is_err());
    let PrioritySubmission::RevealGear(revealed) = duel.submit_priority(B, answer, routes).unwrap()
    else {
        panic!(
            "the legal hidden Gear should finalize without targets or another priority response"
        );
    };
    assert!(duel.submit_priority(B, answer, routes).is_err());
    assert_eq!(revealed.record, cover.record);
    assert_eq!(revealed.opponent_back, original_back);
    let upper = revealed.chain;
    assert_eq!(duel.turn.priority().window(), Window::ReadyToResolve(upper));
    assert_eq!(
        duel.open_priority(routes, &[]).unwrap(),
        PriorityPrompt::Wait(Window::ReadyToResolve(upper))
    );
    assert_eq!(duel.world().locate(hourglass.entity).unwrap().zone, b_chain);
    assert!(!duel.is_live(hourglass));
    assert!(duel.observe(A).unwrap().hidden_backs().next().is_none());
    assert_eq!(duel.turn.priority().chain()[0].id, lower);
    let ChainProgress::CleaningUp {
        id,
        entered: Some(entered),
    } = duel
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap()
    else {
        panic!("the Gear must enter directly from the resolving Chain");
    };
    assert_eq!(id, upper);
    assert_eq!((entered.from, entered.destination), (b_chain, b_site));
    assert_eq!(entered.kind, crate::deployment::DeploymentKind::Gear);
    assert_eq!(entered.orientation, READY);
    assert_eq!(entered.object.entity, hourglass.entity);
    assert!(
        duel.is_live(entered.object),
        "recall is a board-to-board move of the same Gear"
    );
    assert_eq!(duel.world().locate(hourglass.entity).unwrap().zone, b_base);
    assert_eq!(
        duel.finish_chain_cleanup(upper).unwrap(),
        Window::SpellPriority(A)
    );
    assert_eq!(duel.turn.priority().chain()[0].id, lower);

    let hand_before = duel.world().members(b_hand).unwrap().len();
    assert_eq!(resolve_spell(&mut duel, A, lower), Window::Main(A));
    let saved = duel.world().resolve_entity(borrowed).unwrap();
    assert_eq!(
        (saved.owner, saved.controller, saved.orientation),
        (A, B, crate::turn::EXHAUSTED)
    );
    assert_eq!(duel.world().locate(borrowed.entity).unwrap().zone, b_base);
    assert_eq!(duel.world().locate(hourglass.entity).unwrap().zone, b_trash);
    if let Some(deaths) = pack_symbol(pack.body, "metric", "turn_friendly_deaths") {
        assert_eq!(duel.turn.history().player_metric(A, deaths), Some(0));
        assert_eq!(duel.turn.history().player_metric(B, deaths), Some(1));
    }
    assert_eq!(duel.world().members(b_hand).unwrap().len(), hand_before + 2);
}

#[test]
#[ignore = "requires signed V136 Consult the Past at TCG_RIFTBOUND_V136_PACK"]
fn v136_targetless_hidden_spell_finalizes_without_a_target_ballot() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, DECK);
    let zones = duel.zones();
    let site = zones.fields[0];
    occupy(&mut duel, A, 0);
    let source = cover(&mut duel, A, "riftbound:consult-the-past", site)
        .record
        .source;
    advance_turn(&mut duel, A);
    advance_turn(&mut duel, B);
    for domain in RuneDomain::ALL {
        duel.resources
            .set(A, duel.rules.runes.power(domain), 0)
            .unwrap();
    }
    duel.resources.set(A, duel.rules.runes.energy(), 0).unwrap();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let before = duel.world().members(hand).unwrap().len();
    let PrioritySubmission::Spell(item) = choose_visible_spell(&mut duel, A, source) else {
        panic!("the signed targetless spell should reveal immediately");
    };
    assert!(duel.observe(B).unwrap().hidden_backs().next().is_none());
    assert_eq!(resolve_spell(&mut duel, A, item), Window::Main(A));
    assert_eq!(duel.world().members(hand).unwrap().len(), before + 2);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn batch4_breacher_can_accelerate_a_free_hidden_reveal_at_its_site() {
    use super::batch4_burrow::{BREACHER, Session, choose, funded, next, settle, zone};
    use crate::ballots::{ACCELERATE, REVEALED_UNIT};
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = funded(&pack, 0, 0, 0);
    let site = duel.zones().fields[0];
    occupy(&mut duel, A, 0);
    let hidden = cover(&mut duel, A, "riftbound:momentary-companion", site)
        .record
        .source;
    advance_turn(&mut duel, A);
    advance_turn(&mut duel, B);
    let base = zone(&duel, SeatZone::Base);
    place(&mut duel, BREACHER, A, base);
    let energy = duel.rules.runes.energy();
    let chaos = duel.rules.runes.power(RuneDomain::Chaos);
    duel.resources.set(A, energy, 1).unwrap();
    duel.resources.set(A, chaos, 1).unwrap();
    let mut session = Session::new(duel);
    next(&mut session);
    let handle = public_projection_tests::handle(session.duel(), A, hidden);
    let reveal = |a: &CandidateAction| {
        a.kind == PriorityActionKind::PlayUnit as u16 && a.subject == Some(handle)
    };
    assert!(
        session
            .observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .any(|a| reveal(a) && a.flags == REVEALED_UNIT)
    );
    choose(&mut session, |a| {
        reveal(a) && a.flags == REVEALED_UNIT | ACCELERATE
    });
    settle(&mut session);
    let duel = session.duel();
    let entered = duel.world().bind_entity(hidden.entity).unwrap();
    assert_eq!(duel.entity_zone(entered), Some(site));
    assert_eq!(
        duel.world().resolve_entity(entered).unwrap().orientation,
        READY
    );
    assert_eq!(duel.resources.amount(A, energy).unwrap(), 0);
    assert_eq!(duel.resources.amount(A, chaos).unwrap(), 0);
}
