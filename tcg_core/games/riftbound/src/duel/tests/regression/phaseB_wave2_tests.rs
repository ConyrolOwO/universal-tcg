//! Wave 2 real-pack regression tests driven through the public session ballot.
use super::tests::public_projection_tests;
use super::*;
use crate::{
    ballots::PriorityActionKind,
    resources::RuneDomain,
    setup::{Opening, OpeningProgress, READY},
};
use std::fs;
use tcg_core::{EntityState, random::Xoshiro256PlusPlus};
use tcg_pack::{DeckSpec, read_pack};

const A: SeatId = SeatId::new(0).unwrap();
fn candidate_archive() -> tcg_pack::game_pack::PackBytes {
    let path = std::env::var_os("TCG_RIFTBOUND_V136_PACK").expect("V136 candidate pack path");
    let bytes = fs::read(path).expect("read the V136 candidate pack");
    let mut pack = tcg_pack::game_pack::PackBytes::with_capacity(bytes.len());
    pack.extend_from_slice(&bytes);
    pack
}

fn place(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    key: &str,
    owner: SeatId,
    zone: ZoneId,
) -> EntityRef {
    let index = duel
        .pack
        .cards
        .iter()
        .position(|card| duel.pack.strings[card.card_id.to_native() as usize].as_str() == key)
        .unwrap();
    let definition = CardDefId(index as u32);
    let slot = duel.entry.world.members(zone).unwrap().len() as u16;
    let id = duel
        .entry
        .world
        .add_entity(
            EntityState {
                definition,
                owner,
                controller: owner,
                orientation: READY,
                keywords: duel.board.printed_keywords(definition).unwrap(),
                ..EntityState::default()
            },
            Location { zone, slot },
        )
        .unwrap();
    duel.entry.world.bind_entity(id).unwrap()
}

fn setup_duel<'p>(pack: &PackView<'p>, fixture: &str) -> Duel<'p, Xoshiro256PlusPlus> {
    let source: serde_json::Value = serde_json::from_str(fixture).unwrap();
    let deck: DeckSpec = serde_json::from_value(source["deck"].clone()).unwrap();
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let mut setup = Opening::new(
        pack,
        [&deck, &deck],
        Some(a),
        Xoshiro256PlusPlus::from_seed(1),
    )
    .unwrap();
    for seat in [a, b] {
        let OpeningProgress::Mulligan { actor, request_id } = setup.advance() else {
            panic!("expected mulligan")
        };
        assert_eq!(actor, seat);
        setup.submit_mulligan(seat, request_id, &[]).unwrap();
    }
    setup.finish_empty_beginning().unwrap();
    Duel::from_opening(pack, setup.into_first_main().unwrap()).unwrap()
}

type Game<'p> = Duel<'p, Xoshiro256PlusPlus>;
type Session<'p> = RiftboundSession<'p, Xoshiro256PlusPlus>;

fn zone(duel: &Game<'_>, kind: SeatZone) -> ZoneId {
    duel.zones().owned(A, kind).unwrap()
}

fn next(session: &mut Session<'_>) -> SessionRequest {
    let SessionProgress::Choice(request) = session.advance().unwrap() else {
        panic!("expected a live match")
    };
    request
}

const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/major/baltimore-10k-08-nasus.json"
);

fn funded<'p>(pack: &PackView<'p>) -> Game<'p> {
    let mut duel = setup_duel(
        pack,
        &DECK.replace("riftbound:sigil-of-the-storm", "riftbound:kinkou-temple"),
    );
    fund(&mut duel);
    duel
}

fn fund(duel: &mut Game<'_>) {
    for player in [A, B] {
        duel.resources
            .set(player, duel.rules.runes.energy(), 20)
            .unwrap();
        for color in RuneDomain::ALL {
            duel.resources
                .set(player, duel.rules.runes.power(color), 4)
                .unwrap();
        }
    }
}

fn choose(session: &mut Session<'_>, test: impl Fn(&CandidateAction) -> bool) {
    let request = next(session);
    let view = session.observe(request.actor).unwrap();
    let choices = view.candidates().unwrap();
    let index = choices
        .iter()
        .position(test)
        .unwrap_or_else(|| panic!("missing action at {request:?}: {choices:?}"))
        as u16;
    let answer = match view.choice_schema().unwrap() {
        ChoiceSchema::Option => SessionInput::Option(index),
        ChoiceSchema::Set { .. } => SessionInput::Set(vec![index]),
        other => panic!("unexpected choice {other:?}"),
    };
    session
        .submit(request.actor, request.request, &answer)
        .unwrap();
}

fn select(session: &mut Session<'_>, object: EntityRef) {
    let request = next(session);
    let handle = public_projection_tests::handle(session.duel(), request.actor, object);
    choose(session, |choice| choice.subject == Some(handle));
}

fn act(
    session: &mut Session<'_>,
    object: EntityRef,
    kind: PriorityActionKind,
    destination: Option<ZoneId>,
) {
    let request = next(session);
    let handle = public_projection_tests::handle(session.duel(), request.actor, object);
    choose(session, |choice| {
        choice.kind == kind as u16
            && choice.subject == Some(handle)
            && destination.is_none_or(|zone| choice.aux == u16::from(zone.0))
    });
}

fn pass(session: &mut Session<'_>) {
    choose(session, |choice| {
        choice.kind == PriorityActionKind::Pass as u16
    });
}

fn settle(session: &mut Session<'_>) -> SessionRequest {
    for _ in 0..24 {
        let request = next(session);
        match request.phase {
            SessionPhase::TriggerOrder => choose(session, |_| true),
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
                if matches!(
                    session.duel().turn.priority().window(),
                    Window::SpellPriority(_)
                ) =>
            {
                pass(session)
            }
            _ => return request,
        }
    }
    panic!("chain did not settle")
}

fn might(duel: &Game<'_>, source: EntityRef) -> i32 {
    duel.derived_stat(source, pack_symbol(duel.pack, "stat", "might").unwrap())
        .unwrap()
}

fn put(game: &mut Game<'_>, card: &str, seat: SeatId, location: SeatZone) -> EntityRef {
    let zone = game.zones().owned(seat, location).unwrap();
    place(game, &format!("riftbound:{card}"), seat, zone)
}

fn submit(session: &mut Session<'_>, answer: SessionInput) {
    let request = next(session);
    session
        .submit(request.actor, request.request, &answer)
        .unwrap_or_else(|err| panic!("unexpected {request:?} {answer:?}: {err}"));
}

fn candidates(session: &mut Session<'_>) -> Vec<EntityRef> {
    let actor = next(session).actor;
    session
        .observe(actor)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .map(|c| {
            session
                .duel()
                .visible_choice_entity(actor, c.subject.unwrap())
                .unwrap()
        })
        .collect()
}

fn advance_turn(game: &mut Game<'_>, player: SeatId) {
    game.begin_ending(player).unwrap();
    game.finish_ending().unwrap();
    game.awaken(false).unwrap();
    game.finish_beginning().unwrap();
    game.channel(game.turn.base_channel_limit(), 0).unwrap();
    game.draw_for_turn().unwrap();
    game.finish_draw().unwrap();
}

mod combat {
    use super::*;
    use crate::turn::EXHAUSTED;
    use tcg_ir::vm::VmHost;
    fn energy(g: &Game<'_>) -> u32 {
        g.resources.amount(A, g.rules.runes.energy()).unwrap()
    }

    fn damage(g: &Game<'_>, unit: EntityRef) -> i32 {
        g.counter(unit, g.rules.combat.damage_counter()).unwrap()
    }
    fn assert_deflect(g: &Game<'_>, unit: EntityRef) {
        let board = g.view();
        let funds = crate::triggers::zone_ballot::deflect::DeflectFunds {
            runes: &g.rules.runes,
            pools: &g.resources,
            effective_amount: &|_, object| {
                board.effective_deflect(object, pack_symbol(g.pack, "keyword", "Deflect")?)
            },
        };
        assert_eq!(funds.amount(&g.rules.triggers, &board, A, unit).unwrap(), 0);
        assert_eq!(funds.amount(&g.rules.triggers, &board, B, unit).unwrap(), 1);
    }

    fn fight(g: &mut Game<'_>, attacker: SeatId) {
        let defender = if attacker == A { B } else { A };
        g.fields[0].controller = Some(defender);
        g.sync_site_controllers();
        g.open_showdown_members(
            ShowdownStart {
                battlefield: g.zones().fields[0],
                attacker,
                previous_controller: Some(defender),
                combat: true,
            },
            false,
        )
        .unwrap();
    }
    fn pose(game: &Game<'_>, source: EntityRef) -> u8 {
        game.world().entity(source.entity).unwrap().orientation
    }

    fn deploy(session: &mut Session<'_>, source: EntityRef) -> EntityRef {
        let base = zone(session.duel(), SeatZone::Base);
        act(session, source, PriorityActionKind::PlayUnit, Some(base));
        settle(session);
        let unit = session.duel().world().bind_entity(source.entity).unwrap();
        assert_eq!(session.duel().entity_zone(unit), Some(base));
        unit
    }
    fn site<'p>(pack: &PackView<'p>, name: &str) -> Game<'p> {
        // Some older sites are not tournament legal. Inject their real definitions
        // before duel initialization, without changing validation for legal lists.
        let mut entry = setup_duel(pack, DECK).entry;
        let site = &mut entry.battlefields[0];
        site.definition = CardDefId(
            pack.body
                .cards
                .iter()
                .position(|c| pack.body.strings[c.card_id.to_native() as usize].as_str() == name)
                .unwrap() as u32,
        );
        entry
            .world
            .set_definition(site.card.entity, site.definition)
            .unwrap();
        let mut g = Duel::from_opening(pack, entry).unwrap();
        fund(&mut g);
        g
    }
    fn offers(s: &mut Session<'_>, source: EntityRef, kind: PriorityActionKind) -> Vec<(u16, u16)> {
        let actor = next(s).actor;
        let handle = public_projection_tests::handle(s.duel(), actor, source);
        s.observe(actor)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .filter(|opt| opt.subject == Some(handle) && opt.kind == kind as u16)
            .map(|opt| (opt.aux, opt.flags))
            .collect()
    }
    fn score(game: &mut Game<'_>, kind: UnitScoringKind) {
        let site = game.zones().fields[0];
        game.fields[0].controller = Some(A);
        game.sync_site_controllers();
        game.invalidate_priority_ballot();
        game.capture_score(BattlefieldScore {
            actor: A,
            site,
            kind,
        })
        .unwrap();
    }

    fn kill(g: &mut Game<'_>, unit: EntityRef) {
        g.emit(
            Origin {
                chain_item: None,
                source: unit,
                actor: A,
            },
            VmIntent::Destroy { cards: vec![unit] },
        )
        .unwrap();
    }

    fn location(g: &Game<'_>, card: EntityRef) -> ZoneId {
        g.world().locate(card.entity).unwrap().zone
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn vayne_reads_enemy_control_and_pays_only_if_she_returns() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for control in [None, Some(A), Some(B)] {
            let mut g = funded(&pack);
            g.fields[0].controller = control;
            g.sync_site_controllers();
            let card = put(&mut g, "vayne-hunter", A, SeatZone::Hand);
            let mut s = Session::new(g);
            let unit = deploy(&mut s, card);
            assert_eq!(
                pose(s.duel(), unit),
                if control == Some(B) { READY } else { EXHAUSTED }
            );
            assert_eq!(energy(s.duel()), 16);
        }
        let mut g = funded(&pack);
        let field = g.zones().fields[0];
        let unit = place(&mut g, "riftbound:vayne-hunter", A, field);
        let mut in_combat = g.clone();
        place(&mut in_combat, "riftbound:mountain-drake", B, field);
        fight(&mut in_combat, A);
        assert_eq!(in_combat.combat_roster().unwrap()[0].might, 5);
        score(&mut g, UnitScoringKind::Conquer);
        for pay in [false, true] {
            let mut s = Session::new(g.clone());
            choose(&mut s, |a| {
                a.kind
                    == if pay {
                        trigger_fee::PAY_TRIGGER_FEE
                    } else {
                        trigger_fee::SKIP_TRIGGER_FEE
                    }
            });
            assert_eq!(energy(s.duel()), 20 - u32::from(pay));
            assert_eq!(location(s.duel(), unit), field);
            settle(&mut s);
            assert_eq!(
                location(s.duel(), unit),
                if pay {
                    zone(s.duel(), SeatZone::Hand)
                } else {
                    field
                }
            );
        }
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn magma_wurm_excludes_itself_and_grants_other_allies_ready() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for active in [None, Some(A), Some(B)] {
            let mut g = funded(&pack);
            let field = g.zones().fields[0];
            if let Some(seat) = active {
                place(&mut g, "riftbound:magma-wurm", seat, field);
            }
            let unit = put(&mut g, "magma-wurm", A, SeatZone::Hand);
            let ally = put(&mut g, "daring-poro", A, SeatZone::Hand);
            let mut s = Session::new(g);
            let unit = deploy(&mut s, unit);
            choose(&mut s, |a| a.kind == trigger_fee::SKIP_TRIGGER_FEE);
            settle(&mut s);
            assert_eq!(
                pose(s.duel(), unit),
                if active == Some(A) { READY } else { EXHAUSTED }
            );
            let ally = deploy(&mut s, ally);
            assert_eq!(pose(s.duel(), ally), READY);
        }
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn sneaky_zeebles_conquer_immediately_adds_wild_without_a_chain_item() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for kind in [UnitScoringKind::Conquer, UnitScoringKind::Hold] {
            let mut g = funded(&pack);
            let field = g.zones().fields[0];
            place(&mut g, "riftbound:sneaky-zeebles", A, field);
            let wild = g.rules.runes.wild();
            let old = g.resources.amount(A, wild).unwrap();
            score(&mut g, kind);
            assert_eq!(
                g.resources.amount(A, wild),
                Some(old + u32::from(kind == UnitScoringKind::Conquer))
            );
            assert!(g.pending_triggers().is_empty() && g.turn.priority().chain().is_empty());
        }
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn ivern_names_tag_before_responses_and_counts_friendly_units_on_resolution() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for (kind, missing) in [
            (UnitScoringKind::Conquer, false),
            (UnitScoringKind::Hold, false),
            (UnitScoringKind::Conquer, true),
        ] {
            let mut g = funded(&pack);
            let field = g.zones().fields[0];
            g.fields[0].controller = Some(A);
            g.sync_site_controllers();
            put(&mut g, "daring-poro", A, SeatZone::Base);
            put(&mut g, "steel-paws", A, SeatZone::Base);
            put(
                &mut g,
                "hunting-dog",
                if missing { B } else { A },
                SeatZone::Base,
            );
            let card = put(&mut g, "ivern-friend-to-all", A, SeatZone::Hand);
            let mut s = Session::new(g);
            act(&mut s, card, PriorityActionKind::PlayUnit, Some(field));
            assert_eq!(next(&mut s).phase, SessionPhase::Effect);
            let options = s
                .observe(A)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .map(|a| s.duel().legal_tags()[usize::from(a.aux)])
                .collect::<Vec<_>>();
            assert_eq!(options, ["Bird", "Cat", "Dog", "Poro"]);
            let mut snapshot = s.clone();
            submit(&mut snapshot, SessionInput::Option(1));
            submit(&mut s, SessionInput::Option(0));
            let chain = s.duel().world().bind_entity(card.entity).unwrap();
            assert_eq!(s.duel().facts.named_tags[&chain], "Bird");
            assert_eq!(snapshot.duel().facts.named_tags[&chain], "Cat");
            settle(&mut s);
            let mut g = s.duel().clone();
            let unit = g.world().bind_entity(card.entity).unwrap();
            assert_eq!(
                g.has_trait(unit, pack_symbol(g.pack, "trait", "Bird").unwrap()),
                Some(true)
            );
            score(&mut g, kind);
            let mut s = Session::new(g);
            settle(&mut s);
            assert_eq!(
                s.duel().turn.scores().points(A),
                Ok(if missing { 0 } else { 1 })
            );
        }
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn demacian_standard_groups_simultaneous_attackers_and_separates_later_arrivals() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let [field, other] = g.zones().fields;
        let card = put(&mut g, "demacian-standard", A, SeatZone::Hand);
        let mut s = Session::new(g);
        assert_eq!(
            offers(&mut s, card, PriorityActionKind::PlayGear)
                .iter()
                .map(|x| x.0)
                .collect::<Vec<_>>(),
            [u16::from(field.0), u16::from(other.0)]
        );
        act(&mut s, card, PriorityActionKind::PlayGear, Some(field));
        settle(&mut s);
        let mut g = s.duel().clone();
        g.invalidate_priority_ballot();
        let card = g.world().bind_entity(card.entity).unwrap();
        let mut held = g.clone();
        score(&mut held, UnitScoringKind::Hold);
        let mut s = Session::new(held);
        choose(&mut s, |_| true);
        settle(&mut s);
        assert_eq!(location(s.duel(), card), zone(s.duel(), SeatZone::Hand));
        let first = place(&mut g, "riftbound:daring-poro", A, field);
        let second = place(&mut g, "riftbound:daring-poro", A, field);
        place(&mut g, "riftbound:mountain-drake", B, field);
        fight(&mut g, A);
        assert_eq!(g.pending_triggers().len(), 1);
        let before = might(&g, first);
        let mut s = Session::new(g);
        assert_eq!(candidates(&mut s), [first, second]);
        select(&mut s, second);
        settle(&mut s);
        assert_eq!(might(s.duel(), second), before + 2);
        assert_eq!(might(s.duel(), first), before);
        let mut g = s.duel().clone();
        g.invalidate_priority_ballot();
        let late = place(&mut g, "riftbound:daring-poro", A, field);
        assert!(g.capture_showdown_role_gains().unwrap());
        let mut s = Session::new(g);
        assert_eq!(candidates(&mut s), [late]);
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn crimson_pigeons_rechecks_other_attackers_at_the_same_battlefield() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for attacker in [A, B] {
            let mut g = funded(&pack);
            let [field, other] = g.zones().fields;
            let pigeons = place(&mut g, "riftbound:crimson-pigeons", A, field);
            let printed = might(&g, pigeons);
            place(&mut g, "riftbound:daring-poro", A, other);
            place(&mut g, "riftbound:mountain-drake", B, field);
            fight(&mut g, attacker);
            assert_eq!(might(&g, pigeons), printed);
            let ally = place(&mut g, "riftbound:daring-poro", A, field);
            g.capture_showdown_role_gains().unwrap();
            let bonus = if attacker == A { 2 } else { 0 };
            assert_eq!(might(&g, pigeons), printed + bonus);
            let another = place(&mut g, "riftbound:daring-poro", A, field);
            g.capture_showdown_role_gains().unwrap();
            assert_eq!(might(&g, pigeons), printed + bonus);
            kill(&mut g, ally);
            assert_eq!(might(&g, pigeons), printed + bonus);
            kill(&mut g, another);
            assert_eq!(might(&g, pigeons), printed);
        }
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn sanctum_limits_non_token_deaths_locally_per_player_and_turn() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = site(&pack, "riftbound:black-rose-sanctum");
        let [field, other] = g.zones().fields;
        for (seat, key, where_, expected) in [
            (A, "riftbound:recruit", field, 0),
            (A, "riftbound:daring-poro", other, 0),
            (A, "riftbound:daring-poro", field, 1),
            (A, "riftbound:daring-poro", field, 1),
            (B, "riftbound:daring-poro", field, 1),
        ] {
            let unit = place(&mut g, key, seat, where_);
            kill(&mut g, unit);
            let mut s = Session::new(g);
            settle(&mut s);
            g = s.duel().clone();
            g.invalidate_priority_ballot();
            let base = g.zones().owned(seat, SeatZone::Base).unwrap();
            let recruits = g.zone_members(base).unwrap();
            assert_eq!(recruits.len(), expected, "{key} {seat:?} {where_:?}");
            for recruit in recruits {
                assert_eq!(g.is_token(recruit), Some(true));
                assert_eq!(might(&g, recruit), 1);
                assert_eq!(pose(&g, recruit), EXHAUSTED);
            }
        }
        advance_turn(&mut g, A);
        let unit = place(&mut g, "riftbound:daring-poro", A, field);
        kill(&mut g, unit);
        let mut s = Session::new(g);
        settle(&mut s);
        assert_eq!(
            s.duel()
                .zone_members(zone(s.duel(), SeatZone::Base))
                .unwrap()
                .len(),
            2
        );
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn heimerdinger_offers_before_unit_token_play_and_keeps_the_declared_base() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for (location, seat, accept) in [
            (false, A, false),
            (true, B, false),
            (true, A, false),
            (true, A, true),
        ] {
            let mut g = site(&pack, "riftbound:black-rose-sanctum");
            let [field, other] = g.zones().fields;
            let base = zone(&g, SeatZone::Base);
            let scientist = place(
                &mut g,
                "riftbound:heimerdinger-academy-instructor",
                seat,
                if location { other } else { base },
            );
            let unit = place(&mut g, "riftbound:daring-poro", A, field);
            kill(&mut g, unit);
            let mut s = Session::new(g);
            let phase = settle(&mut s).phase;
            assert_eq!(
                matches!(
                    phase,
                    SessionPhase::Priority(PriorityPrompt::TokenDestination { .. })
                ),
                location && seat == A
            );
            if location && seat == A {
                assert_eq!(s.observe(A).unwrap().candidates().unwrap().len(), 2);
                choose(&mut s, |a| {
                    a.aux == u16::from(base.0)
                        && (a.flags & token_play::TOKEN_REPLACEMENT != 0) == accept
                });
                settle(&mut s);
            }
            let g = s.duel();
            let tokens = g
                .zone_members(base)
                .unwrap()
                .into_iter()
                .filter(|&card| card != scientist)
                .collect::<Vec<_>>();
            let [token] = tokens.as_slice() else {
                panic!("one token expected")
            };
            assert_eq!(might(g, *token), if accept { 3 } else { 1 });
            assert_eq!(
                g.has_trait(*token, pack_symbol(g.pack, "trait", "Mech").unwrap()),
                Some(accept)
            );
        }
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn hallowed_tomb_accepts_only_the_chosen_name_and_only_an_empty_champion_zone() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        use crate::triggers::target_ballot::TriggerTargetStage;
        for (empty, accept) in [(false, true), (true, false), (true, true)] {
            let mut g = site(&pack, "riftbound:hallowed-tomb");
            let champion = zone(&g, SeatZone::Champion);
            if empty {
                let printed = g.zone_members(champion).unwrap()[0];
                g.entry.world.retire_entity(printed).unwrap();
            }
            let copy = put(&mut g, "nasus-ascended", A, SeatZone::Trash);
            put(&mut g, "nasus-guardian-of-knowledge", A, SeatZone::Trash);
            put(&mut g, "nasus-ascended", B, SeatZone::Trash);
            score(&mut g, UnitScoringKind::Hold);
            let mut s = Session::new(g);
            // CR 403.1–4. Both the optional decision and the specific trash
            // target precede reactions. Only the destination is checked later.
            let SessionPhase::Priority(PriorityPrompt::TriggerTarget(prompt)) = next(&mut s).phase
            else {
                panic!("expected the optional hold trigger before priority")
            };
            assert_eq!(prompt.stage, TriggerTargetStage::Optional);
            submit(&mut s, SessionInput::Option(u16::from(!accept)));
            if accept {
                let SessionPhase::Priority(PriorityPrompt::TriggerTarget(prompt)) =
                    next(&mut s).phase
                else {
                    panic!("expected the chosen champion target before priority")
                };
                assert_eq!(prompt.stage, TriggerTargetStage::Target);
                assert_eq!(candidates(&mut s), [copy]);
                select(&mut s, copy);
                assert_eq!(location(s.duel(), copy), zone(s.duel(), SeatZone::Trash));
            }
            settle(&mut s);
            assert_eq!(
                location(s.duel(), copy),
                if accept && empty {
                    champion
                } else {
                    zone(s.duel(), SeatZone::Trash)
                }
            );
        }
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn vaults_of_helia_tax_every_non_token_unit_play_then_expire() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for kind in [UnitScoringKind::Conquer, UnitScoringKind::Hold] {
            let mut g = site(&pack, "riftbound:vaults-of-helia");
            let a = put(&mut g, "undying-legion", A, SeatZone::Hand);
            let b = put(&mut g, "undying-legion", A, SeatZone::Hand);
            score(&mut g, kind);
            let mut s = Session::new(g);
            settle(&mut s);
            deploy(&mut s, a);
            deploy(&mut s, b);
            assert_eq!(
                energy(s.duel()),
                14 - 2 * u32::from(kind == UnitScoringKind::Hold)
            );
            let mut g = s.duel().clone();
            g.invalidate_priority_ballot();
            advance_turn(&mut g, A);
            assert_eq!(g.facts.unit_cost_increase, [0, 0]);
        }
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn legion_requires_prior_finalized_card_and_alternate_trash_cost() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let from_hand = put(&mut g, "undying-legion", A, SeatZone::Hand);
        let from_trash = put(&mut g, "undying-legion", A, SeatZone::Trash);
        let legend = put(&mut g, "hand-of-noxus", A, SeatZone::Legend);
        let fury = g.rules.runes.power(RuneDomain::Fury);
        let mut s = Session::new(g);
        assert!(offers(&mut s, from_trash, PriorityActionKind::PlayUnit).is_empty());
        let handle = public_projection_tests::handle(s.duel(), A, legend);
        assert!(
            !s.observe(A)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .any(|a| a.subject == Some(handle))
        );
        deploy(&mut s, from_hand);
        assert_eq!(energy(s.duel()), 17);
        assert_eq!(s.duel().resources.amount(A, fury), Some(4));
        choose(&mut s, |a| {
            a.kind == crate::legend_resources::LEGEND_RESOURCE_ACTION && a.subject == Some(handle)
        });
        assert_eq!(energy(s.duel()), 18);
        assert_eq!(pose(s.duel(), legend), EXHAUSTED);
        assert!(s.duel().turn.priority().chain().is_empty());
        deploy(&mut s, from_trash);
        assert_eq!(energy(s.duel()), 15);
        assert_eq!(s.duel().resources.amount(A, fury), Some(3));
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn coalesced_energy_recycles_every_rune_then_channels_four_exhausted() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        put(&mut g, "coalesced-energy", A, SeatZone::Base);
        let runes = zone(&g, SeatZone::Runes);
        let deck = zone(&g, SeatZone::RuneDeck);
        let originals = g.zone_members(runes).unwrap();
        let count = g.zone_members(deck).unwrap().len() + originals.len();
        g.begin_ending(A).unwrap();
        let mut s = Session::new(g);
        settle(&mut s);
        assert_eq!(candidates(&mut s), originals);
        submit(&mut s, SessionInput::Set(vec![1, 0]));
        settle(&mut s);
        let g = s.duel();
        let bottom = g.zone_members(deck).unwrap();
        assert_eq!(
            bottom[bottom.len() - 2..]
                .iter()
                .map(|card| card.entity)
                .collect::<Vec<_>>(),
            [originals[1].entity, originals[0].entity]
        );
        let channelled = g.zone_members(runes).unwrap();
        assert_eq!(channelled.len(), 4);
        assert_eq!(g.zone_members(deck).unwrap().len(), count - 4);
        for card in channelled {
            assert_eq!(pose(g, card), EXHAUSTED);
        }
        for card in originals {
            assert_eq!(location(g, card), deck);
        }
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn galio_is_a_tank_with_deflect_and_never_contributes_damage() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let field = g.zones().fields[0];
        let unit = place(&mut g, "riftbound:galio-indefatigable", A, field);
        place(&mut g, "riftbound:daring-poro", B, field);
        assert_deflect(&g, unit);
        fight(&mut g, A);
        let roster = g.combat_roster().unwrap();
        let galio = roster.iter().find(|r| r.unit == unit).unwrap();
        assert_eq!(galio.might, 6);
        assert!(galio.tank);
        assert!(!galio.contributes);
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn hierophant_prevents_only_enemy_effect_damage_at_seven_runes() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for (player, rune_count) in [(B, 6), (B, 7), (A, 7)] {
            let mut g = funded(&pack);
            let field = g.zones().fields[0];
            let unit = place(&mut g, "riftbound:esteemed-hierophant", player, field);
            let runes = g.zones().owned(player, SeatZone::Runes).unwrap();
            while g.zone_members(runes).unwrap().len() < rune_count {
                put(&mut g, "fury-rune", player, SeatZone::Runes);
            }
            let spell = put(&mut g, "void-seeker", A, SeatZone::Hand);
            let mut s = Session::new(g);
            act(&mut s, spell, PriorityActionKind::PlaySpell, None);
            select(&mut s, unit);
            settle(&mut s);
            assert_eq!(
                damage(s.duel(), unit),
                if player == B && rune_count >= 7 { 0 } else { 4 }
            );
        }
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn ziggs_deploys_a_bomb_and_bonuses_only_friendly_gear_deathknell_damage() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let field = g.zones().fields[0];
        let ziggs = put(&mut g, "ziggs-short-fused", A, SeatZone::Hand);
        let base = zone(&g, SeatZone::Base);
        let victim = place(&mut g, "riftbound:mountain-drake", B, field);
        let mut s = Session::new(g);
        act(&mut s, ziggs, PriorityActionKind::PlayUnit, Some(base));
        assert!(matches!(
            settle(&mut s).phase,
            SessionPhase::Priority(PriorityPrompt::TokenDestination { .. })
        ));
        choose(&mut s, |a| a.aux == u16::from(field.0));
        settle(&mut s);
        let g = s.duel();
        let bomb = g.zone_members(field).unwrap()[1];
        for active in [true, false] {
            let mut g = g.clone();
            g.invalidate_priority_ballot();
            if !active {
                let source = g.world().bind_entity(ziggs.entity).unwrap();
                kill(&mut g, source);
            }
            kill(&mut g, bomb);
            let mut s = Session::new(g);
            select(&mut s, victim);
            settle(&mut s);
            assert_eq!(damage(s.duel(), victim), if active { 3 } else { 2 });
        }
    }

    // Published Unleashed FAQ. The legend exhausts at finalization after the
    // controller chooses a target. The unit readies only on resolution.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn piltover_enforcer_requires_three_assigned_excess_and_a_paid_declaration() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for (enemy, accept) in [
            ("riftbound:apprentice-mage", false),
            ("riftbound:veteran-poro", false),
            ("riftbound:veteran-poro", true),
        ] {
            let mut g = funded(&pack);
            let field = g.zones().fields[0];
            let legend = put(&mut g, "piltover-enforcer", A, SeatZone::Legend);
            let unit = put(&mut g, "veteran-poro", A, SeatZone::Base);
            g.entry
                .world
                .set_orientation(unit.entity, EXHAUSTED)
                .unwrap();
            place(&mut g, "riftbound:combat-chef", A, field);
            place(&mut g, enemy, B, field);
            fight(&mut g, A);
            let mut s = Session::new(g);
            pass(&mut s);
            pass(&mut s);
            let phase = settle(&mut s).phase;
            assert_eq!(s.duel().turn.scores().points(A).unwrap(), 1);
            let eligible = enemy == "riftbound:veteran-poro";
            assert_eq!(
                matches!(
                    phase,
                    SessionPhase::Priority(PriorityPrompt::TriggerFee { .. })
                ),
                eligible
            );
            if eligible {
                choose(&mut s, |a| {
                    a.kind
                        == if accept {
                            trigger_fee::PAY_TRIGGER_FEE
                        } else {
                            trigger_fee::SKIP_TRIGGER_FEE
                        }
                });
                if accept {
                    assert_eq!(pose(s.duel(), legend), READY);
                    select(&mut s, unit);
                    assert_eq!(pose(s.duel(), legend), EXHAUSTED);
                    assert_eq!(pose(s.duel(), unit), EXHAUSTED);
                }
                settle(&mut s);
            }
            assert_eq!(
                pose(s.duel(), legend),
                if accept { EXHAUSTED } else { READY }
            );
            assert_eq!(pose(s.duel(), unit), if accept { READY } else { EXHAUSTED });
        }
    }

    // CR 811.1.b. Waiving a Hidden unit's base cost retains the turn-long increase.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn vaults_of_helia_tax_the_reveal_but_not_hiding() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = site(&pack, "riftbound:vaults-of-helia");
        let field = g.zones().fields[0];
        place(&mut g, "riftbound:veteran-poro", A, field);
        g.fields[0].controller = Some(A);
        g.sync_site_controllers();
        let card = put(&mut g, "keeper-of-masks", A, SeatZone::Hand);
        let hidden = g
            .hide(crate::hidden::HideChoice {
                actor: A,
                source: card,
                site: field,
            })
            .unwrap()
            .record
            .source;
        assert_eq!(energy(&g), 20);
        advance_turn(&mut g, A);
        advance_turn(&mut g, B);
        fund(&mut g);
        score(&mut g, UnitScoringKind::Hold);
        let mut s = Session::new(g);
        settle(&mut s);
        act(&mut s, hidden, PriorityActionKind::PlayUnit, Some(field));
        assert_eq!(energy(s.duel()), 19);
    }

    // CR 812.1.c. The same physical card cannot supply its own Legion condition.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn undying_legion_does_not_unlock_itself_after_death() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let first = put(&mut g, "undying-legion", A, SeatZone::Hand);
        let second = put(&mut g, "undying-legion", A, SeatZone::Trash);
        let mut s = Session::new(g);
        let first = deploy(&mut s, first);
        let mut g = s.duel().clone();
        g.invalidate_priority_ballot();
        kill(&mut g, first);
        let first = g.world().bind_entity(first.entity).unwrap();
        let mut s = Session::new(g);
        assert!(offers(&mut s, first, PriorityActionKind::PlayUnit).is_empty());
        assert!(!offers(&mut s, second, PriorityActionKind::PlayUnit).is_empty());
    }
}
mod resources {
    use super::*;

    fn damage(g: &Game<'_>, unit: EntityRef) -> i32 {
        g.counter(unit, g.rules.combat.damage_counter()).unwrap()
    }

    fn hand(g: &Game<'_>) -> usize {
        g.zone_members(zone(g, SeatZone::Hand)).unwrap().len()
    }

    // CR 814.2–3. Shield values stack and are readable outside combat.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn ntofo_strikes_uses_total_shield_after_the_grant() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let ally = put(&mut g, "k-sante-dauntless", A, SeatZone::Base);
        let enemy = put(&mut g, "mountain-drake", B, SeatZone::Base);
        let spell = put(&mut g, "ntofo-strikes", A, SeatZone::Hand);
        let shield = pack_symbol(g.pack, "counter", "shield_value").unwrap();
        let mut s = Session::new(g);
        select(&mut s, spell);
        assert_eq!(candidates(&mut s), [ally]);
        select(&mut s, ally);
        assert_eq!(candidates(&mut s), [enemy]);
        select(&mut s, enemy);
        settle(&mut s);
        assert_eq!(s.duel().counter(ally, shield), Some(3));
        assert_eq!(damage(s.duel(), enemy), 3);
        let mut g = s.duel().clone();
        advance_turn(&mut g, A);
        assert_eq!(g.counter(ally, shield), Some(1));
    }

    // delegated-resolution-choice-keeps-player-role. The unit controller chooses at resolution.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn shakedown_delegates_the_draw_or_damage_choice_to_the_unit_controller() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for draw in [false, true] {
            let mut g = funded(&pack);
            let enemy = put(&mut g, "mountain-drake", B, SeatZone::Base);
            put(&mut g, "daring-poro", A, SeatZone::Base);
            let spell = put(&mut g, "shakedown", A, SeatZone::Hand);
            let before = hand(&g);
            let mut s = Session::new(g);
            select(&mut s, spell);
            assert_eq!(candidates(&mut s), [enemy]);
            select(&mut s, enemy);
            assert_eq!(settle(&mut s).actor, B);
            submit(&mut s, SessionInput::Option(u16::from(draw)));
            settle(&mut s);
            assert_eq!(hand(s.duel()), before - 1 + 2 * usize::from(draw));
            assert_eq!(damage(s.duel(), enemy), if draw { 0 } else { 6 });
        }
    }

    // isolate-counts-friendly-company-of-remaining-enemy. Opposing company and gear do not prevent alone.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn isolate_counts_only_enemy_units_at_the_old_battlefield() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for others in 0..3 {
            let mut g = funded(&pack);
            let site = g.zones().fields[0];
            let enemy = place(&mut g, "riftbound:daring-poro", B, site);
            place(&mut g, "riftbound:daring-poro", A, site);
            place(&mut g, "riftbound:forgefire-cape", B, site);
            put(&mut g, "daring-poro", B, SeatZone::Base);
            for _ in 0..others {
                place(&mut g, "riftbound:veteran-poro", B, site);
            }
            let spell = put(&mut g, "isolate", A, SeatZone::Hand);
            let before = hand(&g);
            let mut s = Session::new(g);
            select(&mut s, spell);
            assert_eq!(candidates(&mut s).len(), others + 1);
            select(&mut s, enemy);
            settle(&mut s);
            assert_eq!(hand(s.duel()), before - 1 + usize::from(others == 1));
            assert_eq!(
                s.duel().entity_zone(enemy),
                s.duel().zones().owned(B, SeatZone::Base)
            );
        }
    }

    // targets-and-player-assigned-resolution-choices. Start with the next player, update live options.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn whirlwind_lets_each_player_pick_any_remaining_unit_or_pass() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let mine = put(&mut g, "daring-poro", A, SeatZone::Base);
        let theirs = put(&mut g, "daring-poro", B, SeatZone::Base);
        let spell = put(&mut g, "whirlwind", A, SeatZone::Hand);
        let mut s = Session::new(g);
        select(&mut s, spell);
        assert_eq!(settle(&mut s).actor, B);
        assert_eq!(candidates(&mut s).len(), 2);
        select(&mut s, mine);
        assert_eq!(next(&mut s).actor, A);
        assert_eq!(candidates(&mut s), [theirs]);
        submit(&mut s, SessionInput::Set(vec![]));
        settle(&mut s);
        assert_eq!(
            s.duel().world().locate(mine.entity).unwrap().zone,
            zone(s.duel(), SeatZone::Hand)
        );
        assert_eq!(
            s.duel().entity_zone(theirs),
            s.duel().zones().owned(B, SeatZone::Base)
        );
    }

    // CR 442. Sanction declares a mode and a target and inverts the operation at this ending.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn sanction_declares_only_live_modes_and_applies_the_delayed_inverse() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for empowered in [0, 1] {
            let mut g = funded(&pack);
            let unit = put(&mut g, "mountain-drake", B, SeatZone::Base);
            let marker = g.rules.showdown_members.empowered_counter();
            g.facts.set_counter(unit, marker, empowered);
            let spell = put(&mut g, "sanction", A, SeatZone::Hand);
            let mut s = Session::new(g);
            select(&mut s, spell);
            next(&mut s);
            assert_eq!(
                s.observe(A).unwrap().candidates().unwrap().len(),
                1 + empowered as usize
            );
            choose(&mut s, |a| a.aux == empowered as u16);
            select(&mut s, unit);
            settle(&mut s);
            assert_eq!(s.duel().counter(unit, marker), Some(1 - empowered));
            let mut g = s.duel().clone();
            g.begin_ending(A).unwrap();
            assert_eq!(g.pending_triggers.len(), 1);
            let mut s = Session::new(g);
            settle(&mut s);
            assert_eq!(s.duel().counter(unit, marker), Some(empowered));
        }
    }

    // CR 832.1.c. A disclosed card may come from hand or the board. Low printed energy fails.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn rousing_display_locks_disclosure_and_plays_two_or_four_recruits_to_base() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for disclose in [false, true] {
            let mut g = funded(&pack);
            let ally = put(&mut g, "seraphic-wyvern", A, SeatZone::Base);
            let hand_card = put(&mut g, "mountain-drake", A, SeatZone::Hand);
            let cheap = put(&mut g, "daring-poro", A, SeatZone::Hand);
            put(&mut g, "mountain-drake", B, SeatZone::Base);
            let spell = put(&mut g, "rousing-display", A, SeatZone::Hand);
            let base = zone(&g, SeatZone::Base);
            let mut s = Session::new(g);
            select(&mut s, spell);
            next(&mut s);
            let options = s
                .observe(A)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .filter_map(|a| a.subject)
                .collect::<Vec<_>>();
            for donor in [ally, hand_card, cheap] {
                assert_eq!(
                    options.contains(&public_projection_tests::handle(s.duel(), A, donor)),
                    donor != cheap
                );
            }
            if disclose {
                select(&mut s, hand_card)
            } else {
                choose(&mut s, |a| a.kind == show_off::SKIP_SHOW_OFF)
            }
            settle(&mut s);
            let g = s.duel();
            assert_eq!(
                g.zone_members(base).unwrap().len(),
                if disclose { 5 } else { 3 }
            );
            assert_eq!(g.entity_zone(hand_card), Some(zone(g, SeatZone::Hand)));
            assert_eq!(g.resources.amount(A, g.rules.runes.energy()), Some(15));
        }
    }

    // trash-spell-completed-play-trigger-with-delayed-banish. Pay the alternative box only after accepting.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn forbidden_technique_looks_at_printed_energy_and_banishes_only_the_replay() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for rebate in [None, Some(0u16), Some(1)] {
            let mut g = funded(&pack);
            let champion = rebate.map(|_| put(&mut g, "irelia-graceful", A, SeatZone::Base));
            if let Some(target) = champion {
                g.entry
                    .world
                    .set_orientation(target.entity, crate::turn::EXHAUSTED)
                    .unwrap();
            }
            let legend = g.zone_members(zone(&g, SeatZone::Legend)).unwrap()[0];
            g.entry
                .world
                .set_orientation(legend.entity, crate::turn::EXHAUSTED)
                .unwrap();
            let spell = put(&mut g, "forbidden-technique", A, SeatZone::Trash);
            let unit = put(&mut g, "seraphic-wyvern", A, SeatZone::Hand);
            let base = zone(&g, SeatZone::Base);
            let energy = g.rules.runes.energy();
            let fury = g.rules.runes.power(RuneDomain::Fury);
            g.facts.grant_next_card_discount(A, 1, 0);
            let mut s = Session::new(g);
            act(&mut s, unit, PriorityActionKind::PlayUnit, Some(base));
            // The fixture legend may also see the high-cost play. Its exhausted
            // source can only decline its own fee, independently of the replay.
            let mut replay = false;
            for _ in 0..3 {
                match settle(&mut s).phase {
                    SessionPhase::Priority(PriorityPrompt::TriggerFee { .. }) => {
                        choose(&mut s, |c| c.kind == trigger_fee::SKIP_TRIGGER_FEE)
                    }
                    SessionPhase::TriggerOptional
                    | SessionPhase::Priority(PriorityPrompt::TriggerTarget(_))
                        if !replay =>
                    {
                        submit(&mut s, SessionInput::Option(0));
                        replay = true;
                    }
                    _ => break,
                }
            }
            assert!(replay);
            let entered =
                champion.unwrap_or_else(|| s.duel().world().bind_entity(unit.entity).unwrap());
            select(&mut s, entered);
            if let Some(energy) = rebate {
                choose(&mut s, |c| c.aux == energy && c.cost_ref == 1 - energy);
            }
            settle(&mut s);
            let g = s.duel();
            assert_eq!(
                g.world().resolve_entity(entered).unwrap().orientation,
                READY
            );
            assert_eq!(
                g.resources.amount(A, energy),
                Some(13 + u32::from(rebate == Some(1)))
            );
            assert_eq!(
                g.resources.amount(A, fury),
                Some(2 + u32::from(rebate == Some(0)))
            );
            assert_eq!(
                g.world().locate(spell.entity).unwrap().zone,
                zone(g, SeatZone::Banish)
            );
        }
    }

    // paired-arcane-shift-branches-use-independent-targets. A stolen ally is played by its owner.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn arcane_shift_owner_replays_while_the_other_target_is_independently_rechecked() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for stolen in [true, false] {
            let mut g = funded(&pack);
            let owner = if stolen { B } else { A };
            let site = g.zones().fields[0];
            let ally = place(&mut g, "riftbound:daring-poro", owner, site);
            if stolen {
                g.entry.world.set_controller(ally.entity, A).unwrap();
            }
            let victim = place(&mut g, "riftbound:mountain-drake", B, site);
            put(&mut g, "daring-poro", B, SeatZone::Base);
            let spell = put(&mut g, "arcane-shift", A, SeatZone::Hand);
            let mut s = Session::new(g);
            select(&mut s, spell);
            select(&mut s, ally);
            assert_eq!(candidates(&mut s), [victim]);
            select(&mut s, victim);
            if !stolen {
                let mut g = s.duel().clone();
                let base = g.zones().owned(B, SeatZone::Base).unwrap();
                let slot = g.world().members(base).unwrap().len() as u16;
                g.entry
                    .world
                    .move_entity(
                        victim.entity,
                        Location { zone: base, slot },
                        IncarnationChange::Preserve,
                    )
                    .unwrap();
                s = Session::new(g);
            }
            assert_eq!(settle(&mut s).actor, owner);
            let base = s.duel().zones().owned(owner, SeatZone::Base).unwrap();
            choose(&mut s, |a| a.aux == u16::from(base.0));
            settle(&mut s);
            let g = s.duel();
            assert_eq!(g.world().locate(ally.entity).unwrap().zone, base);
            assert_eq!(damage(g, victim), if stolen { 3 } else { 0 });
            assert_eq!(
                g.world().locate(spell.entity).unwrap().zone,
                zone(g, SeatZone::Banish)
            );
        }
    }

    // trash-revival-target-locked-before-donor-payment. Each printed resource must fit separately.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn heedless_resurrection_locks_the_trash_target_before_the_sacrifice() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let donor = put(&mut g, "jhin-meticulous-killer", A, SeatZone::Base);
        let dead = put(&mut g, "daring-poro", A, SeatZone::Trash);
        put(&mut g, "mountain-drake", A, SeatZone::Trash);
        put(&mut g, "renekton-rage-fueled", A, SeatZone::Trash);
        put(&mut g, "daring-poro", B, SeatZone::Trash);
        let spell = put(&mut g, "heedless-resurrection", A, SeatZone::Hand);
        let base = zone(&g, SeatZone::Base);
        let mut s = Session::new(g);
        select(&mut s, spell);
        next(&mut s);
        let target = public_projection_tests::handle(s.duel(), A, dead);
        let actions = s.observe(A).unwrap();
        let choices = actions.candidates().unwrap();
        assert_eq!(choices.len(), 1);
        assert_eq!(choices[0].target, Some(target));
        select(&mut s, donor);
        settle(&mut s);
        assert_eq!(candidates(&mut s), [dead]);
        select(&mut s, dead);
        settle(&mut s);
        choose(&mut s, |a| a.aux == u16::from(base.0));
        settle(&mut s);
        let g = s.duel();
        assert_eq!(g.world().locate(dead.entity).unwrap().zone, base);
        assert_eq!(
            g.world().locate(donor.entity).unwrap().zone,
            zone(g, SeatZone::Trash)
        );
        assert_eq!(g.resources.amount(A, g.rules.runes.energy()), Some(18));
    }

    // move-then-optional-equipment-and-turn-conquer-ability. A legal move completes before the attachment.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn relentless_pursuit_attaches_and_returns_the_conqueror_with_equipment() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let site = g.zones().fields[0];
        let base = zone(&g, SeatZone::Base);
        let unit = put(&mut g, "daring-poro", A, SeatZone::Base);
        let gear = put(&mut g, "b-f-sword", A, SeatZone::Base);
        put(&mut g, "b-f-sword", B, SeatZone::Base);
        let spell = put(&mut g, "relentless-pursuit", A, SeatZone::Hand);
        let mut s = Session::new(g);
        select(&mut s, spell);
        select(&mut s, unit);
        select(&mut s, gear);
        choose(&mut s, |a| a.aux == u16::from(site.0));
        settle(&mut s);
        assert_eq!(s.duel().entity_zone(unit), Some(site));
        assert!(s.duel().attachment_live(gear, unit));
        for _ in 0..4 {
            match settle(&mut s).phase {
                SessionPhase::Effect => break,
                SessionPhase::Priority(PriorityPrompt::Choice { .. }) => pass(&mut s),
                phase => panic!("unexpected conquest phase {phase:?}"),
            }
        }
        submit(&mut s, SessionInput::Option(0));
        settle(&mut s);
        assert_eq!(s.duel().entity_zone(unit), Some(base));
        assert_eq!(s.duel().entity_zone(gear), Some(base));
    }

    // The selected mode binds one Deploy gear and its destination before the opponent can respond.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn command_attack_chooses_the_gear_and_its_battlefield_together() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let site = g.zones().fields[1];
        let gear = put(&mut g, "blossoming-dreamroot", A, SeatZone::Base);
        put(&mut g, "b-f-sword", A, SeatZone::Base);
        put(&mut g, "blossoming-dreamroot", B, SeatZone::Base);
        let spell = put(&mut g, "command-attack", A, SeatZone::Hand);
        let mut s = Session::new(g);
        select(&mut s, spell);
        choose(&mut s, |a| a.aux == 0);
        assert!(candidates(&mut s).iter().all(|&v| v == gear));
        choose(&mut s, |a| a.flags == u16::from(site.0));
        settle(&mut s);
        assert_eq!(s.duel().entity_zone(gear), Some(site));
    }

    // A chain target is compulsory only for the counter mode. A spell of our own is eligible.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn flurry_of_feathers_can_counter_a_spell_or_play_four_deflect_birds() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for counter in [false, true] {
            let mut g = funded(&pack);
            let base = zone(&g, SeatZone::Base);
            let first = put(&mut g, "rousing-display", A, SeatZone::Hand);
            let spell = put(&mut g, "flurry-of-feathers", A, SeatZone::Hand);
            let mut s = Session::new(g);
            if counter {
                select(&mut s, first);
                choose(&mut s, |a| a.kind == show_off::SKIP_SHOW_OFF);
                if next(&mut s).actor == B {
                    pass(&mut s);
                }
            }
            select(&mut s, spell);
            next(&mut s);
            assert_eq!(
                s.observe(A).unwrap().candidates().unwrap().len(),
                if counter { 2 } else { 1 }
            );
            choose(&mut s, |a| a.aux == u16::from(!counter));
            if counter {
                choose(&mut s, |_| true);
            }
            settle(&mut s);
            let g = s.duel();
            let birds = g.zone_members(base).unwrap();
            assert_eq!(birds.len(), if counter { 0 } else { 4 });
            for bird in birds {
                assert_eq!(might(g, bird), 1);
                assert_eq!(
                    g.has_keyword(bird, pack_symbol(g.pack, "keyword", "Deflect").unwrap()),
                    Some(true)
                );
            }
        }
    }

    // Inspect exactly five, even when the only eligible card is last. The sixth card remains first.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn command_attack_draws_only_the_revealed_gear_from_the_top_five() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let deck = zone(&g, SeatZone::Deck);
        for card in g.zone_members(deck).unwrap() {
            g.entry.world.retire_entity(card).unwrap();
        }
        for _ in 0..4 {
            put(&mut g, "daring-poro", A, SeatZone::Deck);
        }
        let eligible = put(&mut g, "b-f-sword", A, SeatZone::Deck);
        let sixth = put(&mut g, "b-f-sword", A, SeatZone::Deck);
        let spell = put(&mut g, "command-attack", A, SeatZone::Hand);
        let mut s = Session::new(g);
        select(&mut s, spell);
        choose(&mut s, |a| a.aux == 1);
        settle(&mut s);
        assert_eq!(candidates(&mut s), [eligible]);
        select(&mut s, eligible);
        settle(&mut s);
        let g = s.duel();
        assert_eq!(
            g.world().locate(eligible.entity).unwrap().zone,
            zone(g, SeatZone::Hand)
        );
        assert_eq!(g.zone_members(deck).unwrap()[0], sixth);
    }

    fn power_left(g: &Game<'_>) -> u32 {
        RuneDomain::ALL
            .into_iter()
            .map(|domain| g.resources.amount(A, g.rules.runes.power(domain)).unwrap())
            .sum()
    }

    // spell-quotes-from-exact-chosen-targets. Pay only after both targets and the price election are locked.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn irelia_graceful_discount_uses_the_actual_chosen_ally_and_preserves_both_prices() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for energy in [None, Some(0u16), Some(1)] {
            let mut g = funded(&pack);
            let normal = put(&mut g, "daring-poro", A, SeatZone::Base);
            let champion = put(&mut g, "irelia-graceful", A, SeatZone::Base);
            let enemy = put(&mut g, "mountain-drake", B, SeatZone::Base);
            let spell = put(&mut g, "ntofo-strikes", A, SeatZone::Hand);
            let power = power_left(&g);
            let mut s = Session::new(g);
            select(&mut s, spell);
            select(&mut s, if energy.is_some() { champion } else { normal });
            select(&mut s, enemy);
            if let Some(rebate) = energy {
                assert_eq!(power_left(s.duel()), power);
                choose(&mut s, |action| {
                    action.aux == rebate && action.cost_ref == 1 - rebate
                });
            }
            settle(&mut s);
            let g = s.duel();
            assert_eq!(
                g.resources.amount(A, g.rules.runes.energy()),
                Some(18 + u32::from(energy.unwrap_or(0)))
            );
            assert_eq!(power_left(g), power - u32::from(energy != Some(0)));
            assert_eq!(damage(g, enemy), 2);
        }
    }

    // A committed mode, destination or repeat may be affordable only because
    // one of its selected objects grants an energy reduction.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn irelia_graceful_keeps_low_resource_modes_zones_and_repeat_choices() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for (card, energy) in [("sanction", 2), ("stare-down", 1), ("feral-strength", 3)] {
            let mut g = funded(&pack);
            let resource = g.rules.runes.energy();
            g.resources.set(A, resource, energy).unwrap();
            for rune in g.zone_members(zone(&g, SeatZone::Runes)).unwrap() {
                g.entry.world.retire_entity(rune).unwrap();
            }
            let champion = put(&mut g, "irelia-graceful", A, SeatZone::Base);
            put(&mut g, "daring-poro", A, SeatZone::Base);
            let spell = put(&mut g, card, A, SeatZone::Hand);
            let mut s = Session::new(g);
            select(&mut s, spell);
            // The first option chooses empower, the first field, or paid Repeat.
            choose(&mut s, |_| true);
            if card == "feral-strength" {
                select(&mut s, champion);
            } else {
                assert_eq!(candidates(&mut s), [champion]);
            }
            select(&mut s, champion);
            settle(&mut s);
            assert_eq!(s.duel().resources.amount(A, resource), Some(0), "{card}");
            if card == "feral-strength" {
                assert_eq!(might(s.duel(), champion), 8);
            }
        }
    }

    // Additional Power is already part of the total when the chosen source offers its reduction.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn chronobreak_counts_the_chosen_group_before_irelia_reduces_the_cost() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let champion = put(&mut g, "irelia-graceful", A, SeatZone::Base);
        let spell = put(&mut g, "chronobreak", A, SeatZone::Hand);
        let power = power_left(&g);
        let mut s = Session::new(g);
        select(&mut s, spell);
        select(&mut s, champion);
        choose(&mut s, |a| a.aux == 0 && a.cost_ref == 1);
        assert_eq!(power_left(s.duel()), power);
        assert_eq!(
            s.duel().resources.amount(A, s.duel().rules.runes.energy()),
            Some(18)
        );
        settle(&mut s);
        choose(&mut s, |_| true);
        settle(&mut s);
        let g = s.duel();
        assert_eq!(
            g.world().locate(champion.entity).unwrap().zone,
            zone(g, SeatZone::Base)
        );
    }

    // chronobreak-owner-order. All departures have completed before turn-order owners choose independently.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn chronobreak_banishes_together_and_lets_each_owner_order_their_plays() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let field = g.zones().fields[0];
        let stolen = place(&mut g, "riftbound:daring-poro", B, field);
        g.entry.world.set_controller(stolen.entity, A).unwrap();
        let first = put(&mut g, "daring-poro", A, SeatZone::Base);
        let second = put(&mut g, "daring-poro", A, SeatZone::Base);
        let spell = put(&mut g, "chronobreak", A, SeatZone::Hand);
        let power = power_left(&g);
        let mut s = Session::new(g);
        select(&mut s, spell);
        let targets = candidates(&mut s);
        assert_eq!(targets.len(), 3);
        submit(&mut s, SessionInput::Set(vec![0, 1, 2]));
        assert_eq!(power_left(s.duel()), power - 3);
        assert_eq!(settle(&mut s).actor, A);
        let g = s.duel();
        for (card, owner) in [(first, A), (second, A), (stolen, B)] {
            assert_eq!(
                g.world().locate(card.entity).unwrap().zone,
                g.zones().owned(owner, SeatZone::Banish).unwrap()
            );
        }
        let base = zone(g, SeatZone::Base);
        let selected = g.world().bind_entity(second.entity).unwrap();
        select(&mut s, selected);
        for (owner, id, destination) in [(A, second, base), (A, first, base), (B, stolen, field)] {
            assert_eq!(settle(&mut s).actor, owner);
            assert!(
                candidates(&mut s)
                    .iter()
                    .all(|card| card.entity == id.entity)
            );
            choose(&mut s, |a| a.aux == u16::from(destination.0));
        }
        settle(&mut s);
        let g = s.duel();
        assert_eq!(g.world().locate(stolen.entity).unwrap().zone, field);
        assert_eq!(g.world().locate(first.entity).unwrap().zone, base);
        assert_eq!(g.world().locate(second.entity).unwrap().zone, base);
        assert_eq!(g.resources.amount(A, g.rules.runes.energy()), Some(18));
    }
}
mod nocturne {
    use super::*;

    const NIGHT: &str = "nocturne-horrifying";

    fn prefix(game: &mut Game<'_>, seat: SeatId, cards: &[&str]) -> Vec<EntityRef> {
        let deck = game.zones().owned(seat, SeatZone::Deck).unwrap();
        for card in game.zone_members(deck).unwrap() {
            game.entry.world.retire_entity(card).unwrap();
        }
        cards
            .iter()
            .map(|&name| put(game, name, seat, SeatZone::Deck))
            .collect()
    }
    fn at(game: &Game<'_>, card: EntityRef) -> ZoneId {
        game.world().locate(card.entity).unwrap().zone
    }

    fn decide(s: &mut Session<'_>, yes: bool) {
        submit(s, SessionInput::Set(if yes { vec![0] } else { vec![] }));
        settle(s);
    }
    fn destination(s: &mut Session<'_>) {
        let base = zone(s.duel(), SeatZone::Base);
        choose(s, |a| {
            a.kind == SELECT_INSTRUCTED_UNIT_DESTINATION && a.aux == u16::from(base.0)
        });
        settle(s);
    }

    // Origins erratum, CR 370.1.c.1. Each private look has its own replacement.
    // The original Predict can only reorder survivors (CR 432.1.c.1).
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn private_prediction_replaces_multiple_positions_and_pays_only_for_accepted_play() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut game = funded(&pack);
        let spell = put(&mut game, "clairvoyance", A, SeatZone::Hand);
        let top = prefix(
            &mut game,
            A,
            &[
                NIGHT,
                "discipline",
                NIGHT,
                "discipline",
                "discipline",
                "daring-poro",
            ],
        );
        let mut s = Session::new(game);
        act(&mut s, spell, PriorityActionKind::PlaySpell, None);
        settle(&mut s);
        assert_eq!(candidates(&mut s), [top[0]]);
        assert!(s.observe(B).unwrap().known_deck_positions().is_empty());
        assert!(s.observe(B).unwrap().candidates().is_none());
        decide(&mut s, true);
        assert_eq!(at(s.duel(), top[0]), zone(s.duel(), SeatZone::Banish));
        decide(&mut s, true);
        assert_eq!(candidates(&mut s), [top[2]]);
        decide(&mut s, true);
        decide(&mut s, false);
        assert_eq!(candidates(&mut s), [top[1], top[3], top[4]]);
        let power = |g: &Game<'_>| {
            RuneDomain::ALL
                .iter()
                .map(|&domain| g.resources.amount(A, g.rules.runes.power(domain)).unwrap())
                .sum::<u32>()
        };
        let paid = power(s.duel());
        submit(&mut s, SessionInput::Set(vec![0, 1]));
        settle(&mut s);
        destination(&mut s);
        let g = s.duel();
        assert_eq!(at(g, top[0]), zone(g, SeatZone::Base));
        assert_eq!(at(g, top[2]), zone(g, SeatZone::Banish));
        assert_eq!(at(g, top[4]), zone(g, SeatZone::Hand));
        assert_eq!(at(g, top[5]), zone(g, SeatZone::Hand));
        assert_eq!(power(g), paid - 1);
        assert_eq!(g.resources.amount(A, g.rules.runes.energy()), Some(13));
    }

    // CR 425.1.a.2 and the erratum. Declining preserves the original reveal,
    // accepting removes only that card, without filling the gap with another.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn public_prefix_reconciles_the_bound_set_on_both_branches() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for replace in [true, false] {
            let mut game = funded(&pack);
            let spell = put(&mut game, "void-rush", A, SeatZone::Hand);
            let top = prefix(&mut game, A, &[NIGHT, "discipline", "daring-poro"]);
            let mut s = Session::new(game);
            act(&mut s, spell, PriorityActionKind::PlaySpell, None);
            settle(&mut s);
            assert_eq!(candidates(&mut s), [top[0]]);
            decide(&mut s, replace);
            if replace {
                decide(&mut s, false);
            }
            let remaining = &top[usize::from(replace)..2];
            assert_eq!(candidates(&mut s), remaining);
            assert_eq!(
                s.observe(B).unwrap().known_deck_positions().len(),
                remaining.len()
            );
            decide(&mut s, false);
            let g = s.duel();
            assert_eq!(
                at(g, top[0]),
                zone(
                    g,
                    if replace {
                        SeatZone::Banish
                    } else {
                        SeatZone::Hand
                    }
                )
            );
            assert_eq!(at(g, top[1]), zone(g, SeatZone::Hand));
            assert_eq!(at(g, top[2]), zone(g, SeatZone::Deck));
        }
    }

    // void-hatchling-prepares-the-deck-before-instructed-reveal. A private
    // preparatory look reads one position, then the reveal reads a fresh prefix.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn prepare_reveal_recycles_before_reading_the_actual_prefix() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut game = funded(&pack);
        put(&mut game, "void-hatchling", A, SeatZone::Base);
        let spell = put(&mut game, "void-rush", A, SeatZone::Hand);
        let top = prefix(
            &mut game,
            A,
            &["apprentice-mage", "discipline", "daring-poro"],
        );
        let mut s = Session::new(game);
        act(&mut s, spell, PriorityActionKind::PlaySpell, None);
        settle(&mut s);
        assert_eq!(candidates(&mut s), [top[0]]);
        assert!(s.observe(B).unwrap().known_deck_positions().is_empty());
        decide(&mut s, true);
        assert_eq!(candidates(&mut s), &top[1..]);
        assert_eq!(s.observe(B).unwrap().known_deck_positions().len(), 2);
        decide(&mut s, false);
        let g = s.duel();
        assert_eq!(at(g, top[0]), zone(g, SeatZone::Deck));
        assert_eq!(at(g, top[1]), zone(g, SeatZone::Hand));
        assert_eq!(at(g, top[2]), zone(g, SeatZone::Hand));
    }

    // A fresh, authenticated checkpoint must reproduce both replacement ballots
    // and the ordinary inspection that follows them, including both seats' views.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn inspection_checkpoint_round_trips_both_decisions_and_decline() {
        use checkpoint::{
            CheckpointRandom, MatchOrigin, observation_bytes, restore, save_with_policy,
            submit_journaled,
        };
        use tcg_core::deck_validator::LegalityPolicy;
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let raw: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
        )))
        .unwrap();
        let mut deck: DeckSpec = serde_json::from_value(raw["deck"].clone()).unwrap();
        let main = deck.sections.get_mut("main").unwrap();
        main[0].card_id = "riftbound:stacked-deck".into();
        main[1].card_id = "riftbound:nocturne-horrifying".into();
        // Maximum words keep each Fisher-Yates position fixed. The opening
        // draw leaves a single replacement in the next three positions.
        let origin = MatchOrigin {
            decks: [deck.clone(), deck],
            first: Some(A),
            random: CheckpointRandom::Scripted(vec![u64::MAX; 200]),
            mulligans: [vec![], vec![]],
        };
        let policy = LegalityPolicy::AllowBanned;
        assert!(origin.start(&pack).is_err());
        let mut session = origin.start_with_policy(&pack, policy).unwrap();
        let mut journal = vec![];
        let mut decisions = 0;
        for _ in 0..18 {
            let SessionProgress::Choice(request) = session.advance().unwrap() else {
                panic!("unexpected terminal")
            };
            let actor = request.actor;
            let view = session.observe(actor).unwrap();
            let options = view.candidates().unwrap();
            let input = if session.duel().inspection_pause.is_some() {
                let checkpoint =
                    save_with_policy(&pack, &session, &origin, &journal, policy).unwrap();
                let restored = restore(&pack, &checkpoint).unwrap();
                for seat in [A, B] {
                    assert_eq!(
                        observation_bytes(&restored, seat).unwrap(),
                        observation_bytes(&session, seat).unwrap()
                    );
                }
                assert_eq!(
                    save_with_policy(&pack, &restored, &origin, &journal, policy).unwrap(),
                    checkpoint
                );
                assert_eq!(actor, A);
                assert_eq!(options.len(), 1);
                assert!(session.observe(B).unwrap().candidates().is_none());
                decisions += 1;
                SessionInput::Set(if decisions == 1 { vec![0] } else { vec![] })
            } else if decisions == 2 {
                assert_eq!(options.len(), 2);
                let bytes = save_with_policy(&pack, &session, &origin, &journal, policy).unwrap();
                let restored = restore(&pack, &bytes).unwrap();
                assert_eq!(
                    observation_bytes(&restored, A).unwrap(),
                    observation_bytes(&session, A).unwrap()
                );
                return;
            } else {
                let option = options
                    .iter()
                    .position(|candidate| {
                        candidate.kind == PriorityActionKind::PlaySpell as u16
                            && actor == A
                            && matches!(session.duel().turn.priority().window(), Window::Main(_))
                    })
                    .or_else(|| {
                        options
                            .iter()
                            .position(|candidate| candidate.kind == PriorityActionKind::Pass as u16)
                    })
                    .unwrap_or_default();
                match view.choice_schema().unwrap() {
                    ChoiceSchema::Option => SessionInput::Option(option as u16),
                    ChoiceSchema::Set { min, .. } => SessionInput::Set((0..min).collect()),
                    other => panic!("unexpected opening selection {other:?}"),
                }
            };
            submit_journaled(&mut session, request, &input, &mut journal).unwrap();
        }
        panic!("did not reach both inspection decisions, reached {decisions}");
    }

    // Origins ending erratum. The first *revealed* unit stops the search. A
    // replacement consumed a card but did not reveal that unit.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn replaced_unit_does_not_stop_an_unbounded_reveal() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut game = funded(&pack);
        put(&mut game, "dazzling-aurora", A, SeatZone::Base);
        let top = prefix(
            &mut game,
            A,
            &["discipline", NIGHT, "apprentice-mage", "daring-poro"],
        );
        game.begin_ending(A).unwrap();
        let mut s = Session::new(game);
        settle(&mut s);
        assert_eq!(candidates(&mut s), [top[1]]);
        decide(&mut s, true);
        decide(&mut s, false);
        destination(&mut s);
        let g = s.duel();
        assert_eq!(at(g, top[1]), zone(g, SeatZone::Banish));
        assert_eq!(at(g, top[2]), zone(g, SeatZone::Base));
        assert_eq!(
            g.world().members(zone(g, SeatZone::Deck)).unwrap(),
            &[top[3].entity, top[0].entity]
        );
    }

    // Vision is still a look. Replacing its only position exhausts that
    // inspection without accidentally starting a second one or burning out.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn vision_preserves_the_next_card_and_rejects_stale_and_wrong_seat_answers() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut game = funded(&pack);
        let poro = put(&mut game, "mystic-poro", A, SeatZone::Hand);
        let top = prefix(&mut game, A, &[NIGHT, "discipline"]);
        let base = zone(&game, SeatZone::Base);
        let mut s = Session::new(game);
        act(&mut s, poro, PriorityActionKind::PlayUnit, Some(base));
        let request = settle(&mut s);
        assert_eq!(candidates(&mut s), [top[0]]);
        assert!(
            s.submit(B, request.request, &SessionInput::Set(vec![0]))
                .is_err()
        );
        assert!(
            s.submit(A, request.request, &SessionInput::Set(vec![1]))
                .is_err()
        );
        assert_eq!(candidates(&mut s), [top[0]]);
        decide(&mut s, true);
        assert!(
            s.submit(A, request.request, &SessionInput::Set(vec![0]))
                .is_err()
        );
        decide(&mut s, false);
        assert_eq!(at(s.duel(), top[0]), zone(s.duel(), SeatZone::Banish));
        assert_eq!(
            s.duel()
                .zone_members(zone(s.duel(), SeatZone::Deck))
                .unwrap(),
            [top[1]]
        );
        assert!(s.observe(A).unwrap().known_deck_positions().is_empty());
    }

    // An entire replaced prefix may leave no card for a mandatory pick. The
    // other player's private look and instructed play are unaffected.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn empty_prefix_does_not_force_a_nonexistent_selection() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut game = funded(&pack);
        let spell = put(&mut game, "promising-future", A, SeatZone::Hand);
        let ours = prefix(&mut game, A, &[NIGHT]);
        let theirs = prefix(&mut game, B, &["apprentice-mage"]);
        let base = game.zones().owned(B, SeatZone::Base).unwrap();
        let mut s = Session::new(game);
        act(&mut s, spell, PriorityActionKind::PlaySpell, None);
        settle(&mut s);
        assert_eq!(candidates(&mut s), ours);
        decide(&mut s, true);
        decide(&mut s, false);
        assert_eq!(next(&mut s).actor, B);
        assert_eq!(candidates(&mut s), theirs);
        select(&mut s, theirs[0]);
        settle(&mut s);
        choose(&mut s, |a| {
            a.kind == SELECT_INSTRUCTED_UNIT_DESTINATION && a.aux == u16::from(base.0)
        });
        settle(&mut s);
        assert_eq!(at(s.duel(), theirs[0]), base);
        assert_eq!(at(s.duel(), ours[0]), zone(s.duel(), SeatZone::Banish));
    }

    // The pinned Standard snapshot contains 15 main-deck and 7 battlefield
    // bans. AllowBanned is independent of implementation coverage.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn archived_constructed_every_ban_requires_waiver_and_still_checks_section_size() {
        use crate::deck::{validate_constructed, validate_constructed_with_policy};
        use tcg_core::deck_validator::{DeckViolation, LegalityPolicy};
        use tcg_pack::{ArchivedLegalityStatus, DeckEntry, LegalityStatus};
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let fury_mind = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../tcg_database/games/riftbound/decks/tournament/budapest-08.json"
        ));
        let calm_chaos = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../tcg_database/games/riftbound/decks/tournament/manila-riven.json"
        ));
        let order_body = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../tcg_database/games/riftbound/decks/tournament/shanghai-fiora.json"
        ));
        let mut tested = 0;
        for (card, legality) in pack.body.cards.iter().zip(pack.body.legality.cards.iter()) {
            if !matches!(legality.status, ArchivedLegalityStatus::Banned) {
                continue;
            }
            let key = pack.body.strings[card.card_id.to_native() as usize].as_str();
            let (fixture, section) = match key.trim_start_matches("riftbound:") {
                "aspirant-s-climb"
                | "emperor-s-dais"
                | "obelisk-of-power"
                | "reaver-s-row"
                | "star-spring"
                | "the-arena-s-greatest"
                | "the-dreaming-tree" => (fury_mind, "battlefields"),
                "baited-hook" | "dazzling-aurora" => (order_body, "main"),
                "brynhir-thundersong" | "draven-vanquisher" | "ekko-recurrent" => {
                    (fury_mind, "main")
                }
                _ => (calm_chaos, "main"),
            };
            let raw: serde_json::Value = serde_json::from_str(fixture).unwrap();
            let mut deck: DeckSpec = serde_json::from_value(raw["deck"].clone()).unwrap();
            validate_constructed(&pack, &deck).unwrap();
            let slots = deck.sections.get_mut(section).unwrap();
            slots[0].count -= 1;
            slots.retain(|e| e.count != 0);
            slots.push(DeckEntry {
                card_id: key.into(),
                count: 1,
                preferred_printing_id: None,
            });
            let errors = validate_constructed(&pack, &deck).unwrap_err();
            assert!(
                matches!(
                    errors.as_slice(),
                    [DeckViolation::CardNotLegal {
                        status: LegalityStatus::Banned,
                        ..
                    }]
                ),
                "{key} {errors:?}"
            );
            validate_constructed_with_policy(&pack, &deck, LegalityPolicy::AllowBanned)
                .unwrap_or_else(|e| panic!("{key} {e:?}"));
            deck.sections.get_mut(section).unwrap().pop();
            assert!(matches!(
                validate_constructed_with_policy(&pack, &deck, LegalityPolicy::AllowBanned)
                    .unwrap_err()
                    .as_slice(),
                [DeckViolation::SectionCount { .. }]
            ));
            tested += 1;
        }
        assert_eq!(tested, 22);
    }

    // The reflexive buff belongs only to the inspection that revealed and drew
    // the qualifying unit. A second copy on the board must not observe the event.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn ivern_nurturer_draws_only_a_unit_and_buffs_on_qualifying_reveal() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for chosen in [None, Some(1usize), Some(2)] {
            let mut game = funded(&pack);
            let ivern = put(&mut game, "ivern-nurturer", A, SeatZone::Hand);
            let ally = put(&mut game, "ivern-nurturer", A, SeatZone::Base);
            put(&mut game, "ivern-nurturer", B, SeatZone::Base);
            let top = prefix(
                &mut game,
                A,
                &[
                    "discipline",
                    "apprentice-mage",
                    "daring-poro",
                    "daring-poro",
                ],
            );
            let base = zone(&game, SeatZone::Base);
            let mut s = Session::new(game);
            act(&mut s, ivern, PriorityActionKind::PlayUnit, Some(base));
            settle(&mut s);
            assert_eq!(
                s.duel().resources.amount(A, s.duel().rules.runes.energy()),
                Some(15)
            );
            assert_eq!(
                s.duel()
                    .resources
                    .amount(A, s.duel().rules.runes.power(RuneDomain::Calm)),
                Some(3)
            );
            assert_eq!(candidates(&mut s), &top[1..3]);
            if let Some(i) = chosen {
                select(&mut s, top[i]);
            } else {
                submit(&mut s, SessionInput::Set(vec![]));
            }
            settle(&mut s);
            if chosen == Some(2) {
                let friendly = candidates(&mut s);
                assert_eq!(friendly.len(), 2);
                assert!(friendly.contains(&ally));
                select(&mut s, ally);
                settle(&mut s);
            }
            let g = s.duel();
            assert_eq!(might(g, ally), if chosen == Some(2) { 5 } else { 4 });
            assert_eq!(g.zone_members(zone(g, SeatZone::Deck)).unwrap()[0], top[3]);
            assert!(g.pending_triggers().is_empty());
            if let Some(i) = chosen {
                assert_eq!(at(g, top[i]), zone(g, SeatZone::Hand));
            }
        }
    }

    // Blind Fury instructs the opponent to reveal. Its caster does not control
    // either replacement, including the top-card look performed first.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn opponent_reveals_with_their_own_replacements_and_preserves_ownership() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut game = funded(&pack);
        let spell = put(&mut game, "blind-fury", A, SeatZone::Hand);
        put(&mut game, "void-hatchling", B, SeatZone::Base);
        let top = prefix(&mut game, B, &["discipline", NIGHT, "daring-poro"]);
        let mut s = Session::new(game);
        act(&mut s, spell, PriorityActionKind::PlaySpell, None);
        assert_eq!(settle(&mut s).actor, B);
        assert_eq!(candidates(&mut s), [top[0]]);
        assert!(s.observe(A).unwrap().known_deck_positions().is_empty());
        decide(&mut s, true);
        assert_eq!(next(&mut s).actor, B);
        assert_eq!(candidates(&mut s), [top[1]]);
        decide(&mut s, true);
        assert_eq!(next(&mut s).actor, B);
        decide(&mut s, false);
        let g = s.duel();
        assert_eq!(at(g, top[1]), g.zones().owned(B, SeatZone::Banish).unwrap());
        assert_eq!(
            g.world()
                .members(g.zones().owned(B, SeatZone::Deck).unwrap())
                .unwrap(),
            &[top[2].entity, top[0].entity]
        );
    }

    // The look and a later reveal of the chosen card are separate events.
    // A replaced reveal produces no Draw and no qualifying reflexive trigger.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn optional_reveal_of_a_chosen_unit_rechecks_the_current_deck_object() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut game = funded(&pack);
        let ivern = put(&mut game, "ivern-nurturer", A, SeatZone::Hand);
        let base = zone(&game, SeatZone::Base);
        let top = prefix(
            &mut game,
            A,
            &[NIGHT, "daring-poro", "discipline", "discipline"],
        );
        let mut s = Session::new(game);
        act(&mut s, ivern, PriorityActionKind::PlayUnit, Some(base));
        settle(&mut s);
        assert_eq!(candidates(&mut s), [top[0]]);
        decide(&mut s, false);
        assert_eq!(candidates(&mut s), &top[..2]);
        select(&mut s, top[0]);
        settle(&mut s);
        assert_eq!(candidates(&mut s), [top[0]]);
        decide(&mut s, true);
        decide(&mut s, false);
        let g = s.duel();
        assert_eq!(at(g, top[0]), zone(g, SeatZone::Banish));
        assert_eq!(g.zone_members(zone(g, SeatZone::Deck)).unwrap()[0], top[3]);
        assert!(g.pending_triggers().is_empty());
    }

    // A private look made by the first preparatory replacement can itself be
    // replaced. The next one sees the new top; only the final prefix is public.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn nested_preparation_and_replacement_do_not_publish_intermediate_choices() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut game = funded(&pack);
        for _ in 0..2 {
            put(&mut game, "void-hatchling", A, SeatZone::Base);
        }
        let spell = put(&mut game, "void-rush", A, SeatZone::Hand);
        let top = prefix(
            &mut game,
            A,
            &[NIGHT, "apprentice-mage", "discipline", "daring-poro"],
        );
        let mut s = Session::new(game);
        act(&mut s, spell, PriorityActionKind::PlaySpell, None);
        settle(&mut s);
        for (choice, card, yes) in [
            (InspectionChoice::Banish, top[0], true),
            (InspectionChoice::Play, top[0], false),
            (InspectionChoice::Recycle, top[1], true),
        ] {
            assert_eq!(s.observe(A).unwrap().inspection_choice(), Some(choice));
            assert_eq!(s.observe(B).unwrap().inspection_choice(), None);
            assert!(s.observe(B).unwrap().known_deck_positions().is_empty());
            let view = s.observe(A).unwrap();
            let action = &view.candidates().unwrap()[0];
            assert_eq!(action.flags, choice as u16);
            assert_eq!(action.cost_ref, u16::from(choice == InspectionChoice::Play));
            assert_eq!(candidates(&mut s)[0].entity, card.entity);
            decide(&mut s, yes);
        }
        assert_eq!(candidates(&mut s), &top[2..]);
        assert_eq!(s.observe(B).unwrap().known_deck_positions().len(), 2);
        decide(&mut s, false);
        assert_eq!(at(s.duel(), top[0]), zone(s.duel(), SeatZone::Banish));
        assert_eq!(at(s.duel(), top[1]), zone(s.duel(), SeatZone::Deck));
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn replacement_accepts_each_single_power_domain_in_place_of_the_printed_cost() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for single in RuneDomain::ALL {
            let mut game = funded(&pack);
            for power in RuneDomain::ALL {
                game.resources
                    .set(A, game.rules.runes.power(power), u32::from(single == power))
                    .unwrap();
            }
            let poro = put(&mut game, "mystic-poro", A, SeatZone::Hand);
            let top = prefix(&mut game, A, &[NIGHT, "discipline"]);
            let base = zone(&game, SeatZone::Base);
            let mut s = Session::new(game);
            act(&mut s, poro, PriorityActionKind::PlayUnit, Some(base));
            settle(&mut s);
            let energy = s.duel().rules.runes.energy();
            let balance = s.duel().resources.amount(A, energy);
            decide(&mut s, true);
            assert_eq!(
                s.observe(A).unwrap().inspection_choice(),
                Some(InspectionChoice::Play)
            );
            decide(&mut s, true);
            destination(&mut s);
            let g = s.duel();
            assert_eq!(at(g, top[0]), base);
            let entered = g.world().bind_entity(top[0].entity).unwrap();
            assert_eq!(
                g.has_keyword(entered, pack_symbol(g.pack, "keyword", "Ganking").unwrap()),
                Some(true)
            );
            assert_eq!(g.resources.amount(A, energy), balance);
            assert_eq!(g.resources.amount(A, g.rules.runes.power(single)), Some(0));
        }
    }

    // Use the same response on several unrelated paid spells. The change of
    // controller is immediate, but the old declarations survive until commit.
    fn take_and_remake(s: &mut Session<'_>, reply: EntityRef) -> ChainId {
        if next(s).actor == A {
            pass(s);
        }
        let mut g = s.duel().clone();
        let lower = g.turn.priority().chain().last().unwrap().id;
        g.cast(SpellChoice {
            actor: B,
            source: reply,
            targets: &[],
            chain_target: Some(lower),
        })
        .unwrap();
        *s = Session::new(g);
        assert_eq!(settle(s).actor, B);
        submit(s, SessionInput::Option(1));
        assert_eq!(next(s).actor, B);
        submit(s, SessionInput::Option(1));
        lower
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn remake_changes_mode_and_binds_new_players_gear_and_destination_atomically() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let site = g.zones().fields[1];
        let gear = put(&mut g, "blossoming-dreamroot", B, SeatZone::Base);
        put(&mut g, "blossoming-dreamroot", A, SeatZone::Base);
        let spell = put(&mut g, "command-attack", A, SeatZone::Hand);
        let reply = put(&mut g, "rebuttal", B, SeatZone::Hand);
        let mut s = Session::new(g);
        select(&mut s, spell);
        choose(&mut s, |a| a.aux == 1);
        let id = take_and_remake(&mut s, reply);
        choose(&mut s, |a| a.aux == 0);
        assert_eq!(candidates(&mut s), [gear]);
        select(&mut s, gear);
        let request = next(&mut s);
        assert!(
            s.submit(B, request.request, &SessionInput::Option(u16::MAX))
                .is_err()
        );
        let entry = s
            .duel()
            .turn
            .priority()
            .chain()
            .iter()
            .find(|e| e.id == id)
            .unwrap();
        let Item::Spell(pending) = &entry.payload else {
            panic!()
        };
        assert_eq!(pending.paid.modes, [1]);
        assert!(pending.paid.targets.is_empty());
        choose(&mut s, |a| a.aux == u16::from(site.0));
        settle(&mut s);
        assert_eq!(s.duel().entity_zone(gear), Some(site));
        assert_eq!(at(s.duel(), spell), zone(s.duel(), SeatZone::Trash));
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn remake_only_offers_a_counter_mode_if_an_earlier_spell_can_be_chosen() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for stacked in [true, false] {
            let mut g = funded(&pack);
            let base = g.zones().owned(B, SeatZone::Base).unwrap();
            let first = put(&mut g, "rousing-display", A, SeatZone::Hand);
            let spell = put(&mut g, "flurry-of-feathers", A, SeatZone::Hand);
            let reply = put(&mut g, "rebuttal", B, SeatZone::Hand);
            let mut s = Session::new(g);
            if stacked {
                select(&mut s, first);
                choose(&mut s, |a| a.kind == show_off::SKIP_SHOW_OFF);
                if next(&mut s).actor == B {
                    pass(&mut s);
                }
            }
            select(&mut s, spell);
            choose(&mut s, |a| a.aux == 1);
            take_and_remake(&mut s, reply);
            assert_eq!(next(&mut s).actor, B);
            assert_eq!(
                s.observe(B).unwrap().candidates().unwrap().len(),
                if stacked { 2 } else { 1 }
            );
            choose(&mut s, |a| a.aux == u16::from(!stacked));
            if stacked {
                let target = s.duel().turn.priority().chain().first().unwrap().id;
                choose(&mut s, |a| u32::from(a.aux) == target.get());
            }
            settle(&mut s);
            let g = s.duel();
            assert_eq!(
                g.zone_members(base).unwrap().len(),
                if stacked { 0 } else { 4 }
            );
            assert!(g.zone_members(zone(g, SeatZone::Base)).unwrap().is_empty());
            assert_eq!(at(g, spell), zone(g, SeatZone::Trash));
            assert_eq!(
                at(g, first),
                zone(
                    g,
                    if stacked {
                        SeatZone::Trash
                    } else {
                        SeatZone::Hand
                    }
                )
            );
        }
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn remake_respects_same_controller_and_prunes_impossible_pairs() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for paired in [true, false] {
            let mut g = funded(&pack);
            let old = put(&mut g, "daring-poro", A, SeatZone::Base);
            let gear = put(&mut g, "long-sword", A, SeatZone::Base);
            let new = put(&mut g, "veteran-poro", B, SeatZone::Base);
            let other = paired.then(|| put(&mut g, "long-sword", B, SeatZone::Base));
            let spell = put(&mut g, "angle-shot", A, SeatZone::Hand);
            let reply = put(&mut g, "rebuttal", B, SeatZone::Hand);
            let mut s = Session::new(g);
            select(&mut s, spell);
            select(&mut s, old);
            select(&mut s, gear);
            take_and_remake(&mut s, reply);
            assert_eq!(candidates(&mut s).contains(&new), paired);
            select(&mut s, if paired { new } else { old });
            let target = other.unwrap_or(gear);
            assert_eq!(candidates(&mut s), [target]);
            select(&mut s, target);
            settle(&mut s);
            assert_eq!(at(s.duel(), spell), zone(s.duel(), SeatZone::Trash));
        }
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn remake_keeps_the_disclosure_but_reselects_the_secondary_targets() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let old = put(&mut g, "daring-poro", A, SeatZone::Base);
        let new = put(&mut g, "veteran-poro", B, SeatZone::Base);
        let initial = might(&g, new);
        let donor = put(&mut g, "long-sword", A, SeatZone::Hand);
        let old_rune = put(&mut g, "mind-rune", A, SeatZone::Runes);
        let new_rune = put(&mut g, "mind-rune", B, SeatZone::Runes);
        for rune in [old_rune, new_rune] {
            g.entry
                .world
                .set_orientation(rune.entity, crate::turn::EXHAUSTED)
                .unwrap();
        }
        let spell = put(&mut g, "battle-preparations", A, SeatZone::Hand);
        let reply = put(&mut g, "rebuttal", B, SeatZone::Hand);
        let mut s = Session::new(g);
        select(&mut s, spell);
        select(&mut s, donor);
        select(&mut s, old);
        select(&mut s, old_rune);
        take_and_remake(&mut s, reply);
        select(&mut s, new);
        select(&mut s, new_rune);
        assert!(!candidates(&mut s).contains(&new_rune));
        submit(&mut s, SessionInput::Set(vec![]));
        settle(&mut s);
        let g = s.duel();
        assert_eq!(might(g, new), initial + 2);
        assert_eq!(
            g.world().resolve_entity(new_rune).unwrap().orientation,
            READY
        );
        assert_eq!(
            g.world().resolve_entity(old_rune).unwrap().orientation,
            crate::turn::EXHAUSTED
        );
        assert_eq!(at(g, donor), zone(g, SeatZone::Hand));
    }

    // "Each player reveals" differs from the caster revealing the opponent's
    // deck. The owner receives a replacement only when that owner is the viewer.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn each_player_reveals_in_their_own_name() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        advance_turn(&mut g, A);
        g.begin_ending(B).unwrap();
        g.finish_ending().unwrap();
        put(&mut g, "mechanical-bandit", A, SeatZone::Base);
        let ours = prefix(&mut g, A, &["discipline", "daring-poro", "daring-poro"]);
        let theirs = prefix(&mut g, B, &[NIGHT, "daring-poro"]);
        let mut s = Session::new(g);
        assert_eq!(settle(&mut s).actor, B);
        assert_eq!(candidates(&mut s), [theirs[0]]);
        assert_eq!(
            s.observe(B).unwrap().inspection_choice(),
            Some(InspectionChoice::Banish)
        );
        decide(&mut s, true);
        decide(&mut s, false);
        let g = s.duel();
        assert_eq!(at(g, ours[0]), zone(g, SeatZone::Hand));
        assert_eq!(
            at(g, theirs[0]),
            g.zones().owned(B, SeatZone::Banish).unwrap()
        );
        assert_eq!(
            at(g, theirs[1]),
            g.zones().owned(B, SeatZone::Deck).unwrap()
        );
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn an_opponents_top_card_is_not_the_revealers_own_replacement() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let base = zone(&g, SeatZone::Base);
        let caster = put(&mut g, "drakehound-packmaster", A, SeatZone::Hand);
        put(&mut g, "void-hatchling", A, SeatZone::Base);
        let top = prefix(&mut g, B, &[NIGHT, "daring-poro"]);
        let mut s = Session::new(g);
        act(&mut s, caster, PriorityActionKind::PlayUnit, Some(base));
        if matches!(
            settle(&mut s).phase,
            SessionPhase::Priority(PriorityPrompt::TriggerFee { .. })
        ) {
            choose(&mut s, |a| a.kind == SKIP_TRIGGER_FEE);
        }
        let request = settle(&mut s);
        assert_eq!(request.actor, A, "{request:?}");
        assert_eq!(
            s.observe(A).unwrap().inspection_choice(),
            Some(InspectionChoice::Recycle),
            "{request:?}"
        );
        assert_eq!(candidates(&mut s), [top[0]]);
        assert_eq!(s.observe(B).unwrap().inspection_choice(), None);
        decide(&mut s, false);
        destination(&mut s);
        let g = s.duel();
        assert_eq!(at(g, top[0]), base);
        let entered = g.world().bind_entity(top[0].entity).unwrap();
        assert_eq!(g.owner(entered), Some(B));
        assert_eq!(g.controller(entered), Some(A));
    }

    // The destination and the mandatory second target are re-evaluated for
    // the new player. The original caster had no access to the level bonus.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn remake_checks_required_if_available_and_the_new_destination() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let [old_site, new_site] = g.zones().fields;
        let old = put(&mut g, "daring-poro", B, SeatZone::Base);
        let new = put(&mut g, "veteran-poro", A, SeatZone::Base);
        let stunned = put(&mut g, "veteran-poro", A, SeatZone::Base);
        let spell = put(&mut g, "skyward-strike", A, SeatZone::Hand);
        let reply = put(&mut g, "rebuttal", B, SeatZone::Hand);
        let xp = tcg_core::play::ResourceId(
            pack_symbol(g.pack, "resource", "experience").unwrap() as u8
        );
        g.resources.set(B, xp, 6).unwrap();
        let mut s = Session::new(g);
        select(&mut s, spell);
        select(&mut s, old);
        choose(&mut s, |a| a.subject.is_none());
        choose(&mut s, |a| a.aux == u16::from(old_site.0));
        take_and_remake(&mut s, reply);
        select(&mut s, new);
        assert_eq!(next(&mut s).actor, B);
        assert_eq!(
            s.observe(B).unwrap().choice_schema(),
            Some(ChoiceSchema::Option)
        );
        select(&mut s, stunned);
        choose(&mut s, |a| a.aux == u16::from(new_site.0));
        settle(&mut s);
        assert_eq!(at(s.duel(), new), new_site);
        assert_eq!(s.duel().can_assign_combat_damage(stunned), Some(false));
    }

    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn remake_optional_cross_location_target_excludes_the_selected_site() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let site = g.zones().fields[0];
        let enemy = place(&mut g, "riftbound:veteran-poro", B, site);
        let ally = place(&mut g, "riftbound:daring-poro", A, site);
        let remote = put(&mut g, "veteran-poro", B, SeatZone::Base);
        let spell = put(&mut g, "zenith-blade", A, SeatZone::Hand);
        let reply = put(&mut g, "rebuttal", B, SeatZone::Hand);
        let mut s = Session::new(g);
        select(&mut s, spell);
        select(&mut s, enemy);
        choose(&mut s, |a| a.subject.is_none());
        take_and_remake(&mut s, reply);
        select(&mut s, ally);
        assert_eq!(candidates(&mut s), [remote]);
        submit(&mut s, SessionInput::Set(vec![]));
        settle(&mut s);
        assert_eq!(s.duel().can_assign_combat_damage(ally), Some(false));
        assert_eq!(
            at(s.duel(), remote),
            s.duel().zones().owned(B, SeatZone::Base).unwrap()
        );
    }

    // The new caster cannot buy more targets or drop a mandatory target. The
    // old player's paid count, not the new caster's resources, sets the limit.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn remake_locks_the_size_of_the_group_paid_for_as_an_additional_cost() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let mine = [0, 1].map(|_| put(&mut g, "daring-poro", A, SeatZone::Base));
        let theirs = [0, 1, 2].map(|_| put(&mut g, "veteran-poro", B, SeatZone::Base));
        let spell = put(&mut g, "chronobreak", A, SeatZone::Hand);
        let reply = put(&mut g, "rebuttal", B, SeatZone::Hand);
        let mut s = Session::new(g);
        select(&mut s, spell);
        assert_eq!(candidates(&mut s), mine);
        submit(&mut s, SessionInput::Set(vec![0, 1]));
        let id = take_and_remake(&mut s, reply);
        let power = |g: &Game<'_>| {
            RuneDomain::ALL
                .iter()
                .map(|&d| g.resources.amount(B, g.rules.runes.power(d)).unwrap())
                .sum::<u32>()
        };
        let balance = power(s.duel());
        assert_eq!(candidates(&mut s), theirs);
        select(&mut s, theirs[2]);
        assert_eq!(candidates(&mut s), &theirs[..2]);
        assert_eq!(
            s.observe(B).unwrap().choice_schema(),
            Some(ChoiceSchema::Option)
        );
        select(&mut s, theirs[0]);
        next(&mut s);
        let entry = s
            .duel()
            .turn
            .priority()
            .chain()
            .iter()
            .find(|e| e.id == id)
            .unwrap();
        let Item::Spell(paid) = &entry.payload else {
            panic!()
        };
        assert_eq!(paid.paid.targets[0].objects, [theirs[2], theirs[0]]);
        assert_eq!(paid.finalized_by, A);
        assert_eq!(power(s.duel()), balance);
    }

    // CR 388–389. A response can remove the source before the inspection,
    // but its resolving instruction may still create the targeted trigger.
    #[test]
    #[ignore = "requires Phase B pack at TCG_RIFTBOUND_V136_PACK"]
    fn ivern_linked_trigger_survives_a_response_returning_the_source() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let base = zone(&g, SeatZone::Base);
        let ally = put(&mut g, "daring-poro", A, SeatZone::Base);
        let before = might(&g, ally);
        let unit = put(&mut g, "ivern-nurturer", A, SeatZone::Hand);
        let response = put(&mut g, "retreat", A, SeatZone::Hand);
        let top = prefix(&mut g, A, &["daring-poro", "discipline", "discipline"]);
        let mut s = Session::new(g);
        act(&mut s, unit, PriorityActionKind::PlayUnit, Some(base));
        for _ in 0..10 {
            let request = next(&mut s);
            if request.actor == A
                && s.duel()
                    .turn
                    .priority()
                    .chain()
                    .last()
                    .is_some_and(|e| matches!(e.payload, Item::Trigger { .. }))
            {
                break;
            }
            if matches!(request.phase, SessionPhase::TriggerOrder) {
                choose(&mut s, |_| true);
            } else {
                pass(&mut s);
            }
        }
        let entered = s.duel().world().bind_entity(unit.entity).unwrap();
        act(&mut s, response, PriorityActionKind::PlaySpell, None);
        select(&mut s, entered);
        settle(&mut s);
        assert_eq!(at(s.duel(), unit), zone(s.duel(), SeatZone::Hand));
        select(&mut s, top[0]);
        settle(&mut s);
        assert_eq!(candidates(&mut s), [ally]);
        select(&mut s, ally);
        settle(&mut s);
        assert_eq!(might(s.duel(), ally), before + 1);
    }
}
mod rules {
    use super::super::{
        instructed_units::{SELECT_INSTRUCTED_UNIT, SELECT_INSTRUCTED_UNIT_DESTINATION},
        trigger_fee::{PAY_TRIGGER_FEE, SKIP_TRIGGER_FEE},
    };
    use super::*;
    fn count(g: &Game<'_>, actor: SeatId, seat: SeatZone) -> usize {
        g.world()
            .members(g.zones().owned(actor, seat).unwrap())
            .unwrap()
            .len()
    }
    fn at(g: &Game<'_>, card: EntityRef) -> ZoneId {
        g.world().locate(card.entity).unwrap().zone
    }

    #[test]
    #[ignore = "requires V136 candidate pack"]
    fn rebuttal_control_keeps_original_payment_and_redeclares_or_counters() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for outcome in 0..4 {
            let mut g = funded(&pack);
            let old = if outcome == 3 {
                put(&mut g, "irelia-fervent", B, SeatZone::Base)
            } else {
                put(&mut g, "daring-poro", A, SeatZone::Base)
            };
            let new = put(&mut g, "daring-poro", B, SeatZone::Base);
            let stats = [might(&g, old), might(&g, new)];
            let spell = put(&mut g, "discipline", A, SeatZone::Hand);
            let reply = put(&mut g, "rebuttal", B, SeatZone::Hand);
            let mut s = Session::new(g);
            act(&mut s, spell, PriorityActionKind::PlaySpell, None);
            select(&mut s, old);
            pass(&mut s);
            let lower = s.duel().turn.priority().chain().last().unwrap().id;
            act(&mut s, reply, PriorityActionKind::PlaySpell, None);
            choose(&mut s, |choice| {
                choice.kind == crate::spells::SELECT_CHAIN_SPELL
            });
            let g = s.duel().clone();
            let paid = match &g.turn.priority().chain()[0].payload {
                Item::Spell(original) => original.paid.receipt.clone(),
                _ => panic!(),
            };
            let a_hand = count(&g, A, SeatZone::Hand);
            let b_hand = count(&g, B, SeatZone::Hand);
            let power = |g: &Game<'_>| {
                RuneDomain::ALL
                    .iter()
                    .map(|&c| g.resources.amount(B, g.rules.runes.power(c)).unwrap())
                    .sum::<u32>()
            };
            let before = power(&g);
            s = Session::new(g);
            assert_eq!(settle(&mut s).actor, B);
            submit(&mut s, SessionInput::Option(u16::from(outcome > 0)));
            if outcome != 0 {
                assert_eq!(next(&mut s).actor, B);
                let entry = s
                    .duel()
                    .turn
                    .priority()
                    .chain()
                    .iter()
                    .find(|e| e.id == lower)
                    .unwrap();
                assert_eq!(entry.controller, B);
                let Item::Spell(changed) = &entry.payload else {
                    panic!()
                };
                assert_eq!(s.duel().owner(changed.paid.source), Some(A));
                assert_eq!(changed.finalized_by, A);
                assert_eq!(changed.paid.receipt, paid);
                assert_eq!(power(s.duel()), before - 1);
                submit(&mut s, SessionInput::Option(u16::from(outcome >= 2)));
                if outcome >= 2 {
                    select(&mut s, if outcome == 2 { new } else { old });
                }
            }
            settle(&mut s);
            assert_eq!(count(s.duel(), A, SeatZone::Hand), a_hand);
            assert_eq!(
                count(s.duel(), B, SeatZone::Hand),
                b_hand + usize::from(outcome > 0)
            );
            assert_eq!(at(s.duel(), spell), zone(s.duel(), SeatZone::Trash));
            assert_eq!(
                might(s.duel(), old),
                stats[0] + 2 * i32::from(matches!(outcome, 1 | 3)) + i32::from(outcome == 3)
            );
            assert_eq!(might(s.duel(), new), stats[1] + 2 * i32::from(outcome == 2));
        }
    }

    #[test]
    #[ignore = "requires V136 candidate pack"]
    fn discard_only_replays_the_discarded_incarnation_if_paid() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for pay in [false, true] {
            let mut g = funded(&pack);
            let trap = put(&mut g, "flame-chompers", A, SeatZone::Hand);
            let other = put(&mut g, "flame-chompers", A, SeatZone::Trash);
            let trash = zone(&g, SeatZone::Trash);
            let base = zone(&g, SeatZone::Base);
            g.discard_hand_cards(A, &[trap], trash).unwrap();
            assert_eq!(g.pending_triggers.len(), 1);
            let mut s = Session::new(g);
            settle(&mut s);
            choose(&mut s, |c| {
                c.kind
                    == if pay {
                        PAY_TRIGGER_FEE
                    } else {
                        SKIP_TRIGGER_FEE
                    }
            });
            settle(&mut s);
            if pay {
                choose(&mut s, |c| c.kind == SELECT_INSTRUCTED_UNIT);
                settle(&mut s);
                choose(&mut s, |c| {
                    c.kind == SELECT_INSTRUCTED_UNIT_DESTINATION && c.aux == u16::from(base.0)
                });
                settle(&mut s);
            }
            assert_eq!(at(s.duel(), trap), if pay { base } else { trash });
            assert_eq!(at(s.duel(), other), trash);
        }
    }

    #[test]
    #[ignore = "requires V136 candidate pack"]
    fn altar_exhaust_draw_then_private_top_or_bottom() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for side in 0..2 {
            let mut g = funded(&pack);
            let altar = put(&mut g, "altar-of-memories", A, SeatZone::Base);
            let victim = put(&mut g, "daring-poro", A, SeatZone::Base);
            let chosen = put(&mut g, "daring-poro", A, SeatZone::Hand);
            let kill = put(&mut g, "lacerate", A, SeatZone::Hand);
            let mut s = Session::new(g);
            act(&mut s, kill, PriorityActionKind::PlaySpell, None);
            select(&mut s, victim);
            settle(&mut s);
            choose(&mut s, |c| c.kind == PAY_TRIGGER_FEE);
            settle(&mut s);
            select(&mut s, chosen);
            submit(&mut s, SessionInput::Option(side));
            settle(&mut s);
            let g = s.duel();
            assert_ne!(g.world().resolve_entity(altar).unwrap().orientation, READY);
            let deck = g.world().members(zone(g, SeatZone::Deck)).unwrap();
            assert_eq!(
                if side == 0 { deck.first() } else { deck.last() },
                Some(&chosen.entity)
            );
        }
    }

    #[test]
    #[ignore = "requires V136 candidate pack"]
    fn revealed_opponent_top_keeps_ownership_and_plays_for_the_new_controller() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        for (source, card) in [
            ("blind-fury", "daring-poro"),
            ("drakehound-packmaster", "discipline"),
            ("blind-fury", "altar-of-memories"),
        ] {
            let mut g = funded(&pack);
            let base = zone(&g, SeatZone::Base);
            let actor = put(&mut g, source, A, SeatZone::Hand);
            let target = put(&mut g, "daring-poro", A, SeatZone::Base);
            let initial = might(&g, target);
            let top = put(&mut g, card, B, SeatZone::Hand);
            let deck = g.zones().owned(B, SeatZone::Deck).unwrap();
            g.entry
                .world
                .move_entity(
                    top.entity,
                    Location {
                        zone: deck,
                        slot: 0,
                    },
                    IncarnationChange::Advance,
                )
                .unwrap();
            let mut s = Session::new(g);
            if source == "blind-fury" {
                act(&mut s, actor, PriorityActionKind::PlaySpell, None);
            } else {
                act(&mut s, actor, PriorityActionKind::PlayUnit, Some(base));
            }
            if matches!(
                settle(&mut s).phase,
                SessionPhase::Priority(PriorityPrompt::TriggerFee { .. })
            ) {
                choose(&mut s, |c| c.kind == SKIP_TRIGGER_FEE);
                settle(&mut s);
            }
            if card == "discipline" {
                select(&mut s, target);
                settle(&mut s);
                assert_eq!(might(s.duel(), target), initial + 2);
                assert_eq!(
                    at(s.duel(), top),
                    s.duel().zones().owned(B, SeatZone::Trash).unwrap()
                );
            } else {
                choose(&mut s, |c| {
                    c.kind == SELECT_INSTRUCTED_UNIT_DESTINATION && c.aux == u16::from(base.0)
                });
                settle(&mut s);
                let g = s.duel();
                let current = g.world().bind_entity(top.entity).unwrap();
                assert_eq!(g.owner(current), Some(B));
                assert_eq!(g.controller(current), Some(A));
                assert_eq!(at(g, top), base);
            }
        }
    }

    #[test]
    #[ignore = "requires V136 candidate pack"]
    fn rell_only_equipment_up_to_two_and_attach_on_completion() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let here = g.zones().fields[0];
        let host = place(&mut g, "riftbound:rell-magnetic", A, here);
        let gear = put(&mut g, "doran-s-blade", A, SeatZone::Hand);
        let trap = put(&mut g, "flame-chompers", A, SeatZone::Hand);
        let expensive = put(&mut g, "b-f-sword", A, SeatZone::Hand);
        let kind = g.event_kind("attack").unwrap();
        g.capture_event(&board_event(kind, A, Some(host)), |_, _| 0)
            .unwrap();
        let base = zone(&g, SeatZone::Base);
        let mut s = Session::new(g);
        settle(&mut s);
        let invalid = [trap, expensive].map(|c| public_projection_tests::handle(s.duel(), A, c));
        assert!(
            !s.observe(A)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .any(|c| c.subject.is_some_and(|h| invalid.contains(&h)))
        );
        select(&mut s, gear);
        settle(&mut s);
        choose(&mut s, |c| {
            c.kind == SELECT_INSTRUCTED_UNIT_DESTINATION && c.aux == u16::from(base.0)
        });
        settle(&mut s);
        let g = s.duel();
        let entered = g.world().bind_entity(gear.entity).unwrap();
        assert!(g.attachment_live(entered, host));
        assert_eq!(at(g, trap), zone(g, SeatZone::Hand));
    }

    #[test]
    #[ignore = "requires V136 candidate pack"]
    fn bone_skewer_reveals_to_chooser_then_opponent_is_forced_and_stunned() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let here = g.zones().fields[0];
        let relation = pack_symbol(g.pack, "relation", "site").unwrap();
        let field = g
            .view()
            .zone_members(g.zones().battlefield_cards)
            .unwrap()
            .into_iter()
            .find(|&x| g.view().associated_zone(relation, x) == Some(here))
            .unwrap();
        let spell = put(&mut g, "bone-skewer", A, SeatZone::Hand);
        let unit = put(&mut g, "daring-poro", B, SeatZone::Hand);
        let energy = g.rules.runes.energy();
        g.resources.set(B, energy, 0).unwrap();
        let mut s = Session::new(g);
        act(&mut s, spell, PriorityActionKind::PlaySpell, None);
        select(&mut s, field);
        assert_eq!(settle(&mut s).actor, A);
        select(&mut s, unit);
        assert_eq!(settle(&mut s).actor, B);
        choose(&mut s, |c| {
            c.kind == SELECT_INSTRUCTED_UNIT_DESTINATION && c.aux == u16::from(here.0)
        });
        settle(&mut s);
        let g = s.duel();
        let entered = g.world().bind_entity(unit.entity).unwrap();
        assert_eq!(g.entity_zone(entered), Some(here));
        assert_eq!(g.controller(entered), Some(B));
        assert_eq!(g.can_assign_combat_damage(entered), Some(false));
        assert_eq!(
            g.has_keyword(entered, pack_symbol(g.pack, "keyword", "Stun").unwrap()),
            Some(true)
        );
    }

    #[test]
    #[ignore = "requires V136 candidate pack"]
    fn concealed_bone_skewer_locks_the_site_and_allows_declining_after_reveal() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        let site = g.zones().fields[0];
        place(&mut g, "riftbound:veteran-poro", A, site);
        g.fields[0].controller = Some(A);
        g.sync_site_controllers();
        let spell = put(&mut g, "bone-skewer", A, SeatZone::Hand);
        let hidden = g
            .hide(crate::hidden::HideChoice {
                actor: A,
                source: spell,
                site,
            })
            .unwrap()
            .record
            .source;
        advance_turn(&mut g, A);
        advance_turn(&mut g, B);
        fund(&mut g);
        let unit = put(&mut g, "daring-poro", B, SeatZone::Hand);
        let mut s = Session::new(g);
        act(&mut s, hidden, PriorityActionKind::PlaySpell, None);
        let fields = candidates(&mut s);
        assert_eq!(fields.len(), 1);
        assert_eq!(
            s.duel().view().associated_zone(
                pack_symbol(s.duel().pack, "relation", "site").unwrap(),
                fields[0]
            ),
            Some(site)
        );
        select(&mut s, fields[0]);
        assert_eq!(settle(&mut s).actor, A);
        choose(&mut s, |c| {
            c.kind == instructed_units::DECLINE_INSTRUCTED_UNIT
        });
        settle(&mut s);
        assert_eq!(
            s.duel().entity_zone(unit),
            s.duel().zones().owned(B, SeatZone::Hand)
        );
        assert!(
            s.duel()
                .information_events
                .iter()
                .any(|event| matches!(event, InformationEvent::HandRevealed(_)))
        );
    }

    #[test]
    #[ignore = "requires V136 candidate pack"]
    fn rebuttal_has_no_takeover_without_an_additional_power() {
        let bytes = candidate_archive();
        let pack = read_pack(&bytes).unwrap();
        let mut g = funded(&pack);
        for domain in RuneDomain::ALL {
            g.resources
                .set(
                    B,
                    g.rules.runes.power(domain),
                    u32::from(domain == RuneDomain::Mind),
                )
                .unwrap();
        }
        let old = put(&mut g, "daring-poro", A, SeatZone::Base);
        let before = might(&g, old);
        let spell = put(&mut g, "discipline", A, SeatZone::Hand);
        let reply = put(&mut g, "rebuttal", B, SeatZone::Hand);
        let mut s = Session::new(g);
        act(&mut s, spell, PriorityActionKind::PlaySpell, None);
        select(&mut s, old);
        pass(&mut s);
        act(&mut s, reply, PriorityActionKind::PlaySpell, None);
        choose(&mut s, |choice| {
            choice.kind == crate::spells::SELECT_CHAIN_SPELL
        });
        settle(&mut s);
        assert_eq!(at(s.duel(), spell), zone(s.duel(), SeatZone::Trash));
        assert_eq!(might(s.duel(), old), before);
    }
}
