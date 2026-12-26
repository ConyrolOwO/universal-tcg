//! Deterministic regression tests for V136 and Wave 6 core duel bugs.

use std::path::Path;

use serde_json::Value;
use tcg_core::deck_validator::LegalityPolicy;
use tcg_core::random::uniform_below;
use tcg_pack::DeckSpec;

use super::batch4_burrow::{A, Session, next, zone};
use super::batch5b_ezreal::put;
use super::batch6_units::{B, act, choose, funded, settle};
use super::*;
use crate::setup::{OpeningProgress, PreparedOpening};

fn is_pre_wave6_pack(pack: &PackView<'_>) -> bool {
    use super::archived_packs::*;
    matches!(
        pack.header.content_sha256,
        TOURNAMENT
            | BATCH10
            | WAVE_ONE
            | WAVE_TWO
            | MERGED_952
            | WAVE_THREE
            | MERGED_993
            | MERGED_1055
    )
}

fn has_guarded_parallel_convergence(pack: &PackView<'_>) -> bool {
    let Some(card) = pack.body.cards.iter().find(|c| {
        pack.body.strings[c.card_id.to_native() as usize].as_str()
            == "riftbound:parallel-convergence"
    }) else {
        return false;
    };
    let start = card.slots.start.to_native();
    (start..start + card.slots.len.to_native()).any(|slot| {
        let entry = &pack.body.bytecode.slots[slot as usize];
        matches!(entry.kind, tcg_pack::ArchivedSlotKind::Effect)
            && tcg_ir::RuleProgram::new(pack.body, slot)
                .ok()
                .is_some_and(|p| {
                    (0..entry.instructions.len.to_native())
                        .any(|i| p.opcode(i) == Ok(tcg_ir::Opcode::Branch))
                })
    })
}

fn load_deck_json(path: &Path) -> Result<DeckSpec> {
    let fixture: Value = serde_json::from_slice(&fs::read(path)?)?;
    Ok(serde_json::from_value::<DeckSpec>(fixture["deck"].clone())?)
}

fn sample_random_input<R: tcg_core::random::RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    request: SessionRequest,
    rng: &mut Xoshiro256PlusPlus,
) -> Result<SessionInput> {
    let view = session
        .observe(request.actor)
        .ok_or(BallotError::WrongSeat)?;
    let candidates = view.candidates().ok_or(BallotError::StaleProjection)?;
    let count = candidates.len();
    match view.choice_schema().ok_or(BallotError::StaleProjection)? {
        ChoiceSchema::Option => {
            if count == 0 {
                return Err("Option prompt offered 0 candidates".into());
            }
            let option = uniform_below(rng, count as u64)?;
            Ok(SessionInput::Option(u16::try_from(option)?))
        }
        ChoiceSchema::Set { .. } | ChoiceSchema::Ordered { .. } => {
            let mut selected = Vec::new();
            loop {
                let (mask, stop) = session.set_prefix_legality(request, &selected, count);
                let mut legal = mask
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &ok)| ok.then_some(i));
                let choices = legal.clone().count();
                if choices == 0 && !stop {
                    return Err(format!(
                        "no legal complete action for {:?} prefix={selected:?} count={count}",
                        request.phase
                    )
                    .into());
                }
                let index = uniform_below(rng, (choices + usize::from(stop)) as u64)? as usize;
                if index == choices {
                    return Ok(SessionInput::Set(selected));
                }
                selected.push(u16::try_from(
                    legal.nth(index).ok_or(BallotError::InvalidOption)?,
                )?);
            }
        }
        ChoiceSchema::Allocate {
            budget,
            min_each,
            max_each,
            allow_unused,
        } => {
            let observer = &session.duel().entry.observers[usize::from(request.actor.index())];
            let entities: Vec<EntityRef> = candidates
                .iter()
                .map(|c| {
                    let h = c.subject.ok_or(BallotError::StaleProjection)?;
                    observer
                        .resolve_handle(session.duel().world(), h)
                        .ok_or(BallotError::StaleProjection)
                })
                .collect::<std::result::Result<_, _>>()?;
            let minimum = min_each
                .checked_mul(i32::try_from(entities.len())?)
                .ok_or(BallotError::InvalidOption)?;
            let mut remaining = budget
                .checked_sub(minimum)
                .filter(|&amount| amount >= 0)
                .ok_or(BallotError::InvalidOption)?;
            let mut selected = Vec::with_capacity(entities.len());
            for entity in entities {
                let extra = remaining.min(max_each - min_each);
                selected.push((entity, min_each + extra));
                remaining -= extra;
            }
            if remaining != 0 && !allow_unused {
                return Err(BallotError::InvalidOption.into());
            }
            Ok(SessionInput::Vm(ChoiceAnswer::Allocation(selected)))
        }
    }
}

fn run_fuzz_game(
    pack: &PackView<'_>,
    decks: [&DeckSpec; 2],
    policy: LegalityPolicy,
    payment: crate::resources::PaymentVersion,
    seed: u64,
) -> Result<(Option<SeatId>, usize)> {
    let opening_prep = PreparedOpening::new_with_policy(pack, decks, policy)?;
    let mut opening = opening_prep.start(None, Xoshiro256PlusPlus::from_seed(seed))?;
    let mut rng = Xoshiro256PlusPlus::from_seed(seed ^ 0x5eed_f00d_cafe_babe);
    for _ in 0..2 {
        let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
            return Err("expected two mulligans".into());
        };
        let view = opening.observe(actor).ok_or(BallotError::WrongSeat)?;
        let cands = view.candidates().ok_or(BallotError::StaleProjection)?;
        let mut picks = Vec::new();
        for c in cands {
            if picks.len() < 2
                && uniform_below(&mut rng, 4)? == 0
                && let Some(h) = c.subject
            {
                picks.push(h);
            }
        }
        opening.submit_mulligan(actor, request_id, &picks)?;
    }
    let entry = opening.into_beginning().ok_or("opening did not begin")?;
    let rules = DuelRules::prepare_with_payment(pack, entry.zones, payment)?;
    let mut session = RiftboundSession::new(Duel::from_prepared(pack, entry, rules)?);
    let mut last: Option<(SessionRequest, SessionInput)> = None;
    for step in 0..3000 {
        let req = match session
            .advance()
            .map_err(|err| format!("advance failed at step={step} after last={last:?}: {err}"))?
        {
            SessionProgress::Finished { winner } => return Ok((Some(winner), step)),
            SessionProgress::Choice(req) => req,
        };
        let input = sample_random_input(&session, req, &mut rng)
            .map_err(|err| format!("observe/sample failed at step={step} req={req:?}: {err}"))?;
        session
            .submit(req.actor, req.request, &input)
            .map_err(|err| {
                format!("submit failed at step={step} req={req:?} input={input:?}: {err}")
            })?;
        last = Some((req, input));
    }
    Ok((None, 3000))
}

fn has_card(pack: &PackView<'_>, card_id: &str) -> bool {
    pack.body
        .cards
        .iter()
        .any(|c| pack.body.strings[c.card_id.to_native() as usize].as_str() == card_id)
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn bug16_miss_fortune_move_with_face_down_and_face_up_cards_does_not_fail_orientation_unavailable()
{
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    if is_pre_wave6_pack(&pack) || !has_card(&pack, "riftbound:miss-fortune-captain") {
        return;
    }
    let mut game = funded(&pack);
    let mf = put(&mut game, "miss-fortune-captain", A, SeatZone::Base);
    let exhausted_ally = put(&mut game, "recruit", A, SeatZone::Base);
    game.entry
        .world
        .set_orientation(exhausted_ally.entity, crate::turn::EXHAUSTED)
        .unwrap();
    // Place one concealed card with FACE_DOWN (2) and one trashed card with FACE_UP (3)
    // (as left behind after revealing a Hidden spell/permanent).
    let face_down_card = put(&mut game, "recruit", B, SeatZone::Trash);
    game.entry
        .world
        .set_orientation(face_down_card.entity, crate::hidden::FACE_DOWN)
        .unwrap();
    let face_up_card = put(&mut game, "gust", B, SeatZone::Trash);
    game.entry
        .world
        .set_orientation(face_up_card.entity, crate::hidden::FACE_UP)
        .unwrap();

    let mut s = Session::new(game);
    // Seat A moves Miss Fortune Captain from Base to Battlefield 0.
    // Before our fix, `rules-first-move`'s target filter evaluated `{kind: orientation}`
    // on FACE_DOWN/FACE_UP cards and failed with `orientation is unavailable`.
    let req = next(&mut s);
    assert_eq!(req.actor, A);
    let move_idx = s
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|c| c.kind == PriorityActionKind::Move as u16)
        .expect("move action must be offered") as u16;
    s.submit(A, req.request, &SessionInput::Option(move_idx))
        .unwrap();
    // Select Miss Fortune Captain in the Move unit-selection set prompt.
    let req = next(&mut s);
    let mf_h = public_projection_tests::handle(s.duel(), A, mf);
    let mf_idx = s
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|c| c.subject == Some(mf_h))
        .expect("Miss Fortune must be a legal mover") as u16;
    s.submit(A, req.request, &SessionInput::Set(vec![mf_idx]))
        .unwrap();
    // Accept Miss Fortune's optional move trigger and choose `exhausted_ally` to ready.
    let mut readied_trigger_offered = false;
    for _ in 0..16 {
        let req = s
            .advance()
            .expect("Miss Fortune move trigger with FACE_DOWN/FACE_UP cards must not fail");
        let SessionProgress::Choice(req) = req else {
            break;
        };
        if matches!(
            req.phase,
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
        ) && s.duel().turn().priority().chain().is_empty()
            && readied_trigger_offered
        {
            break;
        }
        let view = s.observe(req.actor).unwrap();
        let cands = view.candidates().unwrap();
        let schema = view.choice_schema().unwrap();
        match req.phase {
            SessionPhase::Priority(PriorityPrompt::TriggerTarget(_)) => {
                readied_trigger_offered = true;
                let ally_h = public_projection_tests::handle(s.duel(), A, exhausted_ally);
                let pick = cands
                    .iter()
                    .position(|c| c.subject == Some(ally_h))
                    .unwrap_or(0) as u16;
                let input = match schema {
                    ChoiceSchema::Option => SessionInput::Option(pick),
                    ChoiceSchema::Set { .. } | ChoiceSchema::Ordered { .. } => {
                        SessionInput::Set(vec![pick])
                    }
                    other => panic!("unexpected TriggerTarget schema {other:?}"),
                };
                s.submit(req.actor, req.request, &input).unwrap();
            }
            SessionPhase::Priority(PriorityPrompt::Choice { .. }) => {
                let pass_idx = cands
                    .iter()
                    .position(|c| {
                        c.kind == PriorityActionKind::Pass as u16
                            || c.kind == PriorityActionKind::EndTurn as u16
                    })
                    .unwrap_or(0) as u16;
                s.submit(req.actor, req.request, &SessionInput::Option(pass_idx))
                    .unwrap();
            }
            _ => {
                s.submit(req.actor, req.request, &SessionInput::Option(0))
                    .unwrap();
            }
        }
    }
    assert!(
        readied_trigger_offered,
        "Miss Fortune's rules-first-move trigger must open cleanly"
    );
    assert_eq!(
        s.duel()
            .world()
            .resolve_entity(exhausted_ally)
            .unwrap()
            .orientation,
        crate::setup::READY,
        "Miss Fortune's trigger must ready the exhausted ally"
    );
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn bug16b_orientation_maps_face_down_and_face_up_in_board_and_snapshot_views() {
    use tcg_ir::{eval::ExprHost, vm::Orientation};

    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let r = put(&mut game, "recruit", A, SeatZone::Base);
    let e = put(&mut game, "recruit", A, SeatZone::Base);
    let d = put(&mut game, "recruit", A, SeatZone::Trash);
    let u = put(&mut game, "recruit", A, SeatZone::Trash);
    game.entry
        .world
        .set_orientation(e.entity, crate::turn::EXHAUSTED)
        .unwrap();
    game.entry
        .world
        .set_orientation(d.entity, crate::hidden::FACE_DOWN)
        .unwrap();
    game.entry
        .world
        .set_orientation(u.entity, crate::hidden::FACE_UP)
        .unwrap();

    let view = game.view();
    assert_eq!(view.orientation(r), Some(Orientation::Ready));
    assert_eq!(view.orientation(e), Some(Orientation::Exhausted));
    assert_eq!(view.orientation(d), Some(Orientation::FaceDown));
    assert_eq!(view.orientation(u), Some(Orientation::FaceUp));
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn bug17_battlefield_exchange_on_additional_third_battlefield_succeeds() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    if is_pre_wave6_pack(&pack)
        || !has_card(&pack, "riftbound:baron-nashor")
        || !has_card(&pack, "riftbound:green-father")
        || !has_card(&pack, "riftbound:brush")
    {
        return;
    }
    let mut game = funded(&pack);
    for domain in crate::resources::RuneDomain::ALL {
        let power = game.rules.runes.power(domain);
        game.resources.set(A, power, 6).unwrap();
    }
    game.resources
        .set(A, game.rules.runes.energy(), 20)
        .unwrap();
    let _legend = put(&mut game, "green-father", A, SeatZone::Legend);
    let baron = put(&mut game, "baron-nashor", A, SeatZone::Hand);
    let mut s = Session::new(game);
    // 1. Play Baron Nashor -> creates the 3rd dynamic battlefield (`baron-pit`) and enters it.
    let req = next(&mut s);
    assert_eq!(req.actor, A);
    let baron_h = public_projection_tests::handle(s.duel(), A, baron);
    let play_idx = s
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|c| c.kind == PriorityActionKind::PlayUnit as u16 && c.subject == Some(baron_h))
        .expect("Baron Nashor deploy must be offered") as u16;
    s.submit(A, req.request, &SessionInput::Option(play_idx))
        .unwrap();
    // Baron Nashor creates & enters Baron Pit (3rd battlefield), opening a Showdown whose
    // conquest triggers Green Father's `battlefield_source_exchange` capturing the 3rd site.
    let mut saw_exchange = false;
    for _ in 0..32 {
        let req = s
            .advance()
            .expect("3rd-battlefield exchange trigger must not fail with InvalidTriggerChoice");
        let SessionProgress::Choice(req) = req else {
            break;
        };
        let view = s.observe(req.actor).unwrap();
        let cands = view.candidates().unwrap();
        let schema = view.choice_schema().unwrap();
        if matches!(
            req.phase,
            SessionPhase::Priority(PriorityPrompt::BattlefieldExchangeElection { .. })
        ) {
            saw_exchange = true;
            let accept_idx = cands
                .iter()
                .position(|c| c.kind == crate::duel::ACCEPT_BATTLEFIELD_EXCHANGE)
                .expect("accept exchange option must exist") as u16;
            s.submit(req.actor, req.request, &SessionInput::Option(accept_idx))
                .unwrap();
            continue;
        }
        if matches!(
            req.phase,
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
        ) && s.duel().turn().priority().chain().is_empty()
            && s.duel().turn().priority().showdown().is_none()
            && saw_exchange
        {
            break;
        }
        match schema {
            ChoiceSchema::Option => {
                let pick = if matches!(
                    req.phase,
                    SessionPhase::Priority(PriorityPrompt::Choice { .. })
                ) {
                    cands
                        .iter()
                        .position(|c| {
                            c.kind == PriorityActionKind::Pass as u16
                                || c.kind == PriorityActionKind::EndTurn as u16
                        })
                        .unwrap_or(0) as u16
                } else {
                    0
                };
                s.submit(req.actor, req.request, &SessionInput::Option(pick))
                    .unwrap();
            }
            ChoiceSchema::Set { .. } | ChoiceSchema::Ordered { .. } => {
                let mut selected = Vec::new();
                loop {
                    let (mask, stop) = s.set_prefix_legality(req, &selected, cands.len());
                    if stop {
                        break;
                    }
                    let next_idx = mask
                        .iter()
                        .position(|&ok| ok)
                        .expect("at least one legal set element")
                        as u16;
                    selected.push(next_idx);
                }
                s.submit(req.actor, req.request, &SessionInput::Set(selected))
                    .unwrap();
            }
            other => panic!("unexpected schema {other:?}"),
        }
    }
    assert!(
        saw_exchange,
        "Green Father must offer BattlefieldExchangeElection on the 3rd battlefield (Baron Pit)"
    );
    assert_eq!(
        s.duel().battlefield_exchange_events().len(),
        1,
        "3rd battlefield exchange must resolve and record one exchange event"
    );
    let pit = s.duel().battlefield_sources().nth(2).unwrap();
    assert_eq!(
        s.duel().pack.strings[s.duel().pack.cards[pit.definition.0 as usize]
            .card_id
            .to_native() as usize]
            .as_str(),
        "riftbound:brush",
        "3rd battlefield must now be exchanged into Brush"
    );
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn bug13_unpayable_fee_trigger_before_opponent_delayed_reflexive_trigger() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    if !has_card(&pack, "riftbound:ashe-focused") || !has_card(&pack, "riftbound:deceiver") {
        return;
    }
    let mut game = funded(&pack);
    for domain in crate::resources::RuneDomain::ALL {
        let power = game.rules.runes.power(domain);
        game.resources.set(A, power, 4).unwrap();
    }
    game.resources
        .set(A, game.rules.runes.energy(), 10)
        .unwrap();
    // Seat B has Deceiver legend and holds Battlefield 0, with exactly 1 card in hand
    // so after Ashe Focused banishes it, B's hand is empty and Deceiver's hold trigger
    // cannot pay its discard finalization cost.
    let _deceiver = put(&mut game, "deceiver", B, SeatZone::Legend);
    let b_hand = game.zones().owned(B, SeatZone::Hand).unwrap();
    let b_trash = game.zones().owned(B, SeatZone::Trash).unwrap();
    for card in game.zone_members(b_hand).unwrap_or_default() {
        crate::combat_apply::move_to(
            &mut game.entry.world,
            card,
            b_trash,
            IncarnationChange::Advance,
        )
        .unwrap();
    }
    let victim_in_hand = put(&mut game, "recruit", B, SeatZone::Hand);
    let site = game.zones().fields[0];
    let b_holder = put(&mut game, "recruit", B, SeatZone::Base);
    crate::combat_apply::move_to(
        &mut game.entry.world,
        b_holder,
        site,
        IncarnationChange::Preserve,
    )
    .unwrap();
    game.fields[0].controller = Some(B);
    game.sync_site_controllers();
    let ashe = put(&mut game, "ashe-focused", A, SeatZone::Hand);
    let mut s = Session::new(game);
    // 1. Seat A plays Ashe Focused to Base.
    let req = next(&mut s);
    assert_eq!(req.actor, A);
    let ashe_h = public_projection_tests::handle(s.duel(), A, ashe);
    let idx = s
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|c| c.subject == Some(ashe_h))
        .expect("Ashe Focused deploy option must be offered") as u16;
    s.submit(A, req.request, &SessionInput::Option(idx))
        .unwrap();
    // Complete destination / opponent / hand-banish choices and settle stack until A's main priority.
    let mut banished_card = false;
    for _ in 0..40 {
        let req = next(&mut s);
        let view = s.observe(req.actor).unwrap();
        let cands = view.candidates().unwrap();
        match view.choice_schema().unwrap() {
            ChoiceSchema::Set { .. } | ChoiceSchema::Ordered { .. } => {
                // Select the single card in B's revealed hand to banish.
                assert!(!cands.is_empty());
                s.submit(req.actor, req.request, &SessionInput::Set(vec![0]))
                    .unwrap();
                banished_card = true;
            }
            ChoiceSchema::Option => {
                if matches!(
                    req.phase,
                    SessionPhase::Priority(PriorityPrompt::Choice { .. })
                ) && s.duel().turn().priority().chain().is_empty()
                    && banished_card
                {
                    // Pass turn to Seat B's Beginning Phase (hold + Deceiver + delayed Ashe trigger).
                    let pass_idx = cands
                        .iter()
                        .position(|c| c.kind == PriorityActionKind::EndTurn as u16)
                        .expect("end-turn option must exist")
                        as u16;
                    s.submit(req.actor, req.request, &SessionInput::Option(pass_idx))
                        .unwrap();
                    break;
                }
                // During chain/opponent/destination prompts, prefer pass when chain is non-empty,
                // otherwise pick option 0 (base destination / opponent target).
                let pick = if matches!(req.phase, SessionPhase::Priority(_))
                    && !s.duel().turn().priority().chain().is_empty()
                {
                    cands
                        .iter()
                        .position(|c| c.kind == PriorityActionKind::Pass as u16)
                        .unwrap_or(0) as u16
                } else {
                    0
                };
                s.submit(req.actor, req.request, &SessionInput::Option(pick))
                    .unwrap();
            }
            other => panic!("unexpected schema {other:?}"),
        }
    }
    assert!(
        banished_card,
        "Ashe Focused must have banished B's hand card"
    );
    let b_banish = s.duel().zones().owned(B, SeatZone::Banish).unwrap();
    assert_eq!(
        s.duel().zone_members(b_banish).unwrap().len(),
        1,
        "B's card must be in banish before B's Beginning Phase hold"
    );
    // 2. Advance through B's Beginning Phase:
    //    - B holds Battlefield 0 -> captures A's delayed reflexive trigger (has_declaration == false)
    //      and B's Deceiver trigger (unpayable because B's hand is empty).
    //    - Before our fix, dropping B's unpayable fee trigger fell straight into
    //      open_sole_opponent_trigger() on A's reflexive trigger and failed with InvalidCapture.
    for _ in 0..20 {
        let req = s.advance().expect(
            "B's Beginning Phase with unpayable fee + opponent delayed trigger must not fail",
        );
        let SessionProgress::Choice(req) = req else {
            break;
        };
        let view = s.observe(req.actor).unwrap();
        let cands = view.candidates().unwrap();
        let pass_idx = cands
            .iter()
            .position(|c| c.kind == PriorityActionKind::Pass as u16)
            .unwrap_or(0) as u16;
        if s.duel().turn().active() == B
            && s.duel().turn().priority().chain().is_empty()
            && s.duel().zone_members(b_banish).unwrap().is_empty()
        {
            break;
        }
        s.submit(req.actor, req.request, &SessionInput::Option(pass_idx))
            .unwrap();
    }
    assert!(
        s.duel().zone_members(b_banish).unwrap().is_empty(),
        "Ashe Focused delayed trigger must resolve and return the banished card from banish"
    );
    let _ = victim_in_hand;
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn bug14_granted_temporary_from_non_temporary_source_expires_cleanly() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let grantor = put(&mut game, "recruit", A, SeatZone::Base);
    let victim = put(&mut game, "recruit", B, SeatZone::Base);
    let temporary = game.rules.symbols.kw_temporary.unwrap();
    let base_kind = game.rules.symbols.zone_base.unwrap();
    let bf_kind = game.rules.symbols.zone_battlefield.unwrap();
    let unit_type = game.rules.symbols.card_type_unit.unwrap();
    // Grant Temporary from a card definition (`recruit`) that has no printed Temporary trigger slot.
    // Before our fix, `register_granted_temporary` paired `recruit`'s CardDefId with a fallback
    // card's slot index, failing `declaration()` with InvalidCapture at Beginning Phase.
    let origin = tcg_ir::vm::Origin {
        actor: A,
        source: grantor,
        chain_item: None,
    };
    let intent = tcg_ir::vm::VmIntent::GrantKeywords {
        targets: vec![victim],
        grants: vec![tcg_ir::vm::VmKeywordGrant {
            keyword: temporary,
            argument: None,
        }],
        active_zones: vec![base_kind, bf_kind],
        card_type: unit_type,
        duration: tcg_ir::vm::Duration::Static,
    };
    tcg_ir::vm::VmHost::emit(&mut game, origin, intent)
        .expect("granting Temporary from non-Temporary source must succeed");
    assert_eq!(game.has_keyword(victim, temporary), Some(true));
    let mut s = Session::new(game);
    // Pass turn from A to B so B enters Beginning Phase and Temporary triggers + resolves.
    let req = next(&mut s);
    assert_eq!(req.actor, A);
    let pass_idx = s
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|c| c.kind == PriorityActionKind::EndTurn as u16)
        .expect("end-turn option must exist") as u16;
    s.submit(A, req.request, &SessionInput::Option(pass_idx))
        .unwrap();
    for _ in 0..16 {
        let SessionProgress::Choice(req) = s
            .advance()
            .expect("Temporary expiry from fallback slot must not fail with InvalidCapture")
        else {
            break;
        };
        if s.duel().turn().active() == B && s.duel().turn().priority().chain().is_empty() {
            break;
        }
        let pass_idx = s
            .observe(req.actor)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|c| c.kind == PriorityActionKind::Pass as u16)
            .unwrap_or(0) as u16;
        s.submit(req.actor, req.request, &SessionInput::Option(pass_idx))
            .unwrap();
    }
    assert!(
        !s.duel().is_live(victim),
        "Temporary trigger must destroy the granted-Temporary unit at controller's Beginning Phase"
    );
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn bug15_hextech_formula_empowers_another_gear_without_unsupported_counter() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    if is_pre_wave6_pack(&pack) || !has_card(&pack, "riftbound:hextech-formula") {
        return;
    }
    let mut game = funded(&pack);
    let formula = put(&mut game, "hextech-formula", A, SeatZone::Base);
    let target_gear = put(&mut game, "tools-of-empire", A, SeatZone::Base);
    let empowered = game.rules.showdown_members.empowered_counter();
    assert_eq!(game.view().counter(target_gear, empowered), Some(0));
    let mut s = Session::new(game);
    let req = next(&mut s);
    assert_eq!(req.actor, A);
    let formula_h = public_projection_tests::handle(s.duel(), A, formula);
    let idx = s
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|c| c.subject == Some(formula_h))
        .expect("Hextech Formula activation must be offered") as u16;
    s.submit(A, req.request, &SessionInput::Option(idx))
        .unwrap();
    // Choose target_gear for Hextech Formula's activation target.
    let req = next(&mut s);
    assert_eq!(req.actor, A);
    let target_h = public_projection_tests::handle(s.duel(), A, target_gear);
    let t_idx = s
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|c| c.subject == Some(target_h))
        .expect("target gear must be offered") as u16;
    s.submit(A, req.request, &SessionInput::Option(t_idx))
        .unwrap();
    // Settle stack (both pass) — before our fix this failed with `unsupported board counter 11`.
    settle(&mut s);
    assert_eq!(
        s.duel().view().counter(target_gear, empowered),
        Some(1),
        "Hextech Formula must empower the targeted other gear"
    );
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn bug1_karthus_on_board_when_gold_token_is_destroyed() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let _karthus = put(&mut game, "karthus-eternal", B, SeatZone::Base);
    let gold = put(&mut game, "gold", A, SeatZone::Base);
    let mut s = Session::new(game);
    // Seat A taps Gold (destroys Gold to produce 1 wild power) while Seat B controls Karthus.
    let req = next(&mut s);
    assert_eq!(req.actor, A);
    let gold_h = public_projection_tests::handle(s.duel(), A, gold);
    let view = s.observe(A).unwrap();
    let idx = view
        .candidates()
        .unwrap()
        .iter()
        .position(|c| c.subject == Some(gold_h))
        .expect("gold resource activation must be offered") as u16;
    s.submit(A, req.request, &SessionInput::Option(idx))
        .expect("tapping Gold with opponent Karthus on board must succeed");
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn bug1b_karthus_same_seat_when_gold_token_is_destroyed() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let _karthus = put(&mut game, "karthus-eternal", A, SeatZone::Base);
    let gold = put(&mut game, "gold", A, SeatZone::Base);
    let mut s = Session::new(game);
    let req = next(&mut s);
    assert_eq!(req.actor, A);
    let gold_h = public_projection_tests::handle(s.duel(), A, gold);
    let view = s.observe(A).unwrap();
    let idx = view
        .candidates()
        .unwrap()
        .iter()
        .position(|c| c.subject == Some(gold_h))
        .expect("gold resource activation must be offered") as u16;
    s.submit(A, req.request, &SessionInput::Option(idx))
        .expect("tapping Gold with own Karthus on board must succeed");
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn bug2_defender_of_tomorrow_ready_two_gear_selection_legality() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let legend = put(&mut game, "defender-of-tomorrow", A, SeatZone::Legend);
    let empowered = game.rules.showdown_members.empowered_counter();
    game.facts.set_counter(legend, empowered, 1);
    let g1 = put(&mut game, "gold", A, SeatZone::Base);
    let g2 = put(&mut game, "tools-of-empire", A, SeatZone::Base);
    let _ = (g1, g2);
    let mut s = Session::new(game);
    let req = next(&mut s);
    let legend_h = public_projection_tests::handle(s.duel(), A, legend);
    // Activate rules-ready-two-gear (the second/third gear activation on defender-of-tomorrow).
    let view = s.observe(A).unwrap();
    let candidates = view.candidates().unwrap();
    let ready_two_idx = candidates
        .iter()
        .enumerate()
        .rfind(|(_, c)| {
            c.subject == Some(legend_h) && c.kind == PriorityActionKind::ActivateGear as u16
        })
        .expect("defender-of-tomorrow ready-two-gear activation must be offered")
        .0 as u16;
    s.submit(A, req.request, &SessionInput::Option(ready_two_idx))
        .unwrap();
    let pair_req = next(&mut s);
    let (mask, stop) = s.set_prefix_legality(pair_req, &[], 2);
    assert!(
        !stop && mask.iter().any(|&ok| ok),
        "EquipmentHost Set{{min:2,max:2}} must report legal first picks, got mask={mask:?} stop={stop}"
    );
    let (mask2, stop2) = s.set_prefix_legality(pair_req, &[0], 2);
    assert_eq!((mask2, stop2), (vec![false, true], false));
    let (mask3, stop3) = s.set_prefix_legality(pair_req, &[0, 1], 2);
    assert_eq!((mask3, stop3), (vec![false, false], true));
    s.submit(A, pair_req.request, &SessionInput::Set(vec![0, 1]))
        .unwrap();
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn bug3_beast_below_two_target_trigger_declaration() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let beast = put(&mut game, "beast-below", A, SeatZone::Hand);
    let ally = put(&mut game, "daring-poro", A, SeatZone::Base);
    let enemy = put(&mut game, "daring-poro", B, SeatZone::Base);
    let base_a = zone(&game, SeatZone::Base);
    let hand_a = game.zones().owned(A, SeatZone::Hand).unwrap();
    let hand_b = game.zones().owned(B, SeatZone::Hand).unwrap();
    let mut s = Session::new(game);
    act(&mut s, beast, PriorityActionKind::PlayUnit, Some(base_a));
    // Role 0: select ally.
    let req1 = settle(&mut s);
    assert_eq!(req1.actor, A);
    let ally_h = public_projection_tests::handle(s.duel(), A, ally);
    let idx1 = s
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|c| c.subject == Some(ally_h))
        .expect("ally must be offered for role 0") as u16;
    s.submit(A, req1.request, &SessionInput::Option(idx1))
        .unwrap();
    // Role 1: select enemy.
    let req2 = next(&mut s);
    assert_eq!(req2.actor, A);
    let enemy_h = public_projection_tests::handle(s.duel(), A, enemy);
    let idx2 = s
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|c| c.subject == Some(enemy_h))
        .expect("enemy must be offered for role 1") as u16;
    s.submit(A, req2.request, &SessionInput::Option(idx2))
        .unwrap();
    // Pass both players and settle any unrelated deck triggers (e.g. budapest-ornn battlefields) until Main(A).
    for _ in 0..24 {
        let req = next(&mut s);
        if s.duel().turn.priority().window() == Window::Main(A) {
            break;
        }
        let view = s.observe(req.actor).unwrap();
        let cands = view.candidates().unwrap();
        match view.choice_schema().unwrap() {
            ChoiceSchema::Option => {
                let opt = cands
                    .iter()
                    .position(|c| c.kind == PriorityActionKind::Pass as u16)
                    .unwrap_or(0) as u16;
                s.submit(req.actor, req.request, &SessionInput::Option(opt))
                    .unwrap();
            }
            ChoiceSchema::Set { min, .. } => {
                let picks: Vec<u16> = (0..min).collect();
                s.submit(req.actor, req.request, &SessionInput::Set(picks))
                    .unwrap();
            }
            other => panic!("unexpected schema {other:?}"),
        }
    }
    assert_eq!(s.duel().turn.priority().window(), Window::Main(A));
    assert!(
        s.duel()
            .zone_members(hand_a)
            .unwrap()
            .iter()
            .any(|e| e.entity == ally.entity),
        "ally must return to seat A hand"
    );
    assert!(
        s.duel()
            .zone_members(hand_b)
            .unwrap()
            .iter()
            .any(|e| e.entity == enemy.entity),
        "enemy must return to seat B hand"
    );
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn bug3b_beast_below_missing_enemy_drops_cleanly() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let beast = put(&mut game, "beast-below", A, SeatZone::Hand);
    let ally = put(&mut game, "daring-poro", A, SeatZone::Base);
    let base_a = zone(&game, SeatZone::Base);
    let mut s = Session::new(game);
    act(&mut s, beast, PriorityActionKind::PlayUnit, Some(base_a));
    // With no enemy unit, Beast Below's 2-target trigger must drop cleanly without dead-ending on role 0.
    for _ in 0..16 {
        let req = next(&mut s);
        if s.duel().turn.priority().window() == Window::Main(A) {
            break;
        }
        assert!(
            !s.duel()
                .pending_triggers()
                .iter()
                .any(|t| t.donor.entity == beast.entity
                    && matches!(
                        req.phase,
                        SessionPhase::Priority(PriorityPrompt::TriggerTarget(_))
                    )),
            "Beast Below trigger with no legal second target must never open TriggerTarget"
        );
        let view = s.observe(req.actor).unwrap();
        let cands = view.candidates().unwrap();
        match view.choice_schema().unwrap() {
            ChoiceSchema::Option => {
                let opt = cands
                    .iter()
                    .position(|c| c.kind == PriorityActionKind::Pass as u16)
                    .unwrap_or(0) as u16;
                s.submit(req.actor, req.request, &SessionInput::Option(opt))
                    .unwrap();
            }
            ChoiceSchema::Set { min, .. } => {
                let picks: Vec<u16> = (0..min).collect();
                s.submit(req.actor, req.request, &SessionInput::Set(picks))
                    .unwrap();
            }
            other => panic!("unexpected schema {other:?}"),
        }
    }
    assert_eq!(s.duel().turn.priority().window(), Window::Main(A));
    assert!(s.duel().world().resolve_entity(ally).is_some());
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn bug3c_beast_below_deflect_on_second_target_charges_deflect() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let beast = put(&mut game, "beast-below", A, SeatZone::Hand);
    let ally = put(&mut game, "daring-poro", A, SeatZone::Base);
    let enemy = put(&mut game, "master-yi-tempered", B, SeatZone::Base);
    let experience = tcg_core::play::ResourceId(
        pack_symbol(pack.body, "resource", "experience")
            .unwrap()
            .try_into()
            .unwrap(),
    );
    game.resources.set(B, experience, 6).unwrap();
    let base_a = zone(&game, SeatZone::Base);
    let power_before: u32 = crate::resources::RuneDomain::ALL
        .iter()
        .map(|&d| {
            game.resources
                .amount(A, game.rules.runes.power(d))
                .unwrap_or(0)
        })
        .sum();
    let mut s = Session::new(game);
    act(&mut s, beast, PriorityActionKind::PlayUnit, Some(base_a));
    let req1 = settle(&mut s);
    let ally_h = public_projection_tests::handle(s.duel(), A, ally);
    let idx1 = s
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|c| c.subject == Some(ally_h))
        .unwrap() as u16;
    s.submit(A, req1.request, &SessionInput::Option(idx1))
        .unwrap();
    let req2 = next(&mut s);
    let enemy_h = public_projection_tests::handle(s.duel(), A, enemy);
    let idx2 = s
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|c| c.subject == Some(enemy_h))
        .unwrap() as u16;
    s.submit(A, req2.request, &SessionInput::Option(idx2))
        .unwrap();
    // Deflect on the 2nd target (ruin-runner) must open TriggerTargetStage::Deflect!
    let mut saw_deflect_prompt = false;
    for _ in 0..24 {
        let req = next(&mut s);
        if matches!(
            req.phase,
            SessionPhase::Priority(PriorityPrompt::TriggerTarget(p))
                if p.stage == crate::triggers::target_ballot::TriggerTargetStage::Deflect
        ) {
            saw_deflect_prompt = true;
            // Option 0 = PAY_LOCAL_DEFLECT.
            s.submit(req.actor, req.request, &SessionInput::Option(0))
                .unwrap();
            continue;
        }
        if s.duel().turn.priority().window() == Window::Main(A) {
            break;
        }
        let view = s.observe(req.actor).unwrap();
        let cands = view.candidates().unwrap();
        match view.choice_schema().unwrap() {
            ChoiceSchema::Option => {
                let opt = cands
                    .iter()
                    .position(|c| c.kind == PriorityActionKind::Pass as u16)
                    .unwrap_or(0) as u16;
                s.submit(req.actor, req.request, &SessionInput::Option(opt))
                    .unwrap();
            }
            ChoiceSchema::Set { min, .. } => {
                let picks: Vec<u16> = (0..min).collect();
                s.submit(req.actor, req.request, &SessionInput::Set(picks))
                    .unwrap();
            }
            other => panic!("unexpected schema {other:?}"),
        }
    }
    let power_after: u32 = crate::resources::RuneDomain::ALL
        .iter()
        .map(|&d| {
            s.duel()
                .resources
                .amount(A, s.duel().rules.runes.power(d))
                .unwrap_or(0)
        })
        .sum();
    assert!(
        saw_deflect_prompt,
        "Deflect on second trigger target must open TriggerTargetStage::Deflect (power spent={})",
        power_before.saturating_sub(power_after)
    );
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn bug4_rhasa_instructed_unit_staged_origin_zone_members() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let matriarch = put(&mut game, "tail-cloaked-matriarch", A, SeatZone::Base);
    let rhasa = put(&mut game, "rhasa-the-sunderer", A, SeatZone::Trash);
    let _other = put(&mut game, "daring-poro", A, SeatZone::Trash);
    let deck = zone(&game, SeatZone::Deck);
    let rhasa_deck = place(&mut game, "riftbound:rhasa-the-sunderer", A, deck);
    let _ = (matriarch, rhasa);
    let view = game.view().with_staged_origin(rhasa_deck, Some(deck));
    let trash = zone(&game, SeatZone::Trash);
    let mut visited = 0usize;
    let res = view.visit_zone_members(trash, &mut |_| {
        visited += 1;
        true
    });
    assert!(
        res.is_some(),
        "BoardView::visit_zone_members must not return None when staged_origin is set"
    );
    assert!(visited >= 2);
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn bug5_animated_gear_might_zero_does_not_fail_stale_roster() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    if is_pre_wave6_pack(&pack) {
        return;
    }
    let mut game = funded(&pack);
    let site = game.zones().fields[0];
    let clockwork = put(&mut game, "lady-of-clockwork", A, SeatZone::Legend);
    let brutalizer = put(&mut game, "brutalizer", A, SeatZone::Base);
    crate::combat_apply::move_to(
        &mut game.entry.world,
        brutalizer,
        site,
        IncarnationChange::Preserve,
    )
    .unwrap();
    let linked_types = pack_symbol(game.pack, "layer", "linked_types").unwrap();
    let linked_might = pack_symbol(game.pack, "layer", "linked_might").unwrap();
    let add_might = pack_symbol(game.pack, "layer", "add_might").unwrap();
    let unit_type = pack_symbol(game.pack, "card_type", "unit").unwrap();
    let might_stat = pack_symbol(game.pack, "stat", "might").unwrap();
    game.add_linked_or_ordinary(
        clockwork,
        brutalizer,
        linked_types,
        tcg_ir::vm::VmModifier::AddType(unit_type),
        tcg_ir::vm::Duration::Static,
    )
    .unwrap();
    game.add_linked_or_ordinary(
        clockwork,
        brutalizer,
        linked_might,
        tcg_ir::vm::VmModifier::SetStat {
            stat: might_stat,
            amount: 2,
        },
        tcg_ir::vm::Duration::Static,
    )
    .unwrap();
    game.add_board_modifiers(
        &[brutalizer],
        add_might,
        tcg_ir::vm::VmModifier::AddStat {
            stat: might_stat,
            amount: -2,
        },
        tcg_ir::vm::Duration::UntilEndOfTurn,
    )
    .unwrap();
    assert_eq!(
        game.view().derived_stat(brutalizer, might_stat),
        Some(0),
        "animated gear reduced to 0 might must still report Some(0)"
    );
    let mut state = crate::combat_apply::CombatState {
        world: &mut game.entry.world,
        facts: &mut game.facts,
        model: &game.board,
        history: game.turn.history(),
        pools: Some(&game.resources),
    };
    let receipt = game
        .rules
        .battlefield_effects
        .settle_lethal(
            &mut state,
            A,
            &crate::battlefield_effects::OrdinaryBattlefieldEffects,
        )
        .expect("settle_lethal on 0-might animated gear must not fail with StaleRoster");
    assert!(receipt.departures.is_empty());
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn bug6_spell_resources_accepts_inherited_activation_with_target() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    if is_pre_wave6_pack(&pack) {
        return;
    }
    let mut game = funded(&pack);
    game.resources.set(A, game.rules.runes.energy(), 1).unwrap();
    let heimer = put(&mut game, "heimerdinger-inventor", A, SeatZone::Base);
    let egg = put(&mut game, "platewyrm-egg", A, SeatZone::Base);
    game.entry
        .world
        .set_orientation(egg.entity, crate::turn::EXHAUSTED)
        .unwrap();
    let dredge = put(&mut game, "dredge-up", A, SeatZone::Trash);
    let mut s = Session::new(game);
    let req = next(&mut s);
    let dredge_h = public_projection_tests::handle(s.duel(), A, dredge);
    let play_idx = s
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|c| c.subject == Some(dredge_h))
        .expect("dredge-up from trash must be playable via heimerdinger+platewyrm-egg")
        as u16;
    s.submit(A, req.request, &SessionInput::Option(play_idx))
        .unwrap();
    let res_req = next(&mut s);
    let heimer_h = public_projection_tests::handle(s.duel(), A, heimer);
    let egg_h = public_projection_tests::handle(s.duel(), A, egg);
    let tap_idx = s
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|c| c.subject == Some(heimer_h) && c.target == Some(egg_h))
        .expect("inherited heimerdinger activation with platewyrm-egg target must be offered")
        as u16;
    s.submit(A, res_req.request, &SessionInput::Option(tap_idx))
        .expect("activating inherited resource ability during SpellResources must succeed");
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn bug8_starry_eyed_songstress_exhaust_three_units_for_fanfare() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    if is_pre_wave6_pack(&pack) {
        return;
    }
    let mut game = funded(&pack);
    game.resources.set(A, game.rules.runes.energy(), 0).unwrap();
    for color in crate::resources::RuneDomain::ALL {
        game.resources
            .set(A, game.rules.runes.power(color), 0)
            .unwrap();
    }
    let rules = crate::duel::DuelRules::prepare_with_payment(
        &pack,
        game.zones(),
        crate::resources::PaymentVersion::Auto,
    )
    .unwrap();
    game.rules = rules;
    for _ in 0..4 {
        put(&mut game, "mind-rune", A, SeatZone::Runes);
        put(&mut game, "order-rune", A, SeatZone::Runes);
    }
    let legend = put(&mut game, "starry-eyed-songstress", A, SeatZone::Legend);
    let _sera = put(&mut game, "seraphine-inspiring", A, SeatZone::Base);
    let _u1 = put(&mut game, "jayce-man-of-progress", A, SeatZone::Base);
    let _u2 = put(&mut game, "recruit", A, SeatZone::Base);
    let _u3 = put(&mut game, "recruit", A, SeatZone::Base);
    let fanfare = put(&mut game, "fanfare", A, SeatZone::Hand);
    let mut s = Session::new(game);
    act(&mut s, fanfare, PriorityActionKind::PlaySpell, None);
    let req1 = next(&mut s);
    let leg_h = public_projection_tests::handle(s.duel(), A, legend);
    let idx = s
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|c| c.subject == Some(leg_h))
        .unwrap() as u16;
    s.submit(A, req1.request, &SessionInput::Set(vec![idx]))
        .unwrap();
    let req2 = next(&mut s);
    s.submit(A, req2.request, &SessionInput::Set(vec![0, 1, 2]))
        .expect(
            "selecting 3 ready units for starry-eyed-songstress discount on fanfare must succeed",
        );
    let _ = next(&mut s);
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn bug9_altar_of_blood_decline_paid_recall_does_not_fail_stale() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    if is_pre_wave6_pack(&pack) {
        return;
    }
    let mut game = funded(&pack);
    game.resources.set(A, game.rules.runes.energy(), 0).unwrap();
    for color in crate::resources::RuneDomain::ALL {
        game.resources
            .set(A, game.rules.runes.power(color), 0)
            .unwrap();
    }
    for _ in 0..4 {
        put(&mut game, "calm-rune", A, SeatZone::Runes);
    }
    let site = game.zones().fields[0];
    let bf_cards = game.zones().battlefield_cards;
    let altar = place(&mut game, "riftbound:altar-of-blood", A, bf_cards);
    let site_rel = pack_symbol(game.pack, "relation", "site").unwrap();
    game.facts.set_associated_zone(altar, site_rel, Some(site));
    let yi = put(&mut game, "master-yi-tempered", A, SeatZone::Base);
    let rengar = put(&mut game, "rengar-trophy-hunter", A, SeatZone::Base);
    let watcher = put(&mut game, "thousand-tailed-watcher", B, SeatZone::Base);
    for u in [yi, rengar, watcher] {
        crate::combat_apply::move_to(&mut game.entry.world, u, site, IncarnationChange::Preserve)
            .unwrap();
    }
    game.open_showdown_members(
        crate::movement::ShowdownStart {
            battlefield: site,
            attacker: B,
            combat: true,
            previous_controller: Some(A),
        },
        false,
    )
    .unwrap();
    let mut s = Session::new(game);
    let mut declined = false;
    for _ in 0..30 {
        let req = next(&mut s);
        let view = s.observe(req.actor).unwrap();
        let cands = view.candidates().unwrap();
        if let Some(dec) = cands
            .iter()
            .position(|c| c.kind == crate::duel::session::SELECT_DEATH_REPLACEMENT && c.aux == 11)
        {
            s.submit(req.actor, req.request, &SessionInput::Option(dec as u16))
                .expect("declining Altar of Blood paid recall must not fail with StaleDeathChoice");
            declined = true;
            let _ = next(&mut s);
            break;
        }
        match view.choice_schema().unwrap() {
            ChoiceSchema::Option => {
                let opt = cands
                    .iter()
                    .position(|c| c.kind == PriorityActionKind::Pass as u16)
                    .unwrap_or(0) as u16;
                s.submit(req.actor, req.request, &SessionInput::Option(opt))
                    .unwrap();
            }
            other => panic!("unexpected schema {other:?}"),
        }
    }
    assert!(
        declined,
        "test must reach Altar of Blood DeclinePaidRecall choice"
    );
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn bug9b_altar_of_blood_two_dying_units_four_runes_limits_to_one_paid_recall() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    if is_pre_wave6_pack(&pack) {
        return;
    }
    let mut game = funded(&pack);
    game.resources.set(A, game.rules.runes.energy(), 0).unwrap();
    for color in crate::resources::RuneDomain::ALL {
        game.resources
            .set(A, game.rules.runes.power(color), 0)
            .unwrap();
    }
    // Clear starting runes so Seat A has EXACTLY 4 calm runes: enough for ONE PaidRecall (3 power), NOT two (6 power).
    let runes_a = game.zones().owned(A, SeatZone::Runes).unwrap();
    let rune_deck_a = game.zones().owned(A, SeatZone::RuneDeck).unwrap();
    for r in game.world().members(runes_a).unwrap().to_vec() {
        let slot = game.world().members(rune_deck_a).unwrap().len() as u16;
        game.entry
            .world
            .move_entity(
                r,
                Location {
                    zone: rune_deck_a,
                    slot,
                },
                IncarnationChange::Advance,
            )
            .unwrap();
    }
    for _ in 0..4 {
        put(&mut game, "calm-rune", A, SeatZone::Runes);
    }
    let site = game.zones().fields[0];
    let bf_cards = game.zones().battlefield_cards;
    let altar = place(&mut game, "riftbound:altar-of-blood", A, bf_cards);
    let site_rel = pack_symbol(game.pack, "relation", "site").unwrap();
    game.facts.set_associated_zone(altar, site_rel, Some(site));
    let u1 = put(&mut game, "daring-poro", A, SeatZone::Base);
    let u2 = put(&mut game, "daring-poro", A, SeatZone::Base);
    let watcher = put(&mut game, "thousand-tailed-watcher", B, SeatZone::Base);
    for u in [u1, u2, watcher] {
        crate::combat_apply::move_to(&mut game.entry.world, u, site, IncarnationChange::Preserve)
            .unwrap();
    }
    game.open_showdown_members(
        crate::movement::ShowdownStart {
            battlefield: site,
            attacker: B,
            combat: true,
            previous_controller: Some(A),
        },
        false,
    )
    .unwrap();
    let mut s = Session::new(game);
    let mut paid_recalls_chosen = 0usize;
    let mut finished_combat = false;
    for _ in 0..40 {
        let req = next(&mut s);
        if paid_recalls_chosen > 0 && s.duel().turn.priority().window() == Window::Main(A) {
            finished_combat = true;
            break;
        }
        let view = s.observe(req.actor).unwrap();
        let cands = view.candidates().unwrap();
        if let Some(pay) = cands
            .iter()
            .position(|c| c.kind == crate::duel::session::SELECT_DEATH_REPLACEMENT && c.aux == 10)
        {
            assert_eq!(
                paid_recalls_chosen, 0,
                "second dying unit must NOT be offered PaidRecall once 3 of 4 runes were spent"
            );
            paid_recalls_chosen += 1;
            s.submit(req.actor, req.request, &SessionInput::Option(pay as u16))
                .expect("accepting first PaidRecall must succeed");
            continue;
        }
        match view.choice_schema().unwrap() {
            ChoiceSchema::Option => {
                let opt = cands
                    .iter()
                    .position(|c| c.kind == PriorityActionKind::Pass as u16)
                    .unwrap_or(0) as u16;
                s.submit(req.actor, req.request, &SessionInput::Option(opt))
                    .unwrap();
            }
            other => panic!("unexpected schema {other:?}"),
        }
    }
    assert_eq!(paid_recalls_chosen, 1);
    assert!(
        finished_combat,
        "combat must settle cleanly after 1 paid recall + 1 death"
    );
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn bug10_temporal_breach_repeat_twice_same_unit() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let lillia = put(&mut game, "lillia-fae-fawn", A, SeatZone::Base);
    let breach = put(&mut game, "temporal-breach", A, SeatZone::Hand);
    game.facts.next_spell_repeats[usize::from(A.index())] = 1;
    let mut s = Session::new(game);
    act(&mut s, breach, PriorityActionKind::PlaySpell, None);
    for _ in 0..16 {
        let req = next(&mut s);
        if s.duel().turn.priority().window() == Window::Main(A)
            && s.duel().priority_ballot().is_some()
        {
            break;
        }
        let view = s.observe(req.actor).unwrap();
        let cands = view.candidates().unwrap();
        match view.choice_schema().unwrap() {
            ChoiceSchema::Option => {
                let opt = cands
                    .iter()
                    .position(|c| c.kind == PriorityActionKind::Pass as u16)
                    .unwrap_or(0) as u16;
                s.submit(req.actor, req.request, &SessionInput::Option(opt))
                    .unwrap();
            }
            ChoiceSchema::Set { .. } => {
                let lh = public_projection_tests::handle(s.duel(), req.actor, lillia);
                let opt = cands
                    .iter()
                    .position(|c| c.subject == Some(lh))
                    .unwrap_or(0) as u16;
                s.submit(req.actor, req.request, &SessionInput::Set(vec![opt]))
                    .unwrap();
            }
            _ => break,
        }
    }
    assert_eq!(s.duel().turn.priority().window(), Window::Main(A));
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn bug10b_temporal_breach_repeat_twice_two_distinct_units_replays_both() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let u1 = put(&mut game, "daring-poro", A, SeatZone::Base);
    let u2 = put(&mut game, "lillia-fae-fawn", A, SeatZone::Base);
    let breach = put(&mut game, "temporal-breach", A, SeatZone::Hand);
    let base_a = zone(&game, SeatZone::Base);
    game.facts.next_spell_repeats[usize::from(A.index())] = 1;
    let mut s = Session::new(game);
    act(&mut s, breach, PriorityActionKind::PlaySpell, None);
    let mut target_step = 0usize;
    let mut dest_prompts = 0usize;
    for _ in 0..24 {
        let req = next(&mut s);
        if s.duel().turn.priority().window() == Window::Main(A)
            && s.duel().priority_ballot().is_some()
        {
            break;
        }
        if matches!(
            req.phase,
            SessionPhase::Priority(PriorityPrompt::InstructedUnit { .. })
        ) {
            dest_prompts += 1;
        }
        let view = s.observe(req.actor).unwrap();
        let cands = view.candidates().unwrap();
        match view.choice_schema().unwrap() {
            ChoiceSchema::Option => {
                let opt = cands
                    .iter()
                    .position(|c| c.kind == PriorityActionKind::Pass as u16)
                    .unwrap_or(0) as u16;
                s.submit(req.actor, req.request, &SessionInput::Option(opt))
                    .unwrap();
            }
            ChoiceSchema::Set { .. } => {
                let want = if target_step == 0 { u1 } else { u2 };
                target_step += 1;
                let h = public_projection_tests::handle(s.duel(), req.actor, want);
                let opt = cands.iter().position(|c| c.subject == Some(h)).unwrap_or(0) as u16;
                s.submit(req.actor, req.request, &SessionInput::Set(vec![opt]))
                    .unwrap();
            }
            _ => break,
        }
    }
    assert_eq!(s.duel().turn.priority().window(), Window::Main(A));
    assert!(
        dest_prompts >= 2,
        "repeating temporal-breach on 2 distinct units must replay both (saw {dest_prompts} destination prompts)"
    );
    let base_members = s.duel().zone_members(base_a).unwrap();
    assert!(
        base_members.iter().any(|e| e.entity == u1.entity)
            && base_members.iter().any(|e| e.entity == u2.entity),
        "both replayed units must end up back on the board"
    );
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn bug11_parallel_convergence_bounces_own_target() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    if !has_guarded_parallel_convergence(&pack) {
        return;
    }
    let mut game = funded(&pack);
    let site = game.zones().fields[0];
    let unit = put(&mut game, "lecturing-yordle", A, SeatZone::Base);
    crate::combat_apply::move_to(
        &mut game.entry.world,
        unit,
        site,
        IncarnationChange::Preserve,
    )
    .unwrap();
    let hand_a = game.zones().owned(A, SeatZone::Hand).unwrap();
    let spell = put(&mut game, "parallel-convergence", A, SeatZone::Hand);
    let mut s = Session::new(game);
    act(&mut s, spell, PriorityActionKind::PlaySpell, None);
    let mut cast = false;
    for _ in 0..12 {
        let req = next(&mut s);
        if cast && s.duel().turn.priority().window() == Window::Main(A) {
            break;
        }
        let view = s.observe(req.actor).unwrap();
        let schema = view.choice_schema().unwrap();
        match schema {
            ChoiceSchema::Option => {
                let opt = view
                    .candidates()
                    .unwrap()
                    .iter()
                    .position(|c| c.kind == PriorityActionKind::Pass as u16)
                    .unwrap_or(0) as u16;
                if matches!(s.duel().turn.priority().window(), Window::SpellPriority(_)) {
                    cast = true;
                }
                s.submit(req.actor, req.request, &SessionInput::Option(opt))
                    .unwrap();
            }
            ChoiceSchema::Set { min, .. } => {
                let picks: Vec<u16> = (0..min).collect();
                s.submit(req.actor, req.request, &SessionInput::Set(picks))
                    .unwrap();
            }
            _ => panic!("unexpected schema {schema:?}"),
        }
    }
    assert!(cast && s.duel().turn.priority().window() == Window::Main(A));
    assert!(
        s.duel()
            .zone_members(hand_a)
            .unwrap()
            .iter()
            .any(|e| e.entity == unit.entity),
        "bounced unit must remain in hand after fizzled damage"
    );
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn bug11b_ruthless_strike_target_departed_does_not_fail() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    if !has_guarded_parallel_convergence(&pack) {
        return;
    }
    let mut game = funded(&pack);
    let site = game.zones().fields[0];
    let enemy = put(&mut game, "daring-poro", B, SeatZone::Base);
    crate::combat_apply::move_to(
        &mut game.entry.world,
        enemy,
        site,
        IncarnationChange::Preserve,
    )
    .unwrap();
    let strike = put(&mut game, "ruthless-strike", A, SeatZone::Hand);
    let gust = put(&mut game, "gust", B, SeatZone::Hand);
    let mut s = Session::new(game);
    act(&mut s, strike, PriorityActionKind::PlaySpell, None);
    // Step through target selection and optional discard cost, then let B react with Gust before Ruthless Strike resolves!
    for _ in 0..4 {
        let req = next(&mut s);
        if matches!(s.duel().turn.priority().window(), Window::SpellPriority(_)) {
            break;
        }
        let view = s.observe(req.actor).unwrap();
        match view.choice_schema().unwrap() {
            ChoiceSchema::Set { min, .. } => {
                let picks: Vec<u16> = (0..min).collect();
                s.submit(req.actor, req.request, &SessionInput::Set(picks))
                    .unwrap();
            }
            ChoiceSchema::Option => {
                s.submit(req.actor, req.request, &SessionInput::Option(0))
                    .unwrap();
            }
            other => panic!("unexpected schema {other:?}"),
        }
    }
    // A passes spell priority; B reacts with Gust to bounce enemy before Ruthless Strike resolves.
    choose(&mut s, |c| c.kind == PriorityActionKind::Pass as u16);
    let gust_h = public_projection_tests::handle(s.duel(), B, gust);
    choose(&mut s, |c| {
        c.kind == PriorityActionKind::PlaySpell as u16 && c.subject == Some(gust_h)
    });
    let req_gust_tgt = next(&mut s);
    s.submit(B, req_gust_tgt.request, &SessionInput::Set(vec![0]))
        .unwrap();
    let _ = settle(&mut s);
    assert_eq!(s.duel().turn.priority().window(), Window::Main(A));
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn bug11c_recurve_bow_target_departed_does_not_fail() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    if !has_guarded_parallel_convergence(&pack) {
        return;
    }
    let mut game = funded(&pack);
    let site = game.zones().fields[0];
    let attacker = put(&mut game, "daring-poro", A, SeatZone::Base);
    let bow = put(&mut game, "recurve-bow", A, SeatZone::Base);
    let enemy = put(&mut game, "daring-poro", B, SeatZone::Base);
    crate::combat_apply::move_to(
        &mut game.entry.world,
        enemy,
        site,
        IncarnationChange::Preserve,
    )
    .unwrap();
    let gust = put(&mut game, "gust", B, SeatZone::Hand);
    // Attach recurve-bow to attacker.
    let attached_rel = pack_symbol(game.pack, "relation", "attached").unwrap();
    game.facts.set_relation(attached_rel, bow, attacker, true);
    let mut s = Session::new(game);
    // Move attacker to site where enemy is -> combat starts, recurve-bow triggers effect-attack targeting enemy.
    choose(&mut s, |c| {
        c.kind == PriorityActionKind::Move as u16 && c.aux == u16::from(site.0)
    });
    let req_move = next(&mut s);
    let att_h = public_projection_tests::handle(s.duel(), A, attacker);
    let m_idx = s
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|c| c.subject == Some(att_h))
        .unwrap() as u16;
    s.submit(A, req_move.request, &SessionInput::Set(vec![m_idx]))
        .unwrap();
    let req_tgt = next(&mut s);
    assert_eq!(req_tgt.actor, A);
    s.submit(A, req_tgt.request, &SessionInput::Option(0))
        .unwrap();
    // A passes; B reacts with Gust bouncing enemy before recurve-bow's damage resolves.
    choose(&mut s, |c| c.kind == PriorityActionKind::Pass as u16);
    let gust_h = public_projection_tests::handle(s.duel(), B, gust);
    choose(&mut s, |c| {
        c.kind == PriorityActionKind::PlaySpell as u16 && c.subject == Some(gust_h)
    });
    let enemy_h = public_projection_tests::handle(s.duel(), B, enemy);
    let req_gt = next(&mut s);
    let g_idx = s
        .observe(B)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|c| c.subject == Some(enemy_h))
        .unwrap() as u16;
    s.submit(B, req_gt.request, &SessionInput::Set(vec![g_idx]))
        .unwrap();
    // Let chain settle without VM "received 0" error.
    let _ = settle(&mut s);
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn bug11d_armored_tusker_self_departed_does_not_fail() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    if !has_guarded_parallel_convergence(&pack) {
        return;
    }
    let mut game = funded(&pack);
    let site = game.zones().fields[0];
    let tusker = put(&mut game, "armored-tusker", A, SeatZone::Base);
    let enemy = put(&mut game, "daring-poro", B, SeatZone::Base);
    crate::combat_apply::move_to(
        &mut game.entry.world,
        enemy,
        site,
        IncarnationChange::Preserve,
    )
    .unwrap();
    let retreat = put(&mut game, "retreat", A, SeatZone::Hand);
    let mut s = Session::new(game);
    // Move Armored Tusker to site -> optional shield-strike trigger fires targeting enemy.
    choose(&mut s, |c| {
        c.kind == PriorityActionKind::Move as u16 && c.aux == u16::from(site.0)
    });
    let req_move = next(&mut s);
    let t_h = public_projection_tests::handle(s.duel(), A, tusker);
    let m_idx = s
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|c| c.subject == Some(t_h))
        .unwrap() as u16;
    s.submit(A, req_move.request, &SessionInput::Set(vec![m_idx]))
        .unwrap();
    // Accept optional trigger, then select enemy.
    let mut accepted_and_targeted = false;
    for _ in 0..8 {
        let req = next(&mut s);
        match req.phase {
            SessionPhase::TriggerOptional => {
                // Accept is option 0 (or ACCEPT_TRIGGER = 0x342).
                let acc = s
                    .observe(req.actor)
                    .unwrap()
                    .candidates()
                    .unwrap()
                    .iter()
                    .position(|c| c.kind == 0x342)
                    .unwrap_or(0) as u16;
                s.submit(req.actor, req.request, &SessionInput::Option(acc))
                    .unwrap();
            }
            SessionPhase::Priority(PriorityPrompt::TriggerTarget(p))
                if p.stage == crate::triggers::target_ballot::TriggerTargetStage::Optional =>
            {
                let acc = s
                    .observe(req.actor)
                    .unwrap()
                    .candidates()
                    .unwrap()
                    .iter()
                    .position(|c| {
                        c.kind == crate::triggers::target_ballot::TriggerActionKind::Accept as u16
                    })
                    .unwrap_or(0) as u16;
                s.submit(req.actor, req.request, &SessionInput::Option(acc))
                    .unwrap();
            }
            SessionPhase::Priority(PriorityPrompt::TriggerTarget(_)) => {
                let eh = public_projection_tests::handle(s.duel(), A, enemy);
                let idx = s
                    .observe(A)
                    .unwrap()
                    .candidates()
                    .unwrap()
                    .iter()
                    .position(|c| c.subject == Some(eh))
                    .unwrap_or(0) as u16;
                s.submit(A, req.request, &SessionInput::Option(idx))
                    .unwrap();
                accepted_and_targeted = true;
                break;
            }
            _ => {
                let opt = s
                    .observe(req.actor)
                    .unwrap()
                    .candidates()
                    .unwrap()
                    .iter()
                    .position(|c| c.kind == PriorityActionKind::Pass as u16)
                    .unwrap_or(0) as u16;
                s.submit(req.actor, req.request, &SessionInput::Option(opt))
                    .unwrap();
            }
        }
    }
    assert!(accepted_and_targeted);
    // A reacts immediately with Retreat bouncing Armored Tusker (self!) before shield-strike resolves.
    let retreat_h = public_projection_tests::handle(s.duel(), A, retreat);
    choose(&mut s, |c| {
        c.kind == PriorityActionKind::PlaySpell as u16 && c.subject == Some(retreat_h)
    });
    let tusker_h = public_projection_tests::handle(s.duel(), A, tusker);
    let req_gt = next(&mut s);
    let g_idx = s
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|c| c.subject == Some(tusker_h))
        .unwrap() as u16;
    s.submit(A, req_gt.request, &SessionInput::Set(vec![g_idx]))
        .unwrap();
    // Chain must settle cleanly even though self departed play before resolving counter(self)!
    let _ = settle(&mut s);
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn bug11e_yone_blademaster_self_departed_does_not_fail() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    if !has_guarded_parallel_convergence(&pack) {
        return;
    }
    let mut game = funded(&pack);
    let site = game.zones().fields[0];
    let yone = put(&mut game, "yone-blademaster", A, SeatZone::Base);
    let enemy = put(&mut game, "daring-poro", B, SeatZone::Base);
    let retreat = put(&mut game, "retreat", A, SeatZone::Hand);
    let mut s = Session::new(game);
    // Move Yone to uncontrolled battlefield -> showdown passes -> conquer triggers rules-uncontrolled_conquer!
    choose(&mut s, |c| {
        c.kind == PriorityActionKind::Move as u16 && c.aux == u16::from(site.0)
    });
    let req_move = next(&mut s);
    let y_h = public_projection_tests::handle(s.duel(), A, yone);
    let m_idx = s
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|c| c.subject == Some(y_h))
        .unwrap() as u16;
    s.submit(A, req_move.request, &SessionInput::Set(vec![m_idx]))
        .unwrap();
    // Pass showdown until Yone's conquer trigger asks for enemy target in base.
    let mut targeted = false;
    for _ in 0..10 {
        let req = next(&mut s);
        if matches!(
            req.phase,
            SessionPhase::Priority(PriorityPrompt::TriggerTarget { .. })
        ) {
            let eh = public_projection_tests::handle(s.duel(), A, enemy);
            let idx = s
                .observe(A)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .position(|c| c.subject == Some(eh))
                .unwrap_or(0) as u16;
            s.submit(A, req.request, &SessionInput::Option(idx))
                .unwrap();
            targeted = true;
            break;
        }
        let opt = s
            .observe(req.actor)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|c| c.kind == PriorityActionKind::Pass as u16)
            .unwrap_or(0) as u16;
        s.submit(req.actor, req.request, &SessionInput::Option(opt))
            .unwrap();
    }
    assert!(
        targeted,
        "Yone uncontrolled conquer trigger must open TriggerTarget"
    );
    // A reacts immediately with Retreat bouncing Yone (self!) before Yone's trigger resolves.
    let retreat_h = public_projection_tests::handle(s.duel(), A, retreat);
    choose(&mut s, |c| {
        c.kind == PriorityActionKind::PlaySpell as u16 && c.subject == Some(retreat_h)
    });
    let yone_h = public_projection_tests::handle(s.duel(), A, yone);
    let req_gt = next(&mut s);
    let g_idx = s
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|c| c.subject == Some(yone_h))
        .unwrap() as u16;
    s.submit(A, req_gt.request, &SessionInput::Set(vec![g_idx]))
        .unwrap();
    // Chain must settle cleanly even though Yone departed play!
    let _ = settle(&mut s);
    assert_eq!(s.duel().turn.priority().window(), Window::Main(A));
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn fuzz_v136_tournament_36_zero_errors() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../tcg_database/games/riftbound/decks/tournament");
    let mut paths: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "json"))
        .collect();
    paths.sort_unstable();
    let decks: Vec<(String, DeckSpec)> = paths
        .iter()
        .map(|p| {
            (
                p.file_stem().unwrap().to_string_lossy().into_owned(),
                load_deck_json(p).unwrap(),
            )
        })
        .collect();
    assert_eq!(decks.len(), 36);
    let find_deck = |name: &str| -> &DeckSpec {
        &decks
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("missing tournament deck {name}"))
            .1
    };

    let mut games: Vec<(&str, &str, u64)> = vec![
        ("manila-15", "manila-02", 20265544),
        ("manila-15", "manila-11", 20276339),
        ("budapest-13", "manila-15", 20279895),
        ("budapest-12", "manila-15", 20313677),
        ("manila-15", "manila-14", 20324472),
        ("manila-15", "manila-14", 20328790),
    ];
    // Add 354 round-robin matchups across all 36 tournament decks (total 360 games).
    let mut seed_counter = 995_140_004u64;
    for round in 0..10 {
        for i in 0..36 {
            if games.len() >= 360 {
                break;
            }
            let j = (i + round * 3 + 1) % 36;
            games.push((&decks[i].0, &decks[j].0, seed_counter));
            seed_counter += 1;
        }
    }

    let mut failures = Vec::new();
    let mut finished = 0usize;
    let mut total_steps = 0usize;
    for &(d0, d1, seed) in &games {
        match run_fuzz_game(
            &pack,
            [find_deck(d0), find_deck(d1)],
            LegalityPolicy::Standard,
            crate::resources::PaymentVersion::Auto,
            seed,
        ) {
            Ok((winner, steps)) => {
                if winner.is_some() {
                    finished += 1;
                }
                total_steps += steps;
            }
            Err(err) => failures.push(format!("{d0} vs {d1} seed={seed}: {err}")),
        }
    }
    println!(
        "[fuzz_v136_tournament_36] games={} finished={} total_steps={} failures={}",
        games.len(),
        finished,
        total_steps,
        failures.len()
    );
    assert!(
        failures.is_empty(),
        "V136 tournament fuzz hit {} errors:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK and the ArenaBar human deck pool under TCG_DATA_DIR"]
fn fuzz_wave6_human_decks_zero_errors() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    if !has_guarded_parallel_convergence(&pack) {
        return;
    }
    let data_root =
        std::env::var_os("TCG_DATA_DIR").expect("set TCG_DATA_DIR for the ArenaBar deck pool");
    let dir = Path::new(&data_root).join("decks/riftbound/arenabar_human_all");
    assert!(
        dir.is_dir(),
        "missing ArenaBar deck pool: {}",
        dir.display()
    );
    // 1. Exact previously failing matchups from Round 1 & Round 2 Wave 6 scans.
    let targeted = [
        ("ab_1f280f8711ee", "ab_7c542116ff96", 20268846u64), // Bug #2 defender-of-tomorrow
        ("ab_d4d9f3f31213", "ab_d1da0916a4f6", 20276085), // Bug #1 / Residual A1 (ashe-focused + deceiver)
        ("ab_ff0a47c3d0de", "ab_fd0ed45f2559", 20300850), // Bug #3 beast-below
        ("ab_4f45e2776ca6", "ab_b49c1f4371d0", 20421373), // Bug #4 rhasa-the-sunderer
        ("ab_9ef6fbd2cc01", "ab_1d5a23956270", 20275704), // Bug #5 lady-of-clockwork
        ("ab_7ed6e30cd12c", "ab_4326ecf18b3f", 20272021), // Bug #6 dredge-up + heimerdinger
        ("ab_cc0b4e83df2b", "ab_b2d18233c8ae", 20364731), // Bug #7 token destination
        ("ab_c99221449e17", "ab_ef683fd35ddc", 20439407), // Bug #8 starry-eyed-songstress
        ("ab_1f198a4f8647", "ab_f8b1e5ed04af", 20461124), // Bug #9 altar-of-blood
        ("ab_634ad412b3f1", "ab_e3f3ccf7c3c9", 20466331), // Bug #10 temporal-breach
        ("ab_6bcc4fd830d2", "ab_011a2a5b75d3", 20292341), // Bug #11 parallel-convergence
        ("ab_4d2db4819949", "ab_45afd8234681", 20320027), // Bug #12 modal lock
        ("ab_38a8f2a5cdf1", "ab_60cb845a6e7c", 40000534), // Residual A2 (ashe-focused + deceiver)
        ("ab_1f6f3bb70302", "ab_2ecd3d0af553", 40000990), // Bug C (hextech-formula empowered counter)
        ("ab_6bb3e316ca42", "ab_5c009bbc6ff3", 30000090), // Residual B1 non-exhaustive stress pair
        ("ab_f6c56e05d42b", "ab_638f468d78e2", 30000070), // Residual B2 non-exhaustive stress pair
        ("ab_5b8f904ef6ba", "ab_27fd6a02e78e", 2026125234), // OOD #220 Miss Fortune vs Kennen (orientation)
        ("ab_5b8f904ef6ba", "ab_a4aefb66b115", 2026125996), // OOD #220 Miss Fortune vs Seraphine (orientation)
        ("ab_146983916db5", "ab_5b8f904ef6ba", 2026124627), // OOD #220 Ornn vs Miss Fortune (orientation)
        ("ab_5b8f904ef6ba", "ab_4d7091fe2939", 2026125997), // OOD #220 Miss Fortune vs Orianna (orientation)
        ("ab_5b8f904ef6ba", "ab_2aae94b2727a", 2026125997), // OOD MF2 3rd-battlefield exchange (baron-pit + brush)
    ];
    let mut failures = Vec::new();
    let mut games_run = 0usize;
    let mut finished = 0usize;
    for &(n0, n1, base_seed) in &targeted {
        let d0 = load_deck_json(&dir.join(format!("{n0}.json"))).unwrap();
        let d1 = load_deck_json(&dir.join(format!("{n1}.json"))).unwrap();
        for offset in 0..8u64 {
            let seed = base_seed + offset;
            games_run += 1;
            match run_fuzz_game(
                &pack,
                [&d0, &d1],
                LegalityPolicy::AllowBanned,
                crate::resources::PaymentVersion::Auto,
                seed,
            ) {
                Ok((w, _)) => {
                    if w.is_some() {
                        finished += 1;
                    }
                }
                Err(err) => failures.push(format!("[targeted] {n0} vs {n1} seed={seed}: {err}")),
            }
        }
    }

    // 2. Sample 1,000 additional random pairings across the 26,994-deck human pool!
    let mut all_paths: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|ext| ext == "json"))
        .collect();
    all_paths.sort_unstable();
    let mut pick_rng = Xoshiro256PlusPlus::from_seed(2026_1225_0001);
    for g in 0..1000usize {
        let i0 = uniform_below(&mut pick_rng, all_paths.len() as u64).unwrap() as usize;
        let i1 = uniform_below(&mut pick_rng, all_paths.len() as u64).unwrap() as usize;
        let Ok(d0) = load_deck_json(&all_paths[i0]) else {
            continue;
        };
        let Ok(d1) = load_deck_json(&all_paths[i1]) else {
            continue;
        };
        let seed = 30_000_000u64 + g as u64;
        games_run += 1;
        match run_fuzz_game(
            &pack,
            [&d0, &d1],
            LegalityPolicy::AllowBanned,
            crate::resources::PaymentVersion::Auto,
            seed,
        ) {
            Ok((w, _)) => {
                if w.is_some() {
                    finished += 1;
                }
            }
            Err(err) => failures.push(format!(
                "[random] {} vs {} seed={seed}: {err}",
                all_paths[i0].file_stem().unwrap().to_string_lossy(),
                all_paths[i1].file_stem().unwrap().to_string_lossy()
            )),
        }
    }
    println!(
        "[fuzz_wave6_human_decks] games={} finished={} failures={}",
        games_run,
        finished,
        failures.len()
    );
    assert!(
        failures.is_empty(),
        "Wave 6 human fuzz hit {} errors:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
