use tcg_ir::vm::AttachmentEligibility;

use super::*;
use crate::{ballots::SPELL_CONCEALED, resources::RuneDomain, turn::EXHAUSTED};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const AZIR: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/major/budapest-lunar-06-azir.json"
);
const NASUS: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/major/baltimore-10k-08-nasus.json"
);
const SOLDIER: &str = "riftbound:sand-soldier";
const ARISE: &str = "riftbound:arise";
const GUARDS: &str = "riftbound:guards";
type Game<'p> = Duel<'p, Xoshiro256PlusPlus>;
type Session<'p> = RiftboundSession<'p, Xoshiro256PlusPlus>;

fn next(session: &mut Session<'_>) -> SessionRequest {
    let SessionProgress::Choice(request) = session.advance().unwrap() else {
        panic!("expected a live session")
    };
    request
}

fn submit(session: &mut Session<'_>, request: SessionRequest, input: SessionInput) {
    session
        .submit(request.actor, request.request, &input)
        .unwrap();
}

fn action(session: &mut Session<'_>, kind: PriorityActionKind, source: Option<EntityRef>) {
    let request = next(session);
    assert!(matches!(
        request.phase,
        SessionPhase::Priority(PriorityPrompt::Choice { .. })
    ));
    let view = session.observe(request.actor).unwrap();
    let index = view
        .candidates()
        .unwrap()
        .iter()
        .position(|action| {
            action.kind == kind as u16
                && source.is_none_or(|object| {
                    action.subject.and_then(|handle| {
                        session.duel().visible_choice_entity(request.actor, handle)
                    }) == Some(object)
                })
        })
        .unwrap_or_else(|| panic!("missing {kind:?} for {source:?} in {request:?}"));
    submit(session, request, SessionInput::Option(index as u16));
}

// Spend the pool before activating a resource source, pass priority and order
// simultaneous triggers. Token placement and ready effects are explicit below.
fn resolve(session: &mut Session<'_>) -> SessionRequest {
    for _ in 0..32 {
        let request = next(session);
        match request.phase {
            SessionPhase::Priority(PriorityPrompt::SpellResources { actor: A, .. }) => {
                let index = session
                    .observe(A)
                    .unwrap()
                    .candidates()
                    .unwrap()
                    .iter()
                    .position(|action| action.kind == crate::spells::CONTINUE_SPELL_PAYMENT)
                    .expect("the pool covers the printed cost without consuming Gold");
                submit(session, request, SessionInput::Option(index as u16));
            }
            SessionPhase::TriggerOrder => submit(session, request, SessionInput::Option(0)),
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
                if matches!(
                    session.duel().turn.priority().window(),
                    Window::SpellPriority(_)
                ) =>
            {
                action(session, PriorityActionKind::Pass, None);
            }
            _ => return request,
        }
    }
    panic!("the chain must settle")
}

fn finished(session: &mut Session<'_>) {
    let request = resolve(session);
    assert!(
        matches!(
            request.phase,
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
        ),
        "{request:?}"
    );
    assert!(session.duel().turn.priority().chain().is_empty());
    assert!(session.duel().pending_triggers().is_empty());
}

fn zone(duel: &Game<'_>, kind: SeatZone) -> ZoneId {
    duel.zones().owned(A, kind).unwrap()
}

fn add(duel: &mut Game<'_>, card: &str, kind: SeatZone) -> EntityRef {
    place(duel, card, A, zone(duel, kind))
}

fn occupy(duel: &mut Game<'_>) -> ZoneId {
    let site = duel.zones().fields[0];
    place(duel, "riftbound:veteran-poro", A, site);
    duel.fields[0].controller = Some(A);
    duel.sync_site_controllers();
    site
}

fn funds(duel: &mut Game<'_>, energy: u32, order: u32) {
    // An otherwise empty pool could still pay with a rune already on the board.
    let runes = zone(duel, SeatZone::Runes);
    let deck = zone(duel, SeatZone::RuneDeck);
    for rune in duel.world().members(runes).unwrap().to_vec() {
        let slot = duel.world().members(deck).unwrap().len() as u16;
        duel.entry
            .world
            .move_entity(
                rune,
                Location { zone: deck, slot },
                IncarnationChange::Advance,
            )
            .unwrap();
    }
    duel.resources
        .set(A, duel.rules.runes.energy(), energy)
        .unwrap();
    duel.resources
        .set(A, duel.rules.runes.power(RuneDomain::Order), order)
        .unwrap();
}

fn assert_funds(duel: &Game<'_>, energy: u32, order: u32) {
    assert_eq!(
        duel.resources.amount(A, duel.rules.runes.energy()),
        Some(energy)
    );
    assert_eq!(
        duel.resources
            .amount(A, duel.rules.runes.power(RuneDomain::Order)),
        Some(order)
    );
}

fn old_soldier(duel: &mut Game<'_>) -> EntityRef {
    let old = add(duel, SOLDIER, SeatZone::Base);
    duel.entry
        .world
        .set_orientation(old.entity, EXHAUSTED)
        .unwrap();
    old
}

fn soldiers(duel: &Game<'_>, location: ZoneId) -> Vec<EntityRef> {
    duel.world()
        .members(location)
        .unwrap()
        .iter()
        .filter_map(|&id| {
            let state = duel.world().entity(id).unwrap();
            let card = &duel.pack.cards[state.definition.0 as usize];
            (duel.pack.strings[card.card_id.to_native() as usize].as_str() == SOLDIER)
                .then(|| duel.world().bind_entity(id).unwrap())
        })
        .collect()
}

fn subjects(session: &Session<'_>) -> Vec<EntityRef> {
    session
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .map(|action| {
            session
                .duel()
                .visible_choice_entity(A, action.subject.unwrap())
                .unwrap()
        })
        .collect()
}

fn choose_destination(session: &mut Session<'_>, destination: ZoneId) {
    let request = resolve(session);
    assert!(
        matches!(
            request.phase,
            SessionPhase::Priority(PriorityPrompt::TokenDestination { actor: A, .. })
        ),
        "{request:?}"
    );
    let base = zone(session.duel(), SeatZone::Base);
    let field = session.duel().zones().fields[0];
    let options: Vec<_> = session
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .map(|action| action.aux)
        .collect();
    assert_eq!(options, [u16::from(base.0), u16::from(field.0)]);
    let index = options
        .iter()
        .position(|&aux| aux == u16::from(destination.0))
        .unwrap();
    submit(session, request, SessionInput::Option(index as u16));
}

fn choose_ready(session: &mut Session<'_>, count: usize, indices: &[u16]) -> Vec<EntityRef> {
    let request = resolve(session);
    assert_eq!((request.actor, request.phase), (A, SessionPhase::Effect));
    let candidates = subjects(session);
    assert_eq!(candidates.len(), count);
    assert!(session.observe(B).unwrap().candidates().is_none());
    let schema = session.observe(A).unwrap().choice_schema().unwrap();
    let ChoiceSchema::Set { min: 0, max } = schema else {
        panic!("unexpected ready choice {schema:?}")
    };
    assert_eq!(usize::from(max).min(count), count.min(2));
    if count > 2 {
        for (actor, invalid) in [(B, vec![0, 1]), (A, vec![0, 0]), (A, vec![0, 1, 2])] {
            assert!(
                session
                    .submit(actor, request.request, &SessionInput::Set(invalid))
                    .is_err()
            );
        }
    }
    submit(session, request, SessionInput::Set(indices.to_vec()));
    candidates
}

fn assert_pose(duel: &Game<'_>, soldier: EntityRef, ready: bool) {
    let state = duel.world().resolve_entity(soldier).unwrap();
    assert_eq!(state.controller, A);
    assert_eq!(state.orientation, if ready { READY } else { EXHAUSTED });
}

fn academy<'p>(pack: &PackView<'p>) -> Game<'p> {
    let definition = setup_duel(pack, NASUS).entry.battlefields[0].definition;
    let name = pack.body.cards[definition.0 as usize].card_id.to_native();
    let mut duel = setup_duel(
        pack,
        &NASUS.replace(
            pack.body.strings[name as usize].as_str(),
            "riftbound:the-academy",
        ),
    );
    occupy(&mut duel);
    let mut session = Session::new(duel);
    for actor in [A, B] {
        assert_eq!(next(&mut session).actor, actor);
        action(&mut session, PriorityActionKind::EndTurn, None);
    }
    assert_eq!(resolve(&mut session).actor, A);
    let mut duel = session.duel().clone();
    assert_eq!(duel.facts.next_spell_repeats, [1, 0]);
    duel.invalidate_priority_ballot();
    duel
}

fn repeat(session: &mut Session<'_>, energy: u32, power: u32) {
    let request = next(session);
    assert!(matches!(
        request.phase,
        SessionPhase::Priority(PriorityPrompt::SpellRepeat { actor: A, .. })
    ));
    let (_, decisions) = session.observe(A).unwrap().spell_repeat().unwrap();
    assert_eq!(
        decisions,
        [RepeatDecision::Pay { energy, power }, RepeatDecision::Skip]
    );
    submit(session, request, SessionInput::Option(0));
    assert_eq!(session.duel().facts.next_spell_repeats, [0, 0]);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn arise_counts_controlled_equipment_and_can_ready_zero_one_or_two_new_soldiers() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (count, choices) in [
        (0, vec![]),
        (1, vec![0]),
        (2, vec![0, 1]),
        (4, vec![]),
        (4, vec![2]),
        (4, vec![1, 3]),
    ] {
        let mut duel = setup_duel(&pack, NASUS);
        funds(&mut duel, 6, 1);
        let base = zone(&duel, SeatZone::Base);
        let field = duel.zones().fields[0];
        let old = old_soldier(&mut duel);
        let spell = add(&mut duel, ARISE, SeatZone::Hand);
        let enemy_base = duel.zones().owned(B, SeatZone::Base).unwrap();
        place(&mut duel, "riftbound:cloth-armor", B, enemy_base);
        add(&mut duel, "riftbound:cloth-armor", SeatZone::Hand);
        add(&mut duel, "riftbound:gold", SeatZone::Base);
        add(&mut duel, "riftbound:hextech-disc", SeatZone::Base);
        let host = place(&mut duel, "riftbound:veteran-poro", A, field);
        for n in 0..count {
            let at = if n < 2 { base } else { field };
            let gear = place(&mut duel, "riftbound:cloth-armor", A, at);
            if n % 2 == 1 {
                let host = if at == base { old } else { host };
                let relation = duel.rules.action_observers.attached.unwrap();
                duel.apply_attachment(A, relation, gear, host, AttachmentEligibility::Eligible)
                    .unwrap();
            }
        }
        let mut session = Session::new(duel);
        action(&mut session, PriorityActionKind::PlaySpell, Some(spell));
        let candidates = if count == 0 {
            Vec::new()
        } else {
            choose_ready(&mut session, count, &choices)
        };
        finished(&mut session);
        let duel = session.duel();
        assert_funds(duel, 0, 0);
        assert_eq!(
            duel.world().locate(spell.entity).unwrap().zone,
            zone(duel, SeatZone::Trash)
        );
        let played = soldiers(duel, base);
        assert_eq!(played.len(), count + 1);
        assert_pose(duel, old, false);
        let might = pack_symbol(pack.body, "stat", "might").unwrap();
        for (i, &token) in candidates.iter().enumerate() {
            assert_ne!(token, old);
            assert!(played.contains(&token));
            assert_pose(duel, token, choices.contains(&(i as u16)));
            assert_eq!(duel.derived_stat(token, might), Some(2));
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn arise_counts_quick_draw_equipment_played_in_response() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, NASUS);
    funds(&mut duel, 7, 1);
    let old = old_soldier(&mut duel);
    let spell = add(&mut duel, ARISE, SeatZone::Hand);
    let gear = add(&mut duel, "riftbound:cloth-armor", SeatZone::Hand);
    let mut session = Session::new(duel);
    action(&mut session, PriorityActionKind::PlaySpell, Some(spell));
    action(&mut session, PriorityActionKind::PlayGear, Some(gear));
    let target = resolve(&mut session);
    assert!(matches!(
        target.phase,
        SessionPhase::Priority(PriorityPrompt::TriggerTarget(_))
    ));
    assert_eq!(subjects(&session), [old]);
    submit(&mut session, target, SessionInput::Option(0));
    let candidates = choose_ready(&mut session, 1, &[0]);
    finished(&mut session);
    let duel = session.duel();
    assert_funds(duel, 0, 0);
    assert_pose(duel, old, false);
    assert_pose(duel, candidates[0], true);
    let gear = duel.world().bind_entity(gear.entity).unwrap();
    assert_eq!(
        duel.facts
            .relation_target(duel.rules.action_observers.attached.unwrap(), gear),
        Some(old)
    );
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn arise_rechecks_its_own_surviving_soldiers_after_a_reaction_to_the_trigger() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, NASUS);
    funds(&mut duel, 7, 1);
    let base = zone(&duel, SeatZone::Base);
    let old = old_soldier(&mut duel);
    let spell = add(&mut duel, ARISE, SeatZone::Hand);
    let reply = add(&mut duel, "riftbound:retreat", SeatZone::Hand);
    for _ in 0..2 {
        add(&mut duel, "riftbound:cloth-armor", SeatZone::Base);
    }
    let mut session = Session::new(duel);
    action(&mut session, PriorityActionKind::PlaySpell, Some(spell));
    action(&mut session, PriorityActionKind::Pass, None);
    action(&mut session, PriorityActionKind::Pass, None);
    assert_eq!(next(&mut session).actor, A);
    let duel = session.duel();
    assert!(matches!(
        &duel.turn.priority().chain().last().unwrap().payload,
        Item::Trigger { prepared, .. } if prepared.capture.is_reflexive()
    ));
    let fresh: Vec<_> = soldiers(duel, base)
        .into_iter()
        .filter(|&s| s != old)
        .collect();
    assert_eq!(fresh.len(), 2);
    action(&mut session, PriorityActionKind::PlaySpell, Some(reply));
    let target = next(&mut session);
    let index = subjects(&session)
        .iter()
        .position(|&s| s == fresh[0])
        .unwrap() as u16;
    let input = match session.observe(A).unwrap().choice_schema().unwrap() {
        ChoiceSchema::Option => SessionInput::Option(index),
        ChoiceSchema::Set { .. } => SessionInput::Set(vec![index]),
        other => panic!("unexpected spell target {other:?}"),
    };
    submit(&mut session, target, input);
    assert_eq!(choose_ready(&mut session, 1, &[0]), [fresh[1]]);
    finished(&mut session);
    let duel = session.duel();
    assert!(!duel.is_live(fresh[0]));
    assert_pose(duel, old, false);
    assert_pose(duel, fresh[1], true);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn arise_repeated_by_the_academy_keeps_separate_ready_choices_for_each_batch() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = academy(&pack);
    funds(&mut duel, 12, 2);
    let old = old_soldier(&mut duel);
    let spell = add(&mut duel, ARISE, SeatZone::Hand);
    let base = zone(&duel, SeatZone::Base);
    let site = duel.zones().fields[0];
    for _ in 0..3 {
        add(&mut duel, "riftbound:cloth-armor", SeatZone::Base);
    }
    let mut session = Session::new(duel);
    action(&mut session, PriorityActionKind::PlaySpell, Some(spell));
    repeat(&mut session, 6, 1);
    for destination in [base, site, base, site, base, site] {
        choose_destination(&mut session, destination);
    }
    let first = choose_ready(&mut session, 3, &[0, 2]);
    let second = choose_ready(&mut session, 3, &[1]);
    finished(&mut session);
    let duel = session.duel();
    assert_funds(duel, 0, 0);
    assert_eq!(soldiers(duel, base).len(), 4);
    assert_eq!(soldiers(duel, site).len(), 3);
    assert_pose(duel, old, false);
    assert!(!first.contains(&old) && !second.contains(&old));
    assert!(first.iter().all(|token| !second.contains(token)));
    for i in 0..3 {
        assert_pose(duel, first[i], i != 1);
        assert_pose(duel, second[i], i == 1);
    }
}

fn choose_payment(session: &mut Session<'_>, affordable: bool, pay: bool) {
    let request = resolve(session);
    assert!(
        matches!(
            request.phase,
            SessionPhase::Priority(PriorityPrompt::TriggerFee { actor: A, .. })
        ),
        "{request:?}"
    );
    let view = session.observe(A).unwrap();
    assert_eq!(view.choice_schema(), Some(ChoiceSchema::Option));
    let kinds: Vec<_> = view
        .candidates()
        .unwrap()
        .iter()
        .map(|action| action.kind)
        .collect();
    assert_eq!(
        kinds,
        [PAY_TRIGGER_FEE, SKIP_TRIGGER_FEE][usize::from(!affordable)..]
    );
    assert!(session.observe(B).unwrap().candidates().is_none());
    if !affordable {
        assert!(
            session
                .submit(A, request.request, &SessionInput::Option(1))
                .is_err()
        );
    }
    let choice = if pay {
        PAY_TRIGGER_FEE
    } else {
        SKIP_TRIGGER_FEE
    };
    let index = kinds.iter().position(|&kind| kind == choice).unwrap();
    submit(session, request, SessionInput::Option(index as u16));
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn guards_from_hand_only_readies_its_own_token_after_optional_order_payment() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (field, available, pay) in [
        (false, 1, true),
        (true, 1, true),
        (true, 1, false),
        (false, 0, false),
    ] {
        let mut duel = setup_duel(&pack, NASUS);
        funds(&mut duel, 3, available);
        if available == 0 {
            duel.resources
                .set(A, duel.rules.runes.power(RuneDomain::Calm), 1)
                .unwrap();
        }
        let old = old_soldier(&mut duel);
        let site = occupy(&mut duel);
        let base = zone(&duel, SeatZone::Base);
        let destination = if field { site } else { base };
        let spell = add(&mut duel, GUARDS, SeatZone::Hand);
        let mut session = Session::new(duel);
        action(&mut session, PriorityActionKind::PlaySpell, Some(spell));
        assert_funds(session.duel(), 0, available);
        choose_destination(&mut session, destination);
        choose_payment(&mut session, available > 0, pay);
        finished(&mut session);
        let duel = session.duel();
        assert_funds(duel, 0, available - u32::from(pay));
        assert_pose(duel, old, false);
        let fresh: Vec<_> = soldiers(duel, destination)
            .into_iter()
            .filter(|&s| s != old)
            .collect();
        assert_eq!(fresh.len(), 1);
        assert_pose(duel, fresh[0], pay);
        assert_eq!(
            duel.derived_stat(fresh[0], pack_symbol(pack.body, "stat", "might").unwrap()),
            Some(2)
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn hidden_guards_reacts_for_zero_and_locks_the_token_to_its_battlefield() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, NASUS);
    let site = occupy(&mut duel);
    let spell = add(&mut duel, GUARDS, SeatZone::Hand);
    funds(&mut duel, 0, 0);
    let calm = duel.rules.runes.power(RuneDomain::Calm);
    duel.resources.set(A, calm, 1).unwrap();
    let mut session = Session::new(duel);
    action(&mut session, PriorityActionKind::Hide, Some(spell));
    assert_eq!(session.duel().resources.amount(A, calm), Some(0));
    assert!(session.observe(B).unwrap().hidden_backs().next().is_some());
    action(&mut session, PriorityActionKind::EndTurn, None);
    assert_eq!(next(&mut session).actor, B);
    let mut duel = session.duel().clone();
    duel.invalidate_priority_ballot();
    funds(&mut duel, 0, 1);
    let hand = duel.zones().owned(B, SeatZone::Hand).unwrap();
    let original = place(&mut duel, "riftbound:consult-the-past", B, hand);
    duel.resources.set(B, duel.rules.runes.energy(), 4).unwrap();
    let mut session = Session::new(duel);
    action(&mut session, PriorityActionKind::PlaySpell, Some(original));
    action(&mut session, PriorityActionKind::Pass, None);
    let request = next(&mut session);
    assert_eq!(request.actor, A);
    let index = session
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|action| {
            action.kind == PriorityActionKind::PlaySpell as u16
                && action.flags & SPELL_CONCEALED != 0
                && action.aux == u16::from(site.0)
        })
        .unwrap();
    submit(&mut session, request, SessionInput::Option(index as u16));
    assert_eq!(session.duel().turn.priority().chain().len(), 2);
    assert!(session.observe(B).unwrap().hidden_backs().next().is_none());
    assert_funds(session.duel(), 0, 1);
    choose_payment(&mut session, true, true);
    finished(&mut session);
    let duel = session.duel();
    assert_funds(duel, 0, 0);
    let entered = soldiers(duel, site);
    assert_eq!(entered.len(), 1);
    assert_pose(duel, entered[0], true);
    assert!(soldiers(duel, zone(duel, SeatZone::Base)).is_empty());
    assert_eq!(
        duel.world().locate(spell.entity).unwrap().zone,
        zone(duel, SeatZone::Trash)
    );
    assert_eq!(
        duel.world().locate(original.entity).unwrap().zone,
        duel.zones().owned(B, SeatZone::Trash).unwrap()
    );
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn guards_repeated_by_the_academy_pays_for_each_new_soldier_separately() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut outcomes = Vec::new();
    for pay_first in [true, false] {
        let mut duel = academy(&pack);
        funds(&mut duel, 6, 1);
        let base = zone(&duel, SeatZone::Base);
        let site = duel.zones().fields[0];
        let spell = add(&mut duel, GUARDS, SeatZone::Hand);
        let mut session = Session::new(duel);
        action(&mut session, PriorityActionKind::PlaySpell, Some(spell));
        repeat(&mut session, 3, 0);
        choose_destination(&mut session, base);
        choose_destination(&mut session, site);
        choose_payment(&mut session, true, pay_first);
        choose_payment(&mut session, !pay_first, !pay_first);
        finished(&mut session);
        let duel = session.duel();
        assert_funds(duel, 0, 0);
        let pair = [base, site].map(|zone| {
            let tokens = soldiers(duel, zone);
            assert_eq!(tokens.len(), 1);
            duel.world().resolve_entity(tokens[0]).unwrap().orientation
        });
        assert!(pair.contains(&EXHAUSTED) && pair.contains(&READY));
        outcomes.push(pair);
    }
    assert_ne!(outcomes[0], outcomes[1]);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn emperor_offers_weaponmaster_for_every_soldier_alongside_the_spells_ready_trigger() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for spell_id in [ARISE, GUARDS] {
        let mut duel = setup_duel(&pack, AZIR);
        let count = if spell_id == ARISE { 2 } else { 1 };
        funds(&mut duel, if count == 2 { 6 } else { 3 }, 1);
        let site = occupy(&mut duel);
        let base = zone(&duel, SeatZone::Base);
        let old = old_soldier(&mut duel);
        let gear: Vec<_> = (0..count)
            .map(|_| add(&mut duel, "riftbound:forgefire-cape", SeatZone::Base))
            .collect();
        let relation = duel.rules.action_observers.attached.unwrap();
        duel.apply_attachment(A, relation, gear[0], old, AttachmentEligibility::Eligible)
            .unwrap();
        add(&mut duel, "riftbound:hextech-disc", SeatZone::Base);
        let enemy = duel.zones().owned(B, SeatZone::Base).unwrap();
        place(&mut duel, "riftbound:cloth-armor", B, enemy);
        let spell = add(&mut duel, spell_id, SeatZone::Hand);
        let mut session = Session::new(duel);
        action(&mut session, PriorityActionKind::PlaySpell, Some(spell));
        choose_destination(&mut session, site);
        if count == 2 {
            choose_destination(&mut session, base);
        }
        let mut offers = 0;
        let mut ready_effects = 0;
        loop {
            let request = resolve(&mut session);
            match request.phase {
                SessionPhase::Priority(PriorityPrompt::TriggerTarget(TriggerTargetPrompt {
                    actor: A,
                    stage: TriggerTargetStage::Optional,
                    ..
                })) => {
                    submit(&mut session, request, SessionInput::Option(0));
                    let target = next(&mut session);
                    assert!(matches!(
                        target.phase,
                        SessionPhase::Priority(PriorityPrompt::TriggerTarget(
                            TriggerTargetPrompt {
                                actor: A,
                                stage: TriggerTargetStage::Target,
                                ..
                            }
                        ))
                    ));
                    let targets = subjects(&session);
                    assert_eq!(targets.len(), count);
                    assert!(gear.iter().all(|item| targets.contains(item)));
                    let choice = targets
                        .iter()
                        .position(|&item| item == gear[offers])
                        .unwrap();
                    submit(&mut session, target, SessionInput::Option(choice as u16));
                    offers += 1;
                }
                SessionPhase::Priority(PriorityPrompt::TriggerFee { .. }) if spell_id == GUARDS => {
                    choose_payment(&mut session, true, true);
                    ready_effects += 1;
                }
                SessionPhase::Effect if spell_id == ARISE => {
                    choose_ready(&mut session, 2, &[0, 1]);
                    ready_effects += 1;
                }
                SessionPhase::Priority(PriorityPrompt::Choice { .. }) => break,
                other => panic!("unexpected trigger decision {other:?}"),
            }
        }
        assert_eq!((offers, ready_effects), (count, 1));
        finished(&mut session);
        let duel = session.duel();
        assert_funds(duel, 0, 0);
        assert_pose(duel, old, false);
        let hosts: Vec<_> = gear
            .iter()
            .map(|&item| duel.facts.relation_target(relation, item).unwrap())
            .collect();
        let fresh: Vec<_> = [base, site]
            .into_iter()
            .flat_map(|at| soldiers(duel, at))
            .filter(|&s| s != old)
            .collect();
        assert_eq!(fresh.len(), count);
        for soldier in fresh {
            assert_pose(duel, soldier, true);
            assert!(hosts.contains(&soldier));
        }
    }
}
