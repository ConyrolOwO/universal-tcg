//! Bind a two-stage belief to one actor and one live post-opening request.
//! Closed-list callers supply a separately sampled legal list D. There is no
//! fallback to the match's private deck metadata, hidden order or gameplay RNG.
use super::{Decklist, HistoryView, encode_request};
use crate::{
    common::features::{UniversalWorldIr, belief::BeliefSpec},
    riftbound::pack_store::{LoadedDeck, LoadedPack},
};
use std::collections::BTreeMap;
use tcg_core::{
    CardDefId, SeatId, ZoneId,
    random::{Xoshiro256PlusPlus, shuffle},
};
use tcg_riftbound::{
    deck::validate_constructed,
    duel::{
        AssignmentLayout, DeterminizationDeck, HiddenPlacement, RiftboundSession, SessionRequest,
        checkpoint::observation_bytes,
    },
    setup::SeatZone,
};

type Session<'p> = RiftboundSession<'p, Xoshiro256PlusPlus>;
/// Keys are request-local zone numbers, values are pack definitions in exact
/// slot order. Decks include fixed known positions. No physical IDs cross the bridge.
pub type WorldAssignment = BTreeMap<u8, Vec<u32>>;

#[derive(Clone, Copy)]
pub enum OpponentDeck<'a> {
    KnownToViewer(&'a LoadedDeck),
    /// A draw D from an external constructed-deck prior, never the true hidden list.
    UnknownToViewer(Option<&'a LoadedDeck>),
}
impl<'a> OpponentDeck<'a> {
    fn public(self) -> Decklist<'a> {
        match self {
            Self::KnownToViewer(deck) => Decklist::KnownToViewer(deck),
            Self::UnknownToViewer(_) => Decklist::UnknownToViewer,
        }
    }
}

pub struct WorldPlan<'a, 'p> {
    session: &'a Session<'p>,
    request: SessionRequest,
    pack: &'a LoadedPack,
    first: Option<SeatId>,
    history: HistoryView<'a>,
    opponent: OpponentDeck<'a>,
    decks: [DeterminizationDeck<'a>; 2],
    layout: AssignmentLayout,
    spec: BeliefSpec,
    root: UniversalWorldIr,
    native: Vec<u8>,
}

// Validate D against the archived format and its resolved inventory. A mutated
// count cache or a list with a different visible legend cannot serve as a prior.
fn checked_deck<'a>(
    session: &Session<'_>,
    actor: SeatId,
    seat: SeatId,
    pack: &LoadedPack,
    deck: &'a LoadedDeck,
) -> Result<DeterminizationDeck<'a>, String> {
    let resolved = validate_constructed(&pack.view, &deck.spec)
        .map_err(|e| format!("illegal constructed deck: {e:?}"))?;
    let counts = |sections: &[&str]| {
        let mut map = BTreeMap::new();
        for section in sections {
            for row in resolved.sections.get(*section).into_iter().flatten() {
                *map.entry(row.card).or_insert(0u16) += row.count;
            }
        }
        map
    };
    if counts(&["main", "chosen_champion"]) != deck.main_counts
        || counts(&["runes"]) != deck.rune_counts
        || counts(&["battlefields"]) != deck.battlefield_counts
    {
        return Err("deck count cache disagrees with validated deck".into());
    }
    let view = session.observe(actor).ok_or("invalid observer")?;
    let zones = session.duel().zones();
    for (role, section) in [
        (SeatZone::Legend, "legend"),
        (SeatZone::Champion, "chosen_champion"),
    ] {
        let zone = zones.owned(seat, role).ok_or("invalid seat")?;
        let expected = counts(&[section]);
        if view
            .cards_in(zone)
            .into_iter()
            .flatten()
            .any(|card| !expected.contains_key(&card.definition))
        {
            return Err(format!("deck conflicts with visible {section}"));
        }
    }
    Ok(DeterminizationDeck {
        main: &deck.main_counts,
        runes: &deck.rune_counts,
        battlefields: &deck.battlefield_counts,
    })
}

impl<'a, 'p> WorldPlan<'a, 'p> {
    pub fn new(
        session: &'a Session<'p>,
        request: SessionRequest,
        pack: &'a LoadedPack,
        first: Option<SeatId>,
        history: HistoryView<'a>,
        own: &'a LoadedDeck,
        opponent: OpponentDeck<'a>,
    ) -> Result<Self, String> {
        let actor = request.actor;
        if session.request(actor) != Some(request) {
            return Err("stale belief request".into());
        }
        let other = SeatId::new(1 - actor.index()).ok_or("invalid opponent")?;
        let selected = match opponent {
            OpponentDeck::KnownToViewer(d) | OpponentDeck::UnknownToViewer(Some(d)) => d,
            OpponentDeck::UnknownToViewer(None) => {
                return Err(
                    "closed-list world requires an independently selected legal deck D".into(),
                );
            }
        };
        let mut decks = [
            checked_deck(session, actor, actor, pack, own)?,
            checked_deck(session, actor, other, pack, selected)?,
        ];
        if actor.index() == 1 {
            decks.swap(0, 1);
        }
        let layout = session
            .duel()
            .assignment_layout(actor, decks)
            .map_err(|e| e.to_string())?;
        let inventory: Vec<_> = layout
            .inventory(other, HiddenPlacement::Deck)
            .ok_or("missing opposing inventory")?
            .iter()
            .filter_map(|(id, &n)| (n > 0).then_some((id.0, n)))
            .collect();
        let hidden: Vec<_> = inventory
            .iter()
            .filter_map(|&(id, _)| pack.quick_meta(CardDefId(id)).is_hidden.then_some(id))
            .collect();
        let slots = |role| {
            layout
                .zones
                .iter()
                .filter(|z| z.seat == other && z.placement == role)
                .map(|z| z.slots)
                .sum::<usize>()
        };
        // Once D is selected, the conditional physical prior is known, even
        // though the policy observation must still contain an empty OPP_POOL.
        let spec = BeliefSpec::new(
            inventory,
            vec![hidden; slots(HiddenPlacement::Concealed)],
            slots(HiddenPlacement::Hand),
        )?;
        let root = encode_request(session, request, pack, first, opponent.public(), history)?.world;
        let native = observation_bytes(session, actor).map_err(|e| e.to_string())?;
        Ok(Self {
            session,
            request,
            pack,
            first,
            history,
            opponent,
            decks,
            layout,
            spec,
            root,
            native,
        })
    }

    /// AR features obey the viewer's permissions in both Rust and Python.
    /// The internal physical reference sampler remains conditioned on D.
    pub fn spec(&self) -> BeliefSpec {
        self.spec
            .clone()
            .with_visibility(self.root.decklist_visibility)
    }
    pub fn layout(&self) -> BTreeMap<u8, Vec<Option<u32>>> {
        self.layout
            .zones
            .iter()
            .map(|z| {
                let mut slots = vec![None; z.slots + z.fixed.len()];
                for (&i, id) in &z.fixed {
                    slots[i] = Some(id.0);
                }
                (z.zone.0, slots)
            })
            .collect()
    }

    /// The decoder scores a hand multiset. Its physical hand positions are
    /// exchangeable, so choose their order uniformly before the direct commit.
    pub fn sample(&self, seed: u64) -> Result<WorldAssignment, String> {
        let mut rng = Xoshiro256PlusPlus::from_seed(seed);
        let mut draw = self.spec.sample(&mut rng, None)?;
        shuffle(&mut draw.hand, &mut rng).map_err(|e| e.to_string())?;
        self.materialize(
            &draw.concealed,
            &draw.hand,
            &draw.deck,
            seed ^ 0xd1b5_4a32_d192_ed03,
        )
    }

    /// Fill the exact opposing main assignment, ordered by zone and then slot.
    /// The seed is only for independent partitions outside the AR prediction.
    /// The caller supplies just the unknown portion of the opposing deck.
    pub fn materialize(
        &self,
        concealed: &[u32],
        hand: &[u32],
        deck: &[u32],
        seed: u64,
    ) -> Result<WorldAssignment, String> {
        let mut pool: BTreeMap<_, _> = self.spec.inventory().into_iter().collect();
        if concealed.len() != self.spec.eligible().len() || hand.len() != self.spec.hand_size() {
            return Err("wrong belief partition lengths".into());
        }
        for &id in concealed.iter().chain(hand).chain(deck) {
            let count = pool.get_mut(&id).ok_or("card outside belief inventory")?;
            *count = count.checked_sub(1).ok_or("too many copies of card")?;
        }
        if pool.values().any(|&n| n != 0)
            || concealed
                .iter()
                .any(|&id| !self.pack.quick_meta(CardDefId(id)).is_hidden)
        {
            return Err("incomplete assignment or ineligible concealed card".into());
        }
        let mut concealed = concealed.iter().copied();
        let mut rng = Xoshiro256PlusPlus::from_seed(seed);
        let mut rows = BTreeMap::new();
        for z in &self.layout.zones {
            let mut cards = match z.placement {
                // The AR prediction covers the opposing main partition only.
                HiddenPlacement::Concealed | HiddenPlacement::Hand
                    if z.seat == self.request.actor =>
                {
                    return Err("unexpected hidden hand or concealed slots for acting seat".into());
                }
                HiddenPlacement::Concealed => concealed.by_ref().take(z.slots).collect(),
                HiddenPlacement::Hand => hand.to_vec(),
                HiddenPlacement::Deck if z.seat != self.request.actor => deck.to_vec(),
                _ => {
                    let mut stack: Vec<_> = self
                        .layout
                        .inventory(z.seat, z.placement)
                        .ok_or("unknown inventory")?
                        .iter()
                        .flat_map(|(id, &n)| std::iter::repeat_n(id.0, usize::from(n)))
                        .collect();
                    shuffle(&mut stack, &mut rng).map_err(|e| e.to_string())?;
                    stack
                }
            };
            if cards.len() != z.slots {
                return Err("inconsistent zone assignment".into());
            }
            for (&slot, def) in &z.fixed {
                cards.insert(slot, def.0);
            }
            rows.insert(z.zone.0, cards);
        }
        Ok(rows)
    }

    /// No resampling. Reject on any disagreement with both native and feat4
    /// observations, including legal options, costs, handles and schema.
    pub fn submit(
        &self,
        assignment: &WorldAssignment,
        world_seed: u64,
    ) -> Result<Session<'p>, String> {
        let native = assignment
            .iter()
            .map(|(&zone, row)| (ZoneId(zone), row.iter().copied().map(CardDefId).collect()))
            .collect();
        let fork = self
            .session
            .determinize_with_assignment(self.request, self.decks, &native, world_seed)
            .map_err(|e| e.to_string())?;
        if observation_bytes(&fork, self.request.actor).map_err(|e| e.to_string())? != self.native {
            return Err("determinization changed the native observation or ballot".into());
        }
        let projected = encode_request(
            &fork,
            self.request,
            self.pack,
            self.first,
            self.opponent.public(),
            self.history,
        )?;
        if projected.world != self.root {
            return Err("determinization changed the feat4 projection".into());
        }
        Ok(fork)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::riftbound::pack_store::load_pack_and_decks;
    use tcg_ir::vm::{HostStep, Origin, VmHost, VmIntent};
    use tcg_riftbound::{
        duel::{Duel, SessionProgress},
        setup::{DuelEntry, OpeningProgress, PreparedOpening},
    };
    const A: SeatId = SeatId::new(0).unwrap();
    const B: SeatId = SeatId::new(1).unwrap();
    fn fixture() -> (&'static LoadedPack, LoadedDeck) {
        let (p, d) = crate::riftbound::tests::real_pack_and_decks().unwrap();
        let (pack, decks) = load_pack_and_decks(&p, &d).unwrap();
        (
            pack,
            decks
                .into_iter()
                .find(|deck| deck.deck_id == "budapest-04")
                .unwrap(),
        )
    }
    fn entry(
        pack: &'static LoadedPack,
        own: &LoadedDeck,
        opponent: &LoadedDeck,
    ) -> DuelEntry<Xoshiro256PlusPlus> {
        let mut opening = PreparedOpening::new(&pack.view, [&own.spec, &opponent.spec])
            .unwrap()
            .start(Some(A), Xoshiro256PlusPlus::from_seed(136))
            .unwrap();
        for _ in 0..2 {
            let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
                panic!()
            };
            opening.submit_mulligan(actor, request_id, &[]).unwrap();
        }
        opening.finish_empty_beginning().unwrap();
        opening.into_first_main().unwrap()
    }
    fn next(s: &mut Session<'_>) -> SessionRequest {
        let SessionProgress::Choice(r) = s.advance().unwrap() else {
            panic!()
        };
        r
    }
    fn faces(s: &Session<'_>, zone: ZoneId) -> Vec<u32> {
        let w = s.duel().world();
        w.members(zone)
            .unwrap()
            .iter()
            .map(|&id| w.entity(id).unwrap().definition.0)
            .collect()
    }
    fn plan<'a>(
        s: &'a Session<'static>,
        r: SessionRequest,
        pack: &'static LoadedPack,
        deck: &'a LoadedDeck,
        opponent: OpponentDeck<'a>,
    ) -> Result<WorldPlan<'a, 'static>, String> {
        WorldPlan::new(s, r, pack, Some(A), HistoryView::default(), deck, opponent)
    }
    #[test]
    #[ignore = "requires signed V136 tournament data"]
    fn explicit_world_preserves_known_top_ballot_and_every_deck_slot() {
        let (pack, deck) = fixture();
        let initial = entry(pack, &deck, &deck);
        let top = initial.zones.owned(A, SeatZone::Deck).unwrap();
        let other = initial.zones.owned(B, SeatZone::Deck).unwrap();
        let legend = initial.zones.owned(A, SeatZone::Legend).unwrap();
        let source = initial
            .world
            .bind_entity(initial.world.members(legend).unwrap()[0])
            .unwrap();
        let mut duel =
            Duel::from_prepared(&pack.view, initial, pack.default_rules.clone()).unwrap();
        let origin = Origin {
            actor: A,
            source,
            chain_item: None,
        };
        let HostStep::NeedChoice { payload, .. } = VmHost::emit(
            &mut duel,
            origin,
            VmIntent::InspectTop {
                player: A,
                zone: top,
            },
        )
        .unwrap() else {
            panic!()
        };
        VmHost::resume_intent(
            &mut duel,
            origin,
            payload,
            &tcg_riftbound::predict::PredictDecision::Keep.answer(),
        )
        .unwrap();
        let mut s = Session::new(duel);
        let r = next(&mut s);
        let plan = plan(&s, r, pack, &deck, OpponentDeck::KnownToViewer(&deck)).unwrap();
        let before = [top, other].map(|z| faces(&s, z));
        assert_eq!(plan.layout()[&top.0][0], Some(before[0][0]));
        assert_eq!(
            plan.root.opp_pool,
            plan.spec().inventory().into_iter().collect()
        );
        let mut orders = std::collections::BTreeSet::new();
        for seed in 0..16 {
            let draw = plan.sample(seed).unwrap();
            let fork = plan.submit(&draw, seed + 55).unwrap();
            orders.insert(draw[&top.0].clone());
            for z in [top, other] {
                assert_eq!(faces(&fork, z), draw[&z.0]);
            }
            assert_eq!(
                s.observe(A).unwrap().candidates(),
                fork.observe(A).unwrap().candidates()
            );
            let mut invalid = draw.clone();
            let cards = invalid.get_mut(&top.0).unwrap();
            let swap = cards.iter().position(|&id| id != cards[0]).unwrap();
            cards.swap(0, swap);
            assert!(plan.submit(&invalid, seed).is_err());
            let mut invalid = draw.clone();
            let cards = invalid.get_mut(&other.0).unwrap();
            cards[0] = *cards.iter().find(|&&id| id != cards[0]).unwrap();
            assert!(plan.submit(&invalid, seed).is_err());
            let mut invalid = draw.clone();
            invalid.remove(&other.0);
            assert!(plan.submit(&invalid, seed).is_err());
            assert_eq!([top, other].map(|z| faces(&s, z)), before);
        }
        assert!(orders.len() > 1);
    }

    #[test]
    #[ignore = "requires signed V136 tournament data"]
    fn closed_list_one_copy_swap_cannot_change_samples_or_inputs() {
        let (pack, deck) = fixture();
        // Adjacent rows keep all other physical slots identical before shuffling.
        let mut alternate = deck.clone();
        for (name, delta) in [("orianna-exquisite", -1i8), ("reckless-innovator", 1)] {
            let slug = format!("riftbound:{name}");
            let entry = alternate
                .spec
                .sections
                .get_mut("main")
                .unwrap()
                .iter_mut()
                .find(|e| e.card_id == slug)
                .unwrap();
            entry.count = entry.count.checked_add_signed(delta).unwrap();
            *alternate
                .main_counts
                .get_mut(&pack.id_to_def[&slug])
                .unwrap() = u16::from(entry.count);
        }
        let games = [&deck, &alternate].map(|d| {
            let mut s = Session::new(
                Duel::from_prepared(
                    &pack.view,
                    entry(pack, &deck, d),
                    pack.default_rules.clone(),
                )
                .unwrap(),
            );
            let r = next(&mut s);
            assert_eq!(r.actor, A);
            assert!(plan(&s, r, pack, &deck, OpponentDeck::UnknownToViewer(None)).is_err());
            (s, r)
        });
        let zones = games[0].0.duel().zones();
        let changed = [SeatZone::Deck, SeatZone::Hand]
            .iter()
            .map(|&role| {
                let zone = zones.owned(B, role).unwrap();
                faces(&games[0].0, zone)
                    .into_iter()
                    .zip(faces(&games[1].0, zone))
                    .filter(|(a, b)| a != b)
                    .count()
            })
            .sum::<usize>();
        assert_eq!(changed, 1);
        for hypothesis in [&deck, &alternate] {
            let [left, right] = games.each_ref().map(|(s, r)| {
                plan(
                    s,
                    *r,
                    pack,
                    &deck,
                    OpponentDeck::UnknownToViewer(Some(hypothesis)),
                )
                .unwrap()
            });
            assert_eq!(left.native, right.native);
            assert_eq!(
                serde_json::to_vec(&left.root).unwrap(),
                serde_json::to_vec(&right.root).unwrap()
            );
            assert!(left.root.opp_pool.is_empty() && right.root.opp_pool.is_empty());
            assert_eq!(left.spec().inventory(), right.spec().inventory());
            let step = left.spec().step(&[], &[], None).unwrap();
            assert_eq!(
                step.stage,
                crate::common::features::belief::BeliefStage::Hand
            );
            assert!(step.mask.iter().any(|m| *m));
            for (allowed, prior) in step.mask.iter().zip(step.log_prior) {
                assert_eq!(prior, if *allowed { 0. } else { f64::NEG_INFINITY });
            }
            assert_eq!(left.layout(), right.layout());
            for seed in 0..16 {
                let assignment = left.sample(seed).unwrap();
                assert_eq!(assignment, right.sample(seed).unwrap());
                let a = left.submit(&assignment, seed).unwrap();
                let b = right.submit(&assignment, seed).unwrap();
                for seat in [A, B] {
                    assert_eq!(
                        observation_bytes(&a, seat).unwrap(),
                        observation_bytes(&b, seat).unwrap()
                    );
                }
                let mut actual = BTreeMap::new();
                for role in [SeatZone::Champion, SeatZone::Deck, SeatZone::Hand] {
                    let zone = zones.owned(B, role).unwrap();
                    for id in faces(&a, zone) {
                        *actual.entry(CardDefId(id)).or_insert(0u16) += 1;
                    }
                }
                assert_eq!(actual, hypothesis.main_counts);
            }
        }
        let mut invalid = deck.clone();
        invalid.spec.sections.get_mut("main").unwrap().pop();
        assert!(
            plan(
                &games[0].0,
                games[0].1,
                pack,
                &deck,
                OpponentDeck::UnknownToViewer(Some(&invalid))
            )
            .is_err()
        );
    }

    #[test]
    #[ignore = "requires signed V136 tournament data"]
    fn real_hide_accepts_only_eligible_complete_assignments() {
        use crate::{common::features::Verb, riftbound::feat4::Symbol};
        use tcg_core::{IncarnationChange, Location};
        use tcg_riftbound::movement::{MoveCommand, MoveCommit, RouteRule};
        let (pack, deck) = fixture();
        let mut opening = entry(pack, &deck, &deck);
        let hand = opening.zones.owned(A, SeatZone::Hand).unwrap();
        let base = opening.zones.owned(A, SeatZone::Base).unwrap();
        let pile = opening.zones.owned(A, SeatZone::Deck).unwrap();
        let mut put = |to: ZoneId, find: &dyn Fn(CardDefId) -> bool| {
            let id = [hand, pile]
                .into_iter()
                .flat_map(|z| opening.world.members(z).unwrap())
                .copied()
                .find(|&id| find(opening.world.entity(id).unwrap().definition))
                .unwrap();
            if opening.world.locate(id).unwrap().zone != to {
                opening
                    .world
                    .move_entity(
                        id,
                        Location { zone: to, slot: 0 },
                        IncarnationChange::Advance,
                    )
                    .unwrap();
            }
            opening.world.bind_entity(id).unwrap()
        };
        let mover = put(base, &|id| id == pack.id_to_def["riftbound:scuttle-crab"]);
        put(hand, &|id| pack.quick_meta(id).is_hidden);
        let mut duel =
            Duel::from_prepared(&pack.view, opening, pack.default_rules.clone()).unwrap();
        for resource in pack.power_resources {
            VmHost::emit(
                &mut duel,
                Origin {
                    actor: A,
                    source: mover,
                    chain_item: None,
                },
                VmIntent::AddResource {
                    player: A,
                    resource,
                    count: 1,
                },
            )
            .unwrap();
        }
        let route = |_: &_, _| RouteRule::default();
        let mut movement = duel
            .prepare_move(
                MoveCommand {
                    actor: A,
                    destination: duel.zones().fields[0],
                },
                route,
            )
            .unwrap();
        let n = movement
            .candidates()
            .iter()
            .position(|c| c.unit == mover)
            .unwrap();
        let MoveCommit::Applied(moved) =
            duel.commit_move(&mut movement, &[n as u16], route).unwrap()
        else {
            panic!()
        };
        assert!(duel.open_move_showdown(moved, false).unwrap());
        let mut s = Session::new(duel);
        let mut hidden = false;
        for _ in 0..32 {
            let r = next(&mut s);
            if r.actor == B && hidden {
                let back = s
                    .observe(B)
                    .unwrap()
                    .hidden_backs()
                    .next()
                    .unwrap()
                    .private_zone;
                let mut plan =
                    plan(&s, r, pack, &deck, OpponentDeck::KnownToViewer(&deck)).unwrap();
                assert_eq!(plan.spec.eligible().len(), 1);
                let before = observation_bytes(&s, B).unwrap();
                let mut world = plan.sample(700).unwrap();
                let fork = plan.submit(&world, 701).unwrap();
                assert_eq!(faces(&fork, back), world[&back.0]);
                assert!(pack.quick_meta(CardDefId(world[&back.0][0])).is_hidden);
                let pos = world[&pile.0]
                    .iter()
                    .position(|&id| !pack.quick_meta(CardDefId(id)).is_hidden)
                    .unwrap();
                let invalid = world[&pile.0][pos];
                world.get_mut(&pile.0).unwrap()[pos] = world[&back.0][0];
                world.get_mut(&back.0).unwrap()[0] = invalid;
                assert!(plan.submit(&world, 702).err().unwrap().contains("Hidden"));
                // A future own hidden zone cannot consume the opponent's AR draw.
                for zone in [hand, back] {
                    let i = plan
                        .layout
                        .zones
                        .iter()
                        .position(|z| z.zone == zone)
                        .unwrap();
                    assert_eq!(plan.layout.zones[i].seat, A);
                    plan.layout.zones[i].seat = B;
                    assert!(plan.sample(700).unwrap_err().contains("acting seat"));
                    plan.layout.zones[i].seat = A;
                }
                assert_eq!(observation_bytes(&s, B).unwrap(), before);
                return;
            }
            let codec = encode_request(
                &s,
                r,
                pack,
                Some(A),
                Decklist::KnownToViewer(&deck),
                HistoryView::default(),
            )
            .unwrap();
            let (paths, _) = codec.legal_sequences(128);
            let path = paths
                .iter()
                .min_by_key(|path| match path.first() {
                    Some(Symbol::Verb(Verb::HideOrSet)) => 0,
                    Some(Symbol::Verb(Verb::DeclineOrSkip | Verb::EndTurn | Verb::Pass)) => 1,
                    _ => 2,
                })
                .unwrap();
            hidden |= path.first() == Some(&Symbol::Verb(Verb::HideOrSet));
            s = codec.replay(path).unwrap();
        }
        panic!("second player's decision after real Hide was not reached")
    }
}
