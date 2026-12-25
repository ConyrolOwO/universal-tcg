//! Closed-list lookahead. Only the actor's registered list, public catalog,
//! actor-visible history, and independent probe RNG enter the sampler.
use super::*;
use crate::riftbound::feat4::{
    CandidateClass,
    belief::{OpponentDeck, WorldPlan},
    classify,
};
use sha2::{Digest, Sha256};
use tcg_core::random::{RngSource, uniform_below};
use tcg_riftbound::duel::{PriorityPrompt, SessionPhase};

const WORLD_COUNT: usize = 4;
const MAX_PATHS: usize = 4096;

type SampledRoot = Vec<(Slot, String)>;

impl EnvPool {
    fn require_restricted(&self) -> Result<(), String> {
        if self.visibility != OppDecklistVisibility::UnknownToViewer
            || self.enable_privileged
            || self.use_deck_summary
        {
            return Err(
                "restricted lookahead requires a closed, unprivileged pool without deck summaries"
                    .into(),
            );
        }
        Ok(())
    }

    /// Classify native requests before applying the caller's tactical/Pass filter.
    pub fn restricted_windows(&self, slot_ids: &[usize]) -> Result<Vec<&'static str>, String> {
        self.require_restricted()?;
        slot_ids
            .iter()
            .map(|&id| {
                let State::Main(session, request) = &self.slot(id)?.state else {
                    return Ok("other");
                };
                let view = session.observe(request.actor).ok_or("missing actor")?;
                Ok(match request.phase {
                    SessionPhase::Priority(PriorityPrompt::Choice { .. }) => {
                        if session.duel().turn().priority().showdown().is_some() {
                            "battle"
                        } else if !view.public_chain_items().is_empty() {
                            "chain"
                        } else {
                            "other"
                        }
                    }
                    SessionPhase::Effect => "choice",
                    SessionPhase::Priority(_)
                        if view.candidates().unwrap_or_default().iter().any(|c| {
                            matches!(
                                classify(request.phase, c),
                                Ok(CandidateClass::Executable(Verb::SelectTarget))
                            )
                        }) =>
                    {
                        "choice"
                    }
                    _ => "other",
                })
            })
            .collect()
    }

    fn restricted_root(
        pack: &'static LoadedPack,
        catalog: &[LoadedDeck],
        fold_runes: bool,
        source: &Slot,
        seed: u64,
        copies: usize,
    ) -> Result<SampledRoot, String> {
        if !(1..=MAX_PATHS).contains(&copies) {
            return Err("invalid copy count".into());
        }
        let visibility = OppDecklistVisibility::UnknownToViewer;
        let State::Main(session, request) = &source.state else {
            return Err("requires a live post-mulligan request".into());
        };
        let actor = request.actor;
        let own_index = source.decks[usize::from(actor.index())];
        let other = SeatId::new(1 - actor.index()).ok_or("invalid actor")?;
        let view = session.observe(actor).ok_or("missing actor")?;
        let legend = session
            .duel()
            .zones()
            .owned(other, SeatZone::Legend)
            .ok_or("missing legend zone")?;
        let visible = view.cards_in(legend).unwrap_or_default();
        let ballot = Self::decision_for(pack, catalog, visibility, fold_runes, source)?;
        let (paths, complete) = ballot.legal_sequences(MAX_PATHS);
        if !complete || paths.is_empty() {
            return Err("empty or incomplete policy ballot".into());
        }

        // A public legend is a cheap prefilter. The full validation covers
        // champion, all exposed cards, fixed positions and hidden capacities.
        let mut plans = Vec::new();
        for (index, d) in catalog.iter().enumerate() {
            if !visible.iter().all(|card| {
                d.spec.sections.get("legend").is_some_and(|rows| {
                    rows.iter()
                        .any(|row| pack.id_to_def.get(&row.card_id) == Some(&card.definition))
                })
            }) {
                continue;
            }
            if let Ok(plan) = WorldPlan::new(
                session,
                *request,
                pack,
                Some(source.first),
                source.history.for_viewer(actor),
                &catalog[own_index],
                OpponentDeck::UnknownToViewer(Some(d)),
            ) {
                plans.push((index, plan));
            }
        }
        if plans.is_empty() {
            return Err("no compatible public catalog hypothesis".into());
        }

        let mut rng = Rng::from_seed(seed);
        let mut worlds = Vec::with_capacity(WORLD_COUNT);
        for _ in 0..WORLD_COUNT {
            let draw = uniform_below(&mut rng, plans.len() as u64).map_err(|e| e.to_string())?;
            let (hypothesis, plan) = &plans[draw as usize];
            let assignment = plan.sample(rng.next_u64().map_err(|e| e.to_string())?)?;
            let world_seed = rng.next_u64().map_err(|e| e.to_string())?;
            let fork = plan.submit(&assignment, world_seed)?;
            let history = source.history.for_search(&fork, actor);
            let mut decks = [*hypothesis; 2];
            decks[usize::from(actor.index())] = own_index;
            let slot = Slot {
                use_deck_summary: false,
                suppress_basic_runes: source.suppress_basic_runes,
                state: State::Main(Box::new(fork), *request),
                history,
                first: source.first,
                fixed_first: source.fixed_first,
                decks,
                custom_decks: None,
                opening_seed: source.opening_seed,
                seed: world_seed,
                personas: [0, 0],
                trace: None,
            };

            let actual = Self::decision_for(pack, catalog, visibility, fold_runes, &slot)?;
            let (projected, exhaustive) = actual.legal_sequences(MAX_PATHS);
            if !exhaustive
                || paths != projected
                || ballot.world() != actual.world()
                || paths.iter().any(|p| ballot.decode(p) != actual.decode(p))
            {
                return Err("sample changed policy observation or legal ballot".into());
            }
            let bytes =
                serde_json::to_vec(&(&catalog[*hypothesis].deck_id, assignment, world_seed))
                    .map_err(|e| e.to_string())?;
            worlds.push((slot, format!("{:x}", Sha256::digest(bytes))));
        }
        Ok(worlds)
    }

    /// Each root either contributes all four worlds or no rows at all.
    /// Copies of a given world share the same sampled future RNG state.
    pub fn restricted_forks(
        &mut self,
        slot_ids: &[usize],
        seeds: &[u64],
        copies: &[usize],
    ) -> Result<RestrictedForks<Self>, String> {
        self.require_restricted()?;
        if slot_ids.len() != seeds.len() || seeds.len() != copies.len() {
            return Err("expected one probe seed and copy count per slot".into());
        }
        // Sessions have a private RefCell cache. Give each worker exclusive
        // access to one source slot, including repeated probes of that slot.
        let (pack, catalog, fold) = (self.pack, &self.catalog, self.fold_equivalent_runes);
        let mut jobs: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (pos, &id) in slot_ids.iter().enumerate() {
            jobs.entry(id).or_default().push(pos);
        }
        let work: Vec<_> = self
            .slots
            .iter_mut()
            .enumerate()
            .filter_map(|(id, slot)| Some((slot.as_mut()?, jobs.remove(&id)?)))
            .collect();
        let results: Vec<_> = work
            .into_par_iter()
            .flat_map_iter(|(slot, positions)| {
                positions.into_iter().map(move |pos| {
                    (
                        pos,
                        Self::restricted_root(pack, catalog, fold, slot, seeds[pos], copies[pos]),
                    )
                })
            })
            .collect();
        let mut sampled: Vec<_> = (0..slot_ids.len())
            .map(|_| Err("invalid or uninitialized slot".to_owned()))
            .collect();
        for (pos, result) in results {
            sampled[pos] = result;
        }
        let mut slots = Vec::new();
        let mut errors = Vec::with_capacity(sampled.len());
        let mut offsets = vec![0];
        let mut fingerprints = Vec::new();
        for (result, &count) in sampled.into_iter().zip(copies) {
            match result {
                Ok(worlds) => {
                    for (slot, digest) in worlds {
                        slots.extend(std::iter::repeat_n(Some(slot), count));
                        fingerprints.push(digest);
                    }
                    errors.push(None);
                }
                Err(message) => errors.push(Some(message)),
            }
            offsets.push(slots.len());
        }
        if slots.is_empty() {
            slots.push(None);
        }
        let pool = Self {
            pack: self.pack,
            catalog: self.catalog.clone(),
            slots,
            visibility: self.visibility,
            enable_privileged: false,
            transition: self.transition,
            synergy: self.synergy.clone(),
            fold_equivalent_runes: self.fold_equivalent_runes,
            skip_forced: self.skip_forced,
            suppress_basic_runes: self.suppress_basic_runes,
            use_deck_summary: false,
            allow_banned: self.allow_banned,
            rules: Arc::clone(&self.rules),
            personas: PersonaSuite::default_suite(),
        };
        Ok((pool, offsets, fingerprints, errors))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tcg_riftbound::duel::checkpoint::observation_bytes;

    fn fixture() -> EnvPool {
        let (pack, decks) =
            crate::riftbound::tests::real_pack_and_decks().expect("signed V136 pack required");
        EnvPool::new_with_payment(
            &pack,
            &decks,
            2,
            OppDecklistVisibility::UnknownToViewer,
            PaymentVersion::Auto,
        )
        .unwrap()
        .with_fold_equivalent_runes(true)
        .with_skip_forced(true)
    }

    fn finish_opening(pool: &mut EnvPool) {
        for _ in 0..2 {
            let actions: Vec<_> = (0..pool.num_envs())
                .map(|i| {
                    let path = pool
                        .decision(i)
                        .unwrap()
                        .encode(&BridgeAction::Set(vec![]))
                        .unwrap();
                    (i, path)
                })
                .collect();
            pool.step(&actions).unwrap();
        }
    }

    // Test-only truth checks ensure the negative control really changed.
    fn faces(pool: &EnvPool, index: usize, seat: SeatId, role: SeatZone) -> Vec<u32> {
        let root = pool.root(index).unwrap();
        let zone = root.session.duel().zones().owned(seat, role).unwrap();
        let world = root.session.duel().world();
        world
            .members(zone)
            .unwrap()
            .iter()
            .map(|&id| world.entity(id).unwrap().definition.0)
            .collect()
    }

    fn public(pool: &EnvPool, index: usize) -> (Vec<u8>, Vec<u8>, Vec<Vec<Symbol>>) {
        let root = pool.root(index).unwrap();
        let decision = pool.decision(index).unwrap();
        let (paths, complete) = decision.legal_sequences(MAX_PATHS);
        assert!(complete && !paths.is_empty());
        assert!(decision.world().opp_pool.is_empty());
        (
            observation_bytes(root.session, root.request.actor).unwrap(),
            serde_json::to_vec(decision.world()).unwrap(),
            paths,
        )
    }

    #[test]
    #[ignore = "requires signed V136 tournament data"]
    fn restricted_forks_do_not_depend_on_hidden_truth() {
        let mut pool = fixture();
        let own = pool
            .catalog
            .iter()
            .position(|d| d.deck_id == "budapest-04")
            .unwrap();
        let mut alternate = pool.catalog[own].clone();
        alternate.deck_id = "independent-test-template".into();
        for (name, delta) in [("orianna-exquisite", -1i8), ("reckless-innovator", 1)] {
            let slug = format!("riftbound:{name}");
            let row = alternate
                .spec
                .sections
                .get_mut("main")
                .unwrap()
                .iter_mut()
                .find(|e| e.card_id == slug)
                .unwrap();
            row.count = row.count.checked_add_signed(delta).unwrap();
            *alternate
                .main_counts
                .get_mut(&pool.pack.id_to_def[&slug])
                .unwrap() = u16::from(row.count);
        }
        let alt = pool.catalog.len();
        pool.catalog.push(alternate);
        for first in [0, 1] {
            let actor = SeatId::new(first).unwrap();
            let other = SeatId::new(1 - first).unwrap();
            let games = if first == 0 {
                [(own, own, 136), (own, alt, 136)]
            } else {
                [(own, own, 136), (alt, own, 136)]
            };
            pool.reset_with_first(&games, Some(first)).unwrap();
            finish_opening(&mut pool);
            assert_eq!(pool.root(0).unwrap().request.actor, actor);
            assert_eq!(pool.root(1).unwrap().request.actor, actor);
            assert_ne!(pool.catalog[own].main_counts, pool.catalog[alt].main_counts);
            let before = public(&pool, 0);
            assert_eq!(before, public(&pool, 1));

            // Make the second actual game use the alternate inventory and
            // unrelated hand, deck orders and gameplay RNG, prior to probing.
            let replaced = {
                let root = pool.root(1).unwrap();
                let plan = WorldPlan::new(
                    root.session,
                    root.request,
                    root.pack,
                    root.first,
                    root.history.for_viewer(actor),
                    root.own,
                    OpponentDeck::UnknownToViewer(Some(&pool.catalog[alt])),
                )
                .unwrap();
                let assignment = plan.sample(85_034).unwrap();
                State::Main(
                    Box::new(plan.submit(&assignment, 761).unwrap()),
                    root.request,
                )
            };
            let slot = pool.slots[1].as_mut().unwrap();
            slot.state = replaced;
            slot.seed = 716;
            for (seat, role) in [
                (other, SeatZone::Hand),
                (other, SeatZone::Deck),
                (actor, SeatZone::Deck),
                (other, SeatZone::RuneDeck),
                (actor, SeatZone::RuneDeck),
            ] {
                assert_ne!(faces(&pool, 0, seat, role), faces(&pool, 1, seat, role));
            }
            assert_eq!(before, public(&pool, 1));
            let labels = pool.restricted_windows(&[0, 1]).unwrap();
            assert_eq!(labels[0], labels[1]);

            let width = before.2.len();
            let (mut forks, offsets, hashes, errors) = pool
                .restricted_forks(&[0, 1], &[42, 42], &[width, width])
                .unwrap();
            assert_eq!(errors, [None, None]);
            assert_eq!(offsets, [0, 4 * width, 8 * width]);
            assert_eq!(hashes.len(), 8);
            assert_eq!(hashes[..4], hashes[4..]);
            assert_eq!(hashes[..4].iter().collect::<BTreeSet<_>>().len(), 4);
            for i in 0..forks.num_envs() {
                assert_eq!(public(&forks, i), before);
                let same_world = (i / width % 4) * width;
                for (seat, role) in [
                    (other, SeatZone::Hand),
                    (other, SeatZone::Deck),
                    (actor, SeatZone::Deck),
                ] {
                    assert_eq!(
                        faces(&forks, i, seat, role),
                        faces(&forks, same_world, seat, role)
                    );
                }
                assert_eq!(
                    forks.slot(i).unwrap().seed,
                    forks.slot(same_world).unwrap().seed
                );
            }
            let actions: Vec<_> = (0..forks.num_envs())
                .map(|id| (id, before.2[id % width].clone()))
                .collect();
            forks.step(&actions).unwrap();
            for i in 0..4 * width {
                assert_eq!(public(&forks, i), public(&forks, i + 4 * width));
            }
            assert_eq!(before, public(&pool, 0));
            assert_eq!(before, public(&pool, 1));

            // The closed path cannot even index the real opponent mapping.
            pool.slots[1].as_mut().unwrap().decks[usize::from(other.index())] = usize::MAX;
            let (_, _, again, errors) = pool.restricted_forks(&[1, 1], &[42, 43], &[1, 1]).unwrap();
            assert_eq!(errors, [None, None]);
            assert_eq!(again[..4], hashes[..4]);
            assert_ne!(again[..4], again[4..]);
        }
    }

    #[test]
    #[ignore = "requires signed V136 tournament data"]
    fn restricted_forks_fail_closed_and_keep_atomic_offsets() {
        let mut pool = fixture();
        pool.reset(&[(0, 1, 310), (1, 0, 311)]).unwrap();
        assert!(pool.restricted_forks(&[0], &[], &[1]).is_err());
        let (empty, offsets, hashes, errors) = pool.restricted_forks(&[0], &[42], &[2]).unwrap();
        assert!(errors[0].is_some());
        assert_eq!(offsets, [0, 0]);
        assert_eq!(empty.num_envs(), 1);
        assert!(empty.slot(0).is_err());
        assert!(hashes.is_empty());
        finish_opening(&mut pool);
        let (forks, offsets, hashes, errors) = pool
            .restricted_forks(&[1, 0, 9, 0], &[7; 4], &[2, 0, 1, 1])
            .unwrap();
        assert_eq!(
            errors.iter().map(Option::is_some).collect::<Vec<_>>(),
            [false, true, true, false]
        );
        assert_eq!(offsets, [0, 8, 8, 8, 12]);
        assert_eq!(hashes.len(), 8);
        assert_eq!(forks.num_envs(), 12);
        assert_eq!(public(&pool, 1), public(&forks, 0));
        assert_eq!(public(&pool, 0), public(&forks, 8));
        assert!(!forks.privileged_enabled());
        assert_eq!(forks.payment_version(), PaymentVersion::Auto);
        assert!(
            forks.skip_forced() && forks.fold_equivalent_runes() && forks.suppress_basic_runes()
        );
        for (visibility, privileged, summary) in [
            (OppDecklistVisibility::KnownToViewer, false, false),
            (OppDecklistVisibility::UnknownToViewer, true, false),
            (OppDecklistVisibility::UnknownToViewer, false, true),
        ] {
            pool.visibility = visibility;
            pool.enable_privileged = privileged;
            pool.use_deck_summary = summary;
            assert!(pool.restricted_forks(&[0], &[7], &[1]).is_err());
            assert!(pool.restricted_windows(&[0]).is_err());
        }
    }
}
