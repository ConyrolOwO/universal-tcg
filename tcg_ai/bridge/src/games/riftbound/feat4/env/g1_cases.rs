//! Restricted offline fixtures. All unit identities and interventions come
//! from the caller, never from the policy or the search code.
use super::*;
use crate::riftbound::feat4::belief::{OpponentDeck, WorldPlan};
use tcg_core::{EntityState, Location, random::RngSource};
use tcg_ir::vm::{Duration, Origin, VmHost, VmIntent, VmModifier};
use tcg_riftbound::setup::READY;

impl EnvPool {
    /// Restore the same observed root and the same random stream on both arms.
    /// Stage the entire update so an invalid sample leaves the pool untouched.
    pub fn diagnostic_worlds(&mut self, source: usize, seeds: &[u64]) -> Result<(), String> {
        if !self.enable_privileged
            || source != 0
            || seeds.is_empty()
            || seeds.len() >= self.slots.len()
            || seeds.iter().collect::<BTreeSet<_>>().len() != seeds.len()
        {
            return Err(
                "offline sampling requires privileged source 0, unique seeds and sufficient slots"
                    .into(),
            );
        }
        let r = self.root(source)?;
        let other = r.decks.ok_or("offline sampling requires public lists")?
            [1 - usize::from(r.request.actor.index())];
        let plan = WorldPlan::new(
            r.session,
            r.request,
            r.pack,
            r.first,
            r.history.for_viewer(r.request.actor),
            r.own,
            OpponentDeck::KnownToViewer(other),
        )?;
        let mut staged = Vec::new();
        for &seed in seeds {
            let mut rng = Rng::from_seed(seed);
            let mut draw = || rng.next_u64().map_err(|e| format!("{e:?}"));
            let sample_seed = draw()?;
            let world_seed = draw()?;
            let assignment = plan.sample(sample_seed)?;
            let s = plan.submit(&assignment, world_seed)?;
            let mut slot = self.slot(source)?.clone();
            slot.history = r.history.for_search(&s, r.request.actor);
            slot.state = State::Main(Box::new(s), r.request);
            Self::record_slot_trace(
                &mut slot,
                TraceEntry::Overlay {
                    actor: r.request.actor.index(),
                    assignment,
                    world_seed,
                },
            );
            staged.push(slot);
        }
        for (target, slot) in self.slots[1..].iter_mut().zip(staged) {
            *target = Some(slot);
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn test_replace_closed_opponent_world(
        &mut self,
        slot_id: usize,
        alt_deck_idx: usize,
        sample_seed: u64,
        world_seed: u64,
    ) -> Result<(), String> {
        let alt_deck = self
            .catalog
            .get(alt_deck_idx)
            .ok_or("alt_deck_idx out of bounds")?
            .clone();
        let (replaced_session, req, actor, history) = {
            let r = self.root(slot_id)?;
            let plan = WorldPlan::new(
                r.session,
                r.request,
                r.pack,
                r.first,
                r.history.for_viewer(r.request.actor),
                r.own,
                OpponentDeck::UnknownToViewer(Some(&alt_deck)),
            )?;
            let assignment = plan.sample(sample_seed)?;
            let fork = plan.submit(&assignment, world_seed)?;
            let hist = r.history.for_search(&fork, r.request.actor);
            (fork, r.request, r.request.actor, hist)
        };
        let slot = self.slots[slot_id].as_mut().ok_or("empty slot")?;
        slot.decks[1 - usize::from(actor.index())] = alt_deck_idx;
        slot.history = history;
        slot.state = State::Main(Box::new(replaced_session), req);
        slot.seed = world_seed;
        Ok(())
    }

    /// Synthetic board interventions for a held-out diagnostic, not a replay
    /// of a naturally dealt game. Extra units are generated, never registered.
    pub fn diagnostic_combat(
        &mut self,
        deck: usize,
        seed: u64,
        site: usize,
        attacker: &str,
        defenders: &[String],
        bonus: i16,
    ) -> Result<Vec<u8>, String> {
        if !self.enable_privileged
            || self.visibility != OppDecklistVisibility::UnknownToViewer
            || defenders.is_empty()
            || defenders.len() > 3
            || !(-12..=12).contains(&bonus)
        {
            return Err(
                "combat fixtures require a closed privileged pool and 1-3 defenders".into(),
            );
        }
        let pack = self.pack;
        let spec = &self.catalog.get(deck).ok_or("invalid fixture deck")?.spec;
        let a = SeatId::new(0).unwrap();
        let b = SeatId::new(1).unwrap();
        let mut opening = PreparedOpening::new(&pack.view, [spec, spec])
            .map_err(|e| e.to_string())?
            .start(Some(a), Rng::from_seed(seed))
            .map_err(|e| e.to_string())?;
        for _ in 0..2 {
            let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
                return Err("expected mulligan".into());
            };
            opening
                .submit_mulligan(actor, request_id, &[])
                .map_err(|e| e.to_string())?;
        }
        opening
            .finish_empty_beginning()
            .map_err(|e| e.to_string())?;
        let mut entry = opening.into_first_main().ok_or("missing first main")?;
        let z = *entry
            .zones
            .fields
            .get(site)
            .ok_or("fixture battlefield index out of bounds")?;
        let home = entry.zones.owned(a, SeatZone::Base).ok_or("missing base")?;
        let mut might = vec![];
        let mut add = |id: &str, owner: SeatId, zone: ZoneId| {
            let definition = *pack.id_to_def.get(id).ok_or("unknown fixture card")?;
            let meta = pack.quick_meta(definition);
            if !meta.is_unit {
                return Err("fixture card must be a unit".to_string());
            }
            might.push(meta.might);
            let slot = entry.world.members(zone).ok_or("invalid zone")?.len() as u16;
            let entity = entry
                .world
                .add_entity(
                    EntityState {
                        definition,
                        owner,
                        controller: owner,
                        orientation: READY,
                        ..Default::default()
                    },
                    Location { zone, slot },
                )
                .map_err(|e| format!("{e:?}"))?;
            entry
                .world
                .bind_entity(entity)
                .ok_or_else(|| "unbound fixture unit".to_string())
        };
        let unit = add(attacker, a, home)?;
        for id in defenders {
            add(id, b, z)?;
        }
        let mut duel = Duel::from_prepared(&pack.view, entry, self.rules.clone())
            .map_err(|e| e.to_string())?;
        if self.use_deck_summary {
            duel.track_main_copies([&self.catalog[deck].main_counts; 2])?;
        }
        if bonus != 0 {
            let body = pack.view.body;
            let layer = body
                .schema
                .symbols
                .iter()
                .find(|s| {
                    body.strings[s.kind.to_native() as usize].as_str() == "layer"
                        && body.strings[s.name.to_native() as usize].as_str() == "add_might"
                })
                .ok_or("missing additive layer")?
                .id
                .to_native();
            VmHost::emit(
                &mut duel,
                Origin {
                    actor: a,
                    source: unit,
                    chain_item: None,
                },
                VmIntent::AddModifier {
                    target: unit,
                    layer,
                    modifier: VmModifier::AddStat {
                        stat: pack.might_stat.ok_or("missing might stat")?,
                        amount: bonus.into(),
                    },
                    duration: Duration::UntilEndOfTurn,
                },
            )
            .map_err(|e| format!("{e:?}"))?;
        }
        let mut s = Box::new(Session::new(duel));
        let SessionProgress::Choice(r) = s.advance().map_err(|e| e.to_string())? else {
            return Err("fixture ended before root".into());
        };
        self.slots[0] = Some(Slot {
            use_deck_summary: self.use_deck_summary,
            suppress_basic_runes: self.suppress_basic_runes,
            state: State::Main(s, r),
            history: PublicHistory::from_opening(),
            first: a,
            fixed_first: Some(a),
            decks: [deck; 2],
            custom_decks: None,
            opening_seed: seed,
            seed,
            personas: [0; 2],
            trace: None,
        });
        Ok(might)
    }
}
