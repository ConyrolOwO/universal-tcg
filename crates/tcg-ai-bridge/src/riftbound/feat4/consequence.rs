//! Privileged, read-only counterfactuals. The event and quiet-window checks
//! also serve the public simulator, exclusively on its sanitized branches.
use super::*;
use crate::riftbound::{
    adapter::to_session_input,
    feat4::{HistoryView, world::encode_indexed_ballot},
};
use serde::Serialize;
use tcg_core::{EntityRef, SnapshotIdentity};
use tcg_riftbound::{
    combat::CombatUnit,
    duel::{DuelObservation, PriorityPrompt, SessionPhase, checkpoint::observation_bytes},
    priority::Window,
};

#[derive(Default, Serialize)]
pub(crate) struct Events {
    rng: bool,
    deck_action: bool,
    deck_changed: bool,
    information: bool,
    prediction: bool,
    known_positions: bool,
}

fn seats() -> [SeatId; 2] {
    [0, 1].map(|i| SeatId::new(i).unwrap())
}

/// Hold the projections once. A public rollout can compare every continuation
/// with the sanitized root until its first unknown event.
pub(super) struct EventFrame<'a> {
    pub session: &'a Session,
    views: [DuelObservation<'a>; 2],
}

impl<'a> EventFrame<'a> {
    pub(super) fn new(session: &'a Session) -> Result<Self, String> {
        let [left, right] = seats().map(|s| session.observe(s).ok_or("missing observation"));
        Ok(Self {
            session,
            views: [left?, right?],
        })
    }

    pub(super) fn view(&self, seat: SeatId) -> &DuelObservation<'a> {
        &self.views[usize::from(seat.index())]
    }
}

impl Events {
    fn observed(&self) -> bool {
        self.rng
            || self.deck_action
            || self.deck_changed
            || self.information
            || self.prediction
            || self.known_positions
    }

    pub(super) fn between(before: &EventFrame<'_>, after: &EventFrame<'_>) -> Self {
        let a = before.session.duel();
        let b = after.session.duel();
        let mut events = Self {
            rng: a.rng() != b.rng(),
            deck_action: a.deck_actions().len() != b.deck_actions().len(),
            ..Default::default()
        };
        let decks = seats().map(|s| a.zones().owned(s, SeatZone::Deck).unwrap());
        for s in seats() {
            let x = before.view(s);
            let y = after.view(s);
            events.information |= x.information_events().ne(y.information_events());
            events.prediction |= x.predict_events().ne(y.predict_events());
            // known_deck_positions resolves every projected handle by linear
            // scan. With no visible deck faces it is provably empty.
            let visible = |v: &DuelObservation<'_>| {
                decks
                    .iter()
                    .any(|&z| v.cards_in(z).is_some_and(|cards| !cards.is_empty()))
            };
            if visible(x) || visible(y) {
                events.known_positions |= x.known_deck_positions() != y.known_deck_positions();
            }
            let deck = decks[usize::from(s.index())];
            events.deck_changed |= a.world().members(deck) != b.world().members(deck);
        }
        events
    }

    pub(super) fn rng_changed(&self) -> bool {
        self.rng
    }

    pub(super) fn information_changed(&self) -> bool {
        self.information
    }

    pub(super) fn check_deck(&self) -> bool {
        self.deck_action || self.deck_changed || self.prediction || self.known_positions
    }
}

#[derive(Serialize)]
struct Unit {
    id: u16,
    incarnation: u32,
    controller: u8,
    might: u32,
    contributes: bool,
}

#[derive(Serialize)]
struct Battle {
    zone: u8,
    might: [u32; 2],
    roster: Vec<Unit>,
}

impl Battle {
    fn at(zone: ZoneId, roster: &[CombatUnit], actor: SeatId) -> Option<Self> {
        let mut present = [false; 2];
        let mut might = [0; 2];
        for unit in roster {
            let i = usize::from(unit.controller != actor);
            present[i] = true;
            if unit.contributes {
                might[i] += unit.might;
            }
        }
        // Combat::new_with_lethal zeros both sides when one side disappeared.
        // In that case there was no two-sided clash to label.
        present.iter().all(|x| *x).then(|| Self {
            zone: zone.0,
            might,
            roster: roster
                .iter()
                .map(|unit| Unit {
                    id: unit.unit.entity.0,
                    incarnation: unit.unit.incarnation.0,
                    controller: unit.controller.index(),
                    might: unit.might,
                    contributes: unit.contributes,
                })
                .collect(),
        })
    }
}

#[derive(Serialize)]
struct Tracked {
    id: u16,
    incarnation: u32,
    definition: u32,
    end_incarnation: Option<u32>,
    end_definition: Option<u32>,
    zone: Option<u8>,
    in_play: bool,
}

fn tracked(pack: &LoadedPack, initial: &Session, end: &Session, root: EntityRef) -> Tracked {
    let duel = end.duel();
    let w = duel.world();
    // EntityId alone is not enough: a retired slot may already be recycled.
    let current = w
        .bind_entity(root.entity)
        .filter(|&e| w.same_object(e, root));
    let zone = current.and_then(|e| w.locate(e.entity)).map(|l| l.zone);
    let definition = current
        .and_then(|e| w.resolve_entity(e))
        .map(|s| s.definition);
    let in_play = definition.is_some_and(|d| pack.quick_meta(d).is_unit)
        && zone.is_some_and(|z| {
            duel.battlefield_control().iter().any(|f| f.site == z)
                || seats()
                    .iter()
                    .any(|&s| duel.zones().owned(s, SeatZone::Base) == Some(z))
        });
    Tracked {
        id: root.entity.0,
        incarnation: root.incarnation.0,
        definition: initial
            .duel()
            .world()
            .resolve_entity(root)
            .unwrap()
            .definition
            .0,
        end_incarnation: current.map(|e| e.incarnation.0),
        end_definition: definition.map(|d| d.0),
        zone: zone.map(|z| z.0),
        in_play,
    }
}

#[derive(Serialize)]
struct Labels<T, U> {
    score: T,
    alive: [U; 2],
    control: U,
    combat: U,
}

#[derive(Serialize)]
pub(crate) struct Outcome {
    reason: &'static str,
    steps: usize,
    actor: u8,
    winner: Option<u8>,
    scores: [u32; 2],
    before: [u32; 2],
    before_last: [u32; 2],
    events: Events,
    tracked: [Option<Tracked>; 2],
    battlefield: Option<u8>,
    battle: Option<Battle>,
    pending_triggers: usize,
    chain: usize,
    showdown: Option<u8>,
    request: Option<u32>,
    mask: Labels<bool, bool>,
    labels: Labels<[i64; 2], u8>,
    snapshot: Option<Snapshot>,
    pre_terminal: Option<Snapshot>,
}

/// Same three canonical payloads as the checkpoint boundary proof, plus the
/// exact RNG words. These contain private state and never belong to a batch.
#[derive(Serialize)]
struct Snapshot {
    scores: [u32; 2],
    world: Vec<u8>,
    seats: [Vec<u8>; 2],
    rng: [u8; 32],
}

fn scores(s: &Session) -> [u32; 2] {
    seats().map(|seat| s.duel().turn().scores().points(seat).unwrap())
}

fn snapshot(session: &Session, pack: &LoadedPack) -> Result<Snapshot, String> {
    let header = &pack.view.header;
    let identity = SnapshotIdentity {
        pack_sha256: header.content_sha256,
        ir_abi_version: header.ir_abi_version,
        dialect_abi_version: header.dialect_abi_version,
    };
    let [left, right] = seats().map(|s| observation_bytes(session, s).map_err(|e| e.to_string()));
    Ok(Snapshot {
        scores: scores(session),
        world: session
            .duel()
            .world()
            .snapshot(identity)
            .map_err(|e| e.to_string())?,
        seats: [left?, right?],
        rng: session.duel().rng().to_le_bytes(),
    })
}

pub(super) fn quiet(session: &Session, req: SessionRequest) -> bool {
    let duel = session.duel();
    let p = duel.turn().priority();
    matches!(
        req.phase,
        SessionPhase::Priority(PriorityPrompt::Choice { .. })
    ) && matches!(p.window(), Window::Main(_))
        && p.chain().is_empty()
        && p.showdown().is_none()
        && duel.pending_triggers().is_empty()
}

impl EnvPool {
    /// The only freely chosen action is the complete, scoped root request.
    /// Later choices use the exact grammar, never the teacher or a guessed target.
    pub(crate) fn collect_consequence(
        &self,
        id: usize,
        path: &[Symbol],
        entities: [Option<usize>; 2],
        battlefield: Option<usize>,
        max_steps: usize,
        keep_snapshot: bool,
    ) -> Result<Outcome, String> {
        if !self.enable_privileged {
            return Err("collect_consequence requires enable_privileged=True".into());
        }
        let root = self.root(id)?;
        let initial = root.session;
        let actor = root.request.actor;
        let view = initial.observe(actor).ok_or("missing root observation")?;
        let mut refs = [None; 2];
        let mut site = None;
        let deck = |seat: SeatId| {
            root.decks.map_or(Decklist::UnknownToViewer, |decks| {
                Decklist::KnownToViewer(decks[usize::from(1 - seat.index())])
            })
        };
        let codec = encode_indexed_ballot(
            initial,
            root.request,
            self.pack,
            root.first,
            deck(actor),
            root.history.for_viewer(actor),
            (
                view.choice_schema().ok_or("missing root choice schema")?,
                view.candidates().ok_or("missing root candidates")?,
            ),
            |index| {
                let duel = initial.duel();
                for (i, token) in entities.iter().enumerate() {
                    let Some(n) = token else { continue };
                    refs[i] = index
                        .cards
                        .iter()
                        .find(|(_, k)| *k == n)
                        .and_then(|(&h, _)| duel.visible_choice_entity(actor, h))
                        .filter(|&e| {
                            duel.world().resolve_entity(e).is_some_and(|s| {
                                self.pack.quick_meta(s.definition).is_unit
                                    && (s.controller == actor) == (i == 0)
                            })
                        });
                }
                site = duel.battlefield_control().iter().find_map(|f| {
                    battlefield
                        .filter(|n| index.zones.get(&f.site) == Some(n))
                        .map(|_| f.site)
                });
            },
        )?;
        if entities.map(|t| t.is_some()) != refs.map(|e| e.is_some()) {
            return Err("entities must be visible unit tokens in root actor/opponent order".into());
        }
        if battlefield.is_some() && site.is_none() {
            return Err("battlefield must be a visible battlefield token".into());
        }
        let codec = codec.for_policy(
            self.pack,
            root.fold_equivalent_runes,
            root.suppress_basic_runes,
        )?;
        let mut action = codec.decode(path).ok_or("invalid scoped feat4 action")?;
        let mut session = initial.clone();
        let mut req = root.request;
        let mut events = Events::default();
        let mut steps = 0;
        let mut battle = None;
        let mut frozen_battle = false;
        let before = scores(initial);
        let mut before_last = before;
        let mut pre_terminal = None;
        let mut winner = None;
        let reason = loop {
            if steps >= max_steps {
                break "step_limit";
            }
            let input = to_session_input(&session, req, &action);
            let mut next = session.clone();
            next.submit(req.actor, req.request, &input)
                .map_err(|e| e.to_string())?;
            let progress = next
                .advance_observing_combat(|zone, roster| {
                    if battle.is_none() && site.is_none_or(|z| z == zone) {
                        battle = Battle::at(zone, roster, actor);
                    }
                })
                .map_err(|e| e.to_string())?;
            // Check event journals before branching on Finished. A winning
            // transition may also consume randomness or reveal a hidden card.
            events = Events::between(&EventFrame::new(&session)?, &EventFrame::new(&next)?);
            // Once an actual damage-assignment roster was frozen on a clean
            // transition, subsequent unresolved choices cannot change its sum.
            // Events on that same transition conservatively invalidate it.
            frozen_battle |= battle.is_some() && !events.observed();
            before_last = scores(&session);
            steps += 1;
            if let SessionProgress::Finished { winner: seat } = progress {
                winner = Some(seat.index());
                if keep_snapshot {
                    pre_terminal = Some(snapshot(&session, self.pack)?);
                }
                session = next;
                break "terminal";
            }
            session = next;
            let SessionProgress::Choice(r) = progress else {
                unreachable!()
            };
            req = r;
            if events.observed() {
                break "random_reveal";
            }
            if quiet(&session, req) {
                break "quiet";
            }
            if steps >= max_steps {
                break "step_limit";
            }
            // The journal changes only model input. Rebuild from each current
            // seat's legal ballot and submit locally, without caching pointers.
            let follow = encode_request(
                &session,
                req,
                self.pack,
                root.first,
                deck(req.actor),
                HistoryView::default(),
            )?
            .for_policy(
                self.pack,
                root.fold_equivalent_runes,
                root.suppress_basic_runes,
            )?;
            if let Some(pass) = follow.decode(&[Symbol::Verb(Verb::Pass), Symbol::Verb(Verb::Stop)])
            {
                action = pass;
            } else {
                let (paths, exact) = follow.legal_sequences(2);
                if !exact || paths.len() != 1 {
                    break "choice";
                }
                action = follow.decode(&paths[0]).ok_or("invalid forced sequence")?;
            }
        };
        let valid = matches!(reason, "quiet" | "terminal") && !events.observed();
        let tracked = refs.map(|e| e.map(|v| tracked(self.pack, initial, &session, v)));
        let end = session.duel();
        let target = site.and_then(|z| end.battlefield_control().iter().find(|f| f.site == z));
        let end_score = scores(&session);
        let delta = |i: usize| i64::from(end_score[i]) - i64::from(before[i]);
        let i = usize::from(actor.index());
        let mask = Labels {
            score: valid,
            alive: refs.map(|e| valid && e.is_some()),
            control: valid && target.is_some(),
            combat: valid || frozen_battle,
        };
        let labels = Labels {
            score: if valid {
                [delta(i), delta(1 - i)]
            } else {
                [0, 0]
            },
            alive: std::array::from_fn(|k| {
                u8::from(valid && tracked[k].as_ref().is_some_and(|e| e.in_play))
            }),
            control: target
                .filter(|_| valid)
                .and_then(|f| f.controller)
                .map_or(0, |s| if s == actor { 1 } else { 2 }),
            combat: battle.as_ref().filter(|_| mask.combat).map_or(0, |b| {
                match b.might[0].cmp(&b.might[1]) {
                    std::cmp::Ordering::Less => 1,
                    std::cmp::Ordering::Equal => 2,
                    std::cmp::Ordering::Greater => 3,
                }
            }),
        };
        Ok(Outcome {
            reason,
            actor: actor.index(),
            winner,
            steps,
            scores: end_score,
            before,
            before_last,
            events,
            tracked,
            battlefield: site.map(|z| z.0),
            battle,
            chain: end.turn().priority().chain().len(),
            showdown: end.turn().priority().showdown().map(|s| s.battlefield.0),
            pending_triggers: end.pending_triggers().len(),
            request: winner.is_none().then_some(req.request.get()),
            labels,
            mask,
            snapshot: keep_snapshot
                .then(|| snapshot(&session, self.pack))
                .transpose()?,
            pre_terminal,
        })
    }
}
