use super::{Decklist, PublicEvent, Symbol, encode_request};
use crate::{
    common::features::Verb,
    common::schema::CARD_ID_OFFSET,
    riftbound::{
        adapter::{
            capture_history_event, feat3::public_resource_summary, revise_history_event,
            to_session_input,
        },
        pack_store::LoadedPack,
    },
};
use std::collections::{BTreeMap, BTreeSet};
use tcg_core::observation::OpaqueHandle;
use tcg_core::{EntityRef, SeatId, random::RngSource};
use tcg_riftbound::{
    duel::{PriorityPrompt, RiftboundSession, SessionPhase, SessionProgress, SessionRequest},
    main_deck::{DeckAction, VisibleDeckEvent},
    setup::SeatZone,
};
/// All long-lived bridge bookkeeping uses handles from the viewer's observation
/// cache. A visibility interruption removes the entry from this map.
#[derive(Clone, Default)]
struct BoardAge {
    entered: Option<u32>,
    uses: u32,
}
#[derive(Clone, Default)]
struct Journal {
    events: Vec<PublicEvent>,
    turn: Option<u32>,
    steps: u32,
    complete_turn: bool,
    acted: [bool; 2],
    on_board: BTreeMap<OpaqueHandle, BoardAge>,
}
#[derive(Clone, Copy, Default)]
pub struct HistoryView<'a> {
    journal: Option<&'a Journal>,
    viewer: Option<SeatId>,
    pub(super) public_step: u32,
}
impl<'a> HistoryView<'a> {
    pub(super) fn events(self) -> &'a [PublicEvent] {
        self.journal.map_or(&[], |j| &j.events)
    }
    pub(super) fn clock(self, viewer: SeatId, turn: u32) -> Option<(u32, [bool; 2])> {
        let j = self.journal?;
        (self.viewer == Some(viewer) && j.turn == Some(turn) && j.complete_turn)
            .then_some((j.steps, j.acted))
    }
    pub(super) fn age(
        self,
        viewer: SeatId,
        handle: OpaqueHandle,
        turn: u32,
    ) -> Option<(Option<u32>, u32)> {
        self.clock(viewer, turn)?;
        let age = self.journal?.on_board.get(&handle)?;
        Some((age.entered.map(|t| turn.saturating_sub(t)), age.uses))
    }
}
#[derive(Default, Clone)]
pub struct PublicHistory {
    by_seat: [Journal; 2],
    public_step: u32,
    from_opening: bool,
}
impl PublicHistory {
    /// Start tracking the first native decision immediately after mulligans.
    /// Default construction can also attach mid-turn, where prior counts are unknown.
    pub fn from_opening() -> Self {
        Self {
            from_opening: true,
            ..Default::default()
        }
    }
    pub fn for_viewer(&self, viewer: SeatId) -> HistoryView<'_> {
        HistoryView {
            viewer: Some(viewer),
            public_step: self.public_step,
            journal: Some(&self.by_seat[usize::from(viewer.index())]),
        }
    }
    /// Determinization replaces the opposite observation cache. Rebuild its
    /// journal from the root seat's public transcript only. In particular,
    /// never inherit pass omissions that depended on the real hidden hand.
    pub(super) fn for_search<R: RngSource + Clone>(
        &self,
        fork: &RiftboundSession<'_, R>,
        actor: SeatId,
    ) -> Self {
        let other = SeatId::new(1 - actor.index()).unwrap();
        let root = &self.by_seat[usize::from(actor.index())];
        let duel = fork.duel();
        let view = fork.observe(other).expect("supported seat");
        let remap = |handle| {
            let obj = duel.visible_choice_entity(actor, handle)?;
            let zone = duel.world().locate(obj.entity)?.zone;
            view.cards_in(zone)?.iter().find_map(|c| {
                (duel.visible_choice_entity(other, c.handle) == Some(obj)).then_some(c.handle)
            })
        };
        let mut journal = root.clone();
        for e in &mut journal.events {
            e.viewer = other;
            if matches!(e.verb, None | Some(Verb::HideOrSet)) {
                e.public_face = None;
                e.source = None;
                e.target = None;
            } else {
                e.source = e.source.and_then(remap);
                e.target = e.target.and_then(remap);
            }
        }
        journal.on_board = journal
            .on_board
            .into_iter()
            .filter_map(|(handle, age)| Some((remap(handle)?, age)))
            .collect();
        let mut by_seat = [root.clone(), journal];
        if actor.index() != 0 {
            by_seat.swap(0, 1);
        }
        Self {
            by_seat,
            public_step: self.public_step,
            from_opening: self.from_opening,
        }
    }
    fn push(&mut self, mut e: PublicEvent) {
        e.step = self.public_step;
        let events = &mut self.by_seat[usize::from(e.viewer.index())].events;
        if events.len() == 20 {
            events.remove(0);
        }
        events.push(e)
    }
    /// Validate and apply one complete sequence, then drive automatic effects to the
    /// next request. Commit the session and its public journals together.
    pub fn step<R: RngSource + Clone>(
        &mut self,
        session: &mut RiftboundSession<'_, R>,
        r: SessionRequest,
        pack: &LoadedPack,
        first: Option<SeatId>,
        deck: Decklist<'_>,
        path: &[Symbol],
    ) -> Result<SessionProgress, String> {
        self.step_with_action(session, r, pack, first, deck, path)
            .map(|(progress, _)| progress)
    }

    /// Same as [`Self::step`], also returning the decoded native [`BridgeAction`] for trace recording.
    pub fn step_with_action<R: RngSource + Clone>(
        &mut self,
        session: &mut RiftboundSession<'_, R>,
        r: SessionRequest,
        pack: &LoadedPack,
        first: Option<SeatId>,
        deck: Decklist<'_>,
        path: &[Symbol],
    ) -> Result<(SessionProgress, crate::common::schema::BridgeAction), String> {
        let codec = encode_request(session, r, pack, first, deck, self.for_viewer(r.actor))?;
        let action = codec.decode(path).ok_or("invalid feat4 sequence")?;
        let Some(Symbol::Verb(verb)) = path.first().copied() else {
            return Err("missing feat4 verb".into());
        };
        let prior = &codec.world;
        let private = matches!(
            r.phase,
            SessionPhase::Effect
                | SessionPhase::Priority(
                    PriorityPrompt::Predict { .. }
                        | PriorityPrompt::DeckInspection { .. }
                        | PriorityPrompt::ShownPrediction { .. }
                        | PriorityPrompt::HandSelection { .. }
                )
        );
        let view = session.observe(r.actor).unwrap();
        let candidates = view.candidates().unwrap_or_default();
        let quiet = candidates.len() == 1
            && matches!(
                view.choice_schema(),
                Some(tcg_core::choice::ChoiceSchema::Option)
            );
        let simple_rune = matches!(action,crate::common::schema::BridgeAction::Option(i) if candidates[usize::from(i)].kind==0x100);
        let board = session.duel();
        let z = board.zones();
        let units: BTreeSet<_> = board
            .battlefield_control()
            .iter()
            .map(|f| f.site)
            .chain(
                [r.actor, SeatId::new(1 - r.actor.index()).unwrap()]
                    .map(|s| z.owned(s, SeatZone::Base).unwrap()),
            )
            .flat_map(|zone| view.cards_in(zone).into_iter().flatten())
            .filter(|c| pack.quick_meta(c.definition).is_unit)
            .filter_map(|c| {
                board
                    .visible_choice_entity(r.actor, c.handle)
                    .map(|e| e.entity)
            })
            .collect();
        let input = to_session_input(session, r, &action);
        let prior_deck_events = session.duel().deck_actions().len();
        let mut capture = capture_history_event(session, r.actor, &action);
        let mut next = session.clone();
        next.submit(r.actor, r.request, &input)
            .map_err(|e| e.to_string())?;
        let progress = next.advance().map_err(|e| e.to_string())?;
        let duel = next.duel();
        let zones = duel.zones();
        let other = SeatId::new(1 - r.actor.index()).unwrap();
        let draws:BTreeSet<_>=duel.deck_actions()[prior_deck_events..].iter().filter(|outcome|
            outcome.visible_to(SeatId::new(1-outcome.player.index()).unwrap()).any(|e|matches!(e,VisibleDeckEvent::Taken{action:DeckAction::Draw,count,..} if count>0))
        ).map(|outcome|outcome.player).collect();
        let visible = |viewer, source: Option<EntityRef>| {
            let source = source?;
            let z = duel.world().locate(source.entity)?.zone;
            let v = next.observe(viewer)?;
            v.cards_in(z)?.iter().find_map(|c| {
                let current = duel.visible_choice_entity(viewer, c.handle)?;
                duel.world()
                    .same_object(current, source)
                    .then_some(c.handle)
            })
        };
        let target = match action {
            crate::common::schema::BridgeAction::Option(i) => {
                candidates[usize::from(i)].target.or_else(|| {
                    (verb == Verb::SelectTarget)
                        .then_some(candidates[usize::from(i)].subject)
                        .flatten()
                })
            }
            _ => None,
        }
        .and_then(|h| session.duel().visible_choice_entity(r.actor, h));
        // This native selection is public, even when the only qualifying card
        // subsequently moves to a private deck and loses its old handle.
        let revealed_pick = matches!(
            r.phase,
            SessionPhase::Priority(PriorityPrompt::RevealedHand { .. })
        );
        let revealed_face = target.filter(|_| revealed_pick).and_then(|picked| {
            let hand = z.owned(other, SeatZone::Hand)?;
            let card = view
                .cards_in(hand)?
                .iter()
                .find(|c| board.visible_choice_entity(r.actor, c.handle) == Some(picked))?;
            session
                .observe(other)?
                .cards_in(hand)?
                .iter()
                .any(|c| board.visible_choice_entity(other, c.handle) == Some(picked))
                .then_some(card.definition.0)
        });
        if !private {
            self.public_step = self.public_step.saturating_add(1)
        }
        if let Some((base, source)) = &mut capture {
            revise_history_event(&next, pack, base, *source);
            for viewer in [r.actor, other] {
                let post = next.observe(viewer).expect("supported seat");
                let summary = |actor| {
                    let res = public_resource_summary(duel, pack, zones, &post, actor);
                    (
                        res.energy + res.total_ready_runes,
                        post.zone_total(zones.owned(actor, SeatZone::Hand).unwrap())
                            .unwrap_or(0),
                    )
                };
                let (open_resources, hand_size) = summary(r.actor);
                let mut event = PublicEvent {
                    viewer,
                    actor: r.actor,
                    turn: view.turn,
                    step: self.public_step,
                    phase: view.phase as u8,
                    response: prior.global.is_chain_window,
                    verb: Some(verb),
                    public_face: base
                        .public_card_def_idx
                        .checked_sub(CARD_ID_OFFSET)
                        .map(u32::from),
                    source: visible(viewer, *source),
                    target: visible(viewer, target),
                    cost: base.energy_cost + base.power_cost,
                    open_resources,
                    hand_size,
                    score_delta: i64::from(post.points[usize::from(r.actor.index())])
                        .saturating_sub(i64::from(prior.players[0].score))
                        as i32,
                    destroyed: 0,
                };
                // Other seats cannot tell whether a pass was forced by a private hand.
                let forced_for_viewer = quiet
                    && (viewer == r.actor
                        || !matches!(
                            r.phase,
                            SessionPhase::Priority(PriorityPrompt::Choice { .. })
                        ));
                if revealed_pick {
                    event.public_face = revealed_face;
                }
                if !private && (!forced_for_viewer || revealed_pick) && !simple_rune {
                    // Compare units that were on the table before the action and are now
                    // publicly visible in trash, excluding private hand discards.
                    event.destroyed = [r.actor, other]
                        .into_iter()
                        .flat_map(|s| {
                            post.cards_in(zones.owned(s, SeatZone::Trash).unwrap())
                                .into_iter()
                                .flatten()
                        })
                        .filter_map(|c| duel.visible_choice_entity(viewer, c.handle))
                        .filter(|e| units.contains(&e.entity))
                        .count() as u32;
                    self.push(event.clone());
                }
                for &who in &draws {
                    let (open_resources, hand_size) = summary(who);
                    self.push(PublicEvent {
                        actor: who,
                        verb: None,
                        public_face: None,
                        source: None,
                        target: None,
                        cost: 0,
                        open_resources,
                        hand_size,
                        score_delta: 0,
                        destroyed: 0,
                        ..event.clone()
                    });
                }
            }
        }
        let performed = matches!(
            verb,
            Verb::Play
                | Verb::PlayAlt1
                | Verb::PlayAlt2
                | Verb::HideOrSet
                | Verb::RevealOrFlip
                | Verb::Move
                | Verb::EquipOrAttach
                | Verb::Activate1
                | Verb::Activate2
                | Verb::Activate3
                | Verb::ResourceTap
                | Verb::ResourceRecycle
        );
        for viewer in [r.actor, other] {
            let journal = &mut self.by_seat[usize::from(viewer.index())];
            let before = session.observe(viewer).unwrap();
            let post = next.observe(viewer).unwrap();
            let fields = |s: &RiftboundSession<'_, R>| {
                s.duel()
                    .battlefield_control()
                    .iter()
                    .map(|f| f.site)
                    .chain(
                        [viewer, SeatId::new(1 - viewer.index()).unwrap()]
                            .into_iter()
                            .flat_map(|seat| {
                                [SeatZone::Base, SeatZone::Runes]
                                    .map(|role| s.duel().zones().owned(seat, role).unwrap())
                            }),
                    )
                    .collect::<Vec<_>>()
            };
            let previous: BTreeSet<_> = fields(session)
                .into_iter()
                .flat_map(|z| before.cards_in(z).into_iter().flatten().map(|c| c.handle))
                .collect();
            let source = capture
                .as_ref()
                .and_then(|(_, source)| visible(viewer, *source));
            let mut table = BTreeMap::new();
            for h in fields(&next)
                .into_iter()
                .flat_map(|z| post.cards_in(z).into_iter().flatten().map(|c| c.handle))
            {
                let mut age = journal.on_board.remove(&h).unwrap_or_else(|| BoardAge {
                    entered: if !previous.contains(&h) {
                        Some(post.turn)
                    } else if journal.turn.is_none() && self.from_opening {
                        Some(view.turn)
                    } else {
                        None
                    },
                    uses: 0,
                });
                if journal.turn != Some(post.turn) {
                    age.uses = 0
                }
                if !private && performed && source == Some(h) && post.turn == view.turn {
                    age.uses += 1
                }
                table.insert(h, age);
            }
            journal.on_board = table;
            if journal.turn != Some(post.turn) {
                journal.complete_turn =
                    journal.turn.is_some() || self.from_opening || post.turn != view.turn;
                journal.turn = Some(post.turn);
                journal.steps = 0;
                journal.acted = [false; 2]
            }
            if !private && post.turn == view.turn {
                journal.steps += 1;
                if performed {
                    journal.acted[usize::from(r.actor.index())] = true
                }
            }
        }
        *session = next;
        Ok((progress, action))
    }
}

#[test]
#[ignore = "requires signed V136 data"]
fn search_rebuilds_the_other_journal_from_visible_objects() {
    use super::{
        belief::{OpponentDeck, WorldPlan},
        env::EnvPool,
    };
    use crate::{common::features::OppDecklistVisibility, common::schema::BridgeAction};
    let (pack, decks) = crate::riftbound::tests::real_pack_and_decks().unwrap();
    let mut pool = EnvPool::new(&pack, &decks, 1, OppDecklistVisibility::KnownToViewer).unwrap();
    pool.reset(&[(0, 1, 3000)]).unwrap();
    for _ in 0..2 {
        let path = pool
            .decision(0)
            .unwrap()
            .encode(&BridgeAction::Set(vec![]))
            .unwrap();
        pool.step(&[(0, path)]).unwrap();
    }
    for seed in 1..=2 {
        pool.step(&[(
            0,
            vec![Symbol::Verb(Verb::EndTurn), Symbol::Verb(Verb::Stop)],
        )])
        .unwrap();
        let r = pool.root(0).unwrap();
        let actor = r.request.actor;
        let other = SeatId::new(1 - actor.index()).unwrap();
        let mut source = r.history.clone();
        source.by_seat[usize::from(other.index())] = Journal::default();
        let plan = WorldPlan::new(
            r.session,
            r.request,
            r.pack,
            r.first,
            source.for_viewer(actor),
            r.own,
            OpponentDeck::KnownToViewer(r.decks.unwrap()[usize::from(other.index())]),
        )
        .unwrap();
        let fork = plan.submit(&plan.sample(seed).unwrap(), seed).unwrap();
        let rebuilt = source.for_search(&fork, actor);
        let root = &source.by_seat[usize::from(actor.index())];
        let peer = &rebuilt.by_seat[usize::from(other.index())];
        assert!(!root.events.is_empty() && !root.on_board.is_empty());
        assert_eq!(peer.events.len(), root.events.len());
        assert!(peer.events.iter().all(|e| e.viewer == other));
        assert_eq!(peer.on_board.len(), root.on_board.len());
        for h in root.on_board.keys() {
            let obj = fork.duel().visible_choice_entity(actor, *h).unwrap();
            assert!(
                peer.on_board
                    .keys()
                    .any(|k| fork.duel().visible_choice_entity(other, *k) == Some(obj))
            );
        }
    }
}
