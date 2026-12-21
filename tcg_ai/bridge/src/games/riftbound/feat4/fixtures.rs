use super::*;
use crate::{
    common::features::*,
    common::schema::BridgeAction,
    riftbound::pack_store::{LoadedPack, load_pack_and_decks},
};
use tcg_core::{EntityRef, EntityState, Location, SeatId, ZoneId, random::Xoshiro256PlusPlus};
use tcg_ir::vm::{Origin, VmHost, VmIntent};
use tcg_riftbound::{
    duel::{Duel, PriorityPrompt, RiftboundSession, SessionPhase, SessionProgress, SessionRequest},
    setup::{DuelEntry, OpeningProgress, PreparedOpening, READY, SeatZone},
    spells::SpellChoice,
    turn::EXHAUSTED,
};
type Session = RiftboundSession<'static, Xoshiro256PlusPlus>;
const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();

struct Setup {
    pack: &'static LoadedPack,
    entry: DuelEntry<Xoshiro256PlusPlus>,
}
impl Setup {
    fn new() -> Self {
        let (p, d) =
            crate::riftbound::tests::real_pack_and_decks().expect("signed V136 pack required");
        let (pack, decks) = load_pack_and_decks(&p, &d).unwrap();
        let deck = &decks
            .iter()
            .find(|d| d.deck_id == "budapest-ornn")
            .unwrap()
            .spec;
        let mut opening = PreparedOpening::new(&pack.view, [deck, deck])
            .unwrap()
            .start(Some(A), Xoshiro256PlusPlus::from_seed(83))
            .unwrap();
        for _ in 0..2 {
            let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
                panic!()
            };
            opening.submit_mulligan(actor, request_id, &[]).unwrap()
        }
        opening.finish_empty_beginning().unwrap();
        let entry = opening.into_first_main().unwrap();
        Self { pack, entry }
    }
    fn add(&mut self, card: &str, owner: SeatId, z: ZoneId) -> EntityRef {
        let def = self.pack.id_to_def[&format!("riftbound:{card}")];
        let slot = self.entry.world.members(z).unwrap().len() as u16;
        let id = self
            .entry
            .world
            .add_entity(
                EntityState {
                    definition: def,
                    owner,
                    controller: owner,
                    orientation: READY,
                    ..Default::default()
                },
                Location { zone: z, slot },
            )
            .unwrap();
        self.entry.world.bind_entity(id).unwrap()
    }
    fn owned(&mut self, card: &str, s: SeatId, role: SeatZone) -> EntityRef {
        self.add(card, s, self.entry.zones.owned(s, role).unwrap())
    }
    fn duel(self) -> Duel<'static, Xoshiro256PlusPlus> {
        Duel::from_prepared(&self.pack.view, self.entry, self.pack.default_rules.clone()).unwrap()
    }
}
fn fund(
    d: &mut Duel<'_, Xoshiro256PlusPlus>,
    pack: &LoadedPack,
    source: EntityRef,
    actor: SeatId,
    energy: i32,
) {
    for (resource, count) in [(pack.energy_resource, energy)]
        .into_iter()
        .chain(pack.power_resources.map(|id| (id, 6)))
    {
        VmHost::emit(
            d,
            Origin {
                actor,
                source,
                chain_item: None,
            },
            VmIntent::AddResource {
                player: actor,
                resource,
                count,
            },
        )
        .unwrap();
    }
}
fn next(s: &mut Session) -> SessionRequest {
    let SessionProgress::Choice(r) = s.advance().unwrap() else {
        panic!("expected request")
    };
    r
}
fn pick(s: &Session, r: SessionRequest, kind: u16, object: Option<EntityRef>) -> u16 {
    let v = s.observe(r.actor).unwrap();
    v.candidates()
        .unwrap()
        .iter()
        .position(|c| {
            c.kind == kind
                && object.is_none_or(|o| {
                    c.subject
                        .and_then(|h| s.duel().visible_choice_entity(r.actor, h))
                        .is_some_and(|x| o.entity == x.entity)
                })
        })
        .unwrap_or_else(|| panic!("{r:?} kind {kind:x} {object:?} among {:?}", v.candidates()))
        as u16
}
fn choose(
    s: &mut Session,
    r: SessionRequest,
    pack: &LoadedPack,
    kind: u16,
    object: Option<EntityRef>,
) -> Vec<Symbol> {
    let n = pick(s, r, kind, object);
    let codec = encode_request(
        s,
        r,
        pack,
        Some(A),
        Decklist::UnknownToViewer,
        HistoryView::default(),
    )
    .unwrap();
    let path = codec.encode(&BridgeAction::Option(n)).unwrap();
    for i in 0..path.len() {
        assert!(codec.mask(&path[..i]).contains(&path[i]))
    }
    *s = codec.replay(&path).unwrap();
    path
}
#[test]
#[ignore = "requires signed V136 card data"]
fn counter_energy_equal_sources() {
    let mut setup = Setup::new();
    let pack = setup.pack;
    let target = setup.owned("watchful-sentry", A, SeatZone::Base);
    let own = setup.owned("discipline", A, SeatZone::Hand);
    let opp = setup.owned("discipline", B, SeatZone::Hand);
    let bargain = setup.owned("hard-bargain", A, SeatZone::Hand);
    let sources = [0, 1].map(|_| setup.owned("energy-conduit", B, SeatZone::Base));
    let mut d = setup.duel();
    fund(&mut d, pack, own, A, 12);
    let cost = pack
        .quick_meta(pack.id_to_def["riftbound:discipline"])
        .energy;
    fund(&mut d, pack, opp, B, i32::from(cost) + 1);
    let cast = |d: &mut Duel<'_, _>, actor, source| {
        d.cast(SpellChoice {
            actor,
            source,
            targets: &[vec![target]],
            chain_target: None,
        })
        .unwrap()
    };
    cast(&mut d, A, own);
    d.pass(A).unwrap();
    cast(&mut d, B, opp);
    d.pass(B).unwrap();
    let mut s = Session::new(d);
    let r = next(&mut s);
    choose(&mut s, r, pack, 0x206, Some(bargain));
    let r = next(&mut s);
    choose(&mut s, r, pack, 0x222, None);
    let r = next(&mut s);
    choose(&mut s, r, pack, 0x296, Some(opp));
    let r = next(&mut s);
    choose(&mut s, r, pack, 0x204, None);
    let r = next(&mut s);
    choose(&mut s, r, pack, 0x204, None);
    let r = next(&mut s);
    assert!(matches!(
        r.phase,
        SessionPhase::Priority(PriorityPrompt::CounterEnergy { .. })
    ));
    let mut paths = vec![];
    for source in sources {
        let mut fork = s.clone();
        let path = choose(&mut fork, r, pack, 0x299, Some(source));
        assert!(matches!(
            path[..],
            [
                Symbol::Verb(Verb::ResourceTap),
                Symbol::Pointer(_),
                Symbol::Verb(Verb::Stop)
            ]
        ));
        for other in sources {
            assert_eq!(
                fork.duel()
                    .world()
                    .resolve_entity(other)
                    .unwrap()
                    .orientation,
                if other == source { EXHAUSTED } else { READY }
            )
        }
        paths.push(path)
    }
    assert_ne!(paths[0], paths[1]);
}
#[test]
#[ignore = "requires signed V136 card data"]
fn switcheroo_reversed_set() {
    let mut setup = Setup::new();
    let pack = setup.pack;
    let field = setup.entry.zones.fields[0];
    let source = setup.owned("switcheroo", A, SeatZone::Hand);
    let mut names = ["veteran-poro", "pouty-poro"];
    names.sort_by_key(|s| std::cmp::Reverse(pack.id_to_def[&format!("riftbound:{s}")]));
    for name in names {
        setup.add(name, B, field);
    }
    let mut d = setup.duel();
    fund(&mut d, pack, source, A, 20);
    let mut s = Session::new(d);
    let r = next(&mut s);
    choose(&mut s, r, pack, 0x206, Some(source));
    let r = next(&mut s);
    assert!(matches!(
        r.phase,
        SessionPhase::Priority(PriorityPrompt::SpellTarget { .. })
    ));
    let codec = encode_request(
        &s,
        r,
        pack,
        Some(A),
        Decklist::UnknownToViewer,
        HistoryView::default(),
    )
    .unwrap();
    let path = codec.encode(&BridgeAction::Set(vec![0, 1])).unwrap();
    assert_eq!(codec.decode(&path), Some(BridgeAction::Set(vec![0, 1])));
    let view = s.observe(A).unwrap();
    let indices: Vec<_> = view
        .candidates()
        .unwrap()
        .iter()
        .map(|c| {
            s.duel()
                .visible_choice_entity(A, c.subject.unwrap())
                .unwrap()
        })
        .collect();
    let face = |obj| s.duel().world().resolve_entity(obj).unwrap().definition.0;
    let Symbol::Pointer(a) = path[1] else {
        panic!()
    };
    assert_eq!(
        codec.world.tokens[a.index].header.definition,
        Some(face(indices[1]))
    );
    assert_eq!(codec.mask(&path[..1]), vec![path[1]]);
    assert_eq!(codec.mask(&path[..2]), vec![path[2]]);
    assert_eq!(codec.mask(&path[..3]), vec![Symbol::Verb(Verb::Stop)]);
    codec.replay(&path).unwrap();
}
#[test]
#[ignore = "requires signed V136 card data"]
fn falling_star_twice() {
    let mut setup = Setup::new();
    let pack = setup.pack;
    let source = setup.owned("falling-star", A, SeatZone::Hand);
    let target = setup.add("navori-scout", B, setup.entry.zones.fields[0]);
    let mut d = setup.duel();
    fund(&mut d, pack, source, A, 16);
    let mut s = Session::new(d);
    let r = next(&mut s);
    choose(&mut s, r, pack, 0x206, Some(source));
    let r = next(&mut s);
    let first = choose(&mut s, r, pack, 0x220, Some(target));
    let r2 = next(&mut s);
    assert_ne!(r.request, r2.request);
    let second = choose(&mut s, r2, pack, 0x220, Some(target));
    assert_ne!(first, second);
    let r = next(&mut s);
    let codec = encode_request(
        &s,
        r,
        pack,
        Some(A),
        Decklist::UnknownToViewer,
        HistoryView::default(),
    )
    .unwrap();
    let links = &codec.world.ordered_targets;
    assert_eq!(links.len(), 2);
    assert_eq!(links[0].target_idx, links[1].target_idx);
    assert_eq!((links[0].ordinal, links[1].ordinal), (0, 1));
}

#[test]
#[ignore = "requires signed V136 card data"]
fn successive_optional_trigger_order() {
    use tcg_core::{
        SeatMask,
        events::{Event, EventKind, IntentKind, TimingFlag},
        play::PaymentReceipt,
    };
    use tcg_ir::play_spec::completed_play::{CompletedPlay, CompletedPlayKind};
    use tcg_riftbound::triggers::{Committed, Completed, TriggerSubject};
    let mut setup = Setup::new();
    let pack = setup.pack;
    let base = setup.entry.zones.owned(A, SeatZone::Base).unwrap();
    let captain = setup.add("buhru-captain", A, base);
    let mut d = setup.duel();
    let archive = d.pack();
    let kind = archive
        .schema
        .symbols
        .iter()
        .find(|s| {
            archive.strings[s.kind.to_native() as usize].as_str() == "event"
                && archive.strings[s.name.to_native() as usize].as_str() == "play_card"
        })
        .unwrap()
        .id
        .to_native() as u16;
    {
        let object = captain;
        let play = CompletedPlay {
            actor: A,
            object,
            definition: pack.id_to_def["riftbound:buhru-captain"],
            kind: CompletedPlayKind::Card {
                ordinal: 1.try_into().unwrap(),
                payment: &PaymentReceipt::default(),
            },
        };
        let event = Event {
            kind: EventKind(kind),
            intent_kind: IntentKind(kind),
            actor: Some(A),
            cause: None,
            audience: SeatMask::from_bits(3),
            timing: TimingFlag::Last,
            payload: Committed {
                subject: Some(TriggerSubject {
                    object,
                    controller: A,
                }),
                to: Some(base),
                completed: Some(Completed {
                    play,
                    placement: None,
                    facts: Default::default(),
                    route_card_type: None,
                }),
                ..Default::default()
            },
            lki: vec![],
        };
        for _ in 0..3 {
            assert_eq!(d.capture_event(&event, |_, _| 0).unwrap(), 1);
        }
    }
    let mut s = Session::new(d);
    let mut ids = vec![];
    for n in 0..3 {
        let mut r = next(&mut s);
        if n < 2 {
            assert_eq!(r.phase, SessionPhase::TriggerOrder);
            ids.push(r.request);
            choose(&mut s, r, pack, 0x341, Some(captain));
            r = next(&mut s);
        }
        ids.push(r.request);
        match r.phase {
            SessionPhase::TriggerOptional => {
                choose(&mut s, r, pack, 0x343, Some(captain));
            }
            SessionPhase::Priority(PriorityPrompt::TriggerTarget(_)) if n == 2 => {
                choose(&mut s, r, pack, 0x271, None);
            }
            _ => panic!("unexpected optional declaration {r:?}"),
        }
    }
    assert!(ids.windows(2).all(|p| p[0] < p[1]));
    assert!(s.duel().pending_triggers().is_empty());
}

#[test]
fn contextual_roles_and_modes() {
    use std::num::NonZeroU32;
    use tcg_core::observation::CandidateAction;
    use tcg_riftbound::{duel::LinkedReplayStep, priority::Window, spells::SpellModalStage};
    let request = NonZeroU32::MIN;
    for (prompt, kind, class) in [
        (
            PriorityPrompt::Wait(Window::BetweenTurns),
            0x205,
            CandidateClass::Wait,
        ),
        (
            PriorityPrompt::Choice { actor: A, request },
            0x205,
            CandidateClass::UnsupportedDeferred,
        ),
        (
            PriorityPrompt::SpellModal {
                actor: A,
                request,
                stage: SpellModalStage::Target,
            },
            0x27d,
            CandidateClass::Executable(Verb::SelectTarget),
        ),
        (
            PriorityPrompt::RuneRecycle { actor: A, request },
            0x27d,
            CandidateClass::Executable(Verb::ResourceRecycle),
        ),
        (
            PriorityPrompt::LinkedReplay {
                actor: A,
                request,
                step: LinkedReplayStep::Confirm,
            },
            0x27d,
            CandidateClass::Executable(Verb::Play),
        ),
    ] {
        assert_eq!(
            classify(
                SessionPhase::Priority(prompt),
                &CandidateAction {
                    kind,
                    subject: None,
                    target: None,
                    aux: 0,
                    flags: 0,
                    cost_ref: 0
                }
            )
            .unwrap(),
            class
        );
    }
}

#[test]
#[ignore = "requires signed V136 card data"]
fn visibility_gap_across_pages() {
    use tcg_core::IncarnationChange;
    let mut setup = Setup::new();
    let pack = setup.pack;
    let runes = setup.entry.zones.owned(A, SeatZone::Runes).unwrap();
    let deck = setup.entry.zones.owned(B, SeatZone::Deck).unwrap();
    for _ in 0..258 {
        setup.add("fury-rune", A, runes);
    }
    let tracked = setup.add("calm-rune", A, runes);
    let mut old_handle = None;
    let mut old_key = None;
    for (stage, z) in [runes, deck, runes].into_iter().enumerate() {
        let entry = &mut setup.entry;
        if stage > 0 {
            let slot = entry.world.members(z).unwrap().len() as u16;
            entry
                .world
                .move_entity(
                    tracked.entity,
                    Location { zone: z, slot },
                    IncarnationChange::Preserve,
                )
                .unwrap();
        }
        let cache = &mut entry.observers[0];
        cache
            .rebuild(&entry.world, None, |_, _, _, _| None)
            .unwrap();
        let h = cache.projected_handle(&entry.world, tracked);
        if stage == 0 {
            old_handle = h;
        } else {
            assert_eq!(
                cache.resolve_handle(&entry.world, old_handle.unwrap()),
                None
            )
        }
        if stage == 1 {
            assert!(h.is_none())
        } else if stage == 2 {
            assert!(h.is_some() && h != old_handle)
        }
        let d = Duel::from_prepared(&pack.view, entry.clone(), pack.default_rules.clone()).unwrap();
        let mut s = Session::new(d);
        let mut r = next(&mut s);
        for _ in 0..stage {
            let i = pick(&s, r, 0x100, None);
            s.submit(A, r.request, &tcg_riftbound::duel::SessionInput::Option(i))
                .unwrap();
            r = next(&mut s);
        }
        let codec = encode_request(
            &s,
            r,
            pack,
            Some(A),
            Decklist::UnknownToViewer,
            HistoryView::default(),
        )
        .unwrap();
        let world = &codec.world;
        assert!(world.bucket_or_exact() > MAX_TOKENS);
        if let Some(key) = old_key {
            assert!(world.resolve(key).is_none());
        }
        let view = s.observe(A).unwrap();
        let mask = codec.mask(&[Symbol::Verb(Verb::ResourceTap)]);
        let legal: Vec<_> = mask
            .iter()
            .filter_map(|s| {
                if let Symbol::Pointer(k) = s {
                    Some(*k)
                } else {
                    None
                }
            })
            .collect();
        assert!(legal.len() > MAX_TOKENS);
        let pages = world.pages();
        println!(
            "PAGE\t{stage}\t{}\t{}\t{}\t{}",
            world.untrimmed_len,
            world.tokens.len(),
            legal.len(),
            pages.len()
        );
        assert!(
            pages.len() > 1
                && pages
                    .iter()
                    .all(|p| p.indices.len() <= MAX_TOKENS && p.indices.starts_with(&[0, 1, 2]))
        );
        let logits: Vec<_> = pages
            .iter()
            .map(|p| {
                legal
                    .iter()
                    .copied()
                    .filter(|k| p.owned.contains(&k.index))
                    .map(|k| (k, k.index as f64 / 20.))
                    .collect()
            })
            .collect();
        let merged = pointer_log_softmax(world, &legal, &logits).unwrap();
        let denom = legal
            .iter()
            .map(|k| (k.index as f64 / 20.).exp())
            .sum::<f64>()
            .ln();
        for (k, p) in merged {
            assert!((p - (k.index as f64 / 20. - denom)).abs() < 1e-12)
        }
        let candidate = view.candidates().unwrap().iter().position(|c| {
            c.kind == 0x101
                && c.subject.and_then(|h| s.duel().visible_choice_entity(A, h)) == Some(tracked)
        });
        if stage != 1 {
            let n = candidate.unwrap();
            let seq = codec.encode(&BridgeAction::Option(n as u16)).unwrap();
            let Symbol::Pointer(key) = seq[1] else {
                panic!()
            };
            assert!(world.resolve(key).is_some());
            if stage == 0 {
                old_key = Some(key)
            }
        } else {
            assert_eq!(candidate, None)
        }
    }
}

#[test]
#[ignore = "requires signed V136 card data"]
fn private_inspection_and_closed_deck_permutations() {
    use tcg_ir::vm::HostStep;
    use tcg_riftbound::predict::PredictDecision;
    let mut setup = Setup::new();
    let pack = setup.pack;
    let z = setup.entry.zones.owned(B, SeatZone::Deck).unwrap();
    let observer = setup.owned("watchful-sentry", B, SeatZone::Base);
    let deck = setup.entry.world.members(z).unwrap();
    let card = deck[0];
    let def = setup.entry.world.entity(card).unwrap().definition;
    let other = *deck
        .iter()
        .find(|&&id| setup.entry.world.entity(id).unwrap().definition != def)
        .unwrap();
    let alt = setup.entry.world.entity(other).unwrap().definition;
    let mut reference = None;
    for variant in 0..4 {
        let mut entry = setup.entry.clone();
        if variant == 1 {
            let target = entry.world.bind_entity(card).unwrap();
            entry
                .world
                .move_entity(
                    target.entity,
                    Location {
                        zone: z,
                        slot: (deck.len() - 1) as u16,
                    },
                    tcg_core::IncarnationChange::Preserve,
                )
                .unwrap();
        } else if variant == 2 {
            entry.world.set_definition(card, alt).unwrap();
            entry.world.set_definition(other, def).unwrap();
        } else if variant == 3 {
            entry
                .world
                .set_definition(card, pack.id_to_def["riftbound:hard-bargain"])
                .unwrap();
        }
        let mut d = Duel::from_prepared(&pack.view, entry, pack.default_rules.clone()).unwrap();
        let origin = Origin {
            actor: B,
            source: observer,
            chain_item: None,
        };
        let HostStep::NeedChoice { payload, .. } =
            VmHost::emit(&mut d, origin, VmIntent::InspectTop { player: B, zone: z }).unwrap()
        else {
            panic!("private inspect should suspend")
        };
        VmHost::resume_intent(&mut d, origin, payload, &PredictDecision::Keep.answer()).unwrap();
        let mut s = Session::new(d);
        let r = next(&mut s);
        assert_eq!(r.actor, A);
        let private = s.observe(B).unwrap();
        let top = private.known_deck_positions()[0];
        let face = private
            .cards_in(z)
            .unwrap()
            .iter()
            .find(|c| c.handle == top.handle)
            .unwrap()
            .definition;
        if variant == 0 {
            assert_eq!(face, def)
        }
        if variant == 2 {
            assert_eq!(face, alt);
            assert_ne!(face, def)
        }
        let codec = encode_request(
            &s,
            r,
            pack,
            Some(A),
            Decklist::UnknownToViewer,
            HistoryView::default(),
        )
        .unwrap();
        assert!(codec.world.opp_pool.is_empty() && codec.world.known_deck_positions.is_empty());
        let bytes = serde_json::to_vec(&codec.world).unwrap();
        if let Some(ref expected) = reference {
            assert_eq!(expected, &bytes)
        } else {
            reference = Some(bytes)
        }
    }
}

#[test]
#[ignore = "requires signed V136 card data"]
fn combat_roles_and_amount_aliases() {
    use tcg_riftbound::{
        duel::SessionInput,
        movement::{MoveCommand, MoveCommit, RouteRule},
    };
    let mut setup = Setup::new();
    let pack = setup.pack;
    let site = setup.entry.zones.fields[0];
    let defenders = [0, 1].map(|_| setup.add("pouty-poro", B, site));
    let mut kw = tcg_core::KeywordBitset::default();
    for name in ["Tank", "Backline"] {
        let archive = pack.view.body;
        let id = archive
            .schema
            .symbols
            .iter()
            .find(|s| {
                archive.strings[s.kind.to_native() as usize].as_str() == "keyword"
                    && archive.strings[s.name.to_native() as usize]
                        .as_str()
                        .eq_ignore_ascii_case(name)
            })
            .unwrap()
            .id
            .to_native();
        kw = kw.with(id as u8, true).unwrap();
    }
    setup
        .entry
        .world
        .set_keywords(defenders[0].entity, kw)
        .unwrap();
    let movers = [0, 1, 2, 3].map(|_| setup.owned("veteran-poro", A, SeatZone::Base));
    let mut d = setup.duel();
    let route = |_: &_, _| RouteRule::default();
    let mut movement = d
        .prepare_move(
            MoveCommand {
                actor: A,
                destination: site,
            },
            route,
        )
        .unwrap();
    let units: Vec<_> = movement
        .candidates()
        .iter()
        .enumerate()
        .filter(|(_, c)| movers.contains(&c.unit))
        .map(|(i, _)| i as u16)
        .collect();
    let MoveCommit::Applied(moved) = d.commit_move(&mut movement, &units, route).unwrap() else {
        panic!()
    };
    assert!(d.open_move_showdown(moved, false).unwrap());
    let mut s = Session::new(d);
    let mut saw_roles = false;
    for _ in 0..20 {
        let r = next(&mut s);
        let view = s.observe(r.actor).unwrap();
        let c = view.candidates().unwrap();
        let kind = c[0].kind;
        let mut action = BridgeAction::Option(0);
        if r.phase != SessionPhase::Combat {
            action = BridgeAction::Option(pick(&s, r, 0x204, None))
        }
        let codec = encode_request(
            &s,
            r,
            pack,
            Some(A),
            Decklist::UnknownToViewer,
            HistoryView::default(),
        )
        .unwrap();
        if kind == 0x345 {
            let p = codec.encode(&BridgeAction::Option(0)).unwrap();
            let q = codec.encode(&BridgeAction::Option(1)).unwrap();
            assert_eq!(&p[..2], &q[..2]);
            assert!(matches!(
                p.as_slice(),
                [
                    Symbol::Verb(Verb::SelectTarget),
                    Symbol::Pointer(_),
                    Symbol::Verb(Verb::Mode1),
                    Symbol::Verb(Verb::Stop)
                ]
            ));
            assert_eq!(q[2], Symbol::Verb(Verb::Mode2));
            codec.replay(&q).unwrap();
            saw_roles = true;
        }
        let path = codec.encode(&action).unwrap();
        if kind == 0x348 {
            assert!(saw_roles);
            assert_eq!(codec.encode(&BridgeAction::Amount(1)).unwrap(), path);
            assert_eq!(codec.decode(&path), Some(BridgeAction::Amount(1)));
            let mut fork = s.clone();
            fork.submit(r.actor, r.request, &SessionInput::Option(0))
                .unwrap();
            let mut other = codec.replay(&path).unwrap();
            assert_eq!(fork.advance().unwrap(), other.advance().unwrap());
            return;
        }
        s = codec.replay(&path).unwrap();
    }
    panic!("missing native overflow amount")
}

#[test]
#[ignore = "requires signed V136 card data"]
fn known_top_survives_twenty_event_window() {
    use tcg_ir::vm::HostStep;
    use tcg_riftbound::predict::PredictDecision;
    let mut setup = Setup::new();
    let pack = setup.pack;
    let deck = setup.entry.zones.owned(A, SeatZone::Deck).unwrap();
    let source = setup.owned("watchful-sentry", A, SeatZone::Base);
    for _ in 0..22 {
        setup.owned("fury-rune", A, SeatZone::Runes);
    }
    let mut d = setup.duel();
    let origin = Origin {
        actor: A,
        source,
        chain_item: None,
    };
    let HostStep::NeedChoice { payload, .. } = VmHost::emit(
        &mut d,
        origin,
        VmIntent::InspectTop {
            player: A,
            zone: deck,
        },
    )
    .unwrap() else {
        panic!("must inspect")
    };
    VmHost::resume_intent(&mut d, origin, payload, &PredictDecision::Keep.answer()).unwrap();
    let mut s = Session::new(d);
    let mut history = PublicHistory::default();
    let mut expected = None;
    for _ in 0..22 {
        let r = next(&mut s);
        let codec = encode_request(
            &s,
            r,
            pack,
            Some(A),
            Decklist::UnknownToViewer,
            history.for_viewer(A),
        )
        .unwrap();
        let top = &codec.world.known_deck_positions;
        assert_eq!(top.len(), 1);
        if let Some(first) = &expected {
            assert_eq!(top, first)
        } else {
            expected = Some(top.clone())
        }
        let path = codec
            .encode(&BridgeAction::Option(pick(&s, r, 0x101, None)))
            .unwrap();
        history
            .step(&mut s, r, pack, Some(A), Decklist::UnknownToViewer, &path)
            .unwrap();
    }
    let r = next(&mut s);
    let codec = encode_request(
        &s,
        r,
        pack,
        Some(A),
        Decklist::UnknownToViewer,
        history.for_viewer(A),
    )
    .unwrap();
    let events = history.for_viewer(A).events();
    assert_eq!(events.len(), 20);
    assert!(events[0].step > 1);
    assert_eq!(Some(codec.world.known_deck_positions), expected);
}

fn start_contest(mut duel: Duel<'static, Xoshiro256PlusPlus>, mover: EntityRef) -> Session {
    use tcg_riftbound::movement::{MoveCommand, MoveCommit, RouteRule};
    let site = duel.zones().fields[0];
    let route = |_: &_, _| RouteRule::default();
    let mut ballot = duel
        .prepare_move(
            MoveCommand {
                actor: A,
                destination: site,
            },
            route,
        )
        .unwrap();
    let index = ballot
        .candidates()
        .iter()
        .position(|c| c.unit == mover)
        .unwrap();
    let MoveCommit::Applied(moved) = duel
        .commit_move(&mut ballot, &[index as u16], route)
        .unwrap()
    else {
        panic!()
    };
    assert!(duel.open_move_showdown(moved, false).unwrap());
    Session::new(duel)
}
fn pass_to_main(s: &mut Session) -> SessionRequest {
    use tcg_riftbound::duel::SessionInput;
    for _ in 0..24 {
        let r = next(s);
        let v = s.observe(r.actor).unwrap();
        let cs = v.candidates().unwrap();
        if cs.iter().any(|c| c.kind == 0x203) {
            assert_eq!(r.actor, A);
            return r;
        }
        let i = pick(s, r, 0x204, None);
        s.submit(r.actor, r.request, &SessionInput::Option(i))
            .unwrap()
    }
    panic!("no main priority");
}

#[test]
#[ignore = "requires signed V136 card data"]
fn hidden_play_price_and_activation_are_independent() {
    use tcg_riftbound::duel::SessionInput;
    for funded in [false, true] {
        let mut setup = Setup::new();
        let pack = setup.pack;
        let mover = setup.owned("veteran-poro", A, SeatZone::Base);
        let card = setup.owned("momentary-companion", A, SeatZone::Hand);
        let gear = setup.owned("invigorating-bloom", A, SeatZone::Base);
        setup.owned("blitzcrank-impassive", A, SeatZone::Base);
        if funded {
            for _ in 0..5 {
                setup.owned("calm-rune", A, SeatZone::Runes);
            }
        }
        let mut s = start_contest(setup.duel(), mover);
        let mut r = pass_to_main(&mut s);
        let i = pick(&s, r, 0x101, None);
        s.submit(A, r.request, &SessionInput::Option(i)).unwrap();
        r = next(&mut s);
        let codec = encode_request(
            &s,
            r,
            pack,
            Some(A),
            Decklist::UnknownToViewer,
            HistoryView::default(),
        )
        .unwrap();
        let get = |kind, source| {
            let n = pick(&s, r, kind, Some(source));
            let path = codec.encode(&BridgeAction::Option(n)).unwrap();
            let Symbol::Pointer(key) = path[1] else {
                panic!()
            };
            &codec.world.tokens[key.index].entity
        };
        let t = get(0x207, card);
        assert_eq!(t.hide_quote, Some((0, 1)));
        assert_eq!(
            (t.curr_cost, t.cost_delta, t.can_afford),
            (4, 0, Some(funded))
        );
        if funded {
            assert_eq!(t.quotes, [(4, 0)]);
            assert_eq!(get(0x200, card), t)
        } else {
            assert!(t.quotes.is_empty());
        }
        let g = get(0x208, gear);
        assert!(g.quotes.is_empty());
        assert_eq!(g.activation_quotes, [(Verb::Activate1, (0, 0))]);
        assert_eq!(g.cost_delta, 0);
        assert_eq!(
            g.curr_cost,
            i32::from(
                pack.quick_meta(pack.id_to_def["riftbound:invigorating-bloom"])
                    .energy
            )
        );
    }
}

#[test]
#[ignore = "requires signed V136 card data"]
fn public_hand_choice_and_automatic_draw_use_separate_history_slots() {
    let mut setup = Setup::new();
    let pack = setup.pack;
    let spell = setup.owned("sabotage", A, SeatZone::Hand);
    let first = setup.owned("long-sword", B, SeatZone::Hand);
    let mut d = setup.duel();
    fund(&mut d, pack, spell, A, 10);
    let mut s = Session::new(d);
    let mut history = PublicHistory::from_opening();
    for (kind, object) in [
        (0x206, Some(spell)),
        (0x273, None),
        (0x204, None),
        (0x204, None),
        (0x22a, Some(first)),
    ] {
        let r = next(&mut s);
        let n = pick(&s, r, kind, object);
        let codec = encode_request(
            &s,
            r,
            pack,
            Some(A),
            Decklist::UnknownToViewer,
            history.for_viewer(r.actor),
        )
        .unwrap();
        let path = codec.encode(&BridgeAction::Option(n)).unwrap();
        history
            .step(&mut s, r, pack, Some(A), Decklist::UnknownToViewer, &path)
            .unwrap();
    }
    for seat in [A, B] {
        let e = history
            .for_viewer(seat)
            .events()
            .iter()
            .rev()
            .find(|e| e.verb == Some(Verb::SelectTarget))
            .unwrap();
        assert_eq!(
            e.public_face,
            Some(pack.id_to_def["riftbound:long-sword"].0)
        );
    }
    let r = next(&mut s);
    let n = pick(&s, r, 0x203, None);
    let codec = encode_request(
        &s,
        r,
        pack,
        Some(A),
        Decklist::UnknownToViewer,
        history.for_viewer(r.actor),
    )
    .unwrap();
    let path = codec.encode(&BridgeAction::Option(n)).unwrap();
    history
        .step(&mut s, r, pack, Some(A), Decklist::UnknownToViewer, &path)
        .unwrap();
    let r = next(&mut s);
    let codec = encode_request(
        &s,
        r,
        pack,
        Some(A),
        Decklist::UnknownToViewer,
        history.for_viewer(r.actor),
    )
    .unwrap();
    let draw = codec
        .world
        .tokens
        .iter()
        .filter_map(|t| t.event.as_ref())
        .find(|e| e.is_draw)
        .unwrap();
    assert_eq!(draw.verb, None);
    assert_eq!(draw.card, HistoryCard::HiddenCard);
}

#[test]
#[ignore = "requires signed V136 card data"]
fn shown_prediction_orders_one_card_per_request() {
    let mut setup = Setup::new();
    let pack = setup.pack;
    let donor = setup.owned("premonition", A, SeatZone::Hand);
    let dragon = setup.owned("the-empyrean", A, SeatZone::Hand);
    let deck = setup.entry.zones.owned(A, SeatZone::Deck).unwrap();
    let top: Vec<_> = setup.entry.world.members(deck).unwrap()[..3]
        .iter()
        .map(|&id| setup.entry.world.bind_entity(id).unwrap())
        .collect();
    let mut d = setup.duel();
    fund(&mut d, pack, dragon, A, 18);
    let mut s = Session::new(d);
    let r = next(&mut s);
    choose(&mut s, r, pack, 0x200, Some(dragon));
    let r = next(&mut s);
    choose(&mut s, r, pack, 0x289, Some(donor));
    let mut ordered = 0;
    for _ in 0..14 {
        let r = next(&mut s);
        if matches!(
            r.phase,
            SessionPhase::Priority(PriorityPrompt::ShownPrediction { .. })
        ) {
            let kind = s.observe(A).unwrap().candidates().unwrap()[0].kind;
            let codec = encode_request(
                &s,
                r,
                pack,
                Some(A),
                Decklist::UnknownToViewer,
                HistoryView::default(),
            )
            .unwrap();
            let action = if kind == 0x28c {
                BridgeAction::Set(vec![])
            } else {
                assert_eq!(kind, 0x28d);
                let n = pick(&s, r, kind, Some(top[2 - ordered]));
                ordered += 1;
                BridgeAction::Set(vec![n])
            };
            let path = codec.encode(&action).unwrap();
            if kind == 0x28d {
                assert_eq!(path[0], Symbol::Verb(Verb::ChooseOrder))
            }
            assert_eq!(codec.decode(&path), Some(action));
            s = codec.replay(&path).unwrap();
            if ordered == 2 {
                break;
            }
        } else {
            choose(&mut s, r, pack, 0x204, None);
        }
    }
    assert_eq!(ordered, 2);
    next(&mut s);
    let hand = s
        .duel()
        .world()
        .members(s.duel().zones().owned(A, SeatZone::Hand).unwrap())
        .unwrap();
    assert_eq!(&hand[hand.len() - 2..], &[top[2].entity, top[1].entity]);
}

fn discount_contest(single_use: bool) -> (Session, &'static LoadedPack, EntityRef, EntityRef) {
    use tcg_core::play::FizzlePolicy::KeepIndependentEffects;
    use tcg_riftbound::{deployment::DeploymentChoice, triggers::Announcement};
    let mut setup = Setup::new();
    let pack = setup.pack;
    let [site, other] = setup.entry.zones.fields;
    let base = setup.entry.zones.owned(A, SeatZone::Base).unwrap();
    let mover = setup.add("veteran-poro", A, base);
    setup.add("navori-scout", B, site);
    let enter = setup.owned("watchful-sentry", A, SeatZone::Hand);
    if single_use {
        setup.add("astral-heron", A, other);
    } else {
        for _ in 0..2 {
            setup.add("vex-cheerless", A, site);
        }
    }
    let first = setup.owned("consult-the-past", A, SeatZone::Hand);
    let second = setup.owned("discipline", A, SeatZone::Hand);
    let mut d = setup.duel();
    fund(&mut d, pack, enter, A, 22);
    let id = d
        .deploy(DeploymentChoice {
            actor: A,
            source: enter,
            destination: base,
            accelerate: false,
        })
        .unwrap();
    d.begin_chain_resolution(KeepIndependentEffects).unwrap();
    if single_use {
        d.begin_trigger_placement().unwrap();
        let trigger = d
            .place_trigger(
                A,
                0,
                Announcement {
                    accepted: true,
                    targets: tcg_ir::vm::TargetBindings::new(),
                    payment: None,
                },
            )
            .unwrap()
            .unwrap();
        d.finish_trigger_placement().unwrap();
        d.pass(A).unwrap();
        d.pass(B).unwrap();
        d.begin_chain_resolution(KeepIndependentEffects).unwrap();
        d.advance_effect(64).unwrap();
        d.finish_chain_cleanup(trigger).unwrap();
    } else {
        d.finish_chain_cleanup(id).unwrap();
    }
    (start_contest(d, mover), pack, first, second)
}
#[test]
#[ignore = "requires signed V136 card data"]
fn same_quote_diverges_after_consumption() {
    for single in [true, false] {
        let (mut s, pack, first, second) = discount_contest(single);
        let quote = |s: &mut Session, card| {
            let r = next(s);
            let n = pick(s, r, 0x206, Some(card));
            let codec = encode_request(
                s,
                r,
                pack,
                Some(A),
                Decklist::UnknownToViewer,
                HistoryView::default(),
            )
            .unwrap();
            let path = codec.encode(&BridgeAction::Option(n)).unwrap();
            let Symbol::Pointer(key) = path[1] else {
                panic!()
            };
            let t = &codec.world.tokens[key.index].entity;
            let sources: Vec<_> = codec
                .world
                .tokens
                .iter()
                .filter(|token| {
                    token.header.definition == Some(pack.id_to_def["riftbound:vex-cheerless"].0)
                })
                .collect();
            assert_eq!(sources.len(), if single { 0 } else { 2 });
            for source in sources {
                let energy = source
                    .entity
                    .cost_modifiers
                    .iter()
                    .find(|m| m.beneficiary_is_own && m.resource == pack.energy_resource)
                    .unwrap();
                assert_eq!(
                    (
                        energy.amount,
                        energy.floor,
                        energy.once_per_turn,
                        energy.consumed
                    ),
                    (1, 1, false, false)
                );
                assert_eq!(
                    codec.world.tokens[energy.destination].header.kind,
                    TokenKind::Battlefield
                );
            }
            (t.quotes.clone(), codec.world.players[0].clone())
        };
        let (before, p) = quote(&mut s, first);
        assert_eq!(before, [(2, 0)]);
        let (one_shot, persistent) = if single {
            (Some(2), Some(0))
        } else {
            (Some(0), Some(2))
        };
        assert_eq!(
            (p.one_shot_discount, p.one_shot_power_discount),
            (one_shot, one_shot)
        );
        assert_eq!(
            (p.persistent_discount, p.persistent_power_discount),
            (persistent, persistent)
        );
        let r = next(&mut s);
        choose(&mut s, r, pack, 0x206, Some(first));
        let (after, q) = quote(&mut s, second);
        assert_eq!(after, [(if single { 2 } else { 1 }, 0)]);
        assert_eq!(q.available_resources, p.available_resources - 2);
        assert_eq!(
            (q.one_shot_discount, q.one_shot_power_discount),
            (Some(0), Some(0))
        );
        assert_eq!(
            (q.persistent_discount, q.persistent_power_discount),
            (persistent, persistent)
        );
    }
}

#[test]
fn identical_runes_exhaust_distinct_physical_entities() {
    if crate::riftbound::tests::real_pack_and_decks().is_none() {
        return;
    }
    let mut setup = Setup::new();
    let pack = setup.pack;
    let runes = [
        setup.owned("order-rune", A, SeatZone::Runes),
        setup.owned("order-rune", A, SeatZone::Runes),
    ];
    let mut session = Session::new(setup.duel());
    let req = next(&mut session);
    let codec = encode_request(
        &session,
        req,
        pack,
        Some(A),
        Decklist::UnknownToViewer,
        HistoryView::default(),
    )
    .unwrap();
    let candidates = runes.map(|source| pick(&session, req, 0x100, Some(source)));
    assert_ne!(candidates[0], candidates[1]);
    let orientations = candidates.map(|index| {
        let path = codec.encode(&BridgeAction::Option(index)).unwrap();
        let fork = codec.replay(&path).unwrap();
        runes.map(|r| fork.duel().world().entity(r.entity).unwrap().orientation)
    });
    assert_eq!(orientations, [[EXHAUSTED, READY], [READY, EXHAUSTED]]);
    println!(
        "FORK_EVIDENCE {}",
        serde_json::json!({
            "card": "riftbound:order-rune", "kind": 0x100, "native_indices": candidates,
            "entity_ids": runes.map(|r| r.entity.0), "after": orientations,
            "ready": READY, "exhausted": EXHAUSTED, "opening_seed": 83,
        })
    );
}

/// Exercise the same projection and codec on valid ballot shapes the V136
/// tournament pack does not publish. These fixtures stop at the submission boundary.
#[test]
#[ignore = "requires signed V136 card data"]
fn projected_ballots_round_trip_every_codec_leaf() {
    use std::collections::BTreeSet;
    use tcg_core::{choice::ChoiceSchema, observation::CandidateAction};
    let setup = Setup::new();
    let pack = setup.pack;
    let mut s = Session::new(setup.duel());
    let req = next(&mut s);
    let view = s.observe(A).unwrap();
    let hand = s.duel().zones().owned(A, SeatZone::Hand).unwrap();
    let mut cards = view.cards_in(hand).unwrap().to_vec();
    cards.sort_by_key(|c| std::cmp::Reverse((c.definition, c.handle)));
    let candidate = |kind, subject, aux| CandidateAction {
        kind,
        subject,
        target: None,
        aux,
        flags: 0,
        cost_ref: 0,
    };
    let make = |phase, schema, cs: &[CandidateAction]| {
        super::world::encode_ballot(
            &s,
            SessionRequest { phase, ..req },
            pack,
            Some(A),
            Decklist::UnknownToViewer,
            HistoryView::default(),
            (schema, cs),
        )
        .unwrap()
    };
    let check = |codec: &RequestCodec<'_, '_, Xoshiro256PlusPlus>, actions: &[BridgeAction]| {
        let mut expected = BTreeSet::new();
        for action in actions {
            let path = codec.encode(action).expect("missing action");
            let decoded = codec.decode(&path).unwrap();
            assert_eq!(codec.encode(&decoded), Some(path.clone()));
            if let (BridgeAction::Allocate(a), BridgeAction::Allocate(b)) = (action, &decoded) {
                assert_eq!(
                    a.iter().collect::<BTreeSet<_>>(),
                    b.iter().collect::<BTreeSet<_>>()
                );
            } else {
                assert_eq!(&decoded, action)
            }
            assert!(expected.insert(path));
        }
        let mut todo = vec![vec![]];
        while let Some(path) = todo.pop() {
            let mask = codec.mask(&path);
            if codec.decode(&path).is_some() {
                assert!(mask.is_empty() && expected.remove(&path));
                continue;
            }
            assert!(!mask.is_empty(), "dead end {path:?}");
            for sym in mask {
                let mut next = path.clone();
                next.push(sym);
                todo.push(next)
            }
        }
        assert!(expected.is_empty())
    };
    // Captured V136 request 113: the Legend and a granted ability had the
    // same source and the same ordinal on their respective definitions.
    let handle = Some(cards[0].handle);
    let acts = [(597, 6), (504, 7)].map(|(slot, cost_ref)| CandidateAction {
        cost_ref,
        ..candidate(0x208, handle, slot)
    });
    let phase = SessionPhase::Priority(PriorityPrompt::Choice {
        request: req.request,
        actor: req.actor,
    });
    let args = [BridgeAction::Option(0), BridgeAction::Option(1)];
    let singleton = make(phase, ChoiceSchema::Option, &acts[..1]);
    let legacy = singleton.encode(&args[0]).unwrap();
    assert!(matches!(
        &legacy[..],
        [
            Symbol::Verb(Verb::Activate1),
            Symbol::Pointer(_),
            Symbol::Verb(Verb::Stop)
        ]
    ));
    let both = make(phase, ChoiceSchema::Option, &acts);
    check(&both, &args);
    let opposite = make(phase, ChoiceSchema::Option, &[acts[1], acts[0]]);
    for (n, action) in args.iter().enumerate() {
        let path = both.encode(action).unwrap();
        let [
            Symbol::Verb(Verb::Activate1),
            Symbol::Pointer(_),
            Symbol::Pointer(detail),
            Symbol::Verb(Verb::Stop),
        ] = path.as_slice()
        else {
            panic!("ambiguous activation: {path:?}")
        };
        assert_eq!(
            both.world.tokens[detail.index].entity.option_parameters,
            Some([0x208, acts[n].aux, 0])
        );
        let owner_def = both.world.tokens[detail.index].header.definition.unwrap() as usize;
        println!(
            "ACTIVATION_SLOT {} {}",
            acts[n].aux, pack.card_ids[owner_def]
        );
        assert_eq!(opposite.encode(&args[1 - n]), Some(path));
    }

    let cs = [0, 1].map(|i| candidate(0x344, Some(cards[i].handle), 0));
    let set = make(
        SessionPhase::Effect,
        ChoiceSchema::Set { min: 2, max: 2 },
        &cs,
    );
    check(&set, &[BridgeAction::Set(vec![0, 1])]);
    let set_path = set.encode(&BridgeAction::Set(vec![1, 0])).unwrap();
    assert_eq!(set.decode(&set_path), Some(BridgeAction::Set(vec![0, 1])));
    let ordered = make(
        SessionPhase::Effect,
        ChoiceSchema::Ordered { min: 2, max: 2 },
        &cs,
    );
    check(
        &ordered,
        &[
            BridgeAction::Ordered(vec![0, 1]),
            BridgeAction::Ordered(vec![1, 0]),
        ],
    );
    assert!(ordered.encode(&BridgeAction::Set(vec![0, 1])).is_none());
    assert!(ordered.encode(&BridgeAction::Ordered(vec![0, 0])).is_none());
    for allow_unused in [true, false] {
        let shape = ChoiceSchema::Allocate {
            budget: 16,
            min_each: 0,
            max_each: 16,
            allow_unused,
        };
        let codec = make(SessionPhase::Effect, shape, &cs);
        let mut expected = vec![];
        for x in 0..=16 {
            for y in 0..=16 {
                let pairs: Vec<_> = [(0, x), (1, y)].into_iter().filter(|p| p.1 > 0).collect();
                if shape.accepts_allocation(&[0, 1], &pairs) {
                    expected.push(BridgeAction::Allocate(pairs));
                }
            }
        }
        assert_eq!(expected.len(), if allow_unused { 153 } else { 17 });
        check(&codec, &expected);
        assert!(
            codec
                .encode(&BridgeAction::Allocate(vec![(0, 16), (0, 0)]))
                .is_none()
        );
        assert_eq!(
            codec.encode(&BridgeAction::Allocate(vec![(0, 16), (1, 0)])),
            codec.encode(&BridgeAction::Allocate(vec![(0, 16)]))
        );
    }
    let modes: Vec<_> = (0..5).map(|i| candidate(0x344, None, i)).collect();
    let modal = make(SessionPhase::Effect, ChoiceSchema::Option, &modes);
    let options: Vec<_> = (0..5).map(BridgeAction::Option).collect();
    check(&modal, &options);
    for action in &options {
        let path = modal.encode(action).unwrap();
        let [
            Symbol::Verb(Verb::SelectTarget),
            Symbol::Pointer(k),
            Symbol::Verb(Verb::Stop),
        ] = path[..]
        else {
            panic!("{path:?}")
        };
        assert_eq!(
            modal.world.tokens[k.index].header.kind,
            TokenKind::ChoiceOption
        );
    }
    let mixed = make(
        req.phase,
        ChoiceSchema::Option,
        &[
            candidate(0x205, Some(cards[0].handle), 0),
            candidate(0x203, None, 0),
        ],
    );
    assert!(!mixed.world.tokens.iter().any(|t| t.entity.can_act_now));
    assert!(mixed.encode(&BridgeAction::Option(0)).is_none());
    check(&mixed, &[BridgeAction::Option(1)]);
    let actor = A;
    let request = req.request;
    let amounts = [1, 16, 100].map(|cost_ref| CandidateAction {
        cost_ref,
        ..candidate(0x299, Some(cards[0].handle), 0)
    });
    let energy = make(
        SessionPhase::Priority(PriorityPrompt::CounterEnergy { actor, request }),
        ChoiceSchema::Option,
        &amounts,
    );
    check(&energy, &options[..3]);
    let path = energy.encode(&options[0]).unwrap();
    let [
        Symbol::Verb(Verb::ResourceTap),
        Symbol::Pointer(key),
        Symbol::Integer(0),
        Symbol::Integer(0),
        Symbol::Integer(1),
        Symbol::Verb(Verb::Stop),
    ] = path[..]
    else {
        panic!("{path:?}")
    };
    assert_eq!(
        energy.world.tokens[key.index].entity.produced_energy,
        [1, 16, 100]
    );
    let lost = [11, 22].map(|id| CandidateAction {
        target: Some(cards[1].handle),
        ..candidate(0x2d5, None, id)
    });
    let prevention = make(
        SessionPhase::Priority(PriorityPrompt::DamagePrevention { actor, request }),
        ChoiceSchema::Option,
        &lost,
    );
    check(&prevention, &options[..2]);
}

#[test]
#[ignore = "requires signed V136 card data"]
fn unordered_twins_sort_by_live_might_before_handle() {
    use tcg_core::play::FizzlePolicy::KeepIndependentEffects;
    use tcg_ir::eval::ExprHost;
    let mut setup = Setup::new();
    let pack = setup.pack;
    let base = setup.entry.zones.owned(A, SeatZone::Base).unwrap();
    let twins = [0, 1].map(|_| setup.add("veteran-poro", A, base));
    let spell = setup.owned("discipline", A, SeatZone::Hand);
    let mut d = setup.duel();
    fund(&mut d, pack, spell, A, 8);
    let def = pack.id_to_def["riftbound:veteran-poro"];
    let first = |d: &Duel<'_, Xoshiro256PlusPlus>| {
        let v = d.observe(A).unwrap();
        let c = v
            .cards_in(base)
            .unwrap()
            .iter()
            .filter(|c| c.definition == def)
            .min_by_key(|c| c.handle)
            .unwrap();
        d.visible_choice_entity(A, c.handle).unwrap()
    };
    let boosted = twins[0];
    let id = d
        .cast(SpellChoice {
            actor: A,
            source: spell,
            targets: &[vec![boosted]],
            chain_target: None,
        })
        .unwrap();
    d.pass(A).unwrap();
    d.pass(B).unwrap();
    d.begin_chain_resolution(KeepIndependentEffects).unwrap();
    d.advance_effect(64).unwrap();
    d.finish_chain_cleanup(id).unwrap();
    let mut s = Session::new(d);
    let r = next(&mut s);
    assert_eq!(first(s.duel()), boosted);
    let codec = encode_request(
        &s,
        r,
        pack,
        Some(A),
        Decklist::UnknownToViewer,
        HistoryView::default(),
    )
    .unwrap();
    let row: Vec<_> = codec
        .world
        .tokens
        .iter()
        .filter(|t| t.header.definition == Some(def.0))
        .map(|t| &t.entity)
        .collect();
    assert_eq!(row.len(), 2);
    assert_eq!(row[0].counters, row[1].counters);
    assert!(row[0].curr_atk < row[1].curr_atk);
    assert_eq!(
        row[1].curr_atk,
        s.duel()
            .derived_stat(boosted, pack.might_stat.unwrap())
            .unwrap()
    );
}

/// Real pending response chain. Only the casting seat has spare resources.
pub(super) fn search_chain() -> (Session, &'static LoadedPack, SessionRequest) {
    let mut setup = Setup::new();
    let pack = setup.pack;
    let unit = setup.owned("watchful-sentry", A, SeatZone::Base);
    let spell = setup.owned("discipline", A, SeatZone::Hand);
    setup.owned("discipline", A, SeatZone::Hand);
    let mut duel = setup.duel();
    fund(&mut duel, pack, spell, A, 8);
    duel.cast(SpellChoice {
        actor: A,
        source: spell,
        targets: &[vec![unit]],
        chain_target: None,
    })
    .unwrap();
    let mut s = Session::new(duel);
    let r = next(&mut s);
    (s, pack, r)
}

pub(super) fn forced_spell_target() -> (Session, &'static LoadedPack, SessionRequest) {
    let mut setup = Setup::new();
    let pack = setup.pack;
    let source = setup.owned("falling-star", A, SeatZone::Hand);
    setup.add("navori-scout", B, setup.entry.zones.fields[0]);
    let mut d = setup.duel();
    fund(&mut d, pack, source, A, 16);
    let mut s = Session::new(d);
    let r = next(&mut s);
    choose(&mut s, r, pack, 0x206, Some(source));
    let r = next(&mut s);
    (s, pack, r)
}

#[test]
#[ignore = "requires signed V136 card data"]
fn two_guardian_angels_encode_distinct_replacement_options_without_collision() {
    use tcg_riftbound::duel::PriorityPrompt;

    let mut setup = Setup::new();
    let pack = setup.pack;
    let site = setup.entry.zones.fields[0];
    let base = setup.entry.zones.owned(A, SeatZone::Base).unwrap();
    let host = setup.add("veteran-poro", A, site);
    let angel1_card = setup.owned("guardian-angel", A, SeatZone::Hand);
    let angel2_card = setup.owned("guardian-angel", A, SeatZone::Hand);
    let vengeance = setup.owned("vengeance", A, SeatZone::Hand);
    let mut d = setup.duel();
    fund(&mut d, pack, vengeance, A, 20);
    let mut s = Session::new(d);
    let mut angels = Vec::new();
    for card in [angel1_card, angel2_card] {
        let r = next(&mut s);
        choose(&mut s, r, pack, 0x201, Some(card));
        let mut r = next(&mut s);
        while s.duel().turn().priority().window() != tcg_riftbound::priority::Window::Main(A) {
            choose(&mut s, r, pack, 0x204, None);
            r = next(&mut s);
        }
        let gear = s.duel().world().bind_entity(card.entity).unwrap();
        choose(&mut s, r, pack, 0x208, Some(gear));
        let r = next(&mut s);
        choose(&mut s, r, pack, 0x287, Some(host));
        let mut r = next(&mut s);
        while s.duel().turn().priority().window() != tcg_riftbound::priority::Window::Main(A) {
            choose(&mut s, r, pack, 0x204, None);
            r = next(&mut s);
        }
        angels.push(gear);
    }
    let r = next(&mut s);
    choose(&mut s, r, pack, 0x206, Some(vengeance));
    let r = next(&mut s);
    let n = pick(&s, r, 0x220, Some(host));
    s.submit(
        r.actor,
        r.request,
        &tcg_riftbound::duel::SessionInput::Set(vec![n]),
    )
    .unwrap();
    let r = loop {
        let r = next(&mut s);
        if matches!(
            r.phase,
            SessionPhase::Priority(PriorityPrompt::DeathReplacement { .. })
        ) {
            break r;
        }
        choose(&mut s, r, pack, 0x204, None);
    };
    let codec = encode_request(
        &s,
        r,
        pack,
        Some(A),
        Decklist::UnknownToViewer,
        HistoryView::default(),
    )
    .unwrap();
    let p0 = codec.encode(&BridgeAction::Option(0)).unwrap();
    let p1 = codec.encode(&BridgeAction::Option(1)).unwrap();
    assert_ne!(p0, p1);
    assert_eq!(codec.decode(&p0).unwrap(), BridgeAction::Option(0));
    assert_eq!(codec.decode(&p1).unwrap(), BridgeAction::Option(1));
    let mut history = PublicHistory::from_opening();
    history
        .step(&mut s, r, pack, Some(A), Decklist::UnknownToViewer, &p0)
        .unwrap();
    let mut r = next(&mut s);
    while s.duel().turn().priority().window() != tcg_riftbound::priority::Window::Main(A) {
        choose(&mut s, r, pack, 0x204, None);
        r = next(&mut s);
    }
    let trash = s.duel().zones().owned(A, SeatZone::Trash).unwrap();
    let d = s.duel();
    assert_eq!(d.world().locate(host.entity).unwrap().zone, base);
    let in_trash = angels
        .iter()
        .filter(|&&a| d.world().locate(a.entity).unwrap().zone == trash)
        .count();
    let at_base = angels
        .iter()
        .filter(|&&a| d.world().locate(a.entity).unwrap().zone == base)
        .count();
    assert_eq!((in_trash, at_base), (1, 1));
}
