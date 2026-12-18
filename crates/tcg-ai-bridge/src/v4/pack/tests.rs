use super::*;

#[test]
fn optional_deck_summary_preserves_empty_pool_and_rejects_mixed_modes() {
    let old = synthetic_world();
    let mut on = old.clone();
    on.own_pool = Some(BTreeMap::from([(7, 3), (9, 1)]));
    assert!(PackedWorldBatch::pack(&[&old, &on]).is_err());
    let mut empty = old.clone();
    empty.own_pool = Some(BTreeMap::new());
    let b = PackedWorldBatch::pack(&[&empty, &on]).unwrap();
    assert_eq!(
        b.own_pool.as_deref(),
        Some([[1, 7, 3], [1, 9, 1]].as_slice())
    );
    assert_eq!(unpack(&b, 1), on);
    assert_eq!(unpack(&b, 0), empty);
}

fn synthetic_world() -> UniversalWorldIr {
    let n = 261;
    let mut world = UniversalWorldIr {
        abi: FEAT_ABI_VERSION,
        viewer: 1,
        request: u64::MAX,
        global: GlobalStateVec {
            budget: i32::MIN,
            showdown_site: Some(4),
            ..Default::default()
        },
        players: [
            PlayerHeaderVec::default(),
            PlayerHeaderVec {
                one_shot_discount: Some(0),
                one_shot_power_discount: Some(7),
                persistent_discount: Some(u32::MAX),
                persistent_power_discount: None,
                dialect: [-12; 15],
                ..Default::default()
            },
        ],
        tokens: (0..n)
            .map(|index| WorldToken {
                header: WorldTokenHeader {
                    kind: match index {
                        0 => TokenKind::GameState,
                        1 | 2 => TokenKind::Player,
                        4 => TokenKind::ChainItem,
                        _ => TokenKind::Card,
                    },
                    role: EntityRole::Container,
                    topology: ZoneTopology::Ordered1D,
                    local_position: index,
                    definition: Some(index as u32),
                },
                entity: EntityTokenVec::default(),
                event: None,
            })
            .collect(),
        relations: RelBitmaskMatrix::new(n),
        ordered_targets: vec![],
        decklist_visibility: OppDecklistVisibility::KnownToViewer,
        own_pool: None,
        syn_bitmask_u16: None,
        syn_entity_scalars: None,
        opp_pool: BTreeMap::from([(0, 2), (1, 1)]),
        known_deck_positions: vec![(false, 0, 1)],
        revealed_faces: vec![(true, 4)],
        untrimmed_len: n + 3,
    };
    world.tokens[4].entity.is_prompt_source = true;
    world.tokens[5].entity = EntityTokenVec {
        curr_cost: i32::MAX,
        cost_delta: -2,
        keywords: u64::MAX,
        hide_quote: Some((0, 1)),
        activation_quotes: vec![(Verb::Activate3, (0, 0))],
        quotes: vec![(1, 1), (5, 0)],
        cost_modifiers: vec![PublicDiscount {
            beneficiary_is_own: true,
            destination: 259,
            route: 1,
            resource: u32::MAX,
            amount: 3,
            floor: 1,
            once_per_turn: true,
            consumed: false,
        }],
        produced_energy: vec![1, 16, 100],
        already_selected_order: vec![4, 2, 4],
        option_parameters: Some([0, 1, 2]),
        ..Default::default()
    };
    world.tokens[7].event = Some(HistoryEventVec {
        is_draw: true,
        verb: None,
        actor_is_own: true,
        turns_ago: 0,
        steps_ago: 1,
        phase_id: 2,
        is_chain_response: false,
        card: HistoryCard::HiddenCard,
        cost_paid: 1,
        open_resources_after: 3,
        hand_size_after: 4,
        score_delta: -5,
        units_destroyed: 6,
    });
    for ordinal in 0..45 {
        let target_idx = 254 + ordinal % 7;
        world.ordered_targets.push(OrderedTargetLink {
            source_chain_idx: 4,
            role_id: 1,
            ordinal,
            target_idx,
        });
        world.relations.add(4, target_idx, Relation::Targets);
    }
    world.relations.add(4, 260, Relation::HistTarget);
    world
}

#[test]
fn paged_batch_preserves_scope_sparse_payloads_and_cross_page_edges() {
    let world = synthetic_world();
    let mut closed = world.clone();
    closed.request = 1;
    closed.decklist_visibility = OppDecklistVisibility::UnknownToViewer;
    assert!(PackedWorldBatch::pack(&[&closed]).is_err());
    closed.opp_pool.clear();
    let batch = PackedWorldBatch::pack(&[&world, &closed]).unwrap();
    assert_eq!(batch.abi, "feat4");
    assert_eq!(batch.bucket_counts, [[261, 2]]);
    assert_eq!(
        batch.pages,
        [
            [0, 0, 256, 256],
            [0, 256, 9, 64],
            [1, 265, 256, 256],
            [1, 521, 9, 64]
        ]
    );
    assert_eq!(
        batch.frames[1],
        [1, 1, 1, 261, 261, 264, 261, 261 * 261, 2, 2]
    );
    for (i, w) in [&world, &closed].into_iter().enumerate() {
        let mut keys = vec![];
        for &[frame, start, n, _] in &batch.pages {
            if frame as usize != i {
                continue;
            }
            for &[viewer, request, index, owned] in
                &batch.page_keys[start as usize..(start + n) as usize]
            {
                let key = RequestEntityKey {
                    viewer: viewer as u8,
                    request,
                    index: index as usize,
                };
                assert_eq!(w.resolve(key), Some(index as usize));
                if owned != 0 {
                    keys.push(key.index);
                }
            }
        }
        keys.sort_unstable();
        assert_eq!(keys, (0..w.tokens.len()).collect::<Vec<_>>());
        let begin = batch.frames[i][7] as usize;
        let bits = &batch.rel_bitmask_u16[begin..begin + w.tokens.len().pow(2)];
        assert_eq!(bits, w.relations.bits);
        let links: Vec<_> = batch
            .ordered_targets
            .iter()
            .filter(|r| r[0] as usize == i)
            .map(|&[_, s, r, o, t]| OrderedTargetLink {
                source_chain_idx: s as usize,
                role_id: r as u8,
                ordinal: o as usize,
                target_idx: t as usize,
            })
            .collect();
        assert_eq!(links, w.ordered_targets);
    }
    assert_eq!(batch.global[0][14], i64::from(i32::MIN));
    assert_eq!(
        batch.global_player[1][14..18],
        [0, 7, i64::from(u32::MAX), -1]
    );
    assert_eq!(batch.global_player[1][18..], [-12; 15]);
    assert_eq!(batch.entity_dyn[5][34] as u64, u64::MAX);
    assert_eq!(batch.entity_dyn[5][21..23], [0, 1]);
    assert_eq!(batch.entity_dyn[5][35..38], [0, 1, 2]);
    assert_eq!(batch.quotes[..2], [[5, 1, 1], [5, 5, 0]]);
    assert_eq!(batch.activation_quotes[1], [266, 17, 0, 0]);
    assert_eq!(
        batch.cost_modifiers[0],
        [5, 1, 259, 1, i64::from(u32::MAX), 3, 1, 1, 0]
    );
    assert_eq!(
        batch.history_event[0],
        [7, 1, -1, 1, 0, 1, 2, 0, -2, 1, 3, 4, -5, 6]
    );
    assert_eq!(batch.already_selected_order[..3], [[5, 4], [5, 2], [5, 4]]);
    assert_eq!(batch.produced_energy[..3], [[5, 1], [5, 16], [5, 100]]);
    assert_eq!(batch.opp_pool, [[0, 0, 2], [0, 1, 1]]);
    assert_eq!(batch.known_deck_positions, [[0, 0, 0, 1], [1, 0, 0, 1]]);
    assert_eq!(batch.revealed_faces, [[0, 1, 4], [1, 1, 4]]);
    let mut leak = world;
    leak.tokens[7].event.as_mut().unwrap().card = HistoryCard::Public(2);
    assert!(PackedWorldBatch::pack(&[&leak]).is_err());
}

// Test-side inverse of the numeric ABI. Exhaustive struct literals intentionally
// force a compiler error when an IR field is added without a corresponding test.
fn optional<T: TryFrom<i64>>(n: i64) -> Option<T> {
    (n != -1).then(|| T::try_from(n).ok().expect("nonnegative optional scalar"))
}
fn flag(x: i64) -> bool {
    match x {
        0 => false,
        1 => true,
        _ => panic!("invalid flag"),
    }
}
fn optional_flag(x: i64) -> Option<bool> {
    (x != -1).then(|| flag(x))
}

fn read_player(p: &[i64; 33]) -> PlayerHeaderVec {
    PlayerHeaderVec {
        is_own: flag(p[0]),
        score: p[1] as u32,
        win_target: p[2] as u32,
        distance_to_win: p[3] as u32,
        is_match_point: flag(p[4]),
        pending_hold_score: optional(p[5]),
        total_resources: p[6] as u32,
        available_resources: p[7] as u32,
        hand_count: p[8] as u16,
        hidden_hand_count: p[9] as u16,
        deck_left: p[10] as u16,
        graveyard_count: p[11] as u16,
        concealed_count: p[12] as usize,
        acted_this_turn: optional_flag(p[13]),
        one_shot_discount: optional(p[14]),
        one_shot_power_discount: optional(p[15]),
        persistent_discount: optional(p[16]),
        persistent_power_discount: optional(p[17]),
        dialect: std::array::from_fn(|i| p[18 + i] as i32),
    }
}

fn read_verb(v: i64) -> Verb {
    use Verb::*;
    [
        Stop,
        Pass,
        EndTurn,
        AcceptOrPay,
        DeclineOrSkip,
        Play,
        PlayAlt1,
        PlayAlt2,
        HideOrSet,
        RevealOrFlip,
        Move,
        Attack,
        Block,
        EquipOrAttach,
        ChangeStance,
        Activate1,
        Activate2,
        Activate3,
        ResourceTap,
        ResourceRecycle,
        PaySacOrDiscard,
        SelectTarget,
        MulliganSwap,
        ChooseSet,
        ChooseOrder,
        ChooseAllocate,
        Mode1,
        Mode2,
        Mode3,
        Mode4,
        Reserved0,
        Reserved1,
    ][v as usize]
}

fn read_token(b: &PackedWorldBatch, i: usize) -> WorldToken {
    let h = b.token_header[i];
    let e = b.entity_dyn[i];
    let index = i as i64;
    let header = WorldTokenHeader {
        kind: {
            use TokenKind::*;
            [
                GameState,
                Player,
                LegendChampion,
                Base,
                Battlefield,
                Hand,
                Chain,
                Temporary,
                Graveyard,
                History,
                Card,
                ChainItem,
                Event,
                ChoiceOption,
            ][h[0] as usize]
        },
        role: {
            use EntityRole::*;
            [
                Unit,
                Spell,
                Gear,
                Legend,
                Champion,
                Battlefield,
                Container,
                TempOption,
            ][h[1] as usize]
        },
        topology: {
            use ZoneTopology::*;
            [UnorderedSet, Ordered1D, Grid2D][h[2] as usize]
        },
        local_position: h[3] as usize,
        definition: optional(h[4]),
    };
    let entity = EntityTokenVec {
        curr_atk: e[0] as i32,
        curr_hp: e[1] as i32,
        remaining_hp: e[2] as i32,
        damage_taken: e[3] as i32,
        curr_cost: e[4] as i32,
        chain_pos_from_top: e[5] as usize,
        atk_delta: e[6] as i32,
        cost_delta: e[7] as i32,
        is_own: flag(e[8]),
        is_resource_card: flag(e[9]),
        is_exhausted: flag(e[10]),
        summoning_sick: optional_flag(e[11]),
        can_act_now: flag(e[12]),
        is_face_down_hidden: flag(e[13]),
        is_on_chain: flag(e[14]),
        is_scoring_or_win_trigger: flag(e[15]),
        controller_is_own: optional_flag(e[16]),
        has_scored: [flag(e[17]), flag(e[18])],
        concealed_slots: [e[19] as usize, e[20] as usize],
        hide_quote: optional(e[21]).zip(optional(e[22])),
        can_afford: optional_flag(e[23]),
        alternate_cost: flag(e[24]),
        is_prompt_source: flag(e[25]),
        incoming_chain_target_count: e[26] as usize,
        zone_kind: optional(e[27]),
        chain_kind: optional(e[28]),
        is_reflexive: flag(e[29]),
        selected_mode: optional(e[30]),
        turns_on_board: optional(e[31]),
        acted_count: optional(e[32]),
        counters: e[33] as i32,
        keywords: e[34] as u64,
        option_parameters: (e[35] != -1).then_some([e[35] as u16, e[36] as u16, e[37] as u16]),
        stack_count: e[38] as u32,
        quotes: b
            .quotes
            .iter()
            .filter(|r| r[0] == index)
            .map(|r| (r[1] as u32, r[2] as u32))
            .collect(),
        activation_quotes: b
            .activation_quotes
            .iter()
            .filter(|r| r[0] == index)
            .map(|r| (read_verb(r[1]), (r[2] as u32, r[3] as u32)))
            .collect(),
        already_selected_order: b
            .already_selected_order
            .iter()
            .filter(|r| r[0] == index)
            .map(|r| r[1] as usize)
            .collect(),
        produced_energy: b
            .produced_energy
            .iter()
            .filter(|r| r[0] == index)
            .map(|r| r[1] as u16)
            .collect(),
        cost_modifiers: b
            .cost_modifiers
            .iter()
            .filter(|r| r[0] == index)
            .map(|r| PublicDiscount {
                beneficiary_is_own: flag(r[1]),
                destination: r[2] as usize,
                route: r[3] as u8,
                resource: r[4] as u32,
                amount: r[5] as u32,
                floor: r[6] as u32,
                once_per_turn: flag(r[7]),
                consumed: flag(r[8]),
            })
            .collect(),
    };
    let event = b
        .history_event
        .iter()
        .find(|r| r[0] == index)
        .map(|r| HistoryEventVec {
            is_draw: flag(r[1]),
            verb: (r[2] != -1).then(|| read_verb(r[2])),
            actor_is_own: flag(r[3]),
            turns_ago: r[4] as u32,
            steps_ago: r[5] as u32,
            phase_id: r[6] as u8,
            is_chain_response: flag(r[7]),
            card: match r[8] {
                -2 => HistoryCard::HiddenCard,
                -1 => HistoryCard::None,
                v => HistoryCard::Public(v as u32),
            },
            cost_paid: r[9] as u32,
            open_resources_after: r[10] as u32,
            hand_size_after: r[11] as u16,
            score_delta: r[12] as i32,
            units_destroyed: r[13] as u32,
        });
    WorldToken {
        header,
        entity,
        event,
    }
}

fn unpack(b: &PackedWorldBatch, i: usize) -> UniversalWorldIr {
    let f = b.frames[i];
    let g = b.global[i];
    let first = f[3] as usize;
    let n = f[4] as usize;
    let offset = f[7] as usize;
    let frame = i as i64;
    UniversalWorldIr {
        abi: b.abi,
        viewer: f[0] as u8,
        request: f[1],
        decklist_visibility: [
            OppDecklistVisibility::KnownToViewer,
            OppDecklistVisibility::UnknownToViewer,
        ][f[2] as usize],
        global: GlobalStateVec {
            turn: g[0] as u32,
            starting_seat_is_own: optional_flag(g[1]),
            is_my_turn: flag(g[2]),
            has_priority: flag(g[3]),
            phase_id: g[4] as u8,
            window_type: g[5] as u8,
            chain_len: g[6] as usize,
            steps_in_turn: optional(g[7]),
            showdown_site: optional(g[8]),
            attacker_is_own: optional_flag(g[9]),
            focus_is_own: optional_flag(g[10]),
            shape: g[11] as u8,
            min: g[12] as u16,
            max: g[13] as u16,
            budget: g[14] as i32,
            min_each: g[15] as i32,
            max_each: g[16] as i32,
            allow_unused: flag(g[17]),
            is_chain_window: flag(g[18]),
        },
        players: std::array::from_fn(|seat| read_player(&b.global_player[2 * i + seat])),
        tokens: (first..first + n).map(|k| read_token(b, k)).collect(),
        relations: RelBitmaskMatrix {
            stride: n,
            bits: b.rel_bitmask_u16[offset..offset + n * n].to_vec(),
        },
        ordered_targets: b
            .ordered_targets
            .iter()
            .filter(|r| r[0] == frame)
            .map(|r| OrderedTargetLink {
                source_chain_idx: r[1] as usize,
                role_id: r[2] as u8,
                ordinal: r[3] as usize,
                target_idx: r[4] as usize,
            })
            .collect(),
        own_pool: b.own_pool.as_ref().map(|rows| {
            rows.iter()
                .filter(|r| r[0] == frame)
                .map(|r| (r[1] as u32, r[2] as u16))
                .collect()
        }),
        syn_bitmask_u16: b
            .syn_bitmask_u16
            .as_ref()
            .map(|bits| bits[offset..offset + n * n].to_vec()),
        syn_entity_scalars: b
            .syn_entity_scalars
            .as_ref()
            .map(|rows| rows[first..first + n].to_vec()),
        opp_pool: b
            .opp_pool
            .iter()
            .filter(|r| r[0] == frame)
            .map(|r| (r[1] as u32, r[2] as u16))
            .collect(),
        known_deck_positions: b
            .known_deck_positions
            .iter()
            .filter(|r| r[0] == frame)
            .map(|r| (flag(r[1]), r[2] as u16, r[3] as u32))
            .collect(),
        revealed_faces: b
            .revealed_faces
            .iter()
            .filter(|r| r[0] == frame)
            .map(|r| (flag(r[1]), r[2] as u32))
            .collect(),
        untrimmed_len: f[5] as usize,
    }
}

#[test]
fn feat4_all_world_fields_round_trip_without_serde() {
    let a = synthetic_world();
    let mut b = a.clone();
    b.request = 15;
    b.viewer = 0;
    b.decklist_visibility = OppDecklistVisibility::UnknownToViewer;
    b.opp_pool.clear();
    b.players[0].acted_this_turn = Some(false);
    b.global.steps_in_turn = Some(0);
    b.global.starting_seat_is_own = Some(true);
    b.tokens[0].header.definition = None;
    b.tokens[4].entity.can_afford = Some(false);
    b.tokens[4].entity.zone_kind = Some(0);
    let event = b.tokens[7].event.as_mut().unwrap();
    event.card = HistoryCard::Public(0);
    event.verb = Some(Verb::AcceptOrPay);
    event.is_draw = false;
    let batch = PackedWorldBatch::pack(&[&a, &b]).unwrap();
    assert_eq!(unpack(&batch, 0), a);
    assert_eq!(unpack(&batch, 1), b);
}

#[test]
fn optional_synergy_channels_round_trip_omit_when_off_and_reject_mixed_modes() {
    let off = synthetic_world();
    let off_buffers = PackedWorldBatch::pack(&[&off]).unwrap().into_buffers();
    assert!(
        off_buffers
            .iter()
            .all(|(name, _, _)| *name != "syn_bitmask_u16" && *name != "syn_entity_scalars"),
        "disabled synergy mode must not emit syn_bitmask_u16 or syn_entity_scalars"
    );

    let n = off.tokens.len();
    let mut on_a = off.clone();
    on_a.syn_bitmask_u16 = Some((0..n * n).map(|k| (k % 65535) as u16).collect());
    on_a.syn_entity_scalars = Some(
        (0..n)
            .map(|k| [k as f32, 0.25, 0.5, 0.75, (k % 2) as f32])
            .collect(),
    );
    assert!(PackedWorldBatch::pack(&[&off, &on_a]).is_err());

    let mut on_b = on_a.clone();
    on_b.request = 77;
    on_b.syn_bitmask_u16.as_mut().unwrap()[5] ^= 0x0401;
    on_b.syn_entity_scalars.as_mut().unwrap()[4] = [3.0, 0.125, 1.5, 1.0, 1.0];

    let packed = PackedWorldBatch::pack(&[&on_a, &on_b]).unwrap();
    assert_eq!(unpack(&packed, 0), on_a);
    assert_eq!(unpack(&packed, 1), on_b);

    let bufs = packed.into_buffers();
    assert!(bufs.iter().any(|(name, _, _)| *name == "syn_bitmask_u16"));
    assert!(
        bufs.iter()
            .any(|(name, _, _)| *name == "syn_entity_scalars")
    );
}
