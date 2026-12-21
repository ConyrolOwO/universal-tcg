//! Decision windows frozen from the V1 golden board, using both original
//! 60-card decks. The retained-Energy case begins with one extra attachment.

use super::*;

struct Scenario {
    actor: SeatId,
    turn: u16,
    zones: [&'static [u16]; 16],
    energy: &'static [(u16, u16, usize)],
    steps: &'static [Step],
    terminal: &'static str,
    journals: [&'static [&'static str]; 2],
}

const RETREAT: Scenario = Scenario {
    actor: A,
    turn: 9,
    zones: [
        &[
            2, 3, 4, 6, 7, 8, 10, 11, 12, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41,
            42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60,
        ],
        &[19, 20, 21, 22, 23, 24, 25, 26, 27],
        &[1],
        &[5],
        &[16, 17, 9],
        &[],
        &[13, 14, 15, 18],
        &[],
        &[
            63, 64, 67, 68, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99,
            100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116,
            117, 118, 119, 120,
        ],
        &[75, 76, 77, 78, 79, 80, 81],
        &[62],
        &[66],
        &[69, 70, 71, 72, 73, 74],
        &[61, 65],
        &[],
        &[],
    ],
    energy: &[(13, 1, 0), (14, 1, 1), (15, 1, 2), (18, 1, 3)],
    steps: &[
        Step {
            seat: A,
            window: DuelWindow::Main,
            min: 1,
            max: 1,
            selected: &["retreat/1/5"],
            candidates: &[
                "attach/19/1",
                "attach/19/5",
                "attach/20/1",
                "attach/20/5",
                "attach/21/1",
                "attach/21/5",
                "attach/22/1",
                "attach/22/5",
                "attach/23/1",
                "attach/23/5",
                "attach/24/1",
                "attach/24/5",
                "attach/25/1",
                "attach/25/5",
                "attach/26/1",
                "attach/26/5",
                "attach/27/1",
                "attach/27/5",
                "attack/1/0",
                "attack/1/1",
                "end_turn",
                "retreat/1/5",
            ],
            digest: "f4f5ea036d2f05ec5f64d847fa1f15b2cd431857db9393387757c29ae5041e41",
        },
        Step {
            seat: A,
            window: DuelWindow::RetreatCost,
            min: 3,
            max: 3,
            selected: &["18", "15", "14"],
            candidates: &["13", "14", "15", "18"],
            digest: "415f4cad7b2ebc293e625eacf10c6d2b47999b49f1f9c1a6f9c2dd8ef5ca2fb3",
        },
        Step {
            seat: A,
            window: DuelWindow::Main,
            min: 1,
            max: 1,
            selected: &["attach/19/5"],
            candidates: &[
                "attach/19/1",
                "attach/19/5",
                "attach/20/1",
                "attach/20/5",
                "attach/21/1",
                "attach/21/5",
                "attach/22/1",
                "attach/22/5",
                "attach/23/1",
                "attach/23/5",
                "attach/24/1",
                "attach/24/5",
                "attach/25/1",
                "attach/25/5",
                "attach/26/1",
                "attach/26/5",
                "attach/27/1",
                "attach/27/5",
                "end_turn",
            ],
            digest: "f183f50e5119c9cfffa1c40dde105b805da7da574f3690cd33a55f83e8fb3306",
        },
        Step {
            seat: A,
            window: DuelWindow::Main,
            min: 1,
            max: 1,
            selected: &["attack/5/0"],
            candidates: &["attack/5/0", "end_turn"],
            digest: "99eb8746542cc589f5e022f9edc71e4ade39c19835045e4926736dc970806815",
        },
        Step {
            seat: B,
            window: DuelWindow::Main,
            min: 1,
            max: 1,
            selected: &[],
            candidates: &[
                "attach/75/62",
                "attach/75/66",
                "attach/76/62",
                "attach/76/66",
                "attach/77/62",
                "attach/77/66",
                "attach/78/62",
                "attach/78/66",
                "attach/79/62",
                "attach/79/66",
                "attach/80/62",
                "attach/80/66",
                "attach/81/62",
                "attach/81/66",
                "bench/63",
                "end_turn",
            ],
            digest: "bb708a44ac55f35a81f0a54ce502c13388dc750e701440c16a3ca37f2c55e031",
        },
    ],
    terminal: "2da008ac4766c68c32eeddb545e3876b36a388e6f9dd610ce835e14447db93a4",
    journals: [
        &[
            "move/A.attached/A.discard/3/ptcg:sve-6,ptcg:sve-6,ptcg:sve-6",
            "move/A.active/A.bench/1/ptcg:swsh9-80",
            "move/A.bench/A.active/1/ptcg:sv1-146",
            "retreat/A/ptcg:swsh9-80",
            "move/A.hand/A.attached/1/ptcg:sve-6",
            "attach/A/ptcg:sve-6/ptcg:sv1-146",
            "attack/A/ptcg:sv1-146/Slash",
            "damage/ptcg:svp-106/40",
            "checkup/A",
            "turn/B/10",
            "move/B.deck/B.hand/1/",
        ],
        &[
            "move/A.attached/A.discard/3/ptcg:sve-6,ptcg:sve-6,ptcg:sve-6",
            "move/A.active/A.bench/1/ptcg:swsh9-80",
            "move/A.bench/A.active/1/ptcg:sv1-146",
            "retreat/A/ptcg:swsh9-80",
            "move/A.hand/A.attached/1/ptcg:sve-6",
            "attach/A/ptcg:sve-6/ptcg:sv1-146",
            "attack/A/ptcg:sv1-146/Slash",
            "damage/ptcg:svp-106/40",
            "checkup/A",
            "turn/B/10",
            "move/B.deck/B.hand/1/ptcg:svp-106",
        ],
    ],
};

const DECK_OUT: Scenario = Scenario {
    actor: B,
    turn: 10,
    zones: [
        &[60],
        &[17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 10],
        &[1],
        &[5],
        &[16, 9],
        &[
            2, 3, 4, 6, 7, 8, 11, 12, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
            43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59,
        ],
        &[13, 14, 15],
        &[],
        &[
            64, 66, 67, 68, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99,
            100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116,
            117, 118, 119, 120,
        ],
        &[75, 76, 77, 78, 79, 80, 81],
        &[63],
        &[65],
        &[69, 70, 71, 72, 73, 74],
        &[61, 62],
        &[],
        &[],
    ],
    energy: &[(13, 1, 0), (14, 1, 1), (15, 1, 2)],
    steps: &[
        Step {
            seat: B,
            window: DuelWindow::Main,
            min: 1,
            max: 1,
            selected: &["end_turn"],
            candidates: &[
                "attach/75/63",
                "attach/75/65",
                "attach/76/63",
                "attach/76/65",
                "attach/77/63",
                "attach/77/65",
                "attach/78/63",
                "attach/78/65",
                "attach/79/63",
                "attach/79/65",
                "attach/80/63",
                "attach/80/65",
                "attach/81/63",
                "attach/81/65",
                "end_turn",
            ],
            digest: "f9f983315085f3fc3bad9d3af44182e68c0df2534cde9bd834cb3ad5223401dc",
        },
        Step {
            seat: A,
            window: DuelWindow::Main,
            min: 1,
            max: 1,
            selected: &["end_turn"],
            candidates: &[
                "attach/17/1",
                "attach/17/5",
                "attach/18/1",
                "attach/18/5",
                "attach/19/1",
                "attach/19/5",
                "attach/20/1",
                "attach/20/5",
                "attach/21/1",
                "attach/21/5",
                "attach/22/1",
                "attach/22/5",
                "attach/23/1",
                "attach/23/5",
                "attach/24/1",
                "attach/24/5",
                "attach/25/1",
                "attach/25/5",
                "attach/26/1",
                "attach/26/5",
                "attach/27/1",
                "attach/27/5",
                "attach/60/1",
                "attach/60/5",
                "attack/1/0",
                "attack/1/1",
                "end_turn",
                "retreat/1/5",
            ],
            digest: "3648b03704d10747529fcd399ccdb1219866ab995c41c739c0035f0e97bd641a",
        },
        Step {
            seat: B,
            window: DuelWindow::Main,
            min: 1,
            max: 1,
            selected: &["end_turn"],
            candidates: &[
                "attach/75/63",
                "attach/75/65",
                "attach/76/63",
                "attach/76/65",
                "attach/77/63",
                "attach/77/65",
                "attach/78/63",
                "attach/78/65",
                "attach/79/63",
                "attach/79/65",
                "attach/80/63",
                "attach/80/65",
                "attach/81/63",
                "attach/81/65",
                "bench/64",
                "end_turn",
            ],
            digest: "abfa0895f1db7cd9018d1ede7c51361c1437258b0c7b2a14540582fc9d056c52",
        },
    ],
    terminal: "5d42c5d902e876f4f239f0378233a0cc012b7070d9db2cb14c7d22d69f1c9545",
    journals: [
        &[
            "checkup/B",
            "turn/A/11",
            "move/A.deck/A.hand/1/ptcg:sve-6",
            "checkup/A",
            "turn/B/12",
            "move/B.deck/B.hand/1/",
            "checkup/B",
            "turn/A/13",
            "finish/B/deck_out",
        ],
        &[
            "checkup/B",
            "turn/A/11",
            "move/A.deck/A.hand/1/",
            "checkup/A",
            "turn/B/12",
            "move/B.deck/B.hand/1/ptcg:svp-106",
            "checkup/B",
            "turn/A/13",
            "finish/B/deck_out",
        ],
    ],
};

fn world_at(scenario: &Scenario) -> Duel<'static, ReplayRng> {
    let mut duel = seed_2402();
    duel.turn.actor = scenario.actor;
    duel.turn.number = scenario.turn;
    duel.events.clear();
    for ((seat, (kind, _)), expected) in SEATS
        .into_iter()
        .flat_map(|seat| ZONE_NAMES.into_iter().map(move |zone| (seat, zone)))
        .zip(scenario.zones)
    {
        let zone = duel.zones.get(seat, kind).unwrap();
        for (slot, &card) in expected.iter().enumerate() {
            duel.world
                .move_entity(
                    EntityId(card - 1),
                    Location {
                        zone,
                        slot: slot as u16,
                    },
                    IncarnationChange::Preserve,
                )
                .unwrap();
        }
    }
    for &(energy, host, order) in scenario.energy {
        duel.energy[usize::from(energy - 1)] = EnergyEdge::new(EntityId(host - 1), order);
    }
    duel.refresh().unwrap();
    duel
}

fn check_end(duel: &Duel<'_, ReplayRng>, scenario: &Scenario) {
    assert_eq!(sha(&board_text(duel)), scenario.terminal);
    for viewer in SEATS {
        assert_eq!(journal(duel, viewer), scenario.journals[index(viewer)]);
    }
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn retreat_discards_only_the_selected_energy_and_prevents_a_second_retreat() {
    let mut duel = world_at(&RETREAT);
    for (sequence, step) in RETREAT.steps.iter().enumerate() {
        let (request, answer) = check_step(&mut duel, sequence, step);
        if step.window == DuelWindow::RetreatCost {
            let before = format!("{:?}", duel.observe(A).unwrap());
            assert_eq!(duel.members(A, ZoneKind::Attached).len(), 4);
            let repeated = DuelAnswer::Set(vec![1, 1, 2]);
            assert!(matches!(
                duel.submit(A, request, repeated),
                Err(DuelError::InvalidChoice)
            ));
            assert_eq!(format!("{:?}", duel.observe(A).unwrap()), before);
        }
        if let Some(answer) = answer {
            duel.submit(step.seat, request, answer).unwrap();
        }
    }
    assert_eq!(duel.attached(A, EntityId(0)), [EntityId(12)]);
    assert_eq!(duel.attached(A, EntityId(4)), [EntityId(18)]);
    assert_eq!(duel.damage[61], 40);
    check_end(&duel, &RETREAT);
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn an_empty_deck_only_loses_on_the_owners_next_start_of_turn_draw() {
    let mut duel = world_at(&DECK_OUT);
    for (sequence, step) in DECK_OUT.steps.iter().enumerate() {
        let (request, answer) = check_step(&mut duel, sequence, step);
        if sequence > 0 {
            assert!(duel.members(A, ZoneKind::Deck).is_empty());
        }
        duel.submit(step.seat, request, answer.unwrap()).unwrap();
    }
    let ending = DuelProgress::Finished(DuelResult {
        winner: B,
        reason: WinReason::DeckOut,
    });
    assert_eq!(duel.advance().unwrap(), ending);
    assert_eq!(duel.advance().unwrap(), ending);
    assert!(duel.observe(A).unwrap().choice.is_none());
    check_end(&duel, &DECK_OUT);
}
