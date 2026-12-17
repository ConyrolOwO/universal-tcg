//! V1 published release 6fe85e10…ed9 (V136), driven through Main, group
//! movement and both Focus passes before comparing every assignment window.

use std::{fs, sync::OnceLock};

use tcg_core::{CardDefId, EntityId, Incarnation};
use tcg_pack::game_pack::{PackBytes, PackView, read_pack};

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();

fn archive() -> PackView<'static> {
    static BYTES: OnceLock<PackBytes> = OnceLock::new();
    let archive = read_pack(BYTES.get_or_init(|| {
        let path = std::env::var_os("TCG_RIFTBOUND_V136_PACK")
            .expect("set the V136 Constructed archive path");
        let data = fs::read(path).expect("read the V136 Constructed archive");
        let mut bytes = PackBytes::with_capacity(data.len());
        bytes.extend_from_slice(&data);
        bytes
    }))
    .unwrap();
    assert_eq!(archive.header.game_id, "riftbound");
    assert_eq!(
        archive.header.snapshot_id,
        "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f",
    );
    archive
}

fn unit(id: u16) -> EntityRef {
    EntityRef {
        entity: EntityId(id),
        incarnation: Incarnation(0),
    }
}

fn damage(id: u16, amount: u32) -> Allocation {
    Allocation {
        target: unit(id),
        amount,
    }
}

fn references(ids: &[u16]) -> Vec<EntityRef> {
    ids.iter().copied().map(unit).collect()
}

fn allocations(source: &[(u16, u32)]) -> Vec<Allocation> {
    source
        .iter()
        .map(|&(id, amount)| damage(id, amount))
        .collect()
}

#[derive(Clone, Copy)]
enum Step {
    Priority(SeatId, u16, DamagePriority),
    Allocate(SeatId, &'static [(u16, u32)], (u16, u32)),
    OverflowTarget(SeatId, &'static [u16], u16),
    OverflowAmount(SeatId, u16, u32, u32),
}

impl Step {
    fn request(self) -> (SeatId, AssignmentChoice, AssignmentAnswer) {
        match self {
            Self::Priority(seat, id, answer) => (
                seat,
                AssignmentChoice::Priority {
                    target: unit(id),
                    options: [DamagePriority::Tank, DamagePriority::Backline],
                },
                AssignmentAnswer::Priority(answer),
            ),
            Self::Allocate(seat, choices, (id, amount)) => (
                seat,
                AssignmentChoice::Allocate(allocations(choices)),
                AssignmentAnswer::Allocate(damage(id, amount)),
            ),
            Self::OverflowTarget(seat, allowed, selected) => (
                seat,
                AssignmentChoice::OverflowTarget(references(allowed)),
                AssignmentAnswer::OverflowTarget(unit(selected)),
            ),
            Self::OverflowAmount(seat, id, max, amount) => (
                seat,
                AssignmentChoice::OverflowAmount {
                    target: unit(id),
                    max,
                },
                AssignmentAnswer::OverflowAmount(amount),
            ),
        }
    }
}

type InitialUnit = (u16, &'static str, SeatId, u32, u32, bool, bool);

struct Golden {
    roster: &'static [InitialUnit],
    steps: &'static [Step],
    assignments: &'static [(SeatId, u16, u32)],
    damage: &'static [(u16, u32)],
    defeated: &'static [u16],
    recalled: &'static [u16],
    field: &'static [u16],
    winner: Option<SeatId>,
    controller: Option<SeatId>,
    conquer: Option<SeatId>,
}

const ORDERING: Golden = Golden {
    roster: &[
        (1, "riftbound:laurent-bladekeeper", B, 3, 1, false, false),
        (2, "riftbound:enthusiastic-promoter", B, 2, 0, false, false),
        (3, "riftbound:sunlit-guardian", B, 4, 0, false, false),
        (0, "riftbound:garen-rugged", A, 7, 0, false, false),
    ],
    steps: &[
        Step::Allocate(A, &[(3, 4)], (3, 4)),
        Step::Allocate(A, &[(1, 2)], (1, 2)),
        Step::Allocate(A, &[(2, 1)], (2, 1)),
    ],
    assignments: &[(A, 3, 4), (A, 1, 2), (A, 2, 1), (B, 0, 9)],
    damage: &[(3, 4), (1, 2), (2, 1), (0, 9)],
    defeated: &[1, 3, 0],
    recalled: &[],
    field: &[2],
    winner: Some(B),
    controller: Some(B),
    conquer: None,
};

const CONTESTED: Golden = Golden {
    roster: &[
        (1, "riftbound:sunlit-guardian", B, 4, 0, false, false),
        (2, "riftbound:enthusiastic-promoter", B, 2, 0, true, false),
        (0, "riftbound:laurent-duelist", A, 5, 0, false, false),
    ],
    steps: &[
        Step::Allocate(A, &[(1, 4)], (1, 4)),
        Step::Allocate(A, &[(2, 1)], (2, 1)),
    ],
    assignments: &[(A, 1, 4), (A, 2, 1), (B, 0, 4)],
    damage: &[(1, 4), (2, 1), (0, 4)],
    defeated: &[1],
    recalled: &[0],
    field: &[2],
    winner: None,
    controller: Some(B),
    conquer: None,
};

const CONQUER: Golden = Golden {
    roster: &[
        (1, "riftbound:sunlit-guardian", B, 4, 0, false, false),
        (0, "riftbound:garen-rugged", A, 7, 0, false, false),
    ],
    steps: &[],
    assignments: &[(A, 1, 7), (B, 0, 4)],
    damage: &[(1, 7), (0, 4)],
    defeated: &[1],
    recalled: &[],
    field: &[0],
    winner: Some(A),
    controller: Some(A),
    conquer: Some(A),
};

const MUTUAL: Golden = Golden {
    roster: &[
        (1, "riftbound:staunch-survivor", B, 4, 0, false, false),
        (0, "riftbound:staunch-survivor", A, 4, 0, false, false),
    ],
    steps: &[],
    assignments: &[(A, 1, 4), (B, 0, 4)],
    damage: &[(1, 4), (0, 4)],
    defeated: &[1, 0],
    recalled: &[],
    field: &[],
    winner: None,
    controller: None,
    conquer: None,
};

const OVERFLOW: Golden = Golden {
    roster: &[
        (1, "riftbound:stalwart-poro", B, 3, 0, false, false),
        (2, "riftbound:stalwart-poro", B, 3, 0, false, false),
        (0, "riftbound:garen-rugged", A, 7, 0, false, false),
    ],
    steps: &[
        Step::Allocate(A, &[(1, 3), (2, 3)], (2, 3)),
        Step::Allocate(A, &[(1, 3)], (1, 3)),
        Step::OverflowTarget(A, &[1, 2], 2),
        Step::OverflowAmount(A, 2, 1, 1),
    ],
    assignments: &[(A, 2, 3), (A, 1, 3), (A, 2, 1), (B, 0, 6)],
    damage: &[(2, 4), (1, 3), (0, 6)],
    defeated: &[1, 2],
    recalled: &[],
    field: &[0],
    winner: Some(A),
    controller: Some(A),
    conquer: Some(A),
};

const TWO_CONFLICTS: Golden = Golden {
    roster: &[
        (1, "riftbound:laurent-bladekeeper", B, 3, 1, false, false),
        (2, "riftbound:enthusiastic-promoter", B, 2, 0, false, true),
        (3, "riftbound:enthusiastic-promoter", B, 2, 0, false, true),
        (0, "riftbound:laurent-duelist", A, 5, 0, false, false),
    ],
    steps: &[
        Step::Priority(A, 2, DamagePriority::Tank),
        Step::Priority(A, 3, DamagePriority::Backline),
        Step::Allocate(A, &[(2, 2)], (2, 2)),
        Step::Allocate(A, &[(1, 2)], (1, 2)),
        Step::Allocate(A, &[(3, 1)], (3, 1)),
    ],
    assignments: &[(A, 2, 2), (A, 1, 2), (A, 3, 1), (B, 0, 7)],
    damage: &[(2, 2), (1, 2), (3, 1), (0, 7)],
    defeated: &[1, 2, 0],
    recalled: &[],
    field: &[3],
    winner: Some(B),
    controller: Some(B),
    conquer: None,
};

const CONFLICT: Golden = Golden {
    roster: &[
        (1, "riftbound:laurent-bladekeeper", B, 3, 1, false, false),
        (2, "riftbound:enthusiastic-promoter", B, 2, 0, false, true),
        (3, "riftbound:enthusiastic-promoter", B, 2, 0, false, false),
        (0, "riftbound:laurent-duelist", A, 5, 0, false, false),
    ],
    steps: &[
        Step::Priority(A, 2, DamagePriority::Backline),
        Step::Allocate(A, &[(1, 2)], (1, 2)),
        Step::Allocate(A, &[(2, 2), (3, 2)], (2, 2)),
        Step::Allocate(A, &[(3, 1)], (3, 1)),
    ],
    assignments: &[(A, 1, 2), (A, 2, 2), (A, 3, 1), (B, 0, 7)],
    damage: &[(1, 2), (2, 2), (3, 1), (0, 7)],
    defeated: &[1, 2, 0],
    recalled: &[],
    field: &[3],
    winner: Some(B),
    controller: Some(B),
    conquer: None,
};

const RECIPROCAL: Golden = Golden {
    roster: &[
        (1, "riftbound:sunlit-guardian", B, 4, 0, false, false),
        (2, "riftbound:staunch-survivor", B, 4, 0, false, false),
        (0, "riftbound:laurent-duelist", A, 5, 0, false, false),
        (4, "riftbound:garen-rugged", A, 7, 0, false, false),
    ],
    steps: &[
        Step::Allocate(A, &[(1, 4)], (1, 4)),
        Step::Allocate(A, &[(2, 4)], (2, 4)),
        Step::OverflowTarget(A, &[1, 2], 2),
        Step::OverflowAmount(A, 2, 4, 4),
        Step::Allocate(B, &[(0, 5), (4, 7)], (0, 5)),
        Step::Allocate(B, &[(4, 3)], (4, 3)),
    ],
    assignments: &[(A, 1, 4), (A, 2, 4), (A, 2, 4), (B, 0, 5), (B, 4, 3)],
    damage: &[(1, 4), (2, 8), (0, 5), (4, 3)],
    defeated: &[1, 2, 0],
    recalled: &[],
    field: &[4],
    winner: Some(A),
    controller: Some(A),
    conquer: Some(A),
};

fn original_v136(case: &Golden) {
    let archive = archive();
    let catalog = CombatCatalog::from_archive(archive.body).unwrap();
    let roster = case
        .roster
        .iter()
        .map(
            |&(label, key, controller, might, marked, stunned, granted_tank)| {
                let id = archive
                    .body
                    .cards
                    .iter()
                    .position(|card| {
                        archive.body.strings[card.card_id.to_native() as usize].as_str() == key
                    })
                    .unwrap();
                let mut profile = catalog
                    .read(CardDefId(id as u32))
                    .unwrap()
                    .unit(unit(label), controller, A, marked)
                    .unwrap();
                assert_eq!(profile.might, might, "{key}");
                profile.tank |= granted_tank;
                profile.contributes = !stunned;
                profile
            },
        )
        .collect::<Vec<_>>();
    let mut combat = Combat::new(
        A,
        Some(B),
        true,
        roster.iter().copied(),
        AssignmentRules::default(),
    )
    .unwrap();
    for (i, &step) in case.steps.iter().enumerate() {
        let (seat, choice, answer) = step.request();
        let request = AssignmentRequest {
            seat,
            choice,
            id: i as u32 + 1,
        };
        assert_eq!(
            combat.advance().unwrap(),
            CombatProgress::Awaiting(&request)
        );
        assert_eq!(
            combat.submit(opponent(seat), request.id, answer),
            Err(CombatError::InvalidChoice)
        );
        assert_eq!(
            combat.submit(seat, request.id + 1, answer),
            Err(CombatError::InvalidChoice)
        );
        assert_eq!(
            combat.advance().unwrap(),
            CombatProgress::Awaiting(&request)
        );
        combat.submit(seat, request.id, answer).unwrap();
    }
    let outcome = CombatOutcome {
        damage: allocations(case.damage),
        defeated: references(case.defeated),
        recalled: references(case.recalled),
        winner: case.winner,
        controller: case.controller,
        conquer: case.conquer,
    };
    assert_eq!(
        combat.advance().unwrap(),
        CombatProgress::Resolved(&outcome)
    );
    assert_eq!(
        combat.advance().unwrap(),
        CombatProgress::Resolved(&outcome)
    );
    assert_eq!(
        combat.assignments(),
        case.assignments
            .iter()
            .map(|&(seat, id, amount)| AssignedDamage {
                seat,
                allocation: damage(id, amount)
            })
            .collect::<Vec<_>>(),
    );
    let remaining = roster
        .into_iter()
        .map(|entry| entry.unit)
        .filter(|unit| !outcome.defeated.contains(unit) && !outcome.recalled.contains(unit))
        .collect::<Vec<_>>();
    assert_eq!(remaining, references(case.field));
}

#[test]
#[ignore = "requires the signed V136 Constructed archive at TCG_RIFTBOUND_V136_PACK"]
fn original_v136_combat_windows_and_results() {
    for case in [
        &ORDERING,
        &CONTESTED,
        &CONQUER,
        &MUTUAL,
        &OVERFLOW,
        &TWO_CONFLICTS,
        &CONFLICT,
        &RECIPROCAL,
    ] {
        original_v136(case);
    }
}

#[test]
#[ignore = "requires the signed V136 Constructed archive at TCG_RIFTBOUND_V136_PACK"]
fn original_v136_combat_catalog_reads_every_unit() {
    let archive = archive();
    let catalog = CombatCatalog::from_archive(archive.body).unwrap();
    let unit_type = crate::pack_symbol(archive.body, "card_type", "unit").unwrap();
    let mut fixed = 0;
    let mut state_creates_might = Vec::new();
    for (index, card) in archive.body.cards.iter().enumerate() {
        let id = CardDefId(index as u32);
        if !crate::has_type(card, unit_type) {
            assert_eq!(catalog.read(id), Err(CombatError::InvalidUnitPrint(id)));
            continue;
        }
        let profile = catalog.read(id).unwrap();
        if profile.might.is_some() {
            fixed += 1;
        } else {
            let key = archive.body.strings[card.card_id.to_native() as usize].as_str();
            state_creates_might.push(key);
            let reference = unit(0);
            assert_eq!(
                profile.unit(reference, A, A, 0),
                Err(CombatError::EffectiveMightRequired(reference))
            );
            // Older archives included the conditional reminder in the mask.
            // With a signed attack trigger the bonus is granted on payment.
            let signed = (card.slots.start.to_native()
                ..card.slots.start.to_native() + card.slots.len.to_native())
                .any(|slot| {
                    matches!(
                        archive.body.bytecode.slots[slot as usize].status,
                        tcg_pack::ArchivedSlotStatus::Executable
                    )
                });
            assert_eq!(
                profile.unit_with_base(reference, A, A, 0, 0).unwrap().might,
                if signed { 0 } else { 4 }
            );
            assert_eq!(
                profile.unit_with_base(reference, B, A, 0, 0).unwrap().might,
                0
            );
        }
    }
    assert_eq!(fixed, 557);
    assert_eq!(state_creates_might, ["riftbound:shadow-clone"]);
}
