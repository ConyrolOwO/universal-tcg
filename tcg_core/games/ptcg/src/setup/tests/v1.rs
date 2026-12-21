//! Physical IDs, committed operations and final zone order from the V1
//! ptcg-reproduction-v1 setup journal. IDs are one-based in that journal.

use super::{A, B};
use crate::ZoneKind;
use tcg_core::SeatId;

pub(super) struct Shuffle {
    pub seat: SeatId,
    pub before: &'static [u16],
    pub after: &'static [u16],
}

pub(super) enum Fact {
    FirstPlayer(SeatId),
    Shuffle(SeatId),
    Move(SeatId, ZoneKind, ZoneKind, &'static [u16]),
    MulliganAnnounced(SeatId),
    RevealHand(SeatId, &'static [u16]),
    MulliganTaken(SeatId),
    Place(SeatId, ZoneKind, &'static [u16]),
    RevealSetup(SeatId, &'static [&'static str]),
    TurnStarted(SeatId),
}

pub(super) struct Opening {
    pub shuffles: &'static [Shuffle],
    pub facts: &'static [Fact],
    pub zones: &'static [(SeatId, ZoneKind, &'static [u16])],
}

pub(super) const SEED_2402: Opening = Opening {
    shuffles: &[
        Shuffle {
            seat: A,
            before: &[
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
                24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
                45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60,
            ],
            after: &[
                21, 45, 10, 40, 4, 25, 52, 30, 15, 8, 9, 6, 43, 19, 47, 46, 41, 58, 48, 28, 3, 27,
                29, 12, 2, 14, 23, 11, 33, 50, 34, 17, 24, 35, 26, 56, 36, 42, 60, 16, 1, 13, 59,
                7, 38, 37, 51, 55, 49, 53, 54, 39, 31, 20, 22, 32, 18, 5, 57, 44,
            ],
        },
        Shuffle {
            seat: B,
            before: &[
                61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81,
                82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101,
                102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117,
                118, 119, 120,
            ],
            after: &[
                118, 67, 62, 107, 76, 64, 61, 105, 83, 86, 104, 114, 78, 106, 81, 94, 92, 80, 112,
                119, 101, 77, 69, 70, 89, 87, 90, 88, 68, 111, 65, 108, 93, 66, 97, 117, 72, 102,
                96, 115, 100, 85, 120, 63, 109, 103, 71, 95, 82, 84, 116, 79, 75, 99, 110, 113, 73,
                74, 98, 91,
            ],
        },
    ],
    facts: &[
        Fact::FirstPlayer(A),
        Fact::Shuffle(A),
        Fact::Move(
            A,
            ZoneKind::Deck,
            ZoneKind::Hand,
            &[21, 45, 10, 40, 4, 25, 52],
        ),
        Fact::Shuffle(B),
        Fact::Move(
            B,
            ZoneKind::Deck,
            ZoneKind::Hand,
            &[118, 67, 62, 107, 76, 64, 61],
        ),
        Fact::Place(A, ZoneKind::Active, &[4]),
        Fact::Place(B, ZoneKind::Active, &[62]),
        Fact::Place(B, ZoneKind::Bench, &[67, 64, 61]),
        Fact::Move(A, ZoneKind::Deck, ZoneKind::Prize, &[30, 15, 8, 9, 6, 43]),
        Fact::Move(
            B,
            ZoneKind::Deck,
            ZoneKind::Prize,
            &[105, 83, 86, 104, 114, 78],
        ),
        Fact::RevealSetup(A, &["ptcg:swsh9-80"]),
        Fact::RevealSetup(
            B,
            &[
                "ptcg:svp-106",
                "ptcg:sv1-146",
                "ptcg:svp-106",
                "ptcg:svp-106",
            ],
        ),
        Fact::TurnStarted(A),
        Fact::Move(A, ZoneKind::Deck, ZoneKind::Hand, &[19]),
    ],
    zones: &[
        (A, ZoneKind::Active, &[4]),
        (A, ZoneKind::Attached, &[]),
        (A, ZoneKind::Bench, &[]),
        (
            A,
            ZoneKind::Deck,
            &[
                47, 46, 41, 58, 48, 28, 3, 27, 29, 12, 2, 14, 23, 11, 33, 50, 34, 17, 24, 35, 26,
                56, 36, 42, 60, 16, 1, 13, 59, 7, 38, 37, 51, 55, 49, 53, 54, 39, 31, 20, 22, 32,
                18, 5, 57, 44,
            ],
        ),
        (A, ZoneKind::Discard, &[]),
        (A, ZoneKind::Hand, &[21, 45, 10, 40, 25, 52, 19]),
        (A, ZoneKind::Prize, &[30, 15, 8, 9, 6, 43]),
        (A, ZoneKind::Resolving, &[]),
        (B, ZoneKind::Active, &[62]),
        (B, ZoneKind::Attached, &[]),
        (B, ZoneKind::Bench, &[67, 64, 61]),
        (
            B,
            ZoneKind::Deck,
            &[
                106, 81, 94, 92, 80, 112, 119, 101, 77, 69, 70, 89, 87, 90, 88, 68, 111, 65, 108,
                93, 66, 97, 117, 72, 102, 96, 115, 100, 85, 120, 63, 109, 103, 71, 95, 82, 84, 116,
                79, 75, 99, 110, 113, 73, 74, 98, 91,
            ],
        ),
        (B, ZoneKind::Discard, &[]),
        (B, ZoneKind::Hand, &[118, 107, 76]),
        (B, ZoneKind::Prize, &[105, 83, 86, 104, 114, 78]),
        (B, ZoneKind::Resolving, &[]),
    ],
};

pub(super) const SEED_1238: Opening = Opening {
    shuffles: &[
        Shuffle {
            seat: A,
            before: &[
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
                24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
                45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60,
            ],
            after: &[
                56, 22, 47, 6, 43, 19, 3, 53, 58, 37, 39, 28, 10, 5, 45, 25, 12, 18, 48, 60, 59,
                24, 1, 36, 41, 33, 8, 11, 38, 34, 9, 35, 13, 31, 49, 27, 26, 29, 21, 4, 16, 42, 44,
                52, 30, 15, 17, 51, 20, 54, 40, 55, 7, 57, 46, 50, 23, 14, 32, 2,
            ],
        },
        Shuffle {
            seat: B,
            before: &[
                61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81,
                82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101,
                102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117,
                118, 119, 120,
            ],
            after: &[
                85, 111, 77, 95, 118, 71, 108, 119, 72, 106, 79, 102, 98, 66, 87, 104, 89, 83, 75,
                105, 114, 94, 67, 62, 107, 81, 103, 120, 113, 91, 88, 63, 70, 69, 61, 99, 93, 90,
                96, 65, 92, 64, 117, 84, 78, 110, 97, 74, 76, 101, 116, 112, 82, 80, 68, 109, 86,
                100, 115, 73,
            ],
        },
        Shuffle {
            seat: B,
            before: &[
                119, 72, 106, 79, 102, 98, 66, 87, 104, 89, 83, 75, 105, 114, 94, 67, 62, 107, 81,
                103, 120, 113, 91, 88, 63, 70, 69, 61, 99, 93, 90, 96, 65, 92, 64, 117, 84, 78,
                110, 97, 74, 76, 101, 116, 112, 82, 80, 68, 109, 86, 100, 115, 73, 85, 111, 77, 95,
                118, 71, 108,
            ],
            after: &[
                109, 112, 75, 63, 100, 101, 71, 85, 96, 79, 84, 76, 81, 106, 117, 66, 78, 67, 118,
                99, 88, 86, 87, 95, 80, 110, 77, 70, 116, 105, 73, 115, 89, 83, 74, 68, 64, 72,
                114, 108, 65, 111, 120, 119, 97, 82, 113, 62, 104, 103, 90, 98, 107, 91, 102, 93,
                69, 92, 61, 94,
            ],
        },
    ],
    facts: &[
        Fact::FirstPlayer(A),
        Fact::Shuffle(A),
        Fact::Move(
            A,
            ZoneKind::Deck,
            ZoneKind::Hand,
            &[56, 22, 47, 6, 43, 19, 3],
        ),
        Fact::Shuffle(B),
        Fact::Move(
            B,
            ZoneKind::Deck,
            ZoneKind::Hand,
            &[85, 111, 77, 95, 118, 71, 108],
        ),
        Fact::MulliganAnnounced(B),
        Fact::Place(A, ZoneKind::Active, &[3]),
        Fact::Move(
            A,
            ZoneKind::Deck,
            ZoneKind::Prize,
            &[53, 58, 37, 39, 28, 10],
        ),
        Fact::RevealHand(B, &[85, 111, 77, 95, 118, 71, 108]),
        Fact::Move(
            B,
            ZoneKind::Hand,
            ZoneKind::Deck,
            &[85, 111, 77, 95, 118, 71, 108],
        ),
        Fact::Shuffle(B),
        Fact::Move(
            B,
            ZoneKind::Deck,
            ZoneKind::Hand,
            &[109, 112, 75, 63, 100, 101, 71],
        ),
        Fact::MulliganTaken(B),
        Fact::Place(B, ZoneKind::Active, &[63]),
        Fact::Move(
            B,
            ZoneKind::Deck,
            ZoneKind::Prize,
            &[85, 96, 79, 84, 76, 81],
        ),
        Fact::Move(A, ZoneKind::Deck, ZoneKind::Hand, &[5]),
        Fact::Place(A, ZoneKind::Bench, &[5]),
        Fact::RevealSetup(A, &["ptcg:swsh9-80", "ptcg:sv1-146"]),
        Fact::RevealSetup(B, &["ptcg:svp-106"]),
        Fact::TurnStarted(A),
        Fact::Move(A, ZoneKind::Deck, ZoneKind::Hand, &[45]),
    ],
    zones: &[
        (A, ZoneKind::Active, &[3]),
        (A, ZoneKind::Attached, &[]),
        (A, ZoneKind::Bench, &[5]),
        (
            A,
            ZoneKind::Deck,
            &[
                25, 12, 18, 48, 60, 59, 24, 1, 36, 41, 33, 8, 11, 38, 34, 9, 35, 13, 31, 49, 27,
                26, 29, 21, 4, 16, 42, 44, 52, 30, 15, 17, 51, 20, 54, 40, 55, 7, 57, 46, 50, 23,
                14, 32, 2,
            ],
        ),
        (A, ZoneKind::Discard, &[]),
        (A, ZoneKind::Hand, &[56, 22, 47, 6, 43, 19, 45]),
        (A, ZoneKind::Prize, &[53, 58, 37, 39, 28, 10]),
        (A, ZoneKind::Resolving, &[]),
        (B, ZoneKind::Active, &[63]),
        (B, ZoneKind::Attached, &[]),
        (B, ZoneKind::Bench, &[]),
        (
            B,
            ZoneKind::Deck,
            &[
                106, 117, 66, 78, 67, 118, 99, 88, 86, 87, 95, 80, 110, 77, 70, 116, 105, 73, 115,
                89, 83, 74, 68, 64, 72, 114, 108, 65, 111, 120, 119, 97, 82, 113, 62, 104, 103, 90,
                98, 107, 91, 102, 93, 69, 92, 61, 94,
            ],
        ),
        (B, ZoneKind::Discard, &[]),
        (B, ZoneKind::Hand, &[109, 112, 75, 100, 101, 71]),
        (B, ZoneKind::Prize, &[85, 96, 79, 84, 76, 81]),
        (B, ZoneKind::Resolving, &[]),
    ],
};

pub(super) const SEED_8: Opening = Opening {
    shuffles: &[
        Shuffle {
            seat: A,
            before: &[
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
                24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
                45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60,
            ],
            after: &[
                10, 43, 47, 1, 31, 19, 7, 5, 35, 27, 11, 8, 36, 12, 50, 40, 34, 23, 21, 20, 28, 54,
                38, 52, 22, 4, 59, 39, 29, 51, 49, 17, 18, 55, 60, 41, 53, 48, 56, 37, 44, 58, 45,
                32, 30, 2, 42, 26, 14, 33, 16, 57, 6, 3, 46, 13, 9, 25, 24, 15,
            ],
        },
        Shuffle {
            seat: B,
            before: &[
                61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81,
                82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101,
                102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117,
                118, 119, 120,
            ],
            after: &[
                87, 109, 64, 111, 85, 66, 62, 76, 112, 114, 97, 74, 75, 65, 103, 101, 106, 91, 118,
                102, 61, 84, 72, 68, 78, 94, 104, 113, 86, 120, 82, 77, 110, 100, 116, 80, 117, 93,
                119, 108, 81, 95, 67, 99, 71, 69, 88, 83, 96, 79, 89, 115, 107, 90, 98, 70, 73,
                105, 92, 63,
            ],
        },
    ],
    facts: &[
        Fact::FirstPlayer(A),
        Fact::Shuffle(A),
        Fact::Move(
            A,
            ZoneKind::Deck,
            ZoneKind::Hand,
            &[10, 43, 47, 1, 31, 19, 7],
        ),
        Fact::Shuffle(B),
        Fact::Move(
            B,
            ZoneKind::Deck,
            ZoneKind::Hand,
            &[87, 109, 64, 111, 85, 66, 62],
        ),
        Fact::Place(A, ZoneKind::Active, &[1]),
        Fact::Place(B, ZoneKind::Active, &[64]),
        Fact::Place(B, ZoneKind::Bench, &[66, 62]),
        Fact::Move(A, ZoneKind::Deck, ZoneKind::Prize, &[5, 35, 27, 11, 8, 36]),
        Fact::Move(
            B,
            ZoneKind::Deck,
            ZoneKind::Prize,
            &[76, 112, 114, 97, 74, 75],
        ),
        Fact::RevealSetup(A, &["ptcg:swsh9-80"]),
        Fact::RevealSetup(B, &["ptcg:svp-106", "ptcg:sv1-146", "ptcg:svp-106"]),
        Fact::TurnStarted(A),
        Fact::Move(A, ZoneKind::Deck, ZoneKind::Hand, &[12]),
    ],
    zones: &[
        (A, ZoneKind::Active, &[1]),
        (A, ZoneKind::Attached, &[]),
        (A, ZoneKind::Bench, &[]),
        (
            A,
            ZoneKind::Deck,
            &[
                50, 40, 34, 23, 21, 20, 28, 54, 38, 52, 22, 4, 59, 39, 29, 51, 49, 17, 18, 55, 60,
                41, 53, 48, 56, 37, 44, 58, 45, 32, 30, 2, 42, 26, 14, 33, 16, 57, 6, 3, 46, 13, 9,
                25, 24, 15,
            ],
        ),
        (A, ZoneKind::Discard, &[]),
        (A, ZoneKind::Hand, &[10, 43, 47, 31, 19, 7, 12]),
        (A, ZoneKind::Prize, &[5, 35, 27, 11, 8, 36]),
        (A, ZoneKind::Resolving, &[]),
        (B, ZoneKind::Active, &[64]),
        (B, ZoneKind::Attached, &[]),
        (B, ZoneKind::Bench, &[66, 62]),
        (
            B,
            ZoneKind::Deck,
            &[
                65, 103, 101, 106, 91, 118, 102, 61, 84, 72, 68, 78, 94, 104, 113, 86, 120, 82, 77,
                110, 100, 116, 80, 117, 93, 119, 108, 81, 95, 67, 99, 71, 69, 88, 83, 96, 79, 89,
                115, 107, 90, 98, 70, 73, 105, 92, 63,
            ],
        ),
        (B, ZoneKind::Discard, &[]),
        (B, ZoneKind::Hand, &[87, 109, 111, 85]),
        (B, ZoneKind::Prize, &[76, 112, 114, 97, 74, 75]),
        (B, ZoneKind::Resolving, &[]),
    ],
};
