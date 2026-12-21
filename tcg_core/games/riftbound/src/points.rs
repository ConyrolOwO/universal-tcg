//! Riftbound's score events and point totals. The caller supplies adjudicated
//! control and replacement policy for the current board.

use std::{fmt, num::NonZeroU32};

use tcg_core::{EntityRef, SeatId, ZoneId};
use tcg_ir::vm::VmIntent;

use crate::scoring::UnitScoringKind;

pub(crate) const VICTORY_SCORE: NonZeroU32 = NonZeroU32::new(8).unwrap();

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BattlefieldScore {
    pub actor: SeatId,
    pub site: ZoneId,
    pub kind: UnitScoringKind,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScorePolicy {
    pub threshold: NonZeroU32,
    pub battlefield_prevented: bool,
    pub point_gain_prevented: bool,
    /// The first applicable replacement in the caller's rules order.
    pub replace_point_with_draw: Option<EntityRef>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BattlefieldOutcome {
    /// This seat already scored this site in the current global turn. No event.
    AlreadyScored,
    /// The BattlefieldScoringPrevented event. It leaves the site available.
    Prevented(BattlefieldScore),
    /// Publish BattlefieldScored before the award. An awarded draw can end
    /// the game before scoring observers run.
    Scored {
        score: BattlefieldScore,
        award: BattlefieldAward,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BattlefieldAward {
    ConquerDraw,
    ReplacementDraw { source: EntityRef },
    Point(PointOutcome),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PointAward {
    pub actor: SeatId,
    pub amount: u32,
    pub reason: PointReason,
    pub site: Option<ZoneId>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PointReason {
    Battlefield(UnitScoringKind),
    CardEffect,
    BeginningStep,
    BurnOut,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PointOutcome {
    Prevented(PointAward),
    Gained { gain: PointAward, total: u32 },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScoreError {
    InvalidSeatCount(u8),
    InvalidSeat(SeatId),
    NoBattlefields,
    UnknownSite(ZoneId),
    DuplicateSite(ZoneId),
    SiteNotControlled { actor: SeatId, site: ZoneId },
    PointOverflow(SeatId),
}

impl fmt::Display for ScoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidSeatCount(count) => write!(f, "invalid score track seat count {count}"),
            Self::InvalidSeat(seat) => write!(f, "seat {seat:?} is outside the score track"),
            Self::NoBattlefields => {
                f.write_str("the score track requires at least one battlefield")
            }
            Self::UnknownSite(site) => {
                write!(f, "{site:?} is not a battlefield on the score track")
            }
            Self::DuplicateSite(site) => write!(f, "battlefield {site:?} is listed twice"),
            Self::SiteNotControlled { actor, site } => {
                write!(f, "{actor:?} does not control battlefield {site:?}")
            }
            Self::PointOverflow(seat) => write!(f, "score for {seat:?} exceeds u32"),
        }
    }
}

impl std::error::Error for ScoreError {}

/// Per-seat current points and the site marks for the current global turn.
/// Uses one bit per battlefield ZoneId and does not allocate on clone or score.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScoreTrack {
    victory_target: NonZeroU32,
    battlefields: u128,
    scored: [u128; SeatId::MAX_SEATS as usize],
    points: [u32; SeatId::MAX_SEATS as usize],
    seat_count: u8,
}

impl ScoreTrack {
    pub fn victory_target(&self) -> u32 {
        self.victory_target.get()
    }

    pub(crate) fn set_victory_target(&mut self, target: NonZeroU32) {
        self.victory_target = target;
    }

    /// Apply points awarded by a resolving effect. The host supplies its current
    /// prevention policy and performs victory cleanup at the enclosing boundary.
    pub fn resolve_points_intent(
        &mut self,
        intent: &VmIntent,
        prevented: bool,
    ) -> Result<Option<PointOutcome>, ScoreError> {
        let VmIntent::AwardPoints { player, count } = *intent else {
            return Ok(None);
        };
        if count == 0 {
            return Ok(None);
        }
        self.gain_points(
            PointAward {
                actor: player,
                amount: count,
                reason: PointReason::CardEffect,
                site: None,
            },
            prevented,
            false,
        )
        .map(Some)
    }

    pub fn new(seat_count: u8, battlefields: &[ZoneId]) -> Result<Self, ScoreError> {
        if !(2..=SeatId::MAX_SEATS).contains(&seat_count) {
            return Err(ScoreError::InvalidSeatCount(seat_count));
        }
        if battlefields.is_empty() {
            return Err(ScoreError::NoBattlefields);
        }
        let mut known = 0;
        for &site in battlefields {
            let bit = site_bit(site)?;
            if known & bit != 0 {
                return Err(ScoreError::DuplicateSite(site));
            }
            known |= bit;
        }
        Ok(Self {
            victory_target: VICTORY_SCORE,
            battlefields: known,
            scored: [0; SeatId::MAX_SEATS as usize],
            points: [0; SeatId::MAX_SEATS as usize],
            seat_count,
        })
    }

    pub(crate) fn add_battlefield(&mut self, site: ZoneId) -> Result<(), ScoreError> {
        let bit = site_bit(site)?;
        if self.battlefields & bit != 0 {
            return Err(ScoreError::DuplicateSite(site));
        }
        self.battlefields |= bit;
        Ok(())
    }

    pub fn start_turn(&mut self) {
        self.scored.fill(0);
    }

    pub fn points(&self, actor: SeatId) -> Result<u32, ScoreError> {
        Ok(self.points[self.seat(actor)?])
    }

    pub fn has_scored(&self, actor: SeatId, site: ZoneId) -> Result<bool, ScoreError> {
        let index = self.seat(actor)?;
        let bit = self.site(site)?;
        Ok(self.scored[index] & bit != 0)
    }

    pub fn score(
        &mut self,
        score: BattlefieldScore,
        controller: Option<SeatId>,
        policy: ScorePolicy,
    ) -> Result<BattlefieldOutcome, ScoreError> {
        let index = self.seat(score.actor)?;
        let bit = self.site(score.site)?;
        if controller != Some(score.actor) {
            return Err(ScoreError::SiteNotControlled {
                actor: score.actor,
                site: score.site,
            });
        }
        if self.scored[index] & bit != 0 {
            return Ok(BattlefieldOutcome::AlreadyScored);
        }
        if policy.battlefield_prevented {
            return Ok(BattlefieldOutcome::Prevented(score));
        }
        let scored = self.scored[index] | bit;
        let award = if score.kind == UnitScoringKind::Conquer
            && self.points[index] >= policy.threshold.get() - 1
            && scored != self.battlefields
        {
            BattlefieldAward::ConquerDraw
        } else if let Some(source) = policy.replace_point_with_draw {
            BattlefieldAward::ReplacementDraw { source }
        } else {
            BattlefieldAward::Point(self.gain_points(
                PointAward {
                    actor: score.actor,
                    amount: 1,
                    reason: PointReason::Battlefield(score.kind),
                    site: Some(score.site),
                },
                policy.point_gain_prevented,
                false,
            )?)
        };
        self.scored[index] = scored;
        Ok(BattlefieldOutcome::Scored { score, award })
    }

    /// Award points from an effect or Burn Out. The caller marks a repeated
    /// Burn Out unpreventable. Victory cleanup runs at its own rules boundary.
    pub fn gain_points(
        &mut self,
        gain: PointAward,
        prevented: bool,
        unpreventable: bool,
    ) -> Result<PointOutcome, ScoreError> {
        let index = self.seat(gain.actor)?;
        if let Some(site) = gain.site {
            self.site(site)?;
        }
        if prevented && !unpreventable {
            return Ok(PointOutcome::Prevented(gain));
        }
        let total = self.points[index]
            .checked_add(gain.amount)
            .ok_or(ScoreError::PointOverflow(gain.actor))?;
        self.points[index] = total;
        Ok(PointOutcome::Gained { gain, total })
    }

    /// Only a unique leader can win at the current effective threshold.
    ///
    /// A Hold step checks after all controlled sites. Other score tasks
    /// check after the score's draw and observer capture, except an immediate
    /// cleanup caused by repeated Burn Out.
    pub fn winner(&self, threshold: NonZeroU32) -> Option<SeatId> {
        let mut maximum = threshold.get();
        let mut leader = None;
        let mut tied = false;
        for (index, &points) in self.points[..usize::from(self.seat_count)]
            .iter()
            .enumerate()
        {
            if points > maximum || (points == maximum && leader.is_none()) {
                maximum = points;
                leader = SeatId::new(index as u8);
                tied = false;
            } else if points == maximum {
                tied = true;
            }
        }
        if tied { None } else { leader }
    }

    fn seat(&self, actor: SeatId) -> Result<usize, ScoreError> {
        (actor.index() < self.seat_count)
            .then_some(usize::from(actor.index()))
            .ok_or(ScoreError::InvalidSeat(actor))
    }

    fn site(&self, site: ZoneId) -> Result<u128, ScoreError> {
        let bit = site_bit(site)?;
        (self.battlefields & bit != 0)
            .then_some(bit)
            .ok_or(ScoreError::UnknownSite(site))
    }
}

fn site_bit(site: ZoneId) -> Result<u128, ScoreError> {
    1_u128
        .checked_shl(u32::from(site.0))
        .ok_or(ScoreError::UnknownSite(site))
}

#[cfg(test)]
mod tests {
    use tcg_core::{EntityId, Incarnation};

    use super::*;

    const A: SeatId = SeatId::new(0).unwrap();
    const B: SeatId = SeatId::new(1).unwrap();
    const C: SeatId = SeatId::new(2).unwrap();
    const NEAR: ZoneId = ZoneId(3);
    const FAR: ZoneId = ZoneId(127);
    const THRESHOLD: NonZeroU32 = NonZeroU32::new(8).unwrap();
    const POLICY: ScorePolicy = ScorePolicy {
        threshold: THRESHOLD,
        battlefield_prevented: false,
        point_gain_prevented: false,
        replace_point_with_draw: None,
    };
    const REPLACEMENT: EntityRef = EntityRef {
        entity: EntityId(10),
        incarnation: Incarnation(2),
    };

    fn event(actor: SeatId, site: ZoneId, kind: UnitScoringKind) -> BattlefieldScore {
        BattlefieldScore { actor, site, kind }
    }

    fn gain(actor: SeatId, amount: u32, reason: PointReason) -> PointAward {
        PointAward {
            actor,
            amount,
            reason,
            site: None,
        }
    }

    #[test]
    fn prevention_of_scoring_differs_from_prevention_of_gaining_a_point() {
        let mut track = ScoreTrack::new(3, &[NEAR, FAR]).unwrap();
        let score = event(A, NEAR, UnitScoringKind::Hold);
        assert_eq!(
            track.score(score, Some(B), POLICY),
            Err(ScoreError::SiteNotControlled {
                actor: A,
                site: NEAR
            })
        );
        assert_eq!(
            track.score(
                score,
                Some(A),
                ScorePolicy {
                    battlefield_prevented: true,
                    ..POLICY
                }
            ),
            Ok(BattlefieldOutcome::Prevented(score))
        );
        assert_eq!(track.has_scored(A, NEAR), Ok(false));
        let point = PointAward {
            actor: A,
            site: Some(NEAR),
            reason: PointReason::Battlefield(UnitScoringKind::Hold),
            amount: 1,
        };
        assert_eq!(
            track.score(
                score,
                Some(A),
                ScorePolicy {
                    point_gain_prevented: true,
                    ..POLICY
                }
            ),
            Ok(BattlefieldOutcome::Scored {
                score,
                award: BattlefieldAward::Point(PointOutcome::Prevented(point))
            })
        );
        assert_eq!(track.has_scored(A, NEAR), Ok(true));
        assert_eq!(track.points(A), Ok(0));
        assert_eq!(
            track.score(score, Some(A), POLICY),
            Ok(BattlefieldOutcome::AlreadyScored)
        );
        assert!(matches!(
            track.score(event(B, NEAR, UnitScoringKind::Conquer), Some(B), POLICY),
            Ok(BattlefieldOutcome::Scored {
                award: BattlefieldAward::Point(PointOutcome::Gained { total: 1, .. }),
                ..
            })
        ));
        track.start_turn();
        assert_eq!(track.has_scored(A, NEAR), Ok(false));
        assert_eq!(track.has_scored(B, NEAR), Ok(false));
        assert_eq!(track.points(B), Ok(1));
    }

    #[test]
    fn last_point_conquer_draw_precedes_a_replacement_and_counts_the_site() {
        let mut track = ScoreTrack::new(2, &[NEAR, FAR]).unwrap();
        track
            .gain_points(gain(A, 7, PointReason::CardEffect), false, false)
            .unwrap();
        let first = event(A, NEAR, UnitScoringKind::Conquer);
        let second = event(A, FAR, UnitScoringKind::Conquer);
        assert_eq!(
            track.score(
                first,
                Some(A),
                ScorePolicy {
                    replace_point_with_draw: Some(REPLACEMENT),
                    point_gain_prevented: true,
                    ..POLICY
                }
            ),
            Ok(BattlefieldOutcome::Scored {
                score: first,
                award: BattlefieldAward::ConquerDraw
            })
        );
        assert_eq!(track.has_scored(A, NEAR), Ok(true));
        assert_eq!(track.points(A), Ok(7));
        assert_eq!(track.winner(THRESHOLD), None);
        assert!(matches!(
            track.score(second, Some(A), POLICY),
            Ok(BattlefieldOutcome::Scored {
                award: BattlefieldAward::Point(PointOutcome::Gained { total: 8, .. }),
                ..
            })
        ));
        assert_eq!(track.winner(THRESHOLD), Some(A));
    }

    #[test]
    fn replacement_draw_keeps_hold_event_and_hold_can_award_the_last_point() {
        let mut track = ScoreTrack::new(2, &[NEAR, FAR]).unwrap();
        track
            .gain_points(gain(A, 7, PointReason::CardEffect), false, false)
            .unwrap();
        let hold = event(A, NEAR, UnitScoringKind::Hold);
        let mut held = track;
        assert_eq!(
            track.score(
                hold,
                Some(A),
                ScorePolicy {
                    replace_point_with_draw: Some(REPLACEMENT),
                    ..POLICY
                }
            ),
            Ok(BattlefieldOutcome::Scored {
                score: hold,
                award: BattlefieldAward::ReplacementDraw {
                    source: REPLACEMENT
                }
            })
        );
        assert_eq!(track.points(A), Ok(7));
        assert_eq!(track.has_scored(A, NEAR), Ok(true));
        assert!(matches!(
            held.score(hold, Some(A), POLICY),
            Ok(BattlefieldOutcome::Scored {
                award: BattlefieldAward::Point(PointOutcome::Gained { total: 8, .. }),
                ..
            })
        ));
        assert_eq!(held.winner(THRESHOLD), Some(A));
        assert_eq!(held.has_scored(A, FAR), Ok(false));
    }

    #[test]
    fn victory_uses_the_unique_maximum_and_the_current_threshold() {
        let mut track = ScoreTrack::new(3, &[NEAR, FAR]).unwrap();
        for seat in [A, B] {
            track
                .gain_points(gain(seat, 8, PointReason::CardEffect), false, false)
                .unwrap();
        }
        assert_eq!(track.winner(THRESHOLD), None);
        track
            .gain_points(gain(C, 10, PointReason::BeginningStep), false, false)
            .unwrap();
        assert_eq!(track.winner(THRESHOLD), Some(C));
        assert_eq!(track.winner(NonZeroU32::new(11).unwrap()), None);
        track
            .gain_points(gain(B, 3, PointReason::CardEffect), false, false)
            .unwrap();
        assert_eq!(track.winner(THRESHOLD), Some(B));
    }

    #[test]
    fn repeated_burnout_bypasses_point_prevention_and_never_marks_a_site() {
        let mut track = ScoreTrack::new(2, &[NEAR, FAR]).unwrap();
        let burnout = gain(B, 1, PointReason::BurnOut);
        assert_eq!(
            track.gain_points(burnout, true, false),
            Ok(PointOutcome::Prevented(burnout))
        );
        assert_eq!(
            track.gain_points(burnout, true, true),
            Ok(PointOutcome::Gained {
                gain: burnout,
                total: 1
            })
        );
        assert_eq!(track.has_scored(B, NEAR), Ok(false));
    }

    #[test]
    fn invalid_operations_do_not_commit_partial_scores_and_track_is_compact() {
        assert_eq!(
            ScoreTrack::new(1, &[NEAR]),
            Err(ScoreError::InvalidSeatCount(1))
        );
        assert_eq!(
            ScoreTrack::new(2, &[NEAR, NEAR]),
            Err(ScoreError::DuplicateSite(NEAR))
        );
        assert_eq!(
            ScoreTrack::new(2, &[ZoneId(128)]),
            Err(ScoreError::UnknownSite(ZoneId(128)))
        );
        let mut track = ScoreTrack::new(2, &[FAR]).unwrap();
        track
            .gain_points(gain(A, u32::MAX, PointReason::CardEffect), false, false)
            .unwrap();
        let prior = track;
        assert_eq!(
            track.score(event(A, FAR, UnitScoringKind::Hold), Some(A), POLICY),
            Err(ScoreError::PointOverflow(A))
        );
        assert_eq!(track, prior);
        assert_eq!(track.points(C), Err(ScoreError::InvalidSeat(C)));
        assert!(size_of::<ScoreTrack>() <= 192);
        assert!(!std::mem::needs_drop::<ScoreTrack>());
    }
}
