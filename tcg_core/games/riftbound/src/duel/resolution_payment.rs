//! Variable costs within an instruction are quoted on resolution, after responses.
use super::*;
use crate::resources::{BoxCost, PowerRequirement, RuneDomain};
use tcg_ir::vm::{ChoiceKind, ChoiceRequest};

const TAG: &[u8; 4] = b"payX";
pub(super) const AMOUNT: u32 = 1 << 31;
const WIDTH: u32 = 64;

pub(super) fn is_amount(payload: ResumePayload) -> bool {
    payload.0.starts_with(TAG)
}

fn page(actor: SeatId, first: u32, last: u32) -> HostStep<VmOutcome> {
    let mut payload = ResumePayload([0; 64]);
    payload.0[..4].copy_from_slice(TAG);
    payload.0[4..8].copy_from_slice(&first.to_le_bytes());
    payload.0[8..12].copy_from_slice(&last.to_le_bytes());
    let size = (last - first + 1).div_ceil(WIDTH);
    let candidates = (0..=(last - first) / size)
        .map(|i| AMOUNT | if size == 1 { (first + i) & 0xffff } else { i })
        .collect();
    HostStep::NeedChoice {
        request: ChoiceRequest {
            player: actor,
            kind: ChoiceKind::Modes { candidates },
        },
        payload,
    }
}

// A paid move instructed by another effect can be declined without cancelling
// that effect's remaining instructions (CR 204.4.c). No priority window opens.
pub(super) const MOVE_FEE: ResumePayload = ResumePayload([b'G'; 64]);

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn offer_relocation(
        &mut self,
        origin: Origin,
        routes: impl IntoIterator<Item = VmMoveRoute>,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        let (moves, charge) = self
            .relocation_plan(origin.actor, routes)
            .map_err(|e| VmError::HostFailure(e.to_string()))?;
        if charge.free() {
            return self
                .commit_relocations(origin.actor, moves, charge)
                .map(HostStep::Complete)
                .map_err(|e| VmError::HostFailure(e.to_string()));
        }
        if self.quote_move_charge(origin.actor, charge).is_none() {
            return Ok(HostStep::Complete(applied(0, None)));
        }
        self.pending_move_fee = Some((
            origin,
            moves
                .into_iter()
                .map(|m| VmMoveRoute {
                    entity: m.before.entity,
                    destination: m.destination,
                })
                .collect(),
        ));
        Ok(HostStep::NeedChoice {
            request: ChoiceRequest {
                player: origin.actor,
                kind: ChoiceKind::Modes {
                    candidates: vec![0, 1],
                },
            },
            payload: MOVE_FEE,
        })
    }

    pub(super) fn resolve_move_fee(
        &mut self,
        origin: Origin,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        let ChoiceAnswer::Mode(mode @ (0 | 1)) = answer else {
            return Err(VmError::InvalidChoice);
        };
        if self
            .pending_move_fee
            .as_ref()
            .is_none_or(|(who, _)| *who != origin)
        {
            return Err(VmError::InvalidChoice);
        }
        let (_, routes) = self.pending_move_fee.take().ok_or(VmError::InvalidChoice)?;
        if *mode == 1 {
            return Ok(HostStep::Complete(applied(0, None)));
        }
        self.relocate_units(origin.actor, routes)
            .map(HostStep::Complete)
            .map_err(|e| VmError::HostFailure(e.to_string()))
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn resolving_price(
        &self,
        actor: SeatId,
        amount: u32,
    ) -> Option<tcg_core::play::CostBundle> {
        self.rules.runes.quote_box(
            self.world(),
            &self.resources,
            actor,
            &BoxCost {
                energy: 0,
                power: PowerRequirement::OneOf {
                    amount,
                    domains: crate::resources::DomainList::ALL,
                },
            },
        )
    }

    pub(super) fn begin_resolution_payment(
        &self,
        origin: Origin,
        resources: &[u32],
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        let domains = RuneDomain::ALL.map(|d| u32::from(self.rules.runes.power(d).0));
        if resources.len() != domains.len() || !domains.iter().all(|id| resources.contains(id)) {
            return Err(VmError::Malformed("unsupported resolving resource set"));
        }
        // Grow the upper bound only for large pools, keeping normal ballots small.
        let mut low = 0;
        let mut high = WIDTH;
        while self.resolving_price(origin.actor, high).is_some() {
            low = high;
            if high == i32::MAX as u32 {
                break;
            }
            high = (high * 2).min(i32::MAX as u32);
        }
        while high > low + 1 {
            let mid = low + (high - low) / 2;
            if self.resolving_price(origin.actor, mid).is_some() {
                low = mid;
            } else {
                high = mid;
            }
        }
        Ok(page(origin.actor, 0, low))
    }

    pub(super) fn resume_resolution_payment(
        &mut self,
        origin: Origin,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        let ChoiceAnswer::Mode(mode) = *answer else {
            return Err(VmError::InvalidChoice);
        };
        let first = u32::from_le_bytes(payload.0[4..8].try_into().unwrap());
        let last = u32::from_le_bytes(payload.0[8..12].try_into().unwrap());
        let size = (last - first + 1).div_ceil(WIDTH);
        let selected = mode & !AMOUNT;
        if mode & AMOUNT == 0 || selected > u32::from(u16::MAX) {
            return Err(VmError::InvalidChoice);
        }
        let index = if size == 1 {
            selected.wrapping_sub(first) & 0xffff
        } else {
            selected
        };
        if index > (last - first) / size {
            return Err(VmError::InvalidChoice);
        }
        let amount = first + index * size;
        if size > 1 {
            return Ok(page(origin.actor, amount, last.min(amount + size - 1)));
        }
        if amount > 0 {
            let cost = self
                .resolving_price(origin.actor, amount)
                .ok_or(VmError::InvalidChoice)?;
            self.rules
                .runes
                .pay_trigger_cost(
                    &mut self.entry.world,
                    &mut self.resources,
                    origin.actor,
                    origin.source,
                    &cost,
                )
                .map_err(|e| VmError::HostFailure(e.to_string()))?;
            self.capture_recycled_runes()
                .map_err(|e| VmError::HostFailure(e.to_string()))?;
        }
        Ok(HostStep::Complete(applied(amount as i32, None)))
    }
}
