//! Protect the signed free-mode choice to return a declared battlefield unit.

use std::num::NonZeroU32;

use tcg_core::{
    EntityRef, SeatId, WorldState,
    choice::ChoiceSchema,
    observation::{ActionSpec, Ballot, ObservationCache},
};
use tcg_ir::vm::{Ballot as VmBallot, ChoiceAnswer, ChoiceKind};
use tcg_pack::ArchivedGamePack;

use crate::priority::{ChainId, Window};

use super::{DeclaredField, TriggerTargetError, TriggerTargetResponse, checked_action};

pub const RETURN_LOCAL_UNIT: u16 = 0x276;
pub const DECLINE_LOCAL_RETURN: u16 = 0x277;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReturnChoiceContext {
    pub item: ChainId,
    pub actor: SeatId,
    pub field: DeclaredField,
    pub unit: EntityRef,
}

#[derive(Clone)]
pub struct ReturnUnitBallot {
    request: NonZeroU32,
    context: ReturnChoiceContext,
    vm_ticket: u64,
    vm_modes: [u32; 2],
    actions: [ActionSpec; 2],
}

impl ReturnUnitBallot {
    /// The trusted host passes the Chain item's declaration alongside the VM
    /// ballot. Other free-mode effects stay on their ordinary choice path.
    pub fn offer(
        pack: &ArchivedGamePack,
        world: &WorldState,
        window: Window,
        context: ReturnChoiceContext,
        vm: &VmBallot,
        request: NonZeroU32,
    ) -> Result<Option<Self>, TriggerTargetError> {
        let ChoiceKind::Modes { candidates } = &vm.request.kind else {
            return Ok(None);
        };
        let Ok(vm_modes) = <[u32; 2]>::try_from(candidates.as_slice()) else {
            return Ok(None);
        };
        let names = vm_modes.map(|mode| pack.strings.get(mode as usize).map(|name| name.as_str()));
        if names != [Some("return_unit"), Some("decline_return_unit")] {
            return Ok(None);
        }
        if window != Window::Resolving(context.item) {
            return Err(TriggerTargetError::WrongWindow);
        }
        if vm.request.player != context.actor {
            return Err(TriggerTargetError::WrongSeat);
        }
        if !current_unit(world, context) {
            return Err(TriggerTargetError::StaleRequest);
        }
        let aux = u16::from(context.field.zone.0);
        Ok(Some(Self {
            request,
            context,
            vm_ticket: vm.ticket,
            vm_modes,
            actions: [
                ActionSpec {
                    kind: RETURN_LOCAL_UNIT,
                    subject: Some(context.unit),
                    aux,
                    ..Default::default()
                },
                ActionSpec {
                    kind: DECLINE_LOCAL_RETURN,
                    aux,
                    ..Default::default()
                },
            ],
        }))
    }

    pub const fn request(&self) -> NonZeroU32 {
        self.request
    }

    pub const fn actor(&self) -> SeatId {
        self.context.actor
    }

    pub fn projection(&self) -> Ballot<'_> {
        Ballot {
            active: self.context.actor,
            schema: ChoiceSchema::Option,
            actions: &self.actions,
        }
    }

    /// Returns the VM's ticket and checked Mode answer; the VM owns the actual
    /// branch and emits the normal `ReturnToOwner` intent on accept.
    pub fn bind(
        &self,
        world: &WorldState,
        window: Window,
        observer: &ObservationCache,
        chooser: SeatId,
        response: TriggerTargetResponse,
    ) -> Result<(u64, ChoiceAnswer), TriggerTargetError> {
        if window != Window::Resolving(self.context.item) {
            return Err(TriggerTargetError::WrongWindow);
        }
        if chooser != self.context.actor || observer.observe_view().viewer != chooser {
            return Err(TriggerTargetError::WrongSeat);
        }
        if response.request != self.request || !current_unit(world, self.context) {
            return Err(TriggerTargetError::StaleRequest);
        }
        checked_action(world, observer, &self.actions, response.option)?;
        Ok((
            self.vm_ticket,
            ChoiceAnswer::Mode(self.vm_modes[usize::from(response.option)]),
        ))
    }
}

fn current_unit(world: &WorldState, context: ReturnChoiceContext) -> bool {
    world.resolve_entity(context.field.anchor).is_some()
        && world.resolve_entity(context.unit).is_some()
        && world
            .locate(context.unit.entity)
            .is_some_and(|location| location.zone == context.field.zone)
}
