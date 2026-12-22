//! 1v1 Riftbound timing and Chain handoffs. The host supplies effective timing
//! after rule modifications and executes declarations, cleanup and combat.

use std::fmt;

use tcg_core::{SeatId, ZoneId};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Timing {
    Main,
    Action,
    Reaction,
    Resource,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResourcePasses {
    /// A rune action or a resetting resource Gear activation such as Seal or Gold.
    Reset,
    /// An immediate Add that leaves the current pass count intact.
    Preserve,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct ChainId(u32);

impl ChainId {
    /// Rebind an ID already validated by a chain declaration.
    pub(crate) const fn from_declaration(value: u32) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ChainEntry<T> {
    pub id: ChainId,
    pub controller: SeatId,
    pub payload: T,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Showdown {
    pub battlefield: ZoneId,
    pub attacker: SeatId,
    pub focus: Option<SeatId>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Window {
    Main(SeatId),
    ShowdownFocus(SeatId),
    /// The V136 combat priority window over a pending attack ability.
    ShowdownPriority(SeatId),
    SpellPriority(SeatId),
    ReadyToResolve(ChainId),
    Resolving(ChainId),
    CleaningUp(ChainId),
    PlacingTriggers,
    ResolveShowdownAttack,
    FinishShowdown,
    BetweenTurns,
    Ended,
}

impl Window {
    pub const fn seat(self) -> Option<SeatId> {
        match self {
            Self::Main(seat)
            | Self::ShowdownFocus(seat)
            | Self::ShowdownPriority(seat)
            | Self::SpellPriority(seat) => Some(seat),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PriorityError {
    InvalidSeat(SeatId),
    WrongSeat { expected: SeatId, actual: SeatId },
    WrongWindow(Window),
    IllegalTiming(Timing),
    WrongItem(ChainId),
    SequenceExhausted,
}

impl fmt::Display for PriorityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSeat(seat) => write!(f, "invalid 1v1 seat {}", seat.index()),
            Self::WrongSeat { expected, actual } => {
                write!(
                    f,
                    "seat {} has priority, got {}",
                    expected.index(),
                    actual.index()
                )
            }
            Self::WrongWindow(window) => write!(f, "action is unavailable in {window:?}"),
            Self::IllegalTiming(timing) => write!(f, "illegal {timing:?} timing"),
            Self::WrongItem(id) => write!(f, "chain item {} is unavailable", id.get()),
            Self::SequenceExhausted => f.write_str("chain item IDs exhausted"),
        }
    }
}

impl std::error::Error for PriorityError {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ChainOrigin {
    Main,
    ShowdownFocus,
    ShowdownPriority,
    Trigger { window: Window, passes: u8 },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Priority<T> {
    active: SeatId,
    window: Window,
    showdown: Option<Showdown>,
    items: Vec<ChainEntry<T>>,
    origin: Option<ChainOrigin>,
    passes: u8,
    sequence: u32,
}

impl<T> Priority<T> {
    pub fn new(active: SeatId) -> Result<Self, PriorityError> {
        check_seat(active)?;
        Ok(Self {
            active,
            window: Window::Main(active),
            showdown: None,
            items: Vec::new(),
            origin: None,
            passes: 0,
            sequence: 0,
        })
    }

    pub const fn window(&self) -> Window {
        self.window
    }

    pub const fn active(&self) -> SeatId {
        self.active
    }

    pub const fn showdown(&self) -> Option<Showdown> {
        self.showdown
    }

    pub const fn consecutive_passes(&self) -> u8 {
        self.passes
    }

    /// Chain entries in order of announcement, with the next item at the end.
    pub fn chain(&self) -> &[ChainEntry<T>] {
        &self.items
    }

    pub(crate) fn resolving_lower_mut(&mut self, id: ChainId) -> Option<&mut ChainEntry<T>> {
        let Window::Resolving(top) = self.window else {
            return None;
        };
        self.items
            .iter_mut()
            .find(|entry| entry.id == id && id < top)
    }

    pub(crate) fn last_payload_mut(&mut self, id: ChainId) -> Option<&mut T> {
        self.items
            .last_mut()
            .filter(|entry| entry.id == id)
            .map(|entry| &mut entry.payload)
    }

    /// Checks the window and controller only. Card conditions, target choices
    /// and payment belong to the host and must succeed before commitment.
    pub fn allows(&self, seat: SeatId, timing: Timing) -> bool {
        self.check_timing(seat, timing).is_ok()
    }

    pub fn open_showdown(
        &mut self,
        battlefield: ZoneId,
        attacker: SeatId,
        has_pending_attack: bool,
    ) -> Result<(), PriorityError> {
        check_seat(attacker)?;
        if !matches!(self.window, Window::Main(_)) {
            return Err(PriorityError::WrongWindow(self.window));
        }
        self.start_showdown(battlefield, attacker, has_pending_attack);
        Ok(())
    }

    pub(crate) fn open_turn_step_showdown(
        &mut self,
        battlefield: ZoneId,
        attacker: SeatId,
        has_pending_attack: bool,
    ) -> Result<(), PriorityError> {
        check_seat(attacker)?;
        if self.window != Window::BetweenTurns {
            return Err(PriorityError::WrongWindow(self.window));
        }
        self.start_showdown(battlefield, attacker, has_pending_attack);
        Ok(())
    }

    fn start_showdown(&mut self, battlefield: ZoneId, attacker: SeatId, has_pending_attack: bool) {
        self.showdown = Some(Showdown {
            battlefield,
            attacker,
            focus: Some(attacker),
        });
        self.open(if has_pending_attack {
            Window::ShowdownPriority(attacker)
        } else {
            Window::ShowdownFocus(attacker)
        });
    }

    /// Record an announced and paid Chain action. The announcer has priority
    /// again immediately and can play a Reaction above their own action.
    pub fn announce(
        &mut self,
        seat: SeatId,
        timing: Timing,
        payload: T,
    ) -> Result<ChainId, PriorityError> {
        self.check_announcement(seat, timing)?;
        let origin = match self.window {
            Window::Main(_) => Some(ChainOrigin::Main),
            Window::ShowdownFocus(_) => Some(ChainOrigin::ShowdownFocus),
            Window::ShowdownPriority(_) => Some(ChainOrigin::ShowdownPriority),
            Window::SpellPriority(_) => None,
            _ => unreachable!("timing requires an open window"),
        };
        let id = self.push(seat, payload)?;
        if let Some(origin) = origin {
            self.origin = Some(origin);
        }
        self.open(Window::SpellPriority(seat));
        Ok(id)
    }

    /// Validate the subsequent insertion before committing its payment.
    pub fn check_announcement(&self, seat: SeatId, timing: Timing) -> Result<(), PriorityError> {
        self.check_timing(seat, timing)?;
        if timing == Timing::Resource {
            return Err(PriorityError::IllegalTiming(timing));
        }
        self.sequence
            .checked_add(1)
            .ok_or(PriorityError::SequenceExhausted)?;
        Ok(())
    }

    /// Queue a paid action whose native timing has no initial response window.
    pub fn announce_immediate(
        &mut self,
        seat: SeatId,
        timing: Timing,
        payload: T,
    ) -> Result<ChainId, PriorityError> {
        let id = self.announce(seat, timing, payload)?;
        self.open(Window::ReadyToResolve(id));
        Ok(id)
    }

    /// Record a successful immediate resource action without adding a Chain
    /// entry, transferring priority or moving Focus.
    pub fn resource_committed(
        &mut self,
        seat: SeatId,
        passes: ResourcePasses,
    ) -> Result<(), PriorityError> {
        self.check_timing(seat, Timing::Resource)?;
        if passes == ResourcePasses::Reset {
            self.passes = 0;
        }
        Ok(())
    }

    pub fn pass(&mut self, seat: SeatId) -> Result<Window, PriorityError> {
        self.check_priority(seat)?;
        let other = opponent(seat);
        let second = self.passes == 1;
        self.window = match (self.window, second) {
            (Window::ShowdownFocus(_), false) => {
                self.focus_showdown().focus = Some(other);
                Window::ShowdownFocus(other)
            }
            (Window::ShowdownFocus(_), true) => {
                self.focus_showdown().focus = None;
                Window::FinishShowdown
            }
            (Window::ShowdownPriority(_), false) => Window::ShowdownPriority(other),
            (Window::ShowdownPriority(_), true) => Window::ResolveShowdownAttack,
            (Window::SpellPriority(_), false) => Window::SpellPriority(other),
            (Window::SpellPriority(_), true) => {
                Window::ReadyToResolve(self.items.last().expect("open Chain has an item").id)
            }
            _ => return Err(PriorityError::WrongWindow(self.window)),
        };
        self.passes = if self.window == Window::ResolveShowdownAttack {
            0
        } else {
            self.passes + 1
        };
        Ok(self.window)
    }

    /// Start only the item unlocked by the last pair of passes.
    pub fn begin_resolution(&mut self, id: ChainId) -> Result<&ChainEntry<T>, PriorityError> {
        self.check_resolution(Window::ReadyToResolve(id), id)?;
        self.window = Window::Resolving(id);
        Ok(self.items.last().expect("resolving Chain has an item"))
    }

    /// A resolving effect may remove a declared lower item such as a spell it
    /// counters. The host handles effect legality and that item's destination.
    pub fn remove_lower(&mut self, id: ChainId) -> Result<ChainEntry<T>, PriorityError> {
        let Window::Resolving(resolving) = self.window else {
            return Err(PriorityError::WrongWindow(self.window));
        };
        let Some(index) = self
            .items
            .iter()
            .position(|item| item.id == id && id != resolving)
        else {
            return Err(PriorityError::WrongItem(id));
        };
        Ok(self.items.remove(index))
    }

    pub fn finish_resolution(&mut self, id: ChainId) -> Result<ChainEntry<T>, PriorityError> {
        self.check_resolution(Window::Resolving(id), id)?;
        self.window = Window::CleaningUp(id);
        Ok(self.items.pop().expect("resolving Chain has an item"))
    }

    /// Call after all world cleanup if no triggers need placement. If triggers
    /// were captured, enter trigger placement while still cleaning this item.
    pub fn finish_cleanup(&mut self, id: ChainId) -> Result<Window, PriorityError> {
        self.check_resolution(Window::CleaningUp(id), id)?;
        Ok(self.return_priority())
    }

    /// Start a rule-queued child after the current item's cleanup.
    /// The original Chain and its return window stay suspended below it.
    pub fn resolve_queued_after_cleanup(
        &mut self,
        origin: ChainId,
        controller: SeatId,
        child: T,
    ) -> Result<ChainId, PriorityError> {
        self.check_resolution(Window::CleaningUp(origin), origin)?;
        check_seat(controller)?;
        let id = self.push(controller, child)?;
        self.open(Window::ReadyToResolve(id));
        Ok(id)
    }

    pub(crate) fn check_instructed_announcement(
        &self,
        parent: ChainId,
        actor: SeatId,
    ) -> Result<(), PriorityError> {
        self.check_resolution(Window::CleaningUp(parent), parent)?;
        check_seat(actor)?;
        self.sequence
            .checked_add(1)
            .ok_or(PriorityError::SequenceExhausted)?;
        Ok(())
    }

    /// A spell staged by the just-resolved rule instruction still opens responses.
    pub(crate) fn announce_instructed_spell(
        &mut self,
        parent: ChainId,
        actor: SeatId,
        spell: T,
    ) -> Result<ChainId, PriorityError> {
        self.check_instructed_announcement(parent, actor)?;
        let id = self.push(actor, spell)?;
        self.open(Window::SpellPriority(actor));
        Ok(id)
    }

    /// Keep settling a batch of instructed plays before the first response window.
    pub(crate) fn continue_instructed_batch(&mut self, parent: ChainId) {
        debug_assert!(matches!(self.window, Window::SpellPriority(_)));
        self.open(Window::CleaningUp(parent));
    }

    /// Freeze priority while the host orders, targets and pays for captured
    /// triggers. A standalone trigger Chain saves its exact return window.
    pub fn begin_trigger_placement(&mut self) -> Result<(), PriorityError> {
        match self.window {
            Window::Main(_)
            | Window::ShowdownFocus(_)
            | Window::ShowdownPriority(_)
            | Window::ResolveShowdownAttack
            | Window::FinishShowdown
            | Window::BetweenTurns => {
                self.origin = Some(ChainOrigin::Trigger {
                    window: self.window,
                    passes: self.passes,
                });
            }
            Window::SpellPriority(_) | Window::CleaningUp(_) => {}
            _ => return Err(PriorityError::WrongWindow(self.window)),
        }
        self.open(Window::PlacingTriggers);
        Ok(())
    }

    pub fn place_trigger(
        &mut self,
        controller: SeatId,
        payload: T,
    ) -> Result<ChainId, PriorityError> {
        self.check_trigger_placement(controller)?;
        self.push(controller, payload)
    }

    pub(crate) fn check_trigger_placement(&self, controller: SeatId) -> Result<(), PriorityError> {
        check_seat(controller)?;
        if self.window != Window::PlacingTriggers {
            return Err(PriorityError::WrongWindow(self.window));
        }
        self.sequence
            .checked_add(1)
            .ok_or(PriorityError::SequenceExhausted)?;
        Ok(())
    }

    pub fn finish_trigger_placement(&mut self) -> Result<Window, PriorityError> {
        if self.window != Window::PlacingTriggers {
            return Err(PriorityError::WrongWindow(self.window));
        }
        Ok(self.return_priority())
    }

    /// The host has finished one attack ability and its cleanup. Additional
    /// pending attacks offer priority to the attacker. The last reopens Focus.
    pub fn finish_showdown_attack(&mut self, more: bool) -> Result<Window, PriorityError> {
        if self.window != Window::ResolveShowdownAttack {
            return Err(PriorityError::WrongWindow(self.window));
        }
        let showdown = self.focus_showdown();
        let next = if more {
            Window::ShowdownPriority(showdown.attacker)
        } else {
            Window::ShowdownFocus(showdown.focus.expect("attack preserves Focus"))
        };
        self.open(next);
        Ok(self.window)
    }

    pub fn finish_showdown(&mut self) -> Result<(), PriorityError> {
        self.close_showdown(Window::Main(self.active))
    }

    pub(crate) fn finish_turn_step_showdown(&mut self) -> Result<(), PriorityError> {
        self.close_showdown(Window::BetweenTurns)
    }

    fn close_showdown(&mut self, next: Window) -> Result<(), PriorityError> {
        if self.window != Window::FinishShowdown {
            return Err(PriorityError::WrongWindow(self.window));
        }
        self.showdown = None;
        self.open(next);
        Ok(())
    }

    pub fn finish_main(&mut self, seat: SeatId) -> Result<(), PriorityError> {
        self.check_timing(seat, Timing::Main)?;
        self.open(Window::BetweenTurns);
        Ok(())
    }

    /// Set the active player while beginning-of-turn effects run. Repeating a
    /// seat is legal when the host has granted an extra turn.
    pub fn begin_turn(&mut self, active: SeatId) -> Result<(), PriorityError> {
        check_seat(active)?;
        if self.window != Window::BetweenTurns {
            return Err(PriorityError::WrongWindow(self.window));
        }
        self.active = active;
        Ok(())
    }

    pub fn enter_main(&mut self) -> Result<(), PriorityError> {
        if self.window != Window::BetweenTurns {
            return Err(PriorityError::WrongWindow(self.window));
        }
        self.open(Window::Main(self.active));
        Ok(())
    }

    pub fn end_match(&mut self) {
        self.open(Window::Ended);
        self.showdown = None;
        self.origin = None;
        self.items.clear();
    }

    fn check_priority(&self, actual: SeatId) -> Result<(), PriorityError> {
        check_seat(actual)?;
        match self.window.seat() {
            Some(expected) if actual == expected => Ok(()),
            Some(expected) => Err(PriorityError::WrongSeat { expected, actual }),
            None => Err(PriorityError::WrongWindow(self.window)),
        }
    }

    fn check_timing(&self, seat: SeatId, timing: Timing) -> Result<(), PriorityError> {
        self.check_priority(seat)?;
        match (self.window, timing) {
            (Window::Main(_), _)
            | (Window::ShowdownFocus(_), Timing::Action | Timing::Reaction | Timing::Resource)
            | (
                Window::ShowdownPriority(_) | Window::SpellPriority(_),
                Timing::Reaction | Timing::Resource,
            ) => Ok(()),
            _ => Err(PriorityError::IllegalTiming(timing)),
        }
    }

    fn check_resolution(&self, expected: Window, id: ChainId) -> Result<(), PriorityError> {
        if self.window == expected {
            return Ok(());
        }
        match (self.window, expected) {
            (Window::ReadyToResolve(_), Window::ReadyToResolve(_))
            | (Window::Resolving(_), Window::Resolving(_))
            | (Window::CleaningUp(_), Window::CleaningUp(_)) => Err(PriorityError::WrongItem(id)),
            _ => Err(PriorityError::WrongWindow(self.window)),
        }
    }

    fn focus_showdown(&mut self) -> &mut Showdown {
        self.showdown
            .as_mut()
            .expect("showdown window has a showdown")
    }

    fn open(&mut self, window: Window) {
        self.window = window;
        self.passes = 0;
    }

    fn push(&mut self, controller: SeatId, payload: T) -> Result<ChainId, PriorityError> {
        self.sequence = self
            .sequence
            .checked_add(1)
            .ok_or(PriorityError::SequenceExhausted)?;
        let id = ChainId(self.sequence);
        self.items.push(ChainEntry {
            id,
            controller,
            payload,
        });
        Ok(id)
    }

    fn return_priority(&mut self) -> Window {
        if let Some(top) = self.items.last() {
            self.open(Window::SpellPriority(top.controller));
            return self.window;
        }
        match self.origin.take().expect("open Chain has a return window") {
            ChainOrigin::Main => self.open(Window::Main(self.active)),
            ChainOrigin::ShowdownFocus => {
                let showdown = self.focus_showdown();
                let focus = opponent(showdown.focus.expect("Chain preserves its original Focus"));
                showdown.focus = Some(focus);
                self.open(Window::ShowdownFocus(focus));
            }
            ChainOrigin::ShowdownPriority => {
                let attacker = self.focus_showdown().attacker;
                self.open(Window::ShowdownPriority(attacker));
            }
            ChainOrigin::Trigger { window, passes } => {
                self.window = window;
                self.passes = passes;
            }
        }
        self.window
    }
}

fn check_seat(seat: SeatId) -> Result<(), PriorityError> {
    if seat.index() < 2 {
        Ok(())
    } else {
        Err(PriorityError::InvalidSeat(seat))
    }
}

fn opponent(seat: SeatId) -> SeatId {
    SeatId::new(seat.index() ^ 1).expect("valid 1v1 opponent")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seats() -> [SeatId; 2] {
        [SeatId::new(0).unwrap(), SeatId::new(1).unwrap()]
    }

    #[test]
    fn resolves_one_item_and_returns_priority_to_the_lower_controller() {
        let [a, b] = seats();
        let mut state = Priority::new(a).unwrap();
        state.open_showdown(ZoneId(2), a, false).unwrap();
        assert!(!state.allows(a, Timing::Main));
        assert!(!state.allows(b, Timing::Reaction));
        let lower = state.announce(a, Timing::Action, 1).unwrap();
        assert_eq!(state.window(), Window::SpellPriority(a));
        assert!(!state.allows(a, Timing::Action));
        assert_eq!(state.pass(a), Ok(Window::SpellPriority(b)));
        let upper = state.announce(b, Timing::Reaction, 2).unwrap();
        assert_eq!(state.consecutive_passes(), 0);
        assert_eq!(state.showdown().unwrap().focus, Some(a));
        assert_eq!(state.pass(b), Ok(Window::SpellPriority(a)));
        assert_eq!(state.pass(a), Ok(Window::ReadyToResolve(upper)));
        let before = state.clone();
        assert_eq!(
            state.begin_resolution(lower),
            Err(PriorityError::WrongItem(lower))
        );
        assert!(state.pass(b).is_err());
        assert_eq!(state, before);
        assert_eq!(state.begin_resolution(upper).unwrap().payload, 2);
        assert!(state.announce(b, Timing::Reaction, 3).is_err());
        assert_eq!(state.finish_resolution(upper).unwrap().id, upper);
        assert_eq!(state.window(), Window::CleaningUp(upper));
        assert_eq!(state.finish_cleanup(upper), Ok(Window::SpellPriority(a)));
        assert_eq!(state.consecutive_passes(), 0);
        assert_eq!(state.chain()[0].id, lower);
        assert_eq!(state.pass(a), Ok(Window::SpellPriority(b)));
        assert_eq!(state.pass(b), Ok(Window::ReadyToResolve(lower)));
        state.begin_resolution(lower).unwrap();
        state.finish_resolution(lower).unwrap();
        assert_eq!(state.finish_cleanup(lower), Ok(Window::ShowdownFocus(b)));
        assert_eq!(state.showdown().unwrap().focus, Some(b));
        assert_eq!(state.consecutive_passes(), 0);
    }

    #[test]
    fn queued_children_resolve_in_cleanup_before_lower_chain_priority() {
        let [a, b] = seats();
        let mut state = Priority::new(a).unwrap();
        let lower = state.announce(a, Timing::Main, "lower").unwrap();
        assert_eq!(state.pass(a), Ok(Window::SpellPriority(b)));
        let producer = state.announce(b, Timing::Reaction, "producer").unwrap();
        assert_eq!(state.pass(b), Ok(Window::SpellPriority(a)));
        assert_eq!(state.pass(a), Ok(Window::ReadyToResolve(producer)));
        state.begin_resolution(producer).unwrap();
        assert!(
            state
                .resolve_queued_after_cleanup(producer, b, "early")
                .is_err()
        );
        state.finish_resolution(producer).unwrap();

        let first = state
            .resolve_queued_after_cleanup(producer, b, "first")
            .unwrap();
        assert_eq!(state.window(), Window::ReadyToResolve(first));
        assert_eq!(
            state.pass(a),
            Err(PriorityError::WrongWindow(Window::ReadyToResolve(first)))
        );
        assert_eq!(state.begin_resolution(first).unwrap().payload, "first");
        state.finish_resolution(first).unwrap();
        assert_eq!(
            state.resolve_queued_after_cleanup(producer, b, "stale"),
            Err(PriorityError::WrongItem(producer))
        );
        let second = state
            .resolve_queued_after_cleanup(first, b, "second")
            .unwrap();
        assert_eq!(state.begin_resolution(second).unwrap().payload, "second");
        state.finish_resolution(second).unwrap();
        assert_eq!(state.finish_cleanup(second), Ok(Window::SpellPriority(a)));
        assert_eq!(state.chain().len(), 1);
        assert_eq!(state.chain()[0].id, lower);
    }

    #[test]
    fn resource_activation_keeps_the_window_and_can_interrupt_passes() {
        let [a, b] = seats();
        let mut state = Priority::new(a).unwrap();
        state.open_showdown(ZoneId(3), b, false).unwrap();
        assert_eq!(state.pass(b), Ok(Window::ShowdownFocus(a)));
        assert!(state.resource_committed(b, ResourcePasses::Reset).is_err());
        assert_eq!(state.consecutive_passes(), 1);
        state
            .resource_committed(a, ResourcePasses::Preserve)
            .unwrap();
        assert_eq!(state.consecutive_passes(), 1);
        state.resource_committed(a, ResourcePasses::Reset).unwrap();
        assert_eq!(state.consecutive_passes(), 0);
        assert_eq!(state.pass(a), Ok(Window::ShowdownFocus(b)));
        let spell = state.announce(b, Timing::Action, ()).unwrap();
        assert_eq!(state.pass(b), Ok(Window::SpellPriority(a)));
        state.resource_committed(a, ResourcePasses::Reset).unwrap();
        assert_eq!(
            state.chain().iter().map(|item| item.id).collect::<Vec<_>>(),
            [spell]
        );
        assert_eq!(state.showdown().unwrap().focus, Some(b));
        assert_eq!(state.pass(a), Ok(Window::SpellPriority(b)));
        assert_eq!(state.pass(b), Ok(Window::ReadyToResolve(spell)));
        state.begin_resolution(spell).unwrap();
        state.finish_resolution(spell).unwrap();
        assert_eq!(state.finish_cleanup(spell), Ok(Window::ShowdownFocus(a)));
        assert_eq!(state.pass(a), Ok(Window::ShowdownFocus(b)));
        assert_eq!(state.pass(b), Ok(Window::FinishShowdown));
        assert_eq!(state.showdown().unwrap().focus, None);
        state.finish_showdown().unwrap();
        assert_eq!(state.window(), Window::Main(a));
    }

    #[test]
    fn attack_priority_and_standalone_triggers_return_without_rotating_focus() {
        let [a, b] = seats();
        let mut state = Priority::new(a).unwrap();
        state.open_showdown(ZoneId(2), a, true).unwrap();
        assert_eq!(state.pass(a), Ok(Window::ShowdownPriority(b)));
        assert!(!state.allows(b, Timing::Action));
        let reaction = state.announce(b, Timing::Reaction, 1).unwrap();
        state.pass(b).unwrap();
        state.pass(a).unwrap();
        state.begin_resolution(reaction).unwrap();
        state.finish_resolution(reaction).unwrap();
        assert_eq!(
            state.finish_cleanup(reaction),
            Ok(Window::ShowdownPriority(a))
        );
        assert_eq!(state.consecutive_passes(), 0);
        assert_eq!(state.pass(a), Ok(Window::ShowdownPriority(b)));
        assert_eq!(state.pass(b), Ok(Window::ResolveShowdownAttack));
        assert_eq!(
            state.finish_showdown_attack(true),
            Ok(Window::ShowdownPriority(a))
        );
        state.pass(a).unwrap();
        state.pass(b).unwrap();
        assert_eq!(
            state.finish_showdown_attack(false),
            Ok(Window::ShowdownFocus(a))
        );
        assert_eq!(state.pass(a), Ok(Window::ShowdownFocus(b)));
        state.begin_trigger_placement().unwrap();
        assert!(!state.allows(b, Timing::Reaction));
        let lower = state.place_trigger(a, 2).unwrap();
        let upper = state.place_trigger(b, 3).unwrap();
        assert!(reaction < lower && lower < upper);
        assert_eq!(
            state.finish_trigger_placement(),
            Ok(Window::SpellPriority(b))
        );
        state.pass(b).unwrap();
        state.pass(a).unwrap();
        state.begin_resolution(upper).unwrap();
        state.finish_resolution(upper).unwrap();
        assert_eq!(state.finish_cleanup(upper), Ok(Window::SpellPriority(a)));
        state.pass(a).unwrap();
        state.pass(b).unwrap();
        state.begin_resolution(lower).unwrap();
        state.finish_resolution(lower).unwrap();
        assert_eq!(state.finish_cleanup(lower), Ok(Window::ShowdownFocus(b)));
        assert_eq!(state.consecutive_passes(), 1);
        assert_eq!(state.showdown().unwrap().focus, Some(b));
    }

    #[test]
    fn cleanup_places_new_triggers_before_reopening_and_counters_keep_ids_stable() {
        let [a, b] = seats();
        let mut state = Priority::new(a).unwrap();
        let bottom = state.announce(a, Timing::Main, 1).unwrap();
        let countered = state.announce(a, Timing::Reaction, 2).unwrap();
        state.pass(a).unwrap();
        let top = state.announce(b, Timing::Reaction, 3).unwrap();
        state.pass(b).unwrap();
        state.pass(a).unwrap();
        state.begin_resolution(top).unwrap();
        assert_eq!(state.remove_lower(top), Err(PriorityError::WrongItem(top)));
        assert_eq!(state.remove_lower(countered).unwrap().payload, 2);
        state.finish_resolution(top).unwrap();
        state.begin_trigger_placement().unwrap();
        let captured = state.place_trigger(b, 4).unwrap();
        assert_eq!(
            state.chain().iter().map(|item| item.id).collect::<Vec<_>>(),
            [bottom, captured]
        );
        assert_eq!(
            state.finish_trigger_placement(),
            Ok(Window::SpellPriority(b))
        );
        state.pass(b).unwrap();
        state.pass(a).unwrap();
        state.begin_resolution(captured).unwrap();
        state.finish_resolution(captured).unwrap();
        state.begin_trigger_placement().unwrap();
        assert_eq!(
            state.finish_trigger_placement(),
            Ok(Window::SpellPriority(a))
        );
        state.pass(a).unwrap();
        state.pass(b).unwrap();
        state.begin_resolution(bottom).unwrap();
        state.finish_resolution(bottom).unwrap();
        assert_eq!(state.finish_cleanup(bottom), Ok(Window::Main(a)));
    }
}
