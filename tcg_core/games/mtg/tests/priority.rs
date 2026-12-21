use tcg_core::SeatId;
use tcg_mtg::priority::{
    Action, ManaError, Pass, Priority, PriorityError, StackKind, State, TriggerCondition,
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const C: SeatId = SeatId::new(2).unwrap();

#[test]
fn single_top_item_resolves_then_active_player_gets_fresh_priority() {
    let mut priority = Priority::new(3, A).unwrap();
    assert_eq!(priority.state(), State::CheckStateBasedActions);
    priority.state_based_actions_checked(false).unwrap();
    let bottom = priority.act(A, Action::Cast("spell")).unwrap().unwrap();
    priority.state_based_actions_checked(false).unwrap();
    assert_eq!(priority.pass(A).unwrap(), Pass::NextPlayer(B));
    let top = priority
        .act(B, Action::Activate("response"))
        .unwrap()
        .unwrap();
    priority.state_based_actions_checked(false).unwrap();
    assert_eq!(priority.state(), State::Priority(B));
    assert_eq!(priority.pass(B).unwrap(), Pass::NextPlayer(C));
    assert_eq!(priority.pass(C).unwrap(), Pass::NextPlayer(A));
    assert_eq!(priority.pass(A).unwrap(), Pass::Resolve(top));
    assert_eq!(priority.resolving().unwrap().value, "response");
    assert_eq!(
        priority.resolving().unwrap().kind,
        StackKind::ActivatedAbility
    );
    assert_eq!(priority.stack().len(), 2);
    assert_eq!(
        priority.pass(A),
        Err(PriorityError::WrongState(State::Resolving(top)))
    );
    assert_eq!(
        priority.finish_resolution(bottom),
        Err(PriorityError::WrongResolution(bottom))
    );
    priority.finish_resolution(top).unwrap();
    assert_eq!(priority.stack()[0].id, bottom);
    priority.state_based_actions_checked(false).unwrap();
    assert_eq!(priority.pass(A).unwrap(), Pass::NextPlayer(B));
    assert_eq!(priority.pass(B).unwrap(), Pass::NextPlayer(C));
    assert_eq!(priority.pass(C).unwrap(), Pass::Resolve(bottom));
    priority.finish_resolution(bottom).unwrap();
    priority.state_based_actions_checked(false).unwrap();
    assert_eq!(priority.pass(A).unwrap(), Pass::NextPlayer(B));
    assert_eq!(priority.pass(B).unwrap(), Pass::NextPlayer(C));
    assert_eq!(priority.pass(C).unwrap(), Pass::EndStep);
    priority.start_step(C).unwrap();
    priority.state_based_actions_checked(false).unwrap();
    assert_eq!(priority.state(), State::Priority(C));
}

#[test]
fn apnap_has_two_rounds_and_keeps_each_controllers_chosen_order() {
    let mut priority = Priority::new(3, B).unwrap();
    let after = priority
        .capture_trigger(B, TriggerCondition::AbilityTriggered, "after")
        .unwrap();
    let last = priority
        .capture_trigger(A, TriggerCondition::Event, "last ordinary")
        .unwrap();
    let a = priority
        .capture_trigger(B, TriggerCondition::Event, "captured first")
        .unwrap();
    let middle = priority
        .capture_trigger(C, TriggerCondition::Event, "middle ordinary")
        .unwrap();
    let b = priority
        .capture_trigger(B, TriggerCondition::Event, "captured second")
        .unwrap();
    priority.state_based_actions_checked(true).unwrap();
    assert_eq!(priority.state(), State::CheckStateBasedActions);
    priority.state_based_actions_checked(false).unwrap();
    assert_eq!(priority.state(), State::ChooseTriggerOrder(B));
    assert_eq!(
        priority.put_triggers(B, &[a, a]),
        Err(PriorityError::InvalidTriggerOrder)
    );
    assert_eq!(
        priority.put_triggers(B, &[a, after]),
        Err(PriorityError::InvalidTriggerOrder)
    );
    assert!(matches!(
        priority.put_triggers(C, &[b, a]),
        Err(PriorityError::WrongPlayer { .. })
    ));
    assert_eq!(priority.stack().len(), 0);
    priority.put_triggers(B, &[b, a]).unwrap();
    priority.put_triggers(C, &[middle]).unwrap();
    let next_batch = priority
        .capture_trigger(B, TriggerCondition::Event, "new batch")
        .unwrap();
    priority.put_triggers(A, &[last]).unwrap();
    priority.put_triggers(B, &[after]).unwrap();
    assert_eq!(priority.state(), State::CheckStateBasedActions);
    assert!(
        priority
            .stack()
            .iter()
            .map(|object| object.id)
            .eq([b, a, middle, last, after])
    );
    priority.state_based_actions_checked(false).unwrap();
    assert_eq!(priority.state(), State::ChooseTriggerOrder(B));
    priority.put_triggers(B, &[next_batch]).unwrap();
    priority.state_based_actions_checked(false).unwrap();
    assert_eq!(priority.state(), State::Priority(B));
    assert_eq!(priority.stack().last().unwrap().id, next_batch);
}

#[test]
fn priority_mana_resolves_immediately_and_resets_passes_only_on_success() {
    let mut priority = Priority::<()>::new(2, A).unwrap();
    priority.state_based_actions_checked(false).unwrap();
    assert_eq!(priority.pass(A).unwrap(), Pass::NextPlayer(B));
    assert!(matches!(
        priority.activate_mana(A, || -> Result<(), ()> { panic!("wrong player") }),
        Err(ManaError::Priority(PriorityError::WrongPlayer { .. }))
    ));
    assert_eq!(
        priority.activate_mana(B, || Err::<(), _>("cannot tap")),
        Err(ManaError::Activation("cannot tap"))
    );
    assert_eq!(priority.state(), State::Priority(B));
    assert_eq!(priority.activate_mana(B, || Ok::<_, ()>(1)), Ok(1));
    assert!(priority.stack().is_empty());
    assert_eq!(priority.state(), State::CheckStateBasedActions);
    priority.state_based_actions_checked(false).unwrap();
    assert_eq!(priority.pass(B).unwrap(), Pass::NextPlayer(A));
    assert_eq!(priority.pass(A).unwrap(), Pass::EndStep);
}
