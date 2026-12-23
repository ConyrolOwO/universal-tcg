use std::collections::BTreeSet;

use crate::ir::{
    declarations::GrantDuration,
    expr::EntityExpr,
    instructions::{
        BindingRef, ChainItemExpr, DamageTarget, ImmediateArg, Instruction, Intent, Operand,
        PrefixRemainder, PrefixSelection, PrintedCardFilter, RegisterType, RevealAudience,
        TokenDestination, TriggerDuration,
    },
};

use super::{
    Check, Context, ImmediateKind, Scope,
    declarations::{check_event, check_grant, check_mode, check_modifier},
    expressions::{
        check_bool, check_entity, check_filter, check_group, check_int, check_player, check_set,
        check_zone,
    },
    invalid, require_name,
};

pub(super) fn check_body(ctx: &Context<'_>, scope: &mut Scope, body: &[Instruction]) -> Check {
    for (index, instruction) in body.iter().enumerate() {
        check_instruction(ctx, scope, instruction)
            .map_err(|error| invalid(format!("instruction {index}: {error}")))?;
    }
    Ok(())
}

fn check_instruction(ctx: &Context<'_>, scope: &mut Scope, instruction: &Instruction) -> Check {
    match instruction {
        Instruction::Bind { bind, value } => {
            let ty = check_operand(ctx, scope, value)?;
            scope.bind_register(bind, ty)
        }
        Instruction::EmitIntent { intent, bind } => {
            check_intent(ctx, scope, intent)?;
            bind_optional(scope, bind.as_deref(), RegisterType::IntentOutcome)
        }
        Instruction::ReplaceOriginal {} => {
            if !scope.replacement {
                return Err(invalid(
                    "replace_original is only valid inside a replacement",
                ));
            }
            Ok(())
        }
        Instruction::SelectCards {
            player,
            filter,
            count: [min, max],
            group_constraint,
            bind,
            ..
        } => {
            if min > max {
                return Err(invalid("select_cards has a reversed count range"));
            }
            check_player(ctx, scope, player)?;
            check_filter(ctx, scope, filter)?;
            if let Some(group) = group_constraint {
                check_group(ctx, scope, group)?;
            }
            scope.bind_register(bind, RegisterType::EntitySet)
        }
        Instruction::ChooseMode {
            player,
            modes,
            bind,
        } => {
            check_player(ctx, scope, player)?;
            if modes.is_empty() {
                return Err(invalid("choose_mode requires at least one mode"));
            }
            let mut names = BTreeSet::new();
            for mode in modes {
                if !names.insert(mode.id.as_str()) {
                    return Err(invalid(format!("duplicate mode {:?}", mode.id)));
                }
                check_mode(ctx, scope, mode)?;
            }
            bind_optional(scope, bind.as_deref(), RegisterType::Mode)
        }
        Instruction::AllocateBudget {
            player,
            candidates,
            budget,
            min_each,
            max_each,
            bind,
            ..
        } => {
            check_player(ctx, scope, player)?;
            check_set(ctx, scope, candidates)?;
            check_int(ctx, scope, budget)?;
            if let Some(limit) = min_each {
                check_int(ctx, scope, limit)?;
            }
            if let Some(limit) = max_each {
                check_int(ctx, scope, limit)?;
            }
            scope.bind_register(bind, RegisterType::Allocation)
        }
        Instruction::OfferPlay {
            player,
            grant,
            bind,
            ..
        } => {
            check_player(ctx, scope, player)?;
            check_grant(ctx, scope, grant)?;
            bind_optional(scope, bind.as_deref(), RegisterType::IntentOutcome)
        }
        Instruction::Branch {
            condition,
            then,
            otherwise,
        } => {
            check_bool(ctx, scope, condition)?;
            check_body(ctx, &mut scope.clone(), then)?;
            check_body(ctx, &mut scope.clone(), otherwise)
        }
        Instruction::ForEach {
            entities,
            bind,
            body,
        } => {
            check_set(ctx, scope, entities)?;
            let mut iteration = scope.clone();
            iteration.bind_register(bind, RegisterType::Entity)?;
            check_body(ctx, &mut iteration, body)
        }
        Instruction::RetargetChainItem {
            item,
            target_slot,
            replacement,
        } => {
            check_chain_item(scope, item)?;
            // The referenced slot belongs to the selected chain item, not this frame.
            require_name(target_slot, "chain target slot")?;
            check_set(ctx, scope, replacement)
        }
        Instruction::RegisterDelayedTrigger {
            event,
            duration,
            body_ref,
            capture_regs,
            capture_event_subject,
        } => {
            check_event(ctx, scope, event)?;
            match duration {
                TriggerDuration::UntilEvent { event } => check_event(ctx, scope, event)?,
                TriggerDuration::NextOccurrences { count, expires } => {
                    if *count == 0 {
                        return Err(invalid(
                            "a delayed trigger requires at least one occurrence",
                        ));
                    }
                    check_event(ctx, scope, expires)?;
                }
                TriggerDuration::NextOccurrence {} | TriggerDuration::UntilEndOfTurn {} => {}
            }
            check_subroutine_args(ctx, scope, body_ref, capture_regs, *capture_event_subject)?;
            Ok(())
        }
        Instruction::EmitReflexiveTrigger {
            body_ref,
            capture_regs,
            after_source_exit,
        } => {
            if let Some(exit) = after_source_exit {
                ctx.require("zone", &exit.zone)?;
                if let Some(fee) = &exit.optional_fee {
                    if !exit.optional || fee.amount == 0 {
                        return Err(invalid(
                            "a reflexive fee requires an optional trigger and a positive amount",
                        ));
                    }
                    ctx.require("resource", &fee.resource)?;
                }
            }
            check_subroutine_args(ctx, scope, body_ref, capture_regs, false)?;
            Ok(())
        }
        Instruction::CallSubroutine { name, args, bind } => {
            let return_type = check_subroutine_args(ctx, scope, name, args, false)?;
            match (return_type, bind) {
                (Some(ty), Some(bind)) => scope.bind_register(bind, ty),
                (None, Some(bind)) => Err(invalid(format!(
                    "void subroutine {name:?} cannot bind {bind:?}"
                ))),
                (_, None) => Ok(()),
            }
        }
        Instruction::Return { value } => {
            if !scope.inside_subroutine {
                return Err(invalid("return is only valid inside a subroutine"));
            }
            let actual = value
                .as_ref()
                .map(|operand| check_operand(ctx, scope, operand))
                .transpose()?;
            if actual != scope.return_type {
                return Err(invalid(format!(
                    "return has type {actual:?}, expected {:?}",
                    scope.return_type
                )));
            }
            Ok(())
        }
        Instruction::DialectOp { op_id, imm_args } => check_dialect_op(ctx, op_id, imm_args),
    }
}

fn check_intent(ctx: &Context<'_>, scope: &Scope, intent: &Intent) -> Check {
    match intent {
        Intent::CounterChainItem {
            item,
            owner_zone,
            control_instead,
        } => {
            if let Some(resource) = control_instead
                .as_ref()
                .and_then(|rule| rule.resource.as_ref())
            {
                ctx.require("resource", resource)?;
            }
            if matches!(item, ChainItemExpr::Current {}) {
                return Err(invalid("a counter must refer to a lower item"));
            }
            check_chain_item(scope, item)?;
            ctx.require("zone", owner_zone)
        }
        Intent::DealDamage {
            target,
            amount,
            source,
        } => {
            match target {
                DamageTarget::Entity { entity } => check_entity(ctx, scope, entity)?,
                DamageTarget::Player { player } => check_player(ctx, scope, player)?,
            }
            check_int(ctx, scope, amount)?;
            check_source(ctx, scope, source.as_ref())
        }
        Intent::DealAllocatedDamage {
            allocation,
            groups,
            source,
        } => {
            match (allocation, groups.is_empty()) {
                (Some(allocation), true) => {
                    check_binding(scope, allocation, RegisterType::Allocation)?;
                }
                (None, false) => {
                    for group in groups {
                        check_set(ctx, scope, &group.targets)?;
                        check_int(ctx, scope, &group.amount)?;
                    }
                }
                _ => {
                    return Err(invalid(
                        "allocated damage requires either an allocation binding or declared groups",
                    ));
                }
            }
            check_source(ctx, scope, source.as_ref())
        }
        Intent::DealDamageBatch { hits } => {
            if hits.is_empty() {
                return Err(invalid("a damage batch requires at least one declared hit"));
            }
            for hit in hits {
                check_entity(ctx, scope, &hit.source)?;
                check_entity(ctx, scope, &hit.target)?;
                check_int(ctx, scope, &hit.amount)?;
            }
            Ok(())
        }
        Intent::DealGroupDamage {
            targets,
            amount,
            source,
        } => {
            check_set(ctx, scope, targets)?;
            check_int(ctx, scope, amount)?;
            check_source(ctx, scope, source.as_ref())
        }
        Intent::QueueExtraTurn { player } => check_player(ctx, scope, player),
        Intent::DiscardDeckTop { player, count } => {
            if matches!(count, super::super::expr::IntExpr::Constant { value } if *value <= 0) {
                return Err(invalid(
                    "discarding from the deck requires a positive count",
                ));
            }
            check_player(ctx, scope, player)?;
            check_int(ctx, scope, count)
        }
        Intent::Draw { player, count }
        | Intent::AwardPoints { player, count }
        | Intent::GainLife {
            player,
            amount: count,
        } => {
            check_player(ctx, scope, player)?;
            check_int(ctx, scope, count)
        }
        Intent::GrantNextPlayRepeatUntilTurnEnd { player, card_type } => {
            check_player(ctx, scope, player)?;
            ctx.require("card_type", card_type)
        }
        Intent::GrantPlayModifierUntilTurnEnd {
            player,
            card_type,
            next_only,
            modifier,
        } => {
            use crate::ir::instructions::PlayModifier;
            check_player(ctx, scope, player)?;
            if let Some(kind) = card_type {
                ctx.require("card_type", kind)?;
            }
            if card_type.is_none() != matches!(modifier, PlayModifier::WaivePlacementCost { .. }) {
                return Err(invalid(
                    "only a placement waiver is independent of the played type",
                ));
            }
            match modifier {
                PlayModifier::CounterBonus {
                    counter,
                    stat,
                    amount,
                } if !*next_only && *amount > 0 => {
                    ctx.require("counter", counter)?;
                    ctx.require("stat", stat)
                }
                PlayModifier::ExtraDestination { zone_kind } if *next_only => {
                    ctx.require("zone", zone_kind)
                }
                PlayModifier::WaivePlacementCost { zone_kind } if !*next_only => {
                    ctx.require("zone", zone_kind)
                }
                PlayModifier::EntryOrientation { .. } => Ok(()),
                PlayModifier::BonusDamage { amount } if *next_only && *amount > 0 => Ok(()),
                PlayModifier::GrantKeyword { keyword } if *next_only => {
                    ctx.require("keyword", keyword)
                }
                PlayModifier::WaiveResource { resource, .. } if *next_only => {
                    ctx.require("resource", resource)
                }
                _ => Err(invalid(
                    "play modifier has an invalid amount or consumption policy",
                )),
            }
        }
        Intent::PayCost { cost } => {
            if let crate::ir::declarations::Cost::AnyResource {
                payer: None,
                resources,
                amount,
            } = cost.as_ref()
                && scope.replacement
            {
                if resources.is_empty()
                    || resources.iter().collect::<BTreeSet<_>>().len() != resources.len()
                {
                    return Err(invalid("expected a nonempty set of resources"));
                }
                for resource in resources {
                    ctx.require("resource", resource)?;
                }
                return check_int(ctx, scope, amount);
            }
            let crate::ir::declarations::Cost::VariableResource { resources, bind } = cost.as_ref()
            else {
                return Err(invalid(
                    "a resolving payment requires a variable resource cost",
                ));
            };
            require_name(bind, "receipt")?;
            if resources.is_empty()
                || resources.iter().collect::<BTreeSet<_>>().len() != resources.len()
            {
                return Err(invalid("expected a nonempty set of resources"));
            }
            resources
                .iter()
                .try_for_each(|resource| ctx.require("resource", resource).map(|_| ()))
        }
        Intent::RestrictPlayUntilTurnEnd { player, card_type } => {
            check_player(ctx, scope, player)?;
            ctx.require("card_type", card_type).map(|_| ())
        }
        Intent::WinGame { player } => check_player(ctx, scope, player),
        Intent::InspectReorder { max_count: 0, .. } => Err(invalid("empty inspection limit")),
        Intent::InspectTop { player, zone } | Intent::InspectReorder { player, zone, .. } => {
            check_player(ctx, scope, player)?;
            check_zone(ctx, scope, zone)
        }
        Intent::InspectPrefix {
            player,
            zone,
            max_count,
            selection,
            filter,
            selected_to,
            remainder,
        } => {
            if !(1..=5).contains(max_count)
                || (matches!(selection, PrefixSelection::RevealThenAutomatic {}) && *max_count != 1)
            {
                return Err(invalid(
                    "invalid inspection prefix length for its selection policy",
                ));
            }
            check_player(ctx, scope, player)?;
            check_zone(ctx, scope, zone)?;
            check_zone(ctx, scope, selected_to)?;
            if let PrefixRemainder::ToZone { zone } = remainder {
                check_zone(ctx, scope, zone)?;
            }
            if matches!(
                selection,
                PrefixSelection::LookThenChooseOne {} | PrefixSelection::LookThenTakeOne {}
            ) {
                if !filter.card_types.is_empty()
                    || filter.exclude_tokens
                    || !filter.stat_bounds.is_empty()
                {
                    return Err(invalid(
                        "a mandatory private pick must consider the whole prefix",
                    ));
                }
                Ok(())
            } else {
                check_printed_card_filter(ctx, filter)
            }
        }
        Intent::PlayUnitTokens {
            player,
            token_card,
            count,
            destination,
            ..
        } => {
            check_player(ctx, scope, player)?;
            ctx.require("card", token_card)?;
            check_int(ctx, scope, count)?;
            if let TokenDestination::Fixed { zone } = destination {
                check_zone(ctx, scope, zone)?;
            }
            Ok(())
        }
        Intent::QueueTokenPlays {
            player,
            token_card,
            count,
            destination,
            ..
        } => {
            check_player(ctx, scope, player)?;
            ctx.require("card", token_card)?;
            check_int(ctx, scope, count)?;
            check_zone(ctx, scope, destination)
        }
        Intent::Move { cards, to, .. } => {
            check_set(ctx, scope, cards)?;
            check_zone(ctx, scope, to)
        }
        Intent::MoveAlongRoutes { routes, .. } => {
            if routes.is_empty() {
                return Err(invalid("a movement group requires at least one route"));
            }
            for (index, route) in routes.iter().enumerate() {
                if routes[..index]
                    .iter()
                    .any(|prior| prior.entity == route.entity)
                {
                    return Err(invalid("a movement group can route each entity only once"));
                }
                check_entity(ctx, scope, &route.entity)?;
                check_zone(ctx, scope, &route.destination)?;
            }
            Ok(())
        }
        Intent::MovePrefix {
            player,
            from,
            to,
            count,
            ..
        } => {
            check_player(ctx, scope, player)?;
            check_zone(ctx, scope, from)?;
            check_zone(ctx, scope, to)?;
            check_int(ctx, scope, count)
        }
        Intent::ReturnToOwner { cards, zone } | Intent::MoveToOwner { cards, zone } => {
            check_set(ctx, scope, cards)?;
            ctx.require("zone", zone)
        }
        Intent::Attach {
            relation,
            attachment,
            host,
            attachment_filter,
            host_filter,
        } => {
            ctx.require("relation", relation)?;
            check_entity(ctx, scope, attachment)?;
            check_entity(ctx, scope, host)?;
            check_filter(ctx, scope, attachment_filter)?;
            check_filter(ctx, scope, host_filter)
        }
        Intent::Detach {
            relation,
            attachment,
            host,
        } => {
            ctx.require("relation", relation)?;
            check_entity(ctx, scope, attachment)?;
            check_entity(ctx, scope, host)
        }
        Intent::Destroy { cards } => check_set(ctx, scope, cards),
        Intent::DestroyBy { player, cards } => {
            check_player(ctx, scope, player)?;
            check_set(ctx, scope, cards)
        }
        Intent::RegisterTurnReplacement { rule_ref, subject } => {
            if scope.replacement || !ctx.registered_replacements.contains(rule_ref.as_str()) {
                return Err(invalid(format!(
                    "invalid replacement registration {rule_ref:?}"
                )));
            }
            check_entity(ctx, scope, subject)
        }
        Intent::AddResource {
            player,
            resource,
            count,
        } => {
            check_player(ctx, scope, player)?;
            ctx.require("resource", resource)?;
            check_int(ctx, scope, count)
        }
        Intent::ChangeKeyword {
            target,
            keyword,
            duration,
            ..
        } => {
            check_entity(ctx, scope, target)?;
            ctx.require("keyword", keyword)?;
            check_duration(ctx, scope, duration)
        }
        Intent::GrantKeywords {
            targets,
            grants,
            active_zones,
            card_type,
            duration,
        } => {
            check_set(ctx, scope, targets)?;
            ctx.require("card_type", card_type)?;
            if grants.is_empty() || active_zones.is_empty() {
                return Err(invalid("keyword grants need keywords and active zones"));
            }
            let mut names = BTreeSet::new();
            for grant in grants {
                ctx.require("keyword", &grant.keyword)?;
                if !names.insert(&grant.keyword) {
                    return Err(invalid("duplicate keyword in grant"));
                }
                if let Some(argument) = &grant.argument {
                    check_int(ctx, scope, argument)?;
                }
            }
            for zone in active_zones {
                ctx.require("zone", zone)?;
            }
            check_duration(ctx, scope, duration)
        }
        Intent::AddModifier {
            target,
            layer,
            modifier,
            duration,
        } => {
            check_entity(ctx, scope, target)?;
            ctx.require("layer", layer)?;
            check_modifier(ctx, scope, modifier)?;
            check_duration(ctx, scope, duration)
        }
        Intent::AddGroupModifier {
            targets,
            layer,
            modifier,
            duration,
        } => {
            check_set(ctx, scope, targets)?;
            ctx.require("layer", layer)?;
            check_modifier(ctx, scope, modifier)?;
            check_duration(ctx, scope, duration)
        }
        Intent::SetCounter {
            target,
            counter,
            amount,
        } => {
            check_entity(ctx, scope, target)?;
            ctx.require("counter", counter)?;
            check_int(ctx, scope, amount)
        }
        Intent::AddCounters {
            targets,
            counter,
            amount,
        } => {
            check_set(ctx, scope, targets)?;
            ctx.require("counter", counter)?;
            check_int(ctx, scope, amount)
        }
        Intent::SetOrientation { target, .. } => check_entity(ctx, scope, target),
        Intent::SetGroupOrientation { targets, .. } => check_set(ctx, scope, targets),
        Intent::Reveal {
            cards,
            audience,
            revealer,
        } => {
            if let Some(player) = revealer {
                check_player(ctx, scope, player)?;
            }
            check_set(ctx, scope, cards)?;
            check_audience(ctx, scope, audience)
        }
        Intent::RevealZoneForResolution { zone, audience } => {
            check_zone(ctx, scope, zone)?;
            check_audience(ctx, scope, audience)
        }
        Intent::GrantControlledZoneVisibilityUntilTurnEnd {
            zone,
            controller,
            viewer,
        } => {
            ctx.require("zone", zone)?;
            check_player(ctx, scope, controller)?;
            check_player(ctx, scope, viewer)
        }
        Intent::Shuffle { zone } => check_zone(ctx, scope, zone),
    }
}

fn check_audience(ctx: &Context<'_>, scope: &Scope, audience: &RevealAudience) -> Check {
    if let RevealAudience::Players { players } = audience {
        for player in players {
            check_player(ctx, scope, player)?;
        }
    }
    Ok(())
}

fn check_printed_card_filter(ctx: &Context<'_>, filter: &PrintedCardFilter) -> Check {
    let mut kinds = BTreeSet::new();
    if filter.card_types.is_empty() {
        return Err(invalid("printed filter requires at least one card type"));
    }
    for kind in &filter.card_types {
        ctx.require("card_type", kind)?;
        if !kinds.insert(kind) {
            return Err(invalid("duplicate card type in printed filter"));
        }
    }
    let mut stats = BTreeSet::new();
    for bounds in &filter.stat_bounds {
        ctx.require("stat", &bounds.stat)?;
        if !stats.insert(&bounds.stat)
            || (bounds.min.is_none() && bounds.max.is_none())
            || bounds
                .min
                .zip(bounds.max)
                .is_some_and(|(min, max)| min > max)
        {
            return Err(invalid(
                "invalid or duplicate stat bounds in printed filter",
            ));
        }
    }
    Ok(())
}

fn check_source(ctx: &Context<'_>, scope: &Scope, source: Option<&EntityExpr>) -> Check {
    if let Some(source) = source {
        check_entity(ctx, scope, source)?;
    }
    Ok(())
}

fn check_duration(ctx: &Context<'_>, scope: &Scope, duration: &GrantDuration) -> Check {
    if let GrantDuration::UntilEvent { event } = duration {
        check_event(ctx, scope, event)?;
    }
    Ok(())
}

fn check_operand(ctx: &Context<'_>, scope: &Scope, operand: &Operand) -> Check<RegisterType> {
    let (ty, validity) = match operand {
        Operand::Int { value } => (RegisterType::Int, check_int(ctx, scope, value)),
        Operand::Bool { value } => (RegisterType::Bool, check_bool(ctx, scope, value)),
        Operand::Entity { value } => (RegisterType::Entity, check_entity(ctx, scope, value)),
        Operand::EntitySet { value } => (RegisterType::EntitySet, check_set(ctx, scope, value)),
        Operand::Player { value } => (RegisterType::Player, check_player(ctx, scope, value)),
        Operand::Zone { value } => (RegisterType::Zone, check_zone(ctx, scope, value)),
        Operand::IntentOutcome { value } => (
            RegisterType::IntentOutcome,
            check_binding(scope, value, RegisterType::IntentOutcome),
        ),
        Operand::Mode { value } => (
            RegisterType::Mode,
            check_binding(scope, value, RegisterType::Mode),
        ),
        Operand::Allocation { value } => (
            RegisterType::Allocation,
            check_binding(scope, value, RegisterType::Allocation),
        ),
        Operand::ChainItem { value } => (RegisterType::ChainItem, check_chain_item(scope, value)),
    };
    validity?;
    Ok(ty)
}

fn check_binding(scope: &Scope, binding: &BindingRef, ty: RegisterType) -> Check {
    match binding {
        BindingRef::Register { name } => scope.register(name, ty),
        BindingRef::Input { name } => scope.input(name, ty),
    }
}

fn check_chain_item(scope: &Scope, item: &ChainItemExpr) -> Check {
    match item {
        ChainItemExpr::Current {} => Ok(()),
        ChainItemExpr::Register { name } => scope.register(name, RegisterType::ChainItem),
        ChainItemExpr::Input { name } => scope.input(name, RegisterType::ChainItem),
    }
}

fn bind_optional(scope: &mut Scope, bind: Option<&str>, ty: RegisterType) -> Check {
    if let Some(bind) = bind {
        scope.bind_register(bind, ty)?;
    }
    Ok(())
}

fn check_subroutine_args(
    ctx: &Context<'_>,
    scope: &Scope,
    name: &str,
    arguments: &[Operand],
    capture_event_subject: bool,
) -> Check<Option<RegisterType>> {
    let subroutine = ctx
        .subroutines
        .get(name)
        .ok_or_else(|| invalid(format!("undeclared subroutine {name:?}")))?;
    let count = arguments.len() + usize::from(capture_event_subject);
    if count != subroutine.parameters.len() {
        return Err(invalid(format!(
            "subroutine {name:?} expects {} arguments, received {}",
            subroutine.parameters.len(),
            count
        )));
    }
    for (parameter, argument) in subroutine.parameters.iter().zip(arguments) {
        let ty = check_operand(ctx, scope, argument)?;
        if ty != parameter.register_type {
            return Err(invalid(format!(
                "subroutine {name:?} argument {:?} has type {ty:?}, expected {:?}",
                parameter.name, parameter.register_type
            )));
        }
    }
    if capture_event_subject
        && subroutine
            .parameters
            .last()
            .is_none_or(|parameter| parameter.register_type != RegisterType::Entity)
    {
        return Err(invalid(
            "the captured event subject requires a final entity parameter",
        ));
    }
    Ok(subroutine.return_type)
}

fn check_dialect_op(ctx: &Context<'_>, name: &str, arguments: &[ImmediateArg]) -> Check {
    let operation = ctx
        .dict
        .dialect_ops
        .get(name)
        .ok_or_else(|| invalid(format!("unknown dialect_op {name:?} in SchemaDict")))?;
    if arguments.len() != operation.args.len() {
        return Err(invalid(format!(
            "DialectOp {name:?} expects {} arguments, received {}",
            operation.args.len(),
            arguments.len()
        )));
    }
    for (index, (arg, expected)) in arguments.iter().zip(&operation.args).enumerate() {
        let (actual, symbol) = match arg {
            ImmediateArg::Int { .. } => (ImmediateKind::Int, None),
            ImmediateArg::Bool { .. } => (ImmediateKind::Bool, None),
            ImmediateArg::Text { .. } => (ImmediateKind::Text, None),
            ImmediateArg::Card { id } => (ImmediateKind::Card, Some(("card", id))),
            ImmediateArg::Zone { id } => (ImmediateKind::Zone, Some(("zone", id))),
            ImmediateArg::Stat { id } => (ImmediateKind::Stat, Some(("stat", id))),
            ImmediateArg::Trait { id } => (ImmediateKind::Trait, Some(("trait", id))),
            ImmediateArg::Keyword { id } => (ImmediateKind::Keyword, Some(("keyword", id))),
            ImmediateArg::Resource { id } => (ImmediateKind::Resource, Some(("resource", id))),
            ImmediateArg::Event { id } => (ImmediateKind::Event, Some(("event", id))),
        };
        if actual != *expected {
            return Err(invalid(format!(
                "DialectOp {name:?} argument {index} has type {actual:?}, expected {expected:?}"
            )));
        }
        if let Some((kind, id)) = symbol {
            ctx.require(kind, id)?;
        }
    }
    Ok(())
}

pub(super) fn calls(body: &[Instruction], names: &mut BTreeSet<String>) {
    for instruction in body {
        match instruction {
            Instruction::CallSubroutine { name, .. }
            | Instruction::RegisterDelayedTrigger { body_ref: name, .. }
            | Instruction::EmitReflexiveTrigger { body_ref: name, .. } => {
                names.insert(name.clone());
            }
            Instruction::Branch {
                then, otherwise, ..
            } => {
                calls(then, names);
                calls(otherwise, names);
            }
            Instruction::ForEach { body, .. } => calls(body, names),
            Instruction::ChooseMode { modes, .. } => {
                for mode in modes {
                    calls(&mode.body, names);
                }
            }
            Instruction::Bind { .. }
            | Instruction::EmitIntent { .. }
            | Instruction::ReplaceOriginal {}
            | Instruction::SelectCards { .. }
            | Instruction::AllocateBudget { .. }
            | Instruction::OfferPlay { .. }
            | Instruction::RetargetChainItem { .. }
            | Instruction::Return { .. }
            | Instruction::DialectOp { .. } => {}
        }
    }
}

pub(super) fn returns_on_all_paths(body: &[Instruction]) -> bool {
    body.iter().any(|instruction| match instruction {
        Instruction::Return { .. } => true,
        Instruction::Branch {
            then, otherwise, ..
        } => returns_on_all_paths(then) && returns_on_all_paths(otherwise),
        Instruction::ChooseMode { modes, .. } => {
            !modes.is_empty() && modes.iter().all(|mode| returns_on_all_paths(&mode.body))
        }
        // A loop body may never run. Other instructions do not return from this frame.
        _ => false,
    })
}
