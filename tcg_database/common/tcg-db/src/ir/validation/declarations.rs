//! 四段式牌效声明的字典绑定、作用域和费用校验。

use std::collections::BTreeSet;

use super::super::{
    CardBehaviorIR,
    declarations::{
        ChainEntryKind, ChainTarget, Cost, CostBundle, CostOverride, DeclaredZoneSelection, Effect,
        EventFilter, ExtraPlayDestination, GrantDuration, Modifier, ObjectCostAction, PlayGrant,
        PlayMode, PlaySpec, PlayerTargetSpec, Replacement, Restriction, StaticAbility, Subroutine,
        TargetSpec, TimingOverride, TriggerCapture, UsageLimit, UsageReset,
    },
    expr::{BoolExpr, EntityExpr, FilterExpr, PlayerExpr},
    instructions::RegisterType,
};
use super::{
    Check, Context, Scope,
    expressions::{
        check_bool, check_entity, check_filter, check_group, check_int, check_player,
        check_target_filter, check_zone,
    },
    instructions::{check_body, returns_on_all_paths},
    invalid, require_name,
};

pub(super) fn check_card(ctx: &Context<'_>, card: &CardBehaviorIR) -> Check {
    let play_scope = match &card.play {
        Some(play) => check_play(ctx, play)?,
        None => Scope::default(),
    };

    unique_names(
        "static ability",
        card.static_abilities.iter().map(|item| item.id.as_str()),
    )?;
    for ability in &card.static_abilities {
        check_static(ctx, ability)?;
        for modifier in &ability.modifiers {
            if let Modifier::GrantActivation { ability_id } = modifier
                && !card.effects.iter().any(
                    |effect| matches!(effect, Effect::Activated { id, .. } if id == ability_id),
                )
            {
                return Err(invalid(
                    "activation grant must reference a local activated effect",
                ));
            }
        }
    }

    unique_names(
        "replacement",
        card.replacements.iter().map(|item| item.id.as_str()),
    )?;
    for replacement in &card.replacements {
        check_replacement(ctx, replacement)?;
    }

    unique_names("effect", card.effects.iter().map(effect_id))?;
    for effect in &card.effects {
        check_effect(ctx, &play_scope, effect)?;
    }

    for subroutine in &card.subroutines {
        check_subroutine(ctx, subroutine)?;
    }
    Ok(())
}

fn check_play(ctx: &Context<'_>, play: &PlaySpec) -> Check<Scope> {
    let mut scope = Scope::default();
    check_targets(ctx, &mut scope, &play.targets)?;
    if let Some(disclosure) = &play.object_disclosure {
        if let Some(trait_id) = &disclosure.trait_id {
            ctx.require("trait", trait_id)?;
        }
        if let Some(card_type) = &disclosure.card_type {
            ctx.require("card_type", card_type)?;
        }
        if let Some(keyword) = &disclosure.keyword {
            ctx.require("keyword", keyword)?;
        }
        if let Some(filter) = &disclosure.filter {
            check_target_filter(ctx, &Scope::default(), filter)?;
        }
        if disclosure.allow_face_down
            && (disclosure.filter.is_some()
                || disclosure.card_type.is_some()
                || disclosure.keyword.is_some()
                || disclosure.trait_id.is_some())
        {
            return Err(invalid(
                "a face-down choice cannot depend on hidden properties",
            ));
        }
        if let Some(secondary) = &disclosure.secondary {
            ctx.require("zone", &secondary.zone_kind)?;
            ctx.require("card_type", &secondary.card_type)?;
            if secondary.maximum == 0
                || !matches!(play.targets.as_slice(), [target] if target.count == [1, 1])
            {
                return Err(invalid(
                    "a secondary disclosure selection needs one ordinary target and a positive maximum",
                ));
            }
        }
    }
    if let Some(destination) = &play.required_destination {
        if play.default.is_none() {
            return Err(invalid("a required destination needs a default play route"));
        }
        ctx.require("zone", &destination.zone_kind)?;
        ctx.require("event", &destination.event)?;
    }
    if let Some(destination) = &play.timed_destination {
        if play.default.is_none() {
            return Err(invalid("a timed destination requires a default play route"));
        }
        ctx.require("timing", &destination.timing)?;
        ctx.require("zone", &destination.zone_kind)?;
        ctx.require("card_type", &destination.card_type)?;
    }
    if let Some(destination) = &play.extra_destination {
        if play.default.is_none() {
            return Err(invalid(
                "an extra destination requires a default play route",
            ));
        }
        let zone = match destination {
            ExtraPlayDestination::ActorAttacking { zone_kind } => zone_kind,
            ExtraPlayDestination::UncontrolledWithout {
                zone_kind,
                card_type,
            }
            | ExtraPlayDestination::OpponentWith {
                zone_kind,
                card_type,
            } => {
                ctx.require("card_type", card_type)?;
                zone_kind
            }
        };
        ctx.require("zone", zone)?;
    }
    if let Some(pair) = &play.ordered_pair
        && (!matches!(play.targets.as_slice(), [first, second]
            if first.bind == pair.first && second.bind == pair.second
                && first.count == [1, 1] && matches!(second.count, [1, 1] | [0, 1]))
            || (pair.same_location && pair.distinct_locations)
            || play.modes.is_some())
    {
        return Err(invalid(
            "an ordered pair requires two distinct required targets in role order",
        ));
    }
    if let Some(zone) = &play.zone_first {
        require_name(&zone.bind, "preselected zone")?;
        if !matches!(play.targets.as_slice(), [target]
            if target.bind == zone.target && matches!(target.count, [0, 1] | [1, 1] | [0,u16::MAX]))
            || scope.targets.contains_key(&zone.bind)
            || play.declared_zone.is_some()
            || play.chain_target.is_some()
            || play.ordered_pair.is_some()
            || play.modes.is_some()
            || play.additional_cost.is_some()
            || !play.repeat_costs.is_empty()
            || zone.use_locked_zone && play.concealed.is_none()
            || zone.target_in_selected_zone && zone.allow_target_in_any_zone
        {
            return Err(invalid("a preselected zone needs one ordinary target role"));
        }
        ctx.require("zone", &zone.zone_kind)?;
        if let Some(card_type) = &zone.actor_object_type {
            ctx.require("card_type", card_type)?;
        }
    }
    if let Some(zone) = &play.declared_zone {
        check_destination(ctx, &scope, zone)?;
    }
    let mut price_scope = scope.clone();
    if let Some(cost) = &play.additional_cost {
        check_cost(ctx, &mut price_scope, cost)?;
    }
    if let Some(grant) = &play.default {
        if !matches!(
            grant.cost_override,
            CostOverride::Base {} | CostOverride::Discount { .. }
        ) {
            return Err(invalid(
                "default play must use the snapshot base cost and may discount it",
            ));
        }
        check_grant_price(ctx, &scope, grant, &price_scope)?;
    }
    unique_names(
        "play route",
        play.default
            .iter()
            .chain(&play.alt_routes)
            .filter_map(|grant| grant.id.as_deref()),
    )?;
    for grant in &play.alt_routes {
        check_grant(ctx, &scope, grant)?;
    }
    if let Some(concealed) = &play.concealed {
        if concealed.origin_zones.is_empty() || concealed.private_zone == concealed.locked_zone {
            return Err(invalid(
                "concealment requires origins and distinct private and locked zones",
            ));
        }
        if concealed.reveal_requires_target_candidate
            && !play.targets.iter().any(|target| target.count[1] > 0)
        {
            return Err(invalid(
                "revealing needs a declared target slot for the candidate requirement",
            ));
        }
        check_zones(ctx, &concealed.origin_zones)?;
        ctx.require("zone", &concealed.locked_zone)?;
        ctx.require("zone", &concealed.private_zone)?;
        check_timing(ctx, &concealed.cover_timing)?;
        check_timing(ctx, &concealed.reveal_timing)?;
        check_cost(ctx, &mut Scope::default(), &concealed.cover_cost)?;
        check_cost_override(ctx, &mut scope.clone(), &concealed.reveal_base_cost)?;
    }

    scope = price_scope;
    unique_names(
        "repeat cost",
        play.repeat_costs.iter().map(|item| item.id.as_str()),
    )?;
    let mut max_resolutions = 1u16;
    for repeat in &play.repeat_costs {
        if repeat.max_repetitions == 0 {
            return Err(invalid(format!(
                "repeat cost {:?} cannot be paid",
                repeat.id
            )));
        }
        if repeat.extra_mode_selections > 0 && play.modes.is_none() {
            return Err(invalid(format!(
                "repeat cost {:?} grants extra mode selections without declared modes",
                repeat.id
            )));
        }
        max_resolutions = repeat
            .max_repetitions
            .checked_mul(repeat.extra_resolutions)
            .and_then(|extra| max_resolutions.checked_add(extra))
            .ok_or_else(|| invalid("repeat costs exceed the play resolution limit"))?;
        check_condition(ctx, &scope, repeat.condition.as_ref())?;
        // A repeat payment is optional, so its bindings do not escape.
        check_cost(ctx, &mut scope.clone(), &repeat.cost)?;
    }
    if let Some(entry) = &play.entry_after_cost
        && !play
            .repeat_costs
            .iter()
            .any(|repeat| repeat.id == entry.cost)
    {
        return Err(invalid(format!(
            "entry orientation requires a declared repeat cost, found {:?}",
            entry.cost
        )));
    }

    if let Some(modes) = &play.modes {
        check_count(modes.count, "mode selection")?;
        if modes.count[0] > 0
            && (modes.options.is_empty()
                || (modes.distinct && usize::from(modes.count[0]) > modes.options.len()))
        {
            return Err(invalid(
                "the mandatory mode choices exceed the declared options",
            ));
        }
        unique_names("mode", modes.options.iter().map(|item| item.id.as_str()))?;
        for mode in &modes.options {
            check_mode(ctx, &scope, mode)?;
        }
    }
    if let Some(zone) = &play.declared_zone {
        if play.modes.is_some() || max_resolutions != 1 {
            return Err(invalid(
                "a declared zone binds to one resolution of its required target",
            ));
        }
        scope.inputs.insert(zone.bind.clone(), RegisterType::Zone);
        match (&zone.following_target, &zone.following_bind) {
            (Some(second), Some(bind))
                if second != &zone.target
                    && scope.targets.get(second) == Some(&[1, 1])
                    && !scope.targets.contains_key(bind)
                    && !scope.inputs.contains_key(bind) =>
            {
                require_name(bind, "following destination")?;
                scope.inputs.insert(bind.clone(), RegisterType::Zone);
            }
            (None, None) => {}
            _ => {
                return Err(invalid(
                    "a second destination needs its own required role and distinct binding",
                ));
            }
        }
    }
    if let Some(zone) = &play.zone_first {
        if let Some(kind) = &zone.opponent_zone_kind {
            ctx.require("zone", kind)?;
        }
        scope.inputs.insert(zone.bind.clone(), RegisterType::Zone);
    }
    if let Some(chain) = &play.chain_target {
        if play.modes.is_some()
            || play.declared_zone.is_some()
            || play.ordered_pair.is_some()
            || (max_resolutions != 1 && (!play.targets.is_empty() || chain.after_target.is_some()))
        {
            return Err(invalid(
                "a repeated chain target requires an independent declaration",
            ));
        }
        check_chain_target(ctx, &mut scope, chain)?;
    }
    Ok(scope)
}

fn check_chain_target(ctx: &Context<'_>, scope: &mut Scope, chain: &ChainTarget) -> Check {
    if chain.kinds.is_empty()
        || chain
            .kinds
            .iter()
            .enumerate()
            .any(|(index, kind)| chain.kinds[..index].contains(kind))
        || (chain.card_type.is_some() && !chain.kinds.contains(&ChainEntryKind::Card))
        || ((!chain.printed_limits.is_empty() || chain.read_printed_stat.is_some())
            && chain.kinds.as_slice() != [ChainEntryKind::Card])
    {
        return Err(invalid(
            "invalid chain item kinds for the requested card constraints",
        ));
    }
    if let Some(role) = &chain.after_target
        && scope.targets.get(role) != Some(&[1, 1])
    {
        return Err(invalid(
            "a preceding chain selection target must be a required object",
        ));
    }
    if let Some(card_type) = &chain.card_type {
        ctx.require("card_type", card_type)?;
    }
    unique_names(
        "chain printed stat",
        chain.printed_limits.iter().map(|limit| limit.stat.as_str()),
    )?;
    for limit in &chain.printed_limits {
        ctx.require("stat", &limit.stat)?;
        if limit.maximum < limit.minimum {
            return Err(invalid("invalid chain printed stat range"));
        }
    }
    if let Some(read) = &chain.read_printed_stat {
        ctx.require("stat", &read.stat)?;
    }
    if let Some(objects) = &chain.objects {
        if objects.maximum < objects.minimum
            || (objects.includes_previous_target
                && (chain.after_target.is_none() || objects.minimum == 0))
        {
            return Err(invalid("invalid required chain object selection"));
        }
        check_target_filter(ctx, scope, &objects.filter)?;
    }
    let bindings = [
        Some((chain.bind.as_str(), RegisterType::ChainItem)),
        Some((chain.valid.as_str(), RegisterType::Bool)),
        chain
            .controlled_by_actor
            .as_deref()
            .map(|bind| (bind, RegisterType::Bool)),
        chain
            .read_printed_stat
            .as_ref()
            .map(|read| (read.bind.as_str(), RegisterType::Int)),
    ];
    unique_names(
        "chain input",
        bindings.iter().flatten().map(|(name, _)| *name),
    )?;
    for (name, ty) in bindings.into_iter().flatten() {
        if scope.targets.contains_key(name) || scope.inputs.contains_key(name) {
            return Err(invalid("chain input shadows an existing play binding"));
        }
        scope.inputs.insert(name.to_owned(), ty);
    }
    Ok(())
}

pub(super) fn check_grant(ctx: &Context<'_>, scope: &Scope, grant: &PlayGrant) -> Check {
    check_grant_price(ctx, scope, grant, scope)
}

fn check_grant_price(
    ctx: &Context<'_>,
    scope: &Scope,
    grant: &PlayGrant,
    price_scope: &Scope,
) -> Check {
    if let Some(id) = &grant.id {
        require_name(id, "play grant")?;
    }
    if grant.origin_zones.is_empty() {
        return Err(invalid("a play grant requires at least one origin zone"));
    }
    check_zones(ctx, &grant.origin_zones)?;
    check_timing(ctx, &grant.timing)?;

    let mut scope = scope.clone();
    if let Some(filter) = &grant.target_filter {
        check_filter(ctx, &scope, filter)?;
        scope.candidate = true;
    }
    check_condition(ctx, &scope, grant.condition.as_ref())?;
    if let Some(exit) = &grant.exit_replacement {
        check_zone(ctx, &scope, exit)?;
    }
    if let GrantDuration::UntilEvent { event } = &grant.duration {
        check_event(ctx, &scope, event)?;
    }
    let mut price_scope = price_scope.clone();
    price_scope.candidate = scope.candidate;
    check_cost_override(ctx, &mut price_scope, &grant.cost_override)
}

fn check_cost_override(ctx: &Context<'_>, scope: &mut Scope, cost: &CostOverride) -> Check {
    match cost {
        CostOverride::Base {} | CostOverride::Free {} => Ok(()),
        CostOverride::WaiveBase { resource } => ctx.require("resource", resource),
        CostOverride::Alternative { cost } => check_cost(ctx, scope, cost),
        CostOverride::Discount { adjustments } => {
            for adjustment in adjustments {
                ctx.require("resource", &adjustment.resource)?;
                check_int(ctx, scope, &adjustment.amount)?;
            }
            Ok(())
        }
    }
}

fn check_timing(ctx: &Context<'_>, timing: &TimingOverride) -> Check {
    match timing {
        TimingOverride::Named { timing } | TimingOverride::ImmediateNamed { timing } => {
            ctx.require("timing", timing)
        }
        TimingOverride::Inherit {} | TimingOverride::Immediate {} => Ok(()),
    }
}

fn check_cost(ctx: &Context<'_>, scope: &mut Scope, cost: &CostBundle) -> Check {
    for stage in &cost.stages {
        for payment in &stage.payments {
            match payment {
                Cost::Resource {
                    payer,
                    resource,
                    amount,
                } => {
                    ctx.require("resource", resource)?;
                    check_optional_player(ctx, scope, payer.as_ref())?;
                    check_int(ctx, scope, amount)?;
                }
                Cost::AnyResource { resources, .. } | Cost::VariableResource { resources, .. } => {
                    if resources.is_empty() {
                        return Err(invalid(
                            "a flexible resource cost requires at least one resource",
                        ));
                    }
                    unique_names(
                        "flexible resource cost",
                        resources.iter().map(String::as_str),
                    )?;
                    for resource in resources {
                        ctx.require("resource", resource)?;
                    }
                    if let Cost::VariableResource { bind, .. } = payment {
                        scope.bind_register(bind, RegisterType::Int)?;
                    } else if let Cost::AnyResource { payer, amount, .. } = payment {
                        check_optional_player(ctx, scope, payer.as_ref())?;
                        check_int(ctx, scope, amount)?;
                    }
                }
                Cost::Credit {
                    player,
                    resource,
                    amount,
                } => {
                    ctx.require("resource", resource)?;
                    check_player(ctx, scope, player)?;
                    check_int(ctx, scope, amount)?;
                }
                Cost::Object {
                    action,
                    candidates,
                    count,
                    bind,
                } => {
                    check_count(*count, "object cost")?;
                    check_filter(ctx, scope, candidates)?;
                    let object_scope = Scope {
                        candidate: true,
                        ..scope.clone()
                    };
                    match action {
                        ObjectCostAction::Move { destination }
                        | ObjectCostAction::Recycle { destination } => {
                            check_zone(ctx, &object_scope, destination)?;
                        }
                        ObjectCostAction::RemoveCounter { counter, amount } => {
                            ctx.require("counter", counter)?;
                            check_int(ctx, &object_scope, amount)?;
                        }
                        ObjectCostAction::Discard {}
                        | ObjectCostAction::Sacrifice {}
                        | ObjectCostAction::Destroy {}
                        | ObjectCostAction::Exhaust {}
                        | ObjectCostAction::Reveal {} => {}
                    }
                    if let Some(bind) = bind {
                        scope.bind_register(bind, RegisterType::EntitySet)?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn check_targets(ctx: &Context<'_>, scope: &mut Scope, targets: &[TargetSpec]) -> Check {
    for target in targets {
        check_target_filter(ctx, scope, &target.item_filter)?;
        if let Some(group) = &target.group_constraint {
            check_group(ctx, scope, group)?;
        }
        scope.bind_target(&target.bind, target.count)?;
    }
    Ok(())
}

fn check_destination(ctx: &Context<'_>, scope: &Scope, zone: &DeclaredZoneSelection) -> Check {
    require_name(&zone.bind, "declared zone")?;
    if let Some(name) = &zone.required_if_available
        && scope.targets.get(name) != Some(&[0, 1])
    {
        return Err(invalid("conditional role must have count [0, 1]"));
    }
    if scope.targets.get(&zone.target) != Some(&[1, 1])
        || scope.targets.contains_key(&zone.bind)
        || (zone.public_zones.is_empty() && zone.target_controller_zones.is_empty())
    {
        return Err(invalid(
            "a declared zone needs one required target and at least one zone kind",
        ));
    }
    let kinds = zone
        .public_zones
        .iter()
        .chain(&zone.target_controller_zones);
    unique_names("declared zone kind", kinds.clone().map(String::as_str))?;
    for kind in kinds {
        ctx.require("zone", kind)?;
    }
    Ok(())
}

pub(super) fn check_mode(ctx: &Context<'_>, parent: &Scope, mode: &PlayMode) -> Check {
    require_name(&mode.id, "mode")?;
    check_condition(ctx, parent, mode.condition.as_ref())?;
    let mut scope = parent.clone();
    check_targets(ctx, &mut scope, &mode.targets)?;
    if let Some(zone) = &mode.declared_zone {
        if mode.targets.len() != 1
            || zone.following_target.is_some()
            || zone.following_bind.is_some()
        {
            return Err(invalid("a mode destination needs exactly one target"));
        }
        check_destination(ctx, &scope, zone)?;
        scope.inputs.insert(zone.bind.clone(), RegisterType::Zone);
    }
    if let Some(chain) = &mode.chain_target {
        if !mode.targets.is_empty() || chain.after_target.is_some() {
            return Err(invalid("a modal chain declaration must stand alone"));
        }
        check_chain_target(ctx, &mut scope, chain)?;
    }
    if let Some(cost) = &mode.additional_cost {
        check_cost(ctx, &mut scope, cost)?;
    }
    check_body(ctx, &mut scope, &mode.body)
}

fn check_static(ctx: &Context<'_>, ability: &StaticAbility) -> Check {
    check_zones(ctx, &ability.active_zones)?;
    ctx.require("layer", &ability.layer)?;
    if matches!(ability.layer.as_str(), "self_stats" | "self_keywords") {
        if !matches!(
            ability.filter,
            FilterExpr::Entity {
                entity: EntityExpr::SelfEntity {}
            }
        ) {
            return Err(invalid("self characteristic layers require a self filter"));
        }
        if ability
            .modifiers
            .iter()
            .any(|modifier| match ability.layer.as_str() {
                "self_stats" => !matches!(modifier, Modifier::Stat { .. }),
                _ => !matches!(modifier, Modifier::AddKeyword { .. }),
            })
        {
            return Err(invalid(
                "self characteristic modifier does not match its layer",
            ));
        }
    }
    let scope = Scope {
        candidate: true,
        ..Scope::default()
    };
    check_filter(ctx, &scope, &ability.filter)?;
    check_condition(ctx, &scope, ability.condition.as_ref())?;
    for modifier in &ability.modifiers {
        if let Modifier::GrantActivation { ability_id } = modifier {
            require_name(ability_id, "activated effect")?;
        } else {
            check_modifier(ctx, &scope, modifier)?;
        }
    }
    Ok(())
}

pub(super) fn check_modifier(ctx: &Context<'_>, scope: &Scope, modifier: &Modifier) -> Check {
    match modifier {
        // The registered layer applies this operation to the derived view.
        Modifier::Stat { stat, amount, .. } => {
            ctx.require("stat", stat)?;
            check_int(ctx, scope, amount)
        }
        Modifier::SwapStats { left, right } => {
            ctx.require("stat", left)?;
            ctx.require("stat", right)
        }
        Modifier::AddKeyword { keyword, argument } => {
            ctx.require("keyword", keyword)?;
            if let Some(argument) = argument {
                check_int(ctx, scope, argument)?;
            }
            Ok(())
        }
        Modifier::RemoveKeyword { keyword } => ctx.require("keyword", keyword),
        Modifier::RemoveAllAbilities {} | Modifier::CopyOnAttach {} => Ok(()),
        Modifier::AddTrait { trait_id } | Modifier::RemoveTrait { trait_id } => {
            ctx.require("trait", trait_id)
        }
        Modifier::AddType { card_type } | Modifier::RemoveType { card_type } => {
            ctx.require("card_type", card_type)
        }
        Modifier::SetTypes { card_types } => {
            for card_type in card_types {
                ctx.require("card_type", card_type)?;
            }
            Ok(())
        }
        Modifier::SetController { player } => check_player(ctx, scope, player),
        Modifier::Restrict { restriction } => check_restriction(ctx, scope, restriction),
        Modifier::GrantPlay { grant } => check_grant(ctx, scope, grant),
        Modifier::GrantActivation { .. } => Err(invalid("activation grants must be static")),
        Modifier::PlayCostIncrease { resource, amount } => {
            ctx.require("resource", resource)?;
            check_int(ctx, scope, amount)
        }
        Modifier::PlayCostDiscount {
            adjustment,
            destination,
            ..
        } => {
            ctx.require("resource", &adjustment.resource)?;
            check_int(ctx, scope, &adjustment.amount)?;
            destination
                .as_ref()
                .map_or(Ok(()), |zone| check_zone(ctx, scope, zone))
        }
    }
}

fn check_restriction(ctx: &Context<'_>, scope: &Scope, restriction: &Restriction) -> Check {
    match restriction {
        Restriction::Target { by, source } => {
            check_optional_player(ctx, scope, by.as_ref())?;
            if let Some(source) = source {
                check_filter(ctx, scope, source)?;
            }
            Ok(())
        }
        Restriction::Action {
            action,
            by,
            condition,
        } => {
            ctx.require("action", action)?;
            check_optional_player(ctx, scope, by.as_ref())?;
            check_condition(ctx, scope, condition.as_ref())
        }
    }
}

fn check_replacement(ctx: &Context<'_>, replacement: &Replacement) -> Check {
    check_zones(ctx, &replacement.active_zones)?;
    if replacement.requires_registration
        && (!replacement.active_zones.is_empty() || replacement.bind_subject.is_none())
    {
        return Err(invalid(
            "a registered replacement must bind its subject and has no active source zone",
        ));
    }
    let filter = &replacement.filter;
    ctx.require("intent", &filter.intent)?;
    let mut scope = Scope {
        candidate: filter.subject.is_some(),
        replacement: true,
        ..Scope::default()
    };
    // Mandatory replacements can still compete. The chooser controls ordering,
    // while optional controls whether a matching rule can be declined.
    check_optional_player(ctx, &scope, replacement.chooser.as_ref())?;
    check_optional_player(ctx, &scope, filter.actor.as_ref())?;
    if let Some(subject) = &filter.subject {
        check_filter(ctx, &scope, subject)?;
    }
    if let Some(source) = &filter.source {
        check_entity(ctx, &scope, source)?;
    }
    if let Some(from) = &filter.from {
        check_zone(ctx, &scope, from)?;
    }
    if let Some(to) = &filter.to {
        check_zone(ctx, &scope, to)?;
    }
    check_condition(ctx, &scope, filter.condition.as_ref())?;
    if let Some(bind) = &replacement.bind_subject {
        if filter.subject.is_none() {
            return Err(invalid(
                "a bound replacement subject requires a subject filter",
            ));
        }
        scope.bind_target(bind, [1, 1])?;
    }
    scope.candidate = false;
    check_body(ctx, &mut scope, &replacement.body)
}

pub(super) fn check_event(ctx: &Context<'_>, parent: &Scope, event: &EventFilter) -> Check {
    ctx.require("event", &event.event)?;
    if let Some(completed) = &event.completed_play {
        if !matches!(
            event.event.as_str(),
            "play_card"
                | "completed_play"
                | "immediate_completed_play"
                | "completed_play_before_observers"
                | "completed_play_after_observers"
        ) || completed.ordinal == Some(0)
        {
            return Err(invalid("invalid completed-play event or ordinal"));
        }
        if let Some(card_type) = &completed.card_type {
            ctx.require("card_type", card_type)?;
        }
        for threshold in &completed.minimum_printed {
            ctx.require("stat", &threshold.stat)?;
        }
        for threshold in &completed.minimum_paid {
            ctx.require("resource", &threshold.resource)?;
        }
        if let Some(zone) = &completed.origin_zone {
            ctx.require("zone", zone)?;
        }
        if let Some(zone) = &completed.excluded_origin_zone {
            ctx.require("zone", zone)?;
            if completed.origin_zone.as_ref() == Some(zone) {
                return Err(invalid(
                    "completed play both requires and excludes the same origin zone",
                ));
            }
        }
        unique_names(
            "paid component",
            completed.paid_components.iter().map(String::as_str),
        )?;
        unique_names(
            "play fact",
            completed.required_facts.iter().map(String::as_str),
        )?;
        for fact in &completed.required_facts {
            ctx.require("play_fact", fact)?;
        }
    }
    let mut scope = parent.clone();
    if let Some(subject) = &event.subject {
        check_filter(ctx, &scope, subject)?;
        scope.candidate = true;
    }
    check_optional_player(ctx, &scope, event.player.as_ref())?;
    if let Some(from) = &event.from {
        check_zone(ctx, &scope, from)?;
    }
    if let Some(to) = &event.to {
        check_zone(ctx, &scope, to)?;
    }
    check_condition(ctx, &scope, event.condition.as_ref())
}

fn effect_id(effect: &Effect) -> &str {
    match effect {
        Effect::Resolve { id, .. }
        | Effect::ResolveWithPlayerTarget { id, .. }
        | Effect::Triggered { id, .. }
        | Effect::Activated { id, .. } => id,
    }
}

fn check_effect(ctx: &Context<'_>, play_scope: &Scope, effect: &Effect) -> Check {
    let mut scope = Scope::default();
    let mut declared_player = None;
    let (zones, targets, condition, usage_limit, cost, body) = match effect {
        Effect::ResolveWithPlayerTarget {
            player_target: PlayerTargetSpec::AnyPlayer { .. },
            ..
        } => return Err(invalid("any_player requires a triggered declaration")),
        Effect::ResolveWithPlayerTarget {
            player_target: PlayerTargetSpec::Opponent { bind },
            body,
            ..
        } => {
            scope = play_scope.clone();
            require_name(bind, "declared player")?;
            if scope
                .inputs
                .insert(bind.clone(), RegisterType::Player)
                .is_some()
            {
                return Err(invalid("duplicate declared player"));
            }
            return check_body(ctx, &mut scope, body);
        }
        Effect::Resolve {
            active_zones,
            targets,
            condition,
            usage_limit,
            body,
            ..
        } => {
            scope = play_scope.clone();
            (active_zones, targets, condition, usage_limit, None, body)
        }
        Effect::Triggered {
            active_zones,
            event,
            capture,
            keyword,
            optional,
            chooser,
            finalization_cost,
            player_target,
            zone_target,
            targets,
            condition,
            usage_limit,
            body,
            ..
        } => {
            if matches!(
                capture,
                TriggerCapture::SubjectAsSource | TriggerCapture::SubjectAsSourceWithDonor
            ) && event.subject.is_none()
            {
                return Err(invalid(
                    "projecting the trigger source requires an event subject filter",
                ));
            }
            let captured_zone = match capture {
                TriggerCapture::SourceLastKnownOrigin => Some("source_last_known_origin"),
                TriggerCapture::EventOrigin => Some("event_origin"),
                TriggerCapture::EventDestination => Some("event_destination"),
                _ => None,
            };
            if let Some(name) = captured_zone {
                scope.inputs.insert(name.into(), RegisterType::Zone);
            }
            if matches!(capture, TriggerCapture::EventAmount) {
                scope
                    .inputs
                    .insert("event_amount".into(), RegisterType::Int);
            }
            if matches!(capture, TriggerCapture::EventRoute) {
                for name in ["event_origin", "event_destination"] {
                    scope.inputs.insert(name.into(), RegisterType::Zone);
                }
            }
            if matches!(
                capture,
                TriggerCapture::EventSubject | TriggerCapture::EventDestinationSubject
            ) {
                scope
                    .inputs
                    .insert("event_subject".into(), RegisterType::Entity);
            }
            if matches!(capture, TriggerCapture::EventDestinationSubject) {
                scope
                    .inputs
                    .insert("event_destination".into(), RegisterType::Zone);
            }
            if matches!(capture, TriggerCapture::EventActorSubject) {
                scope
                    .inputs
                    .insert("event_actor_subject".into(), RegisterType::Entity);
            }
            if matches!(capture, TriggerCapture::SubjectAsSourceWithDonor) {
                scope
                    .inputs
                    .insert("subject_as_source_with_donor".into(), RegisterType::Entity);
            }
            check_event(ctx, &scope, event)?;
            if let Some(keyword) = keyword {
                ctx.require("keyword", keyword)?;
            }
            scope.candidate = event.subject.is_some();
            check_choice(ctx, &scope, *optional, chooser.as_ref())?;
            if let Some(selection) = zone_target {
                require_name(&selection.bind, "declared zone")?;
                ctx.require("zone", &selection.zone_kind)?;
                if scope
                    .inputs
                    .insert(selection.bind.clone(), RegisterType::Zone)
                    .is_some()
                    || targets.iter().any(|target| target.bind == selection.bind)
                    || !targets
                        .iter()
                        .any(|target| target.bind == selection.target && target.count == [1, 1])
                {
                    return Err(invalid(
                        "declared zone requires a distinct binding and one required target",
                    ));
                }
                if let Some(lock) = &selection.completed_play_lock {
                    ctx.require("zone", &lock.origin_kind)?;
                    if event.completed_play.is_none() {
                        return Err(invalid(
                            "declared zone lock requires a completed play receipt",
                        ));
                    }
                    if let Some(card_type) = &lock.source_card_type {
                        if !lock.require_live_source {
                            return Err(invalid("source type requires a live source"));
                        }
                        ctx.require("card_type", card_type)?;
                    }
                }
            }
            if let Some(
                PlayerTargetSpec::Opponent { bind } | PlayerTargetSpec::AnyPlayer { bind },
            ) = player_target
            {
                declared_player = Some(bind);
            }
            (
                active_zones,
                targets,
                condition,
                usage_limit,
                finalization_cost.as_ref(),
                body,
            )
        }
        Effect::Activated {
            active_zones,
            timing,
            cost,
            objects_before_targets,
            targets,
            condition,
            usage_limit,
            body,
            ..
        } => {
            check_timing(ctx, timing)?;
            if *objects_before_targets
                && (targets.is_empty()
                    || !cost
                        .stages
                        .iter()
                        .flat_map(|stage| &stage.payments)
                        .any(|payment| matches!(payment, Cost::Object { .. })))
            {
                return Err(invalid(
                    "choosing objects before targets requires both object costs and targets",
                ));
            }
            (
                active_zones,
                targets,
                condition,
                usage_limit,
                Some(cost),
                body,
            )
        }
    };
    check_zones(ctx, zones)?;
    check_targets(ctx, &mut scope, targets)?;
    check_condition(ctx, &scope, condition.as_ref())?;
    if let Some(limit) = usage_limit {
        if matches!(
            limit,
            UsageLimit::PerIncarnationOnCapture { .. }
                | UsageLimit::PerEntityOnCapture { .. }
                | UsageLimit::PerEntityPerPlayerOnCapture { .. }
        ) && !matches!(
            effect,
            Effect::Triggered {
                capture: TriggerCapture::Current
                    | TriggerCapture::EventOrigin
                    | TriggerCapture::EventDestination
                    | TriggerCapture::EventAmount
                    | TriggerCapture::EventRoute
                    | TriggerCapture::EventSubject
                    | TriggerCapture::EventActor
                    | TriggerCapture::EventActorSubject,
                ..
            }
        ) {
            return Err(invalid("capture usage requires a live triggered ability"));
        }
        check_usage_limit(ctx, limit)?;
    }
    if let Some(cost) = cost {
        check_cost(ctx, &mut scope, cost)?;
    }
    if let Some(bind) = declared_player {
        require_name(bind, "declared player")?;
        if scope.targets.contains_key(bind)
            || scope
                .inputs
                .insert(bind.clone(), RegisterType::Player)
                .is_some()
        {
            return Err(invalid(
                "declared player shadows an existing trigger binding",
            ));
        }
    }
    check_body(ctx, &mut scope, body)
}

fn check_usage_limit(ctx: &Context<'_>, limit: &UsageLimit) -> Check {
    let (count, reset) = match limit {
        UsageLimit::PerIncarnation { count, reset }
        | UsageLimit::PerIncarnationOnCapture { count, reset }
        | UsageLimit::PerEntity { count, reset }
        | UsageLimit::PerEntityOnCapture { count, reset }
        | UsageLimit::PerCardDefPerPlayer { count, reset }
        | UsageLimit::PerEntityPerPlayer { count, reset }
        | UsageLimit::PerEntityPerPlayerOnCapture { count, reset } => (count, reset),
    };
    if *count == 0 {
        return Err(invalid("usage limit count must be positive"));
    }
    if let UsageReset::OnEvent { event } = reset {
        check_event(ctx, &Scope::default(), event)?;
    }
    Ok(())
}

fn check_subroutine(ctx: &Context<'_>, subroutine: &Subroutine) -> Check {
    let mut scope = Scope {
        inside_subroutine: true,
        return_type: subroutine.return_type,
        ..Scope::default()
    };
    for parameter in &subroutine.parameters {
        require_name(&parameter.name, "subroutine parameter")?;
        if scope
            .inputs
            .insert(parameter.name.clone(), parameter.register_type)
            .is_some()
        {
            return Err(invalid(format!(
                "duplicate parameter {:?} in subroutine {:?}",
                parameter.name, subroutine.id
            )));
        }
    }
    check_body(ctx, &mut scope, &subroutine.body)?;
    if subroutine.return_type.is_some() && !returns_on_all_paths(&subroutine.body) {
        return Err(invalid(format!(
            "subroutine {:?} must return its declared value on all paths",
            subroutine.id
        )));
    }
    Ok(())
}

fn check_zones(ctx: &Context<'_>, zones: &[String]) -> Check {
    for zone in zones {
        ctx.require("zone", zone)?;
    }
    Ok(())
}

fn check_count([min, max]: [u16; 2], kind: &str) -> Check {
    if min > max {
        return Err(invalid(format!("invalid {kind} count [{min}, {max}]")));
    }
    Ok(())
}

fn unique_names<'a>(kind: &str, names: impl IntoIterator<Item = &'a str>) -> Check {
    let mut seen = BTreeSet::new();
    for name in names {
        require_name(name, kind)?;
        if !seen.insert(name) {
            return Err(invalid(format!("duplicate {kind} {name:?}")));
        }
    }
    Ok(())
}

fn check_optional_player(ctx: &Context<'_>, scope: &Scope, player: Option<&PlayerExpr>) -> Check {
    if let Some(player) = player {
        check_player(ctx, scope, player)?;
    }
    Ok(())
}

fn check_choice(
    ctx: &Context<'_>,
    scope: &Scope,
    optional: bool,
    chooser: Option<&PlayerExpr>,
) -> Check {
    if chooser.is_some() && !optional {
        return Err(invalid("a chooser requires an optional effect"));
    }
    check_optional_player(ctx, scope, chooser)
}

fn check_condition(ctx: &Context<'_>, scope: &Scope, condition: Option<&BoolExpr>) -> Check {
    if let Some(condition) = condition {
        check_bool(ctx, scope, condition)?;
    }
    Ok(())
}
