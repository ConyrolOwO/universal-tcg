use crate::ir::{
    expr::{
        BoolExpr, EntityExpr, EntitySetExpr, FilterExpr, GroupExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::RegisterType,
};

use super::{Check, Context, Scope, invalid, require_name};

pub(super) fn check_entity(_ctx: &Context<'_>, scope: &Scope, expr: &EntityExpr) -> Check {
    match expr {
        EntityExpr::SelfEntity {} => Ok(()),
        EntityExpr::CurrentTarget {} | EntityExpr::RootCandidate {} if scope.candidate => Ok(()),
        EntityExpr::CurrentTarget {} => Err(invalid("current_target 只在候选实体的作用域内可用")),
        EntityExpr::RootCandidate {} => Err(invalid("root_candidate 只在候选实体的作用域内可用")),
        EntityExpr::Register { name } => scope.register(name, RegisterType::Entity),
        EntityExpr::Target { bind } => scope.target(bind, true),
        EntityExpr::Input { name } => scope.input(name, RegisterType::Entity),
    }
}

pub(super) fn check_set(ctx: &Context<'_>, scope: &Scope, expr: &EntitySetExpr) -> Check {
    match expr {
        EntitySetExpr::Register { name } => scope.register(name, RegisterType::EntitySet),
        EntitySetExpr::Target { bind } => scope.target(bind, false),
        EntitySetExpr::Input { name } => scope.input(name, RegisterType::EntitySet),
        EntitySetExpr::Entities { entities } => entities
            .iter()
            .try_for_each(|entity| check_entity(ctx, scope, entity)),
        EntitySetExpr::Matching { filter } => check_filter(ctx, scope, filter),
        EntitySetExpr::Filtered { entities, filter } => {
            check_set(ctx, scope, entities)?;
            check_filter(ctx, scope, filter)
        }
        EntitySetExpr::ZoneMembers { zone, filter } => {
            check_zone(ctx, scope, zone)?;
            check_filter(ctx, scope, filter)
        }
        EntitySetExpr::ZonePrefix {
            zone, stop_after, ..
        } => {
            check_zone(ctx, scope, zone)?;
            if let Some(filter) = stop_after {
                check_filter(ctx, scope, filter)?;
            }
            Ok(())
        }
    }
}

pub(super) fn check_player(ctx: &Context<'_>, scope: &Scope, expr: &PlayerExpr) -> Check {
    match expr {
        PlayerExpr::Actor {} => Ok(()),
        PlayerExpr::Opponent { player } => check_player(ctx, scope, player),
        PlayerExpr::Controller { entity } | PlayerExpr::Owner { entity } => {
            check_entity(ctx, scope, entity)
        }
        PlayerExpr::Register { name } => scope.register(name, RegisterType::Player),
        PlayerExpr::Input { name } => scope.input(name, RegisterType::Player),
        PlayerExpr::OutcomeLkiController { outcome } | PlayerExpr::OutcomeLkiOwner { outcome } => {
            scope.register(outcome, RegisterType::IntentOutcome)
        }
    }
}

pub(super) fn check_zone(ctx: &Context<'_>, scope: &Scope, expr: &ZoneExpr) -> Check {
    match expr {
        ZoneExpr::ZoneKind { zone } => ctx.require("zone", zone),
        ZoneExpr::Owned { zone, owner } => {
            ctx.require("zone", zone)?;
            check_player(ctx, scope, owner)
        }
        ZoneExpr::EntityZone { entity } => check_entity(ctx, scope, entity),
        ZoneExpr::Associated { entity, relation } => {
            ctx.require("relation", relation)?;
            check_entity(ctx, scope, entity)
        }
        ZoneExpr::Register { name } => scope.register(name, RegisterType::Zone),
        ZoneExpr::Input { name } => scope.input(name, RegisterType::Zone),
        ZoneExpr::OutcomeDestination { outcome } | ZoneExpr::OutcomeLkiZone { outcome } => {
            scope.register(outcome, RegisterType::IntentOutcome)
        }
    }
}

pub(super) fn check_filter(ctx: &Context<'_>, scope: &Scope, expr: &FilterExpr) -> Check {
    let mut candidate_scope;
    let scope = if scope.candidate {
        scope
    } else {
        candidate_scope = scope.clone();
        candidate_scope.candidate = true;
        &candidate_scope
    };

    match expr {
        FilterExpr::Any {}
        | FilterExpr::IsToken {}
        | FilterExpr::MovedThisTurn {}
        | FilterExpr::Orientation { .. } => Ok(()),
        FilterExpr::Entity { entity }
        | FilterExpr::SameAllocation { entity }
        | FilterExpr::SameDefinition { entity }
        | FilterExpr::SamePrintedName { entity } => check_entity(ctx, scope, entity),
        FilterExpr::PrintedListContains {
            field,
            item_field,
            value,
        } => {
            require_name(field, "printed list field")?;
            if let Some(item_field) = item_field {
                require_name(item_field, "printed list item field")?;
            }
            require_name(value, "printed list value")
        }
        FilterExpr::InSet { entities } => check_set(ctx, scope, entities),
        FilterExpr::InZone { zone } => check_zone(ctx, scope, zone),
        FilterExpr::ZoneKind { zone } => ctx.require("zone", zone),
        FilterExpr::CardIdentity { card } => ctx.require("card", card),
        FilterExpr::CardType { card_type } => ctx.require("card_type", card_type),
        FilterExpr::Trait { trait_name } => ctx.require("trait", trait_name),
        FilterExpr::Keyword { keyword } => ctx.require("keyword", keyword),
        FilterExpr::ControlledBy { player } | FilterExpr::OwnedBy { player } => {
            check_player(ctx, scope, player)
        }
        FilterExpr::RelatedTo { relation, entity }
        | FilterExpr::RelatedFrom { relation, entity } => {
            ctx.require("relation", relation)?;
            check_entity(ctx, scope, entity)
        }
        FilterExpr::Compare { left, right, .. } => {
            check_int(ctx, scope, left)?;
            check_int(ctx, scope, right)
        }
        FilterExpr::All { filters } | FilterExpr::AnyOf { filters } => filters
            .iter()
            .try_for_each(|filter| check_filter(ctx, scope, filter)),
        FilterExpr::Not { filter } => check_filter(ctx, scope, filter),
        FilterExpr::AtDeclaration { .. } => Err(invalid(
            "a declaration-only filter must be a top-level target conjunct",
        )),
    }
}

pub(super) fn check_target_filter(ctx: &Context<'_>, scope: &Scope, expr: &FilterExpr) -> Check {
    let check_conjunct = |expr: &FilterExpr| match expr {
        FilterExpr::AtDeclaration { filter } => check_filter(ctx, scope, filter),
        _ => check_filter(ctx, scope, expr),
    };
    match expr {
        FilterExpr::All { filters } => filters.iter().try_for_each(check_conjunct),
        _ => check_conjunct(expr),
    }
}

pub(super) fn check_int(ctx: &Context<'_>, scope: &Scope, expr: &IntExpr) -> Check {
    match expr {
        IntExpr::Constant { .. } => Ok(()),
        IntExpr::Register { name } => scope.register(name, RegisterType::Int),
        IntExpr::Input { name } => scope.input(name, RegisterType::Int),
        IntExpr::Count { entities } => check_set(ctx, scope, entities),
        IntExpr::MaxStat { entities, stat }
        | IntExpr::SumStat { entities, stat }
        | IntExpr::SumPrintedStat { entities, stat } => {
            ctx.require("stat", stat)?;
            check_set(ctx, scope, entities)
        }
        IntExpr::If {
            condition,
            then,
            otherwise,
        } => {
            check_bool(ctx, scope, condition)?;
            check_int(ctx, scope, then)?;
            check_int(ctx, scope, otherwise)
        }
        IntExpr::DerivedStat { entity, stat } | IntExpr::PrintedStat { entity, stat } => {
            ctx.require("stat", stat)?;
            check_entity(ctx, scope, entity)
        }
        IntExpr::Counter { entity, counter } => {
            ctx.require("counter", counter)?;
            check_entity(ctx, scope, entity)
        }
        IntExpr::PlayerResource { player, resource } => {
            ctx.require("resource", resource)?;
            check_player(ctx, scope, player)
        }
        IntExpr::PlayerMetric { player, metric } => {
            ctx.require("metric", metric)?;
            check_player(ctx, scope, player)
        }
        IntExpr::OutcomeActualCount { outcome } | IntExpr::OutcomeExcess { outcome } => {
            scope.register(outcome, RegisterType::IntentOutcome)
        }
        IntExpr::OutcomeLkiStat { outcome, stat } => {
            ctx.require("stat", stat)?;
            scope.register(outcome, RegisterType::IntentOutcome)
        }
        IntExpr::Add { left, right }
        | IntExpr::Subtract { left, right }
        | IntExpr::Multiply { left, right }
        | IntExpr::Divide { left, right }
        | IntExpr::Remainder { left, right }
        | IntExpr::Min { left, right }
        | IntExpr::Max { left, right } => {
            check_int(ctx, scope, left)?;
            check_int(ctx, scope, right)
        }
        IntExpr::Negate { value } => check_int(ctx, scope, value),
    }
}

pub(super) fn check_bool(ctx: &Context<'_>, scope: &Scope, expr: &BoolExpr) -> Check {
    match expr {
        BoolExpr::Constant { .. } => Ok(()),
        BoolExpr::Register { name } => scope.register(name, RegisterType::Bool),
        BoolExpr::Input { name } => scope.input(name, RegisterType::Bool),
        BoolExpr::Not { value } => check_bool(ctx, scope, value),
        BoolExpr::All { conditions } | BoolExpr::Any { conditions } => conditions
            .iter()
            .try_for_each(|condition| check_bool(ctx, scope, condition)),
        BoolExpr::Compare { left, right, .. } => {
            check_int(ctx, scope, left)?;
            check_int(ctx, scope, right)
        }
        BoolExpr::IsActivePlayer { player } => check_player(ctx, scope, player),
        BoolExpr::ZoneEquals { left, right } => {
            check_zone(ctx, scope, left)?;
            check_zone(ctx, scope, right)
        }
        BoolExpr::ZoneHasKind { zone, zone_kind } => {
            ctx.require("zone", zone_kind)?;
            check_zone(ctx, scope, zone)
        }
        BoolExpr::EntityEventThisTurn { entity, event } => {
            check_entity(ctx, scope, entity)?;
            ctx.require("event", event)
        }
        BoolExpr::Matches { entity, filter } => {
            check_entity(ctx, scope, entity)?;
            check_filter(ctx, scope, filter)
        }
        BoolExpr::HasPlayerHistory {
            player,
            history,
            excluding,
        } => {
            ctx.require("history", history)?;
            check_player(ctx, scope, player)?;
            check_entity(ctx, scope, excluding)
        }
        BoolExpr::OutcomeStatus { outcome, .. }
        | BoolExpr::HasOutcomeDestination { outcome }
        | BoolExpr::HasOutcomeLki { outcome } => {
            scope.register(outcome, RegisterType::IntentOutcome)
        }
    }
}

pub(super) fn check_group(ctx: &Context<'_>, scope: &Scope, expr: &GroupExpr) -> Check {
    match expr {
        GroupExpr::SameZone {}
        | GroupExpr::DistinctZones { .. }
        | GroupExpr::DistinctControllers {} => Ok(()),
        GroupExpr::CountAtMostStat { stat, source } => {
            ctx.require("stat", stat)?;
            check_entity(ctx, scope, source)
        }
        GroupExpr::SumStat { stat, right, .. }
        | GroupExpr::SumNonnegativeStat { stat, right, .. } => {
            ctx.require("stat", stat)?;
            check_int(ctx, scope, right)
        }
        GroupExpr::All { constraints } | GroupExpr::Any { constraints } => constraints
            .iter()
            .try_for_each(|constraint| check_group(ctx, scope, constraint)),
        GroupExpr::Not { constraint } => check_group(ctx, scope, constraint),
    }
}
