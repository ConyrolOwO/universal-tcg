//! Rebuild the declarative part of an already paid spell. CR 750–755.
//! The cursor replays a private draft, never an extra play or a cost election.

use super::*;
use tcg_ir::vm::{ChoiceAnswer, ChoiceKind, SelectionVisibility};

#[derive(Debug)]
enum Stop {
    Choice(ChoiceKind),
    Illegal,
}
type Step<T> = Result<T, Stop>;

struct Cursor<'a>(&'a [ChoiceAnswer]);

impl Cursor<'_> {
    fn pick(&mut self, candidates: Vec<u32>) -> Step<u32> {
        if candidates.is_empty() {
            return Err(Stop::Illegal);
        }
        let Some((first, rest)) = self.0.split_first() else {
            return Err(Stop::Choice(ChoiceKind::Modes { candidates }));
        };
        self.0 = rest;
        match first {
            ChoiceAnswer::Mode(pick) if candidates.contains(pick) => Ok(*pick),
            _ => Err(Stop::Illegal),
        }
    }

    fn entity(&mut self, candidates: Vec<EntityRef>, optional: bool) -> Step<Option<EntityRef>> {
        if candidates.is_empty() {
            return if optional {
                Ok(None)
            } else {
                Err(Stop::Illegal)
            };
        }
        let Some((first, rest)) = self.0.split_first() else {
            let visibility = SelectionVisibility::Public;
            let ballot = if optional {
                ChoiceKind::Entities {
                    candidates,
                    min: 0,
                    max: 1,
                    visibility,
                }
            } else {
                ChoiceKind::Entity {
                    candidates,
                    visibility,
                }
            };
            return Err(Stop::Choice(ballot));
        };
        self.0 = rest;
        if let ChoiceAnswer::Entities(selected) = first {
            match selected.as_slice() {
                [object] if candidates.contains(object) => return Ok(Some(*object)),
                [] if optional => return Ok(None),
                _ => {}
            }
        }
        Err(Stop::Illegal)
    }
}

pub(crate) enum Redeclaration {
    Offer(ChoiceKind),
    Complete(Box<CastSpell>, Vec<Vec<EntityRef>>),
}

struct Rebuilt {
    spell: CastSpell,
    secondary: Vec<Vec<EntityRef>>,
}

fn possibilities(kind: &ChoiceKind) -> Vec<ChoiceAnswer> {
    match kind {
        ChoiceKind::Modes { candidates } => {
            candidates.iter().copied().map(ChoiceAnswer::Mode).collect()
        }
        ChoiceKind::Entity { candidates, .. } | ChoiceKind::Entities { candidates, .. } => {
            let mut answers = Vec::new();
            if matches!(kind, ChoiceKind::Entities { min: 0, .. }) {
                answers.push(ChoiceAnswer::Entities(Vec::new()));
            }
            answers.extend(candidates.iter().map(|&o| ChoiceAnswer::Entities(vec![o])));
            answers
        }
        _ => unreachable!(),
    }
}

impl Spells<'_> {
    /// Explore only to the first legal completion of each candidate. A partial
    /// declaration with no continuation must never be published (CR 753.2).
    pub(crate) fn redeclare(
        &self,
        world: &WorldState,
        view: &impl ExprHost,
        priority: &Priority<impl SpellChainItem>,
        id: ChainId,
        spell: &CastSpell,
        answers: &[ChoiceAnswer],
    ) -> Option<Redeclaration> {
        let probe = |p: &[ChoiceAnswer]| {
            self.rebuild_declaration(world, view, priority, id, spell, Cursor(p))
        };
        let mut choice = match probe(answers) {
            Ok(item) => {
                return Some(Redeclaration::Complete(
                    Box::new(item.spell),
                    item.secondary,
                ));
            }
            Err(Stop::Illegal) => return None,
            Err(Stop::Choice(kind)) => kind,
        };
        let mut path = answers.to_vec();
        let mut possible = |answer: ChoiceAnswer| {
            path.push(answer);
            let ok = can_finish(&mut path, &probe);
            path.pop();
            ok
        };
        match &mut choice {
            ChoiceKind::Modes { candidates } => {
                candidates.retain(|&n| possible(ChoiceAnswer::Mode(n)));
                if candidates.is_empty() {
                    return None;
                }
            }
            ChoiceKind::Entity { candidates, .. } => {
                candidates.retain(|&o| possible(ChoiceAnswer::Entities(vec![o])));
                if candidates.is_empty() {
                    return None;
                }
            }
            ChoiceKind::Entities {
                candidates,
                min,
                max,
                ..
            } => {
                *min = u16::from(!possible(ChoiceAnswer::Entities(vec![])));
                candidates.retain(|&o| possible(ChoiceAnswer::Entities(vec![o])));
                if candidates.is_empty() {
                    if *min > 0 {
                        return None;
                    }
                    *max = 0;
                }
            }
            _ => unreachable!(),
        }
        Some(Redeclaration::Offer(choice))
    }

    fn rebuild_declaration(
        &self,
        world: &WorldState,
        host: &impl ExprHost,
        priority: &Priority<impl SpellChainItem>,
        id: ChainId,
        spell: &CastSpell,
        mut choices: Cursor<'_>,
    ) -> Step<Rebuilt> {
        let spec = self
            .cached_play(spell.definition)
            .map_err(|_| Stop::Illegal)?
            .ok_or(Stop::Illegal)?;
        let actor = spell.paid.actor;
        let source = spell.paid.source;
        let mut out = spell.clone();
        let empty = Bindings::new();
        let blank = TargetBindings::new();
        let eval = EvalContext {
            program: spec.program(),
            pack: self.pack,
            host,
            actor,
            source,
            targets: &blank,
            registers: &empty,
            inputs: &empty,
        };
        let locked = spell.origin.locked_target_zone(spec);
        out.paid.targets.clear();
        out.declared_objects.clear();
        out.paid.modes.clear();
        out.chain_target = None;
        out.extra_chain_targets.clear();
        out.zone_first = None;
        out.declared_zone = None;
        out.extra_zones.clear();
        if spell.declared_player.is_some() {
            let other = host.opponent(actor).ok_or(Stop::Illegal)?;
            choices.pick(vec![u32::from(other.index())])?;
            out.declared_player = Some(other);
        }
        let executions = if spec.modes.is_some() {
            spell.paid.modes.len()
        } else {
            usize::from(spell.execution_count)
        };
        for index in 0..executions {
            let mut bound = TargetBindings::new();
            // Per-mode chain and destination declarations use independent,
            // dense streams. A preceding mode may require neither.
            let (roles, declared_zone, chain_target) = if let Some(modes) = &spec.modes {
                let original = executions.saturating_sub(usize::from(spell.base_repeats));
                let allowed = modes
                    .options
                    .iter()
                    .enumerate()
                    .filter(|(i, m)| {
                        (!modes.distinct
                            || index >= original
                            || !out.paid.modes.contains(&(*i as u16)))
                            && m.condition
                                .is_none_or(|test| eval.bool(test.index) == Ok(true))
                    })
                    .map(|(i, _)| i as u32)
                    .collect();
                let picked = choices.pick(allowed)? as u16;
                out.paid.modes.push(picked);
                let mode = &modes.options[usize::from(picked)];
                (
                    &mode.targets,
                    mode.declared_zone.as_ref(),
                    mode.chain_target.as_ref(),
                )
            } else {
                (
                    &spec.targets,
                    spec.declared_zone.as_ref(),
                    spec.chain_target.as_ref(),
                )
            };
            let first = if let Some(rule) = spec.zone_first {
                let site = pack_symbol(self.pack, "relation", "site").ok_or(Stop::Illegal)?;
                let mut zones = Vec::new();
                for field in host
                    .zone_members(self.zones.battlefield_cards)
                    .unwrap_or_default()
                {
                    let Some(z) = host.associated_zone(site, field) else {
                        continue;
                    };
                    if !self.zones.is_battlefield(world, z)
                        || host.zone_kind(z) != Some(rule.zone_kind.id)
                        || (rule.actor_controlled && host.controller(field) != Some(actor))
                        || (rule.use_locked_zone
                            && matches!(spell.origin,SpellOrigin::Concealed{site,..} if z!=site))
                        || rule.actor_object_type.is_some_and(|typ| {
                            !host
                                .zone_members(z)
                                .unwrap_or_default()
                                .into_iter()
                                .any(|o| {
                                    host.controller(o) == Some(actor)
                                        && host.has_card_type(o, typ.id) == Some(true)
                                })
                        })
                    {
                        continue;
                    }
                    zones.push(u32::from(z.0));
                }
                if let Some(kind) = rule.opponent_zone_kind
                    && let Some(zone) = host
                        .opponent(actor)
                        .and_then(|a| self.zones.owned(a, SeatZone::Base))
                    && host.zone_kind(zone) == Some(kind.id)
                {
                    zones.push(u32::from(zone.0));
                }
                let z = ZoneId(choices.pick(zones)? as u8);
                let first = rule.bind_choice(host, z).ok_or(Stop::Illegal)?;
                if index == 0 {
                    out.zone_first = Some(first)
                } else {
                    out.extra_zones.push(ExecutionZone::First(first))
                }
                Some(z)
            } else {
                None
            };
            for rule in roles {
                let ctx = EvalContext {
                    targets: &bound,
                    ..eval
                };
                // The first target of a concealed cross-location pair is
                // restricted to the site even under a declared target scope.
                let zone = match spell.origin {
                    SpellOrigin::Concealed { site, .. }
                        if spec.ordered_pair.is_some_and(|pair| {
                            pair.distinct_locations && pair.first == rule.bind
                        }) =>
                    {
                        Some(site)
                    }
                    _ => self.fixed_trash(&ctx, rule),
                };
                let mut pool = self
                    .matching_targets(world, &ctx, rule, zone)
                    .map_err(|_| Stop::Illegal)?;
                pool.retain(|&o| {
                    locked.is_none_or(|z| self.at_site(host, o, z))
                        && first.zip(spec.zone_first).is_none_or(|(z, f)| {
                            f.target.index != rule.bind.index || f.allows_target(host, z, o)
                        })
                });
                if let Some(pair) = spec.ordered_pair.filter(|p| p.second == rule.bind) {
                    let left = bound
                        .get(&pair.first.index)
                        .and_then(|v| v.first())
                        .copied()
                        .ok_or(Stop::Illegal)?;
                    pool = pair.second_options(left, &pool, |a, b| {
                        (!pair.same_controller
                            || host
                                .controller(a)
                                .is_some_and(|owner| host.controller(b) == Some(owner)))
                            && (!pair.same_location
                                || host
                                    .entity_zone(a)
                                    .is_some_and(|zone| host.entity_zone(b) == Some(zone)))
                            && (!pair.distinct_locations
                                || host
                                    .entity_zone(a)
                                    .is_some_and(|zone| host.entity_zone(b) != Some(zone)))
                    });
                }
                let mut max = usize::from(rule.count[1]).min(pool.len());
                if let Some(limit) = rule.count_at_most_stat {
                    let val = bound
                        .get(&limit.source_target.index)
                        .and_then(|v| v.first())
                        .and_then(|&o| host.derived_stat(o, limit.stat.id))
                        .ok_or(Stop::Illegal)?;
                    max = max.min(val.max(0) as usize);
                }
                let required = !pool.is_empty()
                    && declared_zone.and_then(|zone| zone.required_if_available) == Some(rule.bind);
                let mut min = usize::from(rule.count[0]).max(usize::from(required));
                if target_payment::count_power(spec).is_some() {
                    // The originally elected additional payment still fixes
                    // the number of targets in this execution (CR 752.2).
                    let paid_count = spell
                        .paid
                        .targets
                        .get(out.paid.targets.len())
                        .ok_or(Stop::Illegal)?
                        .objects
                        .len();
                    min = min.max(paid_count);
                    max = max.min(paid_count);
                }
                if min > max {
                    return Err(Stop::Illegal);
                }
                let mut objects = Vec::new();
                while objects.len() < max {
                    let Some(next) = choices.entity(pool.clone(), objects.len() >= min)? else {
                        break;
                    };
                    objects.push(next);
                    // A nonnegative budget can never recover from an invalid
                    // prefix. Prune it before exploring further permutations.
                    if rule.stat_budget.is_some()
                        && rule
                            .group_constraint
                            .is_some_and(|c| ctx.group(c.index, &objects) != Ok(true))
                    {
                        return Err(Stop::Illegal);
                    }
                    pool.retain(|&o| {
                        o != next
                            && (rule.distinct_zones.is_none()
                                || host.entity_zone(next) != host.entity_zone(o))
                    });
                }
                bound.insert(rule.bind.index, objects.clone());
                let ctx = EvalContext {
                    targets: &bound,
                    ..eval
                };
                if rule
                    .group_constraint
                    .is_some_and(|c| ctx.group(c.index, &objects) != Ok(true))
                {
                    return Err(Stop::Illegal);
                }
                out.declared_objects.extend_from_slice(&objects);
                out.paid.targets.push(TargetSelection {
                    spec: rule.into(),
                    objects,
                });
            }
            if let Some(rule) = declared_zone {
                let mut choose = |rule: &tcg_ir::play_spec::declared_zone::DeclaredZoneRef<'_>| {
                    let mut options = rule.options(world, host, &bound);
                    // Only occupied game slots are active battlefield choices.
                    options.retain(|&zone| {
                        host.zone_kind(zone) != pack_symbol(self.pack, "zone", "battlefield")
                            || self.zones.is_battlefield(world, zone)
                    });
                    let z = choices.pick(options.iter().map(|z| u32::from(z.0)).collect())?;
                    rule.choose(world, host, &bound, ZoneId(z as u8))
                        .ok_or(Stop::Illegal)
                };
                let mut picked = choose(rule)?;
                if let Some(next) = rule.next_role() {
                    picked = picked.followed_by(choose(&next)?).ok_or(Stop::Illegal)?;
                }
                if out.declared_zone.is_none() {
                    out.declared_zone = Some(picked)
                } else {
                    out.extra_zones.push(ExecutionZone::Declared(picked))
                }
            }
            if let Some(rule) = chain_target {
                let ctx = EvalContext {
                    targets: &bound,
                    ..eval
                };
                let items = finalized_items(priority, Some(id));
                let targets = rule.options(&ctx, &items).map_err(|_| Stop::Illegal)?;
                let target = choices.pick(targets)?;
                let picked = rule
                    .choose(&ctx, &items, target)
                    .map_err(|_| Stop::Illegal)?
                    .ok_or(Stop::Illegal)?;
                if out.chain_target.is_none() {
                    out.chain_target = Some(picked)
                } else {
                    out.extra_chain_targets.push(picked)
                }
            }
        }
        // CR 752.2 keeps the original disclosure and its donor. The
        // resulting secondary targets are nevertheless choices (CR 752.1).
        let mut secondary = Vec::new();
        if let Some(rule) = spec.object_disclosure.and_then(|d| d.secondary)
            && pack_symbol(self.pack, "counter", "object_disclosed")
                .and_then(|kind| host.counter(source, kind))
                .is_some_and(|n| n > 0)
        {
            let roster: Vec<_> = (0..world.zone_count())
                .map(ZoneId)
                .filter(|&zone| host.zone_kind(zone) == Some(rule.zone.id))
                .flat_map(|zone| host.zone_members(zone).into_iter().flatten())
                .filter(|&o| host.has_card_type(o, rule.card_type.id) == Some(true))
                .collect();
            for _ in 0..executions {
                let mut selected = Vec::new();
                let mut remaining = roster.clone();
                while selected.len() < usize::from(rule.maximum) {
                    let Some(card) = choices.entity(remaining.clone(), true)? else {
                        break;
                    };
                    selected.push(card);
                    remaining.retain(|&o| o != card);
                }
                out.record_target_declarations(&selected);
                secondary.push(selected);
            }
        }
        if !choices.0.is_empty() {
            return Err(Stop::Illegal);
        }
        Ok(Rebuilt {
            spell: out,
            secondary,
        })
    }
}

fn can_finish(
    path: &mut Vec<ChoiceAnswer>,
    probe: &impl Fn(&[ChoiceAnswer]) -> Step<Rebuilt>,
) -> bool {
    match probe(path) {
        Ok(_) => true,
        Err(Stop::Illegal) => false,
        Err(Stop::Choice(kind)) => possibilities(&kind).into_iter().any(|p| {
            path.push(p);
            let ok = can_finish(path, probe);
            path.pop();
            ok
        }),
    }
}
