//! Tactical features derived only from the acting seat's projected board.

use tcg_core::{
    EntityRef, SeatId, ZoneId,
    observation::{CandidateAction, ObservedCard, OpaqueHandle},
    random::RngSource,
};
use tcg_ir::eval::ExprHost;
use tcg_riftbound::{
    duel::{Duel, DuelObservation, RiftboundSession, SessionRequest},
    movement::{BattlefieldControl, MoveCommand, RouteRule},
    setup::{READY, SeatZone},
};

use crate::{common::schema::MAX_CANDIDATES, riftbound::pack_store::LoadedPack};

#[derive(Clone, Copy)]
pub(super) struct Fighter {
    pub(super) handle: OpaqueHandle,
    entity: EntityRef,
    pub(super) controller: SeatId,
    zone: ZoneId,
    pub(super) might: i32,
    pub(super) health: i32,
    ready: bool,
}

impl Fighter {
    #[cfg(test)]
    pub(super) fn fixture(controller: SeatId, might: i32, health: i32) -> Self {
        Self {
            handle: OpaqueHandle::new(1).unwrap(),
            entity: EntityRef {
                entity: tcg_core::EntityId(0),
                incarnation: tcg_core::Incarnation(0),
            },
            controller,
            zone: ZoneId(0),
            might,
            health,
            ready: true,
        }
    }

    fn force(self) -> f32 {
        if self.health <= 0 {
            return 0.0;
        }
        self.might.max(0) as f32 + self.health as f32 * 0.30
    }
}

#[derive(Default)]
struct Force {
    might: i32,
    health: i32,
    count: usize,
}

impl Force {
    fn add(&mut self, fighter: Fighter) {
        if fighter.health > 0 {
            self.might += fighter.might.max(0);
            self.health += fighter.health;
            self.count += 1;
        }
    }
}

pub(super) struct Board<'a> {
    pub(super) viewer: SeatId,
    pub(super) opponent: SeatId,
    pub(super) base: ZoneId,
    pub(super) fields: &'a [BattlefieldControl],
    pub(super) points: [u32; 2],
    pub(super) held: [u32; 2],
    pub(super) fighters: Vec<Fighter>,
}

impl<'a> Board<'a> {
    pub(super) fn new<R: RngSource + Clone>(
        duel: &'a Duel<'_, R>,
        pack: &LoadedPack,
        viewer: SeatId,
        view: &DuelObservation<'_>,
    ) -> Self {
        let opponent = SeatId::new(1 - viewer.index()).expect("Riftbound duel has two seats");
        let zones = duel.zones();
        let fields = duel.battlefield_control();
        let public_zones = [viewer, opponent]
            .into_iter()
            .filter_map(|seat| zones.owned(seat, SeatZone::Base))
            .chain(fields.iter().map(|field| field.site));
        let fighters = public_zones
            .filter_map(|zone| view.cards_in(zone).map(|cards| (zone, cards)))
            .flat_map(|(zone, cards)| cards.iter().map(move |card| (zone, card)))
            .filter(|(_, card)| pack.quick_meta(card.definition).is_unit)
            .filter_map(|(zone, card)| {
                let entity = duel.visible_choice_entity(viewer, card.handle)?;
                let (might, health) = combat_stats(duel, pack, card, entity);
                Some(Fighter {
                    handle: card.handle,
                    entity,
                    controller: card.controller,
                    zone,
                    might,
                    health,
                    ready: card.orientation == READY,
                })
            })
            .collect();
        let held = [viewer, opponent].map(|seat| {
            fields
                .iter()
                .filter(|field| field.controller == Some(seat))
                .count() as u32
        });
        Self {
            viewer,
            opponent,
            base: zones
                .owned(viewer, SeatZone::Base)
                .expect("configured Base"),
            fields,
            points: [viewer, opponent].map(|seat| duel.turn().scores().points(seat).unwrap_or(0)),
            held,
            fighters,
        }
    }

    fn force_at(&self, zone: ZoneId, seat: SeatId) -> Force {
        let mut force = Force::default();
        for unit in &self.fighters {
            if unit.zone == zone && unit.controller == seat {
                force.add(*unit);
            }
        }
        force
    }

    pub(super) fn controls(&self, zone: ZoneId, seat: SeatId) -> bool {
        self.fields
            .iter()
            .any(|field| field.site == zone && field.controller == Some(seat))
    }

    pub(super) fn deploy_bonus(&self, destination: ZoneId) -> f32 {
        if !self.controls(destination, self.viewer) {
            return 0.0;
        }
        let force = self.force_at(destination, self.viewer);
        let threats = self.fighters.iter().any(|fighter| {
            fighter.controller == self.opponent && fighter.ready && fighter.might >= force.might
        });
        if self.points[0] + self.held[0] >= 8 && threats {
            2.0
        } else if threats {
            0.95
        } else {
            -0.3
        }
    }

    pub(super) fn move_bonus<R: RngSource + Clone>(&self, duel: &Duel<'_, R>, zone: ZoneId) -> f32 {
        if zone == self.base {
            return -5.0;
        }
        let mut allies = self.force_at(zone, self.viewer);
        let defenders = self.force_at(zone, self.opponent);
        let Ok(movement) = duel.prepare_move(
            MoveCommand {
                actor: self.viewer,
                destination: zone,
            },
            |_, _| RouteRule::default(),
        ) else {
            return -7.0;
        };
        let mut leaves_control = true;
        for candidate in movement.candidates() {
            if let Some(&unit) = self
                .fighters
                .iter()
                .find(|unit| unit.entity == candidate.unit)
            {
                allies.add(unit);
                if unit.zone == self.base || self.force_at(unit.zone, self.viewer).count > 1 {
                    leaves_control = false;
                }
            }
        }
        let desperation = self.points[1] + self.held[1] >= 8 && self.controls(zone, self.opponent);
        let advantage = allies.might - defenders.might;
        if self.controls(zone, self.viewer) {
            // Keep options open unless this site needs a defender now.
            return self.deploy_bonus(zone) - 3.0;
        }
        let battle = if defenders.count == 0 {
            2.6
        } else if advantage >= 2 && allies.health > defenders.might {
            2.2 + 0.24 * (advantage as f32).min(8.0)
        } else if advantage >= 0 {
            -0.7
        } else {
            -4.5 + 0.25 * (advantage as f32).max(-12.0)
        };
        battle
            + if desperation { 3.2 } else { 0.0 }
            + if self.controls(zone, self.opponent) {
                0.85
            } else {
                0.0
            }
            - if leaves_control { 4.0 } else { 0.0 }
    }

    pub(super) fn choose_move<R: RngSource + Clone>(
        &self,
        session: &RiftboundSession<'_, R>,
        request: SessionRequest,
        target: ZoneId,
        candidates: &[CandidateAction],
    ) -> Option<Vec<u16>> {
        let defenders = self.force_at(target, self.opponent);
        let mut allies = self.force_at(target, self.viewer);
        let mut options: Vec<_> = candidates
            .iter()
            .take(MAX_CANDIDATES)
            .enumerate()
            .filter_map(|(i, action)| {
                let fighter = *self
                    .fighters
                    .iter()
                    .find(|unit| Some(unit.handle) == action.subject)?;
                let protects_site = self.controls(fighter.zone, self.viewer)
                    && fighter.zone != target
                    && self.force_at(fighter.zone, self.viewer).count == 1;
                let score = fighter.force() - if protects_site { 12.0 } else { 0.0 };
                Some((i as u16, fighter, score))
            })
            .collect();
        options.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        let mut picks = Vec::new();
        for (index, fighter, value) in options {
            // Do not give away a site that is already won unless this additional unit
            // materially improves an unresolved attack.
            if !picks.is_empty() && value < 0.0 && allies.might > defenders.might {
                break;
            }
            let insert_at = picks.partition_point(|&previous| previous < index);
            picks.insert(insert_at, index);
            if !session
                .set_prefix_legality(request, &picks, MAX_CANDIDATES)
                .1
            {
                picks.remove(insert_at);
                continue;
            }
            allies.add(fighter);
            // For an empty site one unit captures it. Against defenders bring
            // a surplus that can survive the expected damage exchange.
            if defenders.count == 0
                || (allies.might >= defenders.might.saturating_add(2)
                    && allies.health > defenders.might.saturating_add(1))
            {
                break;
            }
        }
        (!picks.is_empty()).then_some(picks)
    }
}

fn combat_stats<R: RngSource + Clone>(
    duel: &Duel<'_, R>,
    pack: &LoadedPack,
    card: &ObservedCard,
    entity: EntityRef,
) -> (i32, i32) {
    let might = pack
        .might_stat
        .and_then(|stat| duel.derived_stat(entity, stat))
        .unwrap_or_else(|| i32::from(pack.quick_meta(card.definition).might))
        .clamp(0, 128);
    let damage = pack
        .damage_counter
        .and_then(|counter| duel.counter(entity, counter))
        .unwrap_or(0);
    (might, might.saturating_sub(damage.max(0)).max(0))
}

/// Spend enough to finish distinct enemy threats before assigning overflow damage.
pub(super) fn allocate(
    targets: &[Option<Fighter>],
    budget: i32,
    min_each: i32,
    max_each: i32,
    allow_unused: bool,
    actor: SeatId,
) -> Vec<(u16, i32)> {
    let len = targets.len();
    let required = i64::from(min_each) * len as i64;
    let capacity = i64::from(max_each) * len as i64;
    if min_each < 0
        || max_each < min_each
        || required > i64::from(budget)
        || (!allow_unused && capacity < i64::from(budget))
    {
        return Vec::new();
    }
    let mut amounts = vec![min_each; len];
    let mut remaining = (i64::from(budget) - required) as i32;
    let mut lethal: Vec<_> = targets
        .iter()
        .enumerate()
        .filter_map(|(i, target)| {
            let target = (*target)?;
            if target.controller == actor || target.health <= min_each || target.health > max_each {
                return None;
            }
            let needed = target.health - min_each;
            let efficiency = (target.might as f32 + 2.0) / needed as f32;
            Some((i, needed, efficiency))
        })
        .collect();
    lethal.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    for (index, needed, _) in lethal {
        if needed <= remaining {
            amounts[index] += needed;
            remaining -= needed;
        }
    }
    let mut order: Vec<_> = (0..len).collect();
    order.sort_by_key(|&i| {
        std::cmp::Reverse(targets[i].map_or((1, 0), |target| {
            if target.controller == actor {
                (0, 0)
            } else if target.health > amounts[i] {
                (3, target.might)
            } else {
                (2, target.might)
            }
        }))
    });
    for index in order {
        let cap = if allow_unused {
            targets[index]
                .filter(|target| target.controller != actor)
                .map_or(amounts[index], |target| max_each.min(target.health))
        } else {
            max_each
        };
        let extra = (cap - amounts[index]).max(0).min(remaining);
        amounts[index] += extra;
        remaining -= extra;
    }
    amounts
        .into_iter()
        .enumerate()
        .filter(|&(_, amount)| amount != 0)
        .map(|(index, amount)| (index as u16, amount))
        .collect()
}
