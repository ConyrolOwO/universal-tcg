//! V2 automatic payment. Publicly legal payments stay native transactions.
//! Hand colours are a tie-breaker for one future payment, never a legality test.

use super::*;
use std::cmp::Reverse;
use tcg_ir::{activation_spec::read_activation_spec, play_spec::PaymentRef};
use tcg_pack::symbol_tag;

const N: usize = RuneDomain::ALL.len();

#[derive(Clone, Copy)]
struct Need {
    mask: u8,
    amount: u32,
    energy: u32,
}

impl Need {
    fn new(domains: &[RuneDomain], amount: u32, energy: u32) -> Option<Self> {
        let mask = domains.iter().fold(0, |bits, d| bits | (1 << *d as usize));
        (amount > 0 && mask != 0 && mask != (1 << N) - 1).then_some(Self {
            mask,
            amount,
            energy,
        })
    }

    fn matching(self, inventory: &[u32; N]) -> u32 {
        inventory
            .iter()
            .enumerate()
            .filter(|(i, _)| self.mask & (1 << i) != 0)
            .fold(0u32, |sum, (_, x)| sum.saturating_add(*x))
    }
}

#[derive(Default)]
struct CardHints {
    play: Option<Need>,
    skills: Vec<Need>,
}

pub(super) struct Hints {
    zones: Zones,
    cards: Vec<CardHints>,
}

impl Hints {
    pub(super) fn read(pack: &ArchivedGamePack, zones: Zones, power: [ResourceId; N]) -> Self {
        let domain = |id| {
            RuneDomain::ALL
                .into_iter()
                .find(|d| u32::from(power[*d as usize].0) == id)
        };
        let cards = pack
            .cards
            .iter()
            .enumerate()
            .map(|(i, card)| {
                let id = CardDefId(i as u32);
                let play = printed_box(pack, id).ok().and_then(|cost| {
                    let (amount, domains) = cost.power.printed();
                    Need::new(domains, amount, cost.energy)
                });
                let mut skills = Vec::new();
                let start = card.slots.start.to_native();
                for slot in start..start + card.slots.len.to_native() {
                    if !matches!(
                        pack.bytecode.slots[slot as usize].kind,
                        tcg_pack::ArchivedSlotKind::Effect
                    ) {
                        continue;
                    }
                    let Ok(Some(spec)) = read_activation_spec(pack, id, slot) else {
                        continue;
                    };
                    let constant = |index| {
                        let program = spec.program();
                        if program.node(index).ok()?.tag.to_native() != symbol_tag("constant") {
                            return None;
                        }
                        let field = program
                            .node_fields(index)
                            .ok()?
                            .iter()
                            .find(|c| c.key.to_native() == symbol_tag("value"))?;
                        printed_amount(&field.value)
                    };
                    for stage in &spec.cost.stages {
                        let energy = stage
                            .payments
                            .iter()
                            .find_map(|p| match p {
                                PaymentRef::Resource {
                                    resource, amount, ..
                                } if resource.name == "energy" => constant(amount.index),
                                _ => None,
                            })
                            .unwrap_or_default();
                        for p in &stage.payments {
                            let need = match p {
                                PaymentRef::Resource {
                                    resource, amount, ..
                                } => domain(resource.id)
                                    .and_then(|d| Need::new(&[d], constant(amount.index)?, energy)),
                                PaymentRef::AnyResource {
                                    resources, amount, ..
                                } => resources
                                    .iter()
                                    .map(|r| domain(r.id))
                                    .collect::<Option<Vec<_>>>()
                                    .and_then(|ds| Need::new(&ds, constant(amount.index)?, energy)),
                                _ => None,
                            };
                            skills.extend(need);
                        }
                    }
                }
                CardHints { play, skills }
            })
            .collect();
        Self { zones, cards }
    }

    fn visible(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: Option<EntityRef>,
        energy: u32,
    ) -> Vec<Need> {
        let mut needs = Vec::new();
        // No draw pile, opponent hand, face-down battlefield or private simulation.
        for role in [
            SeatZone::Hand,
            SeatZone::Champion,
            SeatZone::Legend,
            SeatZone::Base,
        ] {
            let Some(entities) = self.zones.owned(actor, role).and_then(|z| world.members(z))
            else {
                continue;
            };
            for &entity in entities {
                if source.is_some_and(|s| s.entity == entity) {
                    continue;
                }
                let Some(card) = world.entity(entity) else {
                    continue;
                };
                if card.controller != actor {
                    continue;
                }
                let Some(h) = self.cards.get(card.definition.0 as usize) else {
                    continue;
                };
                if matches!(role, SeatZone::Hand | SeatZone::Champion) {
                    needs.extend(h.play.filter(|n| n.energy <= energy));
                } else if card.orientation == READY || card.orientation == EXHAUSTED {
                    needs.extend(h.skills.iter().filter(|n| n.energy <= energy).copied());
                }
            }
        }
        needs
    }
}

pub(super) fn taps(
    available: &[LiveRune],
    recycle: &[EntityRef],
    missing: usize,
) -> Vec<EntityRef> {
    let mut taps: Vec<_> = available
        .iter()
        .filter(|r| r.ready && recycle.contains(&r.source))
        .map(|r| r.source)
        .collect();
    let extra = missing.saturating_sub(taps.len());
    taps.extend(
        available
            .iter()
            .filter(|r| r.ready && !recycle.contains(&r.source))
            .take(extra)
            .map(|r| r.source),
    );
    taps
}

fn select(
    runes: &[LiveRune],
    domains: &[RuneDomain],
    used: &[EntityRef],
    needs: &[Need],
    credits: [u32; N],
    wild: u32,
) -> Option<LiveRune> {
    let mut counts = [0u32; N];
    for r in runes.iter().filter(|r| !used.contains(&r.source)) {
        counts[r.domain as usize] += 1;
    }
    let inventory = std::array::from_fn(|i| counts[i].saturating_add(credits[i]));
    let mut loses = [0u32; N];
    for need in needs {
        // Only penalize making a previously payable colour requirement unpayable.
        if need.matching(&inventory).saturating_add(wild) == need.amount {
            for (i, lost) in loses.iter_mut().enumerate() {
                *lost += u32::from(need.mask & (1 << i) != 0);
            }
        }
    }
    runes
        .iter()
        .filter(|r| domains.contains(&r.domain) && !used.contains(&r.source))
        .min_by_key(|r| {
            (
                loses[r.domain as usize],
                r.ready,
                Reverse(counts[r.domain as usize]),
            )
        })
        .copied()
}

impl PowerPlan<'_> {
    pub(super) fn automatic(
        &mut self,
        world: &WorldState,
        source: Option<EntityRef>,
        cost: &BoxCost,
    ) -> Option<()> {
        let (printed, domains) = cost.power.printed();
        let rainbow = cost.power.rainbow();
        let energy = self
            .pools
            .amount(self.actor, self.rules.energy)?
            .saturating_add(self.runes.iter().filter(|r| r.ready).count() as u32)
            .saturating_sub(cost.energy);
        let mut hints = None;
        for (mut missing, allowed) in [(printed, domains), (rainbow, &RuneDomain::ALL[..])] {
            if missing == 0 {
                continue;
            }
            if allowed.is_empty() {
                return None;
            }
            let mut seen = [false; N];
            for &d in allowed {
                if std::mem::replace(&mut seen[d as usize], true) {
                    return None;
                }
                missing = self.take_stored(self.rules.power(d), missing)?;
            }
            missing = self.take_stored(self.rules.wild, missing)?;
            if missing == 0 {
                continue;
            }
            let mut credits = [0; N];
            let mut needs: &[Need] = &[];
            if allowed.len() > 1 {
                needs = hints.get_or_insert_with(|| {
                    self.rules
                        .hints
                        .as_ref()
                        .map(|h| h.visible(world, self.actor, source, energy))
                        .unwrap_or_default()
                });
                for d in RuneDomain::ALL {
                    let id = self.rules.power(d);
                    let spent = self
                        .spend
                        .iter()
                        .find_map(|&(r, n)| (r == id).then_some(n))
                        .unwrap_or_default();
                    credits[d as usize] = self.pools.amount(self.actor, id)?.saturating_sub(spent);
                }
            }
            // Every eligible floating credit (including Wild) is now reserved.
            for _ in 0..missing {
                let r = select(self.runes, allowed, &self.recycle, needs, credits, 0)?;
                self.recycle.push(r.source);
                self.record_spend(self.rules.power(r.domain), 1);
            }
        }
        Some(())
    }
}

impl RuneRules {
    /// Extra modal/target Power is recorded in a separate payment component.
    /// Never reuse a paid rune or tap one already tapped by the base component.
    pub(crate) fn auto_flex(
        &self,
        world: &WorldState,
        actor: SeatId,
        reserved: &[&Payment],
        amount: u32,
    ) -> Option<Vec<Payment>> {
        let taken = |source, kind: RuneActionKind| {
            reserved.iter().any(|p|
            matches!(p, Payment::Produce {ability,source:used} if *used==source && *ability == kind as u16))
        };
        let available: Vec<_> = self
            .live_runes(world, actor)
            .filter(|r| !taken(r.source, RuneActionKind::Recycle))
            .map(|mut r| {
                r.ready &= !taken(r.source, RuneActionKind::Exhaust);
                r
            })
            .collect();
        let needs = self
            .hints
            .as_ref()
            .map(|h| h.visible(world, actor, None, u32::MAX))
            .unwrap_or_default();
        let mut recycle = Vec::new();
        let mut result = Vec::new();
        for _ in 0..amount {
            let rune = select(&available, &RuneDomain::ALL, &recycle, &needs, [0; N], 0)?;
            recycle.push(rune.source);
            if rune.ready {
                result.push(
                    RuneAction {
                        source: rune.source,
                        kind: RuneActionKind::Exhaust,
                    }
                    .as_payment(),
                );
            }
            result.push(
                RuneAction {
                    source: rune.source,
                    kind: RuneActionKind::Recycle,
                }
                .as_payment(),
            );
        }
        for source in recycle {
            let domain = available.iter().find(|r| r.source == source)?.domain;
            result.push(Payment::Spend {
                payer: actor,
                resource: self.power(domain),
                amount: 1,
            });
        }
        Some(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tcg_core::EntityId;

    #[test]
    fn preserve_a_payable_followup_then_break_ties_by_exhaustion_count_and_order() {
        let rune = |i, domain, ready| LiveRune {
            source: EntityRef {
                entity: EntityId(i),
                incarnation: Default::default(),
            },
            domain,
            ready,
        };
        let blue = RuneDomain::Mind;
        let green = RuneDomain::Calm;
        let mut live = [
            rune(0, green, false),
            rune(1, blue, false),
            rune(2, blue, false),
        ];
        let pick = |runes: &[LiveRune], used: &[EntityRef], needs: &[Need]| {
            select(runes, &RuneDomain::ALL, used, needs, [0; N], 0)
                .unwrap()
                .source
        };
        assert_eq!(pick(&live, &[], &[]), live[1].source);
        // Re-evaluate the number of survivors on each rainbow payment.
        assert_eq!(pick(&live, &[live[1].source], &[]), live[0].source);
        assert_eq!(
            pick(&live, &[], &[Need::new(&[blue], 2, 0).unwrap()]),
            live[0].source
        );
        assert_eq!(
            pick(&live, &[], &[Need::new(&[blue], 3, 0).unwrap()]),
            live[1].source
        );
        live[1].ready = true;
        live[2].ready = true;
        assert_eq!(pick(&live, &[], &[]), live[0].source);
        assert!(select(&live, &[RuneDomain::Body], &[], &[], [0; N], 0).is_none());
    }
}
