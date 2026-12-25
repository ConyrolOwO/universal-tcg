use super::world::Index;
use crate::{
    common::features::{
        RequestEntityKey, UniversalWorldIr, Verb,
        numbers::{Allocation, Domain},
    },
    common::schema::BridgeAction,
};
use std::collections::{BTreeMap, BTreeSet};
use tcg_core::{ZoneId, choice::ChoiceSchema, observation::CandidateAction, random::RngSource};
use tcg_riftbound::{
    duel::{PriorityPrompt as P, RiftboundSession, SessionPhase as Phase, SessionRequest},
    spells::SpellModalStage,
    triggers::target_ballot::TriggerTargetStage,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum Symbol {
    Verb(Verb),
    Pointer(RequestEntityKey),
    Integer(u8),
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CandidateClass {
    Wait,
    UnsupportedDeferred,
    ActivationSlot(u16),
    Executable(Verb),
}
fn mode(n: u16) -> Option<Verb> {
    [Verb::Mode1, Verb::Mode2, Verb::Mode3, Verb::Mode4]
        .get(usize::from(n))
        .copied()
}

pub fn classify(phase: Phase, c: &CandidateAction) -> Result<CandidateClass, String> {
    use Phase::Priority as Q;
    use Verb::*;
    let verb = match (phase, c.kind) {
        (Q(P::Wait(_)), _) => return Ok(CandidateClass::Wait),
        (Q(P::Choice { .. }), 0x205) => return Ok(CandidateClass::UnsupportedDeferred),
        (Q(P::Choice { .. }), 0x200 | 0x201) if c.flags & 2 != 0 => RevealOrFlip,
        (Q(P::Choice { .. }), 0x206) if c.flags & 8 != 0 => RevealOrFlip,
        (Q(P::Choice { .. }), 0x200) if c.flags & 1 != 0 => PlayAlt1,
        (Q(P::Choice { .. }), 0x201 | 0x206) if c.flags & 4 != 0 => PlayAlt1,
        (Q(P::Choice { .. }), 0x200 | 0x201 | 0x206) => Play,
        (Q(P::Choice { .. }), 0x203) => EndTurn,
        (Q(P::Choice { .. }), 0x204) => Pass,
        (Q(P::Choice { .. }), 0x207) => HideOrSet,
        (Q(P::Choice { .. }), 0x202) | (Phase::Move, 0x340) => Move,
        (Q(P::Choice { .. }), 0x208) => return Ok(CandidateClass::ActivationSlot(c.aux)),
        (
            Q(
                P::Choice { .. }
                | P::DeploymentResources { .. }
                | P::SpellResources { .. }
                | P::TriggerFee { .. },
            ),
            0x100 | 0x260,
        )
        | (Q(P::CounterEnergy { .. }), 0x299)
        | (Q(P::EquipmentCost { .. } | P::Weaponmaster { .. }), 0x28f | 0x2d0 | 0x2d1)
        | (Q(P::TriggerTarget(_) | P::TriggerZone(_)), 0x2d9) => {
            ResourceTap
        }
        (Q(P::Choice { .. } | P::DeploymentResources { .. } | P::SpellResources { .. }), 0x101)
        | (Q(P::RuneRecycle { .. }), 0x27d)
        | (Q(P::EquipmentCost { .. } | P::Weaponmaster { .. }), 0x28b)
        | (Q(P::TriggerTarget(_) | P::TriggerZone(_)), 0x2d8)
        | (Q(P::ShownPrediction { .. }), 0x28c)
        | (Q(P::Predict { .. }), 0x241) => ResourceRecycle,
        (
            Q(P::SpellModal {
                stage: SpellModalStage::Mode,
                ..
            }),
            0x27c,
        ) => mode(c.aux).unwrap_or(SelectTarget),
        (
            Q(P::SpellModal {
                stage: SpellModalStage::Target,
                ..
            }),
            0x27d,
        ) => SelectTarget,
        (
            Q(P::SpellModal {
                stage: SpellModalStage::Fees,
                ..
            }),
            0x27b,
        ) => AcceptOrPay,
        (Q(P::LinkedReplay { .. }), 0x27d) => Play,
        (Q(P::LinkedReplay { .. }), 0x27e) => DeclineOrSkip,
        (Phase::TriggerOrder, 0x341) | (Q(P::ShownPrediction { .. }), 0x28d) => ChooseOrder,
        // The single-target Deflect ballot reuses the zone ballot's payment codes.
        (Q(P::TriggerTarget(t)), 0x278) if t.stage == TriggerTargetStage::Deflect => AcceptOrPay,
        (Q(P::TriggerTarget(t)), 0x279) if t.stage == TriggerTargetStage::Deflect => DeclineOrSkip,
        (Phase::TriggerOptional, 0x342)
        | (Q(P::TriggerTarget(_)), 0x270)
        | (Q(P::TriggerZone(_)), 0x276 | 0x278)
        | (Q(P::CounterEnergy { .. }), 0x297)
        | (Q(P::ShowOff { .. }), 0x289)
        | (Q(P::TriggerFee { .. }), 0x280)
        | (Q(P::EquipmentDetach { .. }), 0x283)
        | (Q(P::SpellRepeat { .. } | P::ChainSpell { .. }), 0x221)
        | (Q(P::OptionalSpellCost { .. }), 0x288)
        | (Q(P::DeploymentPayment { .. }), 0x349)
        | (Q(P::OptionalZoneMove { .. }), 0x2c1)
        | (Q(P::DeploymentResources { .. }), 0x261)
        | (Q(P::SpellResources { .. } | P::TriggerFee { .. }), 0x223)
        | (Q(P::BattlefieldExchangeElection { .. }), 0x22e)
        | (Q(P::TokenProducer { .. }), 0x2a2) => AcceptOrPay,
        (Phase::TriggerOptional, 0x343)
        | (Q(P::TriggerTarget(_)), 0x271)
        | (Q(P::TriggerZone(_)), 0x277 | 0x279)
        | (Q(P::CounterEnergy { .. }), 0x298)
        | (Q(P::ShowOff { .. }), 0x28a)
        | (Q(P::TriggerFee { .. } | P::TriggerObjectFee { .. }), 0x281)
        | (Q(P::EquipmentDetach { .. }), 0x282)
        | (Q(P::SpellRepeat { .. } | P::ChainSpell { .. }), 0x222)
        | (Q(P::OptionalSpellCost { .. }), 0x289)
        | (Q(P::DeploymentPayment { .. }), 0x34a)
        | (Q(P::OptionalZoneMove { .. }), 0x2c2)
        | (Q(P::OrderedStrike { .. }), 0x2b0)
        | (Q(P::InstructedUnit { .. }), 0x2b2)
        | (Q(P::BattlefieldExchangeElection { .. }), 0x22f)
        | (Q(P::TokenProducer { .. }), 0x2a3) => DeclineOrSkip,
        (Q(P::DeploymentObject { .. }), 0x238)
        | (Q(P::SpellObject { .. }), 0x228)
        | (
            Q(P::TriggerObjectFee { .. } | P::TriggerFee { .. } | P::EquipmentCost { .. }),
            0x2d2 | 0x2d3 | 0x2d6 | 0x2d7 | 0x2d8 | 0x2b3,
        )
        | (Q(P::EmpowerCost { .. }), 0x28a)
        | (Q(P::SpellBuff { .. }), 0x2d4 | 0x35b) => PaySacOrDiscard,
        (Q(P::EquipmentHost { .. }), 0x287) | (Q(P::GrantedAttachment { .. }), 0x2c3 | 0x2c4) => {
            EquipOrAttach
        }
        (Q(P::TokenProducer { .. }), 0x2a0) => Mode1,
        (Q(P::TokenProducer { .. }), 0x2a1) => Mode2,
        (Q(P::InstructedUnit { .. }), 0x291)
        | (Q(P::TokenDestination { .. }), 261)
        | (Q(P::LinkedReplay { .. }), 0x27f)
            if c.flags & 1 != 0 =>
        {
            PlayAlt1
        }
        (Q(P::InstructedUnit { .. }), 0x291) | (Q(P::InstructedSpellPlay { .. }), 0x292) => Play,
        (Q(P::SplitDamage { .. }), 0x285) | (Phase::Combat, 0x346 | 0x348) => ChooseAllocate,
        (Phase::Effect, 0x344) if c.flags & 1 != 0 => ChooseAllocate,
        (Phase::Effect, 0x344) if c.subject.is_none() => mode(c.aux).unwrap_or(SelectTarget),
        (Phase::Effect, 0x344)
        | (Phase::Combat, 0x345 | 0x347)
        | (
            Q(
                P::SpellTarget { .. }
                | P::SpellRepeatTarget { .. }
                | P::SpellZoneFirst { .. }
                | P::OrderedStrike { .. }
                | P::ChainSpell { .. },
            ),
            0x220,
        )
        | (Q(P::SpellZoneFirst { .. }), 0x2c0)
        | (Q(P::TriggerTarget(_)), 0x272)
        | (Q(P::TriggerZone(_)), 0x274 | 0x275)
        | (Q(P::TriggerOpponent { .. } | P::SpellOpponent { .. }), 0x273)
        | (Q(P::RevealedHand { .. }), 0x22a)
        | (Q(P::HandSelection { .. }), 0x286)
        | (Q(P::SpellTargetRepair { .. }), 0x22d)
        | (Q(P::ShowOff { .. }), 0x220 | 0x28b)
        | (Q(P::DeckInspection { .. }), 0x224)
        | (Q(P::Predict { .. }), 0x240)
        | (Q(P::SplitDamage { .. }), 0x284)
        | (Q(P::ControlledUnit { .. }), 0x27a)
        | (Q(P::ReadyRunes { .. }), 0x295)
        | (Q(P::ChainSpell { .. }), 0x296)
        | (Q(P::InstructedUnit { .. }), 0x290)
        | (Q(P::InstructedSpellTarget { .. }), 0x27b)
        | (Q(P::TokenDestination { .. }), 261)
        | (Q(P::DamagePrevention { .. }), 0x2d5)
        | (Q(P::OrderedStrike { .. }), 0x2b1)
        | (Q(P::LinkedReplay { .. }), 0x27c | 0x27f)
        | (Q(P::EquipmentCost { .. } | P::EquipmentHost { .. }), 0x28e)
        | (
            Q(
                P::DeathReplacement { .. }
                | P::CombatDeathReplacement { .. }
                | P::DeploymentCostReplacement { .. }
                | P::SpellCostReplacement { .. }
                | P::TriggerCostReplacement { .. },
            ),
            0x34b,
        )
        | (Q(P::BattlefieldExchangeRestore { .. }), 0x230) => SelectTarget,
        _ => {
            return Err(format!(
                "unclassified {phase:?} kind={:#x} flags={} aux={}",
                c.kind, c.flags, c.aux
            ));
        }
    };
    Ok(CandidateClass::Executable(verb))
}
fn abstract_mode(phase: Phase, c: &CandidateAction) -> bool {
    matches!((phase,c.kind),(Phase::Effect,0x344) if c.subject.is_none() && c.flags & 1 == 0)
        || matches!(
            (phase, c.kind),
            (
                Phase::Priority(P::SpellModal {
                    stage: SpellModalStage::Mode,
                    ..
                }),
                0x27c
            )
        )
}
pub(super) fn large_modal(phase: Phase, cs: &[CandidateAction]) -> bool {
    cs.iter().filter(|c| abstract_mode(phase, c)).count() > 4
        || cs.iter().any(|c| abstract_mode(phase, c) && c.aux >= 4)
}
pub(super) fn needs_option(phase: Phase, c: &CandidateAction, large: bool) -> bool {
    (large && abstract_mode(phase, c))
        || matches!((phase,c.kind),(Phase::Priority(P::DamagePrevention{..}),0x2d5) if c.subject.is_none())
        || matches!(
            (phase, c.kind),
            (
                Phase::Priority(
                    P::DeathReplacement { .. }
                        | P::CombatDeathReplacement { .. }
                        | P::DeploymentCostReplacement { .. }
                        | P::SpellCostReplacement { .. }
                        | P::TriggerCostReplacement { .. }
                ),
                0x34b
            )
        )
        || matches!(phase, Phase::TriggerOrder)
        // A destination surcharge is independent of the unit's acceleration route.
        || matches!((phase, c.kind), (Phase::Priority(P::Choice { .. }), 0x200) if c.flags & 0xc0 != 0)
        || matches!((phase, c.kind), (Phase::Priority(P::Choice { .. }), 0x201) if c.flags & 0xf0 != 0)
        || matches!((phase, c.kind), (Phase::Priority(P::Choice { .. }), 0x207) if c.flags != 0)
        || matches!(
            (phase, c.kind),
            (Phase::Priority(P::TriggerTarget(_) | P::TriggerZone(_)), 0x2d8) if c.flags != 0
        )
        || matches!(
            (phase, c.kind),
            (Phase::Priority(P::TokenDestination { .. }), 261) if c.flags & 0xc000 != 0
        )
        || matches!(
            (phase, c.kind),
            (
                Phase::Priority(P::SpellModal {
                    stage: SpellModalStage::Target,
                    ..
                }),
                0x27d
            ) if c.flags != 0
        )
        || matches!(
            (phase, c.kind),
            (
                Phase::Priority(P::SpellModal {
                    stage: SpellModalStage::Fees,
                    ..
                }),
                0x27b,
            ) | (Phase::Priority(P::OptionalSpellCost { .. }), 0x288)
                | (Phase::Priority(P::EmpowerCost { .. }), 0x28a)
        )
}

#[derive(Clone, Copy)]
pub(super) struct ActivationRoute {
    pub(super) definition: u32,
    pub(super) verb: Verb,
    pub(super) needs_option: bool,
}

fn acceleration_mode(verb: Verb, c: &CandidateAction) -> Option<Verb> {
    let accelerated = (verb == Verb::PlayAlt1 && matches!(c.kind, 0x200 | 0x291 | 0x27f | 261))
        || (verb == Verb::RevealOrFlip && c.kind == 0x200 && c.flags & 1 != 0);
    accelerated.then(|| mode((c.flags >> 4) & 3).unwrap())
}

fn amount_choice(c: &CandidateAction) -> bool {
    matches!(c.kind, 0x285 | 0x346 | 0x348 | 0x299)
        || (matches!(c.kind, 0x260 | 0x344) && c.flags & 1 != 0)
}

fn activation_route(definition: u32, ordinal: usize) -> ActivationRoute {
    let verbs = [Verb::Activate1, Verb::Activate2, Verb::Activate3];
    ActivationRoute {
        definition,
        verb: verbs[ordinal.min(verbs.len() - 1)],
        needs_option: ordinal >= verbs.len(),
    }
}

/// A projected source can use abilities printed on several definitions (for
/// example, its own Legend ability and one granted by a public Battlefield).
pub(super) fn activation_routes(
    archive: &tcg_pack::ArchivedGamePack,
    phase: Phase,
    candidates: &[CandidateAction],
) -> Result<BTreeMap<usize, ActivationRoute>, String> {
    let mut routes = BTreeMap::new();
    if !matches!(phase, Phase::Priority(P::Choice { .. })) {
        return Ok(routes);
    }
    let mut first_by_path = BTreeMap::new();
    for (n, candidate) in candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| c.kind == 0x208)
    {
        let slot = u32::from(candidate.aux);
        let (def, card) = archive
            .cards
            .iter()
            .enumerate()
            .find(|(_, card)| {
                let start = card.slots.start.to_native();
                (start..start + card.slots.len.to_native()).contains(&slot)
            })
            .ok_or("unknown pack activation slot")?;
        let definition = u32::try_from(def).map_err(|_| "activation definition overflow")?;
        let mut ordinal = 0;
        for k in card.slots.start.to_native()..slot {
            if matches!(
                archive.bytecode.slots[k as usize].kind,
                tcg_pack::ArchivedSlotKind::Effect
            ) && tcg_ir::activation_spec::read_activation_spec(
                archive,
                tcg_core::CardDefId(definition),
                k,
            )
            .map_err(|e| format!("{e:?}"))?
            .is_some()
            {
                ordinal += 1;
            }
        }
        let mut route = activation_route(definition, ordinal);
        let source = candidate.subject.ok_or("missing activation source")?;
        if let Some(first) = first_by_path.insert((source, route.verb), n) {
            routes
                .get_mut(&first)
                .expect("previous activation")
                .needs_option = true;
            route.needs_option = true;
        }
        routes.insert(n, route);
    }
    Ok(routes)
}

enum Grammar {
    Options {
        by_sequence: BTreeMap<Vec<Symbol>, u16>,
        by_native: Vec<Option<Vec<Symbol>>>,
        amounts: BTreeMap<u32, u16>,
    },
    Selection {
        head: Vec<Symbol>,
    },
    Allocation(Allocation),
}
pub struct RequestCodec<'s, 'p, R: RngSource + Clone> {
    session: &'s RiftboundSession<'p, R>,
    pub request: SessionRequest,
    pub world: UniversalWorldIr,
    grammar: Grammar,
    order: Vec<u16>,
    pointers: Vec<Symbol>,
    schema: ChoiceSchema,
}
impl<'s, 'p, R: RngSource + Clone> RequestCodec<'s, 'p, R> {
    pub(super) fn new(
        session: &'s RiftboundSession<'p, R>,
        req: SessionRequest,
        mut world: UniversalWorldIr,
        index: Index,
        schema: ChoiceSchema,
        cs: &[CandidateAction],
        activation_routes: &BTreeMap<usize, ActivationRoute>,
    ) -> Result<Self, String> {
        let view = session.observe(req.actor).unwrap();

        let ptr = |i| world.key(i).map(Symbol::Pointer).unwrap();
        let mut activations = vec![];
        let mut order = vec![];
        let mut pointers = vec![];
        let grammar = if schema == ChoiceSchema::Option {
            let mut by_sequence = BTreeMap::new();
            let mut by_native = vec![None; cs.len()];
            let mut amounts = BTreeMap::new();
            let large = large_modal(req.phase, cs);
            let amount =
                |c: &CandidateAction| u32::from(if c.kind == 0x299 { c.cost_ref } else { c.aux });
            let group = |c: &CandidateAction| (c.kind, c.subject, c.target);
            let mut values = BTreeMap::<_, BTreeSet<_>>::new();
            for c in cs.iter().filter(|c| amount_choice(c)) {
                values.entry(group(c)).or_default().insert(amount(c));
            }
            let domains: BTreeMap<_, _> = values
                .into_iter()
                .filter(|((kind, _, _), v)| *kind != 0x299 || v.len() > 1)
                .map(|(g, v)| (g, Domain::sparse(v)))
                .collect();
            for (n, c) in cs.iter().enumerate() {
                let verb = match classify(req.phase, c)? {
                    CandidateClass::Executable(_) if large && abstract_mode(req.phase, c) => {
                        Verb::SelectTarget
                    }
                    CandidateClass::Executable(v) => v,
                    CandidateClass::ActivationSlot(_) => {
                        let verb = activation_routes[&n].verb;
                        if let Some(cost) = view.priority_cost(c.cost_ref) {
                            let handle = c.subject.ok_or("missing activation source")?;
                            activations.push((
                                index.cards[&handle],
                                verb,
                                (cost.energy, cost.power),
                            ));
                        }
                        verb
                    }
                    _ => continue,
                };
                let mut path = vec![Symbol::Verb(verb)];
                if let Some(id) = view.candidate_chain_target(n) {
                    path.push(ptr(index.chains[&id]))
                } else if !matches!(c.kind, 0x285 | 0x348) {
                    for h in [c.subject, c.target].into_iter().flatten() {
                        path.push(ptr(index.cards[&h]));
                    }
                }
                if let Some(&i) = index.options.get(&n) {
                    path.push(ptr(i))
                }
                let dest = matches!(
                    c.kind,
                    0x200..=0x202 | 0x207 | 0x291 | 0x27f | 0x2b1 | 0x274 | 0x2c0 | 261
                ) || (c.kind == 0x206 && c.flags & 8 != 0);
                if dest {
                    let z = ZoneId(c.aux.try_into().map_err(|_| "zone overflow")?);
                    path.push(ptr(*index.zones.get(&z).ok_or_else(|| {
                        format!("unmapped destination {z:?} kind {:x}", c.kind)
                    })?));
                }
                if c.kind == 0x273 {
                    path.push(ptr(if c.aux == u16::from(req.actor.index()) {
                        1
                    } else {
                        2
                    }))
                }
                if c.kind == 0x345 {
                    let h = session
                        .public_prompt_context(req.actor)
                        .and_then(|p| p.already_selected_handles.first().copied())
                        .ok_or("damage priority target is hidden")?;
                    path.push(ptr(index.cards[&h]));
                    path.push(Symbol::Verb(mode(c.aux).ok_or("unknown combat role")?));
                }
                if let Some(accel) = acceleration_mode(verb, c) {
                    path.push(Symbol::Verb(accel))
                }
                if let Some(domain) = domains.get(&group(c)) {
                    path.extend(
                        domain
                            .encode(amount(c))
                            .unwrap()
                            .into_iter()
                            .map(Symbol::Integer),
                    );
                    if matches!(c.kind, 0x285 | 0x348) {
                        amounts.insert(amount(c), n as u16);
                    }
                }
                path.push(Symbol::Verb(Verb::Stop));
                if let Some(prior) = by_sequence.insert(path.clone(), n as u16) {
                    return Err(format!(
                        "collision {:?} options {prior} and {n}, {:?} vs {c:?}",
                        req.phase,
                        cs[usize::from(prior)]
                    ));
                }
                by_native[n] = Some(path);
            }
            Grammar::Options {
                by_sequence,
                by_native,
                amounts,
            }
        } else {
            for (i, c) in cs.iter().enumerate() {
                classify(req.phase, c)?;
                let slot = index
                    .options
                    .get(&i)
                    .copied()
                    .or_else(|| c.subject.and_then(|h| index.cards.get(&h).copied()))
                    .ok_or("selection without visible pointer")?;
                order.push((
                    ptr(slot),
                    u16::try_from(i).map_err(|_| "native index overflow")?,
                ));
            }
            order.sort_unstable();
            if order.windows(2).any(|p| p[0].0 == p[1].0) {
                return Err(format!("aliased selection pointers {:?}", req.phase));
            }
            pointers.extend(order.iter().map(|x| x.0));
            match schema {
                ChoiceSchema::Allocate {
                    budget,
                    min_each,
                    max_each,
                    allow_unused,
                } => {
                    let domain = Domain::interval(
                        min_each.try_into().map_err(|_| "negative min")?,
                        max_each.try_into().map_err(|_| "negative max")?,
                    );
                    Grammar::Allocation(Allocation::new(
                        vec![domain; cs.len()],
                        budget.try_into().map_err(|_| "negative budget")?,
                        allow_unused,
                    ))
                }
                _ => {
                    let mut head = vec![Symbol::Verb(if req.phase == Phase::Move {
                        Verb::Move
                    } else if matches!(schema, ChoiceSchema::Ordered { .. })
                        || (matches!(req.phase, Phase::Priority(P::ShownPrediction { .. }))
                            && cs.first().is_some_and(|c| c.kind == 0x28d))
                    {
                        Verb::ChooseOrder
                    } else {
                        Verb::ChooseSet
                    })];
                    if req.phase == Phase::Move {
                        let z = session
                            .public_prompt_context(req.actor)
                            .and_then(|p| p.target_zone)
                            .ok_or("missing move destination")?;
                        head.push(ptr(index.zones[&z]))
                    }
                    Grammar::Selection { head }
                }
            }
        };
        for (i, verb, quote) in activations {
            let quotes = &mut world.tokens[i].entity.activation_quotes;
            quotes.push((verb, quote));
            quotes.sort_unstable();
            quotes.dedup();
        }
        for c in cs.iter().filter(|c| {
            matches!(req.phase, Phase::Priority(P::CounterEnergy { .. })) && c.kind == 0x299
        }) {
            let i = index.cards[&c.subject.ok_or("missing energy source")?];
            let amounts = &mut world.tokens[i].entity.produced_energy;
            amounts.push(c.cost_ref);
            amounts.sort_unstable();
            amounts.dedup();
        }
        Ok(Self {
            session,
            request: req,
            world,
            grammar,
            order: order.into_iter().map(|x| x.1).collect(),
            pointers,
            schema,
        })
    }
    fn ranked(&self, path: &[Symbol]) -> Option<Vec<u16>> {
        path.iter()
            .map(|s| self.pointers.binary_search(s).ok().map(|i| i as u16))
            .collect()
    }
    fn selection_legality(&self, ranks: &[u16]) -> (Vec<bool>, bool) {
        if self.request.phase == Phase::Effect {
            return tcg_riftbound::duel::vm_selection_prefix_legality(
                self.schema,
                &self.order,
                ranks,
            );
        }
        self.session
            .ranked_prefix_legality(self.request, ranks, &self.order)
    }
    /// Bounded traversal of the native completion trie. An extra leaf distinguishes
    /// a truncated lower bound from a complete list even at exactly the limit.
    pub fn legal_sequences(&self, limit: usize) -> (Vec<Vec<Symbol>>, bool) {
        self.legal_sequences_until(limit, None)
    }
    pub(super) fn legal_sequences_until(
        &self,
        limit: usize,
        deadline: Option<std::time::Instant>,
    ) -> (Vec<Vec<Symbol>>, bool) {
        if let Grammar::Options { by_sequence, .. } = &self.grammar {
            return (
                by_sequence.keys().take(limit).cloned().collect(),
                by_sequence.len() <= limit,
            );
        }
        let mut leaves = Vec::new();
        let mut path = Vec::new();
        let mut stack = vec![self.mask(&path).into_iter()];
        while let Some(frame) = stack.last_mut() {
            // Certify forced vs searchable even when the request arrived late.
            if leaves.len() >= 2 && deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                return (leaves, false);
            }
            let Some(s) = frame.next() else {
                stack.pop();
                path.pop();
                continue;
            };
            path.push(s);
            if s == Symbol::Verb(Verb::Stop) {
                if leaves.len() == limit {
                    return (leaves, false);
                }
                leaves.push(path.clone());
                path.pop();
            } else {
                stack.push(self.mask(&path).into_iter());
            }
        }
        (leaves, true)
    }

    pub(super) fn option_sequences(&self) -> Option<impl Iterator<Item = &Vec<Symbol>>> {
        match &self.grammar {
            Grammar::Options { by_sequence, .. } => Some(by_sequence.keys()),
            _ => None,
        }
    }

    /// Project the native ballot before deriving prefixes, forced moves or search edges.
    /// Keep the original native indices and the complete public observation. Verbs
    /// alone cannot identify the action (e.g. 0x260 and trigger costs also tap).
    pub(super) fn for_policy(
        mut self,
        pack: &crate::riftbound::pack_store::LoadedPack,
        fold: bool,
        suppress: bool,
    ) -> Result<Self, String> {
        if suppress && matches!(self.request.phase, Phase::Priority(P::Choice { .. })) {
            let Grammar::Options {
                by_native,
                by_sequence,
                ..
            } = &mut self.grammar
            else {
                return Err("priority choice is not an option ballot".into());
            };
            let view = self
                .session
                .observe(self.request.actor)
                .ok_or("missing actor")?;
            let cs = view.candidates().ok_or("missing priority ballot")?;
            for (i, c) in cs.iter().enumerate() {
                if matches!(c.kind, 0x100 | 0x101)
                    && let Some(path) = by_native[i].take()
                {
                    by_sequence.remove(&path);
                }
            }
            if by_sequence.is_empty() {
                return Err("basic rune projection emptied a priority ballot".into());
            }
            return Ok(self);
        }
        Ok(if fold {
            self.fold_equivalent_runes(pack)
        } else {
            self
        })
    }

    /// Collapse strictly equivalent public basic rune exhaust/recycle options to their
    /// canonically first representative without altering world tokens or feat4 ABI.
    pub fn fold_equivalent_runes(
        mut self,
        pack: &crate::riftbound::pack_store::LoadedPack,
    ) -> Self {
        let Grammar::Options {
            by_sequence,
            by_native,
            ..
        } = &mut self.grammar
        else {
            return self;
        };
        let Some(view) = self.session.observe(self.request.actor) else {
            return self;
        };
        let Some(cs) = view.candidates() else {
            return self;
        };
        let groups = crate::riftbound::adapter::rune_representatives(
            self.session,
            pack,
            &view,
            self.request.actor,
            cs,
        );
        if groups.is_empty() {
            return self;
        }
        let mut seen = BTreeSet::new();
        let mut drop_paths = Vec::new();
        for (path, &native) in by_sequence.iter() {
            let Some(c) = cs.get(usize::from(native)) else {
                continue;
            };
            if crate::riftbound::adapter::is_rune_action(c)
                && let Some(&group) = c.subject.and_then(|h| groups.get(&h))
                && !seen.insert((group, c.kind, c.target, c.aux, c.flags, c.cost_ref))
            {
                drop_paths.push((path.clone(), native));
            }
        }
        for (path, native) in drop_paths {
            by_sequence.remove(&path);
            if let Some(slot) = by_native.get_mut(usize::from(native)) {
                *slot = None;
            }
        }
        self
    }

    pub fn mask(&self, path: &[Symbol]) -> Vec<Symbol> {
        match &self.grammar {
            Grammar::Options { by_sequence, .. } => by_sequence
                .keys()
                .filter_map(|s| s.strip_prefix(path)?.first().copied())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect(),
            Grammar::Selection { head } => {
                if head.starts_with(path) && path.len() < head.len() {
                    let (mask, stop) = self.selection_legality(&[]);
                    return if stop || mask.contains(&true) {
                        vec![head[path.len()]]
                    } else {
                        vec![]
                    };
                }
                let Some(ranks) = path
                    .strip_prefix(head.as_slice())
                    .and_then(|s| self.ranked(s))
                else {
                    return vec![];
                };
                let (mask, stop) = self.selection_legality(&ranks);
                let mut next: Vec<_> = self
                    .pointers
                    .iter()
                    .zip(mask)
                    .filter_map(|(&p, ok)| ok.then_some(p))
                    .collect();
                if stop {
                    next.push(Symbol::Verb(Verb::Stop))
                }
                next
            }
            Grammar::Allocation(plan) => self
                .allocation_prefix(plan, path)
                .map_or_else(Vec::new, |(_, mask)| mask),
        }
    }
    fn allocation_prefix(
        &self,
        plan: &Allocation,
        path: &[Symbol],
    ) -> Option<(Vec<u32>, Vec<Symbol>)> {
        let head = Symbol::Verb(Verb::ChooseAllocate);
        if path.is_empty() {
            return Some((
                vec![],
                if plan.accepts(&[]) || plan.next(&[]).is_some_and(|d| !d.mask(&[]).is_empty()) {
                    vec![head]
                } else {
                    vec![]
                },
            ));
        }
        let mut rest = path.strip_prefix(&[head])?;
        let mut values = vec![];
        while let Some(domain) = plan.next(&values) {
            let mut digits = vec![];
            loop {
                let Some((&next, tail)) = rest.split_first() else {
                    return Some((
                        values,
                        domain
                            .mask(&digits)
                            .into_iter()
                            .map(Symbol::Integer)
                            .collect(),
                    ));
                };
                let Symbol::Integer(d) = next else {
                    return None;
                };
                digits.push(d);
                rest = tail;
                if let Some(v) = domain.decode(&digits) {
                    values.push(v);
                    break;
                }
                if domain.mask(&digits).is_empty() {
                    return None;
                }
            }
        }
        (rest.is_empty() && plan.accepts(&values))
            .then_some((values, vec![Symbol::Verb(Verb::Stop)]))
    }
    pub fn decode(&self, path: &[Symbol]) -> Option<BridgeAction> {
        match &self.grammar {
            Grammar::Options {
                by_sequence,
                amounts,
                ..
            } => {
                let n = *by_sequence.get(path)?;
                Some(
                    amounts
                        .iter()
                        .find(|&(_, &i)| i == n)
                        .map_or(BridgeAction::Option(n), |(&v, _)| BridgeAction::Amount(v)),
                )
            }
            Grammar::Selection { head } => {
                let pre = path
                    .strip_suffix(&[Symbol::Verb(Verb::Stop)])?
                    .strip_prefix(head.as_slice())?;
                let ranks = self.ranked(pre)?;
                let (_, stop) = self.selection_legality(&ranks);
                let mut native: Vec<_> =
                    ranks.iter().map(|&r| self.order[usize::from(r)]).collect();
                if matches!(self.schema, ChoiceSchema::Set { .. }) {
                    native.sort_unstable();
                }
                stop.then_some(if matches!(self.schema, ChoiceSchema::Ordered { .. }) {
                    BridgeAction::Ordered(native)
                } else {
                    BridgeAction::Set(native)
                })
            }
            Grammar::Allocation(plan) => {
                let (v, _) =
                    self.allocation_prefix(plan, path.strip_suffix(&[Symbol::Verb(Verb::Stop)])?)?;
                plan.accepts(&v).then(|| {
                    BridgeAction::Allocate(
                        self.order
                            .iter()
                            .copied()
                            .zip(v)
                            .filter(|(_, v)| *v > 0)
                            .map(|(i, v)| (i, v as i32))
                            .collect(),
                    )
                })
            }
        }
    }
    pub fn encode(&self, action: &BridgeAction) -> Option<Vec<Symbol>> {
        match (&self.grammar, action) {
            (Grammar::Options { by_native, .. }, BridgeAction::Option(i)) => {
                by_native.get(usize::from(*i))?.clone()
            }
            (
                Grammar::Options {
                    by_native, amounts, ..
                },
                BridgeAction::Amount(a),
            ) => by_native[usize::from(*amounts.get(a)?)].clone(),
            (
                Grammar::Selection { head },
                BridgeAction::Set(items) | BridgeAction::Ordered(items),
            ) => {
                if !matches!(
                    (self.schema, action),
                    (ChoiceSchema::Set { .. }, BridgeAction::Set(_))
                        | (ChoiceSchema::Ordered { .. }, BridgeAction::Ordered(_))
                ) {
                    return None;
                }
                let mut ranks: Vec<_> = items
                    .iter()
                    .map(|i| self.order.iter().position(|x| x == i))
                    .collect::<Option<_>>()?;
                if matches!(self.schema, ChoiceSchema::Set { .. }) {
                    ranks.sort_unstable()
                }
                let mut path = head.clone();
                path.extend(ranks.iter().map(|&i| self.pointers[i]));
                path.push(Symbol::Verb(Verb::Stop));
                self.decode(&path).map(|_| path)
            }
            (Grammar::Allocation(plan), BridgeAction::Allocate(pairs)) => {
                let mut v = vec![0u32; self.order.len()];
                let mut seen = BTreeSet::new();
                for &(i, a) in pairs {
                    if !seen.insert(i) {
                        return None;
                    }
                    v[self.order.iter().position(|&n| n == i)?] = a.try_into().ok()?
                }
                let mut path = vec![Symbol::Verb(Verb::ChooseAllocate)];
                for i in 0..v.len() {
                    path.extend(
                        plan.next(&v[..i])?
                            .encode(v[i])?
                            .into_iter()
                            .map(Symbol::Integer),
                    )
                }
                if !plan.accepts(&v) {
                    return None;
                }
                path.push(Symbol::Verb(Verb::Stop));
                Some(path)
            }
            _ => None,
        }
    }
    /// Decode against this immutable snapshot, then apply to an independent replay fork of it.
    pub fn replay(&self, path: &[Symbol]) -> Result<RiftboundSession<'p, R>, String> {
        let action = self.decode(path).ok_or("invalid complete feat4 action")?;
        let input =
            crate::riftbound::adapter::to_session_input(self.session, self.request, &action);
        let mut copy = self.session.clone();
        copy.submit(self.request.actor, self.request.request, &input)
            .map_err(|e| e.to_string())?;
        Ok(copy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU32;
    use tcg_core::SeatId;

    #[test]
    fn destination_surcharges_and_remaining_trigger_modes_keep_distinct_options() {
        let phase = Phase::Priority(P::Choice {
            request: NonZeroU32::new(1).unwrap(),
            actor: SeatId::new(0).unwrap(),
        });
        let action = |kind, flags| CandidateAction {
            kind,
            aux: 3,
            cost_ref: 0,
            flags,
            subject: tcg_core::observation::OpaqueHandle::new(1),
            target: None,
        };
        for route in [0, 1, 17, 33, 49] {
            let normal = action(0x200, route);
            let paid = action(0x200, route | 0x40);
            assert_eq!(classify(phase, &normal), classify(phase, &paid));
            assert!(!needs_option(phase, &normal, false));
            assert!(needs_option(phase, &paid, false));
        }
        let fee = Phase::Priority(P::TriggerObjectFee {
            request: NonZeroU32::new(2).unwrap(),
            actor: SeatId::new(0).unwrap(),
        });
        assert_eq!(
            classify(fee, &action(0x2d7, 0)).unwrap(),
            CandidateClass::Executable(Verb::PaySacOrDiscard)
        );
        let mut options = BTreeSet::new();
        for slot in [1, 3] {
            let trigger = action(0x341, slot);
            assert_eq!(
                classify(Phase::TriggerOrder, &trigger).unwrap(),
                CandidateClass::Executable(Verb::ChooseOrder)
            );
            assert!(needs_option(Phase::TriggerOrder, &trigger, false));
            assert!(options.insert([trigger.kind, trigger.aux, trigger.flags]));
        }
    }

    #[test]
    fn resolving_payment_uses_unique_integer_paths_without_consuming_modal_slots() {
        let choices: Vec<_> = (0..64)
            .map(|aux| CandidateAction {
                kind: 0x344,
                subject: None,
                target: None,
                cost_ref: 0,
                aux,
                flags: 1,
            })
            .collect();
        assert!(!large_modal(Phase::Effect, &choices));
        let amount = |c: &CandidateAction| u32::from(c.aux);
        let domain = Domain::sparse(choices.iter().map(amount).collect::<Vec<_>>());
        let mut seen = BTreeSet::new();
        for c in &choices {
            assert!(amount_choice(c));
            assert_eq!(
                classify(Phase::Effect, c).unwrap(),
                CandidateClass::Executable(Verb::ChooseAllocate)
            );
            let path = domain.encode(amount(c)).unwrap();
            assert_eq!(domain.decode(&path), Some(amount(c)));
            assert!(seen.insert(path));
        }
    }

    #[test]
    fn resource_conversion_uses_integer_paths_only_for_variable_amounts() {
        let phase = Phase::Priority(P::Choice {
            request: NonZeroU32::new(1).unwrap(),
            actor: SeatId::new(0).unwrap(),
        });
        let action = |flags, aux| CandidateAction {
            kind: 0x260,
            flags,
            aux,
            subject: None,
            target: None,
            cost_ref: 0,
        };
        assert!(!amount_choice(&action(0, 1)));
        let amounts = [0, 1, 2, 16, 31, 255];
        let domain = Domain::sparse(amounts);
        let mut paths = BTreeSet::new();
        for amount in amounts {
            let c = action(1, amount as u16);
            assert!(amount_choice(&c));
            assert_eq!(
                classify(phase, &c).unwrap(),
                CandidateClass::Executable(Verb::ResourceTap)
            );
            let path = domain.encode(u32::from(c.aux)).unwrap();
            assert_eq!(domain.decode(&path), Some(amount));
            assert!(paths.insert(path));
        }
        for flags in [0, 1, 8] {
            assert_eq!(
                classify(
                    phase,
                    &CandidateAction {
                        kind: 0x201,
                        ..action(flags, 0)
                    }
                )
                .unwrap(),
                CandidateClass::Executable(Verb::Play)
            );
        }
    }

    #[test]
    fn candidate_dual_and_granted_slots_disambiguate_the_same_subject() {
        let Some(path) = std::env::var_os("TCG_RIFTBOUND_V136_PACK") else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        let pack = tcg_pack::game_pack::read_pack(&bytes).unwrap();
        let phase = Phase::Priority(P::Choice {
            request: NonZeroU32::new(1).unwrap(),
            actor: SeatId::new(0).unwrap(),
        });
        let mut candidates = Vec::new();
        for name in ["riftbound:the-zero-drive", "riftbound:gardens-of-becoming"] {
            let (id, card) = pack
                .body
                .cards
                .iter()
                .enumerate()
                .find(|(_, card)| {
                    pack.body.strings[card.card_id.to_native() as usize].as_str() == name
                })
                .unwrap();
            let start = card.slots.start.to_native();
            for slot in start..start + card.slots.len.to_native() {
                if matches!(
                    pack.body.bytecode.slots[slot as usize].kind,
                    tcg_pack::ArchivedSlotKind::Effect
                ) && tcg_ir::activation_spec::read_activation_spec(
                    pack.body,
                    tcg_core::CardDefId(id as u32),
                    slot,
                )
                .unwrap()
                .is_some()
                {
                    candidates.push(CandidateAction {
                        kind: 0x208,
                        aux: slot.try_into().unwrap(),
                        flags: 0,
                        cost_ref: 0,
                        subject: tcg_core::observation::OpaqueHandle::new(1),
                        target: None,
                    });
                }
            }
        }
        // Earlier candidate packs may have no signed bodies for either card.
        if candidates.is_empty() {
            return;
        }
        assert_eq!(candidates.len(), 3);
        let routes = activation_routes(pack.body, phase, &candidates).unwrap();
        assert_ne!(routes[&0].verb, routes[&1].verb);
        assert_eq!(routes[&0].verb, routes[&2].verb);
        assert!(routes[&0].needs_option && routes[&2].needs_option);
        assert_ne!(routes[&0].definition, routes[&2].definition);
    }

    #[test]
    fn fourth_activation_uses_option_pointer_with_existing_verb() {
        for (ordinal, verb, needs_option) in [
            (0, Verb::Activate1, false),
            (1, Verb::Activate2, false),
            (2, Verb::Activate3, false),
            (3, Verb::Activate3, true),
            (15, Verb::Activate3, true),
        ] {
            let route = activation_route(123, ordinal);
            assert_eq!(
                (route.definition, route.verb, route.needs_option),
                (123, verb, needs_option)
            );
        }
    }

    #[test]
    fn optional_spell_cost_fees_allocate_distinct_choice_options() {
        let phase = Phase::Priority(P::OptionalSpellCost {
            request: NonZeroU32::new(1).unwrap(),
            actor: SeatId::new(0).unwrap(),
        });
        let pay_zero = CandidateAction {
            kind: 0x288,
            aux: 2,
            cost_ref: 0,
            flags: 0,
            subject: None,
            target: None,
        };
        let pay_power = CandidateAction {
            kind: 0x288,
            aux: 1,
            cost_ref: 1,
            flags: 0,
            subject: None,
            target: None,
        };
        let skip = CandidateAction {
            kind: 0x289,
            aux: 0,
            cost_ref: 0,
            flags: 0,
            subject: None,
            target: None,
        };
        assert_eq!(
            classify(phase, &pay_zero).unwrap(),
            CandidateClass::Executable(Verb::AcceptOrPay)
        );
        assert_eq!(
            classify(phase, &pay_power).unwrap(),
            CandidateClass::Executable(Verb::AcceptOrPay)
        );
        assert_eq!(
            classify(phase, &skip).unwrap(),
            CandidateClass::Executable(Verb::DeclineOrSkip)
        );
        assert!(needs_option(phase, &pay_zero, false));
        assert!(needs_option(phase, &pay_power, false));
        assert!(!needs_option(phase, &skip, false));
    }

    #[test]
    fn empower_cost_options_allocate_distinct_choice_options() {
        let phase = Phase::Priority(P::EmpowerCost {
            request: NonZeroU32::new(2).unwrap(),
            actor: SeatId::new(1).unwrap(),
        });
        let opt_a = CandidateAction {
            kind: 0x28a,
            aux: 2,
            cost_ref: 0,
            flags: 0,
            subject: None,
            target: None,
        };
        let opt_b = CandidateAction {
            kind: 0x28a,
            aux: 3,
            cost_ref: 0,
            flags: 0,
            subject: None,
            target: None,
        };
        assert_eq!(
            classify(phase, &opt_a).unwrap(),
            CandidateClass::Executable(Verb::PaySacOrDiscard)
        );
        assert_eq!(
            classify(phase, &opt_b).unwrap(),
            CandidateClass::Executable(Verb::PaySacOrDiscard)
        );
        assert!(needs_option(phase, &opt_a, false));
        assert!(needs_option(phase, &opt_b, false));
    }

    #[test]
    fn waived_gear_energy_uses_play_alt1_without_colliding_with_normal_play() {
        let phase = Phase::Priority(P::Choice {
            request: NonZeroU32::new(3).unwrap(),
            actor: SeatId::new(0).unwrap(),
        });
        let gear = |flags| CandidateAction {
            kind: 0x201,
            aux: 0,
            cost_ref: 0,
            flags,
            subject: None,
            target: None,
        };
        assert_eq!(
            classify(phase, &gear(0)).unwrap(),
            CandidateClass::Executable(Verb::Play)
        );
        assert_eq!(
            classify(phase, &gear(1)).unwrap(),
            CandidateClass::Executable(Verb::Play)
        );
        assert_eq!(
            classify(phase, &gear(2)).unwrap(),
            CandidateClass::Executable(Verb::RevealOrFlip)
        );
        assert_eq!(
            classify(phase, &gear(4)).unwrap(),
            CandidateClass::Executable(Verb::PlayAlt1)
        );
        assert_eq!(
            classify(phase, &gear(5)).unwrap(),
            CandidateClass::Executable(Verb::PlayAlt1)
        );
    }

    #[test]
    fn token_linked_and_revealed_accelerations_keep_distinct_paths() {
        let req = NonZeroU32::new(4).unwrap();
        let actor = SeatId::new(0).unwrap();
        let subject = tcg_core::observation::OpaqueHandle::new(7);
        let mk = |kind, flags| CandidateAction {
            kind,
            aux: 3,
            cost_ref: 0,
            flags,
            subject,
            target: None,
        };
        let cases = [
            (
                Phase::Priority(P::TokenDestination {
                    request: req,
                    actor,
                }),
                261u16,
                0u16,
                Verb::SelectTarget,
                Verb::PlayAlt1,
            ),
            (
                Phase::Priority(P::LinkedReplay {
                    request: req,
                    actor,
                    step: tcg_riftbound::duel::LinkedReplayStep::Destination,
                }),
                0x27f,
                0,
                Verb::SelectTarget,
                Verb::PlayAlt1,
            ),
            (
                Phase::Priority(P::Choice {
                    request: req,
                    actor,
                }),
                0x200,
                2,
                Verb::RevealOrFlip,
                Verb::RevealOrFlip,
            ),
        ];
        for (phase, kind, base_flags, normal_verb, accel_verb) in cases {
            let mut seen = BTreeSet::new();
            for offset in [0u16, 1, 0x11, 0x21, 0x31] {
                let c = mk(kind, base_flags | offset);
                let CandidateClass::Executable(verb) = classify(phase, &c).unwrap() else {
                    panic!("expected executable verb");
                };
                let expected_verb = if offset == 0 { normal_verb } else { accel_verb };
                assert_eq!(verb, expected_verb);
                let extra = acceleration_mode(verb, &c);
                assert_eq!(extra.is_some(), offset != 0);
                assert!(seen.insert((verb, extra)));
            }
            assert_eq!(seen.len(), 5);
        }
    }
}
