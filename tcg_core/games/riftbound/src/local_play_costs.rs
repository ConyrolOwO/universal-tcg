//! Evaluate signed play-cost modifiers at the declared destination.

use std::{collections::BTreeMap, fmt};

use tcg_core::{CardDefId, EntityRef, SeatId, ZoneId};
use tcg_ir::{
    eval::ExprHost,
    play_spec::{EvaluatedDiscount, PlaySpecError},
    static_spec::{StaticSpecRef, read_static_spec},
    vm::{VmError, VmModifier},
};
use tcg_pack::{ArchivedGamePack, ArchivedSlotKind, ArchivedSlotStatus};

use crate::{history::apply_play_discounts, pack_symbol, setup::Zones};

#[cfg(test)]
#[path = "local_play_costs/tests.rs"]
mod tests;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlayCostDestination {
    pub actor: SeatId,
    pub active: SeatId,
    pub object: EntityRef,
    pub destination: ZoneId,
}

#[derive(Debug)]
pub enum LocalPlayCostError {
    Declaration(PlaySpecError),
    Evaluation(VmError),
    InvalidModifier(CardDefId),
}

impl fmt::Display for LocalPlayCostError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Declaration(error) => error.fmt(f),
            Self::Evaluation(error) => error.fmt(f),
            Self::InvalidModifier(card) => {
                write!(f, "invalid destination cost modifier on card {}", card.0)
            }
        }
    }
}
impl std::error::Error for LocalPlayCostError {}

#[derive(Clone)]
pub struct LocalPlayCosts<'p> {
    sources: ZoneId,
    rules: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>>,
    chosen: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>>,
}

impl<'p> LocalPlayCosts<'p> {
    pub fn from_archive(
        pack: &'p ArchivedGamePack,
        zones: Zones,
    ) -> Result<Self, LocalPlayCostError> {
        let layer = pack_symbol(pack, "layer", "play_cost");
        let battlefield = pack_symbol(pack, "card_type", "battlefield");
        let mut rules: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>> = BTreeMap::new();
        let chosen_layer = pack_symbol(pack, "layer", "chosen_spell_cost");
        let mut chosen: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>> = BTreeMap::new();
        if let (Some(layer), Some(battlefield)) = (layer, battlefield) {
            for (index, definition) in pack.cards.iter().enumerate() {
                let is_site = crate::has_type(definition, battlefield);
                if !is_site && chosen_layer.is_none() {
                    continue;
                }
                let card = CardDefId(index as u32);
                let start = definition.slots.start.to_native();
                for slot in start..start + definition.slots.len.to_native() {
                    let archived = &pack.bytecode.slots[slot as usize];
                    if !matches!(archived.kind, ArchivedSlotKind::StaticAbility)
                        || !matches!(archived.status, ArchivedSlotStatus::Executable)
                    {
                        continue;
                    }
                    let spec = read_static_spec(pack, card, slot)
                        .map_err(LocalPlayCostError::Declaration)?;
                    if Some(spec.layer.id) == chosen_layer {
                        chosen.entry(card).or_default().push(spec);
                    } else if is_site && spec.layer.id == layer {
                        rules.entry(card).or_default().push(spec);
                    }
                }
            }
        }
        Ok(Self {
            sources: zones.battlefield_cards,
            rules,
            chosen,
        })
    }

    /// One energy-or-power reduction for each distinct selected source.
    pub(crate) fn chosen_discounts(
        &self,
        board: &impl ExprHost,
        zones: impl IntoIterator<Item = ZoneId>,
        actor: SeatId,
        spell: EntityRef,
        resources: [u32; 2],
    ) -> Result<Vec<EntityRef>, LocalPlayCostError> {
        let mut sources = Vec::new();
        if self.chosen.is_empty() {
            return Ok(sources);
        }
        for source in zones
            .into_iter()
            .flat_map(|zone| board.zone_members(zone).unwrap_or_default())
        {
            let Some(card) = board.card_definition(source) else {
                continue;
            };
            let Some(rules) = self.chosen.get(&card) else {
                continue;
            };
            if board.controller(source) != Some(actor) {
                continue;
            }
            for rule in rules {
                let discounts = rule
                    .modifiers_for_actor(board, source, spell, actor)
                    .map_err(LocalPlayCostError::Evaluation)?;
                if discounts.is_empty() {
                    continue;
                }
                if discounts.len()!=2 || !resources.iter().all(|id|discounts.iter().any(|discount|matches!(discount,
                    VmModifier::PlayCostDiscount{resource,discount:EvaluatedDiscount{amount:1,floor:0},destination:None,
                    active_turn_only:false,first_matching_play_each_turn:false} if resource==id))) {
                    return Err(LocalPlayCostError::InvalidModifier(card));
                }
                sources.push(source);
            }
        }
        Ok(sources)
    }

    pub fn quote(
        &self,
        board: &impl ExprHost,
        request: PlayCostDestination,
        resource: u32,
        price: u32,
        used: impl Fn(EntityRef) -> bool,
    ) -> Result<u32, LocalPlayCostError> {
        let mut discounts = self.discounts(board, request, resource, used)?;
        Ok(apply_play_discounts(price, &mut discounts))
    }

    /// Each distinct targeted site contributes its own discount once, even
    /// when several of its friendly units were selected for this spell.
    pub(crate) fn quote_targeted(
        &self,
        board: &impl ExprHost,
        (actor, active, spell): (SeatId, SeatId, EntityRef),
        friendly_sites: &[ZoneId],
        resource: u32,
        price: u32,
    ) -> Result<u32, LocalPlayCostError> {
        let mut discounts = Vec::new();
        for &destination in friendly_sites {
            self.visit(
                board,
                PlayCostDestination {
                    actor,
                    active,
                    object: spell,
                    destination,
                },
                |_, resource_id, discount, _| {
                    if resource_id == resource {
                        discounts.push(discount);
                    }
                },
            )?;
        }
        Ok(apply_play_discounts(price, &mut discounts))
    }

    /// Record the source of the first matching play at the declared site
    /// independently of whether enough of its original price remained.
    pub fn matching_first_play_sources(
        &self,
        board: &impl ExprHost,
        request: PlayCostDestination,
    ) -> Result<Vec<EntityRef>, LocalPlayCostError> {
        let mut matching = Vec::new();
        self.visit(board, request, |source, _, _, first| {
            if first && !matching.contains(&source) {
                matching.push(source);
            }
        })?;
        Ok(matching)
    }

    fn discounts(
        &self,
        board: &impl ExprHost,
        request: PlayCostDestination,
        resource: u32,
        used: impl Fn(EntityRef) -> bool,
    ) -> Result<Vec<EvaluatedDiscount>, LocalPlayCostError> {
        let mut discounts = Vec::new();
        self.visit(board, request, |source, resource_id, discount, first| {
            if resource_id == resource && !(first && used(source)) {
                discounts.push(discount);
            }
        })?;
        Ok(discounts)
    }

    pub(crate) fn visit(
        &self,
        board: &impl ExprHost,
        request: PlayCostDestination,
        mut collect: impl FnMut(EntityRef, u32, EvaluatedDiscount, bool),
    ) -> Result<(), LocalPlayCostError> {
        if self.rules.is_empty() {
            return Ok(());
        }
        for source in board.zone_members(self.sources).into_iter().flatten() {
            let Some(card) = board.card_definition(source) else {
                continue;
            };
            let Some(rules) = self.rules.get(&card) else {
                continue;
            };
            for spec in rules {
                for modifier in spec
                    .modifiers_for_actor(board, source, request.object, request.actor)
                    .map_err(LocalPlayCostError::Evaluation)?
                {
                    let VmModifier::PlayCostDiscount {
                        resource,
                        discount,
                        destination,
                        active_turn_only,
                        first_matching_play_each_turn,
                    } = modifier
                    else {
                        return Err(LocalPlayCostError::InvalidModifier(card));
                    };
                    if destination.is_none_or(|destination| destination == request.destination)
                        && (!active_turn_only || request.actor == request.active)
                    {
                        collect(source, resource, discount, first_matching_play_each_turn);
                    }
                }
            }
        }
        Ok(())
    }
}
