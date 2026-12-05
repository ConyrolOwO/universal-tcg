//! Continuous characteristics for the archived MTG layer 4/6/7 slice.

mod archive;

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

use tcg_core::{CardDefId, EntityRef, WorldState};
use tcg_ir::{
    ArchivedGamePack,
    eval::ExprHost,
    play_spec::PlaySpecError,
    static_spec::{StaticSpecRef, read_static_spec},
    vm::{Duration, VmError, VmIntent, VmModifier},
};

pub use archive::LayerView;
use archive::Symbols;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Layer {
    Type,
    Ability,
    BasePowerToughness,
    ModifyPowerToughness,
    SwitchPowerToughness,
}

impl Layer {
    const ORDER: [Self; 5] = [
        Self::Type,
        Self::Ability,
        Self::BasePowerToughness,
        Self::ModifyPowerToughness,
        Self::SwitchPowerToughness,
    ];

    fn from_symbol(name: &str) -> Result<Self, LayerError> {
        Ok(match name {
            "type_change" => Self::Type,
            "ability_change" => Self::Ability,
            "power_toughness_set" => Self::BasePowerToughness,
            "power_toughness_add" => Self::ModifyPowerToughness,
            "power_toughness_switch" => Self::SwitchPowerToughness,
            _ => return Err(LayerError::Invalid("unsupported layer")),
        })
    }
}

#[derive(Debug)]
pub enum LayerError {
    Invalid(&'static str),
    StatOverflow,
    Archive(PlaySpecError),
    Evaluation(VmError),
}

impl fmt::Display for LayerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(what) => write!(f, "invalid MTG layer input ({what})"),
            Self::StatOverflow => f.write_str("derived power or toughness overflow"),
            Self::Archive(error) => error.fmt(f),
            Self::Evaluation(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for LayerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Archive(error) => Some(error),
            Self::Evaluation(error) => Some(error),
            _ => None,
        }
    }
}

impl From<PlaySpecError> for LayerError {
    fn from(error: PlaySpecError) -> Self {
        Self::Archive(error)
    }
}

impl From<VmError> for LayerError {
    fn from(error: VmError) -> Self {
        Self::Evaluation(error)
    }
}

/// The supported derived card values and executable ability slots.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Characteristics {
    pub power: Option<i32>,
    pub toughness: Option<i32>,
    mana_value: Option<i32>,
    types: BTreeSet<u32>,
    abilities: BTreeSet<u32>,
    keywords: BTreeSet<u32>,
    traits: BTreeSet<u32>,
}

impl Characteristics {
    pub fn has_type(&self, card_type: u32) -> bool {
        self.types.contains(&card_type)
    }

    pub fn has_ability(&self, slot: u32) -> bool {
        self.abilities.contains(&slot)
    }

    fn apply(
        &mut self,
        symbols: &Symbols<'_>,
        layer: Layer,
        modifier: &VmModifier,
    ) -> Result<(), LayerError> {
        match (layer, modifier) {
            (Layer::Type, VmModifier::AddType(id)) => {
                self.types.insert(*id);
            }
            (Layer::Ability, VmModifier::RemoveAllAbilities) => {
                self.abilities.clear();
                self.keywords.clear();
            }
            (
                Layer::Ability,
                VmModifier::AddKeyword {
                    keyword,
                    argument: None,
                },
            ) => {
                self.keywords.insert(*keyword);
            }
            (Layer::Ability, VmModifier::RemoveKeyword(keyword)) => {
                self.keywords.remove(keyword);
            }
            (Layer::BasePowerToughness, VmModifier::SetStat { stat, amount }) => {
                *self.stat_mut(symbols, *stat)? = Some(*amount)
            }
            (Layer::ModifyPowerToughness, VmModifier::AddStat { stat, amount }) => {
                let value = self.stat_mut(symbols, *stat)?;
                let base =
                    value.ok_or(LayerError::Invalid("missing base stat for additive effect"))?;
                *value = Some(base.checked_add(*amount).ok_or(LayerError::StatOverflow)?);
            }
            (Layer::SwitchPowerToughness, VmModifier::SwapStats { left, right })
                if (*left == symbols.power && *right == symbols.toughness)
                    || (*left == symbols.toughness && *right == symbols.power) =>
            {
                std::mem::swap(&mut self.power, &mut self.toughness);
            }
            _ => return Err(LayerError::Invalid("modifier outside the supported layer")),
        }
        Ok(())
    }

    fn stat_mut(
        &mut self,
        symbols: &Symbols<'_>,
        stat: u32,
    ) -> Result<&mut Option<i32>, LayerError> {
        if stat == symbols.power {
            return Ok(&mut self.power);
        }
        if stat == symbols.toughness {
            return Ok(&mut self.toughness);
        }
        Err(LayerError::Invalid("unsupported derived stat"))
    }
}

/// An original ability with one or more archived parts. Callers register
/// related slots together only when they come from one continuous effect.
pub struct StaticEffect<'p> {
    pack: &'p ArchivedGamePack,
    source: EntityRef,
    timestamp: u64,
    parts: Vec<(Layer, StaticSpecRef<'p>)>,
}

/// Modifiers from one resolution, on the original incarnations. The host
/// supplies a timestamp and advances `now` at the applicable cleanup boundary.
pub struct ResolvedEffect {
    timestamp: u64,
    expires_at: u64,
    parts: Vec<(Layer, EntityRef, VmModifier)>,
}

pub struct Layers<'p> {
    pack: &'p ArchivedGamePack,
    symbols: Symbols<'p>,
}

impl<'p> Layers<'p> {
    pub fn from_pack(pack: &'p ArchivedGamePack) -> Result<Self, LayerError> {
        Ok(Self {
            pack,
            symbols: Symbols::from_pack(pack)?,
        })
    }

    pub fn static_effect(
        &self,
        source: EntityRef,
        card: CardDefId,
        timestamp: u64,
        slots: &[u32],
    ) -> Result<StaticEffect<'p>, LayerError> {
        if slots.is_empty() || slots.iter().collect::<BTreeSet<_>>().len() != slots.len() {
            return Err(LayerError::Invalid("static effect slots"));
        }
        let mut parts = Vec::with_capacity(slots.len());
        for &slot in slots {
            let spec = read_static_spec(self.pack, card, slot)?;
            parts.push((Layer::from_symbol(spec.layer.name)?, spec));
        }
        parts.sort_by_key(|(layer, _)| *layer);
        Ok(StaticEffect {
            pack: self.pack,
            source,
            timestamp,
            parts,
        })
    }

    /// Compile the modifier intents emitted by one resolving effect. Other
    /// intents, such as a draw, are handled separately by the host.
    pub fn resolved_effect(
        &self,
        timestamp: u64,
        expires_at: u64,
        intents: &[VmIntent],
    ) -> Result<ResolvedEffect, LayerError> {
        let mut parts = Vec::with_capacity(intents.len());
        for intent in intents {
            let VmIntent::AddModifier {
                target,
                layer,
                modifier,
                duration: Duration::UntilEndOfTurn,
            } = intent
            else {
                return Err(LayerError::Invalid(
                    "expected a modifier with an end-of-turn duration",
                ));
            };
            let name = self
                .symbols
                .layer_name(*layer)
                .ok_or(LayerError::Invalid("modifier layer symbol"))?;
            parts.push((Layer::from_symbol(name)?, *target, modifier.clone()));
        }
        if parts.is_empty() {
            return Err(LayerError::Invalid("no resolved modifiers"));
        }
        parts.sort_by_key(|(layer, _, _)| *layer);
        Ok(ResolvedEffect {
            timestamp,
            expires_at,
            parts,
        })
    }

    /// Rebuild from printed values and current world identities. Earlier-layer
    /// changes are visible to subsequent selectors and to final consumers.
    pub fn calculate<'w>(
        &'w self,
        world: &'w WorldState,
        static_effects: &[StaticEffect<'p>],
        resolved: &[ResolvedEffect],
        now: u64,
    ) -> Result<LayerView<'w>, LayerError> {
        self.calculate_with_attachments(world, static_effects, resolved, now, None)
    }

    pub(crate) fn calculate_with_attachments<'w, 'e>(
        &'w self,
        world: &'w WorldState,
        static_effects: impl IntoIterator<Item = &'e StaticEffect<'p>>,
        resolved: &[ResolvedEffect],
        now: u64,
        attachments: Option<&'w BTreeMap<EntityRef, EntityRef>>,
    ) -> Result<LayerView<'w>, LayerError>
    where
        'p: 'e,
    {
        let mut view = LayerView::printed(world, self.pack, &self.symbols, attachments)?;
        let mut registered = BTreeSet::new();
        let mut effects = Vec::new();
        for effect in static_effects {
            if !std::ptr::eq(self.pack, effect.pack)
                || !effect
                    .parts
                    .iter()
                    .all(|(_, part)| registered.insert((effect.source, part.slot_index)))
            {
                return Err(LayerError::Invalid("duplicate or foreign static effect"));
            }
            effects.push(Effect::from_static(effect));
        }
        effects.extend(
            resolved
                .iter()
                .filter(|effect| now < effect.expires_at)
                .map(Effect::from_resolved),
        );
        // Stable input order can break host-provided timestamp ties. If Magic
        // requires a choice between simultaneous timestamps, the host assigns it.
        effects.sort_by_key(Effect::timestamp);
        for layer in Layer::ORDER {
            let mut todo: Vec<_> = effects
                .iter()
                .enumerate()
                .filter_map(|(index, effect)| effect.parts_in(layer).then_some(index))
                .collect();
            while !todo.is_empty() {
                let plans: Vec<_> = todo
                    .iter()
                    .map(|&index| effects[index].plan(&view, layer))
                    .collect::<Result<_, _>>()?;
                let next = self.next_effect(&view, layer, &effects, &todo, &plans)?;
                let effect = &mut effects[todo.remove(next)];
                if let Some(plan) = &plans[next] {
                    view.apply(layer, &plan.changes)?;
                    if let Effect::Static { selected, .. } = effect
                        && selected.is_none()
                    {
                        *selected = Some(plan.selected.clone());
                    }
                }
            }
        }
        Ok(view)
    }

    fn next_effect(
        &self,
        view: &LayerView<'_>,
        layer: Layer,
        effects: &[Effect<'_, 'p>],
        todo: &[usize],
        plans: &[Option<Plan>],
    ) -> Result<usize, LayerError> {
        if todo.len() == 1 {
            return Ok(0);
        }
        let mut dependencies = vec![Vec::new(); todo.len()];
        for (right, plan) in plans.iter().enumerate() {
            let Some(plan) = plan.as_ref().filter(|plan| !plan.changes.is_empty()) else {
                continue;
            };
            let mut trial = view.clone();
            trial.apply(layer, &plan.changes)?;
            for (left, effect) in todo.iter().map(|&index| &effects[index]).enumerate() {
                if left != right && effect.plan(&trial, layer)? != plans[left] {
                    dependencies[left].push(right);
                }
            }
        }
        Ok(first_ready(&dependencies))
    }
}

enum Effect<'g, 'p> {
    Static {
        effect: &'g StaticEffect<'p>,
        selected: Option<Vec<EntityRef>>,
    },
    Resolved(&'g ResolvedEffect),
}

#[derive(PartialEq, Eq)]
struct Plan {
    selected: Vec<EntityRef>,
    changes: Vec<(EntityRef, VmModifier)>,
}

impl<'g, 'p> Effect<'g, 'p> {
    fn from_static(effect: &'g StaticEffect<'p>) -> Self {
        Self::Static {
            effect,
            selected: None,
        }
    }
    fn from_resolved(effect: &'g ResolvedEffect) -> Self {
        Self::Resolved(effect)
    }

    fn timestamp(&self) -> u64 {
        match self {
            Self::Static { effect, .. } => effect.timestamp,
            Self::Resolved(effect) => effect.timestamp,
        }
    }

    fn parts_in(&self, layer: Layer) -> bool {
        match self {
            Self::Static { effect, .. } => effect.parts.iter().any(|(at, _)| *at == layer),
            Self::Resolved(effect) => effect.parts.iter().any(|(at, _, _)| *at == layer),
        }
    }

    fn plan(&self, view: &LayerView<'_>, layer: Layer) -> Result<Option<Plan>, LayerError> {
        match self {
            Self::Resolved(effect) => {
                let changes = effect
                    .parts
                    .iter()
                    .filter(|(at, target, _)| *at == layer && view.object(*target).is_some())
                    .map(|(_, target, modifier)| (*target, modifier.clone()))
                    .collect();
                Ok(Some(Plan {
                    selected: Vec::new(),
                    changes,
                }))
            }
            Self::Static { effect, selected } => {
                let (initial_layer, first) = &effect.parts[0];
                let targets = if let Some(selected) = selected {
                    selected.clone()
                } else {
                    let source = effect.source;
                    if *initial_layer != layer || !view.static_active(source, first) {
                        return Ok(None);
                    }
                    let mut targets = Vec::new();
                    for target in view.entities() {
                        if first.applies_to(view, source, target)? {
                            targets.push(target);
                        }
                    }
                    targets
                };
                let mut changes = Vec::new();
                for (_, spec) in effect.parts.iter().filter(|(at, _)| *at == layer) {
                    for &target in &targets {
                        changes.extend(
                            spec.modifiers_for_selected(view, effect.source, target)?
                                .into_iter()
                                .map(|modifier| (target, modifier)),
                        );
                    }
                }
                Ok(Some(Plan {
                    selected: targets,
                    changes,
                }))
            }
        }
    }
}

/// An edge points at a prerequisite. Edges inside a dependency loop are
/// ignored, while edges leaving that loop still delay it.
fn first_ready(dependencies: &[Vec<usize>]) -> usize {
    fn reaches(dependencies: &[Vec<usize>], start: usize, goal: usize) -> bool {
        let mut seen = vec![false; dependencies.len()];
        let mut todo = vec![start];
        while let Some(node) = todo.pop() {
            if node == goal {
                return true;
            }
            if !std::mem::replace(&mut seen[node], true) {
                todo.extend(&dependencies[node]);
            }
        }
        false
    }

    dependencies
        .iter()
        .enumerate()
        .position(|(node, requirements)| {
            if requirements.is_empty() {
                return true;
            }
            let in_component =
                |other| reaches(dependencies, node, other) && reaches(dependencies, other, node);
            dependencies
                .iter()
                .enumerate()
                .all(|(other, requirements)| {
                    !in_component(other) || requirements.iter().copied().all(in_component)
                })
        })
        .expect("a finite dependency graph has a ready component")
}

#[cfg(test)]
mod tests {
    use super::first_ready;

    #[test]
    fn prerequisite_overrides_timestamp_and_independent_effects_use_timestamp() {
        assert_eq!(first_ready(&[vec![2], vec![], vec![]]), 1);
        assert_eq!(first_ready(&[vec![1], vec![]]), 1);
    }

    #[test]
    fn dependency_loop_uses_timestamp_after_external_dependencies() {
        assert_eq!(first_ready(&[vec![1], vec![0]]), 0);
        assert_eq!(first_ready(&[vec![1], vec![0, 2], vec![]]), 2);
    }
}
