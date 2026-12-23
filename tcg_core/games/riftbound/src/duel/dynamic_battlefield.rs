//! Synchronous entry replacement that adds one battlefield and its facedown slot.

use tcg_core::{
    EntityState,
    derived::{LayerDuration, LayerOp, LayerPredicate},
};
use tcg_ir::{
    RuleProgram,
    static_spec::{StaticSpecRef, read_static_spec},
    vm::{Immediate, VmModifier, single_dialect_invocation},
};
use tcg_pack::{ArchivedSlotKind, ArchivedSlotStatus};

use crate::{
    board_view::printed_list,
    has_type,
    setup::{READY, SelectedBattlefield},
};

use super::*;

pub(crate) const ADD_BATTLEFIELD: &str = "create_battlefield_and_enter";

#[derive(Default)]
pub(super) struct DynamicBattlefield<'p> {
    producers: Vec<Profile<'p>>,
    aura_zone_mask: u128,
    board_target_zone_mask: u128,
    open_routes: Option<u32>,
}

struct Profile<'p> {
    producer: CardDefId,
    template: CardDefId,
    auras: Vec<StaticSpecRef<'p>>,
    route_rules: Vec<StaticSpecRef<'p>>,
}

impl<'p> DynamicBattlefield<'p> {
    pub(super) fn read(pack: &'p ArchivedGamePack) -> Result<Self> {
        let Some(op) = pack_symbol(pack, "dialect_op", ADD_BATTLEFIELD) else {
            return Ok(Self::default());
        };
        let op = u16::try_from(op)?;
        let field_type = pack_symbol(pack, "card_type", "battlefield")
            .ok_or(MatchError::MissingSymbol("battlefield"))?;
        let unit_type =
            pack_symbol(pack, "card_type", "unit").ok_or(MatchError::MissingSymbol("unit"))?;
        let mut producers = Vec::new();
        for (index, definition) in pack.cards.iter().enumerate() {
            if !has_type(definition, unit_type) {
                continue;
            }
            let start = definition.slots.start.to_native();
            for slot in start..start + definition.slots.len.to_native() {
                let rule = RuleProgram::new(pack, slot)?;
                if !matches!(rule.slot().status, ArchivedSlotStatus::Executable) {
                    continue;
                }
                let Some(args) = single_dialect_invocation(pack, rule, op)? else {
                    continue;
                };
                let [Immediate::Card(template)] = args.as_slice() else {
                    return Err(
                        VmError::Malformed("dynamic battlefield needs one token template").into(),
                    );
                };
                let template_def = pack
                    .cards
                    .get(*template as usize)
                    .filter(|card| has_type(card, field_type))
                    .ok_or(VmError::Malformed("invalid dynamic battlefield template"))?;
                if !printed_list(pack, template_def, "super_types")
                    .is_some_and(|types| types.contains(&"token"))
                {
                    return Err(VmError::Malformed("dynamic battlefield must be a token").into());
                }
                let card = CardDefId(u32::try_from(index)?);
                if producers
                    .last()
                    .is_some_and(|profile: &Profile<'_>| profile.producer == card)
                {
                    return Err(
                        VmError::Malformed("duplicate dynamic battlefield entry rule").into(),
                    );
                }
                let template = CardDefId(*template);
                producers.push(Profile {
                    producer: card,
                    template,
                    auras: static_layer(pack, card, "add_might")?,
                    route_rules: static_layer(pack, template, "keywords")?,
                });
            }
        }
        let mut aura_zone_mask = 0u128;
        for profile in &producers {
            for aura in &profile.auras {
                aura_zone_mask |= crate::symbols::zone_kind_mask(&aura.active_zones);
            }
        }
        let mut board_target_zone_mask = 0u128;
        for kind in [
            pack_symbol(pack, "zone", "base"),
            pack_symbol(pack, "zone", "battlefield"),
        ]
        .into_iter()
        .flatten()
        {
            if kind < 128 {
                board_target_zone_mask |= 1u128 << kind;
            }
        }
        Ok(Self {
            producers,
            aura_zone_mask,
            board_target_zone_mask,
            open_routes: pack_symbol(pack, "keyword", "OpenRoutes"),
        })
    }

    pub(super) fn aura_cards(&self) -> (impl Iterator<Item = CardDefId> + '_, u128) {
        (
            self.producers
                .iter()
                .filter(|p| !p.auras.is_empty())
                .map(|p| p.producer),
            self.aura_zone_mask,
        )
    }

    pub(super) fn token(&self, definition: CardDefId) -> Option<CardDefId> {
        self.profile(definition).map(|profile| profile.template)
    }

    fn profile(&self, definition: CardDefId) -> Option<&Profile<'p>> {
        self.producers
            .binary_search_by_key(&definition.0, |profile| profile.producer.0)
            .ok()
            .map(|index| &self.producers[index])
    }

    pub(super) fn append_might_layers(
        &self,
        world: &WorldState,
        board: &impl ExprHost,
        has_copy_layer: bool,
        rules: &mut Vec<LayerRule>,
    ) -> Result<()> {
        if self.producers.is_empty() || self.aura_zone_mask == 0 {
            return Ok(());
        }
        let mask = self.aura_zone_mask;
        let mut targets: Option<Vec<EntityRef>> = None;
        for zone in (0..world.zone_count()).map(ZoneId) {
            let Some(zone_state) = world.zone(zone) else {
                continue;
            };
            let kind = u32::from(zone_state.kind);
            if mask != u128::MAX && (kind >= 128 || (mask & (1u128 << kind)) == 0) {
                continue;
            }
            for &id in world.members(zone).unwrap_or_default() {
                let Some(state) = world.entity(id) else {
                    continue;
                };
                let (source, profile) = if has_copy_layer {
                    let source = EntityRef {
                        entity: id,
                        incarnation: state.incarnation,
                    };
                    let Some(profile) = board
                        .card_definition(source)
                        .and_then(|definition| self.profile(definition))
                    else {
                        continue;
                    };
                    (source, profile)
                } else {
                    let Some(profile) = self.profile(state.definition) else {
                        continue;
                    };
                    (
                        EntityRef {
                            entity: id,
                            incarnation: state.incarnation,
                        },
                        profile,
                    )
                };
                for aura in &profile.auras {
                    let all_targets = targets.get_or_insert_with(|| {
                        let tmask = self.board_target_zone_mask;
                        let mut list = Vec::with_capacity(16);
                        for tz in (0..world.zone_count()).map(ZoneId) {
                            if let Some(zs) = world.zone(tz) {
                                let tk = u32::from(zs.kind);
                                if tk < 128 && (tmask & (1u128 << tk)) != 0 {
                                    for &tid in world.members(tz).unwrap_or_default() {
                                        if let Some(t) = world.bind_entity(tid) {
                                            list.push(t);
                                        }
                                    }
                                }
                            }
                        }
                        list
                    });
                    for &target in all_targets.iter() {
                        for modifier in aura.modifiers_for(board, source, target)? {
                            let VmModifier::AddStat { stat, amount } = modifier else {
                                return Err(VmError::Malformed(
                                    "unsupported entry producer aura modifier",
                                )
                                .into());
                            };
                            rules.push(LayerRule {
                                layer: u8::try_from(aura.layer.id)?,
                                timestamp: u64::from(source.incarnation.0),
                                source: Some(source),
                                duration: LayerDuration::Ongoing,
                                predicate: LayerPredicate::Entity(target),
                                operation: LayerOp::AddStat {
                                    index: u8::try_from(stat)?,
                                    amount,
                                },
                            });
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn opens_routes(
        &self,
        board: &impl ExprHost,
        field: SelectedBattlefield,
        actor: SeatId,
    ) -> bool {
        let Some(keyword) = self.open_routes else {
            return false;
        };
        self.producers
            .iter()
            .find(|profile| profile.template == field.definition)
            .is_some_and(|profile| {
                profile.route_rules.iter().any(|spec| {
                    spec.modifiers_for_actor(board, field.card, field.card, actor)
                        .is_ok_and(|mods| {
                            mods.contains(&VmModifier::AddKeyword {
                                keyword,
                                argument: None,
                            })
                        })
                })
            })
    }
}

fn static_layer<'p>(
    pack: &'p ArchivedGamePack,
    card: CardDefId,
    layer: &str,
) -> Result<Vec<StaticSpecRef<'p>>> {
    let slots = &pack.cards[card.0 as usize].slots;
    let start = slots.start.to_native();
    let mut relevant = Vec::new();
    for index in start..start + slots.len.to_native() {
        let slot = &pack.bytecode.slots[index as usize];
        if matches!(slot.kind, ArchivedSlotKind::StaticAbility)
            && matches!(slot.status, ArchivedSlotStatus::Executable)
        {
            let spec = read_static_spec(pack, card, index)?;
            if spec.layer.name == layer {
                relevant.push(spec);
            }
        }
    }
    Ok(relevant)
}

pub(super) fn add_battlefield(
    world: &mut WorldState,
    zones: Zones,
    actor: SeatId,
    template: CardDefId,
) -> Result<SelectedBattlefield> {
    let field_spec = world
        .zone(zones.fields[0])
        .ok_or(WorldError::NoZone(zones.fields[0]))?;
    let concealed_spec = world
        .zone(zones.concealed[0])
        .ok_or(WorldError::NoZone(zones.concealed[0]))?;
    let site = world.add_zone(field_spec)?;
    world.add_zone(concealed_spec)?;
    let slot = world
        .members(zones.battlefield_cards)
        .ok_or(WorldError::NoZone(zones.battlefield_cards))?
        .len();
    let id = world.add_entity(
        EntityState {
            definition: template,
            owner: actor,
            controller: actor,
            orientation: READY,
            ..EntityState::default()
        },
        Location {
            zone: zones.battlefield_cards,
            slot: u16::try_from(slot)?,
        },
    )?;
    let card = world.bind_entity(id).ok_or(WorldError::NoEntity(id))?;
    Ok(SelectedBattlefield {
        site,
        card,
        definition: template,
    })
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn open_route_site(&self) -> Option<ZoneId> {
        self.additional_battlefield
            .filter(|&field| {
                self.rules
                    .dynamic_battlefield
                    .opens_routes(&self.view(), field, self.turn.active())
            })
            .map(|field| field.site)
    }

    pub(super) fn resolve_permanent_entry(
        &mut self,
        id: ChainId,
        item: &AnnouncedDeployment,
    ) -> Result<EnteredDeployment> {
        let zones = self.zones();
        let field_count = self.field_count();
        let template = if self.additional_battlefield.is_none()
            && item.kind == crate::deployment::DeploymentKind::Unit
        {
            self.rules.dynamic_battlefield.token(item.definition)
        } else {
            None
        };
        let mut scores = *self.turn.scores();
        let (history, priority) = self.turn.history_and_priority();
        let board = DeploymentBoard {
            board: &self.board,
            fields: &self.fields[..field_count],
            services: BoardServices {
                history,
                resources: None,
                facts: &self.facts,
            },
        };
        let world = &mut self.entry.world;
        let mark = template.map(|_| world.begin()).transpose()?;
        let step = (|| -> Result<_> {
            let field = template
                .map(|template| add_battlefield(world, zones, item.paid.actor, template))
                .transpose()?;
            if let Some(field) = field {
                scores.add_battlefield(field.site)?;
            }
            let entered = self.rules.deployment.finish_entry_at(
                &mut DeploymentContext {
                    world,
                    pools: &mut self.resources,
                    runes: &self.rules.runes,
                    board: &board,
                },
                priority,
                id,
                item,
                field.map(|field| field.site),
                self.show_off.disclosed_on(id),
            )?;
            Ok((entered, field))
        })();
        let (entered, field) = match step {
            Ok(entered) => {
                if let Some(mark) = mark {
                    world.commit(mark)?;
                }
                entered
            }
            Err(error) => {
                if let Some(mark) = mark {
                    world.rollback(mark)?;
                }
                return Err(error);
            }
        };
        if let Some(field) = field {
            #[cfg(test)]
            super::token_birth_trace::record_battlefield(field, item.paid.actor);
            self.additional_battlefield = Some(field);
            self.fields[field_count] = BattlefieldControl {
                site: field.site,
                controller: None,
            };
            self.facts
                .set_associated_zone(field.card, self.rules.site_relation, Some(field.site));
            self.facts.set_site_controller(field.card, None);
            *self.turn.scores_mut() = scores;
        }
        Ok(entered)
    }
}
