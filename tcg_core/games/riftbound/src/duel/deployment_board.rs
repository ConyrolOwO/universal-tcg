//! 部署费用与合法性评估使用的棋盘只读适配视图。

use super::*;

pub(super) struct DeploymentBoard<'a, 'p> {
    pub(super) board: &'a BoardModel<'p>,
    pub(super) fields: &'a [BattlefieldControl],
    pub(super) services: BoardServices<'a>,
}

impl DeploymentState for DeploymentBoard<'_, '_> {
    fn discount_unit(&self, actor: SeatId, price: &mut crate::resources::BoxCost) {
        self.services.facts.discount_unit(actor, price);
    }

    fn permits_permanent(&self, actor: SeatId, kind: DeploymentKind) -> bool {
        self.services.facts.permits_permanent(actor, kind)
    }

    fn permits_trash(&self, world: &WorldState, actor: SeatId) -> bool {
        self.board
            .view(world, self.services)
            .controls_trait(actor, "play_from_trash")
    }
    fn permits_name(&self, world: &WorldState, actor: SeatId, source: EntityRef) -> bool {
        self.board
            .view(world, self.services)
            .permits_name(actor, source)
    }

    fn has_named_plays(&self) -> bool {
        !self.services.facts.named_plays.is_empty()
    }

    fn has_play_keywords(&self, world: &WorldState) -> bool {
        (self.board.rule_flags(world, self.services.facts) & crate::board_view::RULE_PLAY_KEYWORDS)
            != 0
    }

    fn has_destination_rules(&self, world: &WorldState) -> bool {
        (self.board.rule_flags(world, self.services.facts)
            & crate::board_view::RULE_DESTINATION_RULES)
            != 0
    }

    fn has_lone_enemy_trait(&self, world: &WorldState) -> bool {
        (self.board.rule_flags(world, self.services.facts) & crate::board_view::RULE_ENTRY_RULES)
            != 0
    }

    fn has_self_traits(&self, world: &WorldState) -> bool {
        (self.board.rule_flags(world, self.services.facts) & crate::board_view::RULE_SELF_TRAITS)
            != 0
    }

    fn has_target_restrictions(&self, world: &WorldState) -> bool {
        (self.board.rule_flags(world, self.services.facts)
            & crate::board_view::RULE_BOARD_TARGET_RESTRICTIONS)
            != 0
    }

    fn has_copy_layer(&self, world: &WorldState) -> bool {
        self.board.view(world, self.services).has_copy_layer()
    }

    fn has_local_play_costs(&self, world: &WorldState) -> bool {
        (self.board.rule_flags(world, self.services.facts)
            & crate::board_view::RULE_LOCAL_PLAY_COST)
            != 0
    }

    fn has_legend_resources(&self, world: &WorldState) -> bool {
        (self.board.rule_flags(world, self.services.facts)
            & crate::board_view::RULE_LEGEND_RESOURCE)
            != 0
    }

    fn has_cost_modifiers(&self, world: &WorldState, actor: SeatId) -> bool {
        let flags = self.board.rule_flags(world, self.services.facts);
        (flags
            & (crate::board_view::RULE_UNIT_COST_RULES
                | crate::board_view::RULE_SHOWDOWN_COST_RULES))
            != 0
            || self.services.facts.has_deployment_cost_modifiers(actor)
            || self.board.view(world, self.services).has_copy_layer()
    }

    fn destination_affects_price(&self) -> bool {
        false
    }

    fn permits_banished(&self, actor: SeatId, source: EntityRef) -> bool {
        self.services
            .facts
            .play_permissions
            .contains(&(actor, source))
    }
    fn next_unit_any_site(&self, actor: SeatId) -> bool {
        self.services.facts.next_unit_any_site[usize::from(actor.index())]
    }
    fn next_unit_accelerate(&self, actor: SeatId) -> bool {
        self.services.facts.next_unit_accelerate[usize::from(actor.index())]
    }

    fn gear_waiver(&self, actor: SeatId) -> Option<u32> {
        self.services.facts.gear_waivers[usize::from(actor.index())]
            .last()
            .copied()
    }

    fn expressions<'s>(&'s self, world: &'s WorldState) -> impl ExprHost + 's {
        self.board.view(world, self.services)
    }

    fn grant_expressions<'s>(
        &'s self,
        world: &'s WorldState,
        pools: &'s ResourcePools,
        source: EntityRef,
        staged_origin: Option<ZoneId>,
    ) -> impl ExprHost + 's {
        self.board
            .view(
                world,
                BoardServices {
                    resources: Some(pools),
                    ..self.services
                },
            )
            .with_staged_origin(source, staged_origin)
    }

    fn play_cost_expressions<'s>(
        &'s self,
        world: &'s WorldState,
        source: EntityRef,
        card_type: u32,
    ) -> impl ExprHost + 's {
        self.board
            .view(world, self.services)
            .with_play_card_type(source, card_type)
    }
    fn adjust_next_card_box(
        &self,
        _: &WorldState,
        actor: SeatId,
        cost: &mut crate::resources::BoxCost,
    ) {
        self.services.facts.adjust_next_card_box(actor, cost);
    }
    fn grants_play_keyword(
        &self,
        world: &WorldState,
        actor: SeatId,
        card: EntityRef,
        keyword: u32,
    ) -> bool {
        self.board
            .view(world, self.services)
            .grants_play_keyword(actor, card, keyword)
    }
    fn optional_cost_rebates(&self, world: &WorldState, actor: SeatId) -> u32 {
        self.board
            .view(world, self.services)
            .optional_cost_rebates(actor)
    }
    fn battlefield_controller(&self, _: &WorldState, zone: ZoneId) -> Option<SeatId> {
        self.fields
            .iter()
            .find(|field| field.site == zone)
            .and_then(|field| field.controller)
    }
    fn has_played_permanent_at(&self, actor: SeatId, source: EntityRef) -> bool {
        self.services.history.has_played_permanent_at(actor, source)
    }
    fn is_attacking(&self, actor: SeatId, site: ZoneId) -> bool {
        self.services.facts.is_attacking(actor, site)
    }
    fn has_site_event(&self, actor: SeatId, zone: ZoneId, event: u32) -> bool {
        self.services
            .facts
            .site_events_this_turn
            .contains(&(actor, zone, event))
    }
    fn allows_unit_play(&self, world: &WorldState, actor: SeatId, zone: ZoneId) -> bool {
        !self
            .board
            .view(world, self.services)
            .restricts_site_action(actor, zone, "play_unit")
    }
    fn destination_surcharge(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        site: ZoneId,
    ) -> Option<u32> {
        self.board
            .view(world, self.services)
            .destination_surcharge(actor, source, site)
    }
    fn grants_lone_enemy_play(&self, world: &WorldState, actor: SeatId, source: EntityRef) -> bool {
        self.board
            .view(world, self.services)
            .grants_lone_enemy_play(actor, source)
    }

    fn grants_open_play(&self, world: &WorldState, actor: SeatId) -> bool {
        self.board
            .view(world, self.services)
            .grants_open_play(actor)
    }
    fn adjust_permanent_cost(
        &self,
        world: &WorldState,
        choice: DeploymentChoice,
        kind: DeploymentKind,
        cost: &mut crate::resources::BoxCost,
    ) -> std::result::Result<(), VmError> {
        self.board.view(world, self.services).adjust_permanent_cost(
            choice.actor,
            choice.source,
            kind == DeploymentKind::Unit,
            cost,
        )
    }
    fn entry_orientation(
        &self,
        world: &WorldState,
        pools: &ResourcePools,
        item: &AnnouncedDeployment,
        orientation: u8,
    ) -> u8 {
        let view = self.board.view(
            world,
            BoardServices {
                resources: Some(pools),
                ..self.services
            },
        );
        if item.kind == DeploymentKind::Unit
            && (self.services.facts.enter_ready_this_turn[usize::from(item.paid.actor.index())]
                || view.restricts_entry_rule(item.paid.actor, "enter_exhausted")
                || view.restricts_site_action(item.paid.actor, item.destination, "enter_exhausted")
                || (self
                    .fields
                    .iter()
                    .any(|field| field.site == item.destination)
                    && view.restricts_action_on(
                        item.paid.actor,
                        item.paid.source,
                        item.paid.source,
                        "enter_exhausted_at_battlefield",
                    ))
                || view.restricts_action_on(
                    item.paid.actor,
                    item.paid.source,
                    item.paid.source,
                    "enter_exhausted",
                ))
        {
            READY
        } else {
            orientation
        }
    }
}
