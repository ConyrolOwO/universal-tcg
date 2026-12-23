use std::collections::BTreeSet;

use tcg_core::{CardDefId, EntityRef, SeatId, ZoneId};
use tcg_pack::game_pack::symbol_tag;

use crate::{
    ArchivedCellValue, ArchivedGamePack, RuleProgram,
    eval::{EvalContext, ExprHost},
    play_spec::EvaluatedDiscount,
    replacement_spec::{TurnRegistration, registered_rule_slot},
};

use super::{
    DeclarationRef, Duration, PrefixRemainder, PrefixSelection, PrintedCardFilter,
    PrintedStatBounds, VmError, VmValue,
    fields::{Fields, cell_node, integer, symbol_id, unsigned},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DamageTarget {
    Entity(EntityRef),
    Player(SeatId),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VmDamageHit {
    pub source: EntityRef,
    pub target: EntityRef,
    pub amount: i32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VmMoveRoute {
    pub entity: EntityRef,
    pub destination: ZoneId,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Placement {
    Top,
    Bottom,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MoveReason {
    Effect,
    Discard,
    Return,
    Recall,
    /// Apply movement restrictions and publish movement facts without base payment.
    Relocate,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Orientation {
    Ready,
    Exhausted,
    FaceUp,
    FaceDown,
    Attack,
    Defense,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Audience {
    All,
    Players(Vec<SeatId>),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum VmModifier {
    SetStat {
        stat: u32,
        amount: i32,
    },
    AddStat {
        stat: u32,
        amount: i32,
    },
    MultiplyStat {
        stat: u32,
        amount: i32,
    },
    SwapStats {
        left: u32,
        right: u32,
    },
    AddKeyword {
        keyword: u32,
        argument: Option<i32>,
    },
    RemoveKeyword(u32),
    RemoveAllAbilities,
    AddTrait(u32),
    RemoveTrait(u32),
    AddType(u32),
    RemoveType(u32),
    SetTypes(Vec<u32>),
    SetController(SeatId),
    Restriction(DeclarationRef),
    /// Restrict targeting by the opponent of the affected object's live controller.
    RestrictOpponentTargeting,
    GrantPlay(DeclarationRef),
    /// An activated effect from the card that issued this modifier.
    GrantActivation {
        slot: u32,
        ability: u32,
    },
    PlayCostDiscount {
        resource: u32,
        discount: EvaluatedDiscount,
        destination: Option<ZoneId>,
        active_turn_only: bool,
        first_matching_play_each_turn: bool,
    },
    PlayCostIncrease {
        resource: u32,
        amount: u32,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VmKeywordGrant {
    pub keyword: u32,
    pub argument: Option<i32>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VmTokenDestination {
    ChooseLegal,
    LockedZoneOrChooseLegal,
    Fixed(ZoneId),
}

impl VmTokenDestination {
    /// Supply the verified concealed placement from this play's receipt.
    pub fn with_locked_zone(self, locked: Option<ZoneId>) -> Self {
        match self {
            Self::LockedZoneOrChooseLegal => locked.map_or(Self::ChooseLegal, Self::Fixed),
            destination => destination,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AttachmentEligibility {
    Eligible,
    HostInvalidated,
    AttachmentUnavailable,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VmPlayModifier {
    EntryOrientation {
        orientation: Orientation,
    },
    GrantKeyword {
        keyword: u32,
    },
    BonusDamage {
        amount: u32,
    },
    WaiveResource {
        resource: u32,
        maximum: u32,
    },
    CounterBonus {
        counter: u32,
        stat: u32,
        amount: u32,
    },
    ExtraDestination {
        zone_kind: u32,
    },
    WaivePlacementCost {
        zone_kind: u32,
    },
}

/// A mandatory transfer or an optional transfer instead of cancellation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ControlPrice {
    Unconditional,
    Pay(u32),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum VmIntent {
    PayCost {
        resources: Vec<u32>,
    },
    RestrictPlayUntilTurnEnd {
        player: SeatId,
        card_type: u32,
    },
    /// Remove the original lower chain item if game rules permit this counter.
    /// A physical card is sent to the corresponding zone of its owner.
    CounterChainItem {
        item: u32,
        owner_zone: u32,
        control_instead: Option<ControlPrice>,
    },
    DealDamage {
        target: DamageTarget,
        amount: i32,
        source: Option<EntityRef>,
    },
    DealAllocatedDamage {
        allocation: Vec<(EntityRef, i32)>,
        source: Option<EntityRef>,
    },
    /// Quantities are sampled before replacements. Capture source attribution
    /// at batch entry and commit the remaining hits in the same window.
    DealDamageBatch {
        hits: Vec<VmDamageHit>,
    },
    Draw {
        player: SeatId,
        count: i32,
    },
    DiscardDeckTop {
        player: SeatId,
        count: std::num::NonZeroU32,
    },
    AwardPoints {
        player: SeatId,
        count: u32,
    },
    /// The next matching play this turn may pay its printed cost again for
    /// one additional, independently declared execution.
    GrantPlayModifierUntilTurnEnd {
        player: SeatId,
        card_type: Option<u32>,
        next_only: bool,
        modifier: VmPlayModifier,
    },
    GrantNextPlayRepeatUntilTurnEnd {
        player: SeatId,
        card_type: u32,
    },
    /// Privately inspect the player's top object. It may stay in place or move
    /// to the bottom of the same zone. An empty zone needs no choice.
    InspectTop {
        player: SeatId,
        zone: ZoneId,
    },
    InspectReorder {
        player: SeatId,
        zone: ZoneId,
        max_count: u16,
    },
    WinGame {
        player: SeatId,
    },
    /// Resolve one ordered-prefix inspection. The host uses the policy to
    /// place the public reveal and its replacements before or after selection.
    InspectPrefix {
        player: SeatId,
        zone: ZoneId,
        max_count: u16,
        selection: PrefixSelection,
        filter: PrintedCardFilter,
        selected_to: ZoneId,
        remainder: PrefixRemainder,
    },
    /// Queue individual plays owned and controlled by the player. Apply the
    /// fixed destination's restrictions and token replacements before queuing.
    /// Resolve each queued play after the producer resolves, choosing a legal
    /// destination only where requested. Recheck restrictions before entry.
    /// An explicit ready request still uses the same entry procedure as a play
    /// with the host's usual orientation.
    PlayUnitTokens {
        player: SeatId,
        token_card: CardDefId,
        count: u16,
        destination: VmTokenDestination,
        ready: bool,
    },
    /// Queue individual plays owned and controlled by the player. Resolve them
    /// in queue order, applying the token definition's regular entry rules.
    QueueTokenPlays {
        player: SeatId,
        token_card: CardDefId,
        count: u16,
        destination: ZoneId,
        ready: bool,
    },
    QueueTokenPlaysInKind {
        player: SeatId,
        token_card: CardDefId,
        count: u16,
        zone_kind: u32,
        ready: bool,
    },
    Move {
        cards: Vec<EntityRef>,
        to: ZoneId,
        position: Option<Placement>,
        reason: Option<MoveReason>,
        preserve_orientation: bool,
    },
    /// Evaluate all routes against the initial state before applying movement.
    /// The host checks individual route legality and combined costs, then applies
    /// successful routes in order before publishing observers for the group.
    MoveAlongRoutes {
        routes: Vec<VmMoveRoute>,
        reason: MoveReason,
        preserve_orientation: bool,
    },
    /// Transfer the available ordered prefix in one host transaction. Resolve
    /// entry conditions and additional cards before committing. The outcome's
    /// actual count covers the requested portion of the transfer.
    MovePrefix {
        player: SeatId,
        from: ZoneId,
        to: ZoneId,
        count: i32,
        orientation: Orientation,
    },
    /// One owner-directed return, with the host's return replacement and
    /// exit rules applied to the entire group before committing.
    ReturnToOwner {
        cards: Vec<EntityRef>,
        zone_kind: u32,
    },
    /// Move cards by source zone and owner's destination in group order.
    MoveToOwner {
        cards: Vec<EntityRef>,
        zone_kind: u32,
    },
    /// Handle one attempted attachment. An ineligible request reports the
    /// missed attachment without changing relations or refunding costs. For an
    /// eligible request the host rechecks both incarnations and commits any
    /// move to the host's zone and replacement of the old edge atomically.
    /// An identical existing edge does not produce a new attachment event.
    Attach {
        relation: u32,
        attachment: EntityRef,
        host: EntityRef,
        eligibility: AttachmentEligibility,
    },
    Detach {
        relation: u32,
        attachment: EntityRef,
        host: EntityRef,
    },
    Destroy {
        cards: Vec<EntityRef>,
    },
    /// The specified player performs this action on behalf of the original effect.
    DestroyBy {
        player: SeatId,
        cards: Vec<EntityRef>,
    },
    /// Commit after damage choices settle and before scanning the resulting
    /// state for destruction. Ignore a subject that left its incarnation.
    RegisterTurnReplacement(TurnRegistration),
    QueueExtraTurn {
        player: SeatId,
    },
    AddResource {
        player: SeatId,
        resource: u32,
        count: i32,
    },
    ChangeKeyword {
        target: EntityRef,
        keyword: u32,
        present: bool,
        duration: Duration,
    },
    /// Apply all grants before emitting a single event for the successful batch.
    /// Recheck recipient incarnation, zone and type. Keep each grant attached to
    /// its recipient, preserving it through movement within the active zones
    /// and expiring it on exit or at the stated duration boundary. Grants
    /// persist after the source leaves. The host combines each keyword's
    /// arguments by its game policy. An empty application produces no event.
    GrantKeywords {
        targets: Vec<EntityRef>,
        grants: Vec<VmKeywordGrant>,
        active_zones: Vec<u32>,
        card_type: u32,
        duration: Duration,
    },
    AddModifier {
        target: EntityRef,
        layer: u32,
        modifier: VmModifier,
        duration: Duration,
    },
    /// Apply a common modifier to this selection in one host transaction.
    AddGroupModifier {
        targets: Vec<EntityRef>,
        layer: u32,
        modifier: VmModifier,
        duration: Duration,
    },
    SetCounter {
        target: EntityRef,
        counter: u32,
        amount: i32,
    },
    /// Add to the current count of each eligible incarnation in input order.
    /// The host applies each counter's cap, scope and lifecycle, commits the
    /// whole batch before capturing observers, and emits nothing for a no-op.
    AddCounters {
        targets: Vec<EntityRef>,
        counter: u32,
        amount: u16,
    },
    SetOrientation {
        target: EntityRef,
        orientation: Orientation,
    },
    SetGroupOrientation {
        targets: Vec<EntityRef>,
        orientation: Orientation,
    },
    Reveal {
        cards: Vec<EntityRef>,
        audience: Audience,
    },
    /// Reveal only the current occupants and close the display with this item.
    RevealZoneForResolution {
        zone: ZoneId,
        audience: Audience,
    },
    /// Grant an audience member a live view of eligible controlled cards for
    /// the current turn, including cards that subsequently enter the zone.
    GrantControlledZoneVisibilityUntilTurnEnd {
        zone_kind: u32,
        controller: SeatId,
        viewer: SeatId,
    },
    Shuffle {
        zone: ZoneId,
    },
    GainLife {
        player: SeatId,
        amount: i32,
    },
}

impl VmIntent {
    #[inline]
    pub const fn kind_name(&self) -> &'static str {
        match self {
            Self::PayCost { .. } => "pay_cost",
            Self::RestrictPlayUntilTurnEnd { .. } => "restrict_play_until_turn_end",
            Self::CounterChainItem { .. } => "counter_chain_item",
            Self::DealDamage { .. } => "deal_damage",
            Self::DealAllocatedDamage { .. } => "deal_allocated_damage",
            Self::DealDamageBatch { .. } => "deal_damage_batch",
            Self::Draw { .. } => "draw",
            Self::DiscardDeckTop { .. } => "discard_deck_top",
            Self::AwardPoints { .. } => "award_points",
            Self::GrantPlayModifierUntilTurnEnd { .. } => "grant_play_modifier_until_turn_end",
            Self::GrantNextPlayRepeatUntilTurnEnd { .. } => "grant_next_play_repeat_until_turn_end",
            Self::InspectTop { .. } => "inspect_top",
            Self::InspectReorder { .. } => "inspect_reorder",
            Self::WinGame { .. } => "win_game",
            Self::InspectPrefix { .. } => "inspect_prefix",
            Self::PlayUnitTokens { .. } => "play_unit_tokens",
            Self::QueueTokenPlays { .. } | Self::QueueTokenPlaysInKind { .. } => {
                "queue_token_plays"
            }
            Self::Move { .. } => "move",
            Self::MoveAlongRoutes { .. } => "move_along_routes",
            Self::MovePrefix { .. } => "move_prefix",
            Self::ReturnToOwner { .. } => "return_to_owner",
            Self::MoveToOwner { .. } => "move_to_owner",
            Self::Attach { .. } => "attach",
            Self::Detach { .. } => "detach",
            Self::Destroy { .. } => "destroy",
            Self::DestroyBy { .. } => "destroy_by",
            Self::RegisterTurnReplacement(_) => "register_turn_replacement",
            Self::QueueExtraTurn { .. } => "queue_extra_turn",
            Self::AddResource { .. } => "add_resource",
            Self::ChangeKeyword { .. } => "change_keyword",
            Self::GrantKeywords { .. } => "grant_keywords",
            Self::AddModifier { .. } => "add_modifier",
            Self::AddGroupModifier { .. } => "add_group_modifier",
            Self::SetCounter { .. } => "set_counter",
            Self::AddCounters { .. } => "add_counters",
            Self::SetOrientation { .. } => "set_orientation",
            Self::SetGroupOrientation { .. } => "set_group_orientation",
            Self::Reveal { .. } => "reveal",
            Self::RevealZoneForResolution { .. } => "reveal_zone_for_resolution",
            Self::GrantControlledZoneVisibilityUntilTurnEnd { .. } => {
                "grant_controlled_zone_visibility_until_turn_end"
            }
            Self::Shuffle { .. } => "shuffle",
            Self::GainLife { .. } => "gain_life",
        }
    }
}

pub(super) struct IntentReader<'a, 'p, H> {
    pub pack: &'p ArchivedGamePack,
    pub program: RuleProgram<'p>,
    pub slot: u32,
    pub context: &'a EvalContext<'a, 'p, H>,
}

impl<H: ExprHost> IntentReader<'_, '_, H> {
    pub fn intent(&self, node: u32, card: CardDefId) -> Result<VmIntent, VmError> {
        let args = Fields::node(self.program, node)?;
        let tag = self.tag(node)?;
        Ok(match tag {
            t if t == symbol_tag("pay_cost") => {
                let node = args.node_id("cost")?;
                if self.tag(node)? != symbol_tag("variable_resource") {
                    return Err(VmError::Malformed("unsupported resolving payment"));
                }
                let cost = Fields::node(self.program, node)?;
                let resources = cost
                    .list("resources")?
                    .iter()
                    .map(|cell| symbol_id(self.pack, &cell.value, "resource"))
                    .collect::<Result<Vec<_>, _>>()?;
                VmIntent::PayCost { resources }
            }
            t if t == symbol_tag("restrict_play_until_turn_end") => {
                VmIntent::RestrictPlayUntilTurnEnd {
                    player: self.context.player(args.node_id("player")?)?,
                    card_type: self.symbol(args, "card_type", "card_type")?,
                }
            }
            t if t == symbol_tag("counter_chain_item") => VmIntent::CounterChainItem {
                item: super::chain_item(
                    self.program,
                    self.context.registers,
                    self.context.inputs,
                    args.node_id("item")?,
                    None,
                )?,
                owner_zone: self.symbol(args, "owner_zone", "zone")?,
                control_instead: args
                    .optional_node("control_instead")?
                    .map(|node| {
                        let fields = Fields::node(self.program, node)?;
                        match fields.optional("resource") {
                            None | Some(ArchivedCellValue::Null) => Ok(ControlPrice::Unconditional),
                            Some(_) => self
                                .symbol(fields, "resource", "resource")
                                .map(ControlPrice::Pay),
                        }
                    })
                    .transpose()?,
            },
            t if t == symbol_tag("deal_damage") => {
                let target = args.node_id("target")?;
                let params = Fields::node(self.program, target)?;
                let target = match self.tag(target)? {
                    t if t == symbol_tag("entity") => {
                        DamageTarget::Entity(self.context.entity(params.node_id("entity")?)?)
                    }
                    t if t == symbol_tag("player") => {
                        DamageTarget::Player(self.context.player(params.node_id("player")?)?)
                    }
                    _ => return Err(VmError::Malformed("unknown damage target")),
                };
                VmIntent::DealDamage {
                    target,
                    amount: self.context.int(args.node_id("amount")?)?,
                    source: self.optional_entity(args, "source")?,
                }
            }
            t if t == symbol_tag("deal_allocated_damage") => {
                let allocation = if let Some(binding) = args.optional_node("allocation")? {
                    let VmValue::Allocation(allocation) = super::read_binding(
                        self.program,
                        self.context.registers,
                        self.context.inputs,
                        binding,
                    )?
                    else {
                        return Err(VmError::Malformed("expected an allocation"));
                    };
                    allocation
                } else {
                    let groups = args.list("groups")?;
                    if groups.is_empty() {
                        return Err(VmError::Malformed("empty damage allocation"));
                    }
                    let mut allocation = Vec::new();
                    for group in groups {
                        let group = Fields::node(self.program, cell_node(&group.value)?)?;
                        let amount = self.context.int(group.node_id("amount")?)?;
                        if amount > 0 {
                            for target in self.context.set(group.node_id("targets")?)? {
                                allocation.push((target, amount));
                            }
                        }
                    }
                    allocation
                };
                VmIntent::DealAllocatedDamage {
                    allocation,
                    source: self.optional_entity(args, "source")?,
                }
            }
            t if t == symbol_tag("deal_group_damage") => {
                let amount = self.context.int(args.node_id("amount")?)?;
                let allocation = self
                    .context
                    .set(args.node_id("targets")?)?
                    .into_iter()
                    .map(|target| (target, amount))
                    .collect();
                VmIntent::DealAllocatedDamage {
                    allocation,
                    source: self.optional_entity(args, "source")?,
                }
            }
            t if t == symbol_tag("deal_damage_batch") => {
                let declared = args.list("hits")?;
                if declared.is_empty() {
                    return Err(VmError::Malformed("empty damage declaration"));
                }
                let mut hits = Vec::with_capacity(declared.len());
                for hit in declared {
                    let hit = Fields::node(self.program, cell_node(&hit.value)?)?;
                    let amount = self.context.int(hit.node_id("amount")?)?;
                    if amount > 0 {
                        hits.push(VmDamageHit {
                            source: self.context.entity(hit.node_id("source")?)?,
                            target: self.context.entity(hit.node_id("target")?)?,
                            amount,
                        });
                    }
                }
                VmIntent::DealDamageBatch { hits }
            }
            t if t == symbol_tag("attach") => {
                let relation = self.symbol(args, "relation", "relation")?;
                let attachment = self.context.entity(args.node_id("attachment")?)?;
                let host = self.context.entity(args.node_id("host")?)?;
                let attachment_filter = args.node_id("attachment_filter")?;
                let host_filter = args.node_id("host_filter")?;
                let eligibility = if !self.context.filter(host_filter, host)? {
                    AttachmentEligibility::HostInvalidated
                } else if host == attachment
                    || !self.context.filter(attachment_filter, attachment)?
                {
                    AttachmentEligibility::AttachmentUnavailable
                } else {
                    AttachmentEligibility::Eligible
                };
                VmIntent::Attach {
                    relation,
                    attachment,
                    host,
                    eligibility,
                }
            }
            t if t == symbol_tag("detach") => VmIntent::Detach {
                relation: self.symbol(args, "relation", "relation")?,
                attachment: self.context.entity(args.node_id("attachment")?)?,
                host: self.context.entity(args.node_id("host")?)?,
            },
            t if t == symbol_tag("draw") => VmIntent::Draw {
                player: self.context.player(args.node_id("player")?)?,
                count: self.context.int(args.node_id("count")?)?,
            },
            t if t == symbol_tag("discard_deck_top") => {
                let count = self.context.int(args.node_id("count")?)?;
                VmIntent::DiscardDeckTop {
                    player: self.context.player(args.node_id("player")?)?,
                    count: u32::try_from(count)
                        .ok()
                        .and_then(std::num::NonZeroU32::new)
                        .ok_or(VmError::Malformed(
                            "discarding from the deck requires a positive count",
                        ))?,
                }
            }
            t if t == symbol_tag("grant_play_modifier_until_turn_end") => {
                VmIntent::GrantPlayModifierUntilTurnEnd {
                    player: self.context.player(args.node_id("player")?)?,
                    card_type: args
                        .optional("card_type")
                        .map(|_| self.symbol(args, "card_type", "card_type"))
                        .transpose()?,
                    next_only: args.bool("next_only")?,
                    modifier: self.play_modifier(args.node_id("modifier")?)?,
                }
            }
            t if t == symbol_tag("grant_next_play_repeat_until_turn_end") => {
                VmIntent::GrantNextPlayRepeatUntilTurnEnd {
                    player: self.context.player(args.node_id("player")?)?,
                    card_type: self.symbol(args, "card_type", "card_type")?,
                }
            }
            t if t == symbol_tag("win_game") => VmIntent::WinGame {
                player: self.context.player(args.node_id("player")?)?,
            },
            t if t == symbol_tag("inspect_reorder") => VmIntent::InspectReorder {
                player: self.context.player(args.node_id("player")?)?,
                zone: self.context.zone(args.node_id("zone")?)?,
                max_count: u16::try_from(integer(args.value("max_count")?)?)
                    .ok()
                    .filter(|n| *n > 0)
                    .ok_or(VmError::Malformed("invalid inspection limit"))?,
            },
            t if t == symbol_tag("inspect_top") => VmIntent::InspectTop {
                player: self.context.player(args.node_id("player")?)?,
                zone: self.context.zone(args.node_id("zone")?)?,
            },
            t if t == symbol_tag("inspect_prefix") => self.inspect_prefix(args)?,
            t if t == symbol_tag("play_unit_tokens") || t == symbol_tag("queue_token_plays") => {
                let player = self.context.player(args.node_id("player")?)?;
                let token_card = self.token_definition(args.value("token_card")?)?;
                let count = u16::try_from(self.context.int(args.node_id("count")?)?)
                    .map_err(|_| VmError::Malformed("token count must fit u16"))?;
                let ready = args
                    .optional("ready")
                    .map(|_| args.bool("ready"))
                    .transpose()?
                    .unwrap_or_default();
                if t == symbol_tag("play_unit_tokens") {
                    VmIntent::PlayUnitTokens {
                        player,
                        token_card,
                        count,
                        destination: self.token_destination(args)?,
                        ready,
                    }
                } else if self.tag(args.node_id("destination")?)? == symbol_tag("zone_kind") {
                    let destination = Fields::node(self.program, args.node_id("destination")?)?;
                    VmIntent::QueueTokenPlaysInKind {
                        player,
                        token_card,
                        count,
                        ready,
                        zone_kind: self.symbol(destination, "zone", "zone")?,
                    }
                } else {
                    VmIntent::QueueTokenPlays {
                        player,
                        token_card,
                        count,
                        destination: self.context.zone(args.node_id("destination")?)?,
                        ready,
                    }
                }
            }
            t if t == symbol_tag("move") => VmIntent::Move {
                cards: self.context.set(args.node_id("cards")?)?,
                to: self.context.zone(args.node_id("to")?)?,
                position: optional_enum(args, "position", placement)?,
                reason: optional_enum(args, "reason", reason)?,
                preserve_orientation: args.bool("preserve_orientation")?,
            },
            t if t == symbol_tag("move_along_routes") => {
                let declared = args.list("routes")?;
                if declared.is_empty() {
                    return Err(VmError::Malformed("empty movement group"));
                }
                let mut routes = Vec::<VmMoveRoute>::with_capacity(declared.len());
                for route in declared {
                    let route = Fields::node(self.program, cell_node(&route.value)?)?;
                    let entity = self.context.entity(route.node_id("entity")?)?;
                    if routes.iter().any(|prior| prior.entity == entity) {
                        return Err(VmError::Malformed("duplicate movement route entity"));
                    }
                    routes.push(VmMoveRoute {
                        entity,
                        destination: self.context.zone(route.node_id("destination")?)?,
                    });
                }
                VmIntent::MoveAlongRoutes {
                    routes,
                    reason: reason(unsigned(args.value("reason")?)?)?,
                    preserve_orientation: args.bool("preserve_orientation")?,
                }
            }
            t if t == symbol_tag("move_prefix") => VmIntent::MovePrefix {
                player: self.context.player(args.node_id("player")?)?,
                from: self.context.zone(args.node_id("from")?)?,
                to: self.context.zone(args.node_id("to")?)?,
                count: self.context.int(args.node_id("count")?)?,
                orientation: orientation(unsigned(args.value("orientation")?)?)?,
            },
            t if t == symbol_tag("return_to_owner") => VmIntent::ReturnToOwner {
                cards: self.context.set(args.node_id("cards")?)?,
                zone_kind: self.symbol(args, "zone", "zone")?,
            },
            t if t == symbol_tag("move_to_owner") => VmIntent::MoveToOwner {
                cards: self.context.set(args.node_id("cards")?)?,
                zone_kind: self.symbol(args, "zone", "zone")?,
            },
            t if t == symbol_tag("destroy") => VmIntent::Destroy {
                cards: self.context.set(args.node_id("cards")?)?,
            },
            t if t == symbol_tag("destroy_by") => VmIntent::DestroyBy {
                player: self.context.player(args.node_id("player")?)?,
                cards: self.context.set(args.node_id("cards")?)?,
            },
            t if t == symbol_tag("register_turn_replacement") => {
                let rule = args.string("rule_ref")?;
                let slot = registered_rule_slot(self.pack, card, rule).map_err(|_| {
                    VmError::Malformed("replacement registration references an invalid rule")
                })?;
                VmIntent::RegisterTurnReplacement(TurnRegistration {
                    card,
                    slot,
                    subject: self.context.entity(args.node_id("subject")?)?,
                })
            }
            t if t == symbol_tag("queue_extra_turn") => VmIntent::QueueExtraTurn {
                player: self.context.player(args.node_id("player")?)?,
            },
            t if t == symbol_tag("award_points") => {
                let count = self.context.int(args.node_id("count")?)?;
                VmIntent::AwardPoints {
                    player: self.context.player(args.node_id("player")?)?,
                    count: u32::try_from(count)
                        .map_err(|_| VmError::Malformed("negative point award"))?,
                }
            }
            t if t == symbol_tag("add_resource") => VmIntent::AddResource {
                player: self.context.player(args.node_id("player")?)?,
                resource: self.symbol(args, "resource", "resource")?,
                count: self.context.int(args.node_id("count")?)?,
            },
            t if t == symbol_tag("change_keyword") => VmIntent::ChangeKeyword {
                target: self.context.entity(args.node_id("target")?)?,
                keyword: self.symbol(args, "keyword", "keyword")?,
                present: args.bool("present")?,
                duration: self.duration(args.node_id("duration")?)?,
            },
            t if t == symbol_tag("grant_keywords") => self.grant_keywords(args)?,
            t if t == symbol_tag("add_modifier") => {
                let target = self.context.entity(args.node_id("target")?)?;
                VmIntent::AddModifier {
                    target,
                    layer: self.symbol(args, "layer", "layer")?,
                    modifier: self.applied_modifier(args.node_id("modifier")?, target)?,
                    duration: self.duration(args.node_id("duration")?)?,
                }
            }
            t if t == symbol_tag("add_group_modifier") => VmIntent::AddGroupModifier {
                targets: self.context.set(args.node_id("targets")?)?,
                layer: self.symbol(args, "layer", "layer")?,
                modifier: self.modifier(args.node_id("modifier")?)?,
                duration: self.duration(args.node_id("duration")?)?,
            },
            t if t == symbol_tag("set_counter") => VmIntent::SetCounter {
                target: self.context.entity(args.node_id("target")?)?,
                counter: self.symbol(args, "counter", "counter")?,
                amount: self.context.int(args.node_id("amount")?)?,
            },
            t if t == symbol_tag("add_counters") => VmIntent::AddCounters {
                targets: self.distinct_targets(args)?,
                counter: self.symbol(args, "counter", "counter")?,
                amount: u16::try_from(self.context.int(args.node_id("amount")?)?)
                    .ok()
                    .filter(|amount| *amount > 0)
                    .ok_or(VmError::Malformed("counter amount must be a positive u16"))?,
            },
            t if t == symbol_tag("set_orientation") => VmIntent::SetOrientation {
                target: self.context.entity(args.node_id("target")?)?,
                orientation: orientation(unsigned(args.value("orientation")?)?)?,
            },
            t if t == symbol_tag("set_group_orientation") => VmIntent::SetGroupOrientation {
                targets: self.context.set(args.node_id("targets")?)?,
                orientation: orientation(unsigned(args.value("orientation")?)?)?,
            },
            t if t == symbol_tag("reveal") => VmIntent::Reveal {
                cards: self.context.set(args.node_id("cards")?)?,
                audience: self.audience(args.node_id("audience")?)?,
            },
            t if t == symbol_tag("reveal_zone_for_resolution") => {
                VmIntent::RevealZoneForResolution {
                    zone: self.context.zone(args.node_id("zone")?)?,
                    audience: self.audience(args.node_id("audience")?)?,
                }
            }
            t if t == symbol_tag("grant_controlled_zone_visibility_until_turn_end") => {
                VmIntent::GrantControlledZoneVisibilityUntilTurnEnd {
                    zone_kind: self.symbol(args, "zone", "zone")?,
                    controller: self.context.player(args.node_id("controller")?)?,
                    viewer: self.context.player(args.node_id("viewer")?)?,
                }
            }
            t if t == symbol_tag("shuffle") => VmIntent::Shuffle {
                zone: self.context.zone(args.node_id("zone")?)?,
            },
            t if t == symbol_tag("gain_life") => VmIntent::GainLife {
                player: self.context.player(args.node_id("player")?)?,
                amount: self.context.int(args.node_id("amount")?)?,
            },
            _ => return Err(VmError::Malformed("unknown intent kind")),
        })
    }

    fn optional_entity(
        &self,
        args: Fields<'_>,
        field: &'static str,
    ) -> Result<Option<EntityRef>, VmError> {
        args.optional_node(field)?
            .map(|node| self.context.entity(node).map_err(Into::into))
            .transpose()
    }

    fn grant_keywords(&self, args: Fields<'_>) -> Result<VmIntent, VmError> {
        let targets = self.distinct_targets(args)?;

        let mut names = BTreeSet::new();
        let grants = args
            .list("grants")?
            .iter()
            .map(|cell| {
                let node = cell_node(&cell.value)?;
                if self.tag(node)? != symbol_tag("grants") {
                    return Err(VmError::Malformed("expected a keyword grant"));
                }
                let grant = self.keyword_grant(Fields::node(self.program, node)?)?;
                if !names.insert(grant.keyword) {
                    return Err(VmError::Malformed("duplicate keyword in grant"));
                }
                Ok(grant)
            })
            .collect::<Result<Vec<_>, VmError>>()?;
        let active_zones = args
            .list("active_zones")?
            .iter()
            .map(|cell| symbol_id(self.pack, &cell.value, "zone"))
            .collect::<Result<Vec<_>, _>>()?;
        if grants.is_empty() || active_zones.is_empty() {
            return Err(VmError::Malformed(
                "keyword grants need keywords and active zones",
            ));
        }
        Ok(VmIntent::GrantKeywords {
            targets,
            grants,
            active_zones,
            card_type: self.symbol(args, "card_type", "card_type")?,
            duration: self.duration(args.node_id("duration")?)?,
        })
    }

    fn distinct_targets(&self, args: Fields<'_>) -> Result<Vec<EntityRef>, VmError> {
        let mut seen = BTreeSet::new();
        let mut targets = self.context.set(args.node_id("targets")?)?;
        targets.retain(|target| seen.insert(*target));
        Ok(targets)
    }

    fn keyword_grant(&self, args: Fields<'_>) -> Result<VmKeywordGrant, VmError> {
        self.keyword_grant_at(args, None)
    }

    fn keyword_grant_at(
        &self,
        args: Fields<'_>,
        candidate: Option<EntityRef>,
    ) -> Result<VmKeywordGrant, VmError> {
        Ok(VmKeywordGrant {
            keyword: self.symbol(args, "keyword", "keyword")?,
            argument: args
                .optional_node("argument")?
                .map(|node| self.context.int_at(node, candidate))
                .transpose()?,
        })
    }

    fn tag(&self, node: u32) -> Result<u32, VmError> {
        Ok(self.program.node(node)?.tag.to_native())
    }

    fn inspect_prefix(&self, args: Fields<'_>) -> Result<VmIntent, VmError> {
        let max_count = u16::try_from(integer(args.value("max_count")?)?)
            .ok()
            .filter(|count| (1..=5).contains(count))
            .ok_or(VmError::Malformed("invalid inspection prefix length"))?;
        let selection = match self.tag(args.node_id("selection")?)? {
            tag if tag == symbol_tag("reveal_then_automatic") && max_count == 1 => {
                PrefixSelection::RevealThenAutomatic
            }
            tag if tag == symbol_tag("look_then_optional_reveal_one") => {
                PrefixSelection::LookThenOptionalRevealOne
            }
            tag if tag == symbol_tag("look_then_choose_one") => PrefixSelection::LookThenChooseOne,
            tag if tag == symbol_tag("look_then_take_one") => PrefixSelection::LookThenTakeOne,
            tag if tag == symbol_tag("look_then_optional_draw_one") => {
                PrefixSelection::LookThenOptionalDrawOne
            }
            _ => return Err(VmError::Malformed("invalid inspection selection policy")),
        };
        let remainder_node = args.node_id("remainder")?;
        let remainder = match self.tag(remainder_node)? {
            tag if tag == symbol_tag("randomized_bottom") => PrefixRemainder::RandomizedBottom,
            tag if tag == symbol_tag("to_zone") => {
                let placement = Fields::node(self.program, remainder_node)?;
                PrefixRemainder::ToZone(self.context.zone(placement.node_id("zone")?)?)
            }
            _ => return Err(VmError::Malformed("invalid inspection remainder policy")),
        };
        let filter = Fields::node(self.program, args.node_id("filter")?)?;
        let mut card_types = Vec::new();
        for cell in filter.list("card_types")? {
            let kind = symbol_id(self.pack, &cell.value, "card_type")?;
            if card_types.contains(&kind) {
                return Err(VmError::Malformed("duplicate printed card type"));
            }
            card_types.push(kind);
        }
        let mut stat_bounds: Vec<PrintedStatBounds> = Vec::new();
        for cell in filter.list("stat_bounds")? {
            let fields = Fields::node(self.program, cell_node(&cell.value)?)?;
            let [min, max, missing] =
                ["min", "max", "missing"].map(|name| match fields.optional(name) {
                    None | Some(ArchivedCellValue::Null) => Ok(None),
                    Some(value) => i32::try_from(integer(value)?)
                        .map(Some)
                        .map_err(|_| VmError::Malformed("printed stat bound outside i32")),
                });
            let (min, max, missing) = (min?, max?, missing?);
            let stat = self.symbol(fields, "stat", "stat")?;
            if (min.is_none() && max.is_none())
                || min.zip(max).is_some_and(|(min, max)| min > max)
                || stat_bounds.iter().any(|prior| prior.stat == stat)
            {
                return Err(VmError::Malformed(
                    "invalid or duplicate printed stat bounds",
                ));
            }
            stat_bounds.push(PrintedStatBounds {
                stat,
                min,
                max,
                missing,
            });
        }
        let exclude_tokens = filter.bool("exclude_tokens")?;
        if selection.mandatory_private_pick() {
            if !card_types.is_empty() || exclude_tokens || !stat_bounds.is_empty() {
                return Err(VmError::Malformed(
                    "a mandatory private pick must consider the whole prefix",
                ));
            }
        } else if card_types.is_empty() {
            return Err(VmError::Malformed("empty printed card type filter"));
        }
        Ok(VmIntent::InspectPrefix {
            player: self.context.player(args.node_id("player")?)?,
            zone: self.context.zone(args.node_id("zone")?)?,
            max_count,
            selection,
            filter: PrintedCardFilter {
                card_types,
                exclude_tokens,
                stat_bounds,
            },
            selected_to: self.context.zone(args.node_id("selected_to")?)?,
            remainder,
        })
    }

    fn token_definition(&self, cell: &ArchivedCellValue) -> Result<CardDefId, VmError> {
        let id = symbol_id(self.pack, cell, "card")?;
        let ArchivedCellValue::Symbol(index) = cell else {
            return Err(VmError::Malformed("expected a token card symbol"));
        };
        let name = self
            .pack
            .schema
            .symbols
            .get(index.to_native() as usize)
            .map(|symbol| symbol.name.to_native())
            .ok_or(VmError::Malformed("token card symbol is outside the pack"))?;
        let matches_card = self
            .pack
            .cards
            .get(id as usize)
            .is_some_and(|definition| definition.card_id.to_native() == name);
        if !matches_card || self.pack.strings.get(name as usize).is_none() {
            return Err(VmError::Malformed(
                "token card symbol does not match its card definition",
            ));
        }
        Ok(CardDefId(id))
    }

    fn token_destination(&self, args: Fields<'_>) -> Result<VmTokenDestination, VmError> {
        let Some(cell) = args.optional("destination") else {
            return Ok(VmTokenDestination::ChooseLegal);
        };
        let node = cell_node(cell)?;
        match self.tag(node)? {
            t if t == symbol_tag("choose_legal") => Ok(VmTokenDestination::ChooseLegal),
            t if t == symbol_tag("locked_zone_or_choose_legal") => {
                Ok(VmTokenDestination::LockedZoneOrChooseLegal)
            }
            t if t == symbol_tag("fixed") => {
                let target = Fields::node(self.program, node)?;
                Ok(VmTokenDestination::Fixed(
                    self.context.zone(target.node_id("zone")?)?,
                ))
            }
            _ => Err(VmError::Malformed("unknown token deployment policy")),
        }
    }

    fn symbol(
        &self,
        args: Fields<'_>,
        key: &'static str,
        kind: &'static str,
    ) -> Result<u32, VmError> {
        symbol_id(self.pack, args.value(key)?, kind)
    }

    fn declaration(&self, node: u32) -> Result<DeclarationRef, VmError> {
        self.program.node(node)?;
        Ok(DeclarationRef {
            slot: self.slot,
            node,
        })
    }

    fn duration(&self, node: u32) -> Result<Duration, VmError> {
        let args = Fields::node(self.program, node)?;
        Ok(match self.tag(node)? {
            t if t == symbol_tag("static") => Duration::Static,
            t if t == symbol_tag("until_end_of_turn") => Duration::UntilEndOfTurn,
            t if t == symbol_tag("until_event") => {
                Duration::UntilEvent(self.declaration(args.node_id("event")?)?)
            }
            t if t == symbol_tag("one_shot_immediate") => Duration::OneShotImmediate,
            _ => return Err(VmError::Malformed("unknown grant duration")),
        })
    }

    fn audience(&self, node: u32) -> Result<Audience, VmError> {
        let args = Fields::node(self.program, node)?;
        Ok(match self.tag(node)? {
            t if t == symbol_tag("all") => Audience::All,
            t if t == symbol_tag("players") => Audience::Players(
                args.list("players")?
                    .iter()
                    .map(|cell| Ok(self.context.player(super::cell_node(&cell.value)?)?))
                    .collect::<Result<_, VmError>>()?,
            ),
            _ => return Err(VmError::Malformed("unknown reveal audience")),
        })
    }

    fn play_modifier(&self, node: u32) -> Result<VmPlayModifier, VmError> {
        let fields = Fields::node(self.program, node)?;
        let number = |name| {
            let value = fields.value(name)?;
            match value {
                ArchivedCellValue::Int(_) => u32::try_from(integer(value)?),
                _ => u32::try_from(unsigned(value)?),
            }
            .map_err(|_| VmError::Malformed("invalid play modifier amount"))
        };
        Ok(match self.tag(node)? {
            t if t == symbol_tag("entry_orientation") => VmPlayModifier::EntryOrientation {
                orientation: orientation(unsigned(fields.value("orientation")?)?)?,
            },
            t if t == symbol_tag("grant_keyword") => VmPlayModifier::GrantKeyword {
                keyword: self.symbol(fields, "keyword", "keyword")?,
            },
            t if t == symbol_tag("bonus_damage") => VmPlayModifier::BonusDamage {
                amount: number("amount")?,
            },
            t if t == symbol_tag("waive_resource") => VmPlayModifier::WaiveResource {
                resource: self.symbol(fields, "resource", "resource")?,
                maximum: number("maximum")?,
            },
            t if t == symbol_tag("counter_bonus") => VmPlayModifier::CounterBonus {
                counter: self.symbol(fields, "counter", "counter")?,
                stat: self.symbol(fields, "stat", "stat")?,
                amount: number("amount")?,
            },
            t if t == symbol_tag("extra_destination") => VmPlayModifier::ExtraDestination {
                zone_kind: self.symbol(fields, "zone_kind", "zone")?,
            },
            t if t == symbol_tag("waive_placement_cost") => VmPlayModifier::WaivePlacementCost {
                zone_kind: self.symbol(fields, "zone_kind", "zone")?,
            },
            _ => return Err(VmError::Malformed("unknown play modifier")),
        })
    }

    fn modifier(&self, node: u32) -> Result<VmModifier, VmError> {
        self.modifier_at(node, None)
    }

    fn applied_modifier(&self, node: u32, target: EntityRef) -> Result<VmModifier, VmError> {
        let modifier = self.modifier(node)?;
        let VmModifier::Restriction(restriction) = modifier else {
            return Ok(modifier);
        };
        if self.tag(restriction.node)? != symbol_tag("target") {
            return Ok(modifier);
        }
        let fields = Fields::node(self.program, restriction.node)?;
        let Some(by) = fields.optional_node("by")? else {
            return Ok(modifier);
        };
        if fields.optional_node("source")?.is_some() || self.tag(by)? != symbol_tag("opponent") {
            return Ok(modifier);
        }
        let player = Fields::node(self.program, by)?.node_id("player")?;
        if self.tag(player)? != symbol_tag("controller") {
            return Ok(modifier);
        }
        let entity = Fields::node(self.program, player)?.node_id("entity")?;
        if self.context.entity(entity)? == target {
            return Ok(VmModifier::RestrictOpponentTargeting);
        }
        Ok(modifier)
    }

    pub(super) fn modifier_at(
        &self,
        node: u32,
        candidate: Option<EntityRef>,
    ) -> Result<VmModifier, VmError> {
        let args = Fields::node(self.program, node)?;
        Ok(match self.tag(node)? {
            t if t == symbol_tag("stat") => {
                let stat = self.symbol(args, "stat", "stat")?;
                let amount = self.context.int_at(args.node_id("amount")?, candidate)?;
                match self.tag(args.node_id("operation")?)? {
                    t if t == symbol_tag("set") => VmModifier::SetStat { stat, amount },
                    t if t == symbol_tag("add") => VmModifier::AddStat { stat, amount },
                    t if t == symbol_tag("multiply") => VmModifier::MultiplyStat { stat, amount },
                    _ => return Err(VmError::Malformed("unknown stat modifier")),
                }
            }
            t if t == symbol_tag("swap_stats") => VmModifier::SwapStats {
                left: self.symbol(args, "left", "stat")?,
                right: self.symbol(args, "right", "stat")?,
            },
            t if t == symbol_tag("add_keyword") => {
                let VmKeywordGrant { keyword, argument } =
                    self.keyword_grant_at(args, candidate)?;
                VmModifier::AddKeyword { keyword, argument }
            }
            t if t == symbol_tag("remove_keyword") => {
                VmModifier::RemoveKeyword(self.symbol(args, "keyword", "keyword")?)
            }
            t if t == symbol_tag("remove_all_abilities") => VmModifier::RemoveAllAbilities,
            t if t == symbol_tag("add_trait") => {
                VmModifier::AddTrait(self.symbol(args, "trait_id", "trait")?)
            }
            t if t == symbol_tag("remove_trait") => {
                VmModifier::RemoveTrait(self.symbol(args, "trait_id", "trait")?)
            }
            t if t == symbol_tag("add_type") => {
                VmModifier::AddType(self.symbol(args, "card_type", "card_type")?)
            }
            t if t == symbol_tag("remove_type") => {
                VmModifier::RemoveType(self.symbol(args, "card_type", "card_type")?)
            }
            t if t == symbol_tag("set_types") => VmModifier::SetTypes(
                args.list("card_types")?
                    .iter()
                    .map(|cell| symbol_id(self.pack, &cell.value, "card_type"))
                    .collect::<Result<_, _>>()?,
            ),
            t if t == symbol_tag("set_controller") => VmModifier::SetController(
                self.context.player_at(args.node_id("player")?, candidate)?,
            ),
            t if t == symbol_tag("restrict") => {
                VmModifier::Restriction(self.declaration(args.node_id("restriction")?)?)
            }
            t if t == symbol_tag("grant_activation") => VmModifier::GrantActivation {
                slot: self.slot,
                ability: args.string("ability_id")?,
            },
            t if t == symbol_tag("grant_play") => {
                VmModifier::GrantPlay(self.declaration(args.node_id("grant")?)?)
            }
            t if t == symbol_tag("play_cost_increase") => VmModifier::PlayCostIncrease {
                resource: self.symbol(args, "resource", "resource")?,
                amount: self
                    .context
                    .int_at(args.node_id("amount")?, candidate)?
                    .max(0) as u32,
            },
            t if t == symbol_tag("play_cost_discount") => {
                let adjustment = Fields::node(self.program, args.node_id("adjustment")?)?;
                let resource = self.symbol(adjustment, "resource", "resource")?;
                let amount = self
                    .context
                    .int_at(adjustment.node_id("amount")?, candidate)?
                    .max(0) as u32;
                let floor = optional_enum(adjustment, "floor", |floor| {
                    u32::try_from(floor)
                        .map_err(|_| VmError::Malformed("play discount floor is out of range"))
                })?
                .unwrap_or(0);
                VmModifier::PlayCostDiscount {
                    resource,
                    discount: EvaluatedDiscount { amount, floor },
                    destination: args
                        .optional_node("destination")?
                        .map(|zone| self.context.zone_at(zone, candidate))
                        .transpose()?,
                    active_turn_only: args.bool("active_turn_only")?,
                    first_matching_play_each_turn: args.bool("first_matching_play_each_turn")?,
                }
            }
            _ => return Err(VmError::Malformed("unknown modifier kind")),
        })
    }
}

fn optional_enum<T>(
    fields: Fields<'_>,
    key: &'static str,
    parse: impl FnOnce(u64) -> Result<T, VmError>,
) -> Result<Option<T>, VmError> {
    fields
        .optional(key)
        .filter(|cell| !matches!(cell, ArchivedCellValue::Null))
        .map(|cell| parse(unsigned(cell)?))
        .transpose()
}

fn placement(tag: u64) -> Result<Placement, VmError> {
    match tag {
        t if t == u64::from(symbol_tag("top")) => Ok(Placement::Top),
        t if t == u64::from(symbol_tag("bottom")) => Ok(Placement::Bottom),
        _ => Err(VmError::Malformed("unknown placement")),
    }
}

fn reason(tag: u64) -> Result<MoveReason, VmError> {
    match tag {
        t if t == u64::from(symbol_tag("effect")) => Ok(MoveReason::Effect),
        t if t == u64::from(symbol_tag("discard")) => Ok(MoveReason::Discard),
        t if t == u64::from(symbol_tag("return")) => Ok(MoveReason::Return),
        t if t == u64::from(symbol_tag("recall")) => Ok(MoveReason::Recall),
        t if t == u64::from(symbol_tag("relocate")) => Ok(MoveReason::Relocate),
        _ => Err(VmError::Malformed("unknown move reason")),
    }
}

pub(crate) fn orientation(tag: u64) -> Result<Orientation, VmError> {
    match tag {
        t if t == u64::from(symbol_tag("ready")) => Ok(Orientation::Ready),
        t if t == u64::from(symbol_tag("exhausted")) => Ok(Orientation::Exhausted),
        t if t == u64::from(symbol_tag("face_up")) => Ok(Orientation::FaceUp),
        t if t == u64::from(symbol_tag("face_down")) => Ok(Orientation::FaceDown),
        t if t == u64::from(symbol_tag("attack")) => Ok(Orientation::Attack),
        t if t == u64::from(symbol_tag("defense")) => Ok(Orientation::Defense),
        _ => Err(VmError::Malformed("unknown orientation")),
    }
}

#[cfg(test)]
mod counter_tests;

#[cfg(test)]
mod attachment_tests;

#[cfg(test)]
mod tests {
    use tcg_core::{EntityId, Incarnation};
    use tcg_pack::game_pack::{CellValue, SchemaSymbol, SlotKind, read_pack};

    use crate::vm::{
        HostStep, Origin, OutcomeStatus, Progress, TargetBindings, Vm, VmHost, VmOutcome,
        tests::{Body, packed},
    };

    use super::*;

    #[derive(Default)]
    struct QueueHost(Vec<VmIntent>);

    impl ExprHost for QueueHost {
        fn entities(&self) -> Vec<EntityRef> {
            Vec::new()
        }

        fn zone(&self, kind: u32, owner: Option<SeatId>) -> Option<ZoneId> {
            (kind == 8 && owner == Some(SeatId::default())).then_some(ZoneId(12))
        }
    }

    impl VmHost for QueueHost {
        fn emit(
            &mut self,
            _origin: Origin,
            intent: VmIntent,
        ) -> Result<HostStep<VmOutcome>, VmError> {
            self.0.push(intent);
            Ok(HostStep::Complete(VmOutcome {
                status: OutcomeStatus::Applied,
                actual_count: 0,
                excess: 0,
                destination: None,
                lki: None,
            }))
        }
    }

    #[test]
    fn keyword_grant_reaches_the_host_once_with_ordered_distinct_recipients() {
        // The archived operand uses namespace indices, which differ from
        // the host IDs supplied by the corresponding schema symbols.
        for (second_keyword, valid) in [(1, true), (0, false), (2, false)] {
            let mut body = Body::default();
            let targets = body.node("target", &[("bind", CellValue::String(1))]);
            let amount = body.constant(2);
            let assault = body.node(
                "grants",
                &[("keyword", CellValue::Symbol(0)), ("argument", amount)],
            );
            let ganking = body.node("grants", &[("keyword", CellValue::Symbol(second_keyword))]);
            let grants = body.list([assault, ganking]);
            let zones = body.list([CellValue::Symbol(2), CellValue::Symbol(3)]);
            let duration = body.node("until_end_of_turn", &[]);
            let intent = body.node(
                "grant_keywords",
                &[
                    ("targets", targets),
                    ("grants", grants),
                    ("active_zones", zones),
                    ("card_type", CellValue::Symbol(4)),
                    ("duration", duration),
                ],
            );
            let emit = body.instruction(
                crate::Opcode::EmitIntent,
                &[("intent", intent), ("bind", CellValue::Null)],
            );
            let root = body.root([emit]);
            let bytes = packed(
                vec![(body, root, SlotKind::Effect, None)],
                &[
                    "fixture",
                    "target",
                    "keyword",
                    "zone",
                    "card_type",
                    "powerful",
                    "mobile",
                    "reserve",
                    "field",
                    "piece",
                ],
                [(2, 5, 7), (2, 6, 9), (3, 7, 4), (3, 8, 2), (4, 9, 5)]
                    .map(|(kind, name, id)| SchemaSymbol {
                        kind,
                        name,
                        id,
                        arg_kinds: Vec::new(),
                    })
                    .to_vec(),
            );
            let view = read_pack(&bytes).unwrap();
            let mut host = QueueHost::default();
            let [first, second] = [2, 1].map(|id| EntityRef {
                entity: EntityId(id),
                incarnation: Incarnation(0),
            });
            let origin = Origin {
                actor: SeatId::default(),
                source: first,
                chain_item: None,
            };
            let mut vm = Vm::new(
                view.body,
                CardDefId(0),
                0,
                origin,
                TargetBindings::from([(1, vec![first, second, first])]),
                Vec::new(),
            )
            .unwrap();

            let result = vm.advance(&mut host, 16);
            if valid {
                assert_eq!(result.unwrap(), Progress::Complete(None));
                assert_eq!(
                    host.0,
                    [VmIntent::GrantKeywords {
                        targets: vec![first, second],
                        grants: vec![
                            VmKeywordGrant {
                                keyword: 7,
                                argument: Some(2)
                            },
                            VmKeywordGrant {
                                keyword: 9,
                                argument: None
                            }
                        ],
                        active_zones: vec![4, 2],
                        card_type: 5,
                        duration: Duration::UntilEndOfTurn,
                    }]
                );
            } else {
                assert!(matches!(result, Err(VmError::Malformed(_))));
                assert!(host.0.is_empty());
            }
        }
    }

    #[test]
    fn fixed_unit_token_deployment_uses_the_same_queue_in_both_orientations() {
        for ready in [
            CellValue::Bool(false),
            CellValue::Bool(true),
            CellValue::Int(0),
        ] {
            let mut body = Body::default();
            let actor = body.node("actor", &[]);
            let count = body.constant(2);
            let zone = body.node("owned", &[("zone", CellValue::Symbol(1)), ("owner", actor)]);
            let destination = body.node("fixed", &[("zone", zone)]);
            let intent = body.node(
                "play_unit_tokens",
                &[
                    ("player", actor),
                    ("token_card", CellValue::Symbol(0)),
                    ("count", count),
                    ("destination", destination),
                    ("ready", ready),
                ],
            );
            let emit = body.instruction(
                crate::Opcode::EmitIntent,
                &[("intent", intent), ("bind", CellValue::Null)],
            );
            let root = body.root([emit]);
            let bytes = packed(
                vec![(body, root, SlotKind::Effect, None)],
                &["fixture-token", "card", "zone", "home"],
                [(1, 0, 0), (2, 3, 8)]
                    .map(|(kind, name, id)| SchemaSymbol {
                        kind,
                        name,
                        id,
                        arg_kinds: Vec::new(),
                    })
                    .to_vec(),
            );
            let view = read_pack(&bytes).unwrap();
            let mut host = QueueHost::default();
            let origin = Origin {
                actor: SeatId::default(),
                source: EntityRef {
                    entity: EntityId(0),
                    incarnation: Incarnation(3),
                },
                chain_item: None,
            };
            let mut vm = Vm::new(
                view.body,
                CardDefId(0),
                0,
                origin,
                TargetBindings::new(),
                Vec::new(),
            )
            .unwrap();
            let result = vm.advance(&mut host, 16);
            if let CellValue::Bool(value) = ready {
                assert_eq!(result.unwrap(), Progress::Complete(None));
                assert_eq!(
                    host.0,
                    [VmIntent::PlayUnitTokens {
                        player: origin.actor,
                        token_card: CardDefId(0),
                        count: 2,
                        destination: VmTokenDestination::Fixed(ZoneId(12)),
                        ready: value,
                    }]
                );
            } else {
                assert!(matches!(result, Err(VmError::Malformed(_))));
                assert!(host.0.is_empty());
            }
        }
    }

    #[test]
    fn unit_token_requests_require_an_exact_card_definition_identity() {
        for (id, name, count, valid) in [
            (0, 0, 4, true),
            (0, 2, 4, false),
            (1, 0, 4, false),
            (0, 0, -1, false),
        ] {
            let mut body = Body::default();
            let actor = body.node("actor", &[]);
            let count = body.constant(count);
            let intent = body.node(
                "play_unit_tokens",
                &[
                    ("player", actor),
                    ("token_card", CellValue::Symbol(0)),
                    ("count", count),
                ],
            );
            let emit = body.instruction(
                crate::Opcode::EmitIntent,
                &[("intent", intent), ("bind", CellValue::Null)],
            );
            let root = body.root([emit]);
            let bytes = packed(
                vec![(body, root, SlotKind::Effect, None)],
                &["unit-token", "card", "different-card"],
                vec![SchemaSymbol {
                    kind: 1,
                    name,
                    id,
                    arg_kinds: Vec::new(),
                }],
            );
            let view = read_pack(&bytes).unwrap();
            let mut host = QueueHost::default();
            let origin = Origin {
                actor: SeatId::default(),
                source: EntityRef {
                    entity: EntityId(0),
                    incarnation: Incarnation(0),
                },
                chain_item: None,
            };
            let mut vm = Vm::new(
                view.body,
                CardDefId(0),
                0,
                origin,
                TargetBindings::new(),
                Vec::new(),
            )
            .unwrap();

            let result = vm.advance(&mut host, 16);
            if valid {
                assert_eq!(result.unwrap(), Progress::Complete(None));
                assert_eq!(
                    host.0,
                    [VmIntent::PlayUnitTokens {
                        player: origin.actor,
                        token_card: CardDefId(0),
                        count: 4,
                        destination: VmTokenDestination::ChooseLegal,
                        ready: false,
                    }]
                );
            } else {
                assert!(matches!(result, Err(VmError::Malformed(_))));
                assert!(host.0.is_empty());
            }
        }
    }
}
