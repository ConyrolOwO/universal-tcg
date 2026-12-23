//! Basic rune actions and ordinary Riftbound Energy and Power payments.

use std::{fmt, ops::Deref, sync::Arc};

mod auto;

use tcg_core::{
    CardDefId, EntityRef, SeatId, WorldState, ZoneId,
    observation::ActionSpec,
    play::{
        CostBundle, Delivery, Payment, PaymentContext, PaymentReceipt, PlayError, PlayGrant,
        PlayPolicy, PlayRequest, ResourceId, ResourcePools, TriggerPaymentRequest,
        pay_trigger_payment, play,
    },
};
use tcg_ir::card_payload::{CardPayload, PayloadValue};
use tcg_pack::{ArchivedCardDef, ArchivedGamePack, PackView};

use crate::{
    has_type, pack_symbol,
    priority::{Priority, ResourcePasses, Timing},
    setup::{READY, SeatZone, Zones},
    turn::EXHAUSTED,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(usize)]
pub enum RuneDomain {
    Body,
    Calm,
    Chaos,
    Fury,
    Mind,
    Order,
}

impl RuneDomain {
    pub const ALL: [Self; 6] = [
        Self::Body,
        Self::Calm,
        Self::Chaos,
        Self::Fury,
        Self::Mind,
        Self::Order,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Body => "body",
            Self::Calm => "calm",
            Self::Chaos => "chaos",
            Self::Fury => "fury",
            Self::Mind => "mind",
            Self::Order => "order",
        }
    }

    fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|domain| domain.name() == name)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u16)]
pub enum RuneActionKind {
    Exhaust = 0x100,
    Recycle = 0x101,
}

impl RuneActionKind {
    pub const fn from_code(code: u16) -> Option<Self> {
        match code {
            0x100 => Some(Self::Exhaust),
            0x101 => Some(Self::Recycle),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RuneAction {
    pub source: EntityRef,
    pub kind: RuneActionKind,
}

impl RuneAction {
    pub(crate) fn as_payment(self) -> Payment {
        Payment::Produce {
            ability: self.kind as u16,
            source: self.source,
        }
    }

    fn as_action(self) -> ActionSpec {
        ActionSpec {
            kind: self.kind as u16,
            subject: Some(self.source),
            ..ActionSpec::default()
        }
    }
}

/// Stack-allocated list of up to 6 `RuneDomain` values (zero heap allocation).
#[derive(Clone, Copy, Debug, Eq)]
pub struct DomainList {
    items: [RuneDomain; 6],
    len: u8,
}

impl DomainList {
    pub const EMPTY: Self = Self {
        items: [RuneDomain::Body; 6],
        len: 0,
    };

    pub const ALL: Self = Self {
        items: RuneDomain::ALL,
        len: 6,
    };

    #[inline]
    pub const fn single(domain: RuneDomain) -> Self {
        let mut items = [RuneDomain::Body; 6];
        items[0] = domain;
        Self { items, len: 1 }
    }

    #[inline]
    pub fn from_slice(slice: &[RuneDomain]) -> Self {
        assert!(slice.len() <= 6, "at most 6 RuneDomain entries supported");
        let mut items = [RuneDomain::Body; 6];
        items[..slice.len()].copy_from_slice(slice);
        Self {
            items,
            len: slice.len() as u8,
        }
    }

    #[inline]
    pub fn push(&mut self, domain: RuneDomain) {
        let idx = usize::from(self.len);
        assert!(idx < 6, "DomainList capacity exceeded");
        self.items[idx] = domain;
        self.len += 1;
    }

    #[inline]
    pub fn as_slice(&self) -> &[RuneDomain] {
        &self.items[..usize::from(self.len)]
    }
}

impl Default for DomainList {
    #[inline]
    fn default() -> Self {
        Self::EMPTY
    }
}

impl PartialEq for DomainList {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl PartialEq<[RuneDomain]> for DomainList {
    #[inline]
    fn eq(&self, other: &[RuneDomain]) -> bool {
        self.as_slice() == other
    }
}

impl<const N: usize> PartialEq<[RuneDomain; N]> for DomainList {
    #[inline]
    fn eq(&self, other: &[RuneDomain; N]) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl PartialEq<Vec<RuneDomain>> for DomainList {
    #[inline]
    fn eq(&self, other: &Vec<RuneDomain>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Deref for DomainList {
    type Target = [RuneDomain];

    #[inline]
    fn deref(&self) -> &[RuneDomain] {
        self.as_slice()
    }
}

pub struct DomainListIter {
    items: [RuneDomain; 6],
    index: u8,
    len: u8,
}

impl Iterator for DomainListIter {
    type Item = RuneDomain;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.index < self.len {
            let item = self.items[usize::from(self.index)];
            self.index += 1;
            Some(item)
        } else {
            None
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = usize::from(self.len - self.index);
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for DomainListIter {}

impl IntoIterator for DomainList {
    type Item = RuneDomain;
    type IntoIter = DomainListIter;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        DomainListIter {
            items: self.items,
            index: 0,
            len: self.len,
        }
    }
}

impl<'a> IntoIterator for &'a DomainList {
    type Item = &'a RuneDomain;
    type IntoIter = std::slice::Iter<'a, RuneDomain>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl FromIterator<RuneDomain> for DomainList {
    fn from_iter<T: IntoIterator<Item = RuneDomain>>(iter: T) -> Self {
        let mut list = Self::EMPTY;
        for domain in iter {
            list.push(domain);
        }
        list
    }
}

impl From<&[RuneDomain]> for DomainList {
    #[inline]
    fn from(slice: &[RuneDomain]) -> Self {
        Self::from_slice(slice)
    }
}

impl<const N: usize> From<[RuneDomain; N]> for DomainList {
    #[inline]
    fn from(array: [RuneDomain; N]) -> Self {
        Self::from_slice(&array)
    }
}

impl From<Vec<RuneDomain>> for DomainList {
    #[inline]
    fn from(vec: Vec<RuneDomain>) -> Self {
        Self::from_slice(&vec)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PowerRequirement {
    None,
    /// An additional fixed-domain requirement paid alongside a different box.
    Additional {
        base: Box<PowerRequirement>,
        domain: RuneDomain,
        amount: u32,
    },
    /// A printed box can be paid using any combination of these domains.
    OneOf {
        amount: u32,
        domains: DomainList,
    },
    Adjusted {
        printed: u32,
        domains: DomainList,
        rainbow: u32,
        deflect_credit: u32,
    },
}

impl PowerRequirement {
    #[inline]
    pub(crate) fn printed(&self) -> (u32, &[RuneDomain]) {
        match self {
            Self::Additional { base, .. } => base.printed(),
            Self::None => (0, &[]),
            Self::OneOf { amount, domains } => (*amount, domains.as_slice()),
            Self::Adjusted {
                printed, domains, ..
            } => (*printed, domains.as_slice()),
        }
    }

    #[inline]
    pub(crate) fn rainbow(&self) -> u32 {
        match self {
            Self::Additional { base, .. } => base.rainbow(),
            Self::Adjusted { rainbow, .. } => *rainbow,
            _ => 0,
        }
    }

    #[inline]
    pub(crate) fn deflect_credit(&self) -> u32 {
        match self {
            Self::Additional { base, .. } => base.deflect_credit(),
            Self::Adjusted { deflect_credit, .. } => *deflect_credit,
            _ => 0,
        }
    }

    #[inline]
    pub(crate) fn total(&self) -> u32 {
        if let Self::Additional { base, amount, .. } = self {
            return base.total().saturating_add(*amount);
        }
        self.printed().0.saturating_add(self.rainbow())
    }

    #[inline]
    pub(crate) fn with_printed(&self, printed: u32, domains: DomainList) -> Self {
        match self {
            Self::Additional {
                base,
                domain,
                amount,
            } => Self::Additional {
                base: Box::new(base.with_printed(printed, domains)),
                domain: *domain,
                amount: *amount,
            },
            Self::Adjusted {
                rainbow,
                deflect_credit,
                ..
            } => Self::Adjusted {
                printed,
                domains,
                rainbow: *rainbow,
                deflect_credit: *deflect_credit,
            },
            _ if printed == 0 => Self::None,
            _ => Self::OneOf {
                amount: printed,
                domains,
            },
        }
    }

    pub(crate) fn reduce(&mut self, amount: u32) -> u32 {
        if let Self::Additional {
            base,
            amount: extra,
            ..
        } = self
        {
            let used = base.reduce(amount);
            let additional = (*extra).min(amount - used);
            *extra -= additional;
            return used + additional;
        }
        if amount == 0 {
            return 0;
        }
        let (printed, domains) = self.printed();
        let domains = DomainList::from_slice(domains);
        let paid = printed.min(amount);
        let rainbow_paid = self.rainbow().min(amount - paid);
        let rainbow = self.rainbow() - rainbow_paid;
        let mut next = self.with_printed(printed - paid, domains);
        if let Self::Adjusted {
            rainbow: remaining, ..
        } = &mut next
        {
            *remaining = rainbow;
        }
        *self = next;
        paid + rainbow_paid
    }

    pub(crate) fn adjust_rainbow(&mut self, increase: u32, discount: u32) {
        if let Self::Additional { base, amount, .. } = self {
            let remaining = discount.saturating_sub(base.total().saturating_add(increase));
            let extra = remaining.min(*amount);
            *amount -= extra;
            base.adjust_rainbow(increase, discount - extra);
            return;
        }
        let (printed, domains) = self.printed();
        let domains = DomainList::from_slice(domains);
        *self = Self::Adjusted {
            printed,
            domains,
            rainbow: self.rainbow().saturating_add(increase),
            deflect_credit: self.deflect_credit(),
        };
        let used = self.reduce(discount);
        if let Self::Adjusted { deflect_credit, .. } = self {
            *deflect_credit = deflect_credit.saturating_add(discount - used);
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BoxCost {
    pub energy: u32,
    pub power: PowerRequirement,
}

#[derive(Debug, Eq, PartialEq)]
pub enum ResourceError {
    MissingSymbol(String),
    InvalidCard(CardDefId),
}

impl fmt::Display for ResourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingSymbol(symbol) => write!(f, "missing Riftbound resource symbol {symbol}"),
            Self::InvalidCard(card) => {
                write!(f, "invalid Riftbound resource payload for card {}", card.0)
            }
        }
    }
}

impl std::error::Error for ResourceError {}

/// Stable replay codes for automatic quotes. Explicit rune actions are unaffected.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(u8)]
pub enum PaymentVersion {
    #[default]
    Legacy = 0,
    /// Minimize lost readiness for the legacy power plan, without changing its order.
    Overlap = 1,
    /// Preserve useful colours and take the energy of every recycled ready rune.
    Auto = 2,
}

#[derive(Clone)]
pub struct RuneRules {
    zones: [RuneZones; 2],
    energy: ResourceId,
    wild: ResourceId,
    power: [ResourceId; RuneDomain::ALL.len()],
    rune_kind: u8,
    resource_timing: u16,
    domains: Arc<[Option<RuneDomain>]>,
    payment_version: PaymentVersion,
    hints: Option<Arc<auto::Hints>>,
}

#[derive(Clone, Copy)]
struct RuneZones {
    board: ZoneId,
    deck: ZoneId,
}

/// Precomputed snapshot of an actor's live runes and held ordinary resource pools.
/// Valid across an immutable `(world, pools, actor)` query batch.
#[derive(Clone, Copy)]
pub(crate) struct RuneSummary {
    valid: bool,
    power_pools_valid: bool,
    held_energy: u32,
    ready_runes: u32,
    stored_power: [u32; 6],
    stored_wild: u32,
    domain_runes: [u32; 6],
    total_runes: u32,
}

impl RuneSummary {
    pub(crate) fn read(
        runes: &RuneRules,
        world: &WorldState,
        pools: &ResourcePools,
        actor: SeatId,
    ) -> Self {
        if actor.index() >= world.seat_count() {
            return Self {
                valid: false,
                power_pools_valid: false,
                held_energy: 0,
                ready_runes: 0,
                stored_power: [0; 6],
                stored_wild: 0,
                domain_runes: [0; 6],
                total_runes: 0,
            };
        }
        let Some(held_energy) = pools.amount(actor, runes.energy) else {
            return Self {
                valid: false,
                power_pools_valid: false,
                held_energy: 0,
                ready_runes: 0,
                stored_power: [0; 6],
                stored_wild: 0,
                domain_runes: [0; 6],
                total_runes: 0,
            };
        };
        let mut stored_power = [0u32; 6];
        let mut power_pools_valid = true;
        for domain in RuneDomain::ALL {
            match pools.amount(actor, runes.power(domain)) {
                Some(amount) => stored_power[domain as usize] = amount,
                None => power_pools_valid = false,
            }
        }
        let stored_wild = match pools.amount(actor, runes.wild) {
            Some(amount) => amount,
            None => {
                power_pools_valid = false;
                0
            }
        };
        let mut ready_runes = 0u32;
        let mut domain_runes = [0u32; 6];
        let mut total_runes = 0u32;
        if let Some(members) = runes
            .zones
            .get(usize::from(actor.index()))
            .and_then(|zones| world.members(zones.board))
        {
            for &entity in members {
                if let Some(state) = world.entity(entity)
                    && state.owner == actor
                    && state.controller == actor
                    && (state.orientation == READY || state.orientation == EXHAUSTED)
                    && let Some(domain) = runes.domain(state.definition)
                {
                    if state.orientation == READY {
                        ready_runes += 1;
                    }
                    domain_runes[domain as usize] += 1;
                    total_runes += 1;
                }
            }
        }
        Self {
            valid: true,
            power_pools_valid,
            held_energy,
            ready_runes,
            stored_power,
            stored_wild,
            domain_runes,
            total_runes,
        }
    }

    #[inline]
    pub(crate) fn can_afford(&self, cost: &BoxCost, extra_wild: u32) -> bool {
        self.can_afford_with_tax(cost, extra_wild)
    }

    /// Zero-allocation affordability check for `cost` plus optional Deflect `tax`
    /// when no restricted (scoped) credits are present in `pools`.
    #[inline]
    pub(crate) fn can_afford_with_tax(&self, cost: &BoxCost, tax: u32) -> bool {
        if !self.valid {
            return false;
        }
        let missing_energy = cost.energy.saturating_sub(self.held_energy);
        if self.ready_runes < missing_energy {
            return false;
        }
        let effective_tax = tax.saturating_sub(cost.power.deflect_credit());
        let power_total = cost.power.total();
        if power_total == 0 && effective_tax == 0 {
            return true;
        }
        if !self.power_pools_valid {
            return false;
        }
        // Fast path: single-domain OneOf with no deflect tax (most common card cost).
        if effective_tax == 0
            && let PowerRequirement::OneOf { amount, domains } = &cost.power
            && domains.len() == 1
        {
            let idx = domains.as_slice()[0] as usize;
            let avail = self.stored_power[idx]
                .saturating_add(self.stored_wild)
                .saturating_add(self.domain_runes[idx]);
            return *amount <= avail;
        }
        let mut stored = self.stored_power;
        let mut stored_wild = self.stored_wild;
        let mut domain_runes = self.domain_runes;
        let mut total_runes = self.total_runes;
        let consume_one_of = |mut missing: u32,
                              domains: &[RuneDomain],
                              stored: &mut [u32; 6],
                              stored_wild: &mut u32,
                              domain_runes: &mut [u32; 6],
                              total_runes: &mut u32|
         -> bool {
            if missing > 0 && domains.is_empty() {
                return false;
            }
            let mut seen = [false; 6];
            for &domain in domains {
                let idx = domain as usize;
                if seen[idx] {
                    return false;
                }
                seen[idx] = true;
                let take = missing.min(stored[idx]);
                stored[idx] -= take;
                missing -= take;
            }
            let wild_take = missing.min(*stored_wild);
            *stored_wild -= wild_take;
            missing -= wild_take;
            if missing == 0 {
                return true;
            }
            for &domain in domains {
                let idx = domain as usize;
                let take = missing.min(domain_runes[idx]);
                domain_runes[idx] -= take;
                *total_runes -= take;
                missing -= take;
                if missing == 0 {
                    return true;
                }
            }
            false
        };
        if power_total != 0 {
            let mut power = &cost.power;
            while let PowerRequirement::Additional {
                base,
                domain,
                amount,
            } = power
            {
                if !consume_one_of(
                    *amount,
                    &[*domain],
                    &mut stored,
                    &mut stored_wild,
                    &mut domain_runes,
                    &mut total_runes,
                ) {
                    return false;
                }
                power = base;
            }
            let (printed, domains) = cost.power.printed();
            if printed != 0
                && !consume_one_of(
                    printed,
                    domains,
                    &mut stored,
                    &mut stored_wild,
                    &mut domain_runes,
                    &mut total_runes,
                )
            {
                return false;
            }
            let rainbow = cost.power.rainbow();
            if rainbow != 0
                && !consume_one_of(
                    rainbow,
                    &RuneDomain::ALL,
                    &mut stored,
                    &mut stored_wild,
                    &mut domain_runes,
                    &mut total_runes,
                )
            {
                return false;
            }
        }
        if effective_tax != 0 {
            let stored_sum = stored
                .iter()
                .fold(0u32, |acc, &x| acc.saturating_add(x));
            let flex = stored_sum
                .saturating_add(stored_wild)
                .saturating_add(total_runes);
            if flex < effective_tax {
                return false;
            }
        }
        true
    }
}

impl RuneRules {
    pub fn with_payment_version(mut self, version: PaymentVersion) -> Self {
        self.payment_version = version;
        self
    }

    pub const fn payment_version(&self) -> PaymentVersion {
        self.payment_version
    }

    pub(crate) fn configured(
        mut self,
        pack: &ArchivedGamePack,
        zones: Zones,
        version: PaymentVersion,
    ) -> Self {
        self.payment_version = version;
        if version == PaymentVersion::Auto {
            self.hints = Some(std::sync::Arc::new(auto::Hints::read(
                pack, zones, self.power,
            )));
        }
        self
    }

    pub fn read(pack: &PackView<'_>, zones: Zones) -> Result<Self, ResourceError> {
        Self::read_archived(pack.body, zones)
    }

    pub(crate) fn read_archived(
        pack: &ArchivedGamePack,
        zones: Zones,
    ) -> Result<Self, ResourceError> {
        let rune_zones = [SeatId::new(0).unwrap(), SeatId::new(1).unwrap()].map(|seat| RuneZones {
            board: zones
                .owned(seat, SeatZone::Runes)
                .expect("duel layout has a rune zone for each seat"),
            deck: zones
                .owned(seat, SeatZone::RuneDeck)
                .expect("duel layout has a rune deck for each seat"),
        });
        Self::read_zones(pack, rune_zones)
    }

    fn read_zones(pack: &ArchivedGamePack, zones: [RuneZones; 2]) -> Result<Self, ResourceError> {
        let energy = resource(pack, "energy")?;
        let wild = resource(pack, "power_wild")?;
        let mut power = [wild; RuneDomain::ALL.len()];
        for domain in RuneDomain::ALL {
            power[domain as usize] = resource(pack, &format!("power_{}", domain.name()))?;
        }
        let rune_kind = pack_symbol(pack, "zone", "runes")
            .and_then(|id| u8::try_from(id).ok())
            .ok_or_else(|| ResourceError::MissingSymbol("runes".into()))?;
        let resource_timing = pack_symbol(pack, "timing", "resource_ability")
            .and_then(|id| u16::try_from(id).ok())
            .ok_or_else(|| ResourceError::MissingSymbol("resource_ability".into()))?;
        let rune_type = pack_symbol(pack, "card_type", "rune")
            .ok_or_else(|| ResourceError::MissingSymbol("rune".into()))?;
        let mut domains = vec![None; pack.cards.len()];
        for (index, card) in pack
            .cards
            .iter()
            .enumerate()
            .filter(|(_, card)| has_type(card, rune_type))
        {
            let id = CardDefId(index as u32);
            let [domain] = printed_domains(pack, card).ok_or(ResourceError::InvalidCard(id))?[..]
            else {
                return Err(ResourceError::InvalidCard(id));
            };
            domains[index] = Some(RuneDomain::parse(domain).ok_or(ResourceError::InvalidCard(id))?);
        }
        Ok(Self {
            zones,
            energy,
            wild,
            power,
            rune_kind,
            resource_timing,
            domains: domains.into(),
            payment_version: PaymentVersion::Legacy,
            hints: None,
        })
    }

    #[inline]
    pub const fn energy(&self) -> ResourceId {
        self.energy
    }

    #[inline]
    pub const fn power(&self, domain: RuneDomain) -> ResourceId {
        self.power[domain as usize]
    }

    #[inline]
    pub const fn wild(&self) -> ResourceId {
        self.wild
    }

    #[inline]
    pub fn domain(&self, card: CardDefId) -> Option<RuneDomain> {
        self.domains.get(card.0 as usize).copied().flatten()
    }

    /// Append private priority options in physical rune order, Exhaust before Recycle.
    pub fn actions<T>(
        &self,
        world: &WorldState,
        priority: &Priority<T>,
        actor: SeatId,
        out: &mut Vec<ActionSpec>,
    ) {
        out.extend(
            self.priority_actions(world, priority, actor)
                .map(RuneAction::as_action),
        );
    }

    pub(crate) fn priority_actions<'a, T>(
        &'a self,
        world: &'a WorldState,
        priority: &Priority<T>,
        actor: SeatId,
    ) -> impl Iterator<Item = RuneAction> + 'a {
        priority
            .allows(actor, Timing::Resource)
            .then(|| self.available_actions(world, actor))
            .into_iter()
            .flatten()
    }

    pub(crate) fn available_actions<'a>(
        &'a self,
        world: &'a WorldState,
        actor: SeatId,
    ) -> impl Iterator<Item = RuneAction> + 'a {
        self.live_runes(world, actor).flat_map(|rune| {
            let exhaust = rune.ready.then_some(RuneActionKind::Exhaust);
            exhaust
                .into_iter()
                .chain([RuneActionKind::Recycle])
                .map(move |kind| RuneAction {
                    source: rune.source,
                    kind,
                })
        })
    }

    /// Apply a trusted action bound from the acting seat's ballot.
    /// Action eligibility is checked again here before opening a transaction.
    pub fn commit<T>(
        &self,
        world: &mut WorldState,
        pools: &mut ResourcePools,
        priority: &mut Priority<T>,
        actor: SeatId,
        action: RuneAction,
    ) -> Result<PaymentReceipt, PlayError> {
        if !priority.allows(actor, Timing::Resource) {
            return Err(PlayError::Timing);
        }
        let paid = play(
            world,
            pools,
            &ImmediateRune(self),
            &PlayRequest {
                actor,
                source: action.source,
                grant: PlayGrant {
                    origin_kinds: vec![self.rune_kind],
                    timing: self.resource_timing,
                    delivery: Delivery::ImmediateFromLastKnown,
                },
                modes: Vec::new(),
                targets: Vec::new(),
                costs: CostBundle {
                    stages: vec![vec![action.as_payment()]],
                },
            },
        )?;
        priority
            .resource_committed(actor, ResourcePasses::Reset)
            .expect("this immediate action keeps the verified priority window");
        Ok(paid.receipt)
    }

    /// Payment policy callback for a staged rune production. Other ability
    /// codes are handled by the caller's existing payment policy.
    pub fn produce(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        ability: u16,
        source: EntityRef,
    ) -> Option<Result<(), PlayError>> {
        let kind = RuneActionKind::from_code(ability)?;
        Some(self.produce_rune(context, actor, RuneAction { source, kind }))
    }

    fn produce_rune(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        action: RuneAction,
    ) -> Result<(), PlayError> {
        let rune = self
            .live_rune(context.world(), actor, action.source)
            .ok_or(PlayError::IllegalTarget(action.source))?;
        match action.kind {
            RuneActionKind::Exhaust if rune.ready => {
                context.set_orientation(action.source, EXHAUSTED)?;
                context.credit(actor, self.energy, 1)
            }
            RuneActionKind::Exhaust => Err(PlayError::IllegalTarget(action.source)),
            RuneActionKind::Recycle => {
                let destination = self.zones[usize::from(actor.index())].deck;
                context.move_to_end(action.source, destination)?;
                context.credit(actor, self.power(rune.domain), 1)
            }
        }
    }

    /// Quote ordinary box requirements. The enclosing play pipeline rechecks
    /// and commits this plan, including its selected rune productions, in one undo transaction.
    pub fn quote_box(
        &self,
        world: &WorldState,
        pools: &ResourcePools,
        actor: SeatId,
        cost: &BoxCost,
    ) -> Option<CostBundle> {
        self.quote_box_for(world, pools, actor, cost, None)
    }

    /// Zero-allocation affordability check mathematically equivalent to
    /// `self.quote_box_for(world, pools, actor, cost, None).is_some()`.
    pub(crate) fn can_afford_box(
        &self,
        world: &WorldState,
        pools: &ResourcePools,
        actor: SeatId,
        cost: &BoxCost,
    ) -> bool {
        if actor.index() >= world.seat_count() {
            return false;
        }
        let Some(held_energy) = pools.amount(actor, self.energy) else {
            return false;
        };
        let missing_energy = cost.energy.saturating_sub(held_energy);
        let power_total = cost.power.total();
        if missing_energy == 0 && power_total == 0 {
            return true;
        }
        let mut ready_count = 0u32;
        let mut domain_runes = [0u32; 6];
        let mut total_runes = 0u32;
        if let Some(members) = self
            .zones
            .get(usize::from(actor.index()))
            .and_then(|zones| world.members(zones.board))
        {
            if power_total == 0 {
                if (members.len() as u32) < missing_energy {
                    return false;
                }
                for &entity in members {
                    if let Some(state) = world.entity(entity)
                        && state.owner == actor
                        && state.controller == actor
                        && state.orientation == READY
                        && self.domain(state.definition).is_some()
                    {
                        ready_count += 1;
                        if ready_count >= missing_energy {
                            return true;
                        }
                    }
                }
                return ready_count >= missing_energy;
            }
            for &entity in members {
                if let Some(state) = world.entity(entity)
                    && state.owner == actor
                    && state.controller == actor
                    && (state.orientation == READY || state.orientation == EXHAUSTED)
                    && let Some(domain) = self.domain(state.definition)
                {
                    if state.orientation == READY {
                        ready_count += 1;
                    }
                    domain_runes[domain as usize] += 1;
                    total_runes += 1;
                }
            }
        }
        if ready_count < missing_energy {
            return false;
        }
        if power_total == 0 {
            return true;
        }
        let mut stored = [0u32; 6];
        for domain in RuneDomain::ALL {
            let Some(amount) = pools.amount(actor, self.power(domain)) else {
                return false;
            };
            stored[domain as usize] = amount;
        }
        let Some(mut stored_wild) = pools.amount(actor, self.wild) else {
            return false;
        };
        let consume_one_of = |mut missing: u32,
                              domains: &[RuneDomain],
                              stored: &mut [u32; 6],
                              stored_wild: &mut u32,
                              domain_runes: &mut [u32; 6],
                              total_runes: &mut u32|
         -> bool {
            if missing > 0 && domains.is_empty() {
                return false;
            }
            let mut seen = [false; 6];
            for &domain in domains {
                let idx = domain as usize;
                if seen[idx] {
                    return false;
                }
                seen[idx] = true;
                let take = missing.min(stored[idx]);
                stored[idx] -= take;
                missing -= take;
            }
            let wild_take = missing.min(*stored_wild);
            *stored_wild -= wild_take;
            missing -= wild_take;
            if missing == 0 {
                return true;
            }
            for &domain in domains {
                let idx = domain as usize;
                let take = missing.min(domain_runes[idx]);
                domain_runes[idx] -= take;
                *total_runes -= take;
                missing -= take;
                if missing == 0 {
                    return true;
                }
            }
            false
        };
        let mut power = &cost.power;
        while let PowerRequirement::Additional {
            base,
            domain,
            amount,
        } = power
        {
            if !consume_one_of(
                *amount,
                &[*domain],
                &mut stored,
                &mut stored_wild,
                &mut domain_runes,
                &mut total_runes,
            ) {
                return false;
            }
            power = base;
        }
        let (printed, domains) = cost.power.printed();
        if printed != 0
            && !consume_one_of(
                printed,
                domains,
                &mut stored,
                &mut stored_wild,
                &mut domain_runes,
                &mut total_runes,
            )
        {
            return false;
        }
        let rainbow = cost.power.rainbow();
        if rainbow != 0
            && !consume_one_of(
                rainbow,
                &RuneDomain::ALL,
                &mut stored,
                &mut stored_wild,
                &mut domain_runes,
                &mut total_runes,
            )
        {
            return false;
        }
        let _ = total_runes;
        true
    }

    pub(crate) fn quote_box_for(
        &self,
        world: &WorldState,
        pools: &ResourcePools,
        actor: SeatId,
        cost: &BoxCost,
        source: Option<EntityRef>,
    ) -> Option<CostBundle> {
        if actor.index() >= world.seat_count() {
            return None;
        }
        let missing = cost
            .energy
            .saturating_sub(pools.amount(actor, self.energy)?);
        let power_total = cost.power.total();
        if missing == 0 && power_total == 0 {
            let mut stage = Vec::new();
            if cost.energy > 0 {
                stage.push(Payment::Spend {
                    payer: actor,
                    resource: self.energy,
                    amount: cost.energy,
                });
            }
            return Some(CostBundle {
                stages: vec![stage],
            });
        }
        if !self.can_afford_box(world, pools, actor, cost) {
            return None;
        }
        let available = self.live_runes(world, actor).collect::<Vec<_>>();
        let mut exhausted: Vec<_> = available
            .iter()
            .filter(|rune| rune.ready)
            .take(missing as usize)
            .map(|rune| rune.source)
            .collect();
        if exhausted.len() != missing as usize {
            return None;
        }
        let mut power_plan = PowerPlan {
            rules: self,
            pools,
            actor,
            runes: &available,
            exhausted: &exhausted,
            recycle: Vec::new(),
            spend: Vec::new(),
        };
        let mut power = &cost.power;
        while let PowerRequirement::Additional {
            base,
            domain,
            amount,
        } = power
        {
            power_plan.one_of(*amount, &[*domain])?;
            power = base;
        }
        let (printed, domains) = cost.power.printed();
        if self.payment_version == PaymentVersion::Auto {
            if printed != 0 || cost.power.rainbow() != 0 {
                power_plan.automatic(world, source, cost)?;
            }
        } else {
            if printed != 0 {
                power_plan.one_of(printed, domains)?;
            }
            if cost.power.rainbow() != 0 {
                power_plan.one_of(cost.power.rainbow(), &RuneDomain::ALL)?;
            }
        }
        let PowerPlan { recycle, spend, .. } = power_plan;
        if self.payment_version == PaymentVersion::Overlap
            && !exhausted.is_empty()
            && !recycle.is_empty()
        {
            overlap_exhaustions(&available, &recycle, &mut exhausted);
        } else if self.payment_version == PaymentVersion::Auto && !recycle.is_empty() {
            exhausted = auto::taps(&available, &recycle, missing as usize);
        }
        let mut stage: Vec<_> = exhausted
            .iter()
            .map(|&source| {
                RuneAction {
                    source,
                    kind: RuneActionKind::Exhaust,
                }
                .as_payment()
            })
            .collect();
        stage.extend(recycle.iter().map(|&source| {
            RuneAction {
                source,
                kind: RuneActionKind::Recycle,
            }
            .as_payment()
        }));
        if cost.energy > 0 {
            stage.push(Payment::Spend {
                payer: actor,
                resource: self.energy,
                amount: cost.energy,
            });
        }
        stage.extend(spend.into_iter().map(|(resource, amount)| Payment::Spend {
            payer: actor,
            resource,
            amount,
        }));
        Some(CostBundle {
            stages: vec![stage],
        })
    }

    pub(crate) fn pay_trigger_cost(
        &self,
        world: &mut WorldState,
        pools: &mut ResourcePools,
        actor: SeatId,
        source: EntityRef,
        costs: &CostBundle,
    ) -> Result<PaymentReceipt, PlayError> {
        pay_trigger_payment(
            world,
            pools,
            &ImmediateRune(self),
            &TriggerPaymentRequest {
                actor,
                source,
                targets: &[],
                costs,
            },
        )
    }

    pub(crate) fn stage_trigger_cost(
        &self,
        world: &mut WorldState,
        pools: &ResourcePools,
        actor: SeatId,
        source: EntityRef,
        costs: &CostBundle,
    ) -> Result<ResourcePools, PlayError> {
        tcg_core::play::stage_trigger_payment(
            world,
            pools,
            &ImmediateRune(self),
            &TriggerPaymentRequest {
                actor,
                source,
                targets: &[],
                costs,
            },
        )
    }

    fn live_runes<'a>(
        &'a self,
        world: &'a WorldState,
        actor: SeatId,
    ) -> impl Iterator<Item = LiveRune> + 'a {
        self.zones
            .get(usize::from(actor.index()))
            .and_then(|zones| world.members(zones.board))
            .into_iter()
            .flatten()
            .filter_map(move |&entity| {
                let rune = world.entity(entity)?;
                if rune.owner != actor
                    || rune.controller != actor
                    || (rune.orientation != READY && rune.orientation != EXHAUSTED)
                {
                    return None;
                }
                Some(LiveRune {
                    source: EntityRef {
                        entity,
                        incarnation: rune.incarnation,
                    },
                    domain: self.domain(rune.definition)?,
                    ready: rune.orientation == READY,
                })
            })
    }

    fn live_rune(&self, world: &WorldState, actor: SeatId, source: EntityRef) -> Option<LiveRune> {
        let rune = world.resolve_entity(source)?;
        let physical = world.locate(source.entity)?;
        if physical.zone != self.zones.get(usize::from(actor.index()))?.board
            || rune.owner != actor
            || rune.controller != actor
            || ![READY, EXHAUSTED].contains(&rune.orientation)
        {
            return None;
        }
        Some(LiveRune {
            source,
            domain: self.domain(rune.definition)?,
            ready: rune.orientation == READY,
        })
    }
}

/// Read the ordinary printed box. Alternative costs and contextual discounts
/// are selected by the play host before it passes requirements to the planner.
pub fn printed_box(pack: &ArchivedGamePack, id: CardDefId) -> Result<BoxCost, ResourceError> {
    let invalid = || ResourceError::InvalidCard(id);
    let card = pack.cards.get(id.0 as usize).ok_or_else(invalid)?;
    let payload = CardPayload::new(pack, card);
    let box_node = payload
        .field_opt(payload.root(), "cost")
        .and_then(PayloadValue::as_object)
        .ok_or_else(invalid)?;
    let energy = printed_amount(payload.field_opt(box_node, "energy").ok_or_else(invalid)?)
        .ok_or_else(invalid)?;
    let amount = printed_amount(payload.field_opt(box_node, "power").ok_or_else(invalid)?)
        .ok_or_else(invalid)?;
    if amount == 0 {
        return Ok(BoxCost {
            energy,
            power: PowerRequirement::None,
        });
    }
    let labels = printed_domains(pack, card).ok_or_else(invalid)?;
    let domains = if labels.contains(&"neutral") {
        DomainList::ALL
    } else {
        labels
            .into_iter()
            .map(RuneDomain::parse)
            .collect::<Option<DomainList>>()
            .ok_or_else(invalid)?
    };
    if domains.is_empty() {
        return Err(invalid());
    }
    Ok(BoxCost {
        energy,
        power: PowerRequirement::OneOf { amount, domains },
    })
}

#[derive(Clone, Copy)]
struct LiveRune {
    source: EntityRef,
    domain: RuneDomain,
    ready: bool,
}

/// Retain the existing Power allocation (including stored credits and exact
/// recycle order). Only substitute a ready rune about to be recycled for a
/// tap that would otherwise consume a surviving ready rune. Manual payments
/// remain separate actions; this does not claim that their histories match.
fn overlap_exhaustions(available: &[LiveRune], recycle: &[EntityRef], exhausted: &mut [EntityRef]) {
    let mut changed = false;
    for &source in recycle {
        if exhausted.contains(&source) || !available.iter().any(|r| r.source == source && r.ready) {
            continue;
        }
        let Some(slot) = exhausted.iter_mut().rev().find(|r| !recycle.contains(r)) else {
            break;
        };
        *slot = source;
        changed = true;
    }
    if changed {
        exhausted.sort_by_key(|&source| available.iter().position(|r| r.source == source));
    }
}

struct PowerPlan<'a> {
    rules: &'a RuneRules,
    pools: &'a ResourcePools,
    actor: SeatId,
    runes: &'a [LiveRune],
    exhausted: &'a [EntityRef],
    recycle: Vec<EntityRef>,
    spend: Vec<(ResourceId, u32)>,
}

impl PowerPlan<'_> {
    fn take_stored(&mut self, resource: ResourceId, missing: u32) -> Option<u32> {
        let reserved = self
            .spend
            .iter()
            .find_map(|&(id, amount)| (id == resource).then_some(amount))
            .unwrap_or(0);
        let amount = missing.min(
            self.pools
                .amount(self.actor, resource)?
                .saturating_sub(reserved),
        );
        self.record_spend(resource, amount);
        Some(missing - amount)
    }

    fn record_spend(&mut self, resource: ResourceId, amount: u32) {
        if amount == 0 {
            return;
        }
        if let Some((_, demand)) = self
            .spend
            .iter_mut()
            .find(|(existing, _)| *existing == resource)
        {
            *demand += amount;
        } else {
            self.spend.push((resource, amount));
        }
    }

    fn take_runes(&mut self, domains: &[RuneDomain], mut missing: u32) -> u32 {
        // Preserve world order in each group. Prefer already exhausted runes
        // and those exhausted during Energy production before unused ready runes.
        for prioritize_ready in [false, true] {
            for rune in self.runes {
                let unused_ready = rune.ready && !self.exhausted.contains(&rune.source);
                if missing > 0
                    && unused_ready == prioritize_ready
                    && domains.contains(&rune.domain)
                    && !self.recycle.contains(&rune.source)
                {
                    self.recycle.push(rune.source);
                    self.record_spend(self.rules.power(rune.domain), 1);
                    missing -= 1;
                }
            }
        }
        missing
    }

    fn one_of(&mut self, mut missing: u32, domains: &[RuneDomain]) -> Option<()> {
        let mut seen = [false; RuneDomain::ALL.len()];
        if missing > 0 && domains.is_empty() {
            return None;
        }
        for &domain in domains {
            if seen[domain as usize] {
                return None;
            }
            seen[domain as usize] = true;
            missing = self.take_stored(self.rules.power(domain), missing)?;
        }
        missing = self.take_stored(self.rules.wild, missing)?;
        (self.take_runes(domains, missing) == 0).then_some(())
    }
}

struct ImmediateRune<'a>(&'a RuneRules);

impl PlayPolicy for ImmediateRune<'_> {
    fn timing_allows(&self, _: &WorldState, _: SeatId, _: EntityRef, timing: u16) -> bool {
        timing == self.0.resource_timing
    }

    fn modes_allow(&self, _: &WorldState, _: SeatId, _: EntityRef, modes: &[u16]) -> bool {
        modes.is_empty()
    }

    fn matches_target(
        &self,
        _: &WorldState,
        _: SeatId,
        _: EntityRef,
        _: u32,
        _: EntityRef,
    ) -> bool {
        false
    }

    fn matches_group(
        &self,
        _: &WorldState,
        _: SeatId,
        _: EntityRef,
        _: u32,
        _: &[EntityRef],
    ) -> bool {
        false
    }

    fn produce(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        ability: u16,
        source: EntityRef,
    ) -> Result<(), PlayError> {
        self.0
            .produce(context, actor, ability, source)
            .unwrap_or(Err(PlayError::UnsupportedPayment(ability)))
    }
}

fn resource(pack: &ArchivedGamePack, name: &str) -> Result<ResourceId, ResourceError> {
    pack_symbol(pack, "resource", name)
        .and_then(|id| u8::try_from(id).ok())
        .map(ResourceId)
        .ok_or_else(|| ResourceError::MissingSymbol(name.into()))
}

pub(crate) fn printed_domains<'a>(
    pack: &'a ArchivedGamePack,
    card: &'a ArchivedCardDef,
) -> Option<Vec<&'a str>> {
    let payload = CardPayload::new(pack, card);
    payload
        .field_opt(payload.root(), "domains")?
        .list_items()
        .ok()?
        .map(PayloadValue::as_str)
        .collect()
}

fn printed_amount(value: PayloadValue<'_>) -> Option<u32> {
    if value.is_null() {
        Some(0)
    } else {
        value.as_u32()
    }
}

#[cfg(test)]
#[path = "resources/tests.rs"]
mod tests;
