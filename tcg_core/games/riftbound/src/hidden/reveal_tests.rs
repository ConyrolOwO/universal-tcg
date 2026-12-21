use std::fs;

use tcg_core::{EntityState, play::PaymentFact, random::Xoshiro256PlusPlus};
use tcg_ir::play_spec::chain_target::{ChainEntryKind, FinalizedChainItem};
use tcg_pack::{
    DeckSpec, PackView,
    game_pack::{PackBytes, read_pack},
};

use crate::{
    deployment::{DeploymentContext, DeploymentState, Deployments},
    setup::{Opening, READY},
    spells::{CastSpell, SpellChainItem, SpellChoice, SpellContext, SpellState, Spells},
    turn::EXHAUSTED,
};

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();

enum Item {
    Spell(CastSpell),
    Unit(AnnouncedDeployment),
}

impl From<CastSpell> for Item {
    fn from(item: CastSpell) -> Self {
        Self::Spell(item)
    }
}

impl SpellChainItem for Item {
    fn finalized(&self, id: ChainId, controller: SeatId) -> Option<FinalizedChainItem<'_>> {
        match self {
            Self::Spell(spell) => spell.finalized(id, controller),
            Self::Unit(unit) => Some(FinalizedChainItem {
                id: id.get(),
                controller,
                card: unit.definition,
                kind: ChainEntryKind::Card,
                declared_objects: &[],
            }),
        }
    }

    fn physical_card(&self) -> Option<EntityRef> {
        match self {
            Self::Spell(spell) => spell.physical_card(),
            Self::Unit(unit) => Some(unit.paid.source),
        }
    }
}

impl From<AnnouncedDeployment> for Item {
    fn from(item: AnnouncedDeployment) -> Self {
        Self::Unit(item)
    }
}

struct EntryBoard;

impl ExprHost for EntryBoard {
    fn entities(&self) -> Vec<EntityRef> {
        Vec::new()
    }
}

impl DeploymentState for EntryBoard {
    fn expressions<'a>(&'a self, _: &'a WorldState) -> impl ExprHost + 'a {
        EntryBoard
    }
    fn battlefield_controller(&self, _: &WorldState, _: ZoneId) -> Option<SeatId> {
        Some(A)
    }
}

impl SpellState for EntryBoard {
    fn expressions<'a>(&'a self, _: &'a WorldState) -> impl ExprHost + 'a {
        EntryBoard
    }
}

fn place(
    pack: &PackView<'_>,
    world: &mut WorldState,
    owner: SeatId,
    zone: ZoneId,
    name: &str,
) -> EntityRef {
    let key = format!("riftbound:{name}");
    let definition = pack
        .body
        .cards
        .iter()
        .position(|def| pack.body.strings[def.card_id.to_native() as usize].as_str() == key)
        .map(|index| CardDefId(index as u32))
        .unwrap();
    let entity = world
        .add_entity(
            EntityState {
                definition,
                owner,
                controller: owner,
                orientation: READY,
                ..EntityState::default()
            },
            Location {
                zone,
                slot: world.members(zone).unwrap().len() as u16,
            },
        )
        .unwrap();
    world.bind_entity(entity).unwrap()
}

fn setup(pack: &PackView<'_>) -> (WorldState, Zones) {
    let raw: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../tcg_database/games/riftbound/decks/tournament/manila-05.json"
    ))
    .unwrap();
    let deck: DeckSpec = serde_json::from_value(raw["deck"].clone()).unwrap();
    let mut opening = Opening::new(
        pack,
        [&deck, &deck],
        Some(A),
        Xoshiro256PlusPlus::from_seed(1),
    )
    .unwrap();
    for seat in [A, B] {
        let request = opening.observe(seat).unwrap().request_id.unwrap();
        opening.submit_mulligan(seat, request, &[]).unwrap();
    }
    opening.finish_empty_beginning().unwrap();
    let entry = opening.into_first_main().unwrap();
    let mut world = WorldState::new(2).unwrap();
    for id in 0..entry.world.zone_count() {
        world
            .add_zone(entry.world.zone(ZoneId(id)).unwrap())
            .unwrap();
    }
    (world, entry.zones)
}

#[test]
#[ignore = "requires a signed V136 candidate at TCG_RIFTBOUND_HIDDEN_PACK"]
fn v136_hidden_units_reveal_to_the_chain_then_enter_the_original_site() {
    let file = fs::read(std::env::var_os("TCG_RIFTBOUND_HIDDEN_PACK").unwrap()).unwrap();
    let mut archive = PackBytes::with_capacity(file.len());
    archive.extend_from_slice(&file);
    let pack = read_pack(&archive).unwrap();
    assert_eq!(
        pack.header.snapshot_id,
        "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f"
    );

    for expected in [
        Window::Main(A),
        Window::ShowdownFocus(A),
        Window::SpellPriority(A),
    ] {
        let (mut world, zones) = setup(&pack);
        let (name, role) = if expected == Window::SpellPriority(A) {
            ("teemo-scout", SeatZone::Champion)
        } else {
            ("pakaa-cub", SeatZone::Hand)
        };
        let original = place(&pack, &mut world, A, zones.owned(A, role).unwrap(), name);
        let runes = RuneRules::read(&pack, zones).unwrap();
        let [site, other] = zones.fields;
        let sites = [
            HiddenSite::from(BattlefieldControl {
                site,
                controller: Some(A),
            }),
            HiddenSite::from(BattlefieldControl {
                site: other,
                controller: Some(A),
            }),
        ];
        let mut hidden = HiddenCards::from_pack(pack.body, zones).unwrap();
        let mut pools = ResourcePools::default();
        pools.set(A, runes.power(RuneDomain::Order), 2).unwrap();
        pools.set(A, runes.energy(), 4).unwrap();
        let placement_priority = Priority::<Item>::new(A).unwrap();
        let placed = hidden
            .commit(
                &mut HideContext {
                    world: &mut world,
                    pools: &mut pools,
                    runes: &runes,
                },
                &HideWindow {
                    priority: &placement_priority,
                    turn: 17,
                    sites: &sites,
                },
                HideChoice {
                    actor: A,
                    source: original,
                    site,
                },
                None,
            )
            .unwrap();
        let old_back = hidden.observed_backs(&world, B).next().unwrap();
        assert_eq!(old_back.private_zone, zones.concealed[0]);
        let mut opponent = ObservationCache::new(B);
        opponent
            .rebuild(&world, None, |viewer, entity, location, zone| {
                hidden.visibility(viewer, entity, location, zone)
            })
            .unwrap();
        assert!(
            opponent
                .observe_view()
                .cards_in(placed.record.private_zone)
                .unwrap()
                .is_empty()
        );

        let (mut priority, lower) = match expected {
            Window::Main(_) => (Priority::new(A).unwrap(), None),
            Window::ShowdownFocus(_) => {
                let mut priority = Priority::new(B).unwrap();
                priority.open_showdown(site, B, false).unwrap();
                priority.pass(B).unwrap();
                (priority, None)
            }
            Window::SpellPriority(_) => {
                let mut priority = Priority::new(B).unwrap();
                priority.open_showdown(site, B, false).unwrap();
                let premonition = place(
                    &pack,
                    &mut world,
                    B,
                    zones.owned(B, SeatZone::Hand).unwrap(),
                    "premonition",
                );
                pools.set(B, runes.energy(), 10).unwrap();
                pools.set(B, runes.power(RuneDomain::Mind), 3).unwrap();
                let lower = Spells::from_pack(pack.body, zones)
                    .unwrap()
                    .cast(
                        &mut SpellContext {
                            world: &mut world,
                            pools: &mut pools,
                            rune_rules: &runes,
                            board: &EntryBoard,
                        },
                        &mut priority,
                        SpellChoice {
                            actor: B,
                            source: premonition,
                            targets: &[],
                            chain_target: None,
                        },
                    )
                    .unwrap();
                priority.pass(B).unwrap();
                (priority, Some((lower, premonition.entity)))
            }
            _ => unreachable!(),
        };
        assert_eq!(priority.window(), expected);
        let turn = if expected == Window::Main(A) { 19 } else { 18 };
        let window = HiddenUnitWindow {
            turn,
            sites: &sites,
            allows_unit: &|_, _| true,
        };
        assert!(
            hidden
                .unit_options(
                    &world,
                    &priority,
                    &HiddenUnitWindow { turn: 17, ..window },
                    A
                )
                .is_empty()
        );
        assert!(
            hidden
                .unit_options(&world, &priority, &window, B)
                .is_empty()
        );
        let option = HiddenUnitOption {
            acceleration: crate::deployment::DeploymentAcceleration::Declined,
            choice: HiddenUnitChoice {
                actor: A,
                source: original,
                destination: site,
            },
            energy: 0,
            power: 0,
        };
        assert_eq!(hidden.unit_options(&world, &priority, &window, A), [option]);
        assert!(matches!(
            hidden.announce_unit(
                &mut world,
                &mut pools,
                &mut priority,
                &window,
                HiddenUnitChoice {
                    destination: other,
                    ..option.choice
                }
            ),
            Err(RevealUnitError::Ineligible)
        ));
        let prohibited = HiddenUnitWindow {
            allows_unit: &|_, _| false,
            ..window
        };
        assert!(matches!(
            hidden.announce_unit(
                &mut world,
                &mut pools,
                &mut priority,
                &prohibited,
                option.choice
            ),
            Err(RevealUnitError::Ineligible)
        ));
        let lost = [
            HiddenSite::from(BattlefieldControl {
                site,
                controller: Some(B),
            }),
            sites[1],
        ];
        assert!(
            hidden
                .unit_options(
                    &world,
                    &priority,
                    &HiddenUnitWindow {
                        sites: &lost,
                        ..window
                    },
                    A
                )
                .is_empty()
        );
        let mark = world.begin().unwrap();
        assert!(matches!(
            hidden.announce_unit(
                &mut world,
                &mut pools,
                &mut priority,
                &window,
                option.choice
            ),
            Err(RevealUnitError::Payment(PlayError::OpenSavepoint))
        ));
        world.rollback(mark).unwrap();
        assert_eq!(priority.window(), expected);
        assert_eq!(hidden.observed_backs(&world, B).next(), Some(old_back));

        let revealed = hidden
            .announce_unit(
                &mut world,
                &mut pools,
                &mut priority,
                &window,
                option.choice,
            )
            .unwrap();
        assert_eq!(revealed.record, placed.record);
        assert_eq!(revealed.opponent_back, old_back.handle);
        assert_eq!(revealed.source.entity, original.entity);
        assert!(world.resolve_entity(original).is_none());
        assert_eq!(priority.window(), Window::ReadyToResolve(revealed.chain));
        assert_eq!(priority.chain().len(), 1 + usize::from(lower.is_some()));
        let chain_zone = zones.owned(A, SeatZone::Chain).unwrap();
        assert_eq!(
            world.locate(revealed.source.entity).unwrap().zone,
            chain_zone
        );
        assert_eq!(
            world.resolve_entity(revealed.source).unwrap().orientation,
            FACE_UP
        );
        assert!(hidden.observed_backs(&world, B).next().is_none());
        opponent
            .rebuild(&world, None, |viewer, entity, location, zone| {
                hidden.visibility(viewer, entity, location, zone)
            })
            .unwrap();
        let [public] = opponent.observe_view().cards_in(chain_zone).unwrap() else {
            panic!("revealed card is public")
        };
        assert_eq!(
            opponent.resolve_handle(&world, public.handle),
            Some(revealed.source)
        );

        priority.begin_resolution(revealed.chain).unwrap();
        let Item::Unit(item) = &priority.chain().last().unwrap().payload else {
            panic!("new item is the revealed Unit")
        };
        assert_eq!(item.placement.origin, placed.record.private_zone);
        assert_eq!(item.placement.turn_player, priority.active());
        assert!(
            item.paid
                .receipt
                .stages
                .iter()
                .flatten()
                .all(|fact| !matches!(fact, PaymentFact::Spent { .. }))
        );
        assert_eq!(pools.amount(A, runes.power(RuneDomain::Order)), Some(1));
        assert_eq!(pools.amount(A, runes.energy()), Some(4));
        let entered = Deployments::from_pack(pack.body, zones)
            .unwrap()
            .finish_entry(
                &mut DeploymentContext {
                    world: &mut world,
                    pools: &mut pools,
                    runes: &runes,
                    board: &EntryBoard,
                },
                &priority,
                revealed.chain,
                item,
            )
            .unwrap();
        assert_eq!(
            (
                entered.object.entity,
                entered.from,
                entered.destination,
                entered.orientation
            ),
            (original.entity, chain_zone, site, EXHAUSTED)
        );
        priority.finish_resolution(revealed.chain).unwrap();
        if let Some((lower, premonition)) = lower {
            assert_eq!(priority.chain().last().unwrap().id, lower);
            assert_eq!(
                world.locate(premonition).unwrap().zone,
                zones.owned(B, SeatZone::Chain).unwrap()
            );
        } else {
            let resumed = if expected == Window::Main(A) {
                Window::Main(A)
            } else {
                Window::ShowdownFocus(B)
            };
            assert_eq!(priority.finish_cleanup(revealed.chain).unwrap(), resumed);
        }
        assert!(
            hidden
                .unit_options(&world, &priority, &window, A)
                .is_empty()
        );
    }
}
