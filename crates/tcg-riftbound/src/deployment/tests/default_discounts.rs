use tcg_core::derived::{LayerDuration, LayerOp, LayerPredicate, LayerRule};

use super::*;
use crate::board_view::{BoardFacts, BoardModel, BoardServices};

struct DiscountBoard<'a, 'p> {
    model: &'a BoardModel<'p>,
    services: BoardServices<'a>,
}

impl DeploymentState for DiscountBoard<'_, '_> {
    fn expressions<'a>(&'a self, world: &'a WorldState) -> impl ExprHost + 'a {
        self.model.view(world, self.services)
    }

    fn battlefield_controller(&self, _: &WorldState, _: ZoneId) -> Option<SeatId> {
        None
    }
}

fn offer(
    deploy: &Deployments<'_>,
    context: &DeploymentContext<'_, DiscountBoard<'_, '_>>,
    priority: &Priority<AnnouncedDeployment>,
    choice: DeploymentChoice,
) -> (u32, u32) {
    let found = deploy
        .options(context, priority, choice.actor)
        .into_iter()
        .find(|option| option.choice == choice)
        .expect("expected signed Unit deployment");
    (found.energy, found.power)
}

#[test]
#[ignore = "requires an actual V136 candidate with the signed Daisy grant"]
fn v136_daisy_counts_distinct_friendly_tags_and_enters_ready() {
    let bytes = archived();
    let pack = read_pack(&bytes).unwrap();
    let (mut world, zones, source) = directed(&pack, "daisy", false, &[]);
    let base = owned(zones, A, SeatZone::Base);
    let opponents = owned(zones, B, SeatZone::Base);
    for companion in ["daring-poro", "crimson-pigeons", "fretful-feline"] {
        put(&mut world, pack.body, companion, A, base);
    }
    put(&mut world, pack.body, "loyal-pup", B, opponents);
    let history = TurnHistory::from_pack(pack.body, 2).unwrap();
    let facts = directed_facts(pack.body, &world, zones);
    let model = BoardModel::from_archive(pack.body).unwrap();
    let board = DiscountBoard {
        model: &model,
        services: BoardServices {
            history: &history,
            facts: &facts,
            resources: None,
        },
    };
    let runes = RuneRules::read(&pack, zones).unwrap();
    let order = runes.power(RuneDomain::Order);
    let rules = Deployments::from_pack(pack.body, zones).unwrap();
    let mut priority = Priority::<AnnouncedDeployment>::new(A).unwrap();
    let mut pools = ResourcePools::default();
    pools.set(A, runes.energy(), 6).unwrap();
    pools.set(A, order, 2).unwrap();
    let choice = DeploymentChoice {
        actor: A,
        source,
        destination: base,
        accelerate: false,
    };
    let mut context = DeploymentContext {
        world: &mut world,
        pools: &mut pools,
        runes: &runes,
        board: &board,
    };
    assert_eq!(offer(&rules, &context, &priority, choice), (6, 2));
    put(context.world, pack.body, "fallen-feline", A, base);
    assert_eq!(offer(&rules, &context, &priority, choice), (6, 2));
    put(context.world, pack.body, "loyal-pup", A, zones.fields[1]);
    assert_eq!(offer(&rules, &context, &priority, choice), (5, 2));
    let quote = rules.quote(&mut context, &priority, choice).unwrap();
    assert_eq!(quote.spent_amount(A, runes.energy()), 5);
    assert_eq!(quote.spent_amount(A, order), 2);
    assert_eq!(context.pools.amount(A, runes.energy()), Some(6));
    let id = rules.announce(&mut context, &mut priority, choice).unwrap();
    let item = priority.begin_resolution(id).unwrap().payload.clone();
    assert_eq!(item.paid.receipt, quote);
    let entered = rules
        .finish_entry(&mut context, &priority, id, &item)
        .unwrap();
    assert_eq!(
        (
            entered.object.entity,
            entered.destination,
            entered.orientation
        ),
        (source.entity, base, READY)
    );
    priority.finish_resolution(id).unwrap();
    assert_eq!(priority.finish_cleanup(id).unwrap(), Window::Main(A));
}

#[test]
#[ignore = "requires an actual V136 candidate with the Jaull Fish Energy discount"]
fn v136_jaull_fish_applies_live_might_discount_before_accelerate() {
    let bytes = archived();
    let pack = read_pack(&bytes).unwrap();
    let (mut world, zones, source) = directed(&pack, "jaull-fish", false, &[]);
    let base = owned(zones, A, SeatZone::Base);
    let mighty = put(
        &mut world,
        pack.body,
        "harnessed-dragon",
        A,
        zones.fields[1],
    );
    let ally = put(&mut world, pack.body, "navori-scout", A, base);
    let history = TurnHistory::from_pack(pack.body, 2).unwrap();
    let facts = directed_facts(pack.body, &world, zones);
    let model = BoardModel::from_archive(pack.body).unwrap();
    let board = DiscountBoard {
        model: &model,
        services: BoardServices {
            history: &history,
            facts: &facts,
            resources: None,
        },
    };
    let might = pack_symbol(pack.body, "stat", "might").unwrap();
    assert_eq!(
        board.expressions(&world).derived_stat(mighty, might),
        Some(6)
    );
    assert_eq!(board.expressions(&world).derived_stat(ally, might), Some(4));
    let runes = RuneRules::read(&pack, zones).unwrap();
    let body = runes.power(RuneDomain::Body);
    let rules = Deployments::from_pack(pack.body, zones).unwrap();
    let mut priority = Priority::<AnnouncedDeployment>::new(A).unwrap();
    let mut pools = ResourcePools::default();
    pools.set(A, runes.energy(), 8).unwrap();
    pools.set(A, body, 3).unwrap();
    let mut context = DeploymentContext {
        world: &mut world,
        pools: &mut pools,
        runes: &runes,
        board: &board,
    };
    let normal = DeploymentChoice {
        actor: A,
        source,
        destination: base,
        accelerate: false,
    };
    let accelerate = DeploymentChoice {
        accelerate: true,
        ..normal
    };
    assert_eq!(offer(&rules, &context, &priority, normal), (5, 2));
    assert_eq!(offer(&rules, &context, &priority, accelerate), (6, 3));
    model
        .replace_rules(vec![LayerRule {
            layer: pack_symbol(pack.body, "layer", "add_might").unwrap() as u8,
            timestamp: 0,
            source: None,
            duration: LayerDuration::Ongoing,
            predicate: LayerPredicate::Entity(ally),
            operation: LayerOp::AddStat {
                index: might as u8,
                amount: 1,
            },
        }])
        .unwrap();
    assert_eq!(offer(&rules, &context, &priority, normal), (3, 2));
    assert_eq!(offer(&rules, &context, &priority, accelerate), (4, 3));
    let id = rules
        .announce(&mut context, &mut priority, accelerate)
        .unwrap();
    let item = priority.begin_resolution(id).unwrap().payload.clone();
    assert_eq!(item.paid.receipt.spent_amount(A, runes.energy()), 4);
    assert_eq!(item.paid.receipt.spent_amount(A, body), 3);
    let entered = rules
        .finish_entry(&mut context, &priority, id, &item)
        .unwrap();
    assert_eq!(
        (
            entered.object.entity,
            entered.destination,
            entered.orientation
        ),
        (source.entity, base, READY)
    );
}

fn directed_facts(pack: &ArchivedGamePack, world: &WorldState, zones: Zones) -> BoardFacts {
    let relation = pack_symbol(pack, "relation", "site").unwrap();
    let mut facts = BoardFacts::default();
    let sites = world.members(zones.battlefield_cards).unwrap();
    assert_eq!(sites.len(), zones.fields.len());
    for (&entity, zone) in sites.iter().zip(zones.fields) {
        let battlefield = world.bind_entity(entity).unwrap();
        facts.set_associated_zone(battlefield, relation, Some(zone));
        facts.set_site_controller(battlefield, None);
    }
    facts
}
