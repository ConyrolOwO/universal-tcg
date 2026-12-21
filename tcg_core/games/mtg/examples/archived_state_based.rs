//! Run the native Aura, damage, and SBA slice with actual frozen card recipes.

#[path = "archived_state_based/alternative.rs"]
mod alternative;
#[path = "archived_state_based/canonical.rs"]
mod canonical;

use std::{env, fs};

use tcg_core::{
    CardDefId, EntityRef, EntityState, Location, SeatId, SeatMask, WorldState, ZoneId, ZoneSpec,
};
use tcg_ir::ArchivedGamePack;
use tcg_mtg::{
    layers::{Layers, StaticEffect},
    priority::{Action, Pass, Priority, State},
    state_based::{BattleState, Effects, Resolution, StateAction, StateChange, TargetedSpell},
};
use tcg_pack::game_pack::{ArchivedSlotKind, read_pack};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const BOTH: SeatMask = SeatMask::one(A).union(SeatMask::one(B));

const BALOTH: &str = "mtg:3191c6ca-4d25-4ba3-bfe1-4aeab1295573";
const SLASH: &str = "mtg:8d98d674-6811-4d45-b22a-63792e272a2b";
const DISENCHANT: &str = "mtg:a7e97fa9-4b72-4548-b854-5be5f18a6f1a";
const OAKENFORM: &str = "mtg:b254fefb-11d2-4369-ae5c-0c3bd48ae580";
const PLEDGE: &str = "mtg:63604320-68de-415e-b1f9-dd0f85c5d8a3";
const ANTHEM: &str = "mtg:e3886fe8-9b76-4613-8891-4ec74657c087";

struct Fixture<'p> {
    battle: BattleState<'p>,
    priority: Priority<TargetedSpell>,
    field: ZoneId,
    a_grave: ZoneId,
    b_grave: ZoneId,
    baloth: EntityRef,
    other_aura: EntityRef,
    pledge: EntityRef,
    first_slash: EntityRef,
    second_slash: EntityRef,
    disenchant: EntityRef,
    timestamp: u64,
    static_effects: Vec<StaticEffect<'p>>,
    anthem_scenario: Option<(EntityRef, EntityRef)>,
}

impl<'p> Fixture<'p> {
    fn new(pack: &'p ArchivedGamePack, with_anthem: bool, other_aura: &str) -> Self {
        let mut world = WorldState::new(2).unwrap();
        let field = add_zone(&mut world, pack, "battlefield", None);
        let _ = add_zone(&mut world, pack, "stack", None);
        let a_grave = add_zone(&mut world, pack, "graveyard", Some(A));
        let b_grave = add_zone(&mut world, pack, "graveyard", Some(B));
        let a_hand = add_zone(&mut world, pack, "hand", Some(A));
        let b_hand = add_zone(&mut world, pack, "hand", Some(B));
        let baloth = add(&mut world, pack, BALOTH, B, field);
        let other_aura = add(&mut world, pack, other_aura, A, a_hand);
        let pledge = add(&mut world, pack, PLEDGE, A, a_hand);
        let first_slash = add(&mut world, pack, SLASH, A, a_hand);
        let second_slash = add(&mut world, pack, SLASH, A, a_hand);
        let disenchant = add(&mut world, pack, DISENCHANT, B, b_hand);
        let mut static_effects = Vec::new();
        let anthem_scenario = with_anthem.then(|| {
            let other_baloth = add(&mut world, pack, BALOTH, B, field);
            let anthem = add(&mut world, pack, ANTHEM, B, field);
            let definition = world.resolve_entity(anthem).unwrap().definition;
            let span = &pack.cards[definition.0 as usize].slots;
            let start = span.start.to_native();
            let slots: Vec<_> = (start..start + span.len.to_native())
                .filter(|&slot| {
                    matches!(
                        pack.bytecode.slots[slot as usize].kind,
                        ArchivedSlotKind::StaticAbility
                    )
                })
                .collect();
            assert_eq!(slots.len(), 1);
            let layers = Layers::from_pack(pack).unwrap();
            static_effects.push(layers.static_effect(anthem, definition, 0, &slots).unwrap());
            (other_baloth, anthem)
        });
        let mut fixture = Self {
            battle: BattleState::new(pack, world).unwrap(),
            priority: Priority::new(2, A).unwrap(),
            field,
            a_grave,
            b_grave,
            baloth,
            other_aura,
            pledge,
            first_slash,
            second_slash,
            disenchant,
            timestamp: 0,
            static_effects,
            anthem_scenario,
        };
        assert!(fixture.sba().is_empty());
        fixture
    }

    fn cast(&mut self, actor: SeatId, spell: EntityRef, target: EntityRef) -> TargetedSpell {
        assert_eq!(self.priority.state(), State::Priority(actor));
        let spell = self
            .battle
            .put_on_stack(actor, spell, target, effects(&self.static_effects))
            .unwrap();
        self.priority.act(actor, Action::Cast(spell)).unwrap();
        assert!(self.sba().is_empty());
        spell
    }

    fn resolve_top(&mut self, first_to_pass: SeatId) -> Resolution {
        let Pass::NextPlayer(next) = self.priority.pass(first_to_pass).unwrap() else {
            panic!("expected another priority holder");
        };
        let Pass::Resolve(id) = self.priority.pass(next).unwrap() else {
            panic!("expected the top spell to resolve");
        };
        let spell = self.priority.resolving().unwrap().value;
        self.timestamp += 1;
        let event = self
            .battle
            .resolve(spell, self.timestamp, effects(&self.static_effects))
            .unwrap();
        self.priority.finish_resolution(id).unwrap();
        assert_eq!(self.priority.state(), State::CheckStateBasedActions);
        event
    }

    fn sba(&mut self) -> Vec<StateChange> {
        assert_eq!(self.priority.state(), State::CheckStateBasedActions);
        let events = self
            .battle
            .check_state_based_actions(effects(&self.static_effects))
            .unwrap();
        self.priority
            .state_based_actions_checked(!events.is_empty())
            .unwrap();
        events
    }

    fn stats(&self, entity: EntityRef) -> (i32, i32) {
        let view = self.battle.view(effects(&self.static_effects)).unwrap();
        let object = view.object(entity).unwrap();
        (object.power.unwrap(), object.toughness.unwrap())
    }

    fn apply_aura(&mut self, spell: EntityRef, expected: i32) -> EntityRef {
        let stacked = self.cast(A, spell, self.baloth);
        let Resolution::AuraEntered { aura, attached_to } = self.resolve_top(A) else {
            panic!("expected an attached Aura");
        };
        assert_eq!(aura.previous, stacked.object());
        assert_ne!(aura.current, stacked.object());
        assert_eq!(aura.to, self.field);
        assert_eq!(attached_to, self.baloth);
        assert_eq!(self.battle.attachment(aura.current), Some(self.baloth));
        assert_eq!(self.stats(self.baloth), (expected, expected));
        assert!(self.sba().is_empty());
        aura.current
    }

    fn slash(&mut self, spell: EntityRef) {
        self.slash_targeting(spell, self.baloth);
    }

    fn slash_targeting(&mut self, spell: EntityRef, creature: EntityRef) {
        self.cast(A, spell, creature);
        assert!(matches!(
            self.resolve_top(A),
            Resolution::DamageMarked { target, amount: 4, .. } if target == creature
        ));
    }
}

fn effects<'a, 'p>(static_effects: &'a [StaticEffect<'p>]) -> Effects<'a, 'p> {
    Effects {
        static_effects,
        ..Effects::default()
    }
}

fn add_zone(
    world: &mut WorldState,
    pack: &ArchivedGamePack,
    name: &str,
    owner: Option<SeatId>,
) -> ZoneId {
    let kind = pack
        .schema
        .symbols
        .iter()
        .find(|symbol| {
            pack.strings[symbol.kind.to_native() as usize].as_str() == "zone"
                && pack.strings[symbol.name.to_native() as usize].as_str() == name
        })
        .unwrap()
        .id
        .to_native() as u8;
    world
        .add_zone(ZoneSpec {
            kind,
            owner,
            visible_to: if name == "hand" {
                SeatMask::one(owner.unwrap())
            } else {
                BOTH
            },
        })
        .unwrap()
}

fn add(
    world: &mut WorldState,
    pack: &ArchivedGamePack,
    code: &str,
    owner: SeatId,
    zone: ZoneId,
) -> EntityRef {
    let definition = CardDefId(
        pack.cards
            .iter()
            .position(|card| pack.strings[card.card_id.to_native() as usize].as_str() == code)
            .unwrap() as u32,
    );
    let slot = world.members(zone).unwrap().len() as u16;
    let id = world
        .add_entity(
            EntityState {
                definition,
                owner,
                controller: owner,
                ..EntityState::default()
            },
            Location { zone, slot },
        )
        .unwrap();
    world.bind_entity(id).unwrap()
}

fn lethal_after_disenchant(pack: &ArchivedGamePack, aura: &str, boosted: i32) {
    let mut game = Fixture::new(pack, false, aura);
    let attachment = game.apply_aura(game.other_aura, boosted);
    game.slash(game.first_slash);
    assert!(game.sba().is_empty());
    assert_eq!(game.battle.damage_marked(game.baloth), 4);
    assert_eq!(game.priority.pass(A).unwrap(), Pass::NextPlayer(B));
    game.cast(B, game.disenchant, attachment);
    let Resolution::Destroyed { destroyed, .. } = game.resolve_top(B) else {
        panic!("Disenchant must destroy the Aura");
    };
    assert_eq!(destroyed.previous, attachment);
    assert_eq!(destroyed.to, game.a_grave);
    assert_eq!(game.stats(game.baloth), (4, 4));
    assert_eq!(game.battle.damage_marked(game.baloth), 4);
    let wave = game.sba();
    assert_eq!(wave.len(), 1);
    assert_eq!(wave[0].reason, StateAction::LethalDamage);
    assert_eq!(wave[0].movement.previous, game.baloth);
    assert_eq!(wave[0].movement.to, game.b_grave);
    assert_eq!(game.battle.damage_marked(wave[0].movement.current), 0);
    assert!(game.sba().is_empty());
    assert_eq!(game.priority.state(), State::Priority(A));
}

fn separate_waves(pack: &ArchivedGamePack) {
    let mut game = Fixture::new(pack, false, PLEDGE);
    let pledge = game.apply_aura(game.pledge, 6);
    game.slash(game.first_slash);
    assert!(game.sba().is_empty());
    game.slash(game.second_slash);
    assert_eq!(game.battle.damage_marked(game.baloth), 8);
    let wave = game.sba();
    assert_eq!(wave.len(), 1);
    assert_eq!(wave[0].reason, StateAction::LethalDamage);
    assert_eq!(wave[0].movement.previous, game.baloth);
    assert_eq!(
        game.battle.world().locate(pledge.entity).unwrap().zone,
        game.field
    );
    assert_eq!(game.battle.attachment(pledge), None);
    assert_eq!(game.priority.state(), State::CheckStateBasedActions);
    let wave = game.sba();
    assert_eq!(wave.len(), 1);
    assert_eq!(wave[0].reason, StateAction::IllegalAuraAttachment);
    assert_eq!(wave[0].movement.previous, pledge);
    assert_eq!(wave[0].movement.to, game.a_grave);
    assert!(game.sba().is_empty());
}

fn aura_loses_its_target(pack: &ArchivedGamePack, aura: &str) {
    let mut game = Fixture::new(pack, false, aura);
    let pledge = game.apply_aura(game.pledge, 6);
    game.slash(game.first_slash);
    assert!(game.sba().is_empty());
    let waiting = game.cast(A, game.other_aura, game.baloth);
    assert_eq!(game.priority.pass(A).unwrap(), Pass::NextPlayer(B));
    game.cast(B, game.disenchant, pledge);
    assert!(matches!(game.resolve_top(B), Resolution::Destroyed { .. }));
    assert_eq!(game.sba()[0].reason, StateAction::LethalDamage);
    assert!(game.sba().is_empty());
    let Resolution::IllegalTarget { spell } = game.resolve_top(A) else {
        panic!("the Aura's chosen target left the battlefield");
    };
    assert_eq!(spell.previous, waiting.object());
    assert_eq!(spell.to, game.a_grave);
    assert_eq!(game.battle.attachment(spell.current), None);
    assert!(game.sba().is_empty());
}

fn simultaneous_wave(pack: &ArchivedGamePack) {
    let mut game = Fixture::new(pack, true, PLEDGE);
    let (second_baloth, anthem) = game.anthem_scenario.unwrap();
    game.slash(game.first_slash);
    assert!(game.sba().is_empty());
    game.slash_targeting(game.second_slash, second_baloth);
    assert!(game.sba().is_empty());
    assert_eq!(game.priority.pass(A).unwrap(), Pass::NextPlayer(B));
    game.cast(B, game.disenchant, anthem);
    assert!(matches!(game.resolve_top(B), Resolution::Destroyed { .. }));
    let wave = game.sba();
    assert_eq!(
        wave.iter()
            .map(|event| event.movement.previous)
            .collect::<Vec<_>>(),
        [game.baloth, second_baloth],
    );
    assert!(wave.iter().all(|event| {
        event.reason == StateAction::LethalDamage && event.movement.to == game.b_grave
    }));
    assert!(game.sba().is_empty());
}

fn main() {
    let mut args = env::args_os().skip(1);
    let file = args
        .next()
        .expect("usage: archived_state_based MTG_AURA_PACK [--oakenform]");
    let (aura, boosted) = match args.next() {
        None => (PLEDGE, 6),
        Some(flag) if flag == "--oakenform" => (OAKENFORM, 7),
        Some(_) => panic!("the supported supplemental Aura is Oakenform"),
    };
    assert!(args.next().is_none());
    let bytes = fs::read(file).unwrap();
    let pack = read_pack(&bytes).unwrap();
    assert_eq!(pack.header.game_id, "mtg");
    assert_eq!(
        pack.header.snapshot_id,
        "081277144281559e6c53594cc75e34380376b68e2e9a1bb760872a82ba3c80fc"
    );
    lethal_after_disenchant(pack.body, aura, boosted);
    separate_waves(pack.body);
    aura_loses_its_target(pack.body, aura);
    simultaneous_wave(pack.body);
    canonical::humility_and_pledge(pack.body);
    alternative::free_legate(pack.body);
    println!(
        "Actual Aura entry, lost target, and consecutive SBA waves passed. Destroying Glorious Anthem also removed both marked Baloths in one simultaneous wave."
    );
}
