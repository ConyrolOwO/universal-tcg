//! Signed V136 abilities with an opponent declared before announcement.

use std::collections::BTreeMap;

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{CompletedPlayFilter, Effect, EventFilter, PlayerTargetSpec, TriggerCapture},
    expr::{BoolExpr, EntityExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr},
    instructions::{Instruction, Intent, RevealAudience, TokenDestination},
};

use super::{LegacySlot, Unsupported, require_token_template, token_composition::BIRD};

const SCUTTLE: &str = "riftbound:scuttle-crab";
const SUAVE: &str = "riftbound:suave-negotiator";
const ROOST: &str = "riftbound:walking-roost";
const OPPONENT: &str = "target_player";

struct Pin {
    card: &'static str,
    revision: &'static str,
    source: &'static str,
    program: &'static str,
    metadata: &'static str,
    gameplay: &'static str,
}

const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:scuttle-crab",
        revision: "3e922e29e62d7e96cc277fe2c17a344b73e186eed2f98bca00d7a7de2c377c63",
        source: "f7386c685d30b9e4b4e62269a5060abbcbe19f6c7cef3f0456186851d64eb5fa",
        program: "d9379dfacffc6da17e5f2f351969ca83ff697e959143a8700bb081d0cb5da3e1",
        metadata: "2b39c868379dea3121befefaad285a6bc0724375051b26ab18bd822453579606",
        gameplay: "2df3c36c980588c5afce9ce4b57700815c238f7f546376527d95f8452db68c8d",
    },
    Pin {
        card: "riftbound:suave-negotiator",
        revision: "298df5e67894112a2b409db8994945726628489f92d5f41102150de1b55a62e4",
        source: "ef033fa23c98d57181941ce73da6731f43fc90bd1868af0345d5a1576724b4f1",
        program: "dd3b3332834f636f1f21c1cdf4737c5f55c0491c14ac2c4c759e245a9527014e",
        metadata: "810de1bd9826ed16da7b1908b1f605bc1e06e8c40121c1b7bcea73b423da5bf4",
        gameplay: "9cb53e560b9bcbd0dc3ea04d8ab9cb1bbccbd71a5d3a8e0140470806d261d683",
    },
    Pin {
        card: "riftbound:walking-roost",
        revision: "c16846fa27355930b6fd9912b37da2708bb0b7fd080115074103c97f7aa2f3d4",
        source: "f6f5792a98178b26a75f1a607ba86afa5577a16e68f913741dfe1e57fd582730",
        program: "222118c4375e57a538ae50251855d53a249e60f330b72a90078768f40e7fbdda",
        metadata: "2a47289918c4e719cfed08d1b5549f34a503e06b93aa166f5ccd5e3f17cd1c31",
        gameplay: "0ead6a967c64871e880928c92a08c34f5fbb37f1542310ff5254fb7503ec0b47",
    },
];

fn verified(slot: &LegacySlot, gameplay: &Value, pin: &Pin) -> bool {
    slot.status == "executable"
        && slot.revision_id == pin.revision
        && slot.program_sha256.as_deref() == Some(pin.program)
        && matches_digest(slot.source_text.as_bytes(), pin.source)
        && matches_json_digest(&slot.instructions, pin.program)
        && matches_json_digest(&slot.metadata, pin.metadata)
        && matches_json_digest(gameplay, pin.gameplay)
}

fn matches_json_digest(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}

pub(super) fn verifies_intrinsic(slot: &LegacySlot, gameplay: &Value, name: &str) -> bool {
    name == "Deathknell"
        && slot.slot == "rules"
        && slot.card_id == SCUTTLE
        && PINS
            .iter()
            .any(|pin| pin.card == SCUTTLE && verified(slot, gameplay, pin))
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    templates: &BTreeMap<&str, Result<(), Unsupported>>,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(pin) = PINS
        .iter()
        .find(|pin| slot.slot == "rules" && slot.card_id == pin.card)
    else {
        return Ok(false);
    };
    if !verified(slot, gameplay, pin) {
        return Err(Unsupported::new(
            "ability.reviewed_player_targets",
            "the frozen play, chosen opponent, or effective card changed",
        ));
    }
    match pin.card {
        SCUTTLE => {
            card.effects.push(on_play(
                "rules-play-draw",
                None,
                vec![draw(PlayerExpr::Actor {})],
            ));
            card.effects.push(scuttle_deathknell());
        }
        SUAVE => card.effects.push(on_play(
            "rules-choose-opponent",
            Some(opponent_target()),
            suave_draw(),
        )),
        ROOST => {
            require_token_template(templates, BIRD)?;
            card.effects.push(on_play(
                "rules-choose-opponent",
                Some(opponent_target()),
                vec![emit(Intent::PlayUnitTokens {
                    player: opponent_input(),
                    token_card: BIRD.into(),
                    count: IntExpr::Constant { value: 1 },
                    destination: TokenDestination::ChooseLegal {},
                    ready: false,
                })],
            ));
        }
        _ => unreachable!("verified player-targeted profile"),
    }
    Ok(true)
}

fn opponent_target() -> PlayerTargetSpec {
    PlayerTargetSpec::Opponent {
        bind: OPPONENT.into(),
    }
}

fn opponent_input() -> PlayerExpr {
    PlayerExpr::Input {
        name: OPPONENT.into(),
    }
}

fn draw(player: PlayerExpr) -> Instruction {
    emit(Intent::Draw {
        player,
        count: IntExpr::Constant { value: 1 },
    })
}

fn suave_draw() -> Vec<Instruction> {
    // Draws remain separate so terminal deck exhaustion cancels the second draw.
    vec![Instruction::Branch {
        condition: Box::new(BoolExpr::IsActivePlayer {
            player: PlayerExpr::Actor {},
        }),
        then: vec![draw(PlayerExpr::Actor {}), draw(opponent_input())],
        otherwise: vec![draw(opponent_input()), draw(PlayerExpr::Actor {})],
    }]
}

fn scuttle_deathknell() -> Effect {
    let opponent = opponent_input();
    trigger(
        "rules-deathknell",
        own_event("unit_dies"),
        TriggerCapture::SourceLastKnown,
        Some("Deathknell".into()),
        Some(opponent_target()),
        vec![
            emit(Intent::RevealZoneForResolution {
                zone: ZoneExpr::Owned {
                    zone: "hand".into(),
                    owner: opponent.clone(),
                },
                audience: RevealAudience::All {},
            }),
            emit(Intent::GrantControlledZoneVisibilityUntilTurnEnd {
                zone: "concealed".into(),
                controller: opponent,
                viewer: PlayerExpr::Actor {},
            }),
            emit(Intent::AddResource {
                player: PlayerExpr::Actor {},
                resource: "experience".into(),
                count: IntExpr::Constant { value: 1 },
            }),
        ],
    )
}

fn on_play(id: &str, player_target: Option<PlayerTargetSpec>, body: Vec<Instruction>) -> Effect {
    trigger(
        id,
        EventFilter {
            player: Some(PlayerExpr::Actor {}),
            completed_play: Some(CompletedPlayFilter {
                card_type: Some("unit".into()),
                card_only: true,
                ..CompletedPlayFilter::default()
            }),
            ..own_event("completed_play_before_observers")
        },
        TriggerCapture::Current,
        None,
        player_target,
        body,
    )
}

fn own_event(event: &str) -> EventFilter {
    EventFilter {
        event: event.into(),
        player: None,
        subject: Some(FilterExpr::Entity {
            entity: EntityExpr::SelfEntity {},
        }),
        from: None,
        to: None,
        condition: None,
        require_last_timing: false,
        completed_play: None,
    }
}

fn trigger(
    id: &str,
    event: EventFilter,
    capture: TriggerCapture,
    keyword: Option<String>,
    player_target: Option<PlayerTargetSpec>,
    body: Vec<Instruction>,
) -> Effect {
    Effect::Triggered {
        id: id.into(),
        active_zones: vec!["base".into(), "battlefield".into()],
        event: Box::new(event),
        capture,
        keyword,
        optional: false,
        chooser: None,
        finalization_cost: None,
        targets: vec![],
        player_target,
        zone_target: None,
        condition: None,
        usage_limit: None,
        body,
    }
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}
