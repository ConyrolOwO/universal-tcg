//! Extra default unit destinations with their signed V136 entry effects.

use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CompletedPlayFilter, Effect, EventFilter, ExtraPlayDestination, PlayGrant, PlaySpec,
        TriggerCapture,
    },
    expr::{EntityExpr, FilterExpr, PlayerExpr},
};

use super::{LegacySlot, Unsupported, predict::lower_predict};

#[derive(Clone, Copy)]
enum Entry {
    Open,
    OccupiedEnemy,
    OpenWithVision,
}

struct Pin {
    card: &'static str,
    revision: &'static str,
    source: &'static str,
    program: &'static str,
    metadata: &'static str,
    gameplay: &'static str,
    entry: Entry,
}

const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:sneaky-deckhand",
        revision: "5f2c6be038708d8ac32a517d7b76ea77f4db897dc0c2466ece9f448e9cdf97bf",
        source: "0ede37d423d7644a27f9a96adcab757937c526df5400d0de4c873a31acdbebe6",
        program: "d0fffe79650c8321546170510915941ff42cd1da97e2e1d10a594e37e5a8f28e",
        metadata: "7cbd817c074f97997bfc7943669ab050984487d87a2fa9c284c8a1f458f39b57",
        gameplay: "af2b180b513584611694449bd2e59a7566b2c6deb3049f2e7419f2939838120f",
        entry: Entry::Open,
    },
    Pin {
        card: "riftbound:dauntless-vanguard",
        revision: "1d85f337754066ea21dd6d3781c199ff658d4b50a1691f0e61a262159d481325",
        source: "995311d5b450cb60aad61ed9e8e95a81943458581bdd88149df2ea7468452944",
        program: "d0fffe79650c8321546170510915941ff42cd1da97e2e1d10a594e37e5a8f28e",
        metadata: "7d2706712f959d5ac23050873efdb0c4dc5f3b72d516657a7999e69994cb5b62",
        gameplay: "f4ff92d2f422e1db42792b77d7c669e411b4eb16ab9b71a0312cb86b62c392d3",
        entry: Entry::OccupiedEnemy,
    },
    Pin {
        card: "riftbound:deadbloom-predator",
        revision: "f69e9edb65b8a7d53e1d15dfd4e497955ff45a40be0bd23210af7834270d0c35",
        source: "b8770eae216a57f3ae240b6c3eeb63a7549c78be20f51b1dcdf83aa297c730dc",
        program: "68f7d31fa95a151858180c436983bf868298737fbfaf6fb026ae12a8b1eae314",
        metadata: "26dc39bd7ed9e743b534c2747b69ac6184d782c7ef67230a1e49a83f8411cbf4",
        gameplay: "5c5dfcf9f17617a4dec018be9e46a5947314e03abdd1f2a4604ec8308de4b283",
        entry: Entry::OccupiedEnemy,
    },
    Pin {
        card: "riftbound:sai-scout",
        revision: "1530bb9522477c98743f0277cd30cdeb42d32cb509d0abcb28d55fa7376b5289",
        source: "7a8443a2ba07f2e458436a2665969b0497213bd7baebc9f30c3a15c0b6db25b3",
        program: "37c19d0a3a8d76247e8db300a25d0bfd02d07dfac0a7a74d7ff33f9c54ba319b",
        metadata: "b66d92d6c7f8ee7c9d45e7ea290cd80f492aaed5490a8a084e0b7c2c90b39609",
        gameplay: "2fbc196fcaa2fbce3de0ce7c32e1999ed265b54e60b3e7483bfb8dfa7524f6c0",
        entry: Entry::OpenWithVision,
    },
];

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(pin) = PINS
        .iter()
        .find(|pin| pin.card == slot.card_id && slot.slot == "rules")
    else {
        return Ok(false);
    };
    if slot.status != "executable"
        || slot.revision_id != pin.revision
        || slot.program_sha256.as_deref() != Some(pin.program)
        || !matches_digest(slot.source_text.as_bytes(), pin.source)
        || !matches_json_digest(&slot.instructions, pin.program)
        || !matches_json_digest(&slot.metadata, pin.metadata)
        || !matches_json_digest(gameplay, pin.gameplay)
        || card.play.is_some()
    {
        return Err(Unsupported::new(
            "unit_deployment",
            "the complete signed slot, gameplay, or default route changed",
        ));
    }

    let zone_kind = "battlefield".into();
    let card_type = "unit".into();
    let destination = match pin.entry {
        Entry::Open | Entry::OpenWithVision => ExtraPlayDestination::UncontrolledWithout {
            zone_kind,
            card_type,
        },
        Entry::OccupiedEnemy => ExtraPlayDestination::OpponentWith {
            zone_kind,
            card_type,
        },
    };
    card.play = Some(PlaySpec {
        default: Some(PlayGrant {
            id: None,
            origin_zones: vec!["hand".into(), "champion".into()],
            target_filter: None,
            timing: Default::default(),
            cost_override: Default::default(),
            condition: None,
            exit_replacement: None,
            duration: Default::default(),
        }),
        extra_destination: Some(destination),
        ..PlaySpec::default()
    });
    if matches!(pin.entry, Entry::OpenWithVision) {
        let predict = json!({"rule":"riftbound.predict", "player":"actor"});
        card.effects.push(Effect::Triggered {
            id: "rules-vision".into(),
            active_zones: vec!["base".into(), "battlefield".into()],
            event: Box::new(EventFilter {
                event: "completed_play_before_observers".into(),
                player: Some(PlayerExpr::Actor {}),
                subject: Some(FilterExpr::Entity {
                    entity: EntityExpr::SelfEntity {},
                }),
                from: None,
                to: None,
                condition: None,
                require_last_timing: false,
                completed_play: Some(CompletedPlayFilter {
                    card_type: Some("unit".into()),
                    card_only: true,
                    ..Default::default()
                }),
            }),
            capture: TriggerCapture::Current,
            keyword: Some("Vision".into()),
            optional: false,
            chooser: None,
            finalization_cost: None,
            player_target: None,
            zone_target: None,
            targets: vec![],
            condition: None,
            usage_limit: None,
            body: vec![lower_predict(
                predict.as_object().expect("fixed Vision rule"),
            )?],
        });
    }
    Ok(true)
}

fn matches_json_digest(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}
