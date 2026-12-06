//! Frozen Empower profiles with multiple continuous components or event bodies.

use crate::ir::declarations::{EventFilter, TriggerCapture};

use super::*;

pub(super) const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:brutal-hunter",
        revision: "9b2de0d5ee5605f568be2b0d27ee7f0823d89005b31119b8b6e67c47479d651e",
        source: "16a06c08753a069e794a240338bfd78d601a9d80c3991affa274ab4810cea783",
        program: "5a89d98f09b4e5d7566ca6924aef93873ef479ac55dc31eee5169a5b60c11157",
        metadata: "5c7cdbe07392ed8b4c66163fde865ce5383f43ac8a056eab9c101881965dd5ec",
        gameplay: "2cb5da73c50c95ef9fc9a2ca2e164bb6a6515ced7dbdea320842a7808fcfbf88",
    },
    Pin {
        card: "riftbound:covert-informant",
        revision: "f16017c24c3275c4b42c278982df2eb811354a9765628fdda7094d6121dd2b18",
        source: "0a574eac4a80da280b1a4374755bf33c5467a9fa22188d7753f59feaeb1efec9",
        program: "895670b7d1ddb6102c3598b104546f4db5c99c8d0f3582e71fe8c9886705b97c",
        metadata: "13c02f5ce04c7d02b7846fe27aaa79aa99f89d63195c4859db4bece7e1bdd2a4",
        gameplay: "051da8e471c5982b9933f71ac071da36c9e783309d45dbd3ca42fcf05f471ccb",
    },
    Pin {
        card: "riftbound:kinkou-lifeblade",
        revision: "a9466eece0ec5e847dda4c3c934d328edf974c5a49eb47406469758e7fa40c3a",
        source: "af9c0bcffa7f123972001096f22f6a317e59c5f468cce108e22e01643a8a0979",
        program: "eb48b8f4ed5ebec810589c273a1509dd76517855120790b5899ea9186f24f74d",
        metadata: "0eb6407004038ba263ef10d2ce09650da259d753194ae37ff271b1161a69c233",
        gameplay: "a7604cd9601ccc2e6afc941c7d420f0a2dc23db3edde74de00cf48dfa22b5b3d",
    },
    Pin {
        card: "riftbound:nasus-ascended",
        revision: "c7d9e67c93f434c16acaffb0214f67c2ea3f04e6ac4a73bacbd9ae40a2083beb",
        source: "d3913f2cf5b2a9da63ea573e9988dc33ac26962853b64ee6c6875b32d911cf5d",
        program: "57eaf2d9db32496735407b89c006f9c309064f95a6d119decf116745c7052929",
        metadata: "670986a509936e3b9ee5c36b80222f6f4e1461653a57aaf35c7411730ceb4398",
        gameplay: "76baf771e928308a6684b13ac9103af0b8fd5e80cd147e644edf61f3ffb4f4ae",
    },
    Pin {
        card: "riftbound:serene-ascetic",
        revision: "8bae50c1bf7471d043b5f58d645b7cf9ab880547de153d1f58ba985bf91240c7",
        source: "d123ed30c300ba10a72987b377d0e8e77d68e6491684943d15798b90aad8ce96",
        program: "815be4bf165590272ce1e2e423f5e900f4351ab7e4502af51be25234c715c2f1",
        metadata: "f546c7c3b1e08cb3d18a50509b183bb9a85bdb4f780d275ca713d2da5f3c2cad",
        gameplay: "09520bdfe50cdd64f82ac3e0d37882e415b535b925406d88a9270b365b9c1f78",
    },
    Pin {
        card: "riftbound:shadow-fiend",
        revision: "24926b9b15121e2afc3c642eea0d7a79cf2ad7c61f7973ad53828b8d44c7bf6b",
        source: "b7a79152f20153049f3f003a1ae1502f8cf13c2d3cf649fdff43eb54a6b152e3",
        program: "62a1f526e769fa605be92ce5916ea55cbd9e1a0ca70d761bc6f46e006a068c7b",
        metadata: "d962b42486ccc12f7ed3ce6c801ecab96424b3ff3f07ab9172d6991b220c7ad0",
        gameplay: "0e9da919a1427da234f3d8c65fe7b044ab09444fdfa75f240160a59213facfe7",
    },
    Pin {
        card: "riftbound:solari-sunhawk",
        revision: "a1eb4ad4de216bac8aef3fe095f16b1bc6f459d16c7cba3fbe1fdaccffdb942d",
        source: "b453b5bca728f05a985c47c5934b610b70b4ed2d6e32c65e8a150891421c4784",
        program: "6fe4294a50b158fc03b29418396d44aa89d58456f1b62806330e960093d5355a",
        metadata: "7939efc2cab888417011c2eb44773560c54a2ae3f226564a1c3430b3c6f458e8",
        gameplay: "7607cb978922491286006dcb9320b157d73e535cc2434199d0b8988147b8b782",
    },
    Pin {
        card: "riftbound:steel-paws",
        revision: "5952b482f8723df478cebd9524af67145f428655477d0c8aa58138d9ba705817",
        source: "21ed0f1c3e8cde1abc2986c36cba75bf7309b9c6734bb9b61d03a61f3ebd1d32",
        program: "fd9cb879595309542b89a1689b7f127a3ad401a73262decb7133ec76271955ef",
        metadata: "cd7f781f0582b1328aff8a39f072c0b4d39bf7ca4c0eb76f4e0543ec3d16932e",
        gameplay: "3f01a1823e6a604879f8b2cba080ac272f68f96d30ada0bbedfb663dc3ab7f4f",
    },
];

pub(super) fn mentions(card: &str) -> &'static [&'static str] {
    match card {
        "riftbound:brutal-hunter" | "riftbound:kinkou-lifeblade" => &["Empowered", "Ganking"],
        "riftbound:serene-ascetic" => &["Empowered", "Deflect", "Shield"],
        "riftbound:shadow-fiend" => &["Empowered", "Assault"],
        "riftbound:solari-sunhawk" => &["Empowered", "Deflect"],
        _ => &["Empowered"],
    }
}

pub(super) fn payments(card: &str) -> Option<Vec<Cost>> {
    let (amount, fury) = match card {
        "riftbound:brutal-hunter" | "riftbound:covert-informant" | "riftbound:serene-ascetic" => {
            (3, false)
        }
        "riftbound:kinkou-lifeblade" | "riftbound:solari-sunhawk" => (2, false),
        "riftbound:shadow-fiend" => (2, true),
        "riftbound:steel-paws" => (7, false),
        "riftbound:nasus-ascended" => (8, false),
        _ => return None,
    };
    let mut costs = vec![energy(constant(amount))];
    if fury {
        costs.push(Cost::Resource {
            payer: None,
            resource: "power_fury".into(),
            amount: constant(1),
        });
    }
    Some(costs)
}

pub(super) fn continuous(card: &str) -> Vec<StaticAbility> {
    let (stat, keywords) = match card {
        "riftbound:brutal-hunter" => (2, vec![unnumbered("Ganking")]),
        "riftbound:kinkou-lifeblade" => (1, vec![unnumbered("Ganking")]),
        "riftbound:serene-ascetic" => (0, vec![keyword("Deflect", 1), keyword("Shield", 3)]),
        "riftbound:shadow-fiend" => (0, vec![keyword("Assault", 3)]),
        "riftbound:solari-sunhawk" => (1, vec![keyword("Deflect", 2)]),
        "riftbound:steel-paws" => (7, vec![]),
        _ => return vec![],
    };
    let mut abilities = Vec::new();
    if stat > 0 {
        abilities.push(continuous_layer("add_might", vec![might(constant(stat))]));
    }
    if !keywords.is_empty() {
        abilities.push(continuous_layer("keywords", keywords));
    }
    abilities
}

fn unnumbered(name: &str) -> Modifier {
    Modifier::AddKeyword {
        keyword: name.into(),
        argument: None,
    }
}

fn continuous_layer(layer: &str, modifiers: Vec<Modifier>) -> StaticAbility {
    StaticAbility {
        id: format!("rules-empowered-{layer}"),
        active_zones: board_zones(),
        filter: source(),
        condition: Some(empowered(true)),
        layer: layer.into(),
        modifiers,
    }
}

pub(super) fn trigger(card: &str) -> Option<Effect> {
    let actor = PlayerExpr::Actor {};
    let (event, intent, zones) = match card {
        "riftbound:covert-informant" => (
            "move",
            Intent::Draw {
                player: actor,
                count: constant(1),
            },
            board_zones(),
        ),
        "riftbound:nasus-ascended" => (
            "conquer",
            Intent::AwardPoints {
                player: actor,
                count: constant(1),
            },
            vec!["battlefield".into()],
        ),
        _ => return None,
    };
    Some(Effect::Triggered {
        player_target: None,
        zone_target: None,
        id: format!("rules-empowered-{event}"),
        active_zones: zones,
        event: Box::new(EventFilter {
            event: event.into(),
            player: None,
            subject: Some(source()),
            from: None,
            to: None,
            condition: Some(empowered(true)),
            require_last_timing: false,
            completed_play: None,
        }),
        capture: TriggerCapture::Current,
        keyword: None,
        optional: false,
        chooser: None,
        finalization_cost: None,
        targets: vec![],
        condition: None,
        usage_limit: None,
        body: vec![emit(intent)],
    })
}
