//! 强类型牌效源码及其 YAML/JSON Schema 入口。

pub mod declarations;
pub mod expr;
pub mod instructions;
pub mod validation;

use schemars::{JsonSchema, generate::SchemaSettings};
use serde::{Deserialize, Serialize};

use self::declarations::{Effect, PlaySpec, Replacement, StaticAbility, Subroutine};

/// 单张玩法卡的四段式行为定义。
#[derive(Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CardBehaviorIR {
    /// 快照内的稳定玩法身份。
    pub card: String,
    /// 正常或替代打出路径。基础数值由快照提供。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub play: Option<PlaySpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub static_abilities: Vec<StaticAbility>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub replacements: Vec<Replacement>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub effects: Vec<Effect>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subroutines: Vec<Subroutine>,
}

/// 解析单份 YAML 牌效源码。
pub fn parse_card_behavior(yaml: &str) -> Result<CardBehaviorIR, serde_saphyr::Error> {
    serde_saphyr::from_str(yaml)
}

/// 生成与编译器反序列化规则一致的 JSON Schema 2020-12。
pub fn card_behavior_schema() -> schemars::Schema {
    SchemaSettings::draft2020_12()
        .into_generator()
        .into_root_schema_for::<CardBehaviorIR>()
}
