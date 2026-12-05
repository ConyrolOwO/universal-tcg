mod mtg_ptcg;
mod riftbound_ygo_opcg;

use thiserror::Error;

use self::{
    mtg_ptcg::{migrate_mtg, migrate_ptcg, validate_mtg, validate_ptcg},
    riftbound_ygo_opcg::{
        migrate_opcg, migrate_riftbound, migrate_ygo, validate_opcg, validate_riftbound,
        validate_ygo,
    },
};

#[derive(Debug, Error)]
pub enum PayloadError {
    #[error("玩法 JSON 解析失败: {0}")]
    Json(#[from] serde_json::Error),
    #[error("玩法数据无效: {0}")]
    Invalid(String),
}

pub(super) struct CardInput<'a> {
    pub(super) name: &'a str,
    pub(super) rules_text: Option<&'a str>,
    pub(super) stats_json: &'a str,
    pub(super) effects_json: &'a str,
    pub(super) extension_json: &'a str,
}

pub(super) struct NormalizedCard {
    pub(super) layout: String,
    pub(super) payload: String,
    pub(super) faces: Vec<Face>,
}

pub(super) struct Face {
    pub(super) kind: String,
    pub(super) name: String,
    pub(super) rules_text: Option<String>,
}

pub(super) fn migrate_card(
    game_id: &str,
    input: CardInput<'_>,
) -> Result<NormalizedCard, PayloadError> {
    match game_id {
        "mtg" => migrate_mtg(input),
        "ptcg" => migrate_ptcg(input),
        "riftbound" => migrate_riftbound(input),
        "ygo" => migrate_ygo(input),
        "opcg" => migrate_opcg(input),
        game => Err(PayloadError::Invalid(format!("未知游戏 {game:?}"))),
    }
}

pub(super) fn validate_payload(
    game_id: &str,
    schema: &str,
    json: &str,
) -> Result<(), PayloadError> {
    if schema != format!("{game_id}.card.v2") {
        return Err(PayloadError::Invalid(format!(
            "游戏 {game_id:?} 的玩法模式版本无效: {schema}"
        )));
    }
    match game_id {
        "mtg" => validate_mtg(json),
        "ptcg" => validate_ptcg(json),
        "riftbound" => validate_riftbound(json),
        "ygo" => validate_ygo(json),
        "opcg" => validate_opcg(json),
        game => Err(PayloadError::Invalid(format!("未知游戏 {game:?}"))),
    }
}

pub(super) fn migrate_riftbound_revision(fields_json: &str) -> Result<String, PayloadError> {
    riftbound_ygo_opcg::migrate_riftbound_revision(fields_json)
}
