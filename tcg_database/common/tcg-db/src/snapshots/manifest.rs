use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SnapshotSpec {
    pub game_id: String,
    pub as_of: String,
    pub region: String,
    pub format_id: String,
    #[serde(default)]
    pub event: Option<String>,
    #[serde(default)]
    pub sources: Vec<Source>,
    pub selection: Selection,
    #[serde(default)]
    pub rules: Vec<Rule>,
    #[serde(default)]
    pub deck_constraints: Value,
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Source {
    Registry {
        source_key: String,
        revision_sha256: String,
    },
    Document {
        source_key: String,
        source_kind: String,
        title: String,
        url: String,
        effective_on: String,
        #[serde(default)]
        file: Option<Document>,
    },
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Document {
    pub sha256: String,
    pub byte_count: u64,
    pub media_type: String,
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Selection {
    LegacyCurrent,
    Catalog,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Status {
    Legal,
    #[serde(rename = "limited_1")]
    Limited1,
    #[serde(rename = "limited_2")]
    Limited2,
    Banned,
    NotLegal,
    Unreleased,
    Unknown,
}

impl Status {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Legal => "legal",
            Self::Limited1 => "limited_1",
            Self::Limited2 => "limited_2",
            Self::Banned => "banned",
            Self::NotLegal => "not_legal",
            Self::Unreleased => "unreleased",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Outcome {
    pub status: Status,
    #[serde(default)]
    pub copy_limit: Option<u16>,
}

impl Outcome {
    pub const UNKNOWN: Self = Self {
        status: Status::Unknown,
        copy_limit: None,
    };

    pub fn valid(self) -> bool {
        match self.status {
            Status::Legal => self.copy_limit != Some(0),
            Status::Limited1 => self.copy_limit == Some(1),
            Status::Limited2 => self.copy_limit == Some(2),
            Status::Banned | Status::NotLegal | Status::Unreleased => self.copy_limit == Some(0),
            Status::Unknown => self.copy_limit.is_none(),
        }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Rule {
    pub evidence: String,
    pub all: Vec<Condition>,
    pub outcome: Outcome,
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Condition {
    Current {
        status: Status,
    },
    Cards {
        ids: BTreeSet<String>,
    },
    SourceCards {
        ids: BTreeSet<String>,
    },
    Sets {
        ids: BTreeSet<String>,
    },
    Trait {
        category: String,
        values: BTreeSet<String>,
    },
    Provider {
        pointer: String,
        values: Vec<Value>,
    },
    Payload {
        pointer: String,
        values: Vec<Value>,
    },
}
