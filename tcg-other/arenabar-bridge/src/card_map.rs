//! V136 的 card_id 随包加载，CardDefId 只在该包中有效。内核包没有印刷号。
//! card_map/printings.tsv 由只读 tcg_catalog.sqlite3 导出，UTF-8，无标题，两列以 TAB 分隔。
//! 仅取一对一印刷映射，不截掉异画字母或星号。复查 SQL 如下。
//! ```sql
//! SELECT upper(p.short_code) AS code, min(c.card_id) AS card_id
//! FROM printings p JOIN printing_faces f USING(printing_id) JOIN cards c USING(card_key)
//! WHERE p.game_id='riftbound' AND substr(p.short_code,1,3) IN ('OGN','OGS','SFD','UNL','RAD','VEN')
//!   AND (p.short_code GLOB '???-[0-9]*' OR p.short_code GLOB '???-SP[0-9]*')
//! GROUP BY upper(p.short_code)
//! HAVING count(DISTINCT c.card_id)=1
//! ORDER BY code
//! ```

use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::Path,
};

use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::Value;
use tcg_pack::{ArchivedGamePack, CardDefId};

/// 双城之战简中特典，核对 https://openrift.app/promos/SC 与
/// https://rifttcg.app/cn/series/arcane-box-set/ 的 ARC Box Set。
const ARC: &[(&str, &str)] = &[
    ("ARC-001", "riftbound:vi-destructive"),
    ("ARC-002", "riftbound:caitlyn-patrolling"),
    ("ARC-003", "riftbound:heimerdinger-inventor"),
    ("ARC-004", "riftbound:warwick-hunter"),
    ("ARC-005", "riftbound:jinx-rebel"),
    ("ARC-006", "riftbound:viktor-leader"),
];

// 简中指示物的编号对应单个牌面。同一英文印刷的正反面可能对应多种指示物，
// 不能按英文 printing_faces 第一条推断。以简中 UI 目录和 indicatorSpawned 的
// payload.cardName / templateId 对照。例：OGN-273 的随从（祖安）使用同一随从定义。
const TOKENS: &[(&str, &str)] = &[
    ("OGN-271", "riftbound:recruit"),
    ("OGN-272", "riftbound:recruit"),
    ("OGN-273", "riftbound:recruit"),
    ("OGN-274", "riftbound:sprite"),
    ("SFD-T01", "riftbound:mech"),
    ("SFD-T02", "riftbound:sand-soldier"),
    ("SFD-T03", "riftbound:gold"),
    ("UNL-T01", "riftbound:baron-pit"),
    ("UNL-T02", "riftbound:bird"),
    ("UNL-T03", "riftbound:brush"),
    ("UNL-T04", "riftbound:buff"),
    ("UNL-T05", "riftbound:gold"),
    ("UNL-T06", "riftbound:reflection"),
    ("UNL-T07", "riftbound:sprite"),
    ("UNL-T08", "riftbound:xp-tracker"),
    ("RAD-T01", "riftbound:bird"),
    ("RAD-T02", "riftbound:bomb"),
    ("RAD-T05", "riftbound:gold"),
    ("RAD-T07", "riftbound:recruit"),
    ("VEN-T01", "riftbound:empowered"),
    ("VEN-T03", "riftbound:mech"),
    ("VEN-T04", "riftbound:recruit"),
    ("VEN-T05", "riftbound:shadow-clone"),
    ("VEN-T06", "riftbound:tentacle"),
];

const RUNES: [(&str, &str); 6] = [
    ("red", "riftbound:fury-rune"),
    ("green", "riftbound:calm-rune"),
    ("blue", "riftbound:mind-rune"),
    ("orange", "riftbound:body-rune"),
    ("purple", "riftbound:chaos-rune"),
    ("yellow", "riftbound:order-rune"),
];

type Resolution = (CardDefId, &'static str);

pub struct CardMap {
    slugs: Vec<String>,
    codes: HashMap<String, Resolution>,
    runes: [Option<CardDefId>; 6],
}

#[derive(Default, Serialize)]
pub struct Audit {
    #[serde(skip)]
    pub physical: Vec<CardDefId>,
    pub sources: BTreeMap<String, usize>,
    pub unmapped: BTreeMap<String, usize>,
}

// 白名单约束可写入审计报告的 templateId，防止损坏的字段泄露其他标识。
fn normalize(raw: &str) -> Option<String> {
    let text = raw.trim();
    let short = match text.split_once('/') {
        Some((head, total)) if total.len() == 3 && total.bytes().all(|b| b.is_ascii_digit()) => {
            head
        }
        Some(_) => return None,
        None => text,
    };
    let (series, number) = short.split_once(['·', '•', '-'])?;
    let number = if number.starts_with('T') {
        number
            .strip_suffix("·SC")
            .or_else(|| number.strip_suffix("•SC"))
            .or_else(|| number.strip_suffix("-SC"))
            .unwrap_or(number)
    } else {
        number
    };
    if series.len() != 3
        || !series.bytes().all(|b| b.is_ascii_alphanumeric())
        || !(3..=5).contains(&number.len())
        || !number
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'*')
        || !number.bytes().any(|b| b.is_ascii_digit())
    {
        return None;
    }
    let mut code = String::with_capacity(short.len());
    code.push_str(series);
    code.push('-');
    code.push_str(number);
    code.make_ascii_uppercase();
    Some(code)
}

impl CardMap {
    pub fn new(pack: &ArchivedGamePack, catalog: Option<&Path>) -> Result<Self> {
        let slugs = pack
            .cards
            .iter()
            .map(|c| {
                let key = c.card_id.to_native() as usize;
                Ok(pack
                    .strings
                    .get(key)
                    .context("invalid card_id in pack")?
                    .as_str()
                    .to_owned())
            })
            .collect::<Result<Vec<_>>>()?;
        let ui = catalog
            .map(|path| -> Result<Value> { Ok(serde_json::from_slice(&fs::read(path)?)?) })
            .transpose()?;
        Self::index(slugs, ui.as_ref())
    }

    fn index(slugs: Vec<String>, ui: Option<&Value>) -> Result<Self> {
        let ids: HashMap<_, _> = slugs
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), CardDefId(i as u32)))
            .collect();
        ensure!(ids.len() == slugs.len(), "duplicate card_id in pack");
        let runes = RUNES.map(|(_, slug)| ids.get(slug).copied());
        let mut codes = HashMap::<String, Resolution>::new();
        let mut bind = |code: &str, slug: &str, origin: &'static str| -> Result<()> {
            if let Some(&id) = ids.get(slug) {
                let key = normalize(code).context("invalid catalog printing_code")?;
                if let Some((old, _)) = codes.insert(key, (id, origin)) {
                    ensure!(old == id, "ambiguous printing_code {code}");
                }
            }
            Ok(())
        };

        for line in include_str!("card_map/printings.tsv").lines() {
            let (code, slug) = line.split_once('\t').context("invalid printing table")?;
            bind(code, slug, "printing_table")?;
        }
        for &(code, slug) in ARC {
            bind(code, slug, "arc_alias")?;
        }
        for &(code, slug) in TOKENS {
            bind(code, slug, "token_alias")?;
        }
        if let Some(ui) = ui {
            let cards = ui["cards"].as_object().context("catalog has no cards")?;
            for (slug, card) in cards {
                if let Some(code) = card["printing_code"].as_str() {
                    bind(code, slug, "ui_catalog")?;
                }
            }
        }
        Ok(Self {
            slugs,
            codes,
            runes,
        })
    }

    pub fn slug(&self, id: CardDefId) -> &str {
        &self.slugs[id.0 as usize]
    }

    /// 印刷号与符文颜色是两份独立证据，互相矛盾时拒绝映射。
    pub fn resolve(&self, card: &Value) -> Option<Resolution> {
        let code = normalize(card["templateId"].as_str()?)?;
        let color = card["color"].as_str();
        let number = &code[4..];
        if let Some(index) = number.strip_prefix("R0") {
            let (digit, suffix) = index.split_at_checked(1)?;
            if !matches!(suffix, "" | "A" | "B" | "C") {
                return None;
            }
            let n = digit.parse::<usize>().ok()?.checked_sub(1)?;
            let (expected, _) = RUNES.get(n)?;
            return (color? == *expected).then_some((self.runes[n]?, "rune_color"));
        }
        let found = *self.codes.get(&code)?;
        if let Some(color) = color
            && self.runes.contains(&Some(found.0))
        {
            let n = RUNES.iter().position(|&(name, _)| name == color)?;
            if self.runes[n] != Some(found.0) {
                return None;
            }
        }
        Some(found)
    }

    /// 初始牌表按物理副本计数。换备牌只改变它们所属的分区，不重复记账。
    pub fn audit(&self, initial: &Value) -> Audit {
        let mut audit = Audit::default();
        let Some(players) = initial["players"].as_object().filter(|p| p.len() == 2) else {
            audit.unmapped.insert("<invalid_players>".into(), 1);
            return audit;
        };
        for p in players.values() {
            let mut visit = |card: &Value| {
                if let Some((def, source)) = self.resolve(card) {
                    audit.physical.push(def);
                    if let Some(n) = audit.sources.get_mut(source) {
                        *n += 1;
                    } else {
                        audit.sources.insert(source.into(), 1);
                    }
                } else {
                    let raw = card["templateId"]
                        .as_str()
                        .filter(|s| normalize(s).is_some())
                        .unwrap_or("<invalid_template>");
                    *audit.unmapped.entry(raw.trim().into()).or_default() += 1;
                }
            };
            visit(&p["legendCard"]);
            visit(&p["heroSlot"]);
            for section in [
                "secondaryLegendCards",
                "battlefieldCards",
                "mainDeck",
                "hand",
                "runeDeck",
                "sideboard",
            ] {
                match p[section].as_array() {
                    Some(cards) => cards.iter().for_each(&mut visit),
                    None if matches!(section, "secondaryLegendCards" | "sideboard" | "hand") => (),
                    None => visit(&Value::Null),
                }
            }
        }
        audit
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn catalog_clashes_are_never_resolved_by_iteration_order() {
        let ui =
            json!({"cards":{"a":{"printing_code":"XYZ-001"},"b":{"printing_code":"XYZ·001/098"}}});
        assert!(CardMap::index(vec!["a".into(), "b".into()], Some(&ui)).is_err());
    }

    #[test]
    fn alternate_printings_and_unknowns_are_counted_per_copy() {
        let slugs = [
            "riftbound:baron-nashor",
            "riftbound:the-exile",
            "riftbound:rek-sai-breacher",
            "riftbound:ahri-confident",
            "riftbound:recruit",
            "riftbound:viktor-leader",
        ];
        let cards = CardMap::index(slugs.map(String::from).into(), None).unwrap();
        for (n, code) in [
            "UNL-238/219",
            "RAD·173",
            "SFD•029a/221",
            "RAD-SP1/005",
            "RAD·T07·SC",
            "ARC-006/006",
        ]
        .iter()
        .enumerate()
        {
            assert_eq!(
                cards.resolve(&json!({"templateId":code})).unwrap().0,
                CardDefId(n as u32)
            );
        }
        let player = json!({"legendCard":{"templateId":"RAD-173"},"heroSlot":{"templateId":"SFD-029a"},
            "battlefieldCards":[],"runeDeck":[],"mainDeck":[{"templateId":"XYZ-000"},{"templateId":"XYZ-000"}],
            "sideboard":[{"templateId":"untrusted text"}]});
        let audit = cards.audit(&json!({"players":{"a":player,"b":player}}));
        assert_eq!(audit.sources["printing_table"], 4);
        assert_eq!(audit.physical, [CardDefId(1), CardDefId(2)].repeat(2));
        assert_eq!(audit.unmapped["XYZ-000"], 4);
        assert_eq!(audit.unmapped["<invalid_template>"], 2);
    }

    #[test]
    fn only_verified_codes_and_pack_cards_are_accepted() {
        let ui =
            json!({"cards":{"a":{"printing_code":"XYZ-001/098"},"b":{"printing_code":"XYZ-002"}}});
        let cards =
            CardMap::index(vec!["a".into(), "riftbound:mind-rune".into()], Some(&ui)).unwrap();
        let resolve = |v: Value| cards.resolve(&v);
        assert_eq!(
            resolve(json!({"templateId":"xyz•001"})),
            Some((CardDefId(0), "ui_catalog"))
        );
        assert_eq!(resolve(json!({"templateId":"XYZ·001a"})), None);
        assert_eq!(resolve(json!({"templateId":"XYZ-002"})), None);
        assert_eq!(
            resolve(json!({"templateId":"XYZ-R03a","color":"blue"})),
            Some((CardDefId(1), "rune_color"))
        );
        assert_eq!(
            resolve(json!({"templateId":"XYZ-R03","color":"green"})),
            None
        );
        assert_eq!(
            resolve(json!({"templateId":"XYZ-R07","color":"blue"})),
            None
        );
    }
}
