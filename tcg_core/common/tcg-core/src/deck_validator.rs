//! 从锁定规则包解析和校验跨模块构筑。

use std::collections::{BTreeMap, BTreeSet};

use tcg_pack::{
    ArchivedCellValue, ArchivedExprNode, ArchivedExprNodePool, ArchivedGamePack,
    ArchivedLegalityStatus, ArchivedOperandCell, ArchivedSpan, CardDefId, DeckSpec, LegalityStatus,
    PackView, PayloadTag,
};

/// 只能用于所记录的规则包身份。每个分区内按卡定义编号汇总并排序。
/// 校验覆盖该包声明并提供数据的条款。
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResolvedDeck {
    pub game_id: String,
    pub snapshot_id: String,
    pub pack_content_sha256: [u8; 32],
    pub format: String,
    pub sections: BTreeMap<String, Vec<ResolvedDeckEntry>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResolvedDeckEntry {
    pub card: CardDefId,
    pub count: u16,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EntryLocation {
    pub section: String,
    pub entry: usize,
    pub card_id: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ConstraintOrigin {
    Format(String),
    Card(String),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DeckViolation {
    GameMismatch {
        deck: String,
        pack: String,
    },
    FormatMismatch {
        deck: String,
        pack: String,
    },
    MissingLockedFormat,
    MissingSectionRules,
    InvalidPackData {
        field: &'static str,
        index: Option<usize>,
    },
    UnknownSection {
        section: String,
    },
    SectionCountOverflow {
        section: String,
    },
    SectionCount {
        section: String,
        count: u16,
        min: u16,
        max: Option<u16>,
    },
    UnknownCard(EntryLocation),
    ZeroCount(EntryLocation),
    UnknownLegality(EntryLocation),
    CardNotLegal {
        entry: EntryLocation,
        status: LegalityStatus,
    },
    CopyLimitExceeded {
        name_key: String,
        count: u64,
        limit: u16,
        card_ids: Vec<String>,
    },
    UnsupportedConstraint(ConstraintOrigin),
    ConstraintViolation {
        origin: ConstraintOrigin,
        code: String,
        detail: String,
    },
}

/// 扩展校验器一次处理一项明确归档的赛制参数或已入选卡牌的例外规则。
pub enum ArchivedConstraint<'a> {
    Format {
        name: &'a str,
        value: &'a ArchivedCellValue,
    },
    Card {
        card: CardDefId,
        root: &'a ArchivedExprNode,
    },
}

impl ArchivedConstraint<'_> {
    /// 判断当前约束是否为指定名称且取值为 `true` 的赛制开关。
    #[inline]
    pub fn is_enabled_format(&self, expected: &str) -> bool {
        matches!(
            self,
            Self::Format {
                name,
                value: ArchivedCellValue::Bool(true),
            } if *name == expected
        )
    }
}

pub struct ConstraintContext<'a> {
    pub pack: &'a ArchivedGamePack,
    pub deck: &'a ResolvedDeck,
    pub constraint: ArchivedConstraint<'a>,
}

pub enum ConstraintDecision {
    Satisfied,
    Violation { code: String, detail: String },
    Unsupported,
}

#[derive(Clone, Copy)]
struct SectionLimits {
    min: u16,
    max: Option<u16>,
}

struct IndexedCard<'a> {
    card: CardDefId,
    name_key: &'a str,
    status: LegalityStatus,
    copy_limit: Option<u16>,
    exception: Option<&'a ArchivedExprNode>,
}

#[derive(Default)]
struct NameCopies<'a> {
    count: u64,
    limit: Option<u16>,
    card_ids: BTreeSet<&'a str>,
}

/// 离线回放可显式豁免禁卡，其他合法状态和附加约束始终按规则包裁决。
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum LegalityPolicy {
    #[default]
    Standard,
    AllowBanned,
}

/// 索引借用归档字符串。组牌界面可复用索引连续校验同一快照下的构筑。
pub struct DeckValidator<'a> {
    pack: &'a ArchivedGamePack,
    game_id: &'a str,
    snapshot_id: &'a str,
    pack_content_sha256: [u8; 32],
    format: &'a str,
    sections: BTreeMap<&'a str, SectionLimits>,
    cards: BTreeMap<&'a str, IndexedCard<'a>>,
    waived_copy_limit: Option<u16>,
    format_constraints: BTreeMap<&'a str, &'a ArchivedCellValue>,
}

/// 校验一个构筑。存在需要解释的归档额外规则时，请使用相同校验器的扩展入口。
pub fn validate_deck(
    deck: &DeckSpec,
    pack: &PackView<'_>,
) -> Result<ResolvedDeck, Vec<DeckViolation>> {
    DeckValidator::new(pack)
        .map_err(|violation| vec![violation])?
        .validate(deck)
}

impl<'a> DeckValidator<'a> {
    pub fn new(pack: &PackView<'a>) -> Result<Self, DeckViolation> {
        let body = pack.body;
        let format_id = body
            .legality
            .format
            .as_ref()
            .ok_or(DeckViolation::MissingLockedFormat)?;
        let format = pack_string(body, format_id.to_native(), "legality.format")?;
        let sections = section_rules(body)?;
        let cards = card_rules(body)?;
        let format_constraints = format_rules(body)?;
        Ok(Self {
            pack: body,
            game_id: pack.header.game_id,
            snapshot_id: pack.header.snapshot_id,
            pack_content_sha256: pack.header.content_sha256,
            format,
            sections,
            cards,
            waived_copy_limit: None,
            format_constraints,
        })
    }

    /// 禁卡的归档上限为零。豁免时恢复游戏指定的同名上限，包内如有更严的默认上限则取较小值。
    /// 此策略仅作用于返回的校验器，Standard 始终拒绝禁卡。
    pub fn with_policy(mut self, policy: LegalityPolicy, waived_copy_limit: u16) -> Self {
        self.waived_copy_limit = match policy {
            LegalityPolicy::Standard => None,
            LegalityPolicy::AllowBanned => Some(
                self.pack
                    .legality
                    .default_copy_limit
                    .as_ref()
                    .map_or(waived_copy_limit, |limit| {
                        limit.to_native().min(waived_copy_limit)
                    }),
            ),
        };
        self
    }

    pub fn validate(&self, deck: &DeckSpec) -> Result<ResolvedDeck, Vec<DeckViolation>> {
        self.validate_with(deck, |_| ConstraintDecision::Unsupported)
    }

    /// 内置规则通过后，以整数牌表执行所有显式归档的附加规则。
    pub fn validate_with(
        &self,
        deck: &DeckSpec,
        mut evaluate: impl FnMut(ConstraintContext<'_>) -> ConstraintDecision,
    ) -> Result<ResolvedDeck, Vec<DeckViolation>> {
        if deck.game_id != self.game_id {
            return Err(vec![DeckViolation::GameMismatch {
                deck: deck.game_id.clone(),
                pack: self.game_id.into(),
            }]);
        }
        if let Some(format) = &deck.target_format
            && format != self.format
        {
            return Err(vec![DeckViolation::FormatMismatch {
                deck: format.clone(),
                pack: self.format.into(),
            }]);
        }

        let mut violations = Vec::new();
        for section in deck.sections.keys() {
            if !self.sections.contains_key(section.as_str()) {
                violations.push(DeckViolation::UnknownSection {
                    section: section.clone(),
                });
            }
        }
        let mut resolved_sections = BTreeMap::new();
        let mut names = BTreeMap::<&str, NameCopies<'_>>::new();
        let mut exceptions = BTreeMap::new();
        for (&section, limits) in &self.sections {
            let entries = deck
                .sections
                .get(section)
                .map(Vec::as_slice)
                .unwrap_or_default();
            let Some(count) = entries
                .iter()
                .try_fold(0u16, |count, card| count.checked_add(u16::from(card.count)))
            else {
                violations.push(DeckViolation::SectionCountOverflow {
                    section: section.into(),
                });
                continue;
            };
            if count < limits.min || limits.max.is_some_and(|max| count > max) {
                violations.push(DeckViolation::SectionCount {
                    section: section.into(),
                    count,
                    min: limits.min,
                    max: limits.max,
                });
            }
            let mut cards = BTreeMap::<CardDefId, u16>::new();
            for (entry, line) in entries.iter().enumerate() {
                let location = || EntryLocation {
                    section: section.into(),
                    entry,
                    card_id: line.card_id.clone(),
                };
                if line.count == 0 {
                    violations.push(DeckViolation::ZeroCount(location()));
                    continue;
                }
                let Some(card) = self.cards.get(line.card_id.as_str()) else {
                    violations.push(DeckViolation::UnknownCard(location()));
                    continue;
                };
                let copy_limit = match card.status {
                    LegalityStatus::Legal | LegalityStatus::Limited1 | LegalityStatus::Limited2 => {
                        card.copy_limit
                    }
                    LegalityStatus::Banned if self.waived_copy_limit.is_some() => {
                        self.waived_copy_limit
                    }
                    LegalityStatus::Unknown => {
                        violations.push(DeckViolation::UnknownLegality(location()));
                        continue;
                    }
                    status => {
                        violations.push(DeckViolation::CardNotLegal {
                            entry: location(),
                            status,
                        });
                        continue;
                    }
                };

                // The checked section total bounds every per-card subtotal within the section.
                *cards.entry(card.card).or_default() += u16::from(line.count);
                let group = names.entry(card.name_key).or_default();
                group.count += u64::from(line.count);
                group.card_ids.insert(line.card_id.as_str());
                if let Some(limit) = copy_limit {
                    group.limit = Some(group.limit.map_or(limit, |current| current.min(limit)));
                }
                if let Some(exception) = card.exception {
                    exceptions.insert(card.card, (line.card_id.as_str(), exception));
                }
            }
            if !cards.is_empty() {
                let entries = cards
                    .into_iter()
                    .map(|(card, count)| ResolvedDeckEntry { card, count })
                    .collect();
                resolved_sections.insert(section.into(), entries);
            }
        }
        for (name_key, group) in names {
            if let Some(limit) = group.limit
                && group.count > u64::from(limit)
            {
                violations.push(DeckViolation::CopyLimitExceeded {
                    name_key: name_key.into(),
                    count: group.count,
                    limit,
                    card_ids: group.card_ids.into_iter().map(str::to_owned).collect(),
                });
            }
        }
        if !violations.is_empty() {
            return Err(violations);
        }

        let resolved = ResolvedDeck {
            game_id: self.game_id.into(),
            snapshot_id: self.snapshot_id.into(),
            pack_content_sha256: self.pack_content_sha256,
            format: self.format.into(),
            sections: resolved_sections,
        };
        let mut check = |origin, constraint| {
            let context = ConstraintContext {
                pack: self.pack,
                deck: &resolved,
                constraint,
            };
            match evaluate(context) {
                ConstraintDecision::Satisfied => {}
                ConstraintDecision::Violation { code, detail } => {
                    violations.push(DeckViolation::ConstraintViolation {
                        origin,
                        code,
                        detail,
                    });
                }
                ConstraintDecision::Unsupported => {
                    violations.push(DeckViolation::UnsupportedConstraint(origin))
                }
            }
        };
        for (&name, &value) in &self.format_constraints {
            check(
                ConstraintOrigin::Format(name.into()),
                ArchivedConstraint::Format { name, value },
            );
        }
        for (card, (card_id, root)) in exceptions {
            check(
                ConstraintOrigin::Card(card_id.into()),
                ArchivedConstraint::Card { card, root },
            );
        }
        if violations.is_empty() {
            Ok(resolved)
        } else {
            Err(violations)
        }
    }
}

fn section_rules(pack: &ArchivedGamePack) -> Result<BTreeMap<&str, SectionLimits>, DeckViolation> {
    if pack.legality.deck_sections.is_empty() {
        return Err(DeckViolation::MissingSectionRules);
    }
    let mut result = BTreeMap::new();
    for (index, section) in pack.legality.deck_sections.iter().enumerate() {
        let name = pack_string(
            pack,
            section.name.to_native(),
            "legality.deck_sections.name",
        )?;
        let min = section.min.to_native();
        let max = section.max.as_ref().map(|value| value.to_native());
        if max.is_some_and(|max| min > max)
            || result.insert(name, SectionLimits { min, max }).is_some()
        {
            return Err(invalid("legality.deck_sections", Some(index)));
        }
    }
    Ok(result)
}

fn card_rules(pack: &ArchivedGamePack) -> Result<BTreeMap<&str, IndexedCard<'_>>, DeckViolation> {
    if pack.legality.cards.len() != pack.cards.len() {
        return Err(invalid("legality.cards.length", None));
    }
    let mut result = BTreeMap::new();
    for (index, (card, legality)) in pack
        .cards
        .iter()
        .zip(pack.legality.cards.iter())
        .enumerate()
    {
        let id = u32::try_from(index).map_err(|_| invalid("cards", Some(index)))?;
        let card_id = pack_string(pack, card.card_id.to_native(), "cards.card_id")?;
        let name_key = pack_string(pack, card.name_key.to_native(), "cards.name_key")?;
        let status = native_status(&legality.status);
        // The archived row is already effective. A legal NULL explicitly has no per-name cap.
        let copy_limit = legality.copy_limit.as_ref().map(|value| value.to_native());
        let consistent_limit = match status {
            LegalityStatus::Legal => copy_limit != Some(0),
            LegalityStatus::Limited1 => copy_limit == Some(1),
            LegalityStatus::Limited2 => copy_limit == Some(2),
            LegalityStatus::Banned | LegalityStatus::NotLegal | LegalityStatus::Unreleased => {
                copy_limit == Some(0)
            }
            LegalityStatus::Unknown => copy_limit.is_none(),
        };
        if !consistent_limit {
            return Err(invalid("legality.cards.copy_limit", Some(index)));
        }
        let exception = legality
            .exception
            .as_ref()
            .map(|node| {
                let node = card
                    .payload
                    .nodes
                    .get(node.to_native() as usize)
                    .ok_or_else(|| invalid("legality.cards.exception", Some(index)))?;
                let fields = operands(&card.payload, &node.fields)
                    .ok_or_else(|| invalid("legality.cards.exception", Some(index)))?;
                let tag = node.tag.to_native();
                if !(tag == PayloadTag::Object as u32
                    || (tag == PayloadTag::Value as u32 && fields.len() == 1))
                {
                    return Err(invalid("legality.cards.exception", Some(index)));
                }
                Ok(node)
            })
            .transpose()?;
        let card = IndexedCard {
            card: CardDefId(id),
            name_key,
            status,
            copy_limit,
            exception,
        };
        if result.insert(card_id, card).is_some() {
            return Err(invalid("cards.card_id", Some(index)));
        }
    }
    Ok(result)
}

fn format_rules(
    pack: &ArchivedGamePack,
) -> Result<BTreeMap<&str, &ArchivedCellValue>, DeckViolation> {
    let pool = &pack.legality.constraints;
    let mut result = BTreeMap::new();
    let Some(root) = pack.legality.constraints_root.as_ref() else {
        if !pool.nodes.is_empty() || !pool.operands.is_empty() {
            return Err(invalid("legality.constraints_root", None));
        }
        return Ok(result);
    };
    let index = root.to_native() as usize;
    let node = pool
        .nodes
        .get(index)
        .filter(|node| node.tag.to_native() == PayloadTag::Object as u32)
        .ok_or_else(|| invalid("legality.constraints_root", Some(index)))?;
    let fields = operands(pool, &node.fields)
        .ok_or_else(|| invalid("legality.constraints.fields", Some(index)))?;
    for field in fields {
        let name = pack_string(pack, field.key.to_native(), "legality.constraints.key")?;
        if result.insert(name, &field.value).is_some() {
            return Err(invalid(
                "legality.constraints.key",
                Some(field.key.to_native() as usize),
            ));
        }
    }
    Ok(result)
}

fn operands<'a>(
    pool: &'a ArchivedExprNodePool,
    span: &ArchivedSpan,
) -> Option<&'a [ArchivedOperandCell]> {
    let start = span.start.to_native() as usize;
    let len = span.len.to_native() as usize;
    if len == 0 {
        return Some(&[]);
    }
    pool.operands.get(start..start.checked_add(len)?)
}

fn pack_string<'a>(
    pack: &'a ArchivedGamePack,
    index: u32,
    field: &'static str,
) -> Result<&'a str, DeckViolation> {
    pack.strings
        .get(index as usize)
        .map(|value| value.as_str())
        .filter(|value| !value.is_empty())
        .ok_or_else(|| invalid(field, Some(index as usize)))
}

fn native_status(status: &ArchivedLegalityStatus) -> LegalityStatus {
    match status {
        ArchivedLegalityStatus::Legal => LegalityStatus::Legal,
        ArchivedLegalityStatus::Limited1 => LegalityStatus::Limited1,
        ArchivedLegalityStatus::Limited2 => LegalityStatus::Limited2,
        ArchivedLegalityStatus::Banned => LegalityStatus::Banned,
        ArchivedLegalityStatus::NotLegal => LegalityStatus::NotLegal,
        ArchivedLegalityStatus::Unreleased => LegalityStatus::Unreleased,
        ArchivedLegalityStatus::Unknown => LegalityStatus::Unknown,
    }
}

fn invalid(field: &'static str, index: Option<usize>) -> DeckViolation {
    DeckViolation::InvalidPackData { field, index }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tcg_pack::{
        CardDef, CardLegality, CellValue, DeckEntry, DeckMeta, DeckSectionRule, ExprNode,
        ExprNodePool, GamePack, OperandCell, PackBytes, PackIdentity, Span, encode_pack, read_pack,
    };

    fn intern(pack: &mut GamePack, text: &str) -> u32 {
        if let Some(index) = pack.strings.iter().position(|value| value == text) {
            return index.try_into().unwrap();
        }
        let index = pack.strings.len().try_into().unwrap();
        pack.strings.push(text.into());
        index
    }

    fn fixture() -> GamePack {
        let mut pack = GamePack::default();
        pack.legality.format = Some(intern(&mut pack, "standard"));
        pack.legality.default_copy_limit = Some(3);
        let main = intern(&mut pack, "main");
        let reserve = intern(&mut pack, "reserve");
        pack.legality.deck_sections = vec![
            DeckSectionRule {
                name: main,
                min: 4,
                max: Some(8),
            },
            DeckSectionRule {
                name: reserve,
                min: 0,
                max: Some(3),
            },
        ];
        for (card_id, name_key, status, copy_limit) in [
            ("one", "shared", LegalityStatus::Legal, Some(3)),
            ("one-alt", "shared", LegalityStatus::Legal, Some(3)),
            ("repeatable", "repeatable", LegalityStatus::Legal, None),
            ("unverified", "unverified", LegalityStatus::Unknown, None),
            ("prohibited", "prohibited", LegalityStatus::Banned, Some(0)),
            ("exclusive", "exclusive", LegalityStatus::Limited1, Some(1)),
        ] {
            let card = CardDef {
                card_id: intern(&mut pack, card_id),
                name: intern(&mut pack, &format!("Display {card_id}")),
                name_key: intern(&mut pack, name_key),
                layout: 0,
                gameplay_sha256: [0; 32],
                payload_schema: 0,
                payload_root: 0,
                payload: ExprNodePool::default(),
                base_stats: Vec::new(),
                keyword_mask: Vec::new(),
                card_type_mask: Vec::new(),
                play_slot: None,
                slots: Span::default(),
            };
            pack.cards.push(card);
            pack.legality.cards.push(CardLegality {
                status,
                copy_limit,
                exception: None,
            });
        }
        pack
    }

    fn encode(pack: &GamePack) -> PackBytes {
        let identity = PackIdentity {
            game_id: "fixture".into(),
            snapshot_id: "fixture-frozen".into(),
            ir_abi_version: 1,
            dialect_abi_version: 1,
        };
        encode_pack(&identity, pack).unwrap()
    }

    fn entry(card: &str, count: u8) -> DeckEntry {
        DeckEntry {
            card_id: card.into(),
            count,
            preferred_printing_id: None,
        }
    }

    fn deck(sections: &[(&str, Vec<DeckEntry>)]) -> DeckSpec {
        DeckSpec {
            game_id: "fixture".into(),
            name: "Fixture deck".into(),
            target_format: Some("standard".into()),
            sections: sections
                .iter()
                .map(|(name, entries)| ((*name).into(), entries.clone()))
                .collect(),
            metadata: DeckMeta::default(),
        }
    }

    #[test]
    fn resolves_a_locked_deck_and_preserves_effective_unlimited_copies() {
        let bytes = encode(&fixture());
        let pack = read_pack(&bytes).unwrap();
        let mut spec = deck(&[
            (
                "main",
                vec![entry("repeatable", 4), entry("one", 1), entry("one", 1)],
            ),
            ("reserve", vec![entry("one-alt", 1)]),
        ]);
        spec.sections.get_mut("main").unwrap()[0].preferred_printing_id = Some("cosmetic".into());
        let resolved = validate_deck(&spec, &pack).unwrap();
        assert_eq!(resolved.snapshot_id, "fixture-frozen");
        assert_eq!(resolved.pack_content_sha256, pack.header.content_sha256);
        assert_eq!(
            resolved.sections["main"],
            [
                ResolvedDeckEntry {
                    card: CardDefId(0),
                    count: 2
                },
                ResolvedDeckEntry {
                    card: CardDefId(2),
                    count: 4
                },
            ]
        );
        assert_eq!(
            resolved.sections["reserve"],
            [ResolvedDeckEntry {
                card: CardDefId(1),
                count: 1
            }]
        );
        spec.target_format = None;
        assert_eq!(validate_deck(&spec, &pack), Ok(resolved));
    }

    #[test]
    fn reports_bad_entries_and_combines_name_limits_across_sections() {
        let mut fixture = fixture();
        fixture.legality.cards[1].status = LegalityStatus::Limited2;
        fixture.legality.cards[1].copy_limit = Some(2);
        let bytes = encode(&fixture);
        let pack = read_pack(&bytes).unwrap();
        let spec = deck(&[
            (
                "main",
                vec![
                    entry("one", 2),
                    entry("unverified", 1),
                    entry("missing", 1),
                    entry("prohibited", 1),
                    entry("exclusive", 2),
                    entry("repeatable", 0),
                ],
            ),
            ("reserve", vec![entry("one-alt", 2)]),
        ]);
        let violations = validate_deck(&spec, &pack).unwrap_err();
        assert_eq!(violations.len(), 6);
        assert!(violations.iter().any(|item| matches!(item, DeckViolation::UnknownLegality(entry) if entry.entry == 1 && entry.card_id == "unverified")));
        assert!(
            violations
                .iter()
                .any(|item| matches!(item, DeckViolation::UnknownCard(entry) if entry.entry == 2))
        );
        assert!(violations.iter().any(|item| matches!(item, DeckViolation::CardNotLegal { entry, status: LegalityStatus::Banned } if entry.entry == 3)));
        assert!(
            violations
                .iter()
                .any(|item| matches!(item, DeckViolation::ZeroCount(entry) if entry.entry == 5))
        );
        assert!(violations.iter().any(|item| matches!(item, DeckViolation::CopyLimitExceeded { name_key, count: 4, limit: 2, card_ids } if name_key == "shared" && card_ids == &["one", "one-alt"])));
        assert!(violations.iter().any(|item| matches!(item, DeckViolation::CopyLimitExceeded { name_key, count: 2, limit: 1, .. } if name_key == "exclusive")));
    }

    #[test]
    fn waiver_only_changes_banned_and_preserves_cross_section_name_limits() {
        let mut fixture = fixture();
        fixture.legality.default_copy_limit = None;
        let bytes = encode(&fixture);
        let pack = read_pack(&bytes).unwrap();
        let spec = deck(&[("main", vec![entry("prohibited", 3), entry("repeatable", 1)])]);
        let strict = DeckValidator::new(&pack).unwrap();
        assert!(matches!(
            strict.validate(&spec).unwrap_err().as_slice(),
            [DeckViolation::CardNotLegal {
                status: LegalityStatus::Banned,
                ..
            }]
        ));
        let waived = strict.with_policy(LegalityPolicy::AllowBanned, 3);
        assert!(waived.validate(&spec).is_ok());
        let mut excess = spec.clone();
        excess
            .sections
            .insert("reserve".into(), vec![entry("prohibited", 1)]);
        assert!(matches!(
            waived.validate(&excess).unwrap_err().as_slice(),
            [DeckViolation::CopyLimitExceeded {
                count: 4,
                limit: 3,
                ..
            }]
        ));
        assert!(
            waived
                .with_policy(LegalityPolicy::Standard, 3)
                .validate(&spec)
                .is_err()
        );

        fixture.legality.default_copy_limit = Some(2);
        let bytes = encode(&fixture);
        let pack = read_pack(&bytes).unwrap();
        let waived = DeckValidator::new(&pack)
            .unwrap()
            .with_policy(LegalityPolicy::AllowBanned, 3);
        assert!(matches!(
            waived.validate(&spec).unwrap_err().as_slice(),
            [DeckViolation::CopyLimitExceeded {
                count: 3,
                limit: 2,
                ..
            }]
        ));
    }

    #[test]
    fn waiver_does_not_admit_not_legal_unreleased_or_unknown() {
        let mut fixture = fixture();
        for (card, status) in fixture
            .legality
            .cards
            .iter_mut()
            .zip([LegalityStatus::NotLegal, LegalityStatus::Unreleased])
        {
            card.status = status;
            card.copy_limit = Some(0);
        }
        let bytes = encode(&fixture);
        let pack = read_pack(&bytes).unwrap();
        let spec = deck(&[(
            "main",
            vec![
                entry("prohibited", 1),
                entry("one", 1),
                entry("one-alt", 1),
                entry("unverified", 1),
            ],
        )]);
        let validator = DeckValidator::new(&pack)
            .unwrap()
            .with_policy(LegalityPolicy::AllowBanned, 3);
        assert!(matches!(
            validator.validate(&spec).unwrap_err().as_slice(),
            [
                DeckViolation::CardNotLegal {
                    status: LegalityStatus::NotLegal,
                    ..
                },
                DeckViolation::CardNotLegal {
                    status: LegalityStatus::Unreleased,
                    ..
                },
                DeckViolation::UnknownLegality(_),
            ]
        ));
    }

    #[test]
    fn validates_lock_and_section_rules_including_overflow() {
        let bytes = encode(&fixture());
        let pack = read_pack(&bytes).unwrap();
        let mut spec = deck(&[
            ("other", Vec::new()),
            ("reserve", vec![entry("repeatable", 4)]),
        ]);
        let violations = validate_deck(&spec, &pack).unwrap_err();
        assert!(violations.iter().any(
            |item| matches!(item, DeckViolation::UnknownSection { section } if section == "other")
        ));
        assert!(violations.iter().any(|item| matches!(item, DeckViolation::SectionCount { section, count: 0, min: 4, .. } if section == "main")));
        assert!(violations.iter().any(|item| matches!(item, DeckViolation::SectionCount { section, count: 4, max: Some(3), .. } if section == "reserve")));

        spec.target_format = Some("different".into());
        assert!(matches!(
            validate_deck(&spec, &pack).unwrap_err().as_slice(),
            [DeckViolation::FormatMismatch { .. }]
        ));
        spec.game_id = "foreign".into();
        assert!(matches!(
            validate_deck(&spec, &pack).unwrap_err().as_slice(),
            [DeckViolation::GameMismatch { .. }]
        ));

        let spec = deck(&[("main", vec![entry("repeatable", 255); 258])]);
        assert_eq!(
            validate_deck(&spec, &pack),
            Err(vec![DeckViolation::SectionCountOverflow {
                section: "main".into()
            }])
        );
    }

    #[test]
    fn rejects_missing_rule_evidence_and_misaligned_archive_data() {
        let mut pack = fixture();
        pack.legality.format = None;
        let bytes = encode(&pack);
        let spec = deck(&[]);
        assert_eq!(
            validate_deck(&spec, &read_pack(&bytes).unwrap()),
            Err(vec![DeckViolation::MissingLockedFormat])
        );
        let mut pack = fixture();
        pack.legality.deck_sections.clear();
        let bytes = encode(&pack);
        assert_eq!(
            validate_deck(&spec, &read_pack(&bytes).unwrap()),
            Err(vec![DeckViolation::MissingSectionRules])
        );
        let mut pack = fixture();
        pack.legality.cards.pop();
        let bytes = encode(&pack);
        assert_eq!(
            validate_deck(&spec, &read_pack(&bytes).unwrap()),
            Err(vec![invalid("legality.cards.length", None)])
        );
        let mut pack = fixture();
        pack.cards[0].name_key = 999;
        let bytes = encode(&pack);
        assert_eq!(
            validate_deck(&spec, &read_pack(&bytes).unwrap()),
            Err(vec![invalid("cards.name_key", Some(999))])
        );
    }

    #[test]
    fn every_selected_cold_constraint_needs_an_explicit_decision() {
        let mut pack = fixture();
        let constraint_name = intern(&mut pack, "starting_capacity");
        pack.legality.constraints_root = Some(0);
        pack.legality.constraints = ExprNodePool {
            nodes: vec![ExprNode {
                tag: PayloadTag::Object as u32,
                fields: Span { start: 0, len: 1 },
            }],
            operands: vec![OperandCell {
                key: constraint_name,
                value: CellValue::Unsigned(4),
            }],
        };
        pack.legality.cards[2].exception = Some(0);
        pack.cards[2].payload = ExprNodePool {
            nodes: vec![ExprNode {
                tag: PayloadTag::Value as u32,
                fields: Span { start: 0, len: 1 },
            }],
            operands: vec![OperandCell {
                key: 0,
                value: CellValue::Bool(true),
            }],
        };
        let bytes = encode(&pack);
        let archive = read_pack(&bytes).unwrap();
        let validator = DeckValidator::new(&archive).expect("valid rule tables");
        let spec = deck(&[("main", vec![entry("repeatable", 5)])]);
        assert_eq!(
            validator.validate(&spec).unwrap_err(),
            [
                DeckViolation::UnsupportedConstraint(ConstraintOrigin::Format(
                    "starting_capacity".into()
                )),
                DeckViolation::UnsupportedConstraint(ConstraintOrigin::Card("repeatable".into())),
            ]
        );
        let evaluate = |context: ConstraintContext<'_>| match context.constraint {
            ArchivedConstraint::Format {
                name: "starting_capacity",
                value: ArchivedCellValue::Unsigned(limit),
            } => {
                let count: u64 = context.deck.sections["main"]
                    .iter()
                    .map(|card| u64::from(card.count))
                    .sum();
                if count > limit.to_native() {
                    ConstraintDecision::Violation {
                        code: "capacity".into(),
                        detail: "too many starting entries".into(),
                    }
                } else {
                    ConstraintDecision::Satisfied
                }
            }
            ArchivedConstraint::Card {
                card: CardDefId(2),
                root,
            } if root.tag.to_native() == PayloadTag::Value as u32 => ConstraintDecision::Satisfied,
            _ => ConstraintDecision::Unsupported,
        };
        assert!(
            matches!(validator.validate_with(&spec, evaluate).unwrap_err().as_slice(), [
            DeckViolation::ConstraintViolation { origin: ConstraintOrigin::Format(name), code, .. }
        ] if name == "starting_capacity" && code == "capacity")
        );
        let smaller = deck(&[("main", vec![entry("repeatable", 4)])]);
        assert!(validator.validate_with(&smaller, evaluate).is_ok());
    }
}
