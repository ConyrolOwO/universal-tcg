//! 历史归档回放兼容代际与旧规则包摘要。
//!
//! 仅用于 `ReplayProjection` 校验早期归档对局与快照；新建对局恒定使用
//! [`ReplayCompatEra::CURRENT`]，不触发任何历史兼容分支。

/// 旧规则包的包头正文摘要（非文件摘要），由 `read_pack` 校验后用于回放兼容分派。
pub(crate) mod packs {
    pub(crate) const TOURNAMENT: [u8; 32] = [
        0xc7, 0xba, 0x40, 0x34, 0x25, 0x7a, 0x6f, 0x42, 0xec, 0xf0, 0xbf, 0x4c, 0xc3, 0xb5, 0xf9,
        0x02, 0x29, 0x89, 0x32, 0x49, 0xd7, 0xed, 0x3c, 0xa6, 0xa2, 0x41, 0x72, 0x85, 0x37, 0xab,
        0x8f, 0x03,
    ];
    pub(crate) const BATCH10: [u8; 32] = [
        0xe8, 0xb5, 0x04, 0xc4, 0x2d, 0x1e, 0x4a, 0xdd, 0x12, 0xbb, 0x89, 0x5e, 0xd3, 0x9e, 0x66,
        0x46, 0x1a, 0xaf, 0xd7, 0x63, 0x92, 0x06, 0xb9, 0x97, 0xfa, 0x05, 0x0b, 0xb4, 0xe0, 0x6a,
        0x5e, 0xc9,
    ];
    pub(crate) const WAVE_ONE: [u8; 32] = [
        0x24, 0xda, 0x5e, 0xc8, 0x65, 0xd7, 0xac, 0x6a, 0x88, 0xdd, 0x32, 0x5b, 0x1e, 0x7a, 0xf8,
        0x1f, 0xcc, 0x91, 0xc4, 0x1f, 0xad, 0x41, 0x15, 0x90, 0x3c, 0xf5, 0xb3, 0x93, 0xc4, 0x48,
        0xe9, 0xb8,
    ];
    pub(crate) const WAVE_TWO: [u8; 32] = [
        0x0e, 0x24, 0x0a, 0x0a, 0x29, 0xb5, 0x81, 0xd4, 0xed, 0xf9, 0x56, 0x9e, 0x35, 0x7b, 0xcc,
        0x0c, 0x6a, 0x89, 0x14, 0x7b, 0x21, 0xbb, 0xc0, 0x5e, 0xed, 0x06, 0xef, 0x51, 0xdf, 0x74,
        0x64, 0x6c,
    ];
    pub(crate) const MERGED_952: [u8; 32] = [
        0x20, 0x5b, 0xdf, 0x68, 0x78, 0x3d, 0x17, 0x41, 0x28, 0xa3, 0x5d, 0xc9, 0x0a, 0xf6, 0x3e,
        0xab, 0x83, 0x05, 0x20, 0x14, 0xaf, 0xd3, 0xfb, 0x7a, 0x77, 0x96, 0xb2, 0xc4, 0xa8, 0xad,
        0x19, 0xc0,
    ];
    pub(crate) const WAVE_THREE: [u8; 32] = [
        0x80, 0x1e, 0xf1, 0x7a, 0xf2, 0x1f, 0x0f, 0xa7, 0xbd, 0x18, 0xd8, 0x64, 0x16, 0xef, 0x8d,
        0x3b, 0xc3, 0x01, 0x69, 0x80, 0x68, 0x37, 0x82, 0xd0, 0x27, 0xc8, 0x8f, 0xee, 0xba, 0xec,
        0x5d, 0x75,
    ];
    pub(crate) const MERGED_993: [u8; 32] = [
        0x4e, 0x5b, 0x77, 0xd5, 0x90, 0x7b, 0x3e, 0x87, 0x26, 0xdd, 0x29, 0xc7, 0xbb, 0xe8, 0x25,
        0x67, 0x8e, 0x94, 0x6b, 0xe5, 0x0f, 0x8f, 0x21, 0x39, 0xc8, 0x3f, 0x62, 0x01, 0x3e, 0x88,
        0x2b, 0x5b,
    ];
    pub(crate) const MERGED_1055: [u8; 32] = [
        0xc3, 0x7d, 0x54, 0xcd, 0xab, 0xae, 0xb7, 0x5f, 0xb9, 0x13, 0x91, 0x02, 0x0c, 0xaa, 0x06,
        0xf2, 0x4a, 0x80, 0xb0, 0xf9, 0xce, 0x54, 0x34, 0x31, 0xbf, 0xd0, 0x74, 0x2d, 0x69, 0x2e,
        0x19, 0x3d,
    ];
    pub(crate) const MERGED_1106: [u8; 32] = [
        0xbe, 0x3a, 0x88, 0x3d, 0xeb, 0xfe, 0xa9, 0x9c, 0x2a, 0x2a, 0x83, 0x12, 0x77, 0x78, 0x04,
        0x2f, 0x25, 0x71, 0xf4, 0x71, 0x10, 0x93, 0x09, 0x6d, 0x13, 0xbc, 0xdb, 0x74, 0x90, 0xfc,
        0xfd, 0x8f,
    ];

    /// 判断包头摘要是否属于 `MERGED_952` 合并之前（TOURNAMENT / BATCH10 / WAVE 1-2）。
    #[inline]
    pub(crate) const fn is_pre_merge(digest: [u8; 32]) -> bool {
        matches!(digest, TOURNAMENT | BATCH10 | WAVE_ONE | WAVE_TWO)
    }

    /// 判断包头摘要是否属于 Wave 3 之前（含 `MERGED_952`）。
    #[inline]
    pub(crate) const fn is_pre_wave_three(digest: [u8; 32]) -> bool {
        matches!(
            digest,
            TOURNAMENT | BATCH10 | WAVE_ONE | WAVE_TWO | MERGED_952
        )
    }
}

/// 历史回放兼容开关位集合。
///
/// 收敛原本分散在 `DuelRules`、`Deployments`、`GearActivations` 中的 8 个历史布尔旗标，
/// 统一由 `ReplayProjection::start` 注入；实时对局恒为 [`Self::CURRENT`]（全零）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ReplayCompatEra(u32);

impl ReplayCompatEra {
    /// 当前正式规则：不启用任何历史回放兼容分支。
    pub(crate) const CURRENT: Self = Self(0);
    /// 早期归档包隐藏 `BodyProfile::OrientGroup` 激活投影。
    pub(crate) const LEGACY_PROJECTION: Self = Self(1 << 0);
    /// 早期归档包沿用旧的急切 Hold 镜像计分投影。
    pub(crate) const LEGACY_SCORING: Self = Self(1 << 1);
    /// `MERGED_952` 之前回放：不消耗并行预测洗牌随机数、不在 Draw->Main 清空池。
    pub(crate) const PRIOR_MERGE: Self = Self(1 << 2);
    /// Wave 4 之前回放：保留旧 `combat_win`、旧可选进场费与旧 `EmpowerSelf` 投影。
    pub(crate) const PRIOR_WAVE_FOUR: Self = Self(1 << 3);
    /// Wave 5 之前回放：保留旧见证层刷新、旧 battlefield 交换与旧指示施放费用投影。
    pub(crate) const PRIOR_WAVE_FIVE: Self = Self(1 << 4);
    /// Wave 6 之前回放：隐藏 `BodyProfile::Standard` 激活投影与非万能符文偏斜付费。
    pub(crate) const PRIOR_WAVE_SIX: Self = Self(1 << 5);

    /// `ReplayProjection::PriorWaveFive` 对应的累计兼容位集。
    pub(crate) const PRIOR_WAVE_FIVE_STACK: Self =
        Self(Self::PRIOR_WAVE_FIVE.0 | Self::PRIOR_WAVE_SIX.0);
    /// `ReplayProjection::PriorWaveFour` 对应的累计兼容位集。
    pub(crate) const PRIOR_WAVE_FOUR_STACK: Self =
        Self(Self::PRIOR_WAVE_FOUR.0 | Self::PRIOR_WAVE_FIVE.0 | Self::PRIOR_WAVE_SIX.0);

    #[inline]
    pub(crate) const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub(crate) const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub(crate) fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    #[inline]
    pub(crate) const fn legacy_scoring(self) -> bool {
        self.contains(Self::LEGACY_SCORING)
    }

    #[inline]
    pub(crate) const fn prior_merge(self) -> bool {
        self.contains(Self::PRIOR_MERGE)
    }

    #[inline]
    pub(crate) const fn prior_wave_four(self) -> bool {
        self.contains(Self::PRIOR_WAVE_FOUR)
    }

    #[inline]
    pub(crate) const fn prior_wave_five(self) -> bool {
        self.contains(Self::PRIOR_WAVE_FIVE)
    }

    #[inline]
    pub(crate) const fn prior_wave_six(self) -> bool {
        self.contains(Self::PRIOR_WAVE_SIX)
    }

    /// 判断历史回放时代下是否应隐藏某项激活能力。
    #[inline]
    pub(crate) const fn hides(self, hide_mask: Self) -> bool {
        (self.0 & hide_mask.0) != 0
    }
}

/// 历史回放兼容：判断一项激活能力是否属于 Wave 6 才解锁的新增标准激活。
///
/// 仅在 `PriorWaveSix` 或 `is_pre_wave_three` 旧归档回放中生效；实时对局恒走 `CURRENT`，不触发此分支。
pub(crate) fn is_wave_six_only_activation(
    spec: &tcg_ir::activation_spec::ActivationSpecRef<'_>,
    is_empower_self: bool,
    consumes_self_by_destroy: bool,
    consumes_self_by_banish: bool,
) -> bool {
    use tcg_ir::play_spec::{ObjectCostActionRef, PaymentRef, TimingRef};
    use tcg_pack::symbol_tag;

    let program = spec.program();
    if matches!(spec.timing, TimingRef::Inherit) {
        return true;
    }
    if spec.allow_consumed_source && !spec.targets.is_empty() {
        return true;
    }
    if spec.allow_consumed_source
        && !consumes_self_by_destroy
        && !consumes_self_by_banish
        && !is_empower_self
    {
        return true;
    }
    if spec.targets.is_empty()
        && spec.cost.stages.iter().flat_map(|s| &s.payments).any(|p| {
            matches!(
                p,
                PaymentRef::Object {
                    action: ObjectCostActionRef::Recycle { .. },
                    ..
                }
            )
        })
    {
        return true;
    }
    if spec.body.len() == 2 && program.emits_intent_tag(spec.body[1], "queue_token_plays") {
        return true;
    }
    if let [single] = spec.body.as_slice() {
        // 单条 Branch 包装目标分支（Wave 6 通用化解锁：arena-bar / iron-ballista / blind-monk 等）
        if !spec.targets.is_empty()
            && program.intent_tag(*single).is_none()
            && program.dialect_op_id(*single).is_none()
            && !matches!(
                program.first_nested_intent_tag(*single),
                Some(t)
                    if t == symbol_tag("move_along_routes")
                        || t == symbol_tag("move")
                        || t == symbol_tag("add_counters")
                        || t == symbol_tag("add_modifier")
                        || t == symbol_tag("register_turn_replacement")
                        || t == symbol_tag("deal_damage")
                        || t == symbol_tag("set_orientation")
            )
        {
            return true;
        }
        // 单条 add_counters 且带目标（hextech-formula）
        if !spec.targets.is_empty() && program.emits_intent_tag(*single, "add_counters") {
            return true;
        }
        // 单条 add_group_modifier 且在非传奇/主时机下未消费指示物（pitiless-stalker / tools-of-empire）
        if !spec.targets.is_empty()
            && program.emits_intent_tag(*single, "add_group_modifier")
            && matches!(spec.timing, TimingRef::Named(t) if t.name == "own_main_priority")
            && !matches!(spec.active_zones.as_slice(), [z] if z.name == "legend")
            && !spec.cost.stages.iter().flat_map(|s| &s.payments).any(|p| {
                matches!(
                    p,
                    PaymentRef::Object {
                        action: ObjectCostActionRef::RemoveCounter { .. },
                        ..
                    }
                )
            })
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::{ReplayCompatEra, packs};

    #[test]
    fn compat_era_stacks_preserve_monotonic_flags() {
        let mut era = ReplayCompatEra::CURRENT;
        assert!(!era.hides(ReplayCompatEra::LEGACY_PROJECTION));
        assert!(!era.legacy_scoring());
        assert!(!era.prior_merge());
        assert!(!era.prior_wave_four());
        assert!(!era.prior_wave_five());
        assert!(!era.prior_wave_six());

        era.insert(ReplayCompatEra::PRIOR_WAVE_FOUR_STACK);
        assert!(era.prior_wave_four());
        assert!(era.prior_wave_five());
        assert!(era.prior_wave_six());
        assert!(!era.prior_merge());

        let combined = ReplayCompatEra::PRIOR_MERGE.union(ReplayCompatEra::PRIOR_WAVE_SIX);
        assert!(combined.prior_merge());
        assert!(combined.prior_wave_six());
        assert!(!combined.prior_wave_five());
    }

    #[test]
    fn pre_merge_and_pre_wave_three_pack_predicates_match_archive_eras() {
        assert!(packs::is_pre_merge(packs::TOURNAMENT));
        assert!(packs::is_pre_merge(packs::WAVE_TWO));
        assert!(!packs::is_pre_merge(packs::MERGED_952));
        assert!(packs::is_pre_wave_three(packs::MERGED_952));
        assert!(!packs::is_pre_wave_three(packs::WAVE_THREE));
        assert!(!packs::is_pre_wave_three(packs::MERGED_1106));
    }
}
