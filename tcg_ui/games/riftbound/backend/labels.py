"""符文战场工作台的简体中文文案表与查询函数。

本模块是「纯数据 + 纯函数」的文案层：把原先散落在前端与旧版服务脚本里的中文文案
集中到 Python 侧，供服务端直接生成中文的动作、阶段、窗口、区域与领域文案。

动作、阶段和窗口键与规则宿主、原生桥的公开描述一致。

本模块只依赖标准库，可在任意 Python 3.11+ 解释器中导入，不触碰 torch / numpy / 桥接扩展。

使用示例::

    >>> from .labels import action_kind_zh, window_zh
    >>> action_kind_zh("PlayUnit")
    '打出单位'
    >>> window_zh("Main(SeatId(0))")
    '主要阶段'
"""

from __future__ import annotations

import re

__all__ = [
    "ACTION_KIND_ZH",
    "DOMAIN_NAME_ZH",
    "DOMAIN_ZH",
    "ENGINE_DOMAIN_ZH",
    "PHASE_ZH",
    "RULE_LABEL_ZH",
    "WINDOW_DESC_ZH",
    "WINDOW_ZH",
    "action_kind_zh",
    "domain_zh",
    "phase_zh",
    "seat_zh",
    "window_zh",
    "zone_zh",
]

#: 六大领域的展示顺序（炽烈 / 翠意 / 灵光 / 摧破 / 混沌 / 序理）。
#:
#: 仅用于需要固定展示顺序的场合（例如图鉴筛选项）。**不要**用它解释引擎数组的下标：
#: 引擎的 ``power`` / ``rune_totals`` / ``ready_runes`` 按 ``ENGINE_DOMAIN_ZH`` 索引。
DOMAIN_ZH: tuple[str, ...] = ("炽烈", "翠意", "灵光", "摧破", "混沌", "序理")

#: 引擎数组使用的领域顺序，与 Rust ``RuneDomain`` 枚举声明顺序一致：
#: Body, Calm, Chaos, Fury, Mind, Order（``tcg-riftbound/src/resources.rs``）。
#:
#: 旧版 工作台 用 ``DOMAIN_ZH`` 解释这些数组，导致领域力量
#: 标签串位（例如索引 0 实际是「摧破」却显示成「炽烈」）。
ENGINE_DOMAIN_ZH: tuple[str, ...] = ("摧破", "翠意", "混沌", "炽烈", "灵光", "序理")

#: 领域英文关键字到中文的映射（来自 ``riftbound_ui/match.js`` 的 ``DOMAIN_NAMES``）。
DOMAIN_NAME_ZH: dict[str, str] = {
    "body": "摧破",
    "calm": "翠意",
    "chaos": "混沌",
    "fury": "炽烈",
    "mind": "灵光",
    "order": "序理",
    "any": "任意",
    "any_domain": "任意",
    "rainbow": "任意",
}

#: 引擎阶段名与工作台会话阶段名到中文的映射。
#:
#: 驼峰键来自 Rust 侧 ``TurnPhase``（turn.rs）；
#: 下划线键来自 ``riftbound_ui/match.js`` 的 ``PHASES``（工作台会话阶段）。
PHASE_ZH: dict[str, str] = {
    # —— 引擎阶段名（Rust TurnPhase / app.js PHASE_ZH）——
    "Awaken": "唤醒",
    "Beginning": "开始阶段",
    "Channel": "引导",
    "Draw": "摸牌",
    "AfterDraw": "抽牌后",
    "Main": "主要阶段",
    "Ending": "结束阶段",
    "Finished": "回合结束",
    "Combat": "交锋",
    "Showdown": "交锋",
    "Cleanup": "清理",
    "Mulligan": "起手调度",
    # —— 工作台会话阶段名（match.js PHASES）——
    "setup": "开局",
    "mulligan": "起手调度",
    "awaken": "唤醒",
    "beginning": "开始阶段",
    "channel": "引导",
    "draw": "摸牌",
    "main": "主要阶段",
    "move_units": "移动单位",
    "showdown": "交锋",
    "spell_priority": "连锁响应",
    "spell_cleanup": "结算",
    "ending": "结束阶段",
    "ended": "对局结束",
}

#: 动作种类到中文的映射。
#:
#: 三段内容依次为：
#:
#: 1. Rust 侧 ``action_kind`` 全集（权威来源，public_description.rs 的 ``action_name`` /
#:    ``ballot_action_name``）；
#: 2. 旧版 工作台 保留的动作别名（不在 Rust 全集内者）；
#: 3. 工作台前端动作 id（``riftbound_ui/match.js`` 的 ``ACTIONS``，下划线命名）。
ACTION_KIND_ZH: dict[str, str] = {
    # —— Rust 侧 action_kind 全集（public_description.rs）——
    "ExhaustRune": "横置符文",
    "RecycleRune": "回收符文",
    "PlayUnit": "打出单位",
    "PlayGear": "打出装备",
    "Move": "移动",
    "EndTurn": "结束回合",
    "Pass": "让过",
    "Deferred": "延后处理",
    "PlaySpell": "施放法术",
    "Hide": "盖伏待命",
    "ActivateGear": "发动装备",
    "SelectSpellTarget": "选择法术目标",
    "PaySpellRepeat": "支付回响费用",
    "SkipSpellRepeat": "跳过回响",
    "InspectDeckCard": "检视牌库顶",
    "PredictKeep": "洞察 · 保留在牌库顶",
    "PredictRecycle": "洞察 · 回收到牌库底",
    "PickRevealedHand": "选择对手展示的手牌",
    "RevealedHand": "选择对手展示的手牌",
    "LegendResource": "传奇产费",
    "ContinueDeploymentPayment": "继续支付入场费用",
    "AcceptTrigger": "发动异能",
    "DeclineTrigger": "放弃异能",
    "SelectTriggerTarget": "选择异能目标",
    "PayTriggerFee": "支付触发费用",
    "SkipTriggerFee": "放弃触发",
    "DetachEquipment": "卸下装备",
    "KeepEquipment": "保留装备",
    "KeepSplitTarget": "保留拆分目标",
    "AssignSplitAmount": "分配拆分数值",
    "SelectOwnHandCard": "选择己方手牌",
    "SelectEquipmentHost": "选择装备宿主",
    "PayOptionalSpellCost": "支付可选法术费用",
    "RecycleShownDeckCard": "回收已展示牌库牌",
    "OrderShownDeckCard": "排列已展示牌库牌",
    "SelectInstructedUnit": "选择被指定单位",
    "SelectInstructedUnitDestination": "选择被指定单位落点",
    "SelectInstructedSpell": "选择被指定法术",
    "SelectRuneToReady": "选择准备符文",
    "SelectChainSpell": "选择连锁目标",
    "PayCounterEnergy": "支付反制能量",
    "DeclineCounterEnergy": "接受被反制",
    "AddCounterEnergy": "追加反制能量",
    "PerformOptionalMove": "执行可选移动",
    "SkipOptionalMove": "放弃可选移动",
    "MoveUnit": "移动单位",
    "OrderTrigger": "安排触发顺序",
    "ChooseEffect": "选择效果",
    "ChooseDamagePriority": "选择伤害优先级",
    "AllocateCombatDamage": "分配战斗伤害",
    "ChooseOverflowTarget": "选择溢出目标",
    "ChooseOverflowAmount": "选择溢出数值",
    "PayOptionalDeployment": "支付可选入场费用",
    "SkipOptionalDeployment": "放弃可选入场",
    "SelectReplacement": "选择替代效果",
    "ResolveChoice": "结算选择",
    "Mulligan": "起手调度",
    "RuleChoice": "规则选择",
    "ChooseShowOff": "选择展示",
    "SkipShowOff": "跳过展示",
    "ChooseShowOffSecondary": "选择次级展示",
    "SkipOptionalSpellCost": "放弃可选法术费用",
    "ChooseSpellZone": "选择移动落点",
    "ChooseTriggerZone": "选择目标区域",
    "SelectOrderedDestination": "选择排序落点",
    "ChooseReplayDestination": "选择施放落点",
    "ChooseTokenDestination": "选择衍生物落点",
    # —— 展示兼容别名——
    "PlayHidden": "翻开待命牌",
    "HideCard": "盖伏待命",
    "TapRune": "横置符文",
    "ActivateAbility": "发动异能",
    "ActivateLegend": "发动传奇",
    "Equip": "佩戴装备",
    "Conquer": "攻占战场",
    "Target": "选择目标",
    "SelectTarget": "选择目标",
    "ChooseMode": "选择模式",
    "ChooseBattlefield": "指定战场",
    "ChooseDestination": "选择落点",
    "ChooseCard": "选择卡牌",
    "Discard": "弃置手牌",
    "PlaceTrigger": "触发入链",
    "Accept": "确认",
    "Decline": "放弃",
    "Confirm": "确认",
    "Cancel": "取消",
    "PayCost": "支付费用",
    "Skip": "跳过",
    # —— 工作台前端动作 id（match.js ACTIONS）——
    "end_turn": "结束回合",
    "pass": "让过",
    "play_unit": "打出单位",
    "play_spell": "施放法术",
    "play_gear": "打出装备",
    "play_token": "打出衍生物",
    "play_hidden": "翻开并打出",
    "hide_card": "置入待命区",
    "move": "移动至",
    "recycle_rune": "回收符文 (+力量)",
    "activate_ability": "发动异能",
    "activate_resource": "产费异能",
    "tap_rune": "横置符文 (+1能量)",
    "revenant_power": "发动残响产费",
    "activate_equip": "佩戴装备",
    "choose_target": "选为目标",
    "finish_targets": "确认目标",
    "skip_optional_target": "跳过可选目标",
    "choose_battlefield": "指定此战场",
    "choose_move_destination": "移至此处",
    "perform_move": "执行移动",
    "skip_move": "放弃移动",
    "pay_move_cost": "支付移动费用",
    "decline_move_cost": "放弃移动",
    "choose_orientation": "选择朝向",
    "choose_instructed_card": "选择此牌",
    "choose_instructed_destination": "选为落点",
    "finish_instructed_selection": "确认选择",
    "decline_instructed_play": "放弃打出",
    "banish_selected": "放逐此牌",
    "decline_deck_selection": "放弃选择",
    "complete_deck_play": "打出此牌",
    "decline_deck_play": "放弃打出",
    "play_banished_card": "从放逐区打出",
    "play_trash_unit": "从废牌堆打出",
    "choose_trash_spell": "赋予废牌堆法术回流",
    "add_resources_for_deck_play": "加入资源",
    "convert_resources_for_deck_play": "转换资源",
    "place_trigger": "将此异能入链",
    "choose_trigger": "将此异能入链",
    "accept_trigger": "发动异能",
    "decline_trigger": "放弃异能",
    "pay_trigger_fee": "支付触发费用",
    "skip_trigger_fee": "放弃触发",
    "pay_deflect": "支付偏折费用",
    "choose_disempower_cost": "移除一层强化",
    "choose_cost_unit": "选为费用单位",
    "skip_unit_play_cost": "跳过额外费用",
    "kill_unit": "击杀此单位",
    "pay_accelerate": "支付急速费用",
    "skip_accelerate": "常规状态入场",
    "decline_deflect": "放弃支付",
    "choose_payment": "按此方案支付",
    "choose_play_cost_quote": "采用此费用",
    "continue_payment": "自动支付剩余符文",
    "activate_conduit": "发动导能产费",
    "recycle_resource": "回收资源",
    "place_token": "放置于此",
    "choose_mode": "选择模式",
    "choose_effect_player": "指定该玩家",
    "choose_effect_card": "选择此牌",
    "choose_effect_mode": "选择模式",
    "accept_effect": "确认执行",
    "decline_effect": "放弃",
    "guess_card_type": "猜测此牌型",
    "name_spell": "指定此法术",
    "name_tag": "指定此标签",
    "pay_counter_energy": "支付能量保留",
    "decline_counter_energy": "接受被反制",
    "draw_selected": "摸起此牌",
    "decline_prefix_draw": "跳过摸牌",
    "select_linked_permanent": "打出此牌",
    "decline_linked_permanent": "放弃打出",
    "choose_hand_play": "打出此手牌",
    "decline_hand_play": "放弃打出",
    "elect_waived_play_cost": "采用可选费用",
    "skip_optional_cost": "跳过可选费用",
    "pay_burn_fee": "支付燃烧费用",
    "choose_delegated_unit": "选择此单位",
    "allow_caster_draw": "允许施法者摸牌",
    "accept_delegated_damage": "承受伤害",
    "place_on_deck_top": "置于牌库顶",
    "place_on_deck_bottom": "置于牌库底",
    "ready_selected_rune": "准备此符文",
    "choose_replacement": "采用此替代",
    "pay_death_replacement": "支付替代费用",
    "decline_death_replacement": "放弃支付",
    "choose_kill_cost": "选为击杀费用",
    "choose_recycle_card": "回收此牌",
    "choose_damage_replacement": "优先应用",
    "choose_damage_priority": "选择此优先级",
    "assign_split_damage": "分配伤害",
    "assign_damage": "分配战斗伤害",
    "choose_show_off": "展示此牌",
    "skip_show_off": "跳过展示",
    "pay_repeat": "支付回响费用",
    "skip_repeat": "跳过回响",
    "choose_exhaust_cost": "横置此单位",
    "choose_discard_cost": "弃置此牌",
    "choose_buff": "强化此单位",
    "choose_trigger_discard_cost": "弃置此牌",
    "trash_facedown": "送入废牌堆",
    "duplicate_token_play": "额外复制一份",
    "replace_token_play": "替换为机甲",
    "skip_token_replacements": "按原计划打出",
    "copy_token_play": "复制此衍生物",
    "convert_token_play": "替换为机甲",
    "finish_token_replacement": "确认替代",
    "choose_unique_turn_mode": "选择此效果",
    "choose_chain_item": "反制此连锁项",
    "return_unit": "退回手牌",
    "decline_return_unit": "留在场上",
    "choose_deck_reveal_replacement": "先处理此项",
    "recycle_before_reveal": "回收后继续揭示",
    "keep_before_reveal": "保留后继续揭示",
    "enter_ready_with_lock": "准备状态入场",
    "keep_normal_entry": "常规入场",
    "ready_next_unit": "使下一单位准备入场",
    "damage_next_spell": "提高下一法术伤害",
    "discount_next_unit": "降低下一单位费用",
    "apply_gear_discount": "使用装备减费",
    "skip_gear_discount": "按原费结算",
    "pay_optional_xp": "支付经验值",
    "skip_optional_xp": "跳过经验费用",
    "choose_revival_unit": "复活此单位",
    "choose_trash_banish_cost": "放逐此牌支付",
    "choose_token_producer_mode": "选择效果",
    "pay_token_producer_fee": "支付力量摸牌",
    "skip_token_producer_fee": "放弃摸牌",
    "make_ready_sprite": "生成活跃灵物衍生物",
    "finish": "确认",
    "decline": "放弃",
    "skip": "跳过",
    "accept": "确认",
}

#: 优先级窗口名到中文标题的映射。
#:
#: 下划线键来自 ``riftbound_ui/match.js`` 的 ``WINDOWS``；驼峰键来自 Rust 侧
#: ``Window`` 枚举变体（priority.rs），用于解析 ``format!("{:?}", window)``
#: 产生的调试串。
WINDOW_ZH: dict[str, str] = {
    # —— 工作台窗口 id（match.js WINDOWS）——
    "mulligan": "起手调度",
    "main": "主要阶段",
    "move_units": "移动单位",
    "applied_move_payment": "支付移动费用",
    "showdown_focus": "交锋行动",
    "showdown_priority": "交锋响应",
    "spell_priority": "连锁响应",
    "declare_battlefield": "指定战场",
    "declare_targets": "指定目标",
    "choose_mode": "选择效果模式",
    "activation_target": "指定异能目标",
    "orientation_action": "选择朝向",
    "declare_move_destination": "选择移动去向",
    "resolve_optional_move": "可选移动",
    "inspected_deck_play_selection": "检视牌库选牌",
    "inspected_deck_play_confirmation": "确认打出",
    "inspected_deck_play_funding": "补足打出费用",
    "deck_prefix_choice": "查看牌库顶",
    "linked_permanent_play_selection": "选择要打出的牌",
    "instructed_hand_card": "从手牌打出",
    "waived_optional_play_cost": "可选附加费用",
    "guess_card_type": "猜测牌型",
    "choose_spell_name": "指定法术牌名",
    "choose_tag_name": "指定标签",
    "counter_unless_energy": "反制付费抉择",
    "burn_linked_trash_unit": "从废牌堆选择单位",
    "delegated_effect_choice": "结算效果选择",
    "movement_followup_mode": "选择移动追击效果",
    "movement_followup_ready_runes": "准备符文",
    "instructed_play_destination": "选择入场落点",
    "token_destination": "放置衍生物",
    "trigger_order": "安排触发入链顺序",
    "optional_trigger": "可选触发异能",
    "trigger_fee": "支付触发费用",
    "trigger_disempower_cost": "解除强化费用",
    "trigger_recycle_unit_cost": "支付回收单位费用",
    "trigger_discard": "选择弃牌",
    "resource_payment": "智能支付确认",
    "unit_play_cost": "额外单位费用",
    "attack_defender_kill": "选择击杀单位",
    "token_accelerate": "急速费用",
    "pay_deflect": "偏折额外费用",
    "combat_assignment": "分配战斗伤害",
    "combat_assignment_priority": "伤害分配优先级",
    "combat_overflow_target": "分配溢出伤害",
    "combat_overflow_amount": "溢出伤害数值",
    "split_damage_assign": "分配拆分伤害",
    "damage_replacement_order": "伤害替代顺序",
    "choose_death_replacement": "死亡替代抉择",
    "pay_death_replacement": "支付死亡替代费用",
    "equip_physical_cost": "支付装配费用",
    "trash_recovery_discard_fee": "弃牌取回费用",
    "choose_entry_orientation": "选择入场朝向",
    "player_effect_target": "指定目标玩家",
    "play_cost_quote": "选择费用方案",
    "gear_discount_choice": "装备减费选择",
    "optional_play_xp": "经验值费用",
    "revival_trash_target": "选择废牌堆复活目标",
    "trigger_trash_banish_cost": "废牌堆放逐费用",
    "token_producer_mode": "选择产出效果",
    "token_producer_fee": "支付摸牌费用",
    "trigger_discard_cost": "触发弃牌费用",
    "hidden_capacity_evict": "腾出待命槽位",
    "token_play_replacement": "衍生物替代顺序",
    "token_play_to_replace": "选择被替代衍生物",
    "unique_turn_mode": "选择本回合效果",
    "deck_placement_card": "选择放回牌库的牌",
    "deck_placement_edge": "选择牌库顶或底",
    "chain_counter_unit_target": "选择保护/强化单位",
    "chain_counter_item_target": "选择反制目标",
    "battlefield_unit_action": "战场退回抉择",
    "trigger_mixed_kill_cost": "支付击杀费用",
    "deck_reveal_replacement_order": "揭示替代顺序",
    "deck_pre_reveal": "检视牌库顶",
    # —— Rust 引擎 Window 枚举变体（priority.rs）——
    "Main": "主要阶段",
    "ShowdownFocus": "交锋行动",
    "ShowdownPriority": "交锋响应",
    "SpellPriority": "连锁响应",
    "Showdown": "交锋",
    "ReadyToResolve": "准备结算",
    "Resolving": "结算中",
    "RevealedHand": "选择对手展示的手牌",
    "Predict": "洞察牌库顶",
    "CleaningUp": "清理中",
    "PlacingTriggers": "放置触发",
    "ResolveShowdownAttack": "结算交锋攻击",
    "FinishShowdown": "结束交锋",
    "BetweenTurns": "回合之间",
    "Ended": "对局结束",
}

#: 优先级窗口的操作说明（来自 ``riftbound_ui/match.js`` 的 ``WINDOWS`` 第二列）。
WINDOW_DESC_ZH: dict[str, str] = {
    "mulligan": "点击要换回牌库重摸的手牌（最多换 2 张），也可直接保留全部手牌。",
    "main": "点击手牌直接打出，或拖拽单位/卡牌到高亮区域。",
    "move_units": "直接在场上点击要一起移动的单位，再按空格确认。",
    "applied_move_payment": "确认支付移动所需费用，或放弃本次移动。",
    "showdown_focus": "你持有交锋主动权，可打出战术牌或让过。",
    "showdown_priority": "可响应当前交锋，或按空格让过。",
    "spell_priority": "双方依次让过后结算栈顶效果。",
    "declare_battlefield": "直接点击牌桌上的目标战场横幅。",
    "declare_targets": "直接在牌桌上点击发光的合法目标。",
    "choose_mode": "选择本次要执行的效果分支。",
    "activation_target": "直接在牌桌上点击发光的合法目标。",
    "orientation_action": "决定让目标变为活跃或休眠。",
    "declare_move_destination": "直接点击目标战场或基地。",
    "resolve_optional_move": "决定是否移动指定单位。",
    "inspected_deck_play_selection": "从检视的卡牌中选择一张操作。",
    "inspected_deck_play_confirmation": "决定是否打出所选卡牌。",
    "inspected_deck_play_funding": "选择可补足费用的资源异能。",
    "deck_prefix_choice": "选择摸起这张牌，或跳过摸牌。",
    "linked_permanent_play_selection": "选择一张合法卡牌打出，或放弃。",
    "instructed_hand_card": "选择一张符合条件的手牌打出，或放弃。",
    "waived_optional_play_cost": "选择是否支付可选附加费用。",
    "guess_card_type": "选择单位、装备或法术。",
    "choose_spell_name": "选择当前赛制中的一张法术。",
    "choose_tag_name": "选择一个卡牌标签。",
    "counter_unless_energy": "支付额外能量保留法术，或接受反制。",
    "burn_linked_trash_unit": "点击废牌堆中的单位打出，或放弃。",
    "delegated_effect_choice": "由当前玩家作出结算选择。",
    "movement_followup_mode": "选择双方弃牌或双方摸牌。",
    "movement_followup_ready_runes": "在符文区点击要准备的符文。",
    "instructed_play_destination": "直接点击目标战场或基地。",
    "token_destination": "直接点击衍生物要进入的区域。",
    "trigger_order": "选择下一个放入连锁栈的触发异能。",
    "optional_trigger": "决定是否发动该触发异能。",
    "trigger_fee": "选择支付费用或放弃触发。",
    "trigger_disempower_cost": "在场上点击一个已强化友方对象移除强化。",
    "trigger_recycle_unit_cost": "在场上点击另一个友方单位回收。",
    "trigger_discard": "在手牌中点击要弃置的牌。",
    "resource_payment": "可直接按空格自动支付符文，或先点击传奇/导能减费。",
    "unit_play_cost": "在场上点击用于支付费用的友方单位。",
    "attack_defender_kill": "在交锋战场点击一个要承受击杀的己方单位。",
    "token_accelerate": "可支付急速费用使该衍生单位活跃入场。",
    "pay_deflect": "决定是否支付指明该目标所需的偏折费用。",
    "combat_assignment": "在交锋战场点击下一个承受战斗伤害的单位。",
    "combat_assignment_priority": "选择优先结算的战斗伤害规则。",
    "combat_overflow_target": "点击承受多余伤害的单位。",
    "combat_overflow_amount": "选择本次分配的伤害点数。",
    "split_damage_assign": "为当前目标选择分配的伤害点数。",
    "damage_replacement_order": "选择最先应用的替代效果。",
    "choose_death_replacement": "决定是否应用死亡替代效果。",
    "pay_death_replacement": "选择支付费用保留，或继续结算死亡。",
    "equip_physical_cost": "点击用于支付此装备费用的卡牌。",
    "trash_recovery_discard_fee": "点击一张手牌弃置以发动效果，或放弃。",
    "choose_entry_orientation": "可选择活跃入场（本回合锁定移动）或常规入场。",
    "player_effect_target": "选择效果作用的玩家。",
    "play_cost_quote": "选择本次打出的最终费用方案。",
    "gear_discount_choice": "选择是否使用本次装备减费。",
    "optional_play_xp": "选择是否支付可选经验费用。",
    "revival_trash_target": "点击废牌堆中符合条件的单位。",
    "trigger_trash_banish_cost": "点击废牌堆中的一张牌放逐，或放弃异能。",
    "token_producer_mode": "选择生成金币或付费摸牌。",
    "token_producer_fee": "选择支付力量摸牌，或放弃。",
    "trigger_discard_cost": "点击手牌中的一张牌弃置。",
    "hidden_capacity_evict": "点击一张待命区的盖伏牌送入废牌堆。",
    "token_play_replacement": "选择优先应用的衍生物替代异能。",
    "token_play_to_replace": "选择要替换为机甲或复制的衍生物。",
    "unique_turn_mode": "选择本回合尚未用过的效果分支。",
    "deck_placement_card": "点击一张手牌放回主牌库。",
    "deck_placement_edge": "决定将该牌置于牌库顶还是牌库底。",
    "chain_counter_unit_target": "在场上点击友方目标单位。",
    "chain_counter_item_target": "在右侧连锁栈中点击要反制的法术或异能。",
    "battlefield_unit_action": "决定是否将目标单位退回手牌。",
    "trigger_mixed_kill_cost": "点击场上要击杀的友方单位或装备。",
    "deck_reveal_replacement_order": "选择先结算哪项揭示替代效果。",
    "deck_pre_reveal": "可选择回收此牌后再继续揭示。",
}

#: 规则事件 / 关键词标签到中文的映射（来自 ``riftbound_ui/match.js`` 的 ``RULE_LABELS``）。
RULE_LABEL_ZH: dict[str, str] = {
    "MatchStarted": "对局开始",
    "MatchEnded": "对局结束",
    "TurnStarted": "开始回合",
    "TurnEnded": "结束回合",
    "FirstPlayerDetermined": "先手已确定",
    "ZoneShuffled": "洗牌",
    "MulliganCompleted": "完成起手调度",
    "BattlefieldsSelected": "战场已选定",
    "CardsDrawn": "摸牌",
    "RiftboundRunesChanneled": "引导符文",
    "RunesChanneled": "引导符文",
    "ZoneMoved": "区域移动",
    "UnitPlayed": "打出单位",
    "GearPlayed": "打出装备",
    "SpellAnnounced": "施放法术入链",
    "SpellResolved": "法术结算",
    "SpellCountered": "法术被反制",
    "UnitAnnounced": "打出单位入链",
    "GearAnnounced": "打出装备入链",
    "AbilityAnnounced": "发动异能入链",
    "AbilityResolved": "异能结算",
    "UnitMoved": "单位移动",
    "UnitsMoved": "单位编队移动",
    "UnitKilled": "单位阵亡",
    "UnitBanished": "单位被放逐",
    "DamageDealt": "造成伤害",
    "DamagePrevented": "伤害被防止",
    "ScoreChanged": "比分变动",
    "PointScored": "占领得分",
    "BattlefieldControlChanged": "战场控制权易手",
    "ShowdownOpened": "开启战场交锋",
    "ShowdownClosed": "交锋结束",
    "TargetDeclared": "指定目标",
    "CardsDiscarded": "弃置卡牌",
    "CardsRecycled": "回收卡牌",
    "CardsRevealed": "揭示卡牌",
    "CardHidden": "置入待命区",
    "BattlefieldTargeted": "指定目标战场",
    "BattlefieldTargetInvalidated": "战场目标失效",
    "MoveDestinationDeclared": "选定移动目的地",
    "UnitMovedByEffect": "效果移动单位",
    "DeckCardBanished": "牌库卡牌被放逐",
    "InstructedPlayUnfinalized": "放弃额外打出",
    "BanishPlayPermissionGranted": "获得放逐区打出许可",
    "CardTypeGuessed": "猜测牌型",
    "CardsBurned": "燃烧牌库顶",
    "BurnOut": "牌库燃尽重洗",
    "UnitPlacedOnDeck": "单位放回牌库",
    "AbilityModeDeclared": "选定效果模式",
    "TrashCardReturned": "从废牌堆取回",
    "GearPlayDiscountUsed": "使用装备减费",
    "ChosenChampionRestored": "英雄返回统帅区",
    "gear_dies": "装备损毁",
    "UnitEmpowered": "强化单位",
    "UnitDisempowered": "移除强化",
    "UnitControlChanged": "控制权变更",
    "UnitRecalled": "单位召回手牌",
    "TrashBanishCostPaid": "放逐废牌支付费用",
    "AbilityCountered": "异能被反制",
    "ChainTargetDeclared": "指定连锁目标",
}

#: 席位自有区域的后缀到中文的映射（Rust 侧 ``SeatZone`` 的标签，见 public_description.rs）。
_ZONE_LABEL_ZH: dict[str, str] = {
    "hand": "手牌",
    "deck": "牌库",
    "base": "基地",
    "runes": "符文",
    "discard": "废牌堆",
    "banish": "放逐区",
    "champion": "英雄区",
    "legend": "传奇区",
    "chain": "连锁栈",
}

#: 匹配 ``"S<座位号> <区域名>"` 形式的区域串。
_SEAT_ZONE_RE = re.compile(r"^S(?P<seat>\d+)\s+(?P<label>[A-Za-z_]+)$")

#: 匹配战场区域名的几种写法：``battlefield.1``、``battlefield 1``、``BF1``。
_BATTLEFIELD_RE = re.compile(r"^(?:battlefield|BF)\s*\.?\s*(?P<index>\d+)$", re.IGNORECASE)


def phase_zh(value: str) -> str:
    """返回引擎阶段名的中文文案。

    Args:
        value: 引擎阶段名（``"Main"`）或工作台会话阶段名（``"main"`）。

    Returns:
        对应的中文阶段名；未知阶段名原样返回。
    """
    return PHASE_ZH.get(value, value)


def action_kind_zh(value: str) -> str:
    """返回动作种类的中文文案。

    Args:
        value: 动作种类名，可为 Rust 侧 ``action_kind``（``"PlayUnit"`）、
            旧版服务脚本别名（``"TapRune"`）或工作台动作 id（``"play_unit"`）。

    Returns:
        对应的中文动作名；未知动作种类原样返回。
    """
    return ACTION_KIND_ZH.get(value, value)


def window_zh(value: str) -> str:
    """返回优先级窗口名的中文标题。

    Args:
        value: 窗口名。可为裸名（``"main"`）、Rust 调试串（``"Main(SeatId(0))"`）
            或工作台窗口 id（``"showdown_focus"`）。

    Returns:
        对应的中文窗口标题；带括号参数时先按括号前的基名查表，查不到则整串原样返回。
    """
    base = value.split("(", 1)[0].strip()
    if base in WINDOW_ZH:
        return WINDOW_ZH[base]
    if base in PHASE_ZH:
        # 引擎有时把窗口写成裸阶段名（如 "Mulligan"、"Channel"）
        return PHASE_ZH[base]
    return value


def zone_zh(value: str, viewer_seat: int) -> str:
    """返回区域名的中文文案，并按观察者视角区分我方与对手。

    Args:
        value: 区域名。支持席位区域（``"S0 base"`、``"S1 hand"`）、裸区域名
            （``"base"`）与战场（``"battlefield.1"`、``"battlefield 1"`、``"BF1"`）。
        viewer_seat: 观察者席位号（0 或 1），用于区分我方与对手。

    Returns:
        对应的中文区域名；未知区域名原样返回。
    """
    text = value.strip()
    battlefield = _BATTLEFIELD_RE.match(text)
    if battlefield is not None:
        return f"战场 {battlefield.group('index')}"
    seat_zone = _SEAT_ZONE_RE.match(text)
    if seat_zone is not None:
        label = _ZONE_LABEL_ZH.get(seat_zone.group("label").lower())
        if label is not None:
            seat = int(seat_zone.group("seat"))
            return f"{seat_zh(seat, viewer_seat)}{label}"
    bare = _ZONE_LABEL_ZH.get(text.lower())
    if bare is not None:
        return bare
    return value


def seat_zh(seat: int, viewer_seat: int) -> str:
    """返回席位相对观察者的中文称谓。

    Args:
        seat: 席位号（0 或 1）。
        viewer_seat: 观察者席位号（0 或 1）。

    Returns:
        观察者自身席位返回 ``"我方"`，另一席位返回 ``"对手"`。
    """
    return "我方" if seat == viewer_seat else "对手"


def domain_zh(index: int) -> str:
    """返回领域索引对应的中文名。

    索引按引擎数组的领域顺序解释（见 ``ENGINE_DOMAIN_ZH``）。

    Args:
        index: 领域索引，取值范围为 0 到 5。

    Returns:
        领域的中文名；索引越界时返回索引本身的字符串形式。
    """
    if 0 <= index < len(ENGINE_DOMAIN_ZH):
        return ENGINE_DOMAIN_ZH[index]
    return str(index)
