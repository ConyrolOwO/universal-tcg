"""把已审查的简中招式模板绑定到印刷战斗参数。未匹配的整句必须留待复核。"""

import re

from .energy_attacks import energy_attack
from .printed_attacks import printed_attack

ELEMENT = dict(
    zip(
        "GRWLPFDMNC",
        [
            "Grass",
            "Fire",
            "Water",
            "Lightning",
            "Psychic",
            "Fighting",
            "Darkness",
            "Metal",
            "Dragon",
            "Colorless",
        ],
        strict=True,
    )
)
CN = dict(zip("GRWLPFDMNC", "草火水雷超斗恶钢龙无", strict=True))
CONDITIONS = {"中毒": 1, "灼伤": 2, "睡眠": 4, "麻痹": 8, "混乱": 16}
SIMPLE = {
    "在下一个对手的回合结束时将受到这个招式影响的宝可梦以及放于其身上的全部的卡牌放于弃牌区。": "expire",
    "选择自己的1张手牌放于弃牌区。然后对手选择对手自己的1张手牌放于弃牌区。": "both_discard",
    "在下一个对手的回合这只宝可梦不受到对手宝可梦所使用招式的效果影响。": "guard_effects",
    (
        "在下一个对手的回合当这只宝可梦受到招式的伤害时将与受到的伤害数值相同的伤害指示物放置于使用了招式的宝可梦身上。"
    ): "mirror",
    "令对手的战斗宝可梦陷入【混乱】状态。在下一个对手的回合受到这个招式影响的宝可梦无法撤退。": "confuse_trap",
    "若希望可将场上的竞技场放于弃牌区。": "may_clear",
    "将这只宝可梦与备战宝可梦互换。然后对手将其战斗宝可梦与备战宝可梦互换。": "switch_both",
    "在下一个对手的回合将对手抛掷的硬币的结果全部视作反面。": "force_tails",
    "选择自己牌库中1张从这只宝可梦进化而来的卡牌放于这只宝可梦身上进行进化。并重洗牌库。": "evolve",
    "抛掷1次硬币如果为正面则选择对手战斗宝可梦身上附着的1个能量转附于对手的备战宝可梦身上。": "shift_heads",
    "将场上的竞技场放于弃牌区。": "clear_stadium",
    "在造成伤害前将放于对手战斗宝可梦身上的「宝可梦道具」放于弃牌区。": "strip_tool",
    "这个招式的伤害不计算弱点、抗性以及对手战斗宝可梦身上所附加的效果。": "shred",
    "令对手的战斗宝可梦陷入【中毒】状态。在下一个对手的回合受到这个招式影响的宝可梦无法撤退。": "poison_trap",
    "在下一个对手的回合受到这个招式影响的【基础】宝可梦无法使用招式。": "disable_basic",
    "如果对手的战斗宝可梦身上没有放置伤害指示物的话则这个招式失败。": "fail_fresh",
    "在下一个对手的回合对手无法从手牌使出物品。": "item_lock",
    "在下一个对手的回合受到这个招式影响的宝可梦在使用招式时对手将抛掷1次硬币。如果为反面则那个招式失败。": "fog",
    (
        "抛掷1次硬币如果为反面则这个招式失败。如果为正面则在下一个对手的回合这只宝可梦不受到招式的伤害和效果影响。"
    ): "risk_guard",
    "查看对手的手牌。": "peek",
    "在下一个对手的回合受到这个招式影响的宝可梦无法使用招式。": "disable",
    "抛掷1次硬币如果为正面则在下一个对手的回合这只宝可梦不受到招式的伤害。": "guard_heads",
    "在下一个对手的回合这只宝可梦不会受到【基础】宝可梦的招式的伤害。": "guard_basic",
    "恢复这只宝可梦的全部特殊状态。": "cure",
    "抛掷1次硬币如果为反面则在下一个自己的回合这只宝可梦无法使用招式。": "rest_tails",
    "抛掷1次硬币如果为正面则选择对手的1只备战宝可梦将其与战斗宝可梦互换。": "gust_heads",
    "抛掷硬币直到出现反面从自己牌库上方抽取与出现正面次数相同数量的卡牌。": "lucky_draw",
    "在下一个自己的回合这只宝可梦无法使用招式。": "rest",
    "在下一个对手的回合受到这个招式影响的宝可梦无法撤退。": "no_retreat",
    "这个招式的伤害不计算抗性。": "ignore_resistance",
    "这个招式的伤害不计算对手战斗宝可梦身上所附加的效果。": "pierce",
    "抛掷1次硬币如果为反面则这个招式失败。": "fail_tails",
    "将这只宝可梦身上附着的能量全部放于弃牌区。": "discard_all",
    "将这只宝可梦与备战宝可梦互换。": "switch",
    "将对手的战斗宝可梦与备战宝可梦互换。[放于战斗场的宝可梦由对手选择。]": "force_switch",
    "选择对手的1只备战宝可梦将其与战斗宝可梦互换。": "gust",
    "回复这只宝可梦与给对手战斗宝可梦造成的伤害相同数值的HP。": "drain",
}
DOUBLE = (
    (
        r"如果对手的战斗宝可梦为【([12])阶进化】宝可梦的话则追加造成(\d+)伤害。",
        "vs_stage",
    ),
    (r"如果对手的手牌在(\d+)张及以下的话则追加造成(\d+)伤害。", "small_hand"),
    (
        r"给对手的(\d+)只备战宝可梦也各造成(\d+)伤害。\[备战宝可梦不计算弱点、抗性。\]",
        "bench_group",
    ),
    (r"给对手的(\d+)只宝可梦身上放置(\d+)个伤害指示物。", "place_group"),
)
SINGLE = (
    (
        r"在下一个对手的回合结束时将(\d+)个伤害指示物放置于受到这个招式影响的宝可梦身上。",
        "delayed_counters",
    ),
    (r"选择对手战斗宝可梦身上附着的(\d+)个能量放回对手的手牌。", "return_foe"),
    (r"若希望可选择对手战斗宝可梦身上附着的(\d+)个能量放回对手的手牌。", "may_return"),
    (
        r"在上一个对手的回合如果(?:因为招式的伤害而导致自己的宝可梦|自己的宝可梦受到招式的伤害而)【昏厥】的话则追加造成(\d+)伤害。",
        "revenge",
    ),
    (
        r"如果因为这个招式的伤害对手的宝可梦【昏厥】的话则多拿取(\d+)张奖赏卡。",
        "extra_prize",
    ),
    (
        r"在下一个自己的回合这只宝可梦所使用的招式给对手战斗宝可梦造成的伤害「\+(\d+)」。",
        "boost_next",
    ),
    (
        r"在下一个对手的回合受到这个招式影响的宝可梦使用招式所需能量和【撤退】所需能量各增加(\d+)个【无】能量。",
        "burden",
    ),
    (r"追加造成自己弃牌区中【超】宝可梦的张数×(\d+)伤害。", "trash_psychic"),
    (
        r"抛掷(\d+)次硬币选择对手战斗宝可梦身上附着的与出现正面次数相同数量的能量放于弃牌区。",
        "remove_heads",
    ),
    (
        r"在下一个自己的回合受到这个招式影响的宝可梦所受到的招式的伤害「\+(\d+)」。",
        "vulnerable",
    ),
    (
        r"选择自己牌库中最多(\d+)张【基础】宝可梦的「大吾的宝可梦」放于备战区。并重洗牌库。",
        "call_steven",
    ),
    (
        r"在不看正面的前提下选择对手(\d+)张手牌查看该卡牌的正面后放回对手牌库并重洗牌库。",
        "blind_return",
    ),
    (
        r"这个招式的伤害会被减少相当于对手战斗宝可梦【撤退】所需能量数量×(\d+)的数值。",
        "minus_retreat",
    ),
    (r"如果这只宝可梦身上放有「宝可梦道具」的话则追加造成(\d+)伤害。", "has_tool"),
    (r"如果自己的手牌张数与对手的手牌张数相同的话则追加造成(\d+)伤害。", "equal_hand"),
    (r"如果对手的战斗宝可梦处于特殊状态的话则追加造成(\d+)伤害。", "vs_status"),
    (r"如果这只宝可梦身上附着了特殊能量的话则追加造成(\d+)伤害。", "has_special"),
    (r"在这个回合如果从手牌使出了支援者的话则追加造成(\d+)伤害。", "after_support"),
    (
        r"在下一个对手的回合当这只宝可梦受到招式的伤害时将(\d+)个伤害指示物放置于使用了招式的宝可梦身上。",
        "counter",
    ),
    (
        r"令对手的战斗宝可梦陷入【中毒】状态。因这个【中毒】而放置的伤害指示物数量变为(\d+)个。",
        "toxic",
    ),
    (r"回复这只宝可梦「(\d+)」HP并恢复其所有特殊状态。", "heal_cure"),
    (r"给对手的战斗宝可梦身上放置(\d+)个伤害指示物。", "place"),
    (
        r"回复这只宝可梦「(\d+)」HP。在下一个自己的回合这只宝可梦无法撤退。",
        "heal_stationary",
    ),
    (r"从牌库上方抽取卡牌直到自己的手牌变为(\d+)张为止。", "draw_to"),
    (r"选择对手战斗宝可梦身上附着的(\d+)个特殊能量放于弃牌区。", "remove_special"),
    (r"在不看对手手牌正面的前提下选择其中(\d+)张放于弃牌区。", "blind_discard"),
    (
        r"给对手所有宝可梦各造成(\d+)伤害。\[备战宝可梦不计算弱点、抗性。\]",
        "spread_all",
    ),
    (r"抛掷硬币直到出现反面(?:追加)?造成正面次数×(\d+)伤害。", "until_tails"),
    (
        r"选择对手的1只备战宝可梦将其与战斗宝可梦互换。然后给新出场的宝可梦造成(\d+)伤害。",
        "gust_hit",
    ),
    (
        r"如果对手的战斗宝可梦是「宝可梦【ex】(?:・V|・【V】)?」的话则追加造成(\d+)伤害。",
        "vs_ex",
    ),
    (r"如果对手的战斗宝可梦为进化宝可梦的话则追加造成(\d+)伤害。", "vs_evolution"),
    (r"如果对手的战斗宝可梦为【基础】宝可梦的话则追加造成(\d+)伤害。", "vs_basic"),
    (r"如果对手的战斗宝可梦处于【中毒】状态的话则追加造成(\d+)伤害。", "vs_poison"),
    (
        r"如果自己的剩余奖赏卡张数比对手的剩余奖赏卡张数多的话则追加造成(\d+)伤害。",
        "behind",
    ),
    (r"如果这只宝可梦身上放置有伤害指示物的话则追加造成(\d+)伤害。", "wounded"),
    (
        r"如果自己的备战宝可梦身上放置有伤害指示物的话则追加造成(\d+)伤害。",
        "bench_wounded",
    ),
    (
        r"如果对手的战斗宝可梦身上放置有伤害指示物的话则追加造成(\d+)伤害。",
        "damaged_target",
    ),
    (r"将自己牌库上方的?(\d+)张卡牌放于弃牌区。", "self_mill"),
    (r"将对手牌库上方的(\d+)张卡牌放于弃牌区。", "mill"),
    (
        r"在下一个对手的回合受到这个招式影响的宝可梦所使用的?招式的伤害「-(\d+)」。",
        "weaken",
    ),
    (r"回复自己1只宝可梦「(\d+)」HP。", "heal_one"),
    (r"回复自己1只备战宝可梦「(\d+)」HP。", "heal_bench"),
    (r"将自己所有宝可梦的HP各回复「(\d+)」。", "heal_team"),
    (r"令这只宝可梦陷入【睡眠】状态。回复这只宝可梦「(\d+)」HP。", "sleep_heal"),
    (r"选择这只宝可梦身上附着的(\d+)个能量放回手牌。", "recall"),
    (r"对手选择对手自己的(\d+)张手牌放于弃牌区。", "discard_hand"),
    (
        r"给自己所有的?备战宝可梦也各造成(\d+)伤害。\[备战宝可梦不计算弱点、抗性。\]",
        "friendly_spread",
    ),
    (
        r"给自己的1只备战宝可梦也造成(\d+)伤害。\[备战宝可梦不计算弱点、抗性。\]",
        "friendly_hit",
    ),
    (
        r"这个招式的伤害会被减少相当于这只宝可梦身上放置的伤害指示物数量×(\d+)的数值。",
        "minus_damage",
    ),
    (r"查看对手的手牌造成其中训练家张数×(\d+)伤害。", "peek_trainers"),
    (r"从自己牌库上方抽取(\d+)张卡牌。", "draw"),
    (r"将对手牌库上方(\d+)张卡牌放于弃牌区。", "mill"),
    (r"回复这只宝可梦「(\d+)」HP。", "heal"),
    (r"给这只宝可梦也造成(\d+)伤害。", "recoil"),
    (r"抛掷1次硬币如果为正面则追加造成(\d+)伤害。", "bonus_heads"),
    (r"在下一个对手的回合这只宝可梦所受到的招式的伤害「-(\d+)」。", "shield"),
    (r"选择这只宝可梦身上附着的(\d+)个能量放于弃牌区。", "discard"),
    (r"选择对手战斗宝可梦身上附着的(\d+)个能量放于弃牌区。", "remove"),
    (
        r"选择自己牌库中(?:的|最多)?(\d+)张【基础】宝可梦放于备战区。并重洗牌库。",
        "call",
    ),
    (
        r"给对手的1只备战宝可梦也?造成(\d+)伤害。\[备战宝可梦不计算弱点、抗性。\]",
        "bench_hit",
    ),
    (
        r"给对手(?:的)?所有的?备战宝可梦也?各造成(\d+)伤害。\[备战宝可梦不计算弱点、抗性。\]",
        "spread",
    ),
    (r"若这只宝可梦身上放置有伤害指示物则追加造成(\d+)伤害。", "wounded"),
    (r"若对手的战斗宝可梦身上放置有伤害指示物则追加造成(\d+)伤害。", "damaged_target"),
    (r"反复抛掷硬币直到出现反面为止。造成正面次数×(\d+)伤害。", "until_tails"),
)
FACTORS = {
    "对手战斗宝可梦所处于的特殊状态数量": "status_count",
    "自己弃牌区中名字中带有「火箭队」的支援者张数": "rocket_support",
    "自己所有宝可梦身上放有的「宝可梦道具」数量": "count_tools",
    "自己手牌张数": "count_hand",
    "自己弃牌区中拥有招式「团结之翼」的宝可梦的张数": "wings",
    "自己已经获得的奖赏卡张数": "taken",
    "对手已经获得的奖赏卡张数": "their_taken",
    "自己弃牌区中能量张数": "trashed_energy",
    "自己场上的宝可梦数量": "own_field",
    "双方备战宝可梦数量": "both_bench",
    "对手战斗宝可梦【撤退】所需能量数量": "retreat",
    "对手所有宝可梦身上附着的能量数量": "field_energy",
    "对手所有宝可梦身上放置的伤害指示物数量": "field_damage",
    "自己场上的拥有招式「轮唱」的宝可梦数量": "chorus",
    "自己备战宝可梦数量": "own_bench",
    "对手备战宝可梦数量": "their_bench",
    "这只宝可梦身上放置的伤害指示物数量": "own_damage",
    "对手战斗宝可梦身上放置的伤害指示物数量": "their_damage",
    "这只宝可梦身上附着的能量数量": "own_energy",
    "对手战斗宝可梦身上附着的能量数量": "their_energy",
}
COIN = "抛掷1次硬币如果为正面则"


def _parse(name, text):
    if not text:
        return "hit", 0, 0
    if text in SIMPLE:
        return SIMPLE[text], 0, 0
    if text == f"在下一个自己的回合这只宝可梦无法使用「{name}」。":
        return "locks_move", 0, 0
    if text == "若希望可将这只宝可梦与备战宝可梦互换。":
        return "switch", 0, 1
    for regex, kind in DOUBLE:
        if m := re.fullmatch(regex, text):
            return kind, int(m[2]), int(m[1])
    types = "斗雷超草火水恶钢"
    if m := re.fullmatch(r"将(\d+)个伤害指示物以任意方式放置于对手的(备战)?宝可梦身上。", text):
        return "allocate", int(m[1]), int(bool(m[2]))
    if m := re.fullmatch(r"选择这只宝可梦身上附着的(\d+)个能量转附于备战宝可梦身上。", text):
        return "transfer", int(m[1]), 0
    if text == "将这只宝可梦身上附着的所有能量以任意方式转附于备战宝可梦身上。":
        return "transfer", 60, 0
    if text == "将这只宝可梦身上附着的所有能量转附于1只备战宝可梦身上。":
        return "transfer", 60, 1
    if m := re.fullmatch(
        r"选择自己(牌库|弃牌区|手牌)中(最多|的)?(\d+张|任意数量的)(基本能量|「基本【[斗雷超草火水恶钢]】能量」)(以任意方式)?附着于(自己|自己的|这只)?(1只)?(备战)?宝可梦身上。(并重洗牌库。)?",
        text,
    ):
        if (m[1] == "牌库") != bool(m[9]):
            return None
        limit = 60 if m[3] == "任意数量的" else int(m[3][:-1])
        element = 8 if m[4] == "基本能量" else types.index(m[4][4])
        source = {"牌库": "deck", "弃牌区": "trash", "手牌": "hand"}[m[1]]
        if m[2] == "最多" or limit == 60 or source == "deck":
            source += "_up"
        target = "self" if m[6] == "这只" else "bench" if m[8] else "field"
        if m[7]:
            target += "_one"
        if limit == 1 or m[5] or m[7] or target == "self":
            return f"attach_{source}_{target}", limit, element
    if m := re.fullmatch(r"(?:若希望可)?选择自己牌库中任意卡牌最多(\d+)张加入手牌。并重洗牌库。", text):
        return "find", int(m[1]), 9
    if m := re.fullmatch(
        r"如果对手的战斗宝可梦(?:为|是)【([斗雷超草火水恶钢无龙])】宝可梦的话则追加造成(\d+)伤害。",
        text,
    ):
        return "vs_type", int(m[2]), (types + "无龙").index(m[1])
    if m := re.fullmatch(
        r"抛掷1次硬币如果为正面则选择自己牌库中最多(\d+)张「基本【([斗雷超草火水恶钢])】能量」附着于这只宝可梦身上。并重洗牌库。",
        text,
    ):
        return "charge_heads", int(m[1]), types.index(m[2])
    if m := re.fullmatch(
        r"如果这只宝可梦身上附着了【([斗雷超草火水恶钢])】能量的话则追加造成(\d+)伤害。",
        text,
    ):
        return "has_type", int(m[2]), types.index(m[1])
    if m := re.fullmatch(r"选择这只宝可梦身上附着的(\d+)个【([斗雷超草火水恶钢])】能量放于弃牌区。", text):
        return "discard_type", int(m[1]), types.index(m[2])
    for regex, kind in SINGLE:
        if m := re.fullmatch(regex, text):
            return kind, int(m[1]), 0
    if m := re.fullmatch(r"抛掷(\d+)次硬币(?:追加)?造成正面次数×(\d+)伤害。", text):
        return "heads", int(m[2]), int(m[1])
    if (m := re.fullmatch(r"(?:追加)?造成(.+)×(\d+)伤害。", text)) and m[1] in FACTORS:
        return FACTORS[m[1]], int(m[2]), 0
    if m := re.fullmatch(r"给对手的(\d+)只宝可梦各?造成(\d+)伤害。\[备战宝可梦不计算弱点、抗性。\]", text):
        return "targets", int(m[2]), int(m[1])
    if m := re.fullmatch(r"令这只宝可梦陷入【(混乱|中毒|睡眠|麻痹|灼伤)】状态。", text):
        return "self_condition", CONDITIONS[m[1]], 0
    if m := re.fullmatch(
        r"选择自己(牌库|弃牌区)中(的|最多)?(\d+)张(基本能量|宝可梦|支援者|物品|【基础】宝可梦|进化宝可梦|竞技场|宝可梦道具|能量)在给对手看过之后加入手牌。(并重洗牌库。)?",
        text,
    ):
        deck = m[1] == "牌库"
        if deck == bool(m[5]):
            return (
                ("find" if deck else "recover_up_to" if m[2] == "最多" else "recover"),
                int(m[3]),
                [
                    "基本能量",
                    "宝可梦",
                    "支援者",
                    "物品",
                    "【基础】宝可梦",
                    "进化宝可梦",
                    "竞技场",
                    "宝可梦道具",
                    "能量",
                ].index(m[4]),
            )
    if m := re.fullmatch(
        r"选择自己(牌库|弃牌区)中(?:的)?(\d+)张「基本【(.)】能量」附着于这只宝可梦身上。(并重洗牌库。)?",
        text,
    ):
        deck = m[1] == "牌库"
        if deck == bool(m[4]) and m[3] in "草火水雷超斗恶钢":
            return (
                ("charge" if deck else "recharge"),
                int(m[2]),
                "斗雷超草火水恶钢".index(m[3]),
            )
    if (m := re.fullmatch(r"(?:追加)?造成这只宝可梦身上附着的【(.)】能量数量×(\d+)伤害。", text)) and m[
        1
    ] in "草火水雷超斗恶钢":
        return "energy_type", int(m[2]), "斗雷超草火水恶钢".index(m[1])
    coin = int(text.startswith(COIN))
    plain = text.removeprefix(COIN)
    if re.fullmatch(r"在下一个对手的回合这只宝可梦不会?受到招式的伤害和效果影响。", plain):
        return ("protect_heads" if coin else "protect"), 0, 0
    if m := re.fullmatch(r"令对手的战斗宝可梦陷入【(.+?)】状态。", plain):
        bits = 0
        for state in re.split("】(?:和|、)【", m[1]):
            if state not in CONDITIONS:
                return None
            bits |= CONDITIONS[state]
        if (bits & 28).bit_count() <= 1:
            return "condition", bits, coin
    if m := re.fullmatch(r"选择对手战斗宝可梦身上附着的(\d+)个能量放于弃牌区。", plain):
        return "remove", int(m[1]), coin
    return None


def compile_attack(attack: dict) -> dict | None:
    """校验招式的整句、属性、数值及运算符，输出冻结包字段

    Args:
        attack: 本地卡源中的单个招式。
    Returns:
        可执行的印刷参数，未完整匹配时返回 None。
    """
    name, damage = attack["name"], attack["damage"]
    text = re.sub(r"[\s，,]", "", attack["text"])
    if not name or not re.fullmatch(r"\d+[+×-]?", damage or "0") or not set(attack["cost"]) <= ELEMENT.keys():
        return None
    result = energy_attack(attack) or _parse(name, text) or printed_attack(name, text)
    if not result or (not damage and not text):
        return None
    kind, value, n = result
    if damage.endswith("-") != kind.startswith("minus_"):
        return None
    if damage.endswith("+") and "追加造成" not in text:
        return None
    if damage.endswith("×") and "×" not in text:
        return None
    if damage.endswith(("+", "×", "-")) and not value:
        return None
    if damage.endswith("×") and int(damage[:-1]) != value:
        return None
    amount = 0 if damage.endswith("×") else int(damage.rstrip("+-") or "0")
    return {
        "name": name,
        "cost": [ELEMENT[e] for e in attack["cost"]],
        "damage": {"kind": "fixed", "value": amount},
        "text": "",
        "technique": {"kind": kind, "value": value, "n": n},
    }
