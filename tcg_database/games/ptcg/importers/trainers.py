"""将已核对的简中物品与支援者编译为通用 PlaySpec 和结算指令。"""

import hashlib
import json

import yaml

# 包含特性文本的印刷签名。相同名称出现未核对版本时不自动沿用。
FOSSILS = {
    ("卡比兽娃娃", "4fab4fe6bffaccfe"): "setup_doll",
    ("古老的背盖化石", "9a59fafd3a78ebbf"): "guard_effects",
    ("古老的羽毛化石", "2353d474ffc5135c"): "bench_guard",
    ("古老的根状化石", "8a74f746c18f5fbe"): "basic_cost",
    ("古老的贝壳化石", "8fa534e7372be634"): "stadium_lock",
    ("古老的甲壳化石", "27b5b76b49b36f25"): "shell_armor",
    ("古老的秘密琥珀", "d55ae0037e42089b"): "guard_abilities",
}

FLIPS = {
    "火箭队的惊吓炸弹": 1,
    "粉碎之锤": 1,
    "宝可梦捕捉器": 1,
    "精灵球": 1,
    "胜利之印": 1,
    "野餐女孩": 1,
    "婉龙": 1,
    "火箭队的超级球": 1,
    "青木": 1,
    "能量贴纸": 1,
    "能量硬币": 2,
    "送货无人机": 2,
}


def fossil_rule(card: dict) -> str | None:
    """匹配已核对的古老化石规则

    Args:
        card: 简中标准赛制导入记录。

    Returns:
        物品在场上作为宝可梦时的特性标识。其他记录返回 None。
    """
    if card["kind"] != "item" or not card["name"].startswith(("古老的", "卡比兽娃娃")):
        return None
    text = card["text"] + json.dumps(card["abilities"], ensure_ascii=False, sort_keys=True)
    return FOSSILS.get((card["name"], hashlib.sha256(text.encode()).hexdigest()[:16]))


def trainer_tags(card: dict) -> list[str]:
    """为牌库检索和出牌窗口提取公开的印刷标记

    Args:
        card: 简中标准赛制卡牌行。

    Returns:
        附加到 subtypes 的筛选值，供同一规则包中的表达式和时机校验读取。
    """
    name = card["name"]
    tags = []
    if name in {"宝可生机剂A", "中立中心"}:
        tags.append("LockedDiscard")
    if name == "公民馆":
        tags.append("CommunityCenter")
    if card["kind"] == "pokemon" and "厄诡椪" in name and "ex" in card["tags"]:
        tags.append("OgerponEx")
    modifiers = {
        "火箭队的妨碍机器人": "InspectSwap",
        "泰姆": "GuessHp",
        "空手道王的修炼": "Bonus40",
        "乌栗": "BonusOrSwitch",
        "阿蜜的目光": "GuardNextTurn",
        "也慈": "NoAttack",
        "白蕾雅": "TeraPrize",
        "纳莉": "DiscardAtEnd",
        "滑稽演员": "FlipAfterBothDecks",
        "朵拉塞娜": "FlipAfterDeck",
        "悟松": "FlipBothAfterHands",
    }
    if name in modifiers:
        tags.append(modifiers[name])
    if card["kind"] == "tool" and "招式学习器" in name:
        tags.append("TechnicalMachine")
    if card["kind"] == "pokemon":
        if "ex" in card["tags"]:
            tags.append("RuleBox")
        for prefix in ("火箭队", "阿响", "赫普", "派帕", "N"):
            if name.startswith(f"{prefix}的"):
                tags.append(prefix if prefix != "N" else "N的")
    elif card["kind"] in {"supporter", "item"}:
        if fossil_rule(card):
            tags.append("Fossil")
        if name in {"鼓励信", "梅洛可", "八朔", "不公印章", "火箭队的阿波罗"}:
            tags.append("RocketKnockout" if name == "火箭队的阿波罗" else "AfterKnockout")
        if name in {"宝可梦旋风回收机", "牡丹"}:
            tags.append("ReturnAttachments")
        if name in {"牡丹", "弗图博士的剧本", "宝可梦旋风回收机"}:
            tags.append("ReturnPokemon")
        if name in RECOVERY:
            tags.append("RecoverHand" if RECOVERY[name][2] == "hand" else "RecycleDeck")
        if name in {"超级能量回收", "瓢太"}:
            tags.append("RecoverHand")
        if name in {"悠闲尾草", "坂木的领导力"}:
            tags.append("ReturnEnemyEnergy")
        if name in {
            "顶尖捕捉器",
            "莱姆",
            "婉龙",
            "宝可梦捕捉器",
            "火箭队的坂木",
            "老大的指令",
            "反击捕捉器",
            "琉琪亚的展现",
        }:
            tags.append("ForceSwitch")
        if name in {"危险光线", "火箭队的惊吓炸弹"}:
            tags.append("AffectPokemon")
        if name in FLIPS:
            tags.append("FlipOnce" if FLIPS[name] == 1 else "FlipTwice")
        if "火箭队" in name:
            tags.append("火箭队")
        if name in {"妮莫", "帕底亚的学生"}:
            tags.append(name)
        if name in {"丹瑜", "火箭队的兰斯"}:
            tags.append("FirstTurn")
        if name in {"支援按铃", "悠闲尾草"}:
            tags.append("SecondTurnOnly")
        if name in {"阿枫", "订购箱"}:
            tags.append("EndTurn")
    return tags


class _Dumper(yaml.SafeDumper):
    # 复用的表达式是独立的 IR 树，输出展开后的节点以便逐卡审计。
    def ignore_aliases(self, data):
        return True


def _node(kind, **fields):
    return {"kind": kind, **fields}


ACTOR = _node("actor")
OPPONENT = _node("opponent", player=ACTOR)
SOURCE = _node("self")
ANY = _node("any")
CURRENT = _node("current_target")


def _zone(name, owner=ACTOR):
    return _node("owned", zone=name, owner=owner)


def _members(name, owner=ACTOR, predicate=ANY):
    return _node("zone_members", zone=_zone(name, owner), filter=predicate)


def _in(name, owner=ACTOR):
    return _node("in_zone", zone=_zone(name, owner))


def _all(*filters):
    return _node("all", filters=list(filters))


def _either(*filters):
    return _node("any_of", filters=list(filters))


def _has(value, field="subtypes"):
    return _node("printed_list_contains", field=field, value=value)


def _num(value):
    return _node("constant", value=value) if isinstance(value, int) else value


def _count(entities):
    return _node("count", entities=entities)


def _compare(left, comparison, right):
    return _node("compare", comparison=_node(comparison), left=_num(left), right=_num(right))


def _positive(entities):
    return _compare(_count(entities), "greater", 0)


def _compute(operation, left, right):
    return _node(operation, left=_num(left), right=_num(right))


def _room(owner=ACTOR):
    limit = _node("player_metric", player=owner, metric="bench_limit")
    return _compute("subtract", limit, _count(_members("bench", owner)))


def _if(condition, yes, no):
    return _node("if", condition=condition, then=_num(yes), **{"else": _num(no)})


def _register(name):
    return _node("register", name=name)


def _emit(kind, **fields):
    return {"op": "emit_intent", "intent": _node(kind, **fields)}


def _move(cards, to, player=ACTOR):
    return _emit("move", cards=cards, to=_zone(to, player), position="bottom")


def _shuffle(player=ACTOR, zone="deck"):
    return _emit("shuffle", zone=_zone(zone, player))


def _draw(n, player=ACTOR):
    return _emit("draw", player=player, count=_num(n))


def _select(predicate, count, bind="chosen", *, private=False, player=ACTOR):
    return {
        "op": "select_cards",
        "player": player,
        "filter": predicate,
        "count": list(count),
        "visibility": "private_search" if private else "public",
        "bind": bind,
    }


def _each(entities, bind, *body):
    return {"op": "for_each", "entities": entities, "bind": bind, "body": list(body)}


def _exists(predicate):
    return _positive(_node("matching", filter=predicate))


def _branch(condition, yes, no=None):
    return {"op": "branch", "condition": condition, "then": yes, "else": no or []}


MON = _node("card_type", card_type="pokemon")
TRAINER = _node("card_type", card_type="trainer")
ENERGY = _node("card_type", card_type="energy")
BASIC_ENERGY = _all(ENERGY, _has("Basic"))
BASIC = _all(MON, _has("Basic"))
FIELD_BASIC = _either(BASIC, _has("Fossil"))
EVOLUTION = _all(MON, _has("Evolution"))
SUPPORTER = _all(TRAINER, _has("Supporter"))
RECOVERABLE = _either(MON, BASIC_ENERGY)
ORDINARY = _all(MON, _node("not", filter=_has("RuleBox")))
DECK = _members("deck")
HAND = _members("hand")
BENCH = _members("bench")
FIELD = _either(_in("active"), _in("bench"))
ROOT = _node("root_candidate")
PRIZES = _count(_members("prize"))
THEIR_PRIZES = _count(_members("prize", OPPONENT))
HAS_DECK = _positive(DECK)
BEHIND = _compare(PRIZES, "greater", THEIR_PRIZES)
ANY_PLAYER_CAN_DRAW = _node(
    "any",
    conditions=[
        HAS_DECK,
        _compare(_count(HAND), "greater", 1),
        _positive(_members("deck", OPPONENT)),
        _positive(_members("hand", OPPONENT)),
    ],
)


def _make(card, body, *requirements, discard=0, destination="discard"):
    condition = _node("zone_equals", left=_node("entity_zone", entity=SOURCE), right=_zone("hand"))
    play = {
        "default": {
            "origin_zones": ["hand"],
            "timing": _node("named", timing="own_main"),
            "condition": _node("all", conditions=[condition, *requirements]),
        },
    }
    if discard:
        payment = _node(
            "object",
            action=_node("discard"),
            candidates=_all(_in("hand"), _node("not", filter=_node("entity", entity=SOURCE))),
            count=[discard, discard],
        )
        if card["name"] == "超级能量回收":
            payment["bind"] = "paid"
        play["additional_cost"] = {"stages": [{"payments": [payment]}]}
    finish = [_move(_node("entities", entities=[SOURCE]), destination)] if destination else []
    program = {
        "card": card["id"],
        "play": play,
        "effects": [_node("resolve", id="trainer", body=[*body, *finish])],
    }
    return yaml.dump(program, Dumper=_Dumper, allow_unicode=True, sort_keys=False)


def _search(
    card,
    *groups,
    discard=0,
    prefix=None,
    bench=False,
    private=False,
    extra=None,
    before=None,
):
    # 先私下查看牌库。多类检索使用同一次查看和重洗，各类过滤条件互斥。
    scope = _node("zone_prefix", zone=_zone("deck"), count=prefix) if prefix else DECK
    body = list(before or [])
    if prefix and len(groups) > 1:
        # 先冻结首次查看的范围，第一次取走卡牌后不补入新的牌顶。
        body.append(
            {
                "op": "bind",
                "bind": "inspected",
                "value": _node("entity_set", value=scope),
            }
        )
        scope = _register("inspected")
    body.append(_emit("reveal", cards=scope, audience=_node("players", players=[ACTOR])))
    for index, (predicate, maximum) in enumerate(groups):
        selector = _all(_in("deck"), _node("in_set", entities=scope)) if prefix else _in("deck")
        bind = f"found_{index}"
        choose = _select(_all(selector, predicate), (0, maximum), bind, private=True)
        # 满四格备战时，友好宝芬只允许放入一只。
        if bench and maximum == 2:
            choose = _branch(
                _compare(_room(), "equal", 1),
                [
                    _select(_all(selector, predicate), (0, 1), bind, private=True),
                    _move(_register(bind), "bench"),
                ],
                [choose, _move(_register(bind), "bench")],
            )
            body.append(choose)
            continue
        body.append(choose)
        if not private and not bench:
            body.append(_emit("reveal", cards=_register(bind), audience=_node("all")))
        body.append(_move(_register(bind), "bench" if bench else "hand"))
    body.append(_shuffle())
    checks = [HAS_DECK]
    if bench:
        checks.append(_compare(_room(), "greater", 0))
    if extra:
        checks.append(extra)
    return _make(card, body, *checks, discard=discard)


def _switch(player, *, predicate=ANY, chooser=ACTOR, bind="chosen"):
    return [
        _select(_all(_in("bench", player), predicate), (1, 1), bind, player=chooser),
        _move(_members("active", player), "bench", player),
        _move(_register(bind), "active", player),
    ]


def _heal(card, amount, *, limit=1, active=False, both=False, predicate=ANY, checks=()):
    def field(player):
        return _either(_in("active", player), _in("bench", player))

    area = _in("active") if active else FIELD
    if both:
        area = _either(area, field(OPPONENT))
    damaged = _compare(_node("counter", entity=CURRENT, counter="damage"), "greater", 0)
    cure = card["name"] == "宝可梦中心的姐姐"
    if cure:
        damaged = _either(
            damaged,
            _compare(_node("counter", entity=CURRENT, counter="status"), "greater", 0),
        )
    targets = _all(area, damaged, predicate)
    entities = _node("matching", filter=targets)
    body = []
    recipients = entities
    if limit:
        body.append(_select(targets, (1, limit)))
        recipients = _register("chosen")
    target = _register("patient")
    current = _node("counter", entity=target, counter="damage")
    remaining = _compute("max", 0, _compute("subtract", current, amount))
    effects = [_emit("set_counter", target=target, counter="damage", amount=remaining)]
    if cure:
        effects.append(_emit("set_counter", target=target, counter="status", amount=_num(0)))
    if card["name"] == "好伤药":
        attached = _all(_in("attached"), _node("related_to", relation="energy", entity=target))
        remove = [
            _select(attached, (1, 1), "payment"),
            _move(_register("payment"), "discard"),
        ]
        effects.append(_branch(_exists(attached), remove))
    body.append(_each(recipients, "patient", *effects))
    return _make(card, body, _positive(entities), *checks)


def _attach(relation="energy", source="attachment", target="host"):
    return _emit(
        "attach",
        relation=relation,
        attachment=_register(source),
        host=_register(target),
        attachment_filter=ENERGY if relation == "energy" else EVOLUTION,
        host_filter=FIELD,
    )


def _give_to_one(hosts, relation="energy"):
    return _each(
        _register("chosen"),
        "attachment",
        _select(hosts, (1, 1), "hosts"),
        _each(_register("hosts"), "host", _attach(relation)),
    )


def _compile_attachment(card, name):
    if name == "鬼之假面":
        host = _all(FIELD, _has("OgerponEx"))
        replacement = _all(_in("discard"), _has("OgerponEx"))
        swap = _emit(
            "attach",
            relation="exchange",
            attachment=_register("new"),
            host=_register("old"),
            attachment_filter=replacement,
            host_filter=host,
        )
        return _make(
            card,
            [
                _select(host, (1, 1), "targets"),
                _select(replacement, (1, 1)),
                _each(_register("targets"), "old", _each(_register("chosen"), "new", swap)),
            ],
            _exists(host),
            _exists(replacement),
        )
    if name == "也慈":
        body = [
            _emit("reveal", cards=DECK, audience=_node("players", players=[ACTOR])),
            _select(_all(_in("deck"), BASIC_ENERGY), (0, 2), private=True),
            _branch(
                _positive(_register("chosen")),
                [
                    _select(FIELD, (1, 1), "hosts"),
                    _each(
                        _register("hosts"),
                        "host",
                        _each(_register("chosen"), "attachment", _attach()),
                    ),
                ],
            ),
            _shuffle(),
        ]
        return _make(card, body, HAS_DECK)
    if name == "阿杏的秘招":
        dark = _has("Darkness", "types")
        targets = _all(FIELD, dark)
        energy = _all(_in("deck"), BASIC_ENERGY, dark)
        host = _register("host")
        poison = _emit("set_counter", target=host, counter="status", amount=_num(1))
        attach = _each(
            _register("chosen"),
            "attachment",
            _attach(),
            _branch(
                _positive(_members("active", predicate=_node("entity", entity=host))),
                [poison],
            ),
        )
        body = [
            _select(targets, (1, 2), "hosts"),
            _emit("reveal", cards=DECK, audience=_node("players", players=[ACTOR])),
            _each(
                _register("hosts"),
                "host",
                _select(energy, (0, 1), private=True),
                attach,
            ),
            _shuffle(),
        ]
        return _make(card, body, HAS_DECK, _exists(targets))
    if name == "重启舱":
        targets = _all(FIELD, _has("future"))
        hosts = _node("matching", filter=targets)
        energy = _all(_in("discard"), BASIC_ENERGY)
        usable = _count(_members("discard", predicate=BASIC_ENERGY))

        def charge(entities):
            return _each(
                entities,
                "host",
                _select(energy, (1, 1)),
                _each(_register("chosen"), "attachment", _attach()),
            )

        body = [charge(hosts)]
        for n in range(1, 6):
            fewer = _node(
                "all",
                conditions=[
                    _compare(usable, "equal", n),
                    _compare(_count(hosts), "greater", n),
                ],
            )
            body = [
                _branch(
                    fewer,
                    [_select(targets, (n, n), "hosts"), charge(_register("hosts"))],
                    body,
                )
            ]
        return _make(card, body, _positive(hosts), _exists(energy))
    if name == "梅洛可":
        energy = _all(_in("discard"), BASIC_ENERGY, _has("Fire", "types"))
        draw_to_six = _draw(_compute("max", 0, _compute("subtract", 6, _count(HAND))))
        return _make(
            card,
            [_select(energy, (1, 1)), _give_to_one(FIELD), draw_to_six],
            _exists(energy),
        )
    if name in {"奥琳博士的气魄", "玻璃喇叭"}:
        ancient = name == "奥琳博士的气魄"
        energy = _all(_in("discard"), BASIC_ENERGY)
        targets = _all(FIELD, _has("ancient")) if ancient else _all(_in("bench"), _has("Colorless", "types"))
        checks = [_exists(energy), _exists(targets)]
        if not ancient:
            checks.append(_exists(_all(FIELD, _has("tera"))))

        def assign(limit):
            return [
                _select(targets, (1, limit), "hosts"),
                _each(
                    _register("hosts"),
                    "host",
                    _select(energy, (1, 1)),
                    _each(_register("chosen"), "attachment", _attach()),
                ),
            ]

        body = [
            _branch(
                _compare(_count(_members("discard", predicate=BASIC_ENERGY)), "equal", 1),
                assign(1),
                assign(2),
            )
        ]
        if ancient:
            body.append(_draw(3))
        return _make(card, body, *checks)
    if name == "紧急切换":
        old = _register("previous")
        energy = _all(_in("attached"), _node("related_to", relation="energy", entity=old))
        give = _each(
            _members("active"),
            "host",
            _each(_register("chosen"), "attachment", _attach()),
        )
        body = _each(
            _members("active"),
            "previous",
            *_switch(ACTOR, bind="new"),
            _select(energy, (0, 60)),
            give,
        )
        return _make(card, [body], _positive(BENCH))
    if name == "赛吉":

        def direct(entity):
            return _all(FIELD, _node("related_from", relation="direct_evolution", entity=entity))

        eligible = _all(_in("deck"), EVOLUTION, _exists(direct(ROOT)))
        body = [
            _emit("reveal", cards=DECK, audience=_node("players", players=[ACTOR])),
            _select(eligible, (0, 1), private=True),
            _give_to_one(direct(_register("attachment")), "direct_evolution"),
            _shuffle(),
        ]
        return _make(card, body, HAS_DECK)
    if name == "坂木的领导力":
        attached = _node("related_from", relation="energy", entity=ROOT)
        theirs = _all(
            _in("attached", OPPONENT),
            ENERGY,
            _positive(_members("active", OPPONENT, attached)),
        )
        ours = _all(_in("hand"), ENERGY)
        remove = [
            _select(theirs, (1, 1), "removed"),
            _move(_register("removed"), "hand", OPPONENT),
        ]
        give = [
            _select(ours, (1, 1), private=True),
            _each(
                _members("active"),
                "host",
                _each(_register("chosen"), "attachment", _attach()),
            ),
        ]
        body = [_branch(_exists(theirs), remove), _branch(_exists(ours), give)]
        return _make(card, body, _node("any", conditions=[_exists(theirs), _exists(ours)]))
    if name == "神奇糖果":

        def valid_hosts(entity):
            return _all(
                FIELD,
                FIELD_BASIC,
                _node("related_from", relation="evolution", entity=entity),
            )

        stage_two = _all(_in("hand"), _has("Stage 2"), _exists(valid_hosts(ROOT)))
        placement = _give_to_one(valid_hosts(_register("attachment")), "evolution")
        return _make(
            card,
            [_select(stage_two, (1, 1), private=True), placement],
            _exists(stage_two),
        )
    if name in {"女服务生", "电气发生器"}:
        electric = name == "电气发生器"
        lightning = _has("Lightning", "types")
        hosts = _all(_in("bench"), lightning) if electric else FIELD
        prefix = _node("zone_prefix", zone=_zone("deck"), count=5 if electric else 6)
        energy = _all(
            _node("in_set", entities=prefix),
            BASIC_ENERGY,
            lightning if electric else ANY,
        )
        body = [
            _emit("reveal", cards=prefix, audience=_node("players", players=[ACTOR])),
            _select(energy, (0, 2 if electric else 1), private=True),
            _give_to_one(hosts),
            _shuffle(),
        ]
        return _make(card, body, HAS_DECK, _exists(hosts))
    if name == "N的PP提升剂":
        energy = _all(_in("discard"), BASIC_ENERGY)
        hosts = _all(_in("bench"), _has("N的"))
        return _make(
            card,
            [_select(energy, (1, 1)), _give_to_one(hosts)],
            _exists(energy),
            _exists(hosts),
        )
    if name == "能量转移":
        energy = _all(_in("attached"), BASIC_ENERGY)
        previous = _node("related_from", relation="energy", entity=_register("attachment"))
        hosts = _all(FIELD, _node("not", filter=previous))
        return _make(
            card,
            [_select(energy, (1, 1)), _give_to_one(hosts)],
            _exists(energy),
            _positive(BENCH),
        )
    if name == "波琵":
        source = _all(
            FIELD,
            _positive(
                _members(
                    "attached",
                    predicate=_node("related_to", relation="energy", entity=ROOT),
                )
            ),
        )
        energy = _all(
            _in("attached"),
            _node("related_to", relation="energy", entity=_register("donor")),
        )
        hosts = _all(FIELD, _node("not", filter=_node("entity", entity=_register("donor"))))
        choose = _each(
            _register("donors"),
            "donor",
            _select(energy, (1, 2)),
            _select(hosts, (1, 1), "hosts"),
            _each(
                _register("hosts"),
                "host",
                _each(_register("chosen"), "attachment", _attach()),
            ),
        )
        return _make(
            card,
            [_select(source, (1, 1), "donors"), choose],
            _exists(source),
            _positive(BENCH),
        )
    if name == "N的构想":
        on_bench = _positive(_members("bench", predicate=_node("related_from", relation="energy", entity=ROOT)))
        energy = _all(_in("attached"), ENERGY, on_bench)
        attach = _each(
            _members("active"),
            "host",
            _each(_register("chosen"), "attachment", _attach()),
        )
        return _make(card, [_select(energy, (1, 2)), attach], _exists(energy))
    if name == "悠闲尾草":
        energy = _all(_in("attached", OPPONENT), ENERGY)
        return _make(
            card,
            [_select(energy, (1, 1)), _move(_register("chosen"), "hand", OPPONENT)],
            _exists(energy),
        )
    return None


SEARCHES = {
    # 过滤条件、选择上限、额外弃牌、查看牌库顶部张数（None 表示整库）。
    "高级球": (MON, 1, 2, None),
    "大师球": (MON, 1, 0, None),
    "高级香氛": (_all(MON, _has("Stage 1")), 3, 0, None),
    "鼓励信": (BASIC_ENERGY, 3, 0, None),
    "寻宝装置": (_has("Tool"), 5, 0, None),
    "招式学习器机": (_has("TechnicalMachine"), 3, 0, None),
    "大地容器": (BASIC_ENERGY, 2, 1, None),
    "能量输送": (BASIC_ENERGY, 1, 0, None),
    "超级球": (MON, 1, 0, 7),
    "宝可装置3.0": (SUPPORTER, 1, 0, 7),
    "洛拍棒": (SUPPORTER, 4, 0, 4),
    "正辉的传输": (MON, 8, 0, 8),
    "捕虫套装": (_all(RECOVERABLE, _has("Grass", "types")), 2, 0, 7),
    "吉尼亚": (EVOLUTION, 2, 0, None),
    "火箭队的拉姆达": (TRAINER, 1, 0, None),
    "高科技雷达": (_all(MON, _has("future")), 2, 1, None),
    "太晶珠": (_all(MON, _has("tera")), 1, 0, None),
    "席蓝": (_all(MON, _has("ex")), 3, 0, None),
    "火箭队的兰斯": (_all(BASIC, _has("火箭队")), 3, 0, None),
    "火箭队的接收器": (_all(SUPPORTER, _has("火箭队")), 1, 0, None),
    "阿响的冒险": (
        _either(_all(MON, _has("阿响")), _all(BASIC_ENERGY, _has("Fire", "types"))),
        3,
        0,
        None,
    ),
    "订购箱": (_has("Item"), 2, 0, None),
    "支援按铃": (SUPPORTER, 1, 0, None),
    "宝可平板": (ORDINARY, 1, 0, None),
    "克拉韦尔": (
        _all(
            BASIC,
            _compare(_node("printed_stat", entity=CURRENT, stat="hp"), "less_or_equal", 120),
        ),
        3,
        0,
        None,
    ),
}
RECOVERY = {
    "能量回收": (BASIC_ENERGY, 2, "hand"),
    "钓竿MAX": (RECOVERABLE, 5, "hand"),
    "奇迹耳机": (SUPPORTER, 2, "hand"),
    "夜间担架": (RECOVERABLE, 1, "hand"),
    "莉普": (_all(RECOVERABLE, _has("Psychic", "types")), 4, "hand"),
    "能量再利用": (BASIC_ENERGY, 5, "deck"),
    "厉害钓竿": (RECOVERABLE, 3, "deck"),
    "朋友手册": (SUPPORTER, 2, "deck"),
    "圣灰": (MON, 5, "deck"),
    "米莫莎": (MON, 5, "deck"),
    "妮莫的背包": (_all(SUPPORTER, _has("妮莫")), 2, "hand"),
    "水莲的照顾": (_either(ORDINARY, BASIC_ENERGY), 3, "hand"),
}


def _inspect_six(card):
    prefix = _node("zone_prefix", zone=_zone("deck"), count=6)
    scope = _register("inspected")
    body = [
        {"op": "bind", "bind": "inspected", "value": _node("entity_set", value=prefix)},
        _emit("reveal", cards=scope, audience=_node("players", players=[ACTOR])),
    ]
    choose = _select(_node("in_set", entities=scope), (2, 2), private=True)
    remaining = _node("filtered", entities=scope, filter=_in("deck"))
    body.append(
        _branch(
            _compare(_count(scope), "greater", 2),
            [choose, _move(_register("chosen"), "hand"), _move(remaining, "discard")],
            [_move(scope, "hand")],
        )
    )
    return _make(card, body, HAS_DECK)


def _brock(card):
    # 第一次可选任何宝可梦。若选基础宝可梦，第二次仅可再选一张基础宝可梦。
    first = _register("first")
    second = _register("second")
    basic = _positive(_node("filtered", entities=first, filter=BASIC))
    reveal = _node("all")
    body = [
        _emit("reveal", cards=DECK, audience=_node("players", players=[ACTOR])),
        _select(_all(_in("deck"), MON), (0, 1), "first", private=True),
        _emit("reveal", cards=first, audience=reveal),
        _move(first, "hand"),
        _branch(
            basic,
            [
                _select(_all(_in("deck"), BASIC), (0, 1), "second", private=True),
                _emit("reveal", cards=second, audience=reveal),
                _move(second, "hand"),
            ],
        ),
        _shuffle(),
    ]
    return _make(card, body, HAS_DECK)


def _on_flip(card, name):
    heads = _compare(_node("player_metric", player=ACTOR, metric="heads"), "equal", FLIPS[name])

    def flip(yes, *checks, no=None):
        return _make(card, [_branch(heads, yes, no)], *checks)

    if name == "火箭队的惊吓炸弹":
        hit = _emit(
            "add_counters",
            targets=_node("entities", entities=[_register("victim")]),
            counter="damage",
            amount=_num(20),
        )
        opponents = _either(_in("active", OPPONENT), _in("bench", OPPONENT))
        return flip(
            [
                _branch(
                    _exists(opponents),
                    [
                        _select(opponents, (1, 1)),
                        _each(_register("chosen"), "victim", hit),
                    ],
                )
            ],
            no=[_each(_members("active"), "victim", hit)],
        )
    if name == "野餐女孩":
        return flip([_draw(4)], HAS_DECK, no=[_draw(2)])
    if name == "粉碎之锤":
        energy = _all(_in("attached", OPPONENT), ENERGY)
        return flip(
            [_select(energy, (1, 1)), _move(_register("chosen"), "discard", OPPONENT)],
            _exists(energy),
        )
    if name in {"宝可梦捕捉器", "婉龙"}:
        available = _positive(_members("bench", OPPONENT))
        if name == "宝可梦捕捉器":
            return flip(_switch(OPPONENT), available)
        legal = _node("any", conditions=[available, _positive(BENCH)])
        return flip(
            [_branch(available, _switch(OPPONENT))],
            legal,
            no=[_branch(_positive(BENCH), _switch(ACTOR))],
        )
    if name == "能量贴纸":
        energy = _all(_in("discard"), BASIC_ENERGY)
        return flip(
            [_select(energy, (1, 1)), _give_to_one(_in("bench"))],
            _exists(energy),
            _positive(BENCH),
        )

    def search(predicate, limit=1):
        body = [
            _emit("reveal", cards=DECK, audience=_node("players", players=[ACTOR])),
            _select(_all(_in("deck"), predicate), (0, limit), private=True),
        ]
        if name == "能量硬币":
            body.append(_give_to_one(FIELD))
        else:
            if name != "送货无人机":
                body.append(_emit("reveal", cards=_register("chosen"), audience=_node("all")))
            body.append(_move(_register("chosen"), "hand"))
        return [*body, _shuffle()]

    if name == "火箭队的超级球":
        return flip(
            search(_all(EVOLUTION, _has("火箭队"))),
            HAS_DECK,
            no=search(_all(BASIC, _has("火箭队"))),
        )
    if name == "青木":
        return flip(search(MON, 2), HAS_DECK, no=search(BASIC))
    if name == "送货无人机":
        return flip(search(ANY), HAS_DECK)
    if name == "能量硬币":
        return flip(search(BASIC_ENERGY), HAS_DECK)
    if name in {"精灵球", "胜利之印"}:
        return flip(search(MON), HAS_DECK)
    return None


def _inspect_hand(card, name):
    hand = _members("hand", OPPONENT)
    peek = _emit("reveal", cards=hand, audience=_node("players", players=[ACTOR]))
    checks = [_positive(hand)]
    if name == "聂凯":
        n = _compute("multiply", _count(_members("hand", OPPONENT, SUPPORTER)), 2)
        return _make(card, [peek, _draw(n)], *checks)
    predicate = {"强夺机械臂": MON, "莉佳的邀请": BASIC, "枇琶": _has("Item")}[name]
    eligible = _all(_in("hand", OPPONENT), predicate)
    amount = (1, 2 if name == "枇琶" else 1)
    body = [_select(eligible, amount, private=True)]
    if name == "莉佳的邀请":
        checks.append(_compare(_room(OPPONENT), "greater", 0))
        body.extend(
            [
                _move(_register("chosen"), "bench", OPPONENT),
                _move(_members("active", OPPONENT), "bench", OPPONENT),
                _move(_register("chosen"), "active", OPPONENT),
            ]
        )
    else:
        body.append(_move(_register("chosen"), "discard" if name == "枇琶" else "deck", OPPONENT))
    return _make(card, [peek, _branch(_exists(eligible), body)], *checks)


def _order_cards(card, name):
    def top(cards):
        return _emit("move", cards=cards, to=_zone("deck"), position="top")

    if name == "暗码迷的解读":
        first = _register("first")
        other = _all(_in("deck"), _node("not", filter=_node("in_set", entities=first)))
        return _make(
            card,
            [
                _emit("reveal", cards=DECK, audience=_node("players", players=[ACTOR])),
                _select(_in("deck"), (1, 1), "first", private=True),
                _branch(
                    _compare(_count(DECK), "greater", 1),
                    [
                        _select(other, (1, 1), "second", private=True),
                        _shuffle(),
                        top(_register("second")),
                        top(first),
                    ],
                    [top(first)],
                ),
            ],
            HAS_DECK,
        )

    count = {"推理套装": 3, "蕾荷": 5, "辛俐": 4}[name]
    prefix = _node("zone_prefix", zone=_zone("deck"), count=count)
    scope = _register("checked")
    body = [
        {"op": "bind", "bind": "checked", "value": _node("entity_set", value=prefix)},
        _emit("reveal", cards=scope, audience=_node("players", players=[ACTOR])),
    ]
    checked = _node("in_set", entities=scope)
    remaining = _node("filtered", entities=scope, filter=_in("deck"))
    if name == "辛俐":
        choose = [
            _select(checked, (2, 2), private=True),
            _move(_register("chosen"), "hand"),
            _move(remaining, "deck"),
        ]
        return _make(
            card,
            [
                *body,
                _branch(
                    _compare(_count(scope), "greater", 2),
                    choose,
                    [_move(scope, "hand")],
                ),
            ],
            HAS_DECK,
        )

    # Put back from the innermost card toward the new top. Moving a card
    # closes its inspection so the next choice only offers the remainder.
    pending = _all(
        checked,
        _in("deck"),
        _compare(_node("counter", entity=CURRENT, counter="inspected"), "equal", 1),
    )

    def sort_left():
        return _each(
            scope,
            "step",
            _branch(
                _exists(pending),
                [
                    _select(pending, (1, 1), "next", private=True),
                    top(_register("next")),
                ],
            ),
        )

    if name == "推理套装":
        body.extend(
            [
                _select(checked, (0, 1), private=True),
                _branch(
                    _positive(_register("chosen")),
                    [top(_register("chosen")), sort_left()],
                    [_move(scope, "deck")],
                ),
            ]
        )
    else:
        body.extend(
            [
                _select(checked, (0, 5), private=True),
                _move(_register("chosen"), "discard"),
                sort_left(),
            ]
        )
    return _make(card, body, HAS_DECK)


def _compile_search(card, name):
    if name in {"暗码迷的解读", "推理套装", "蕾荷", "辛俐"}:
        return _order_cards(card, name)
    if name in {"黑暗球", "配乐之笛"}:
        opponent = name == "配乐之笛"
        owner = OPPONENT if opponent else ACTOR
        if opponent:
            scope = _node("zone_prefix", zone=_zone("deck", owner), count=5)
        else:
            last_seven = _compare(
                _node("counter", entity=CURRENT, counter="from_bottom"),
                "less_or_equal",
                7,
            )
            scope = _members("deck", predicate=last_seven)
        body = [
            _emit(
                "reveal",
                cards=scope,
                audience=_node("all") if opponent else _node("players", players=[ACTOR]),
            )
        ]
        available = _all(_node("in_set", entities=scope), BASIC if opponent else MON)
        checks = [_positive(_members("deck", owner))]
        if opponent:
            size = _room(owner)
            checks.append(_compare(size, "greater", 0))
            steps = []
            for n in range(5, 0, -1):
                put = [
                    _select(available, (0, n), private=True),
                    _move(_register("chosen"), "bench", owner),
                ]
                steps = [_branch(_compare(size, "equal", n), put, steps)] if steps else put
            body.extend(steps)
        else:
            body.extend(
                [
                    _select(available, (0, 1), private=True),
                    _emit("reveal", cards=_register("chosen"), audience=_node("all")),
                    _move(_register("chosen"), "hand"),
                ]
            )
        return _make(card, [*body, _shuffle(owner)], *checks)
    if name == "能量输送PRO":
        colors = (
            "Grass",
            "Fire",
            "Water",
            "Lightning",
            "Psychic",
            "Fighting",
            "Darkness",
            "Metal",
        )
        return _search(card, *[(_all(BASIC_ENERGY, _has(color, "types")), 1) for color in colors])
    if name == "赤松":
        colors = (
            "Grass",
            "Fire",
            "Water",
            "Lightning",
            "Psychic",
            "Fighting",
            "Darkness",
            "Metal",
        )
        selected = _register("first")
        different = _either(
            *[
                _all(
                    _has(color, "types"),
                    _compare(
                        _count(
                            _node(
                                "filtered",
                                entities=selected,
                                filter=_has(color, "types"),
                            )
                        ),
                        "equal",
                        0,
                    ),
                )
                for color in colors
            ]
        )
        eligible = _all(_in("deck"), BASIC_ENERGY)
        body = [
            _emit("reveal", cards=DECK, audience=_node("players", players=[ACTOR])),
            _select(eligible, (0, 1), "first", private=True),
            _branch(
                _positive(selected),
                [
                    _select(_all(eligible, different), (0, 1), private=True),
                    _emit("reveal", cards=selected, audience=_node("all")),
                    _move(selected, "hand"),
                    _give_to_one(FIELD),
                ],
            ),
            _shuffle(),
        ]
        return _make(card, body, HAS_DECK)
    if name == "八朔":
        return _search(card, (ANY, 3), prefix=8, private=True)
    if name == "秘密箱":
        return _search(
            card,
            (_has("Item"), 1),
            (_has("Tool"), 1),
            (SUPPORTER, 1),
            (_has("Stadium"), 1),
            discard=3,
        )
    if name == "完美搅拌器":
        return _make(
            card,
            [
                _emit("reveal", cards=DECK, audience=_node("players", players=[ACTOR])),
                _select(_in("deck"), (0, 5), private=True),
                _move(_register("chosen"), "discard"),
                _shuffle(),
            ],
            HAS_DECK,
        )
    if name == "贵重推车":
        steps = []
        for slots in range(8, 0, -1):
            put = [
                _select(_all(_in("deck"), BASIC), (0, slots), private=True),
                _move(_register("chosen"), "bench"),
            ]
            steps = [_branch(_compare(_room(), "equal", slots), put, steps)] if steps else put
        return _make(
            card,
            [
                _emit("reveal", cards=DECK, audience=_node("players", players=[ACTOR])),
                *steps,
                _shuffle(),
            ],
            HAS_DECK,
            _compare(_room(), "greater", 0),
        )
    if name in SEARCHES:
        predicate, maximum, discard, prefix = SEARCHES[name]
        return _search(card, (predicate, maximum), discard=discard, prefix=prefix)
    if name == "帕底亚的学生":
        previous = _count(_members("discard", predicate=_has(name)))
        choice = []
        for copies in range(4):
            step = [
                _select(_all(_in("deck"), ORDINARY), (0, copies + 1), private=True),
                _emit("reveal", cards=_register("chosen"), audience=_node("all")),
                _move(_register("chosen"), "hand"),
            ]
            choice = [_branch(_compare(previous, "equal", copies), step, choice)] if copies else step
        return _make(
            card,
            [
                _emit("reveal", cards=DECK, audience=_node("players", players=[ACTOR])),
                *choice,
                _shuffle(),
            ],
            HAS_DECK,
        )
    if name == "友好宝芬":
        small = _compare(_node("printed_stat", entity=CURRENT, stat="hp"), "less_or_equal", 70)
        return _search(card, (_all(BASIC, small), 2), bench=True)
    if name == "巢穴球":
        return _search(card, (BASIC, 1), bench=True)
    if name == "赫普的包包":
        return _search(card, (_all(BASIC, _has("赫普")), 2), bench=True)
    if name == "甜蜜球":
        enemy = _either(_in("active", OPPONENT), _in("bench", OPPONENT))
        same = _node("same_printed_name", entity=_node("root_candidate"))
        matched = _positive(_node("matching", filter=_all(enemy, same)))
        return _search(card, (_all(MON, matched), 1))
    if name == "小刚的发掘":
        return _brock(card)
    if name == "探险家的向导":
        return _inspect_six(card)
    if name == "杜若":
        return _search(card, (MON, 1), (TRAINER, 1), prefix=7)
    if name == "派帕":
        return _search(card, (_has("Item"), 1), (_has("Tool"), 1))
    if name == "斗子":
        return _search(card, (EVOLUTION, 1), (ENERGY, 1))
    if name == "阿克罗玛的执念":
        return _search(card, (_has("Stadium"), 1), (ENERGY, 1))
    if name == "青木的本领":
        return _search(
            card,
            (MON, 1),
            (SUPPORTER, 1),
            (BASIC_ENERGY, 1),
            before=[_move(HAND, "discard")],
        )
    if name == "仙后":
        return _search(card, (ANY, 2), private=True, extra=_compare(_count(HAND), "equal", 1))
    if name == "超级能量回收":
        available = _all(_in("discard"), BASIC_ENERGY)
        eligible = _all(available, _node("not", filter=_node("in_set", entities=_register("paid"))))
        restore = [_select(eligible, (1, 4)), _move(_register("chosen"), "hand")]
        return _make(card, restore, _exists(available), discard=2)
    if name == "瓢太":
        restore = [
            _select(_all(_in("discard"), BASIC_ENERGY), (1, 1)),
            _move(_register("chosen"), "hand"),
        ]
        available = _positive(_members("discard", predicate=BASIC_ENERGY))
        return _make(
            card,
            [_draw(2), _branch(available, restore)],
            _node("any", conditions=[HAS_DECK, available]),
        )
    if name in RECOVERY:
        predicate, limit, destination = RECOVERY[name]
        restore = [
            _select(_all(_in("discard"), predicate), (1, limit)),
            _move(_register("chosen"), destination),
        ]
        if destination == "deck":
            restore.append(_shuffle())
        if name == "米莫莎":
            restore.append(_draw(3))
        return _make(card, restore, _positive(_members("discard", predicate=predicate)))
    return None


def _compile_draw(card, name):
    if name == "纳莉":
        return _make(card, [_draw(4)], HAS_DECK)
    if name == "管理员":
        center = _either(_in("stadium"), _in("stadium", OPPONENT))
        in_play = _exists(_all(center, _has("CommunityCenter")))
        source = _node("entities", entities=[SOURCE])
        finish = _branch(in_play, [_move(source, "deck"), _shuffle()], [_move(source, "discard")])
        return _make(
            card,
            [_draw(2), finish],
            _node("any", conditions=[in_play, HAS_DECK]),
            destination=None,
        )
    if name == "奥尔迪加":
        hand = _members("hand", OPPONENT)
        peek = _emit("reveal", cards=hand, audience=_node("players", players=[ACTOR]))
        return _make(
            card,
            [
                peek,
                _select(_in("hand", OPPONENT), (1, 1), private=True),
                _move(_register("chosen"), "deck", OPPONENT),
                _select(_in("active", OPPONENT), (0, 1), "optional_draw", player=OPPONENT),
                _branch(_positive(_register("optional_draw")), [_draw(1, OPPONENT)]),
            ],
            _positive(hand),
        )
    if name in {"悟松", "滑稽演员", "朵拉塞娜"}:
        body = []
        sides = [ACTOR] if name == "朵拉塞娜" else (ACTOR, OPPONENT)
        for player in sides:
            if name == "悟松":
                body.append(_shuffle(player, "hand"))
            body.append(_move(_members("hand", player), "deck", player))
            if name != "悟松":
                body.append(_shuffle(player))
        for player in sides:
            roller = player if name == "悟松" else ACTOR
            heads = _compare(_node("player_metric", player=roller, metric="heads"), "equal", 1)
            yes, no = {
                "悟松": (6, 3),
                "滑稽演员": (5, 3) if player == ACTOR else (3, 5),
                "朵拉塞娜": (8, 3),
            }[name]
            body.append(_draw(_if(heads, yes, no), player))
        checks = (
            ANY_PLAYER_CAN_DRAW
            if len(sides) == 2
            else _node("any", conditions=[HAS_DECK, _compare(_count(HAND), "greater", 1)])
        )
        return _make(card, body, checks)
    if name in {"库瑟洛斯奇的企图", "手持修剪器"}:
        limit = 3 if name == "库瑟洛斯奇的企图" else 5
        sides = [OPPONENT] if limit == 3 else [OPPONENT, ACTOR]
        checks = []
        body = []
        for i, player in enumerate(sides):
            cards = _members("hand", player)
            checks.append(_compare(_count(cards), "greater", limit + (player == ACTOR)))
            discard = [
                _select(
                    _in("hand", player),
                    (1, 1),
                    f"drop_{i}",
                    private=True,
                    player=player,
                ),
                _move(_register(f"drop_{i}"), "discard", player),
            ]
            body.append(
                _each(
                    cards,
                    f"step_{i}",
                    _branch(_compare(_count(cards), "greater", limit), discard),
                )
            )
        return _make(card, body, _node("any", conditions=checks))
    if name == "奈奈美的协助":
        reveal = _emit(
            "reveal",
            cards=_members("prize"),
            audience=_node("players", players=[ACTOR]),
        )
        return _make(
            card,
            [_draw(2), reveal],
            _node("any", conditions=[HAS_DECK, _positive(_members("prize"))]),
        )
    if name == "调换票":
        steps = []
        for n in range(1, 7):
            draw = _node("zone_prefix", zone=_zone("deck"), count=n)
            moves = [_move(_members("prize"), "deck"), _move(draw, "prize")]
            steps = [_branch(_compare(PRIZES, "equal", n), moves, steps)] if n > 1 else moves
        return _make(card, steps, _positive(_members("prize")))
    if name == "沙俪":
        candidates = _all(_in("hand"), MON)

        def choose(n):
            return [
                _select(_all(_in("deck"), MON), (0, n), "found", private=True),
                _emit("reveal", cards=_register("found"), audience=_node("all")),
                _move(_register("found"), "hand"),
            ]

        put = _register("returned")
        body = [
            _select(candidates, (1, 2), "returned", private=True),
            _emit("reveal", cards=put, audience=_node("all")),
            _move(put, "deck"),
            _emit("reveal", cards=DECK, audience=_node("players", players=[ACTOR])),
            _branch(_compare(_count(put), "equal", 1), choose(1), choose(2)),
            _shuffle(),
        ]
        return _make(card, body, _exists(candidates))
    if name == "阿速":
        return _make(
            card,
            [_draw(2), _branch(_positive(_members("stadium")), [_draw(2)])],
            HAS_DECK,
        )
    if name in {"火箭队的阿波罗", "不公印章"}:
        body = []
        for player in (ACTOR, OPPONENT):
            body.extend([_move(_members("hand", player), "deck", player), _shuffle(player)])
        return _make(
            card,
            [*body, _draw(5), _draw(2 if name == "不公印章" else 3, OPPONENT)],
            ANY_PLAYER_CAN_DRAW,
        )
    if name in {"妮莫", "黑连", "盖伊", "帕底亚的伙伴"}:
        return _make(card, [_draw(3)], HAS_DECK)
    if name in {"博士的研究", "博士的研究（红豆杉博士）", "丹瑜"}:
        return _make(card, [_move(HAND, "discard"), _draw(5 if name == "丹瑜" else 7)], HAS_DECK)
    if name == "毅万与馥好":
        return _make(
            card,
            [
                _draw(2),
                _branch(_compare(_count(HAND), "greater_or_equal", 10), [_draw(2)]),
            ],
            HAS_DECK,
        )
    if name == "千里":
        bonus = _positive(_members("active", OPPONENT, _has("ex")))
        return _make(card, [_draw(_if(bonus, 4, 2))], HAS_DECK)
    if name == "MC的热场":
        return _make(
            card,
            [_draw(_if(_compare(THEIR_PRIZES, "less_or_equal", 3), 4, 2))],
            HAS_DECK,
        )
    if name == "松叶的信心":
        their_bench = _members("bench", OPPONENT)
        return _make(
            card,
            [_draw(_count(their_bench))],
            HAS_DECK,
            _positive(their_bench),
            discard=1,
        )
    if name == "艾莉丝的斗志":
        return _make(
            card,
            [_draw(_compute("subtract", 6, _count(HAND)))],
            HAS_DECK,
            _compare(_count(HAND), "less", 8),
            discard=1,
        )
    if name == "觉醒战鼓":
        field = _all(_either(_in("active"), _in("bench")), _has("ancient"))
        ancient = _node("matching", filter=field)
        return _make(card, [_draw(_count(ancient))], HAS_DECK, _positive(ancient))
    if name == "古鲁夏":
        energy = _positive(_members("attached", predicate=ENERGY))
        target = _if(energy, 5, 7)
        return _make(
            card,
            [_draw(_compute("subtract", target, _count(HAND)))],
            HAS_DECK,
            _compare(_count(HAND), "less_or_equal", target),
        )
    if name == "火箭队的雅典娜":
        outsider = _node("not", filter=_has("火箭队"))
        ordinary = _positive(_node("matching", filter=_all(_either(_in("bench"), _in("active")), outsider)))
        target = _if(ordinary, 5, 8)
        return _make(
            card,
            [_draw(_compute("subtract", target, _count(HAND)))],
            HAS_DECK,
            _compare(_count(HAND), "less_or_equal", target),
        )
    if name == "海岱":
        body = []
        for bind in ("first", "second"):
            body.extend(
                [
                    _select(_in("hand"), (1, 1), bind, private=True),
                    _move(_register(bind), "deck"),
                ]
            )
        return _make(card, [*body, _draw(4)], _compare(_count(HAND), "greater", 2))
    if name == "凰檗":
        return _make(
            card,
            [
                _select(_in("hand"), (1, 1), private=True),
                _move(_register("chosen"), "deck"),
                _draw(_compute("max", 0, _compute("subtract", 5, _count(HAND)))),
            ],
            _compare(_count(HAND), "greater", 1),
        )
    if name == "妨碍书信":
        hand = _members("hand", OPPONENT)
        return _make(
            card,
            [
                {
                    "op": "bind",
                    "bind": "size",
                    "value": _node("int", value=_count(hand)),
                },
                _shuffle(OPPONENT, "hand"),
                _move(hand, "deck", OPPONENT),
                _draw(_register("size"), OPPONENT),
            ],
            _positive(hand),
        )
    if name in {"短裤小子", "莉莉艾的决心", "紫竽", "寇沙", "阿枫", "秋明", "阳伞姐姐"}:
        count = {
            "短裤小子": 5,
            "秋明": 7,
            "阳伞姐姐": _if(
                _compare(_node("player_metric", player=ACTOR, metric="turn"), "equal", 2),
                8,
                4,
            ),
            "阿枫": 8,
            "莉莉艾的决心": _if(_compare(PRIZES, "equal", 6), 8, 6),
            "紫竽": _if(_compare(THEIR_PRIZES, "less_or_equal", 3), 8, 4),
            "寇沙": _compute("add", _register("size"), 1),
        }[name]
        body = []
        if name == "寇沙":
            body.append(
                {
                    "op": "bind",
                    "bind": "size",
                    "value": _node("int", value=_count(HAND)),
                }
            )
        body.extend([_move(HAND, "deck"), _shuffle(), _draw(count)])
        checks = [_node("any", conditions=[HAS_DECK, _compare(_count(HAND), "greater", 1)])]
        if name == "秋明":
            flags = _node("counter", entity=CURRENT, counter="status")
            poisoned = _compare(_compute("remainder", flags, 2), "equal", 1)
            checks.append(_positive(_members("active", OPPONENT, poisoned)))
        return _make(card, body, *checks)
    if name in {"奇树", "裁判"}:
        body = []
        for player in (ACTOR, OPPONENT):
            if name == "奇树":
                body.append(_shuffle(player, "hand"))
            body.append(_move(_members("hand", player), "deck", player))
            if name == "裁判":
                body.append(_shuffle(player))
        for player in (ACTOR, OPPONENT):
            body.append(_draw(4 if name == "裁判" else _count(_members("prize", player)), player))
        return _make(card, body, ANY_PLAYER_CAN_DRAW)
    return None


def trainer_yaml(card: dict) -> str | None:
    """将支持的训练家规则编译为可直接打包的 YAML

    Args:
        card: 简中标准赛制导入记录，包含卡号、名称、分类及标签。
    Returns:
        带出牌约束与结算指令的完整卡牌脚本。尚未支持的卡牌返回 None。
    """
    if card["kind"] not in {"item", "supporter"}:
        return None
    name = card["name"]
    if name == "泰姆":
        candidate = _all(_in("hand"), MON)
        return _make(card, [_select(candidate, (1, 1), private=True)], _exists(candidate))
    if name == "火箭队的妨碍机器人":
        return _make(
            card,
            [],
            _positive(_members("hand", OPPONENT)),
            _positive(_members("prize", OPPONENT)),
        )
    if fossil_rule(card) == "setup_doll":
        # 开局是否登场由准备阶段决定，手牌中的物品不能从主阶段使用。
        return _make(card, [], _compare(0, "equal", 1))
    if name == "宝可生机剂A":
        return _heal(card, 150)
    if name in {"空手道王的修炼", "阿蜜的目光"}:
        return _make(card, [])
    if name == "白蕾雅":
        return _make(card, [], _compare(THEIR_PRIZES, "equal", 2))
    if name == "乌栗":
        switch = [
            _move(_members("active"), "bench"),
            _move(_register("chosen"), "active"),
        ]
        return _make(
            card,
            [
                _select(_in("bench"), (0, 1)),
                _branch(_positive(_register("chosen")), switch),
            ],
        )
    if name == "顶尖捕捉器":
        return _make(
            card,
            [*_switch(OPPONENT), _branch(_positive(BENCH), _switch(ACTOR, bind="own"))],
            _positive(_members("bench", OPPONENT)),
        )
    if name == "危险光线":
        apply = _emit("set_counter", target=_register("active"), counter="status", amount=_num(18))
        return _make(
            card,
            [_each(_members("active", OPPONENT), "active", apply)],
            _positive(_members("active", OPPONENT)),
        )
    if name in {"牡丹", "弗图博士的剧本", "宝可梦旋风回收机"}:
        field = _all(FIELD, FIELD_BASIC) if name == "牡丹" else FIELD
        promote = [
            _select(_in("bench"), (1, 1), "replacement"),
            _move(_register("replacement"), "active"),
        ]
        empty = _compare(_count(_members("active")), "equal", 0)
        body = [
            _select(field, (1, 1)),
            _move(_register("chosen"), "hand"),
            _branch(_node("all", conditions=[empty, _positive(BENCH)]), promote),
        ]
        return _make(card, body, _exists(field))
    if name == "可怕的哥哥":

        def linked(host, relation):
            return _all(
                _in("attached", OPPONENT),
                _has("Tool" if relation == "tool" else "Special"),
                _node("related_to", relation=relation, entity=host),
            )

        eligible = _all(
            _either(_in("active", OPPONENT), _in("bench", OPPONENT)),
            _either(_exists(linked(ROOT, "tool")), _exists(linked(ROOT, "energy"))),
        )
        remove = []
        for relation in ("tool", "energy"):
            cards = linked(_register("host"), relation)
            effects = [
                _select(cards, (1, 1), relation),
                _move(_register(relation), "discard", OPPONENT),
            ]
            remove.append(_branch(_exists(cards), effects))
        return _make(
            card,
            [_select(eligible, (1, 1)), _each(_register("chosen"), "host", *remove)],
            _exists(eligible),
        )
    if name == "道具拆除器":
        tools = _all(_either(_in("attached"), _in("attached", OPPONENT)), _has("Tool"))
        return _make(
            card,
            [
                _select(tools, (1, 2)),
                _emit("move_to_owner", cards=_register("chosen"), zone="discard"),
            ],
            _exists(tools),
        )
    if name == "百万吨吹风机":
        targets = _either(
            _all(_in("attached", OPPONENT), _either(_has("Tool"), _has("Special"))),
            _in("stadium"),
            _in("stadium", OPPONENT),
        )
        return _make(
            card,
            [
                _emit(
                    "move_to_owner",
                    cards=_node("matching", filter=targets),
                    zone="discard",
                )
            ],
            _exists(targets),
        )
    if name == "皮拿":
        field = _either(_in("active", OPPONENT), _in("bench", OPPONENT))
        energy = _all(_in("attached", OPPONENT), ENERGY, _has("Special"))
        linked = _all(energy, _node("related_to", relation="energy", entity=_register("host")))
        pick = [
            _select(linked, (1, 1)),
            _move(_register("chosen"), "discard", OPPONENT),
        ]
        return _make(
            card,
            [
                _each(
                    _node("matching", filter=field),
                    "host",
                    _branch(_exists(linked), pick),
                )
            ],
            _exists(energy),
        )
    if name == "天星队手下":
        attached = _node("related_from", relation="energy", entity=ROOT)
        energy = _all(
            _in("attached", OPPONENT),
            ENERGY,
            _positive(_members("active", OPPONENT, attached)),
        )
        move = _emit(
            "move",
            cards=_register("chosen"),
            to=_zone("deck", OPPONENT),
            position="top",
        )
        return _make(card, [_select(energy, (1, 1)), move], _exists(energy))
    if fossil_rule(card):
        return _make(card, [], _compare(_room(), "greater", 0), destination="bench")
    if name in FLIPS:
        return _on_flip(card, name)
    if name in {"强夺机械臂", "莉佳的邀请", "枇琶", "聂凯"}:
        return _inspect_hand(card, name)
    if name == "改造之锤":
        energy = _all(_in("attached", OPPONENT), ENERGY, _has("Special"))
        return _make(
            card,
            [_select(energy, (1, 1)), _move(_register("chosen"), "discard", OPPONENT)],
            _exists(energy),
        )
    if name == "莱姆":
        available = _positive(_members("bench", OPPONENT))
        return _make(
            card,
            [_draw(3), _branch(available, _switch(OPPONENT, chooser=OPPONENT))],
            _node("any", conditions=[HAS_DECK, available]),
        )
    if name == "火箭队的坂木":
        team = _has("火箭队")
        available = _positive(_members("bench", OPPONENT))
        body = [
            *_switch(ACTOR, predicate=team),
            _branch(available, _switch(OPPONENT, bind="enemy")),
        ]
        return _make(
            card,
            body,
            _positive(_members("active", predicate=team)),
            _positive(_members("bench", predicate=team)),
        )
    if name in {"老大的指令", "反击捕捉器"}:
        checks = [BEHIND] if name == "反击捕捉器" else []
        return _make(card, _switch(OPPONENT), _positive(_members("bench", OPPONENT)), *checks)
    if name in {"宝可梦交替", "冲浪手"}:
        body = _switch(ACTOR)
        if name == "冲浪手":
            body.append(_draw(_compute("max", 0, _compute("subtract", 5, _count(HAND)))))
        return _make(card, body, _positive(BENCH))
    if name == "琉琪亚的展现":
        confuse = _emit(
            "set_counter",
            target=_register("new_active"),
            counter="status",
            amount=_num(16),
        )
        body = [
            *_switch(OPPONENT, predicate=FIELD_BASIC),
            _each(_members("active", OPPONENT), "new_active", confuse),
        ]
        return _make(card, body, _positive(_members("bench", OPPONENT, FIELD_BASIC)))
    if name in {"好伤药", "宝可梦中心的姐姐"}:
        return _heal(card, 60)
    if name == "伤药":
        return _heal(card, 30)
    if name == "真菰":
        return _heal(card, 40, limit=None)
    if name == "野餐篮":
        return _heal(card, 30, limit=None, both=True)
    if name == "西餐厨师":
        return _heal(card, 70, limit=None, active=True)
    if name == "派帕的三明治":
        return _heal(
            card,
            _if(_positive(_members("active", predicate=_has("派帕"))), 100, 30),
            limit=None,
            active=True,
        )
    if name == "萨瓦罗":
        return _heal(card, 50, limit=2)
    if name == "加油牛奶":
        return _heal(card, 60, checks=[BEHIND])
    if name == "希特隆的机智":
        return _heal(card, 60, limit=None, predicate=_has("Lightning", "types"))
    if name == "龙之秘药":
        return _heal(card, 60, limit=None, active=True, predicate=_has("Dragon", "types"))
    if name == "白露的真心":
        hp = _node("printed_stat", entity=CURRENT, stat="hp")
        remaining = _compute("subtract", hp, _node("counter", entity=CURRENT, counter="damage"))
        return _heal(card, 65535, predicate=_compare(remaining, "less_or_equal", 30))
    return _compile_search(card, name) or _compile_draw(card, name) or _compile_attachment(card, name)
