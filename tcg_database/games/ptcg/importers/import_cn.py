"""将本机研究用的简中卡表转成按机制去重的 2026-12-21 标准赛制快照。"""

import argparse
import csv
import hashlib
import json
import re
import unicodedata
import urllib.request
from collections import defaultdict
from pathlib import Path

from .snapshot import DEFINITION, source_dir

AS_OF = DEFINITION["as_of"]
MARKS = frozenset(DEFINITION["regulation_marks"])
SOURCES = {name: (entry["url"], entry["sha256"]) for name, entry in DEFINITION["sources"].items() if "url" in entry}
LEGACY = frozenset(
    [
        "宝可梦捕捉器",
        "宝可梦交替",
        "宝可装置3.0",
        "宝可梦中心的姐姐",
        "博士的研究",
        "裁判",
        "超级球",
        "巢穴球",
        "道具拆除器",
        "反击捕捉器",
        "反击增幅器",
        "粉碎之锤",
        "改造之锤",
        "高级球",
        "活力头带",
        "讲究腰带",
        "精灵球",
        "老大的指令",
        "能量回收",
        "能量输送",
        "能量再利用",
        "能量转移",
        "朋友手册",
        "伤药",
        "气球",
        "神奇糖果",
        "西餐厨师",
        "学习装置",
    ]
)
ELEMENTS = dict(enumerate("GRWLPFDMYNC", 1))
BASIC = {f"基本{k}能量": v for k, v in zip("草火水雷超斗恶钢", "GRWLPFDM", strict=True)}
TYPES = {
    "宝可梦": "pokemon",
    "物品": "item",
    "支援者": "supporter",
    "竞技场": "stadium",
    "宝可梦道具": "tool",
    "特殊能量": "special_energy",
    "基本能量": "basic_energy",
}
TAGS = {"6": "tera", "7": "ancient", "8": "future", "9": "ace_spec"}
STAGES = {"基础": 0, "1阶进化": 1, "2阶进化": 2}
SPECIAL = {
    "SV-P": "SVP",
    "30th-P": "30thP",
    "30th": "30thP",
    "2V-P": "SVP",
    "M-P": "MP",
    "S-P": "SSP",
    "SM-P": "SMP",
}
FOSSILS = {
    "化石盔": "古老的甲壳化石",
    "菊石兽": "古老的贝壳化石",
    "化石翼龙": "古老的秘密琥珀",
    "原盖海龟": "古老的背盖化石",
    "始祖小鸟": "古老的羽毛化石",
    "触手百合": "古老的根状化石",
}
# 简中采集库个别印次缺失或写错数值。以同招式、同特性常规版交叉核对，保留原编号作为别名。
REPRINTS = {
    "SVP-489": "CSV9C-054",
    "SVP-471": "CSV7C-141",
    "SVP-113": "CSV1C-023",
    "CBB1C-0104": "CBB1C-0101",
    "CBB3C-0607": "CSV2C-055",
    "CBB3C-1007": "CSVSC-034",
    "SVP-031": "CSVE2C-057",
    "SVP-035": "CBB1C-0106",
    "SVP-037": "CBB1C-0506",
    "SVP-086": "151C-095",
    **{f"CBB7C-03{i:02}": "CSV10C-045" for i in range(1, 8)},
}
# 实体卡的领取时间迟于兑换券发放时间，公开数据库的系列起始日不能替代单卡日期。
NOT_BEFORE = {"SVP-498": "2027-01-05"}


def _text(val):
    return "" if val is None or val == "none" else val.replace("\u200c", "").strip()


def _element(val):
    return ELEMENTS[int(val)] if val else ""


def _name(d):
    return re.sub(r"^(博士的研究|老大的指令)（.+）$", r"\1", _text(d["cardName"]))


def _printing_key(d):
    order, _, denom = d["collectionNumber"].partition("/")
    code = SPECIAL.get(denom, d["commodityCode"])
    code = re.sub(r"^(CSVE[12]p?C|151C)[1-4]$", r"\1", code).removesuffix("_Coin")
    if order in SPECIAL or (not denom and d.get("energyType") == "1"):
        # 无卡号特典、基本能量以来源行 ID 区分，防止把同号不同牌误合并。
        return f"{code}-local{d['id']}"
    return code + "-" + order.replace(" ", "")


def _family(cache):
    with (cache / "species_names.csv").open(encoding="utf-8") as file:
        names = {
            r["pokemon_species_id"]: unicodedata.normalize("NFKC", r["name"])
            for r in csv.DictReader(file)
            if r["local_language_id"] == "12"
        }
    with (cache / "species.csv").open(encoding="utf-8") as file:
        return {
            names[r["id"]]: names[r["evolves_from_species_id"]]
            for r in csv.DictReader(file)
            if r["id"] in names and r["evolves_from_species_id"] in names
        }


def _parent(name, family):
    base = name.removesuffix("ex")
    if base in FOSSILS:
        return FOSSILS[base]
    if base in {"阿罗拉 嘎啦嘎啦", "阿罗拉 椰蛋树"}:
        return family[base.split()[1]]
    if base in family:
        return family[base]
    prefix, sep, species = base.rpartition("的" if "的" in base else " ")
    return prefix + sep + family[species]


def _trainer_text(raw):
    # 最后一栏为本类别通用使用条件。中间栏有化石特性、招式学习器的费用与招式效果。
    fields = _text(raw).split("|")
    if len(fields) > 1 and fields[-1].startswith("在自己的回合"):
        fields.pop()
    return "\n".join(dict.fromkeys(fields))


def _card(d, family):
    kind = TYPES[d.get("trainerTypeText", d.get("energyTypeText", d["cardTypeText"]))]
    name = _name(d)
    if d.get("specialCard") == "1" and kind == "item":
        kind = "tool"
    tags = [TAGS[t] for t in d.get("specialCard", "").split(",") if t in TAGS]
    if kind == "pokemon" and name.endswith("ex"):
        tags.append("ex")
    stage = STAGES[d["evolveText"]] if kind == "pokemon" else None
    text = _trainer_text(d.get("ruleText")) if kind not in ("pokemon", "basic_energy") else ""
    card = {
        "name": name,
        "kind": kind,
        "tags": sorted(tags),
        "stage": stage,
        "from": _parent(name, family) if stage else "",
        "hp": 60 if name in FOSSILS.values() else d.get("hp", 0),
        "element": BASIC[name] if kind == "basic_energy" else _element(d.get("attribute")),
        "retreat": d.get("retreatCost", 0),
        "weakness": _element(d.get("weaknessType")) if d.get("weaknessFormula") else "",
        "resistance": _element(d.get("resistanceType")) if d.get("resistanceFormula") else "",
        "attacks": [
            {
                "name": _text(a["abilityName"]),
                "text": _text(a["abilityText"]),
                "damage": _text(a["abilityDamage"]),
                "cost": "".join(_element(c) for c in a.get("abilityCost", "").split(",")),
            }
            for a in d.get("abilityItemList", [])
        ],
        "abilities": [
            {"name": _text(a["featureName"]), "text": _text(a["featureDesc"])} for a in d.get("cardFeatureItemList", [])
        ],
        "text": re.split(
            r"\n+在自己的回合(?:可以使用任意张物品卡|只可以使用1张支援者卡|可以将任意张宝可梦道具卡)",
            text,
        )[0].strip(),
    }
    if card["resistance"] and d["resistanceFormula"] != "-30":
        card["resist_value"] = abs(int(d["resistanceFormula"]))
    if card["weakness"] and d["weaknessFormula"] != "×2":
        raise ValueError(f"未知弱点倍率 {_printing_key(d)}")
    # 简中源的数值漏项，依本机英文卡库 TEF 002、SVP 027、SVP 003 的同招式记录核对。
    match _printing_key(d):
        case "SVP-171":
            card["attacks"][0]["damage"] = "50"
        case "SVP-004":
            card["retreat"] = 1
        case "SVP-120":
            card["weakness"] = "L"
    return card


def _signature(c):
    return (
        c["name"],
        c["kind"],
        c["stage"],
        c["element"],
        c["hp"],
        c["retreat"],
        c["weakness"],
        c["resistance"],
        c.get("resist_value"),
        tuple((a["name"], a["damage"], a["cost"]) for a in c["attacks"]),
        tuple(a["name"] for a in c["abilities"]),
    )


def _compile(data, family):
    by_print = defaultdict(list)
    older = defaultdict(set)
    for item in data["collections"]:
        if item["salesDate"] > AS_OF:
            continue
        for row in item["cards"]:
            d = row["details"]
            key = _printing_key(d)
            if NOT_BEFORE.get(key, "") > AS_OF:
                continue
            name = _name(d)
            if d.get("energyType") == "1" and name not in BASIC:
                continue
            if d.get("regulationMarkText") in MARKS:
                by_print[key].append(d)
            elif (name in LEGACY and d["cardType"] == "2") or (name in BASIC and d.get("energyType") == "1"):
                older[name].add(key)
    grouped = defaultdict(list)
    for key in by_print:
        source = by_print.get(REPRINTS.get(key, key))
        if not source:
            raise ValueError(f"缺少复刻卡对应的常规版 {key}")
        for d in source:
            obj = _card(d, family)
            grouped[_signature(obj)].append((key, d, obj))
    result = []
    owners = {}
    for variants in grouped.values():
        key, d, card = min(
            variants,
            key=lambda t: (
                t[0] in REPRINTS,
                "local" in t[0],
                t[0].startswith("SVP-"),
                -ord(t[1]["regulationMarkText"]),
                t[0],
                t[1]["id"],
            ),
        )
        if key == "CSVH5C-003":
            # 保留主编号。另两印次与英文 DRI 026 均允许附着于己方任意一只宝可梦。
            copies = {
                p: c["attacks"][0]["text"]
                for p, _, c in variants
                if p in {"CSVNC-010", "SVP-319"} and c["attacks"][0]["name"] == "草之神乐"
            }
            if len(copies) != 2 or len(set(copies.values())) != 1:
                raise ValueError("草之神乐的印刷效果需重新核对")
            card["attacks"][0]["text"] = copies["CSVNC-010"]
        card["tags"] = sorted({tag for _, _, c in variants for tag in c["tags"]})
        card["id"] = "ptcg:cn-" + key.lower()
        card["mark"] = d["regulationMarkText"]
        card["prints"] = sorted({p for p, _, _ in variants} | older[card["name"]])
        for alias in card["prints"]:
            if alias in owners:
                raise ValueError(f"{alias} 重复指向 {owners[alias]} 和 {card['name']}")
            owners[alias] = card["name"]
        result.append(card)
    for card in result:
        if card["kind"] == "pokemon":
            if not card["attacks"] or any(not a["damage"] and not a["text"] for a in card["attacks"]):
                raise ValueError(f"缺少招式数据 {card['id']}")
        elif card["kind"] != "basic_energy" and not card["text"]:
            raise ValueError(f"缺少规则文本 {card['id']}")
    names = {c["name"] for c in result}
    if (LEGACY | set(BASIC)) - names:
        raise ValueError("旧版白名单或基本能量缺少当前定义")
    unknown = {c["from"] for c in result if c["from"] and c["from"] not in names}
    if unknown:
        raise ValueError(f"进化链缺失 {sorted(unknown)}")
    return sorted(result, key=lambda c: c["id"])


def _load(cache, fetch):
    for name, (url, sha) in SOURCES.items():
        path = cache / name
        if not path.exists() and fetch:
            with urllib.request.urlopen(url, timeout=90) as stream:
                raw = stream.read()
            if hashlib.sha256(raw).hexdigest() != sha:
                raise ValueError(f"{name} 下载校验失败")
            path.write_bytes(raw)
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"{name} 文件校验失败")
    return _compile(json.loads((cache / "duan.json").read_bytes()), _family(cache))


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="显式指定已锁定的三份源文件所在目录")
    parser.add_argument("--out", type=Path, help="输出中间表，默认在原件目录下写入 standard-cn.json")
    parser.add_argument("--fetch", action="store_true", help="下载缺失的源文件，请先阅读使用限制")
    args = parser.parse_args()
    cache = args.cache or source_dir()
    if args.fetch:
        cache.mkdir(exist_ok=True, parents=True)
    cards = _load(cache, args.fetch)
    out = args.out or cache / "standard-cn.json"
    payload = (json.dumps(cards, ensure_ascii=False, indent=2) + "\n").encode()
    if hashlib.sha256(payload).hexdigest() != DEFINITION["sources"]["standard-cn.json"]["sha256"]:
        raise ValueError("导入结果与冻结中间表不符")
    if out.exists():
        if out.read_bytes() != payload:
            raise FileExistsError(f"不覆盖已有文件 {out}")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("xb") as stream:
            stream.write(payload)
    print(f"{out}  {AS_OF}  {len(cards)} 条定义  {sum(len(c['prints']) for c in cards)} 个印刷索引")


if __name__ == "__main__":
    _main()
