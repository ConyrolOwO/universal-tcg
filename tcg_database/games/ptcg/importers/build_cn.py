"""从简中卡源生成标准构筑候选包、训练家 IR 和逐卡覆盖清单。"""

import argparse
import csv
import hashlib
import io
import json
import re
import sqlite3
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from .abilities import compile_ability
from .equipment import compile_tool
from .import_cn import AS_OF
from .snapshot import DEFINITION, GAME, RULES, SCHEMA, source_dir, verify_pair
from .techniques import CN, ELEMENT, compile_attack
from .trainers import fossil_rule, trainer_tags, trainer_yaml

ROOT = GAME.parents[2]
SNAPSHOT = DEFINITION["snapshot_id"]
FORMAT = DEFINITION["deck_rules"]
SUBTYPES = {
    "basic_energy": "Basic",
    "special_energy": "Special",
    "tool": "Tool",
    "supporter": "Supporter",
    "item": "Item",
    "stadium": "Stadium",
}
STADIUM = {
    ("石之洞窟", "22a63acd130ede8f"): "cave",
    ("N的城堡", "7a0013a3f92648f7"): "castle",
    ("化朗镇", "692d3ab7be858296"): "postwick",
    ("灾祸荒野", "b736a1d070713553"): "wasteland",
    ("海滩场地", "66d5a06c80ac85fc"): "beach",
    ("练习室", "9725ca3d348b08d1"): "studio",
    ("宝可梦联盟总部", "6a0392cf33dc38e3"): "league",
    ("危险密林", "2f23b1cc207f9354"): "jungle",
    ("全金属实验室", "2e268bcae83dc16e"): "lab",
    ("乐园度假地", "b33ed0b56f093b6f"): "resort",
    ("祭典会场", "f9096681c1336a1f"): "festival",
    ("灾祸雪山", "3c278f76007fb774"): "snow",
    ("重力山", "cee016cc67e59463"): "gravity",
    ("振奋竞技场", "94193ecbd49d26c3"): "vitality",
    ("阻碍之塔", "c16077431249f0fe"): "tower",
    ("公民馆", "d8237992fdcd5c47"): "community",
    ("月光之丘", "518a96db33a5378c"): "moon",
    ("自行车道", "c44ae2ea27176c38"): "cycling",
    ("夜间学院", "9e520ab368eaa5eb"): "academy",
    ("桌台市", "6b89ce9d15dc8187"): "mesagoza",
    ("深钵镇", "6ec1261deb7efe12"): "artazon",
    ("城镇百货", "9b0d80df0d6843e8"): "store",
    ("尖钉镇道馆", "261fdb57085f781d"): "spikemuth",
    ("酿光市", "08d43aa861a86d3a"): "levincia",
    ("火箭队的工厂", "58fd73c2683e773c"): "factory",
    ("中立中心", "ec56122ee7dc1ab6"): "neutral",
    ("火箭队的监视塔", "084841ea2733ec32"): "watchtower",
    ("伟大巨树", "79a4feb750ba383a"): "tree",
    ("零之大空洞", "dd45c1a8e9d699d5"): "cavern",
}
SPECIAL = {
    ("夜光能量", "10157b15f0e1b22a"): "luminous",
    ("棱镜能量", "effde0d0c624f360"): "prism",
    ("尖钉能量", "400b38e1ea74e360"): "spiky",
    ("治疗能量", "047f5687531e01b0"): "therapeutic",
    ("喷射能量", "87f32a7b8df786b6"): "jet",
    ("医疗能量", "11136d5156947b55"): "medical",
    ("薄雾能量", "ee3423ed46a83649"): "mist",
    ("回力镖能量", "b52af0e27ee59fc4"): "boomerang",
    ("富裕能量", "021ceeb2b66d3678"): "rich",
    ("遗赠能量", "b8582a246465bcf5"): "legacy",
    ("点火能量", "daa1ba1200b6644f"): "ignition",
    ("逆转能量", "a3d230b2b7e7c8cf"): "reversal",
    ("新冲天能量", "e719924ab1182399"): "neo_upper",
    ("火箭队能量", "ab589e552a6273be"): "rocket",
}
STAGES = ["基础", "1阶", "2阶"]


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _digest(obj):
    return hashlib.sha256(_json(obj).encode()).hexdigest()


def _metadata(c):
    kind = c["kind"]
    supertype = "pokemon" if kind == "pokemon" else "energy" if kind.endswith("_energy") else "trainer"
    tags = list(c["tags"])
    if kind == "pokemon":
        tags.extend(["Evolution", f"Stage {c['stage']}"] if c["stage"] else ["Basic"])
    else:
        tags.append(SUBTYPES[kind])
    tags.extend(trainer_tags(c))
    data = {
        "supertype": supertype,
        "subtypes": tags,
        "types": [ELEMENT[c["element"]]] if c["element"] in ELEMENT else [],
        "stats": {},
        "mark": c["mark"],
    }
    if supertype == "trainer":
        data["trainer"] = kind
    if kind == "basic_energy":
        data["provides"] = ELEMENT[c["element"]]
    if kind == "pokemon":
        data["stats"] = {"hp": c["hp"], "retreat_cost": c["retreat"]}
        if c["from"]:
            data["evolves_from"] = c["from"]
        if c["weakness"]:
            data["weaknesses"] = [
                {
                    "type": ELEMENT[c["weakness"]],
                    "adjustment": {
                        "kind": "multiply",
                        "factor": c.get("weak_factor", 2),
                    },
                }
            ]
        if c["resistance"]:
            data["resistances"] = [
                {
                    "type": ELEMENT[c["resistance"]],
                    "adjustment": {
                        "kind": "add",
                        "value": -abs(c.get("resist_value", 30)),
                    },
                }
            ]
    return data


def _compile_card(c):
    data = _metadata(c)
    kind = c["kind"]
    reasons = []
    script = None
    if (
        kind not in {"item", "tool", "special_energy", "stadium"}
        and "ace_spec" in c["tags"]
        and c["name"] not in {"富裕能量", "遗赠能量"}
    ):
        reasons.append("ace_spec")
    if kind in {"item", "supporter"}:
        if fossil := fossil_rule(c):
            data["fossil"] = fossil
            data["stats"] = {"hp": 60, "retreat_cost": 0}
        script = trainer_yaml(c)
        if not script:
            reasons.append(kind)
    elif kind == "pokemon":
        if c["abilities"]:
            ability = compile_ability(c["abilities"][0])
            if ability and len(c["abilities"]) == 1:
                data["ability"] = ability
            else:
                reasons.append("ability")
        if not c["attacks"] or c["stage"] not in (0, 1, 2) or not c["hp"] or bool(c["stage"]) != bool(c["from"]):
            reasons.append("incomplete")
        attacks = []
        for i, a in enumerate(c["attacks"], 1):
            attack = compile_attack(a)
            if not attack:
                reasons.append(f"attack_{i}")
            attacks.append(attack)
        data["attacks"] = attacks
    elif kind == "tool":
        if tool := compile_tool(c):
            data["tool"] = tool
        else:
            reasons.append(kind)
    elif kind == "stadium":
        key = (c["name"], hashlib.sha256(c["text"].encode()).hexdigest()[:16])
        if key in STADIUM:
            data["stadium"] = STADIUM[key]
        else:
            reasons.append(kind)
    elif kind == "special_energy":
        key = (c["name"], hashlib.sha256(c["text"].encode()).hexdigest()[:16])
        if key in SPECIAL:
            data["special"] = SPECIAL[key]
        else:
            reasons.append(kind)
    elif kind != "basic_energy":
        reasons.append(kind)
    if reasons:
        # No YAML means tcg-db explicitly writes an Unimplemented slot.
        data["pending"] = reasons
        data["source_hash"] = _digest(c)
        return data, None, reasons
    if script is None:
        # As in the Expanded reproduction, BaseRules dispatches printed data.
        script = f"card: {c['id']}\n# BaseRules · ../combat.json · {c['id']}\n"
    return data, script, []


def _ui(c, payload):
    def corrected_text(text):
        if c["id"] == "ptcg:cn-30thp-002":
            return text.replace("1个能力", "1个能量")
        if c["id"] == "ptcg:cn-svp-102":
            return text.replace("【4】", "【雷】")
        return text

    attacks = [
        {
            "name": a["name"],
            "cost": [CN[e] for e in a["cost"]],
            "damage": a["damage"],
            "text": corrected_text(a["text"]),
        }
        for a in c["attacks"]
    ]
    labels = {
        "ex": "ex",
        "tera": "太晶",
        "future": "未来",
        "ancient": "古代",
        "ace_spec": "ACE SPEC",
    }
    text = [c["text"]] + [a["name"] + " · " + corrected_text(a["text"]) for a in c["attacks"] if a["text"]]
    for ability in c["abilities"]:
        text.insert(0, ability["name"] + " · " + ability["text"])
    if c["from"]:
        text.insert(0, "由" + c["from"] + "进化")
    return {
        "key": c["id"],
        "id": c["id"],
        "name": c["name"],
        "kind": payload["supertype"],
        "element": CN.get(c["element"], ""),
        "hp": c["hp"],
        "damage": 0,
        "retreat": c["retreat"],
        "energy": [],
        "stage": STAGES[c["stage"]] if c["stage"] is not None else "",
        "attacks": attacks,
        "ability": payload.get("ability", {}).get("name", ""),
        "text": "\n".join(filter(None, text)),
        "weakness": CN.get(c["weakness"], ""),
        "resistance": CN.get(c["resistance"], ""),
        "mark": c["mark"],
        "prints": c["prints"],
        "subtype": c["kind"],
        "ace": "ace_spec" in c["tags"],
        "tags": [labels[k] for k in c["tags"] if k in labels],
    }


def _decks(cards):
    names = {c["name"]: c["id"] for c in cards}
    shared = {
        "高级球": 3,
        "宝可梦交替": 3,
        "伤药": 2,
        "妮莫": 4,
        "博士的研究": 3,
        "老大的指令": 2,
        "巢穴球": 3,
        "能量回收": 2,
    }
    trainers = [names[k] for k, n in shared.items() for _ in range(n)]

    def deck(ids, energy):
        lineup = ["ptcg:cn-" + k for k in ids for _ in range(4)]
        result = lineup + trainers + [names[energy]] * (60 - len(lineup) - len(trainers))
        if len(result) != 60 or set(result) - set(names.values()) - {c["id"] for c in cards}:
            raise ValueError("示例牌组不在可玩池内")
        return result

    return [
        deck(["csv5c-014", "151c-005", "csv1c-023", "csvsc-009"], "基本火能量"),
        deck(["csv4c-020", "csvh6ec-015", "csv7c-063", "csv9.5c-040"], "基本水能量"),
    ]


def _insert(db, c, payload):
    key, name = c["id"], c["name"]
    fields = [name, name, "single", "zh-CN", "", "", "ptcg.card.v2"]
    gameplay = _digest(["tcg.gameplay.v2", *fields, payload])
    editorial = _digest(["tcg.editorial.v2", [], [], {}, ""])
    db.execute(
        "INSERT INTO cards(card_id,game_id,name,name_key,layout,rules_language,base_rules_text,"
        "base_effect_text,gameplay_schema_ver,gameplay_payload_json) VALUES(?,'ptcg',?,?,?,?,?,?,?,?)",
        (key, *fields, _json(payload)),
    )
    db.execute(
        "INSERT INTO card_gameplay_revisions VALUES(?,?,?,?,?,?,?,?,?,?,'[]')",
        (gameplay, key, *fields, _json(payload)),
    )
    db.execute(
        "INSERT INTO card_editorial_revisions VALUES(?,?,'[]','[]','{}','')",
        (editorial, key),
    )
    db.execute(
        "INSERT INTO snapshot_cards VALUES(?,?,'ptcg',?,?,'legal',?,NULL,NULL)",
        (
            SNAPSHOT,
            key,
            gameplay,
            editorial,
            None if c["kind"] == "basic_energy" else 4,
        ),
    )


def _build(cli: Path, source: Path, destination: Path, *, frozen: bool) -> None:
    if destination.exists():
        raise FileExistsError(f"请指定新的输出目录，拒绝覆盖 {destination}")
    data = source.read_bytes()
    if frozen and hashlib.sha256(data).hexdigest() != DEFINITION["sources"]["standard-cn.json"]["sha256"]:
        raise ValueError("冻结中间表 SHA-256 不符")
    cards = json.loads(data)
    if not cards or len(cards) != len({c["id"] for c in cards}):
        raise ValueError("卡池为空或含重复卡号")
    rows = []
    ready = []
    archive = []
    scripts = {}
    profiles = {}
    predecessors = {c["name"]: c["from"] for c in cards if c["stage"] == 1 and c["from"]}
    for c in cards:
        if not re.fullmatch("ptcg:cn-[a-z0-9_.-]+", c["id"]):
            raise ValueError(c["id"])
        payload, script, reasons = _compile_card(c)
        if c["stage"] == 2 and c["from"] in predecessors:
            payload["evolves_from_basic"] = predecessors[c["from"]]
        archive.append((c, payload))
        if c["kind"] == "pokemon":
            profile = {
                "attacks": [
                    {k: a[k] for k in ("cost", "damage", "technique")} if a else None for a in payload["attacks"]
                ]
            }
            if "ability" in payload:
                profile["ability"] = {k: v for k, v in payload["ability"].items() if k != "name"}
            if reasons:
                profile["pending"] = reasons
            profiles[c["id"]] = profile
        elif c["kind"] == "basic_energy":
            profiles[c["id"]] = {"provides": payload["provides"]}
        elif script and "fossil" in payload:
            profiles[c["id"]] = {"fossil": payload["fossil"]}
        elif script and c["kind"] in ("tool", "special_energy", "stadium"):
            profiles[c["id"]] = {k: payload[k] for k in ("tool", "special", "stadium") if k in payload}
        if script:
            scripts[c["id"][8:] + ".yaml"] = script
            ready.append(c)
        rows.append(
            (
                c["id"],
                c["name"],
                c["kind"],
                c["mark"],
                len(c["prints"]),
                "ready" if script else "pending",
                " ".join(reasons),
            )
        )
    out = RULES / "cards"
    extra = {p.name for p in out.glob("*.yaml")} - scripts.keys()
    if extra:
        raise ValueError(f"存在未在当前卡池启用的旧或手工 YAML，请先核对 {sorted(extra)}")
    matrix = io.StringIO(newline="")
    table = csv.writer(matrix, lineterminator="\n")
    table.writerow(["id", "name", "kind", "mark", "prints", "status", "pending"])
    table.writerows(rows)
    program_text = "{\n" + ",\n".join(f"  {_json(k)}: {_json(v)}" for k, v in profiles.items()) + "\n}\n"
    if frozen:
        if (RULES / "coverage.csv").read_bytes() != matrix.getvalue().encode("utf-8-sig"):
            raise ValueError("覆盖清单已过期")
        combat = (RULES / "combat.json").read_bytes()
        programs = json.loads(combat)
        if programs != profiles or combat != program_text.encode():
            raise ValueError("战斗参数与卡源不一致")
        for name, script in scripts.items():
            if (out / name).read_bytes() != script.encode():
                raise ValueError(f"脚本与卡源不一致 {name}")
    else:
        programs = json.loads(program_text)
    for c, payload in archive:
        if c["id"] not in programs or "pending" in payload:
            continue
        profile = programs[c["id"]]
        if c["kind"] == "pokemon":
            for attack, params in zip(payload["attacks"], profile["attacks"], strict=True):
                attack.update(params)
            if "ability" in profile:
                payload["ability"].update(profile["ability"])
        else:
            payload.update(profile)
    destination.parent.mkdir(parents=True, exist_ok=True)
    reasons_zh = {
        "attack_1": "招式 1",
        "attack_2": "招式 2",
        "attack_3": "招式 3",
        "ability": "特性",
        "item": "物品",
        "supporter": "支援者",
        "special_energy": "特殊能量",
        "stadium": "竞技场",
        "tool": "宝可梦道具",
        "ace_spec": "ACE SPEC",
        "incomplete": "数据待核",
    }
    pending = [
        {
            "key": c["id"],
            "name": c["name"],
            "prints": c["prints"],
            "reason": "、".join(reasons_zh[r] for r in p["pending"]),
        }
        for c, p in archive
        if "pending" in p
    ]
    ui = {
        "pending": pending,
        "cards": [_ui(c, p) for c, p in archive if "pending" not in p],
        "decks": _decks(ready),
    }
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        tmp = Path(temp)
        stage = tmp / "cards"
        stage.mkdir()
        for name, script in scripts.items():
            (stage / name).write_text(script, encoding="utf-8", newline="\n")
        dbpath = tmp / "catalog.sqlite3"
        subprocess.run([cli, "init-catalog", dbpath], check=True)
        db = sqlite3.connect(dbpath)
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("INSERT INTO games VALUES('ptcg','简中标准','{}')")
            db.execute(
                "INSERT INTO rule_snapshots VALUES(?,?,?,?,?,NULL,1,?,?,?)",
                (
                    SNAPSHOT,
                    DEFINITION["game_id"],
                    AS_OF,
                    DEFINITION["region"],
                    DEFINITION["format_id"],
                    _json({"marks": DEFINITION["regulation_marks"]}),
                    _json(FORMAT),
                    _json(
                        {
                            "source": DEFINITION["regulation_url"],
                            "input_sha256": _digest(cards),
                        }
                    ),
                ),
            )
            for c, payload in archive:
                _insert(db, c, payload)
            db.commit()
        finally:
            db.close()
        subprocess.run([cli, "validate-ir", SCHEMA, stage], check=True)
        pack = tmp / "ptcg-cn.tcgpak"
        subprocess.run([cli, "build-pack", dbpath, SNAPSHOT, SCHEMA, pack, stage], check=True)
        subprocess.run([cli, "inspect-pack", pack], check=True)
        ui["sha256"] = hashlib.sha256(pack.read_bytes()).hexdigest()
        index = tmp / "ptcg-cn-ui.json"
        index.write_text(_json(ui) + "\n", encoding="utf-8", newline="\n")
        if frozen:
            verify_pair(pack, index)
        # 发布前只构建新候选。已有规则源和数据根中的活动运行包始终只读。
        destination.mkdir()
        pack.rename(destination / pack.name)
        index.rename(destination / index.name)
        if not frozen:
            rules = destination / "standard-cn"
            rules.mkdir()
            stage.rename(rules / "cards")
            (rules / "combat.json").write_text(program_text, encoding="utf8", newline="\n")
            (rules / "coverage.csv").write_text(matrix.getvalue(), encoding="utf-8-sig", newline="\n")
    print("覆盖", len(ready), "/", len(cards), Counter(c["kind"] for c in ready))
    print("缺少", Counter(token for row in rows for token in row[-1].split()))
    print("规则包", ui["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, default=ROOT / "target/debug/tcg-db")
    parser.add_argument("--source", type=Path, help="默认读取当前数据根的简中标准中间表")
    parser.add_argument("--out-dir", type=Path, required=True, help="新建的独立候选目录")
    parser.add_argument(
        "--frozen", action="store_true", help="比对冻结脚本、覆盖清单和两份产物摘要，仅输出运行包及配套卡表"
    )
    args = parser.parse_args()
    _build(args.cli, args.source or source_dir() / "standard-cn.json", args.out_dir, frozen=args.frozen)
