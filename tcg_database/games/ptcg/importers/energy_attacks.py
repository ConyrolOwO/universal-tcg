"""按已核对的印刷卡文绑定多次能量选择和转附招式。"""

import hashlib

_ATTACKS = {
    ("油之机关枪", "0a58399f941f9eff"): "counter_oil",
    ("伤害集结", "f4bd1e04639a5269"): "counter_gather",
    ("奇异侵入", "0e71f66d6b645c62"): "counter_scramble",
    ("元素爆破", "d38eaa0887736cdf"): "energy_element_blast",
    ("月之奇迹", "0f2f6e7fb76868aa"): "energy_moon_move",
    ("能量车轮", "b46e4bd75715702d"): "energy_wheel",
    ("贮存泥巴", "040d06efa6e1576e"): "energy_mud",
    ("电电充能", "425ced2a40d685b9"): "energy_static_charge",
    ("稍稍错开", "5bb4bfaf0ff9a2eb"): "energy_dislocate",
    ("暴风", "0a43d56f04760d11"): "energy_storm",
    ("预先准备", "0bfd33ea75ca7d3f"): "energy_prepare",
    ("火焰巨浪", "d6d09b3b312bebf1"): "energy_wave",
    ("应援", "749c1af9ff5da3bd"): "energy_cheer",
    ("群聚配合", "e4c5f83d0ec06479"): "energy_hound",
    ("双重涡轮", "b4e1875e338b9203"): "energy_dual_turbo",
    ("新叶之恩", "d791f0d49e24d31d"): "energy_new_leaf",
    ("巅峰加速", "7bd2316c52e9e794"): "energy_peak",
    ("填饱肚子", "88dfb889b8bae1a5"): "energy_feast",
    ("能量搅拌", "8f9ba578ad0ac841"): "energy_blend",
    ("海纹石之雨", "c452b6e6fea8a1cd"): "energy_rain",
    ("真气之拳", "cba6889eac29a89d"): "energy_focus",
    ("恶作剧绘画", "bdfbe5c272b4178b"): "energy_graffiti",
    ("棱镜充能", "9846515f215fbdd9"): "energy_prism",
    ("引诱之吻", "bd01db99b46d03d6"): "energy_kiss",
    ("钢铁震撼", "060907582bcbaea5"): "energy_metal_move",
    ("回转充能", "a63b791453a03920"): "energy_rotate",
    ("龙之猛暴", "22e94a7ef41f1be2"): "energy_dragon",
}


def energy_attack(attack: dict) -> tuple[str, int, int] | None:
    """校验招式名与完整文本，返回能量分配指令

    Args:
        attack: 卡源中的单个招式，保留原标点。
    Returns:
        招式类型及参数。未审核的卡文返回 None。
    """
    signature = hashlib.sha256(attack["text"].encode()).hexdigest()[:16]
    if (attack["name"], signature) == ("磁力充能", "2a27e826641a1f3d"):
        # SV-P 102 的卡源将雷属性误写为数字。对照见 IMPORT.md。
        return "attach_trash_up_bench_one", 2, 1
    if (attack["name"], signature) in {
        ("愤恨积怨", "376deae675bcda75"),
        ("波荡切裂", "909979b8ab96954c"),
    }:
        return "counter_rage", 20, 12 if attack["name"] == "愤恨积怨" else 9
    key = _ATTACKS.get((attack["name"], signature))
    return (key, 0, 0) if key else None
