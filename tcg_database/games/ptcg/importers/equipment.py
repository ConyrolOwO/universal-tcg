"""将已核对的简中宝可梦道具编译为规则包内的道具效果。"""

import hashlib

# 固定已核对的卡名与卡文摘要。卡文变化需重新审核。
_TOOLS = {
    ("气球", "5508860ca6c0550f"): "balloon",
    ("英勇手镯", "e6a04685ab70a92f"): "bravery_band",
    ("竹兰的力量负重", "195b8a0855cfb4c6"): "cynthia",
    ("赫普的讲究头带", "68ff1bb25e765bf8"): "hop",
    ("岩石胸甲", "58f22a2c1950caf0"): "stone",
    ("不服输头带", "fb39af99496a2ed7"): "defiance",
    ("勇气护符", "edd620252b97b623"): "charm",
    ("坚硬束带", "cf49da7117d8f5b0"): "rigid",
    ("活力头带", "46173ed980f38ee9"): "vitality",
    ("凸凸头盔", "b32931a39c19d1be"): "rocky",
    ("吃剩的东西", "475997a272b066d4"): "leftovers",
    ("大气球", "d248ca5cf97bc500"): "jumbo",
    ("复仇拳箱", "590ad8f0f53b6384"): "punch",
    ("不服输背心", "bc26f7bc09efe660"): "vest",
    ("驱劲能量 未来", "af4c49f91a772f57"): "future",
    ("紧急滑板", "64acfab9e03cb769"): "board",
    ("幸运头盔", "498455bf83701887"): "lucky",
    ("锁链粘糕", "0aeab81cd3278551"): "mochi",
    ("反击增幅器", "3e12ed48bc1c43f5"): "catcher",
    ("莉莉艾的珍珠", "b357febb390b6698"): "pearl",
    ("安全护目镜", "40625e9263de4a69"): "goggles",
    ("豪华斗篷", "518b65e2a3cf77ec"): "luxury",
    ("驱劲能量 古代", "47275148e217bce0"): "ancient",
    ("英雄斗篷", "8fb7273a26dceb0c"): "hero",
    ("极限腰带", "66ce78a634f75580"): "belt",
    ("璀璨结晶", "ba8116d9dc61a0fc"): "crystal",
    ("豪华炸弹", "3857312b24cecd80"): "bomb",
    ("重力之玉", "0688eddf461e249d"): "gravity",
    ("火箭队的催眠装置", "d1fe33f3f0c085ed"): "hypnosis",
    ("幸存锻炼器", "28ca96d03fbb2130"): "survival",
    ("千香果", "358bca3da92a4d13"): "berry_water",
    ("巧可果", "936aad679b5d93cf"): "berry_fire",
    ("福禄果", "4e470658b7236a61"): "berry_psychic",
    ("莓榴果", "fa14ad35eb3a9784"): "berry_dragon",
    ("刺耳果", "8531f52c2d5527f3"): "berry_darkness",
    ("霹霹果", "3ba033ba501bd68e"): "berry_metal",
    ("巡逻帽", "1529f8a807cdb836"): "patrol",
    ("讲究腰带", "058461066b06b2f4"): "choice",
    ("招式学习器 能量涡轮", "fd18b16d68f976a8"): "energy_turbo",
    ("招式学习器 暗中奇袭", "d368dd6b1aaea55d"): "ambush",
    ("招式学习器 进化", "cba1d9132e0e0cb3"): "evolution",
    ("招式学习器 退化", "1aaf8cdf480c23e0"): "devolution",
    ("招式学习器 临危一击", "747f93529982d2d6"): "crisis",
    ("招式学习器 萤石", "f5f09f139a033fac"): "fluorite",
    ("力之沙漏", "3fb52d1dbfd42260"): "hourglass",
    ("希望护身符", "d4230e85de4b57ae"): "hope",
    ("沉重接力棒", "ab57e313dab91638"): "baton",
    ("学习装置", "42e7fb4e5b98f7b6"): "share",
    ("手持循环扇", "f2d12cd98a1215f4"): "fan",
    ("咒术掸子", "9c0ecf6be9cd0e9d"): "duster",
}


def compile_tool(c: dict) -> dict | None:
    """编译当前快照可完整执行的宝可梦道具

    Args:
        c: 简中标准卡池中的一条玩法定义。

    Returns:
        规则包中的道具效果，或未支持时的 None。
    """
    if c.get("kind") != "tool" or not c.get("text"):
        return None
    digest = hashlib.sha256(c["text"].encode()).hexdigest()[:16]
    effect = _TOOLS.get((c["name"], digest))
    return {"effect": effect} if effect is not None else None
