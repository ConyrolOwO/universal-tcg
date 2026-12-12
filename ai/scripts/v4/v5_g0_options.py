"""G0 实验显式选项，所有对照共用相同的执行器和截止检查。"""

PROFILES = ("A", "G0-Lite", "G0-FastPass", "G0-Stage", "G0-Vote", "G0-Full")


def options(group, sims=64, deadline=2000):
    """按单世界固定预算划分复核，不增加根总模拟数。"""
    if group not in PROFILES:
        raise ValueError(group)
    enabled = group != "A"
    opts = dict(
        sims_per_world=sims,
        max_depth=64,
        quiescence_depth=0,
        deadline_ms=deadline,
        exploration="first_visit" if enabled else "puct",
        unified_fold=enabled,
        skip_forced=enabled,
        local_parameters=enabled,
        pass_extension=False,
    )
    stage = group in ("G0-Full", "G0-Stage")
    vote = group in ("G0-Full", "G0-Vote") and sims >= 8
    top_k = min(3, sims // 4) if vote else 0
    rounds = min(2, sims // 8) if vote else 0
    # 小预算先保留根实体首访，再分摊成对复核和后继访问。
    spare = sims - min(12, sims // 2) - top_k * rounds
    opts.update(
        parallel_worlds=True,
        fast_pass=0 if group in ("A", "G0-Lite") else 8,
        stage_quota=min(sims // 2, spare) if stage else 0,
        review_top_k=top_k,
        review_rounds=rounds,
        guard_ms=65 if deadline == 2000 else 0,
    )
    return opts


def bundle_options(group, sims=64, deadline=2000):
    """分开记账，先保留两次对抗访问，复核仅使用完整配对轮次。"""
    opts = options(group, sims, deadline)
    if group in ("G0-Full", "G0-Stage", "G0-FastPass", "G0-Vote"):
        opts.update(split_visits=True, adapt_steps=24 if opts["stage_quota"] else 0)
        if opts["review_rounds"] == 1:
            # 单轮只能比较一次叶值。保留第二轮及两次普通访问，再分配剩余预算。
            opts.update(review_rounds=2, review_top_k=2)
            opts["stage_quota"] = min(opts["stage_quota"], max(0, sims - 7))
    return opts
