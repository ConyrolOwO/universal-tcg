"""使用验证局校准 Belief 残差温度，在整局留出集分对手评测。"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


from tcg_ai.v4.checkpoint import load_v4_belief_safetensors, save_v4_belief_safetensors
from tcg_ai.v4.training.belief_data import load_dataset
from tcg_ai.v4.training.belief_metrics import calibrate_belief, evaluate_belief
from tcg_ai.v4.training.runtime import ROOT, build_belief_model, parser, report, setup


def main():
    """先在可选的验证分区拟合温度，再锁定网络和温度评测独立测试局"""
    cli = parser(__doc__)
    root = ROOT / "target/feat43-review"
    cli.set_defaults(out_dir=root)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--data-dir", type=Path, default=root / "data")
    cli.add_argument("--batch-size", type=int, default=8)
    cli.add_argument("--draws", type=int, help="每根完整手牌采样数，默认 256，冒烟 16")
    cli.add_argument("--bootstrap", type=int, default=2000)
    cli.add_argument("--calibrate", action="store_true", help="只用验证局优化残差温度并导出独立文件")
    args = cli.parse_args()
    draws = args.draws if args.draws is not None else (16 if args.smoke else 256)
    if min(args.batch_size, draws, args.bootstrap) < 1:
        cli.error("batch size, draws and bootstrap count must be positive")
    _, pool = setup(args)
    model, metadata = build_belief_model(pool, args)
    load_v4_belief_safetensors(args.checkpoint, model, **metadata)
    collection = args.data_dir / "collection.json"
    if collection.is_file():
        source = json.loads(collection.read_text(encoding="utf8"))
        if source["card_ids_sha256"] != metadata["card_ids_sha256"]:
            raise ValueError("offline observations refer to a different card catalog")
    kwargs = dict(batch_size=args.batch_size, draws=draws, seed=args.seed)
    calibrated = args.out_dir / "belief_calibrated.safetensors"
    calibration = None
    if args.calibrate:
        if calibrated.resolve() == args.checkpoint.resolve():
            cli.error("use a separate output directory to preserve the input checkpoint")
        validation = load_dataset(args.data_dir, split="validation")
        calibration = calibrate_belief(
            model, validation, batch_size=args.batch_size, draws=draws, seed=args.seed + 1_000_000
        )
        save_v4_belief_safetensors(calibrated, model, **metadata)
        load_v4_belief_safetensors(calibrated, model, **metadata)
        report(args.out_dir / "belief_calibration.json", **calibration)
    test = load_dataset(args.data_dir, split="test")
    evaluation = evaluate_belief(model, test, bootstrap=args.bootstrap, **kwargs)
    report(
        args.out_dir / "belief_eval.json",
        checkpoint=str(calibrated if args.calibrate else args.checkpoint),
        data_dir=str(args.data_dir),
        batch_size=args.batch_size,
        calibration=calibration,
        **metadata,
        **evaluation,
    )


if __name__ == "__main__":
    main()
