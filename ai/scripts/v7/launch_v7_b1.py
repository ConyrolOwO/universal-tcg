"""从本地已提交代码在 4090-2 的新目录编译桥并运行一次 B1。"""

from __future__ import annotations

import argparse
import re
import shlex
import subprocess
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
_SOURCES = ("Cargo.toml", "Cargo.lock", "crates", "ai", "decks/reference/tournament")
_REMOTE = """set -euo pipefail
umask 077
base=/home/h3c/sim_test
v6=$base/omni-tcg-v6-distill-20261216
s3=$v6/runs/stage3_rl
work=$(mktemp -d "$base/v7-b1-$1.XXXXXXXX")
echo "B1 output $work/results"
mkdir "$work/src"
cd "$work/src"
tar -xzf -
export CARGO_HOME="$base/.toolchains/cargo"
export RUSTUP_HOME="$base/.toolchains/rustup"
export PATH="$base/omni-tcg/.venv/bin:$CARGO_HOME/bin:$base/.toolchains/bin:$HOME/.cargo/bin:$PATH"
export PYO3_PYTHON="$base/omni-tcg/.venv/bin/python"
export CARGO_TARGET_DIR="$work/target"
export PYTHONPATH="$PWD/ai:$PWD/ai/scripts/v4"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
stem=riftbound_2026-11-29_standard_v136_tournament-validation
export TCG_PACK_PATH="$v6/tcg_database_v2/packs/stage4-validation/$stem.tcgpak"
export TCG_EMB_PATH="$v6/tcg_database_v2/embeddings/${stem}_bge-m3-1024d.safetensors"
export TCG_V7_ARMB="$s3/milestones/armB_15gpuh.inference.safetensors"
cargo build --manifest-path crates/tcg-ai-bridge/Cargo.toml --release --features python --locked --offline -j 16
exec "$PYO3_PYTHON" ai/scripts/v7/run_v7_gpu.py b1 --gpu "$2" --uuid "$3" \\
    --extension "$CARGO_TARGET_DIR/release/lib_tcg_ai_bridge.so" \\
    --weights "$s3/armB_tiny_route/latest.pt" --out-dir "$work/results"
"""


def main() -> None:
    """将 HEAD 的指定源码目录经无密跳板发送至已获授权的单卡主机

    Raises:
        subprocess.CalledProcessError: 本地归档、远端编译、单卡核验或 B1 门禁失败。
    """
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, required=True, help="已获授权的物理卡号")
    cli.add_argument("--uuid", required=True, help="对应的完整 GPU UUID")
    cli.add_argument("--dry-run", action="store_true", help="仅在本地归档和打印命令，不连接主机")
    args = cli.parse_args()
    if args.gpu < 0 or not re.fullmatch(r"GPU-[\da-fA-F]{8}(?:-[\da-fA-F]{4}){3}-[\da-fA-F]{12}", args.uuid):
        cli.error("请指定非负物理卡号及完整 GPU UUID")

    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True).strip()
    archive = subprocess.check_output(
        ["git", "-c", "core.autocrlf=false", "archive", "--format=tar.gz", rev, "--", *_SOURCES], cwd=_ROOT
    )
    remote = shlex.join(["bash", "-c", _REMOTE, "v7-b1", rev, str(args.gpu), args.uuid])
    command = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=120",
        "-o",
        "ProxyCommand=ssh -o ServerAliveInterval=30 -W %h:%p a800-2-public",
        "4090-2",
        remote,
    ]
    print(f"HEAD {rev} ({len(archive)} bytes)", flush=True)
    if args.dry_run:
        print(shlex.join(command))
        return
    subprocess.run(command, input=archive, check=True)


if __name__ == "__main__":
    main()
