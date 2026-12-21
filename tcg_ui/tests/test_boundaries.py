"""检查工作台源码、模块导入方向和本机双人服务的依赖边界"""

from __future__ import annotations

import ast
import os
import re
import stat
import tomllib
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_LOWER = {"tcg_core", "tcg_database", "tcg_ai"}
_AI_CRATES = ("tcg-ai", "pyo3", "torch-sys", "tch", "onnxruntime")
_RETIRED = {"tcg_" + part for part in ("kernel", "data", "rules")} | {"v3_" + "workbench"}
_SKIP = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    "dist",
    "target",
    "target-l1",
    "vendor",
    "third_party",
    "history",
    "archive",
    "artifacts",
    "archives",
    "evidence",
    "exports",
    "runs",
    "userdata",
    "TCG-DATA",
    ".workbench",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".vite",
    "tmp",
    "scratch",
}
_SCRIPT = {".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts"}


def _sources() -> Iterator[Path]:
    # 同时覆盖尚未 git add 的新插件。只遍历源码，不穿过目录联接或符号链接。
    def allowed(path: Path) -> bool:
        info = path.lstat()
        return not (
            stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        )

    for base, dirs, files in os.walk(_ROOT):
        directory = Path(base)
        dirs[:] = [d for d in dirs if d not in _SKIP and allowed(directory / d)]
        for name in dirs:
            if name in _RETIRED:
                yield (directory / name).relative_to(_ROOT)
        for name in files:
            path = directory / name
            if (path.suffix in _SCRIPT | {".py", ".pyi", ".rs"} or name == "Cargo.toml") and allowed(path):
                yield path.relative_to(_ROOT)


def _python_imports(source: str) -> Iterator[tuple[int, str]]:
    tree = ast.parse(source)
    dynamic = {"__import__", "import_module"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if node.module == "importlib" and alias.name == "import_module":
                    dynamic.add(alias.asname or alias.name)
                yield node.lineno, ".".join((node.module or "", alias.name))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute)):
            name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr
            if name in dynamic:
                target = (
                    node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg == "name"), None)
                )
                if isinstance(target, ast.Constant) and isinstance(target.value, str):
                    yield node.lineno, target.value


# 先跳过注释和普通字符串。识别静态引用、再导出、类型导入与字面量懒加载。
_JS = re.compile(
    r"""//[^\n]*|/\*[\s\S]*?\*/"""
    r"""|(?:\bfrom\s*|\bimport\s*|\b(?:require|import)\s*\(\s*)(["'\x60])(?P<path>[^"'\x60\n]+)\1"""
    r"""|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\x60(?:\\.|[^\x60\\])*\x60"""
)
_RUST = re.compile(
    r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"'
    r"|(?:\b(?:use|extern\s+crate|mod)\s+(?:::)?|\b(?=\w+::))(?P<path>\w+)"
)


def _imports(path: Path, source: str) -> Iterator[tuple[int, str]]:
    if path.suffix in {".py", ".pyi"}:
        yield from _python_imports(source)
    elif path.name == "Cargo.toml":
        manifest = tomllib.loads(source)
        for block in (manifest, *manifest.get("target", {}).values(), manifest.get("workspace", {})):
            for section in ("dependencies", "dev-dependencies", "build-dependencies"):
                for name, spec in block.get(section, {}).items():
                    yield 1, name
                    if isinstance(spec, dict):
                        yield 1, spec.get("package", "")
                        yield 1, spec.get("path", "")
    else:
        regex = _RUST if path.suffix == ".rs" else _JS
        line, previous = 1, 0
        for match in regex.finditer(source):
            if match["path"]:
                line += source.count("\n", previous, match.start())
                previous = match.start()
                yield line, match["path"]


def _violations(path: Path, source: str) -> Iterator[str]:
    for line, module in _imports(path, source):
        parts = set(re.split(r"[/\\.:@?]+", module.replace("-", "_")))
        if (
            parts & _RETIRED
            or (path.parts[:2] == ("tcg_ui", "common") and "games" in parts)
            or (path.parts[0] in _LOWER and "tcg_ui" in parts)
            or (path.parts[:3] == ("tcg_ui", "games", "ptcg") and "tcg_ai" in parts)
        ):
            yield f"{path.as_posix()}:{line} -> {module}"


def test_source_boundaries() -> None:
    """检查旧规则包残留、通用层对具体游戏的依赖和下层对工作台的反向引用"""
    errors = []
    seen = set()
    for path in _sources():
        if path.name in _RETIRED:
            errors.append(path.as_posix())
            continue
        seen.add(path.parts[0])
        errors.extend(_violations(path, (_ROOT / path).read_text(encoding="utf-8-sig")))
    assert _LOWER | {"tcg_ui"} <= seen
    assert not errors, "\n".join(sorted(errors))


def test_ptcg_service_has_no_ai_dependency() -> None:
    """从共享锁文件检查双人服务的完整传递依赖，拒绝加载推理桥和 Python"""
    manifest = _ROOT / "tcg_ui/games/ptcg/backend/Cargo.toml"
    source = manifest.read_text(encoding="utf-8")
    service = tomllib.loads(source)["package"]["name"]
    declared = {name for _, name in _imports(manifest, source)}
    assert not {name for name in declared if name.replace("_", "-").startswith(_AI_CRATES)}
    edges = defaultdict(set)
    for package in tomllib.loads((_ROOT / "Cargo.lock").read_text(encoding="utf-8"))["package"]:
        edges[package["name"]].update(item.split()[0] for item in package.get("dependencies", []))
    pending = [service]
    visited = set()
    while pending:
        name = pending.pop()
        if name not in visited:
            visited.add(name)
            pending.extend(edges[name])
    assert "tcg-ptcg" in visited, "未找到服务到 PTCG 宿主的依赖路径"
    assert not {name for name in visited if name.replace("_", "-").startswith(_AI_CRATES)}


@pytest.mark.parametrize(
    ("file", "source"),
    [
        ("tcg_ui/common/service.py", "from .. import games"),
        ("tcg_ui/common/api.py", "from tcg_ui.games import example"),
        ("tcg_ui/common/app.ts", 'export { Board } from "../games/example"'),
        ("tcg_ui/common/app.tsx", 'import type { Data } from "@/games/example"'),
        ("tcg_ui/common/loader.js", 'import("/tcg_ui/games/example")'),
        ("tcg_ui/common/helper.cjs", 'require("../../games/example")'),
        ("tcg_database/parser.py", "from importlib import import_module as load\nload('tcg_ui.common')"),
        ("tcg_core/src/lib.rs", "use tcg_ui::service;"),
        ("tcg_ui/games/ptcg/backend/Cargo.toml", '[dependencies]\nmodel = { path = "../../../../tcg_ai/bridge" }'),
        ("tcg_ai/Cargo.toml", '[dependencies]\nui = { package = "tcg-ui", version = "1" }'),
    ],
)
def test_import_examples(file: str, source: str) -> None:
    """验证相对导入、类型导入、动态导入和包别名均会触发检查

    Args:
        file: 模拟源码的仓库相对路径。
        source: 模拟引用语句。
    """
    assert list(_violations(Path(file), source))


def test_retired_imports() -> None:
    """退役包的直接导入与动态导入都应拒绝"""
    for package in _RETIRED:
        assert list(_violations(Path("script.py"), f"import {package}"))
        assert list(_violations(Path("script.js"), f'import("{package}/submodule")'))


def test_ignore_comments_and_similar_names() -> None:
    """验证注释、资料字符串和近似包名不会被视为可执行引用"""
    assert not list(_violations(Path("tcg_ui/common/source.ts"), '// import "../games/example"\nimport "./games_data"'))
    assert not list(_violations(Path("tcg_core/source.rs"), 'let note = "tcg_ui::Panel";'))
    assert not list(_violations(Path("tcg_ai/a.py"), "import tcg_ui_utils"))
