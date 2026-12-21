"""单根 Python 包的安装位置与通用层依赖约束。"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import Path

import pytest

import tcg_ai

_PACKAGE = Path(__file__).resolve().parents[1] / "src" / "tcg_ai"


def _imports(tree: ast.AST, package: str) -> Iterator[tuple[int, str]]:
    # 枚举全部语法作用域，包括 TYPE_CHECKING、可选依赖和延迟导入。
    dynamic = {"__import__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                yield node.lineno, item.name
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            for item in node.names:
                yield node.lineno, f"{module}.{item.name}"
                if (module, item.name) in {("importlib", "import_module"), ("builtins", "__import__")}:
                    dynamic.add(item.asname or item.name)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = node.func.id if isinstance(node.func, ast.Name) else None
        attr = node.func.attr if isinstance(node.func, ast.Attribute) else None
        if name not in dynamic and attr not in {"import_module", "__import__"}:
            continue
        kwargs = {keyword.arg: keyword.value for keyword in node.keywords}
        target = node.args[0] if node.args else kwargs.get("name")
        if isinstance(target, ast.Constant) and isinstance(target.value, str):
            base = node.args[1] if len(node.args) > 1 else kwargs.get("package")
            context = base.value if isinstance(base, ast.Constant) and isinstance(base.value, str) else package
            yield node.lineno, resolve_name(target.value, context)


def _game_imports(tree: ast.AST, package: str) -> list[str]:
    return [
        f"{line}: {module}"
        for line, module in _imports(tree, package)
        if module == "tcg_ai.games" or module.startswith("tcg_ai.games.")
    ]


def test_common_does_not_import_games() -> None:
    """逐文件检查通用层依赖，并确认正在验证本仓的可编辑安装"""
    assert Path(tcg_ai.__file__).resolve() == _PACKAGE / "__init__.py"
    files = sorted((_PACKAGE / "common").rglob("*.py"))
    assert files, "未发现通用层源码"
    violations = []
    for path in files:
        package = ".".join(path.parent.relative_to(_PACKAGE.parent).parts)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        violations.extend(f"{path.relative_to(_PACKAGE)}:{error}" for error in _game_imports(tree, package))
    assert not violations, "\n".join(violations)


@pytest.mark.parametrize(
    "source",
    [
        "import tcg_ai.games.riftbound as game",
        "from tcg_ai import games as g",
        "if TYPE_CHECKING:\n    from ...games import riftbound",
        "def lazy():\n    from ... import games",
        "from importlib import import_module as load\nload('tcg_ai.games.riftbound')",
        "import importlib as lib\nlib.import_module('.games', package='tcg_ai')",
        "__import__('tcg_ai.games.riftbound')",
    ],
)
def test_reverse_import_guard_detects_aliases_and_relative_imports(source: str) -> None:
    """防止绝对、相对或字面量动态导入绕过依赖守卫"""
    assert _game_imports(ast.parse(source), "tcg_ai.common.models")
    assert not _game_imports(ast.parse("from .. import games\nimport tcg_ai.games_data"), "tcg_ai.common.models")
