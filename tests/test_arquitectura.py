"""Architecture test: reads the imports and calls of src/poi_inspector and checks the domain rules.

* A domain only imports the domains it is allowed to, and only through their package
  (``from ..pregunta import x``), never from their inner files.
* Only adapter files (named after what they adapt) import frameworks or touch files:
  domain logic does not (HTTP, YAML, MQTT, images, ``open()``, ``Path.read_text()``...).

Known debt: ``servicio/mqtt.py`` still holds the service loop (queue, threads, orchestration)
next to the MQTT wiring; it is an adapter by name and is flagged in the PR.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src" / "poi_inspector"

# domain -> domains it may use (the graph has no cycles)
ALLOWED = {
    "configuracion": set(),
    "pregunta": {"configuracion"},
    "proveedores": {"configuracion", "pregunta"},
    "inspeccion": {"configuracion", "pregunta", "proveedores"},
    "simulacion": set(),
    "evaluacion": {"inspeccion", "simulacion"},
    "servicio": {"configuracion", "inspeccion", "pregunta", "proveedores"},
}
# the only files that may talk to a framework or to files, by what they adapt
ADAPTERS = {
    "mqtt.py",
    "http.py",
    "gemini.py",
    "ollama.py",
    "openai.py",
    "pillow.py",
    "fichero_yaml.py",
    "fichero_respuestas.py",
    "ficheros.py",
    "cli.py",
}
FRAMEWORKS = {"httpx", "google", "PIL", "yaml", "paho", "requests", "argparse", "urllib", "socket"}
FILE_CALLS = {"read_text", "read_bytes", "write_text", "write_bytes", "open"}


def _files(root: Path):
    return sorted(root.rglob("*.py"))


def _parse(path: Path) -> ast.AST:
    return ast.parse(path.read_text(encoding="utf-8"))


def _targets(root: Path, path: Path, node: ast.Import | ast.ImportFrom) -> list[list[str]]:
    """Package paths (relative to poi_inspector) an import points to; [] if outside the package."""
    if isinstance(node, ast.Import):
        return [a.name.split(".")[1:] for a in node.names if a.name.split(".")[0] == "poi_inspector"]
    module = (node.module or "").split(".") if node.module else []
    if node.level == 0:
        return [module[1:]] if module and module[0] == "poi_inspector" else []
    base = list(path.relative_to(root).parent.parts)
    base = base[: len(base) - (node.level - 1)]
    if module:
        return [base + module]
    return [base + [a.name] for a in node.names]  # ``from .. import servicio``


def problemas_de_dominios(root: Path, allowed: dict[str, set[str]] = ALLOWED) -> list[str]:
    problems = []
    on_disk = {p.name for p in root.iterdir() if p.is_dir() and any(p.glob("*.py"))}
    for extra in sorted(on_disk - set(allowed)):
        problems.append(f"{extra}/: folder that is not a declared domain")
    for path in _files(root):
        rel = path.relative_to(root)
        if len(rel.parts) < 2:
            continue  # entry points at the root may use any domain
        domain = rel.parts[0]
        for node in ast.walk(_parse(path)):
            if not isinstance(node, ast.Import | ast.ImportFrom):
                continue
            for target in _targets(root, path, node):
                if not target or target[0] == domain or target[0] not in allowed:
                    continue
                if target[0] not in allowed.get(domain, set()):
                    problems.append(f"{rel}: {domain} must not use {target[0]}")
                elif len(target) > 1:
                    problems.append(f"{rel}: import {target[0]} through its package, not {'.'.join(target)}")
    return problems


def problemas_de_marcos(root: Path, adapters: set[str] = ADAPTERS) -> list[str]:
    problems = []
    for path in _files(root):
        if path.name in adapters:
            continue
        rel = path.relative_to(root)
        for node in ast.walk(_parse(path)):
            if isinstance(node, ast.Import):
                modules = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                modules = [node.module or ""]
            else:
                modules = []
            for module in modules:
                if module.split(".")[0] in FRAMEWORKS:
                    problems.append(f"{rel} imports {module}: move it to an adapter file")
            if isinstance(node, ast.Call):
                func = node.func
                name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
                if name in FILE_CALLS:
                    problems.append(f"{rel}:{node.lineno} touches files with {name}(): move it to an adapter file")
    return problems


def test_domains_are_declared_and_only_use_the_domains_they_may():
    assert problemas_de_dominios(ROOT) == []


def test_domain_logic_does_not_import_frameworks_or_touch_files():
    assert problemas_de_marcos(ROOT) == []


def test_the_rules_detect_a_violation_of_each_kind(tmp_path):
    """Negative test: a tree with one violation per rule, and a clean adapter that must pass."""
    (tmp_path / "inspeccion").mkdir()
    (tmp_path / "pregunta").mkdir()
    (tmp_path / "servicio").mkdir()
    (tmp_path / "ruido").mkdir()
    (tmp_path / "ruido" / "x.py").write_text("")
    (tmp_path / "pregunta" / "prompt.py").write_text("")
    (tmp_path / "pregunta" / "__init__.py").write_text("")
    (tmp_path / "servicio" / "__init__.py").write_text("")
    (tmp_path / "inspeccion" / "dominio_prohibido.py").write_text("from ..servicio import x\n")
    (tmp_path / "inspeccion" / "dominio_vacio.py").write_text("from .. import servicio\n")
    (tmp_path / "inspeccion" / "tripas.py").write_text("from ..pregunta.prompt import x\n")
    (tmp_path / "inspeccion" / "marco.py").write_text("import httpx\nfrom yaml import safe_load\n")
    (tmp_path / "inspeccion" / "ficheros_sueltos.py").write_text(
        "from pathlib import Path\nopen('a')\nPath('b').read_text()\nPath('c').write_bytes(b'')\n"
    )
    (tmp_path / "inspeccion" / "http.py").write_text("import httpx\nopen('a')\n")  # an adapter: allowed
    allowed = {"inspeccion": {"pregunta"}, "pregunta": set(), "servicio": set()}

    dominios = "\n".join(problemas_de_dominios(tmp_path, allowed))
    assert "ruido/: folder that is not a declared domain" in dominios
    assert "dominio_prohibido.py: inspeccion must not use servicio" in dominios
    assert "dominio_vacio.py: inspeccion must not use servicio" in dominios
    assert "tripas.py: import pregunta through its package" in dominios

    marcos = "\n".join(problemas_de_marcos(tmp_path, {"http.py"}))
    assert "marco.py imports httpx" in marcos and "marco.py imports yaml" in marcos
    assert "ficheros_sueltos.py:2 touches files with open()" in marcos
    assert "read_text()" in marcos and "write_bytes()" in marcos
    assert "http.py" not in marcos
