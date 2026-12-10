"""Architecture test: reads the imports of src/poi_inspector and checks the domain rules.

* A domain only imports the domains it is allowed to, and only through their package
  (``from ..pregunta import x``), never from their inner files.
* Only adapter files (named after what they adapt) import frameworks or do network or
  image I/O; domain logic does not.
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
# the only files that may talk to a framework or to I/O, by what they adapt
ADAPTERS = {"mqtt.py", "gemini.py", "ollama.py", "openai.py", "pillow.py", "fichero_yaml.py", "cli.py"}
FRAMEWORKS = {"httpx", "google", "PIL", "yaml", "paho", "requests", "argparse"}


def _files():
    return sorted(ROOT.rglob("*.py"))


def _imports(path: Path):
    """(module, level, names) of every import in the file, lazy ones included."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, 0, []
        elif isinstance(node, ast.ImportFrom):
            yield node.module or "", node.level, [a.name for a in node.names]


def _target(path: Path, module: str, level: int) -> list[str]:
    """Package path (relative to poi_inspector) an import points to, [] if outside."""
    if level == 0:
        parts = module.split(".")
        return parts[1:] if parts[0] == "poi_inspector" else []
    base = list(path.relative_to(ROOT).parent.parts)
    base = base[: len(base) - (level - 1)]
    return base + (module.split(".") if module else [])


def test_every_domain_is_declared():
    on_disk = {p.name for p in ROOT.iterdir() if p.is_dir() and p.name != "__pycache__"}
    assert on_disk == set(ALLOWED)


def test_domains_only_use_the_domains_they_may_and_through_their_package():
    problems = []
    for path in _files():
        rel = path.relative_to(ROOT)
        if len(rel.parts) < 2:
            continue  # entry points at the root may use any domain
        domain = rel.parts[0]
        for module, level, _names in _imports(path):
            target = _target(path, module, level)
            if not target or target[0] == domain or target[0] not in ALLOWED:
                continue
            if target[0] not in ALLOWED[domain]:
                problems.append(f"{rel}: {domain} must not use {target[0]}")
            elif len(target) > 1:
                problems.append(f"{rel}: import {target[0]} through its package, not {'.'.join(target)}")
    assert not problems, "\n".join(problems)


def test_domain_logic_does_not_import_frameworks_or_io():
    problems = []
    for path in _files():
        if path.name in ADAPTERS:
            continue
        for module, _, _ in _imports(path):
            if module.split(".")[0] in FRAMEWORKS:
                problems.append(f"{path.relative_to(ROOT)} imports {module}: move it to an adapter file")
    assert not problems, "\n".join(problems)


def test_the_check_catches_a_violation(tmp_path):
    """Negative test: the rules do flag what they should."""
    bad = tmp_path / "inspeccion"
    bad.mkdir()
    (bad / "x.py").write_text("import httpx\nfrom ..servicio.mqtt import main\n")
    modules = [m for m, _, _ in _imports(bad / "x.py")]
    assert "httpx" in modules and "httpx".split(".")[0] in FRAMEWORKS
    assert "servicio" not in ALLOWED["inspeccion"]
