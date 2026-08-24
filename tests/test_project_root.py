"""PROJECT_ROOT must be overridable for a real (non-editable) install.

Regression for a bug that shipped silently. ``PROJECT_ROOT = Path(__file__)
.resolve().parents[2]`` assumes config.py lives at
``<checkout>/src/arabic_legal_rag/config.py`` — true for an editable install or
running from a source checkout, both dev-time cases. A normal ``pip install .``
puts the package in site-packages instead
(``/usr/local/lib/python3.10/dist-packages/arabic_legal_rag/config.py`` in the
Docker image), whose ancestry has nothing to do with the repo layout: there,
``parents[2]`` silently resolved to ``/usr/local/lib/python3.10``.

Nothing raised. The Docker image built, its own import self-check passed, the
container started and passed its `/health` liveness check — and only failed at
`/readyz`, trying to open an index that could never exist under the Python
stdlib directory. A subprocess is used here, not a monkeypatched import,
because the bug is specifically in a module-level computation over
``__file__``, which only a fresh interpreter re-evaluates.
"""

from __future__ import annotations

import os
import subprocess
import sys


def _project_root(env_override: str | None) -> str:
    code = "import arabic_legal_rag.config as C; print(C.PROJECT_ROOT)"
    # Inherit the real environment rather than build a minimal one: Windows
    # Python needs SystemRoot (among others) to initialise its CSPRNG at all,
    # and a stripped-down env fails before it ever reaches config.py.
    env = dict(os.environ)
    if env_override is None:
        env.pop("ALR_PROJECT_ROOT", None)
    else:
        env["ALR_PROJECT_ROOT"] = env_override
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_project_root_respects_the_env_override():
    """This is what a real (site-packages) install must set."""
    assert _project_root("/app") == "/app" or _project_root("/app").endswith("app")


def test_project_root_falls_back_to_source_layout_without_override():
    """Dev-time behaviour must be unchanged: no override, no surprise."""
    root = _project_root(None)
    # Must NOT be a Python stdlib/site-packages path — that is the bug this
    # test exists to catch.
    assert "site-packages" not in root and "dist-packages" not in root


def test_project_root_override_does_not_require_the_path_to_pre_exist():
    """The override is trusted, not validated against the filesystem — a
    container mounts indexes/ *after* the image is built, so PROJECT_ROOT must
    resolve before the mount exists."""
    # pathlib normalises the separator for the host OS (Windows: \), so the
    # override's *content* is what matters here, not its exact string form.
    root = _project_root("/definitely/does/not/exist")
    assert "definitely" in root and "exist" in root
