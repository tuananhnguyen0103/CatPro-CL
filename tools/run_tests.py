#!/usr/bin/env python
"""Minimal stdlib-only test runner for the CatPro-CL revision (pytest is not installed).

Purpose
    Discover ``test_*.py`` files (recursively; default: ``<repo>/tests``), import each
    file, and run every top-level function whose name starts with ``test_`` and that
    is defined in that file. Results are printed per test, with tracebacks for
    failures; the exit code is non-zero when anything fails.

Test-writing rules (keep tests pytest-compatible)
    * plain ``assert`` statements; no pytest import;
    * a test function takes no argument, or exactly one argument named ``tmp_path``
      (a fresh ``pathlib.Path`` temporary directory, deleted after a passing test);
    * skip with ``raise unittest.SkipTest("reason")`` (pytest honours it too);
    * helpers that are not tests must not start with ``test_``.

Import semantics follow pytest's default "prepend" mode: the first directory above
the test file that is not a package (no ``__init__.py``) is put at the front of
``sys.path`` and the file is imported under its (dotted) module name. The repo root
is also put on ``sys.path``, as ``python -m pytest`` run from the root would do.
stdout/stderr of each test are captured and shown only on failure (``-s`` disables).

Usage (from the repo root, Git Bash)
    PY=/c/Users/Lappro/miniconda3/envs/catpro_env/python.exe
    $PY tools/run_tests.py                              # everything under tests/
    $PY tools/run_tests.py tests/test_fixture_tiny.py   # one file (or a directory)
    $PY tools/run_tests.py -k "fixture and not legacy"  # pytest-like -k expression
    $PY tools/run_tests.py -x -s                        # stop at first failure, no capture

Exit codes: 0 all passed (skips allowed); 1 a test failed or a file did not import;
2 usage error; 5 no test collected (same code as pytest).
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import inspect
import io
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEST_DIR = REPO_ROOT / "tests"
SUPPORTED_ARGS = ("tmp_path",)
_K_KEYWORDS = ("and", "or", "not", "(", ")")


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------
def discover_files(paths: list[Path]) -> list[Path]:
    """Return the test files under ``paths`` (files are taken as given), sorted, unique."""
    found: list[Path] = []
    for p in paths:
        p = p.resolve()
        if p.is_file():
            found.append(p)
        elif p.is_dir():
            for f in sorted(p.rglob("test_*.py")):
                rel_parts = f.relative_to(p).parts[:-1]
                if any(part.startswith(".") or part == "__pycache__" for part in rel_parts):
                    continue
                found.append(f.resolve())
        else:
            raise FileNotFoundError("no such file or directory: %s" % p)
    unique: list[Path] = []
    for f in found:
        if f not in unique:
            unique.append(f)
    return unique


def module_name_and_basedir(path: Path) -> tuple[str, Path]:
    """pytest 'prepend' semantics: climb while the directory is a package."""
    parts = [path.stem]
    d = path.parent
    while (d / "__init__.py").is_file():
        parts.insert(0, d.name)
        d = d.parent
    return ".".join(parts), d


def import_test_file(path: Path):
    """Import ``path`` and return the module object (raises on any import problem)."""
    name, basedir = module_name_and_basedir(path)
    if str(basedir) not in sys.path:
        sys.path.insert(0, str(basedir))
    existing = sys.modules.get(name)
    if existing is not None:
        existing_file = getattr(existing, "__file__", None)
        if existing_file is None or Path(existing_file).resolve() != path:
            raise ImportError(
                "module name %r already imported from %s; test file basenames must be "
                "unique (as in pytest)" % (name, existing_file))
        return existing
    module = importlib.import_module(name)
    mod_file = getattr(module, "__file__", None)
    if mod_file is None or Path(mod_file).resolve() != path:
        raise ImportError("import of %r resolved to %s, expected %s" % (name, mod_file, path))
    return module


def collect_tests(module) -> list[tuple[str, object]]:
    """Top-level ``test_*`` functions defined in ``module``, in definition order."""
    out = []
    for name, obj in vars(module).items():
        if name.startswith("test_") and inspect.isfunction(obj) \
                and obj.__module__ == module.__name__:
            out.append((name, obj))
    return out


def required_args(fn) -> list[str]:
    """Names of parameters without defaults (these must be supported fixtures)."""
    req = []
    for p in inspect.signature(fn).parameters.values():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if p.default is p.empty:
            req.append(p.name)
    return req


# ---------------------------------------------------------------------------
# -k expression (pytest-like: case-insensitive substrings combined by and/or/not)
# ---------------------------------------------------------------------------
def compile_k(expr: str):
    tokens = re.findall(r"\(|\)|[^\s()]+", expr)
    if not tokens:
        raise ValueError("empty -k expression")
    pieces = []
    for t in tokens:
        if t in _K_KEYWORDS:
            pieces.append(t)
        else:
            pieces.append("(%r in _s)" % t.lower())
    code = compile(" ".join(pieces), "<-k>", "eval")  # SyntaxError -> usage error

    def match(node_id: str) -> bool:
        return bool(eval(code, {"__builtins__": {}}, {"_s": node_id.lower()}))

    return match


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
def display_path(path: Path) -> str:
    # Relative to the repo, else to the working directory: -k matches this id, so it must not carry
    # a machine-specific prefix such as /tmp (pytest matches -k below its rootdir, never absolute).
    for base in (REPO_ROOT, Path.cwd().resolve()):
        try:
            return path.relative_to(base).as_posix()
        except ValueError:
            pass
    return path.as_posix()


def format_exc_without_runner_frame() -> str:
    etype, value, tb = sys.exc_info()
    if tb is not None and tb.tb_next is not None:
        tb = tb.tb_next  # drop the runner's own frame
    return "".join(traceback.format_exception(etype, value, tb))


def run_test(fn, args: list[str], tmp_root: Path, capture: bool = True,
             keep_tmp: bool = False) -> dict:
    """Run one test function; return a result dict (status PASS/FAIL/SKIP)."""
    out_buf, err_buf = io.StringIO(), io.StringIO()
    tmp_dir = None
    kwargs = {}
    cwd = os.getcwd()
    result = {"status": "PASS", "detail": "", "tmp": None}
    t0 = time.perf_counter()
    try:
        if "tmp_path" in args:
            tmp_dir = Path(tempfile.mkdtemp(prefix=fn.__name__[:40] + "_", dir=str(tmp_root)))
            kwargs["tmp_path"] = tmp_dir
        if capture:
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                fn(**kwargs)
        else:
            fn(**kwargs)
    except KeyboardInterrupt:
        raise
    except unittest.SkipTest as exc:
        result["status"] = "SKIP"
        result["detail"] = str(exc)
    except BaseException:  # noqa: B902 - a test may raise SystemExit; report it as a failure
        result["status"] = "FAIL"
        result["detail"] = format_exc_without_runner_frame()
    finally:
        os.chdir(cwd)
    result["seconds"] = time.perf_counter() - t0
    result["stdout"] = out_buf.getvalue()
    result["stderr"] = err_buf.getvalue()
    if tmp_dir is not None:
        if result["status"] == "FAIL" or keep_tmp:
            result["tmp"] = tmp_dir
        else:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return result


def _indent(text: str, prefix: str = "    ") -> str:
    return "".join(prefix + line for line in text.splitlines(True))


def _robust_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError):
            pass


def main(argv: list[str] | None = None) -> int:
    _robust_streams()
    # Tests import the legacy packages (catprocl/, preprocessing/ at d81d8b7); never write
    # bytecode next to that evidence code.
    sys.dont_write_bytecode = True
    ap = argparse.ArgumentParser(description="Run tests/test_*.py without pytest.")
    ap.add_argument("paths", nargs="*", help="test files or directories (default: <repo>/tests)")
    ap.add_argument("-k", dest="keyword", default=None,
                    help="only run tests whose id 'path::name' matches this expression")
    ap.add_argument("-x", "--exitfirst", action="store_true", help="stop at the first failure")
    ap.add_argument("-s", dest="no_capture", action="store_true", help="do not capture output")
    ap.add_argument("--keep-tmp", action="store_true", help="keep every tmp_path directory")
    a = ap.parse_args(argv)

    try:
        matcher = compile_k(a.keyword) if a.keyword is not None else None
    except (SyntaxError, ValueError) as exc:
        print("usage error: bad -k expression %r (%s)" % (a.keyword, exc))
        return 2
    paths = [Path(p) for p in a.paths] if a.paths else [DEFAULT_TEST_DIR]
    try:
        files = discover_files(paths)
    except FileNotFoundError as exc:
        print("usage error: %s" % exc)
        return 2

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    tmp_root = Path(tempfile.mkdtemp(prefix="run_tests_"))
    counts = {"PASS": 0, "FAIL": 0, "SKIP": 0}
    import_errors = 0
    kept_tmp: list[Path] = []
    collected = 0
    t_start = time.perf_counter()
    stop = False

    print("python %s | repo %s" % (sys.version.split()[0], REPO_ROOT.as_posix()))
    for path in files:
        if stop:
            break
        shown = display_path(path)
        try:
            module = import_test_file(path)
        except KeyboardInterrupt:
            raise
        except BaseException:
            import_errors += 1
            print("ERROR %s (import failed)" % shown)
            print(_indent(traceback.format_exc()))
            if a.exitfirst:
                stop = True
            continue
        for name, fn in collect_tests(module):
            node_id = "%s::%s" % (shown, name)
            if matcher is not None and not matcher(node_id):
                continue
            collected += 1
            args = required_args(fn)
            unsupported = [x for x in args if x not in SUPPORTED_ARGS]
            if unsupported:
                counts["FAIL"] += 1
                print("FAIL  %s  (unsupported argument(s): %s; only %s is provided)"
                      % (node_id, ", ".join(unsupported), ", ".join(SUPPORTED_ARGS)))
                if a.exitfirst:
                    stop = True
                    break
                continue
            res = run_test(fn, args, tmp_root, capture=not a.no_capture, keep_tmp=a.keep_tmp)
            counts[res["status"]] += 1
            line = "%-5s %s  (%.2fs)" % (res["status"], node_id, res["seconds"])
            if res["status"] == "SKIP":
                line += "  skipped: %s" % res["detail"]
            print(line)
            if res["status"] == "FAIL":
                print(_indent(res["detail"]))
                for label in ("stdout", "stderr"):
                    if res[label]:
                        print("    --- captured %s ---" % label)
                        print(_indent(res[label], "    | "))
                if res["tmp"] is not None:
                    kept_tmp.append(res["tmp"])
                    print("    tmp_path kept at %s" % res["tmp"])
                if a.exitfirst:
                    stop = True
                    break

    elapsed = time.perf_counter() - t_start
    failed = counts["FAIL"] + import_errors
    if not a.keep_tmp and not kept_tmp:
        shutil.rmtree(tmp_root, ignore_errors=True)
    else:
        print("tmp_path directories kept under %s" % tmp_root.as_posix())
    summary = "%d passed, %d failed, %d skipped" % (counts["PASS"], counts["FAIL"], counts["SKIP"])
    if import_errors:
        summary += ", %d file(s) failed to import" % import_errors
    print("=== %s in %.2fs (%d file(s)) ===" % (summary, elapsed, len(files)))
    if failed:
        return 1
    if collected == 0:
        print("no tests collected")
        return 5
    return 0


if __name__ == "__main__":
    sys.exit(main())
