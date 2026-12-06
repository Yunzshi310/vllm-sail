#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify built vLLM + vLLM SAIL wheels against startup import contracts.

Runs in the wheel build container without mutating site-packages or needing
PPU hardware or runtime-only dependencies (such as FlashInfer). Unpacks the
built ``vllm_sail-*.whl`` into a temporary directory, extracts the real
``flashinfer_sampler_supported`` implementation from ``vllm-*.whl``, and
verifies both wheel packaging and the legacy/compatible FlashInfer sampler-probe
contracts in an isolated ``python -I`` subprocess.
"""

from __future__ import annotations

import argparse
import ast
import configparser
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

_REQUIRED_VLLM_MEMBERS = (
    "vllm/v1/sample/ops/topk_topp_sampler.py",
    "vllm/v1/worker/gpu/sample/sampler.py",
)

_REQUIRED_SAIL_MEMBERS = (
    "vllm_sail/__init__.py",
    "vllm_sail/compat.py",
    "vllm_sail/patch/__init__.py",
    "vllm_sail/patch/bugfix/__init__.py",
    "vllm_sail/patch/bugfix/flashinfer_sampler_probe.py",
)

_SUBPROCESS_HARNESS = r"""
import importlib
import importlib.machinery
import importlib.util
import json
import sys
import types
from pathlib import Path

unpack_dir = Path(sys.argv[1]).resolve()
repo_root = Path(sys.argv[2]).resolve()
probe_source = sys.argv[3]
skip_compat_check = sys.argv[4] == "1"
platform_ep_spec = sys.argv[5]
general_ep_spec = sys.argv[6]

# Ensure imports resolve strictly from the unpacked wheel, never the checkout.
cleaned = []
for entry in sys.path:
    if not entry:
        continue
    try:
        resolved = Path(entry).resolve()
    except OSError:
        cleaned.append(entry)
        continue
    if resolved == repo_root or repo_root in resolved.parents:
        continue
    cleaned.append(entry)
sys.path[:] = [str(unpack_dir), *cleaned]


def _resolve_entry_point(spec: str):
    mod_name, sep, attr_path = spec.partition(":")
    if not sep or not mod_name or not attr_path:
        raise SystemExit(f"Invalid entry-point spec: {spec!r}")
    module = importlib.import_module(mod_name)
    mod_file = getattr(module, "__file__", None)
    if mod_file is None or not Path(mod_file).resolve().is_relative_to(unpack_dir):
        raise SystemExit(
            f"{module.__name__} resolved outside unpacked wheel: {mod_file}"
        )
    obj = module
    for attr in attr_path.split("."):
        obj = getattr(obj, attr)
    if not callable(obj):
        raise SystemExit(f"Entry point {spec!r} is not callable: {obj!r}")
    return module, obj


import vllm_sail
import vllm_sail.patch.bugfix as bugfix_pkg
from vllm_sail.patch.bugfix import flashinfer_sampler_probe
from vllm_sail.patch.utils import original_of

for mod in (vllm_sail, bugfix_pkg, flashinfer_sampler_probe):
    mod_file = Path(mod.__file__).resolve()
    if not mod_file.is_relative_to(unpack_dir):
        raise SystemExit(
            f"{mod.__name__} resolved outside unpacked wheel: {mod_file}"
        )

if not skip_compat_check:
    from vllm_sail.compat import check_vllm_compatibility

    check_vllm_compatibility(force=True, strict=True)

from vllm_sail.native import manifest as sail_manifest

upstream_ref = sail_manifest.load().upstream_ref.strip()
compat_vllm_version = (
    f"0.34.0+g{upstream_ref}" if len(upstream_ref) == 40 else upstream_ref
)

# Replace external vllm/torch/flashinfer in sys.modules with isolated stubs so
# the unpacked wheel's real plugin lifecycle (entry point -> register_out_of_tree
# -> patch.install -> bugfix.install -> flashinfer_sampler_probe.install) runs
# end-to-end against the real flashinfer_sampler_supported AST from vllm-*.whl.
for name in list(sys.modules):
    if (
        name == "vllm"
        or name.startswith("vllm.")
        or name in ("torch", "flashinfer")
        or name.startswith("flashinfer.")
    ):
        sys.modules.pop(name, None)

warnings = []
infos = []
logger = types.SimpleNamespace(
    debug=lambda *_args, **_kwargs: None,
    info=lambda *_args, **_kwargs: None,
    warning=lambda *_args, **_kwargs: None,
    info_once=lambda msg, *args, **kwargs: infos.append((msg, args)),
    warning_once=lambda msg, *args, **kwargs: warnings.append((msg, args)),
)


class _Envs(types.ModuleType):
    def __init__(self):
        super().__init__("vllm.envs")
        self._value = None

    def set(self, val):
        self._value = val

    def is_set(self, name):
        assert name == "VLLM_USE_FLASHINFER_SAMPLER"
        return self._value is not None

    @property
    def VLLM_USE_FLASHINFER_SAMPLER(self):
        if self._value is None:
            return True
        return self._value not in ("0", "false", "False", "")


envs_obj = _Envs()
platform_state = {"ppu": True, "cuda": True}


class _Platform:
    def is_ppu(self):
        return platform_state["ppu"]

    def is_cuda(self):
        return platform_state["cuda"]

    def get_device_capability(self):
        return types.SimpleNamespace(as_version_str=lambda: "8.9")

    def num_compute_units(self, _device_index):
        return 128


def _pkg(name, **attrs):
    mod = types.ModuleType(name)
    mod.__path__ = []
    for key, val in attrs.items():
        setattr(mod, key, val)
    sys.modules[name] = mod
    return mod


if importlib.util.find_spec("numpy") is None:
    _pkg("numpy")
_pkg("torch", accelerator=types.SimpleNamespace(current_device_index=lambda: 0))
_pkg("vllm", envs=envs_obj)
_pkg("vllm.version", __version__=compat_vllm_version)
sys.modules["vllm.envs"] = envs_obj
_pkg("vllm.logger", init_logger=lambda _name: logger)
_pkg("vllm.platforms", current_platform=_Platform())
_pkg("vllm.utils", random_uuid=lambda: "uuid")
_pkg("vllm.utils.math_utils", cdiv=lambda a, b: (a + b - 1) // b)
_pkg("vllm.utils.numa_utils", _can_auto_bind=lambda *a, **kw: True)
_pkg("vllm.v1")
_pkg("vllm.v1.engine")
_pkg(
    "vllm.v1.engine.async_llm",
    AsyncLLM=type("AsyncLLM", (), {"shutdown": lambda self, timeout=None: None}),
)
_pkg("vllm.v1.sample")
_pkg("vllm.v1.sample.ops")
_pkg("vllm.v1.attention")
_pkg("vllm.v1.attention.backends")
_pkg("vllm.v1.worker")
_pkg("vllm.v1.worker.gpu")
_pkg("vllm.v1.worker.gpu.sample")
_pkg("vllm.v1.worker.gpu.block_table", BlockTables=type("BlockTables", (), {}))
_pkg(
    "vllm.v1.worker.gpu.input_batch",
    InputBatch=type("InputBatch", (), {"make_dummy": classmethod(lambda cls, *a, **kw: None)}),
    InputBuffers=type("InputBuffers", (), {}),
    set_dummy_context=lambda *a, **kw: None,
)
_pkg(
    "vllm.v1.worker.gpu.model_runner",
    GPUModelRunner=type(
        "GPUModelRunner",
        (),
        {
            "prepare_dummy_attn": lambda self, *a, **kw: None,
            "execute_model": lambda self, *a, **kw: None,
        },
    ),
    dispatch_cg_and_sync_dp=lambda *a, **kw: (None, None),
)

# Keep vllm_sail/__init__.py, compat, patch, and patch.bugfix completely real;
# stub only post-bugfix plugin phases so full vLLM is not required here.
for mod_name in (
    "vllm_sail.patch.enhancement",
    "vllm_sail.patch.performance",
    "vllm_sail.ops",
    "vllm_sail.registry",
    "vllm_sail.profiling",
    "vllm_sail.profiling.layerwise",
    "vllm_sail.models",
):
    stub = _pkg(mod_name)
    if mod_name == "vllm_sail.registry":
        stub.register = lambda: None
    elif mod_name == "vllm_sail.models":
        stub.register_model = lambda: None
    elif mod_name in ("vllm_sail.profiling", "vllm_sail.profiling.layerwise"):
        stub.install = lambda: None
    parent_name, _, child_name = mod_name.rpartition(".")
    if parent_name in sys.modules:
        setattr(sys.modules[parent_name], child_name, stub)

topk_mod = _pkg(
    "vllm.v1.sample.ops.topk_topp_sampler",
    envs=envs_obj,
    logger=logger,
    current_platform=sys.modules["vllm.platforms"].current_platform,
    has_flashinfer=lambda: True,
    torch=sys.modules["torch"],
    _flashinfer_jit_unsupported_reason=lambda _cap: None,
)
exec(compile(probe_source, "<wheel-vllm-topk_topp_sampler>", "exec"), topk_mod.__dict__)
original_probe = topk_mod.flashinfer_sampler_supported
sampler_mod = _pkg(
    "vllm.v1.worker.gpu.sample.sampler",
    flashinfer_sampler_supported=original_probe,
)

flashinfer_state = {"has_wrapper": False, "backend_imports": 0}


class _BackendFinder:
    TARGET = "vllm.v1.attention.backends.flashinfer"

    def find_spec(self, fullname, path=None, target=None):
        if fullname == self.TARGET:
            return importlib.machinery.ModuleSpec(fullname, self)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        flashinfer_state["backend_imports"] += 1
        from flashinfer import BatchPrefillWithCausalBidirectionalRangesWrapper  # noqa: F401

        class FlashInferBackend:
            @classmethod
            def supports_compute_capability(cls, _cap):
                return True

        module.FlashInferBackend = FlashInferBackend


class _FlashInferModule(types.ModuleType):
    def __getattr__(self, name):
        if name == "BatchPrefillWithCausalBidirectionalRangesWrapper":
            if flashinfer_state["has_wrapper"]:
                return object
            raise ImportError(
                "cannot import name 'BatchPrefillWithCausalBidirectionalRangesWrapper' from 'flashinfer'",
                name="flashinfer",
            )
        raise AttributeError(name)


sys.modules["flashinfer"] = _FlashInferModule("flashinfer")
finder = _BackendFinder()
sys.meta_path.insert(0, finder)

try:
    _, platform_ep = _resolve_entry_point(platform_ep_spec)
    _, general_ep = _resolve_entry_point(general_ep_spec)
    if platform_ep() != "vllm_sail.platform.PPUPlatform":
        raise SystemExit(f"Unexpected platform entry-point return value: {platform_ep()!r}")
    general_ep()

    import vllm_sail.patch as patch_pkg

    if not patch_pkg.installed():
        raise SystemExit("vllm_sail.patch.install() did not run via general entry point")
    target_name = "vllm.v1.sample.ops.topk_topp_sampler.flashinfer_sampler_supported"
    if topk_mod.flashinfer_sampler_supported is original_probe:
        raise SystemExit("flashinfer_sampler_supported remained unpatched after general entry point")
    if original_of(topk_mod.flashinfer_sampler_supported, target_name) is not original_probe:
        raise SystemExit("flashinfer_sampler_supported patch marker did not record upstream original")
    if not any(record.target == target_name for record in patch_pkg.PATCH_REGISTRY):
        raise SystemExit(f"PATCH_REGISTRY missing {target_name}")
    assert sampler_mod.flashinfer_sampler_supported is topk_mod.flashinfer_sampler_supported

    # 1. Legacy container FlashInfer missing attention wrapper + unset env -> fallback False.
    sys.modules.pop(_BackendFinder.TARGET, None)
    flashinfer_state["has_wrapper"] = False
    envs_obj.set(None)
    assert topk_mod.flashinfer_sampler_supported() is False
    assert sampler_mod.flashinfer_sampler_supported() is False
    assert warnings, "expected warning_once on FlashInfer fallback"

    # 2. Explicit opt-in (=1) + missing wrapper -> fail closed with RuntimeError.
    sys.modules.pop(_BackendFinder.TARGET, None)
    envs_obj.set("1")
    try:
        topk_mod.flashinfer_sampler_supported()
    except RuntimeError as exc:
        assert isinstance(exc.__cause__, ImportError)
    else:
        raise SystemExit("expected RuntimeError for explicit VLLM_USE_FLASHINFER_SAMPLER=1")

    # 3. Explicit opt-out (=0) -> return False without importing flashinfer backend.
    sys.modules.pop(_BackendFinder.TARGET, None)
    before_imports = flashinfer_state["backend_imports"]
    envs_obj.set("0")
    assert topk_mod.flashinfer_sampler_supported() is False
    assert flashinfer_state["backend_imports"] == before_imports

    # 4. Newer compatible FlashInfer -> upstream path returns True.
    sys.modules.pop(_BackendFinder.TARGET, None)
    flashinfer_state["has_wrapper"] = True
    envs_obj.set(None)
    assert topk_mod.flashinfer_sampler_supported() is True
    assert sampler_mod.flashinfer_sampler_supported() is True
finally:
    if finder in sys.meta_path:
        sys.meta_path.remove(finder)

print(
    json.dumps(
        {
            "wheel_import_smoke": "passed",
            "sail_pkg": str(Path(vllm_sail.__file__).resolve()),
            "probe_pkg": str(Path(flashinfer_sampler_probe.__file__).resolve()),
        }
    )
)
"""


def _read_zip_text(zf: zipfile.ZipFile, member: str) -> str:
    try:
        return zf.read(member).decode("utf-8")
    except KeyError as exc:
        raise ValueError(f"missing required wheel member: {member}") from exc


def _extract_probe_source(vllm_wheel: Path) -> str:
    with zipfile.ZipFile(vllm_wheel) as zf:
        names = set(zf.namelist())
        for member in _REQUIRED_VLLM_MEMBERS:
            if member not in names:
                raise ValueError(f"{vllm_wheel} is missing {member}")
        sampler_text = _read_zip_text(zf, "vllm/v1/worker/gpu/sample/sampler.py")
        if "flashinfer_sampler_supported" not in sampler_text:
            raise ValueError(
                f"{vllm_wheel} sampler.py no longer references flashinfer_sampler_supported"
            )
        topk_text = _read_zip_text(zf, "vllm/v1/sample/ops/topk_topp_sampler.py")

    tree = ast.parse(topk_text)
    for node in tree.body:
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "flashinfer_sampler_supported"
        ):
            lines = topk_text.splitlines(keepends=True)
            return "".join(lines[node.lineno - 1 : node.end_lineno])
    raise ValueError(
        f"{vllm_wheel} topk_topp_sampler.py is missing flashinfer_sampler_supported"
    )


def _verify_sail_wheel_metadata(sail_wheel: Path) -> tuple[str, str]:
    with zipfile.ZipFile(sail_wheel) as zf:
        names = set(zf.namelist())
        for member in _REQUIRED_SAIL_MEMBERS:
            if member not in names:
                raise ValueError(f"{sail_wheel} is missing {member}")

        ep_members = [
            name for name in names if name.endswith(".dist-info/entry_points.txt")
        ]
        if len(ep_members) != 1:
            raise ValueError(
                f"{sail_wheel} expected one entry_points.txt, found {ep_members}"
            )
        parser = configparser.ConfigParser()
        parser.optionxform = str
        parser.read_string(_read_zip_text(zf, ep_members[0]))
        platform_ep = (
            parser.get("vllm.platform_plugins", "ppu", fallback=None)
            if parser.has_section("vllm.platform_plugins")
            else None
        )
        if platform_ep != "vllm_sail:register":
            raise ValueError(f"{sail_wheel} missing vllm.platform_plugins ppu entry")
        general_ep = (
            parser.get("vllm.general_plugins", "ppu", fallback=None)
            if parser.has_section("vllm.general_plugins")
            else None
        )
        if general_ep != "vllm_sail:register_out_of_tree":
            raise ValueError(f"{sail_wheel} missing vllm.general_plugins ppu entry")

        bugfix_init = _read_zip_text(zf, "vllm_sail/patch/bugfix/__init__.py")
        bugfix_tree = ast.parse(bugfix_init)
        install_fn = next(
            (
                node
                for node in bugfix_tree.body
                if isinstance(node, ast.FunctionDef) and node.name == "install"
            ),
            None,
        )
        if install_fn is None or not any(
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "install"
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "flashinfer_sampler_probe"
            for call in ast.walk(install_fn)
        ):
            raise ValueError(
                f"{sail_wheel} vllm_sail/patch/bugfix/__init__.py does not call "
                "flashinfer_sampler_probe.install()"
            )
        return platform_ep, general_ep


def run_build_smoke(
    *,
    vllm_wheel: Path,
    sail_wheel: Path,
    skip_compat_check: bool = False,
) -> int:
    if not vllm_wheel.is_file():
        raise FileNotFoundError(f"vLLM wheel not found: {vllm_wheel}")
    if not sail_wheel.is_file():
        raise FileNotFoundError(f"vLLM SAIL wheel not found: {sail_wheel}")

    probe_source = _extract_probe_source(vllm_wheel)
    platform_ep_spec, general_ep_spec = _verify_sail_wheel_metadata(sail_wheel)
    repo_root = Path(__file__).resolve().parents[2]

    with tempfile.TemporaryDirectory(prefix="ppu-wheel-smoke-") as tmp_dir:
        unpack_dir = Path(tmp_dir)
        with zipfile.ZipFile(sail_wheel) as zf:
            zf.extractall(unpack_dir)

        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                _SUBPROCESS_HARNESS,
                str(unpack_dir),
                str(repo_root),
                probe_source,
                "1" if skip_compat_check else "0",
                platform_ep_spec,
                general_ep_spec,
            ],
            cwd=unpack_dir,
            capture_output=True,
            text=True,
            check=False,
        )
    if proc.returncode != 0:
        detail = (proc.stdout + proc.stderr).strip()
        raise RuntimeError(f"wheel import smoke failed:\n{detail}")
    print(f"wheel_import_smoke=passed detail={proc.stdout.strip()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build_cmd = subparsers.add_parser(
        "build", help="Verify built vllm and vllm-sail wheel artifacts"
    )
    build_cmd.add_argument("--vllm-wheel", type=Path, required=True)
    build_cmd.add_argument("--sail-wheel", type=Path, required=True)
    build_cmd.add_argument(
        "--skip-compat-check",
        action="store_true",
        help="Skip vllm_sail.compat.check_vllm_compatibility() when testing offline synthetic wheels.",
    )
    args = parser.parse_args(argv)
    if args.command == "build":
        return run_build_smoke(
            vllm_wheel=args.vllm_wheel,
            sail_wheel=args.sail_wheel,
            skip_compat_check=args.skip_compat_check,
        )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
