# SPDX-License-Identifier: Apache-2.0
"""Fall back cleanly when FlashInfer's sampler probe hits an ImportError on PPU.

PR #528 removed ``VLLM_USE_FLASHINFER_SAMPLER=0`` from ``PPUPlatform.__init__``
so newer runtime images with a matching FlashInfer distribution can use the
FlashInfer top-k/top-p sampler. However, upstream ``flashinfer_sampler_supported()``
unconditionally imports ``vllm.v1.attention.backends.flashinfer`` (which imports
``BatchPrefillWithCausalBidirectionalRangesWrapper`` from ``flashinfer``) before
evaluating ``unsupported_reason``. On PPU runtime images whose preinstalled
FlashInfer lacks that attention-only wrapper, worker startup crashes in
``Sampler.__init__`` with ``ImportError`` before any sampling kernel runs.

This bugfix wraps ``flashinfer_sampler_supported()`` on PPU:
- Compatible FlashInfer and ``VLLM_USE_FLASHINFER_SAMPLER=0`` behave identically
  to upstream.
- If importing FlashInfer (``flashinfer`` or ``flashinfer.*``) raises
  ``ImportError`` on PPU when ``VLLM_USE_FLASHINFER_SAMPLER`` is unset, log a
  warning once and return ``False`` so vLLM falls back to its native sampler.
- If the user explicitly opted in (``VLLM_USE_FLASHINFER_SAMPLER=1``), raise
  ``RuntimeError`` chained to the ``ImportError``, matching upstream's contract
  for unavailable explicit opt-ins.
- Non-PPU platforms and unrelated ``ImportError`` failures propagate unchanged.
"""

from __future__ import annotations

import functools
import sys
from collections.abc import Callable

from vllm_sail.patch.utils import patch

_MODULE = "vllm.v1.sample.ops.topk_topp_sampler"
_TARGET = "flashinfer_sampler_supported"
_CONSUMERS = ("vllm.v1.worker.gpu.sample.sampler",)
_installed = False


def _is_flashinfer_import_error(exc: ImportError) -> bool:
    """Return True when ``exc`` originates from importing ``flashinfer``."""
    name = getattr(exc, "name", None) or ""
    if name == "flashinfer" or name.startswith("flashinfer."):
        return True
    if not name:
        path = str(getattr(exc, "path", None) or "")
        return "flashinfer" in path.lower() or "flashinfer" in str(exc).lower()
    return False


def _wrap_flashinfer_sampler_supported(
    original: Callable[[], bool],
) -> Callable[[], bool]:
    @functools.wraps(original)
    def flashinfer_sampler_supported() -> bool:
        from vllm import envs
        from vllm.logger import init_logger
        from vllm.platforms import current_platform

        if not current_platform.is_ppu():
            return original()

        try:
            return original()
        except ImportError as exc:
            if not _is_flashinfer_import_error(exc):
                raise
            if (
                envs.is_set("VLLM_USE_FLASHINFER_SAMPLER")
                and envs.VLLM_USE_FLASHINFER_SAMPLER
            ):
                raise RuntimeError(
                    f"FlashInfer top-p/top-k sampling unavailable: {exc}. "
                    "Unset VLLM_USE_FLASHINFER_SAMPLER=1."
                ) from exc
            init_logger(_MODULE).warning_once(
                "FlashInfer top-p/top-k sampling unavailable: %s; falling back. "
                "Set VLLM_USE_FLASHINFER_SAMPLER=0 to silence.",
                exc,
            )
            return False

    return flashinfer_sampler_supported


def install() -> None:
    """Install the PPU FlashInfer sampler-probe fallback once per process."""
    global _installed
    if _installed:
        return

    from vllm.v1.sample.ops import topk_topp_sampler

    original = topk_topp_sampler.flashinfer_sampler_supported
    wrapped = _wrap_flashinfer_sampler_supported(original)
    metadata = dict(
        reason=(
            "Upstream flashinfer_sampler_supported() imports "
            "vllm.v1.attention.backends.flashinfer (including "
            "BatchPrefillWithCausalBidirectionalRangesWrapper) before checking "
            "availability, crashing PPU worker startup when the container's "
            "FlashInfer package lacks that attention wrapper."
        ),
        remove_when=(
            "upstream vLLM gates FlashInfer imports inside "
            "flashinfer_sampler_supported() or all supported PPU runtime images "
            "ship a FlashInfer version exporting the attention wrapper."
        ),
    )
    patch(_MODULE, _TARGET, **metadata)(wrapped)
    for consumer_name in _CONSUMERS:
        consumer = sys.modules.get(consumer_name)
        if consumer is not None and getattr(consumer, _TARGET, None) is original:
            patch(consumer_name, _TARGET, **metadata)(wrapped)

    _installed = True
