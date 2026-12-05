"""RTen sessions dressed as ONNX Runtime sessions for gigaam's loader.

`gigaam.onnx_utils.load_onnx(..., session_factory=...)` accepts any object
that behaves like `onnxruntime.InferenceSession`: `get_inputs()`,
`get_outputs()` and `run(output_names, feeds)`. This module provides such a
factory backed by RTen (https://github.com/robertknight/rten), a pure-Rust
ONNX engine with self-contained wheels, so the sidecar can run the exported
GigaAM graphs without onnxruntime.

RTen reports `int64`-declared model outputs as `tensor(i32)` and returns
them as `int32` arrays; GigaAM's graphs use `int64` for lengths and stream
positions, so the adapter casts those outputs back to `int64`.
"""

from __future__ import annotations

import sys
from typing import Any, Optional


def ensure_ort_shim() -> None:
    """Satisfy `import onnxruntime` when it is not installed.

    `gigaam.onnx_utils` imports onnxruntime at module level but only uses it
    in code paths a `session_factory` bypasses — except an unconditional
    `rt.SessionOptions()` and a `GraphOptimizationLevel` attribute read in
    `load_onnx`. When the real package is absent (the point of rten mode),
    provide just that surface in `sys.modules`; when it is present, leave it
    alone.
    """
    if "onnxruntime" in sys.modules:
        return
    try:
        import onnxruntime  # noqa: F401, PLC0415
        return
    except ImportError:
        pass

    import types  # noqa: PLC0415

    shim = types.ModuleType("onnxruntime")

    class SessionOptions:  # noqa: D401 - attribute bag for load_onnx
        graph_optimization_level: Any = None
        intra_op_num_threads: int = 0
        inter_op_num_threads: int = 0
        log_severity_level: int = 3

    shim.SessionOptions = SessionOptions

    class GraphOptimizationLevel:  # noqa: D401 - namespace of constants
        ORT_ENABLE_ALL = "all"

    shim.GraphOptimizationLevel = GraphOptimizationLevel
    shim.get_available_providers = lambda: ["CPUExecutionProvider"]

    class InferenceSession:  # isinstance(_, InferenceSession) must be False
        pass

    shim.InferenceSession = InferenceSession
    sys.modules["onnxruntime"] = shim


ensure_ort_shim()


class RtenIoInfo:
    """The slice of `onnxruntime.NodeArg` gigaam reads: name, type, shape."""

    def __init__(self, name: str, type_: str, shape: Any) -> None:
        self.name = name
        self.type = type_
        self.shape = shape

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"RtenIoInfo({self.name!r}, {self.type}, {self.shape})"


def rten_session_factory(path):
    return RtenSession(path)


class RtenSession:
    def __init__(self, path) -> None:
        import rten  # noqa: PLC0415 - deferred: only needed in rten mode

        self._rten = rten
        self.model = rten.Model(str(path))
        self._inputs = [self._io(info) for info in self.model.get_inputs()]
        self._outputs = [self._io(info) for info in self.model.get_outputs()]

    @staticmethod
    def _io(info: Any) -> RtenIoInfo:
        # RTen maps int64/bool to i32 and float64 to f32, and reports the
        # mapped type.
        return RtenIoInfo(info.name, info.type, info.shape)

    def get_inputs(self) -> list[RtenIoInfo]:
        return list(self._inputs)

    def get_outputs(self) -> list[RtenIoInfo]:
        return list(self._outputs)

    def run(self, output_names: Optional[list[str]], feeds: dict[str, Any]) -> list[Any]:
        feeds = {
            name: self._prepare(value) for name, value in feeds.items()
        }
        names = list(output_names) if output_names is not None else None
        outputs = self.model.run(names, feeds)
        return [self._restore(info, value) for info, value in zip(self._outputs, outputs)]

    @staticmethod
    def _prepare(value: Any) -> Any:
        # RTen converts int64/bool/float64 inputs itself; only make float16
        # explicit (unsupported) and keep arrays contiguous.
        import numpy as np  # noqa: PLC0415

        array = np.asarray(value)
        if array.dtype == np.float16:
            array = array.astype(np.float32)
        return np.ascontiguousarray(array)

    def _restore(self, info: RtenIoInfo, value: Any) -> Any:
        import numpy as np  # noqa: PLC0415

        if info.type in ("tensor(int64)", "tensor(bool)") and value.dtype == np.int32:
            return value.astype(np.int64, copy=False)
        if info.type == "tensor(float64)" and value.dtype == np.float32:
            return value.astype(np.float64, copy=False)
        return value
