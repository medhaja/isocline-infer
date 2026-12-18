"""Guarded source patch for the reference INT8 quantization module."""
import argparse
import ast
import os
from pathlib import Path
import shutil
import tempfile

TARGET = Path("isocline_infer/models/quantization.py")
MARKER = "# ISOCLINE_INFER_ADAPTIVE_INT8_V1"
EDITS = [
    (
        "from dataclasses import dataclass\n",
        "from dataclasses import dataclass\nimport os\n"
    ),
    (
        "    def __init__(self, qweight, scales, bias=None):\n        super().__init__()\n",
        "    def __init__(self, qweight, scales, bias=None, *, backend=\"reference\"):\n"
        "        super().__init__()\n"
        "        # ISOCLINE_INFER_ADAPTIVE_INT8_V1\n"
        "        if backend not in (\"reference\", \"adaptive\"):\n"
        "            raise ValueError(\"Unsupported INT8 backend\")\n"
        "        self.int8_backend = \"reference\"\n"
        "        self._native_device = None\n"
        "        if backend == \"adaptive\" and qweight.is_cuda:\n"
        "            from isocline_infer.kernels.int8_dispatch import prepare_adaptive\n"
        "            if prepare_adaptive(qweight.device.index):\n"
        "                self.int8_backend = \"adaptive\"\n"
        "                self._native_device = qweight.device\n"
    ),
    (
        "    def from_linear(cls, linear):\n",
        "    def from_linear(cls, linear, *, backend=\"reference\"):\n"
    ),
    (
        "        return cls(qweight, scales, linear.bias)\n",
        "        return cls(qweight, scales, linear.bias, backend=backend)\n"
    ),
    (
        "        weight = self.dequantize(x.dtype)\n",
        "        if self.int8_backend == \"adaptive\" and x.device == self._native_device:\n"
        "            from isocline_infer.kernels.int8_dispatch import dispatch_native\n"
        "            result = dispatch_native(x, self.qweight, self.scales, self.bias)\n"
        "            if result is not None:\n"
        "                return result\n"
        "        weight = self.dequantize(x.dtype)\n"
    ),
    (
        "    count = elements = before = after = 0\n",
        "    backend = os.environ.get(\"ISOCLINE_INFER_INT8_BACKEND\", \"reference\")\n"
        "    if backend not in (\"reference\", \"adaptive\"):\n"
        "        raise ValueError(f\"Unsupported INT8 backend: {backend!r}\")\n"
        "    count = elements = before = after = 0\n"
    ),
    (
        "            replacement = Int8Linear.from_linear(linear)\n",
        "            replacement = Int8Linear.from_linear(linear, backend=backend)\n"
    ),
    (
        "    return QuantizationReport(count, elements, before, after)\n",
        "    active = sum(isinstance(m, Int8Linear) and m.int8_backend == \"adaptive\"\n"
        "                 for m in model.modules())\n"
        "    print(f\"[Isocline Infer] INT8 backend requested: {backend}; adaptive modules: {active}/{count}\", flush=True)\n"
        "    return QuantizationReport(count, elements, before, after)\n"
    )
]


def transform(source):
    if MARKER in source:
        if all(new in source for _, new in EDITS):
            return source
        raise RuntimeError("Existing adaptive patch differs; inspect source manually.")
    for old,new in EDITS:
        if source.count(old) != 1:
            raise RuntimeError(f"Expected one exact anchor: {old.splitlines()[0]!r}. No changes made.")
        source = source.replace(old,new,1)
    ast.parse(source, filename=str(TARGET))
    return source


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    original=TARGET.read_text(encoding="utf-8")
    updated=transform(original)
    if updated == original:
        print("Adaptive patch already installed")
        return
    if args.check:
        print("All patch anchors matched. No source changes made.")
        return
    backup=TARGET.with_name("quantization.py.before_adaptive")
    if backup.exists():
        raise RuntimeError(f"Backup already exists: {backup}. No changes made.")
    shutil.copy2(TARGET,backup)
    temp=None
    try:
        with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=TARGET.parent,
                                         prefix="quantization_",suffix=".tmp",delete=False) as f:
            temp=Path(f.name)
            f.write(updated)
        shutil.copymode(TARGET,temp)
        os.replace(temp,TARGET)
    finally:
        if temp is not None and temp.exists():
            temp.unlink()
    print(f"Adaptive INT8 module installed; original saved as {backup}")


if __name__ == "__main__":
    main()
