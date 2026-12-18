"""Install a narrow, idempotent source edit on the existing INT4 loader."""
import argparse
import ast
import os
from pathlib import Path
import shutil
import tempfile

TARGET = Path("isocline_infer/models/weight_loader.py")
MARKER = "# ISOCLINE_INFER_INT4_NATIVE_V5"
EDITS = [
    (
        "    model_path = Path(model_path)\n",
        """    # ISOCLINE_INFER_INT4_NATIVE_V5
    int4_dispatch = None
    if weight_quantization == "int4":
        from isocline_infer.models.int4_native_model import prepare_int4_backend

        group_size = int(os.environ.get("ISOCLINE_INFER_INT4_GROUP_SIZE", "128"))
        int4_dispatch = prepare_int4_backend(device, dtype, group_size)

    model_path = Path(model_path)
"""
    ),
    (
        '        group_size = int(os.environ.get("ISOCLINE_INFER_INT4_GROUP_SIZE", "128"))\n        report = quantize_model_int4(model, group_size)\n',
        """        report = quantize_model_int4(model, group_size)
        if int4_dispatch is not None:
            from isocline_infer.models.int4_native_model import enable_native_model_int4

            native_count = enable_native_model_int4(model, int4_dispatch)
            if native_count != report.layers:
                raise RuntimeError("Not every quantized INT4 projection received the native backend")
            print(f"[Isocline Infer] INT4 backend: adaptive; native modules: {native_count}/{report.layers}", flush=True)
        else:
            print("[Isocline Infer] INT4 backend: reference", flush=True)
"""
    ),
    (
        "Weight quantization: INT4 reference (group_size=",
        "Weight quantization: INT4 packed W4A16 (group_size="
    )
]


def transform(source):
    if MARKER in source:
        if all(new in source for _,new in EDITS):
            return source
        raise RuntimeError("V5 marker found with differing source; no changes made")
    if "# ISOCLINE_INFER_INT4_REFERENCE_V1" not in source:
        raise RuntimeError("Existing INT4 reference loader patch required")
    for old,new in EDITS:
        if source.count(old)!=1:
            raise RuntimeError(f"Expected one source anchor {old.splitlines()[0]!r}; no changes made")
        source=source.replace(old,new,1)
    ast.parse(source, filename=str(TARGET))
    return source


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    original=TARGET.read_text(encoding="utf-8")
    updated=transform(original)
    if updated==original:
        print("INT4 native V5 loader already installed")
        return
    if a.check:
        print("V5 loader anchors matched; no source changes made")
        return
    backup=TARGET.with_name(TARGET.name+".before_int4_native_v5")
    if backup.exists():
        raise RuntimeError(f"Backup already exists: {backup}; no changes made")
    shutil.copy2(TARGET,backup)
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=TARGET.parent,
                                         prefix=TARGET.stem+"_",suffix=".tmp",delete=False) as f:
            tmp=Path(f.name)
            f.write(updated)
        shutil.copymode(TARGET,tmp)
        os.replace(tmp,TARGET)
    finally:
        if tmp is not None and tmp.exists(): tmp.unlink()
    print(f"INT4 native V5 loader installed; original: {backup}")


if __name__=="__main__":
    main()
