"""Guarded, idempotent mixed-precision addition to V5 weight_loader."""
import argparse
import ast
import os
from pathlib import Path
import shutil
import tempfile

TARGET=Path("isocline_infer/models/weight_loader.py")
MARKER="# ISOCLINE_INFER_MIXED_NATIVE_V7"
EDITS=[
    ('if weight_quantization not in ("fp16", "int8", "int4"):',
     'if weight_quantization not in ("fp16", "int8", "int4", "mixed"):'),
    ('"expected fp16, int8 or int4"','"expected fp16, int8, int4 or mixed"'),
    ('    model_path = Path(model_path)\n',
     '''    # ISOCLINE_INFER_MIXED_NATIVE_V7
    mixed_plan = None
    if weight_quantization == "mixed":
        from isocline_infer.models.native_mixed_quantization import prepare_native_mixed

        mixed_plan = prepare_native_mixed(device, dtype)

    model_path = Path(model_path)
'''),
    ('    return model\n',
     '''    if mixed_plan is not None:
        from isocline_infer.models.native_mixed_quantization import quantize_native_mixed_model

        quantize_native_mixed_model(model, mixed_plan)

    return model
''')
]


def transform(source):
    if MARKER in source:
        if all(new in source for _,new in EDITS):
            return source
        raise RuntimeError("V7 marker found with differing source; no changes made")
    if "# ISOCLINE_INFER_INT4_NATIVE_V5" not in source:
        raise RuntimeError("V5 native INT4 loader required")
    for old,new in EDITS:
        if source.count(old)!=1:
            raise RuntimeError(f"Expected one exact anchor {old.splitlines()[0]!r}; no changes made")
        source=source.replace(old,new,1)
    ast.parse(source,filename=str(TARGET))
    return source


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    source=TARGET.read_text(encoding="utf-8")
    updated=transform(source)
    if updated==source:
        print("V7 mixed loader already installed");return
    if args.check:
        print("V7 loader anchors matched; no source changes made");return
    backup=TARGET.with_name(TARGET.name+".before_native_mixed_v7")
    if backup.exists(): raise RuntimeError(f"Backup exists: {backup}")
    shutil.copy2(TARGET,backup)
    tmp=None
    try:
        with tempfile.NamedTemporaryFile("w",encoding="utf-8",dir=TARGET.parent,delete=False) as f:
            tmp=Path(f.name);f.write(updated)
        shutil.copymode(TARGET,tmp)
        os.replace(tmp,TARGET)
    finally:
        if tmp is not None and tmp.exists():tmp.unlink()
    print(f"V7 mixed loader installed; backup: {backup}")


if __name__=="__main__":main()
