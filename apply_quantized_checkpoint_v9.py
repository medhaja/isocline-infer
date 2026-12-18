"""Guarded checkpoint route addition; unchanged existing precision routes."""
import argparse
import ast
import os
from pathlib import Path
import shutil
import tempfile

TARGET=Path("isocline_infer/models/weight_loader.py")
MARKER="# ISOCLINE_INFER_PACKED_CHECKPOINT_V9"
OLD='    if weight_quantization not in ("fp16", "int8", "int4", "mixed"):\n'
NEW='''    # ISOCLINE_INFER_PACKED_CHECKPOINT_V9
    if weight_quantization == "checkpoint":
        from isocline_infer.models.quantized_checkpoint import load_quantized_checkpoint

        checkpoint_path = os.environ.get("ISOCLINE_INFER_QUANTIZED_CHECKPOINT") or model_path
        return load_quantized_checkpoint(
            checkpoint_path, assets_path=model_path, device=device, dtype=dtype
        )

''' + OLD
ERR_OLD='"expected fp16, int8, int4 or mixed"'
ERR_NEW='"expected fp16, int8, int4, mixed or checkpoint"'


def transform(source):
    if MARKER in source:
        if NEW in source and ERR_NEW in source:
            return source
        raise RuntimeError("V9 marker found with differing source; no changes made")
    if "# ISOCLINE_INFER_MIXED_NATIVE_V7" not in source:
        raise RuntimeError("V7 mixed loader required")
    for old,new in ((OLD,NEW),(ERR_OLD,ERR_NEW)):
        if source.count(old)!=1:
            raise RuntimeError(f"Expected one exact anchor {old!r}; no changes made")
        source=source.replace(old,new,1)
    ast.parse(source,filename=str(TARGET))
    return source


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    source=TARGET.read_text(encoding="utf-8")
    updated=transform(source)
    if source==updated:
        print("V9 packed checkpoint loader already installed")
        return
    if args.check:
        print("V9 loader anchors matched; no source changes made")
        return
    backup=TARGET.with_name(TARGET.name+".before_checkpoint_v9")
    if backup.exists():
        raise RuntimeError(f"Backup already exists: {backup}")
    shutil.copy2(TARGET,backup)
    tmp=None
    try:
        with tempfile.NamedTemporaryFile("w",encoding="utf-8",dir=TARGET.parent,
                                         suffix=".tmp",delete=False) as f:
            tmp=Path(f.name);f.write(updated)
        shutil.copymode(TARGET,tmp)
        os.replace(tmp,TARGET)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()
    print(f"V9 packed checkpoint loader installed; backup: {backup}")


if __name__=="__main__":
    main()
