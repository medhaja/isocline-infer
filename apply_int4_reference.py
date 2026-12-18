"""Apply tightly scoped, idempotent loader patch; no existing code overwritten blindly."""
import argparse
import ast
import os
from pathlib import Path
import shutil
import tempfile

TARGET=Path("isocline_infer/models/weight_loader.py")
TEST=Path("tests/test_int8_weight_loader.py")
MARKER="# ISOCLINE_INFER_INT4_REFERENCE_V1"
EDITS=[
    ('if weight_quantization not in ("fp16", "int8"):',
     'if weight_quantization not in ("fp16", "int8", "int4"):'),
    ('"expected fp16 or int8"',
     '"expected fp16, int8 or int4"'),
    ('    return model\n',
     '''    # ISOCLINE_INFER_INT4_REFERENCE_V1
    if weight_quantization == "int4":
        from isocline_infer.models.int4_quantization import quantize_model_int4

        group_size = int(os.environ.get("ISOCLINE_INFER_INT4_GROUP_SIZE", "128"))
        report = quantize_model_int4(model, group_size)
        mib = 1024 ** 2
        print(
            f"[Isocline Infer] Weight quantization: INT4 reference (group_size={group_size}, FP32 scales)",
            flush=True
        )
        print(
            f"[Isocline Infer] Quantized linear layers: {report.layers}; "
            f"weight elements: {report.weight_elements:,}; "
            f"persistent weight storage: {report.original_bytes / mib:.2f} -> "
            f"{report.quantized_bytes / mib:.2f} MiB "
            f"(saved {report.saved_bytes / mib:.2f} MiB)",
            flush=True
        )

    return model
''')
]


def transform(source):
    if MARKER in source:
        if all(new in source for _,new in EDITS):
            return source
        raise RuntimeError("INT4 patch marker found but source differs; no changes made")
    if "from isocline_infer.models.quantization import quantize_model_int8" not in source:
        raise RuntimeError("Reference INT8 loader anchor missing; no changes made")
    for old,new in EDITS:
        if source.count(old)!=1:
            raise RuntimeError(f"Expected one source anchor {old!r}; no changes made")
        source=source.replace(old,new,1)
    ast.parse(source,filename=str(TARGET))
    return source


def transform_test(source):
    # INT4 was deliberately unsupported in the original reference test.
    # Preserve the rejection assertion; change only the invalid-mode sentinel.
    old='monkeypatch.setenv("ISOCLINE_INFER_WEIGHT_QUANTIZATION", "int4")'
    new='monkeypatch.setenv("ISOCLINE_INFER_WEIGHT_QUANTIZATION", "int3")'
    if source.count(old)==1 and source.count(new)==0:
        updated=source.replace(old,new,1)
        ast.parse(updated,filename=str(TEST))
        return updated
    if source.count(old)==0 and source.count(new)==1:
        return source
    raise RuntimeError("Legacy invalid-mode test anchor differs; no changes made")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    # Check both existing files before writing either one.
    sources={TARGET:TARGET.read_text(encoding="utf-8"),TEST:TEST.read_text(encoding="utf-8")}
    updates={TARGET:transform(sources[TARGET]),TEST:transform_test(sources[TEST])}
    changed=[path for path in updates if updates[path]!=sources[path]]
    if not changed:
        print("INT4 reference patch already installed")
        return
    if a.check:
        print("All INT4 patch anchors matched. No source changes made.")
        return
    backups={path:path.with_name(path.name+".before_int4") for path in changed}
    for backup in backups.values():
        if backup.exists():
            raise RuntimeError(f"Backup already exists: {backup}; no changes made")
    temps={}
    replaced=[]
    try:
        for path in changed:
            shutil.copy2(path,backups[path])
            with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,
                                             prefix=path.stem+"_",suffix=".tmp",delete=False) as f:
                temps[path]=Path(f.name)
                f.write(updates[path])
            shutil.copymode(path,temps[path])
        for path in changed:
            os.replace(temps[path],path)
            replaced.append(path)
    except Exception:
        for path in replaced:
            shutil.copy2(backups[path],path)
        raise
    finally:
        for temp in temps.values():
            if temp.exists(): temp.unlink()
    for path in changed:
        print(f"Updated {path}; backup: {backups[path]}")


if __name__=="__main__":
    main()
