"""Guarded opt-in hook: no existing behavior changes unless the overlay is set."""
import argparse
import ast
import os
from pathlib import Path
import shutil
import tempfile

TARGET=Path("isocline_infer/models/int4_native_model.py")
OLD="    return ModelInt4Dispatch(profile, device)\n"
NEW='''    # ISOCLINE_INFER_INT4_TILED_M2
    overlay_path = os.environ.get("ISOCLINE_INFER_INT4_TILED_PROFILE")
    if overlay_path:
        from isocline_infer.models.int4_tiled_dispatch import TiledModelInt4Dispatch
        return TiledModelInt4Dispatch(profile, device, overlay_path=overlay_path,
                                      base_profile_path=profile_path)
    return ModelInt4Dispatch(profile, device)
'''

def transform(source):
    if "# ISOCLINE_INFER_INT4_TILED_M2" in source:
        if NEW in source:return source
        raise RuntimeError("M2 marker differs; refusing source edit")
    if "class ModelInt4Dispatch:" not in source or source.count(OLD)!=1:
        raise RuntimeError("Expected exactly one V5 native dispatch startup hook")
    updated=source.replace(OLD,NEW,1)
    ast.parse(updated,filename=str(TARGET))
    return updated

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    original=TARGET.read_text(encoding="utf-8")
    updated=transform(original)
    if updated==original:
        print("M2 hook already installed");return
    if a.check:
        print("M2 hook anchor matched; no edits");return
    backup=TARGET.with_name(TARGET.name+".before_int4_tiled_m2")
    if backup.exists():raise RuntimeError(f"Backup already exists: {backup}")
    shutil.copy2(TARGET,backup)
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=TARGET.parent,delete=False) as f:
            tmp=Path(f.name);f.write(updated)
        shutil.copymode(TARGET,tmp)
        os.replace(tmp,TARGET)
    finally:
        if tmp is not None and tmp.exists():tmp.unlink()
    print(f"M2 opt-in hook installed; V1 default unchanged. Backup: {backup}")

if __name__=="__main__":main()
