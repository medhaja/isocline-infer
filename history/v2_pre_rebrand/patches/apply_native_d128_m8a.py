"""Guarded installer generated against the user's V2-M8A source snapshot."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

def digest(source):
    return hashlib.sha256(source.encode("utf-8")).hexdigest()

def install(root, *, check=False):
    root=Path(root)
    specs=json.loads((Path(__file__).resolve().parent/"native_d128_m8a_edits.json").read_text(encoding="utf-8"))
    pending=[]
    for e in specs:
        path=root/e["path"]
        text=path.read_text(encoding="utf-8")
        if digest(text)==e["after_sha256"]:continue
        if digest(text)!=e["before_sha256"] or text.count(e["old"])!=1:
            raise RuntimeError(f"Unexpected source version: {path}. No edits applied.")
        updated=text.replace(e["old"],e["new"],1)
        if digest(updated)!=e["after_sha256"]:raise RuntimeError("Edit integrity mismatch")
        compile(updated,str(path),"exec")
        backup=path.with_name(path.name+".before_native_d128_m8a")
        if backup.exists():raise RuntimeError(f"Backup exists: {backup}. No edits applied.")
        pending.append((path,backup,updated))
    if check:
        print(f"M8A source verified; {len(pending)} edits pending")
        return
    backups=[];changed=[]
    try:
        for path,backup,_ in pending:
            shutil.copy2(path,backup);backups.append(backup)
        for path,backup,content in pending:
            tmp=None
            try:
                with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,delete=False) as f:
                    tmp=Path(f.name);f.write(content)
                shutil.copymode(path,tmp)
                os.replace(tmp,path)
                changed.append((path,backup))
            finally:
                if tmp is not None and tmp.exists():tmp.unlink()
    except BaseException:
        for path,backup in reversed(changed):shutil.copy2(backup,path)
        for backup in backups:backup.unlink()
        raise
    print(f"M8A installed; {len(pending)} edits applied. Existing precision and native dispatch defaults preserved.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    install(Path.cwd(),check=a.check)
if __name__=="__main__":main()
