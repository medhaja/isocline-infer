"""Smoke-test V2 launcher profiles sequentially against the real local HTTP API."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from run_isocline_infer_v2 import PROFILES

ROOT=Path(__file__).resolve().parents[1]

def request(port,path,body=None,timeout=5):
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    data=json.dumps(body).encode() if body is not None else None
    req=urllib.request.Request(f"http://127.0.0.1:{port}{path}",data=data,
                               headers={"Content-Type":"application/json"})
    with opener.open(req,timeout=timeout) as response:
        return json.load(response)

def idle_port(port):
    with socket.socket() as sock:
        sock.settimeout(.5)
        return sock.connect_ex(("127.0.0.1",port))!=0

def one(profile,port,folder,timeout):
    if not idle_port(port):raise RuntimeError("Port occupied; existing server left untouched")
    name="qwen2.5-"+PROFILES[profile][0]
    log=folder/(profile+".log")
    with log.open("wb") as out:
        start=time.perf_counter()
        proc=subprocess.Popen([sys.executable,"-u",str(ROOT/"run_isocline_infer_v2.py"),
                               "--profile",profile,"--port",str(port)],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
        try:
            while True:
                if proc.poll() is not None:raise RuntimeError(f"Server exited: {log}")
                if time.perf_counter()-start>timeout:raise TimeoutError(f"Startup timeout: {log}")
                try:
                    health=request(port,"/health")
                    if health=={"status":"ok","model":name}:break
                except (OSError,urllib.error.URLError):pass
                time.sleep(.5)
            startup=time.perf_counter()-start
            initial=request(port,"/metrics")
            if not initial["ready"] or initial.get("accepted",0)!=0:
                raise RuntimeError("Expected fresh ready worker")
            output=request(port,"/v1/chat/completions",dict(model=name,messages=[
                {"role":"user","content":"Explain GPU memory management in one sentence."}],
                temperature=0,max_tokens=16,stream=False),timeout=180)
            choice=output["choices"][0];usage=output["usage"];n=usage["completion_tokens"]
            if not 0<n<=16 or choice["finish_reason"] not in ("stop","length") or not choice["message"]["content"].strip():
                raise RuntimeError("Invalid smoke response")
            metrics=request(port,"/metrics")
            if (not metrics["ready"] or metrics["completed"]!=1 or
                metrics["generated_tokens"]!=n or metrics["outstanding_requests"]!=0):
                raise RuntimeError("Serving counter invariant failed")
            return dict(profile=profile,passed=True,startup_seconds=startup,generated_tokens=n,
                        finish_reason=choice["finish_reason"],completion=choice["message"]["content"])
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(15)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(10)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profiles",nargs="+",choices=PROFILES,
                   default=["small-fp16","small-mixed-kv","medium-int4","large-int4"])
    p.add_argument("--port",type=int,default=8010)
    p.add_argument("--startup-timeout",type=float,default=300)
    p.add_argument("--output-dir",default="v2_m10_smoke")
    a=p.parse_args()
    if not 1<=a.port<=65535 or a.startup_timeout<=0:p.error("Invalid port/timeout")
    folder=Path(a.output_dir).resolve()
    folder.mkdir(parents=True,exist_ok=False)
    report=[]
    for profile in a.profiles:
        try:r=one(profile,a.port,folder,a.startup_timeout)
        except Exception as exc:
            r=dict(profile=profile,passed=False,error=str(exc))
        report.append(r)
        print(json.dumps(r),flush=True)
        (folder/"summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        if not r["passed"]:raise SystemExit(1)
        time.sleep(2)

if __name__=="__main__":
    main()
