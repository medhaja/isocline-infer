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

class ServerExited(RuntimeError):
    def __init__(self, code, stage, log):
        self.code = code
        self.stage = stage
        self.log = str(log)
        self.hex_code = f"0x{code & 0xFFFFFFFF:08X}"
        super().__init__(f"Server exited during {stage}: {code} ({self.hex_code}); {log}")


def one(profile,port,folder,timeout,*,trace=False):
    if not idle_port(port):raise RuntimeError("Port occupied; existing server left untouched")
    name="qwen2.5-"+PROFILES[profile][0]
    log=folder/(profile+".log")
    with log.open("wb") as out:
        start=time.perf_counter()
        cmd=[sys.executable,"-X","faulthandler","-u",str(ROOT/"run_isocline_infer_v2.py"),
             "--profile",profile,"--port",str(port)]
        if trace:cmd.append("--startup-trace")
        proc=subprocess.Popen(cmd,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
        stage="startup"
        try:
            while True:
                rc=proc.poll()
                if rc is not None:raise ServerExited(rc,stage,log)
                if time.perf_counter()-start>timeout:raise TimeoutError(f"Startup timeout: {log}")
                try:
                    health=request(port,"/health")
                    if health=={"status":"ok","model":name}:break
                except (OSError,urllib.error.URLError):pass
                time.sleep(.5)
            startup=time.perf_counter()-start
            stage="request"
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
        except ServerExited:
            raise
        except Exception as exc:
            rc=proc.poll()
            if rc is not None:
                raise ServerExited(rc,stage,log) from exc
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(15)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(10)

def last_startup_event(log):
    """Find the final complete breadcrumb, even if a native crash truncates a line."""
    last=None
    if log.is_file():
        with log.open(encoding="utf-8",errors="replace") as stream:
            for line in stream:
                if line.startswith("ISOCLINE_STARTUP "):
                    try:
                        event=json.loads(line.split(" ",1)[1])
                    except ValueError:
                        continue
                    if isinstance(event,dict) and isinstance(event.get("stage"),str):
                        last=event
    return last


def run_trials(profiles,port,folder,timeout,*,repeats=1,trace=False,keep_going=False,pause=2):
    """Run distinct server processes, recording every attempted trial independently."""
    if repeats<1 or pause<0:
        raise ValueError("Invalid trial settings")
    report=[]
    total=len(profiles)*repeats
    for trial in range(1,repeats+1):
        trial_dir=folder if repeats==1 else folder/f"trial_{trial:02d}"
        if repeats>1:trial_dir.mkdir(exist_ok=False)
        for profile in profiles:
            try:
                r=one(profile,port,trial_dir,timeout,trace=trace)
            except ServerExited as exc:
                r=dict(profile=profile,passed=False,error=str(exc),stage=exc.stage,
                       exit_code=exc.code,exit_code_hex=exc.hex_code)
            except Exception as exc:
                r=dict(profile=profile,passed=False,error=str(exc))
            r["trial"]=trial
            log=trial_dir/(profile+".log")
            r["log"]=log.relative_to(folder).as_posix()
            if not r["passed"]:
                event=last_startup_event(log)
                if event is not None:r["last_startup_event"]=event
            report.append(r)
            print(json.dumps(r),flush=True)
            (folder/"summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
            if not r["passed"] and not keep_going:
                return report
            if len(report)<total:
                time.sleep(pause)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profiles",nargs="+",choices=PROFILES,
                   default=["small-fp16","small-mixed-kv","medium-int4","large-int4"])
    p.add_argument("--port",type=int,default=8010)
    p.add_argument("--startup-timeout",type=float,default=300)
    p.add_argument("--output-dir",default="v2_m10_smoke")
    p.add_argument("--repeats",type=int,default=1,help="Independent fresh-process trials per profile")
    p.add_argument("--keep-going",action="store_true",help="Run remaining trials after failures")
    p.add_argument("--startup-trace",action="store_true",help="Emit opt-in per-stage startup breadcrumbs")
    p.add_argument("--interval",type=float,default=2,help="Delay in seconds between trials")
    a=p.parse_args()
    if not 1<=a.port<=65535 or a.startup_timeout<=0 or a.repeats<1 or a.interval<0:p.error("Invalid port/timeout/repeats/interval")
    if len(set(a.profiles))!=len(a.profiles):p.error("Duplicate profiles; use --repeats")
    folder=Path(a.output_dir).resolve()
    folder.mkdir(parents=True,exist_ok=False)
    report=run_trials(a.profiles,a.port,folder,a.startup_timeout,repeats=a.repeats,
                      trace=a.startup_trace,keep_going=a.keep_going,pause=a.interval)
    if len(report)!=len(a.profiles)*a.repeats or not all(r["passed"] for r in report):
        raise SystemExit(1)

if __name__=="__main__":
    main()
