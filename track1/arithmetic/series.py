"""Run matched simulation batches. Preserve failed attempts and restart a lost renderer."""
import argparse
import json
from pathlib import Path
from hashlib import sha256
import subprocess
import sys
import time


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def resume(root, config):
    """Recover only the contiguous prefix of an interrupted series."""
    previous = read(root/"settings.json")
    previous.setdefault("ordering","cost")
    if previous!=config:
        raise ValueError("Settings differ from interrupted run")
    rows = []
    ids = []
    for path in sorted(root.glob("batch-*")):
        ids.append(int(path.name.split("-")[-1]))
        if not (path/"metrics.json").exists():
            continue
        shard = read(path/"metrics.json")
        expected = None if config.get("schedule") else config["words"]
        if shard["words"]!=expected or shard["probes"]!=config["probes"]:
            raise ValueError("Inconsistent shard settings")
        for row in shard["episodes"]:
            if (row["seed"]!=config["first"]+len(rows) or row["method"]!=config["method"]
                    or row["layout"]!=config["layout"] or row["output"]!="digital"):
                raise ValueError("Unexpected trial while resuming")
            rows.append(row)
    ids.extend(int(f.stem.split("-")[-1]) for f in root.glob("log-*.txt"))
    if len(rows)>=config["count"]:
        raise ValueError("No trials remaining")
    return rows,max(ids,default=-1)+1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--layout", default="loose")
    parser.add_argument("--probes", type=int, default=16)
    parser.add_argument("--words", nargs="+", default=["HUNT","HINT","TENT"])
    parser.add_argument("--schedule",type=Path)
    parser.add_argument("--quiet", action="store_true", help="Hide scores during blind evaluation")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--ordering", choices=("cost","risk","gain"), default="cost")
    parser.add_argument("--resume", action="store_true",help="Continue a stopped batch with identical settings")
    args = parser.parse_args()
    if min(args.count,args.probes)<1 or args.first<0:
        parser.error("Invalid range or budget")
    root = args.out
    config = dict(vars(args),out=str(root),output="digital")
    config.pop("resume")
    config.pop("schedule")
    if args.schedule:
        config.update(schedule=str(args.schedule),words=None,
                      digest=sha256(args.schedule.read_bytes()).hexdigest())
    if args.resume:
        episodes,start = resume(root,config)
    else:
        root.mkdir(parents=True,exist_ok=False)
        (root/"settings.json").write_text(json.dumps(config,indent=2))
        episodes,start = [],0
    first = args.first+len(episodes)
    stop = args.first+args.count
    started = time.monotonic()
    retries = 0
    retry_at = {}
    for shard in range(start,start+args.count+10):
        if first==stop:
            break
        batch = root/f"batch-{shard:03}"
        seeds = list(range(first,min(stop,first+10)))
        command = [sys.executable,"-B","-m","track1.arithmetic.session",
                   "--method",args.method,"--layout",args.layout,"--output","digital",
                   "--probes",str(args.probes),"--ordering",args.ordering,
                   "--seeds",*map(str,seeds),"--out",str(batch)]
        if args.schedule:
            if sha256(args.schedule.read_bytes()).hexdigest()!=config["digest"]:
                raise RuntimeError("Schedule changed during evaluation")
            command.extend(["--schedule",str(args.schedule)])
        else:
            command.extend(["--words",*args.words])
        if args.audit:
            command.append("--audit")
        log = root/f"log-{shard:03}.txt"
        with log.open("x",encoding="utf-8") as f:
            result = subprocess.run(command,stdout=f,stderr=subprocess.STDOUT)
        path = batch/"metrics.json"
        if path.exists():
            report = read(path)
            rows = report["episodes"]
            if [r["seed"] for r in rows]!=seeds[:len(rows)]:
                raise RuntimeError("Unexpected episode sequence")
            episodes.extend(rows)
            first += len(rows)
            report["episodes"] = episodes
            (root/"metrics.json").write_text(json.dumps(report,indent=1),encoding="utf-8")
            progress = f"{len(episodes)}/{args.count} at {time.monotonic()-started:.0f}s"
            if not args.quiet:
                progress += f" first={sum(r['correct']>0 for r in episodes)} full={sum(r['success'] for r in episodes)}"
            print(progress,flush=True)
        if result.returncode:
            retries += 1
            retry_at[first] = retry_at.get(first,0)+1
            if (retries>10 or retry_at[first]>3 or
                    "ErrorDeviceLost" not in log.read_text(errors="replace")):
                raise RuntimeError(f"See {log}")
            print(f"Renderer lost. Resuming at seed {first}",flush=True)
            time.sleep(8)
    if first!=stop:
        raise RuntimeError("Incomplete batch")


if __name__=="__main__":
    main()
