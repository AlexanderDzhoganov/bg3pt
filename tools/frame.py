"""Print a BG3PT Vulkan metadata capture in submission order."""
import argparse
import collections
import csv
import re
from pathlib import Path


def summarize(root):
    times={}
    if (root/"timestamps.tsv").exists():
        with (root/"timestamps.tsv").open() as f:
            times={int(r["id"]): float(r["us"]) for r in csv.DictReader(f, delimiter="\t")}
    events=[]
    for line in (root/"trace.txt").read_text().splitlines():
        if line.startswith("  "):
            if events:
                events[-1]["draws"].append(line)
            continue
        if not line[0].isdigit():
            continue
        idx, name, count, detail=line.split(" ",3)
        if name=="barrier":
            continue
        events.append(dict(id=int(idx), name=name, count=int(count), desc=detail, draws=[]))
    for n,e in enumerate(events):
        name=e['name']
        desc=e['desc']
        samples=collections.Counter()
        if e['draws']:
            for draw in e['draws']:
                samples[draw.split("fs=")[1].split()[0][:8]]+=1
        if name in {"indirect","dispatch"}:
            desc=desc.split(" cs=")[0][:24]+" "+desc.split(" cs=")[-1][:12]
        elif name=="pass":
            targets=re.findall(r':i(\d+):[0-9x]+:f(\d+):',desc)
            desc=desc.split(" ")[0]+" "+",".join(f"i{a}/f{b}" for a,b in targets)
        time=times.get(e["id"],0.)
        print(f"{n:3} {e['id']:5} {time:7.1f}us {name:12} {desc[:108]}",
              " ".join(f"{h}×{k}" for h,k in samples.most_common(4)))
    print(f"{len(events)} operations, {sum(e['count'] for e in events)} draws")
    print("Individual timestamp spans can overlap with adjacent work.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",nargs="?",type=Path,default=Path(".local/test/run"))
    summarize(parser.parse_args().folder)
