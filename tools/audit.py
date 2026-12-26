"""Audit one captured BG3 frame for known shader suppression and RR evaluation."""
from pathlib import Path
import argparse
import collections
import re


# Known colour shaders whose ray geometry requires independent coverage.
# Also check newly observed masked materials even before naming a variant.
COVERAGE = frozenset({
    "bb12afa973da0863", "d6ce699409f08b93", "3401af28f1664322", "df48afcce01db487",
    "70970bd37fe57de3", "2b802cc9790e77a0", "7778b9d0631350c9",
    "7073be65810658ae", "faf611cdf6923fbe", "1b85fe1044e5da67",
    "bc644c22b29ba7ee", "aae364e8f41422e6",
    "6331c2af4e5a4236", "edbd362d1ae864a7", "f87bc9b556650793", "02948560b3d6f776",
})


# Known opaque materials whose authored colour must survive an off-camera
# bounce. Their static tiles occupy the 22..1280 range in the runtime atlas.
ALBEDO = frozenset({
    ("9382fd324ef459c8", "5a560242e2b39426"),
    ("4cc5556fb7b129ea", "89af35e5269a0b91"),
})


def audit(folder):
    source=(Path(__file__).resolve().parents[1]/"src/profile.inc").read_text()
    known=dict(re.findall(r"^PROGRAM\(0x([\da-f]+)ull, (\w+)\)",source,re.M))
    ops=collections.Counter()
    shaders=collections.Counter()
    submitted=collections.Counter()
    frames=set()
    missing_colours=collections.Counter()
    lines=(folder/"trace.txt").read_text().splitlines()
    # The same position-only colour shader can follow two depth materials.
    # Require the matching draw in the depth stream for a camera-only fade.
    fade_depth=re.compile(r" (DrawIndexed \d+ \d+ -?\d+) vs=059ed414fd3b35c7 fs=e76935edb1ee5412 (vb=\S+ ib=\S+)")
    fade_colour=re.compile(r" (DrawIndexed \d+ \d+ -?\d+) vs=48c0323ce1a0241a fs=7778b9d0631350c9 (vb=\S+ ib=\S+)")
    fades={match.groups() for row in lines if "fs=e76935edb1ee5412 " in row and (match:=fade_depth.search(row))}
    for line in lines:
        if line.startswith("submit ") and " stock=" in line:
            frame=re.search(r" frame (\d+) ", line)
            if frame:
                frames.add(int(frame[1]))
            for field in line.split():
                name,sep,value=field.partition("=")
                if sep:
                    submitted[name]+=int(value)
        if line and line[0].isdigit():
            fields=line.split()
            ops[fields[1]]+=1
            if fields[1]=="pt-di-resolve":
                if not re.search(r" mode=6\b", line):
                    ops["needs-gi"]+=1
                if not re.search(r" mode=(6|9|10|14)\b", line):
                    ops["needs-refine"]+=1
            # Program::GodRays (9) also included the full-size handoff in old traces.
            if fields[1]=="pass" and re.search(r" suppressed=9\b", line):
                ops["shaft-suppression"]+=1
            if fields[1]=="pass" and " suppressed=" in line and not int(fields[2]) and ":l1:" in line:
                ops["unused-clears"]+=1
            if fields[1]=="pass" and len(fields)>=5 and int(fields[2]) and line.count(":f")==1 and re.search(r":f12[46]:",line):
                w,h=map(int,fields[3].split("x"))
                if w==h and w>=512:
                    ops["square-depth-draws"]+=int(fields[2])
        if " sky=bg3pt" in line:
            ops["pt-sky"]+=1
        if " forward=" in line:
            ops["pt-forward" if "forward=restir" in line else "forward-stock"]+=1
        group=re.search(r" [fc]s=([\da-f]+)",line)
        if " geom=" in line and (" mask=1 " in line or (group and group[1] in COVERAGE)):
            ops["coverage-draws"]+=1
            if " geom=empty " in line or " empty_mask=1 " in line:
                ops["empty-surfaces"]+=1
            elif " camera_fade=1" in line and (draw:=fade_colour.search(line)) and draw.groups() in fades:
                ops["camera-occluders"]+=1
            elif not re.search(r" mask=1 uv=1 tile=[1-9]\d*\b",line):
                ops["missing-opacity"]+=1
        if " geom=" in line and " geom=empty " not in line and " empty_mask=1 " not in line:
            pair=re.search(r" vs=([\da-f]+) fs=([\da-f]+) ", line)
            if pair and pair.groups() in ALBEDO:
                ops["albedo-draws"]+=1
                colour=re.search(r" uv=1 tile=(\d+)\b", line)
                if not colour or not 22 <= int(colour[1]) <= 1280:
                    missing_colours[pair[2]]+=1
        if group and group.group(1) in known:
            program=known[group.group(1)]
            if program=="GodRaysCombine" and " scene=copy" in line:
                ops["pt-scene-copy"]+=1
            else:
                shaders[program]+=1
    print("BG3PT passes",dict(sorted((s,n) for s,n in ops.items() if s.startswith(("pt-","NGX","elide")))))
    print("Game programs still running",dict(sorted((s,n) for s,n in shaders.items() if s!="Sky")))
    if shaders["Sky"]>ops["pt-sky"]:
        print("Original sky draws",shaders["Sky"]-ops["pt-sky"])
    problems=[]
    if ops["shaft-suppression"] and not ops["pt-scene-copy"]:
        problems.append("missing HDR scene copy after shaft suppression")
    if len(frames)>1:
        problems.append("submissions from different frames")
    if ops["albedo-draws"]:
        print("Authored secondary colours", ops["albedo-draws"]-sum(missing_colours.values()),
              "of", ops["albedo-draws"], "recognized draws")
    for fs,count in sorted(missing_colours.items()):
        problems.append(f"{count} draws missing secondary colour for fs={fs}")
    if ops["pt-gi"]!=ops["needs-gi"]:
        problems.append(f"expected {ops['needs-gi']} pt-gi, saw {ops['pt-gi']}")
    for name in ("NGX-RR","pt-di-resolve","pt-motion","pt-emitters","pt-unpack"):
        if ops[name]!=1:
            problems.append(f"expected one {name}, saw {ops[name]}")
    if submitted:
        for key,expected in {"stock":0, "missed":0, "missing_masks":0,
                             "rr":1, "sr":0, "replaced":1, "skipped":14}.items():
            if submitted.get(key)!=expected:
                problems.append(f"expected submitted {key}={expected}, saw {submitted.get(key)}")
        if ops["pt-tlas"]!=1:
            problems.append(f"expected one scene instance build, saw {ops['pt-tlas']}")
    if ops["pt-build"]+ops["pt-refit"] != 1:
        problems.append("expected one camera geometry build or refit")
    if ops["pt-refine"]!=ops["needs-refine"]:
        problems.append(f"expected {ops['needs-refine']} pt-refine, saw {ops['pt-refine']}")
    if ops["NGX-SR"] or ops["square-depth-draws"]:
        problems.append("SR or square depth passes executed")
    if ops["unused-clears"]:
        problems.append(f"{ops['unused-clears']} stock passes still cleared their attachments")
    if ops["missing-opacity"]:
        problems.append(f"{ops['missing-opacity']} masked draws missing opacity")
    for name in ("Cluster","ClusterAssignment","Classify","ClusterClear","ShadowResolve","ShadowDownsample","AO","SSR","GodRays","GodRaysCombine","FogLight","CloudLight","Atmosphere","AuxiliaryLighting"):
        if shaders[name]:
            problems.append(f"{name} ran {shaders[name]} times")
    if shaders["Sky"] != ops["pt-sky"]:
        problems.append("skydome used the original atmospheric lighting")
    if shaders["CloudDepth"] and ops["pt-clouds"] != shaders["CloudDepth"]:
        problems.append("missing cloud lighting replacement")
    if ops["pt-atmosphere"] != ops["pt-clouds"]:
        problems.append("missing atmosphere or duplicate sky evaluation")
    if ops["pt-aerial"] != ops["pt-atmosphere"]:
        problems.append("missing camera air integration or unexpected second pass")
    if ops["forward-stock"]:
        problems.append(f"{ops['forward-stock']} lit forward draws ran the original light loops")
    if shaders["FogSetup"] and not ops["pt-volume"]:
        problems.append("missing volumetric replacement")
    return problems


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",nargs="?",type=Path,default=Path(".local/test/run"))
    errors=audit(parser.parse_args().folder)
    if errors:
        raise SystemExit("\n".join(errors))
    print("Known shader and identified forward material checks passed.")
