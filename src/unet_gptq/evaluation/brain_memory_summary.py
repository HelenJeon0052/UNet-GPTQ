"""Validate committed E1-3 triplets and aggregate on CPU. Raw run directories stay intact."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import mean

import numpy as np

from .brain_memory_contract import (METRICS, intervals, paired, representative, require,
                                    schedule, validate_result, validate_triplet)

ROOT = Path(__file__).resolve().parents[3]
MIB = 2**20


def load(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda:f.read(2**20),b""):
            h.update(chunk)
        return h.hexdigest()


def write(path, data):
    with path.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)


def table(path, rows, empty=("id","issue")):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("x",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=fields or empty)
        writer.writeheader()
        writer.writerows(rows)


def distribution(values):
    valid = [x for x in values if x is not None]
    result = dict(total=len(values), valid=len(valid))
    if not valid:
        return dict(result,**dict.fromkeys(("mean","median","q1","q3","iqr","minimum","maximum")))
    lo,mid,hi = np.quantile(valid,[.25,.5,.75],method="linear")
    return dict(result,mean=mean(valid),median=mid,q1=lo,q3=hi,iqr=hi-lo,
                minimum=min(valid),maximum=max(valid))


def audit(out, partial=False):
    plan, env, verified, data = [load(out/f) for f in ("plan.json","environment.json","verified.json","inputs.json")]
    ph = sha(out/"plan.json")
    require(ph == (out/"plan.sha256").read_text().strip() and plan["inputs"] == sha(out/"inputs.json")
            and plan["env"] == sha(out/"environment.json") and plan["verified"] == sha(out/"verified.json")
            and plan["order"] == list(map(list,schedule())) and plan["run_id"] == out.parent.name,
            "frozen plan changed")
    for key,c in data["cases"].items():
        y = np.load(out/(key+".npy"),allow_pickle=False,mmap_mode="r")
        require(list(y.shape)==c["shape"] and hashlib.sha256(y).hexdigest()==c["observation"],
                "cached observation changed")
    for name, digest in {**data["files"], **plan["code"]}.items():
        require(sha(ROOT/name)==digest,"source changed since plan")
    require(len(verified["checks"]) == 55 and all(x["relative_l2"] < .02 for x in verified["checks"]),
            "layer check failed")
    records = sorted([load(f) for f in out.glob("b*/process.json")],key=lambda x:x["start"])
    intervals(records)
    proc = {r["id"]:r for r in records}
    results, missing, selected, stable, storages = [], [], [], {}, {}
    for block,key,order in schedule():
        path = out/f"b{block}-{key}.json"
        if not path.exists():
            missing.append(path.stem)
            continue
        ids = load(path)
        require(len(ids)==3 and len(set(ids))==3,"incomplete or duplicate committed triplet")
        group = []
        for i,name in enumerate(ids):
            p = proc[name]
            folder = out/name
            require(p["status"]=="success" and p["returncode"]==0 and p["result_sha256"]==sha(folder/"result.json"),
                    "invalid process or receipt")
            job = dict(id=name,run_id=plan["run_id"],case=key,weight_kind="model",arm=order[i],block=block,
                       position=i,attempt=p["attempt"],inputs=plan["inputs"],plan=ph)
            require(load(folder/"job.json")==job and 1<=p["attempt"]<=plan["attempts"]
                    and all(p[k]==v for k,v in job.items()),"job mismatch")
            r = load(folder/"result.json")
            validate_result(r, job, data, env["cuda"]["device_uuid"])
            require(r["process_id"] == p["pid"] and r["name"]==plan["arms"][r["arm"]],"worker mismatch")
            sample = load(folder/"monitor.json")
            require(len(sample)>=2 and not sample[0]["pids"] and not sample[-1]["pids"] and
                    all(set(x["pids"])<={p["pid"]} and all(x[k]==env["initial"][k] for k in
                        ("uuid","driver","ac","power_limit","name")) for x in sample),"GPU telemetry changed")
            p.update(samples=len(sample), pid_observed=any(p["pid"] in x["pids"] for x in sample),
                     max_temp=max((int(x["temp"]) for x in sample if x["temp"].isdigit()),default=None),
                     max_util=max((int(x["util"]) for x in sample if x["util"].isdigit()),default=None),
                     wall_s=p["end"]-p["start"])
            image = np.load(folder/"image.npy",allow_pickle=False)
            require(list(image.shape)==data["cases"][key]["shape"][-2:] and np.isfinite(image).all()
                    and hashlib.sha256(np.ascontiguousarray(image)).hexdigest()==r["proofs"][0]["image"],
                    "T4 image mismatch")
            arm = r["arm"]
            saved = (r["proofs"][0],r["quality"])
            require(stable.setdefault((key,arm),saved)==saved,"output changed across blocks")
            require(storages.setdefault(arm,r["storage"])==r["storage"],"storage drift")
            require(all(s["device"].startswith("cuda") and s["logical"]==s["unique"] for s in r["storage"]),
                    "invalid GPU storage")
            target = {s["role"] for s in r["storage"]} - {"bias","normalization","frequencies"}
            require(target == ({"tiles","scale_zero"} if arm=="C" else {"weight"})
                    and representative(r)["target"]==(4038624 if arm=="C" else 14265216), "mixed weights")
            group.append(r)
            selected.append(name)
        validate_triplet(group)
        results.append({r["arm"]:r for r in group})
    require(partial or not missing, "partial run, missing "+str(len(missing))+" triplets")
    require([r["id"] for r in records if r["id"] in selected] == selected, "wrong process order")
    for p in records:
        p["selected"] = p["id"] in selected
    return results, records, missing


def get_pairs(out,groups):
    raw, contrasts, quality = [], [], []
    seen = set()
    for group in groups:
        a = group["A"]
        if a["role"] == "setup":
            continue
        case = a["case"]
        shape = "×".join(map(str,a["provenance"]["shape"]))
        base = dict(case=case,shape=shape,block=a["block"],attempt=a["attempt"])
        point = {arm:representative(r) for arm,r in group.items()}
        for arm,values in point.items():
            t4 = [s for s in group[arm]["stages"] if s["phase"]=="T4"]
            # Preserve additivity within each process, including possible peaks at different repeats.
            for k in ("allocated","reserved"):
                highest = max(t4,key=lambda s:s["peak_"+k])
                values["t4_before_"+k] = highest["before_"+k]
                values["t4_increment_at_peak_"+k] = highest["extra_"+k]
            raw.append(dict(**base,series=arm,**values))
        for left,right in ("CB","BA","CA"):
            comparison = left+"-"+right
            x,y = point[right],point[left]
            for metric in x:
                d,ratio,saving = paired(x[metric],y[metric])
                contrasts.append(dict(**base,series=comparison,metric=metric,baseline=x[metric],
                                      candidate=y[metric],delta=d,ratio=ratio,
                                      saving_pct=None if metric in METRICS else saving))
        if case not in seen:
            seen.add(case)
            imgs = {arm:np.load(out/r["id"]/"image.npy",allow_pickle=False).astype(np.complex128)
                    for arm,r in group.items()}
            norm = np.linalg.norm(imgs["B"])
            rel = float(np.linalg.norm(imgs["C"]-imgs["B"])/norm) if norm else None
            for arm,r in group.items():
                quality.append(dict(case=case,shape=shape,arm=arm,**r["quality"], **r["proofs"][0],
                                    c_vs_b_relative_l2=rel if arm=="C" else None,
                                    issues=" | ".join(r["issues"])))
    return raw,contrasts,quality


def aggregate(raw, contrasts):
    """Pair inside a block. Take a median of six blocks per case and weight cases equally."""
    blocks = defaultdict(list)
    for r in raw:
        for k,v in r.items():
            if k not in ("case","shape","block","attempt","series"):
                blocks[r["case"],r["shape"],r["series"],k,"value"].append(v)
    for r in contrasts:
        for stat in ("delta","ratio","saving_pct"):
            if stat=="saving_pct" and r["metric"] in METRICS:
                continue
            blocks[r["case"],r["shape"],r["series"],r["metric"],stat].append(r[stat])
    summary, grouped = [], defaultdict(list)
    for (case,shape,series,m,stat),vals in blocks.items():
        stats = distribution(vals)
        summary.append(dict(scope="case",unit=case,shape=shape,series=series,metric=m,stat=stat,**stats))
        for scope,unit in (("shape",shape),("overall","all")):
            grouped[scope,unit,series,m,stat].append(stats["median"])
    for (scope,unit,series,m,stat),vals in grouped.items():
        summary.append(dict(scope=scope,unit=unit,shape=unit if scope=="shape" else "",
                            series=series,metric=m,stat=stat,**distribution(vals)))
    return summary


def comparison_plot(dest, summary):
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    data = {(r["unit"],r["series"],r["metric"]):r for r in summary
            if r["scope"]=="case" and r["stat"]=="value"}
    fig = Figure(figsize=(12,6),dpi=160)
    left,right = fig.subplots(1,2)
    fig.subplots_adjust(left=.155,right=.98,bottom=.15,top=.75,wspace=.11)
    dark = "#172f4a"
    colors = {"A":"#617893","B":"#00796b","C":"#c74e1a"}
    cases = ["s1","s2","s3","s4"]
    fig.text(.025,.924,"Full reconstruction   /   memory and time",color=dark,fontsize=17,weight="bold")
    fig.legend(handles=[Line2D([],[],color=colors[k],marker="o",lw=2,label=text)
                        for k,text in zip("ABC",("A    Original BF16","B    Dense W4","C    Packed W4"))],
               loc="upper left",bbox_to_anchor=(.015,.90),ncol=3,frameon=False,fontsize=10)
    for ax,metric,div,label in [(left,"t4_peak_allocated",MIB,"Peak allocated (MiB)"),
                                (right,"t4_s",1,"Time per slice (s)")]:
        top = max(data[c,a,metric]["maximum"]/div for c in cases for a in "ABC")
        ax.set(xlim=(0,top*1.22),ylim=(-.5,3.5),yticks=range(4))
        ax.invert_yaxis()
        ax.set_title(label,loc="left",color=dark,weight="bold",pad=12,fontsize=12)
        ax.set_yticklabels([c.upper()+"   "+data[c,"A",metric]["shape"] for c in cases] if ax==left else [])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,colors=dark,labelsize=9,pad=7)
        ax.grid(axis="x",color="#dde5ed",lw=.65)
        ax.set_axisbelow(True)
        for i,c in enumerate(cases):
            if i%2==0:
                ax.axhspan(i-.5,i+.5,color="#f5f8fa",zorder=-2)
            for a,dy in zip("ABC",[-.26,0,.26]):
                r = data[c,a,metric]
                y = i+dy
                x = r["median"]/div
                ax.hlines(y,0,x,color=colors[a],alpha=.26,lw=3)
                ax.hlines(y,r["minimum"]/div,r["maximum"]/div,color=colors[a],lw=2.5)
                ax.plot(x,y,"o",ms=5,color=colors[a])
                ax.text(r["maximum"]/div+.022*top,y,f"{x:.1f}" if div>1 else f"{x:.2f}",
                        va="center",color=colors[a],fontsize=8.5,weight="bold")
    blocks = min(data[c,a,"t4_s"]["valid"] for c in cases for a in "ABC")
    note = "median and range across six independent blocks" if blocks==6 else "partial measurement"
    fig.text(.025,.036,"Four validation slices    /    coil count × height × width    /    "+note,
             fontsize=9,color=dark)
    fig.savefig(dest/"comparison.png")


def report(out, dest, summary, records, groups, quality, missing, sensitivity):
    overall = {(r["series"],r["metric"],r["stat"]):r for r in summary if r["scope"]=="overall"}
    by_case = {(r["unit"],r["series"],r["metric"],r["stat"]):r for r in summary if r["scope"]=="case"}
    env, inputs, verified = [load(out/f) for f in ("environment.json","inputs.json","verified.json")]
    selected = [r for r in records if r["selected"] and r["block"]]
    arms = ["A","B","C","C-B","B-A","C-A"]
    n = len(selected)
    text = []
    def add(*lines):
        for line in lines:
            text.extend([line, ""])
    def grid(header,rows):
        text.extend(["| "+" | ".join(header)+" |","|---|"+"---:|"*(len(header)-1),
                     *["| "+" | ".join(map(str,r))+" |" for r in rows],""])
    def formatted(v,d=2,signed=False):
        if v is None:
            return "NA"
        return f"{v:+.{d}f}" if signed else f"{v:.{d}f}"
    def cell(a,k,field="median",div=MIB,d=2,stat=None):
        x=overall[a,k,stat or ("value" if len(a)==1 else "delta")][field]
        return formatted(x/div if x is not None else None,d,len(a)>1 and stat is None)
    def line(a,k,unit):
        v=overall[a,k,"value" if len(a)==1 else "delta"]
        def fmt(field):
            return formatted(v[field]/unit,3)
        return [a,fmt("mean"),fmt("median"),fmt("q1"),fmt("q3"),fmt("iqr"),fmt("minimum"),fmt("maximum")]

    add("# E1-3 · U-Net 독립 GPU 메모리와 복원 시간",
        f"**{'일부 결과' if missing else '전체 측정 완료'}** · 평가 프로세스 {n}/72개 · 독립 짝 {n//3}/24개 · "
        f"본측정 {n*3}/216회 · 누락된 조합 {len(missing)}개")
    if not selected:
        add("아직 평가용 A·B·C 세 경로를 모두 통과한 조합이 없다.")
        (dest/"report.md").write_text("\n".join(text))
        return
    peak = "t4_peak_allocated"
    add(f"일반 100k FP를 BF16으로 실행한 A와 동일한 GPTQ W4를 쓰는 B·C를 비교했다. "
        "B는 scale을 BF16으로 반올림한 뒤 한 번 복원해 Dense로 상주시켰다. "
        "C는 패딩된 INT4 타일과 scale·offset을 유지하고 BF16 활성값에 packed GEMM을 적용했다.",
        f"**주 비교 C − B**에서 대상 저장량은 {cell('C-B','target')} MiB, 모델 상주 할당량은 "
        f"{cell('C-B','resident_allocated')} MiB, 전체 복원 피크 할당량은 {cell('C-B',peak)} MiB, "
        f"장당 복원 시간은 {cell('C-B','t4_s',div=1,d=3)}초였다. "
        f"시간비 C/B의 중앙값은 {cell('C-B','t4_s',div=1,d=3,stat='ratio')}배였다. "
        "짝 차이는 같은 장, 같은 블록에서 먼저 계산했다. 음수는 해당 값의 감소다.",
        "## 1. 경로별 측정값")
    labels = [("대상 가중치 및 메타데이터","target"),("모델 전체 고유 storage","storage"),
              ("T1−T0 모델 상주 allocated","resident_allocated"),("T1−T0 reserved","resident_reserved"),
              ("T2 공통 입력 storage","inputs"),("T3 단일 호출 peak allocated","t3_peak_allocated"),
              ("T3 peak reserved","t3_peak_reserved"),("T4 직전 allocated","t4_before_allocated"),
              ("T4 직전 reserved","t4_before_reserved"),("T4 전체 복원 peak allocated","t4_peak_allocated"),
              ("T4 peak reserved","t4_peak_reserved"),("T4 증가분 allocated","t4_extra_allocated"),
              ("T4 증가분 reserved","t4_extra_reserved"),("T5−T2 allocated","t5_minus_t2_allocated"),
              ("T5−T2 reserved","t5_minus_t2_reserved")]
    grid(["장별 대표값의 중앙값 · MiB",*arms],
         [[label,*[cell(a,k) for a in arms]] for label,k in labels])
    add(f"B에서 C로 바꿀 때 대상 저장량 절감률은 {cell('C-B','target',div=1,stat='saving_pct')}%, "
        f"T4 피크 할당량 절감률은 {cell('C-B',peak,div=1,stat='saving_pct')}%였다. "
        f"T4 직전 할당량의 짝 차이는 {cell('C-B','t4_before_allocated')} MiB, "
        f"피크가 발생한 반복에서 추가로 할당된 용량의 차이는 {cell('C-B','t4_increment_at_peak_allocated')} MiB였다. "
        "각 차이는 별도로 집계한 중앙값이므로 합계와 전체 차이가 다를 수 있다.",
        "전체 모델 고유 storage에는 bias와 정규화 파라미터, FP32 주파수 버퍼도 포함한다. "
        "PyTorch allocated는 살아 있는 할당량, reserved는 캐시를 포함한 확보량이다. 두 수치를 더하지 않았다. "
        "독립 PID별 NVML 최대 사용량은 표집하지 않아 미산출이다.",
        "기존 파일 크기는 "+", ".join(f"`{k}` {v/MIB:.3f} MiB" for k,v in inputs["sizes"].items()
                                      if k.endswith(".pt"))+"이다. 이 크기는 GPU 상주량과 분리한다.")
    grid(["중앙값 · 초",*arms],[[label,*[cell(a,k,div=1,d=5) for a in arms]] for label,k in
         (("T1 로드 전체","t1_s"),("T1 중 패킹","pack_s"),("T3 U-Net 1회","t3_s"),("T4 복원 1장","t4_s"))])
    add("## 2. 형상별 차이와 장별 변동",
        "각 셀은 해당 장의 블록별 대표값 중앙값이다. 형상은 코일 수 × 높이 × 너비다. 같은 형상도 장별로 구분했다.")
    case_rows = []
    for key,c in inputs["cases"].items():
        if (key,"A",peak,"value") not in by_case:
            continue
        def cv(a,k,div):
            row = by_case[key,a,k,"value" if len(a)==1 else "delta"]
            return formatted(row["median"]/div,2,len(a)>1)
        case_rows.append([key,"×".join(map(str,c["shape"])),by_case[key,"A",peak,"value"]["valid"],
                          *[cv(a,peak,MIB) for a in arms[:4]],*[cv(a,"t4_s",1) for a in arms[:4]]])
    grid(["장","형상","블록","A MiB","B MiB","C MiB","C−B MiB","A s","B s","C s","C−B s"],case_rows)
    if not missing:
        comparison_plot(dest, summary)
        add("![장별 복원 시간과 메모리](comparison.png)",
            "점은 장별 6개 블록의 중앙값이고 가로선은 최소~최대다. 겹치는 값을 구분하기 위해 경로별 행을 나눴다.")
    for title,k,unit in (("T4 절대 피크 allocated · MiB",peak,MIB),("T4 시간 · 초/장","t4_s",1)):
        add("### "+title)
        grid(["경로","평균","중앙값","Q1","Q3","IQR","최소","최대"],[line(a,k,unit) for a in arms])
    add("### 형상별 T4 절대 피크와 시간",
        "같은 형상에 속한 장별 대표값의 중앙값이다. 한 장뿐인 형상은 해당 장을 그대로 표시한다.")
    shapes = {(r["unit"],r["series"],r["metric"]):r for r in summary
              if r["scope"]=="shape" and r["stat"] in ("value","delta")}
    shape_rows = []
    for shape in sorted({q["shape"] for q in quality}):
        shape_rows.append([shape,shapes[shape,"A",peak]["valid"],
                           *[formatted(shapes[shape,a,k]["median"]/unit,2,len(a)>1)
                             for k,unit in ((peak,MIB),("t4_s",1)) for a in arms[:4]]])
    grid(["형상","장 수","A MiB","B MiB","C MiB","C−B MiB","A s","B s","C s","C−B s"],shape_rows)
    add("모든 T4 원시 반복 중 관측한 최대 allocated는 "+", ".join(
        f"{a} {max(s['peak_allocated'] for g in groups if g[a]['block'] for s in g[a]['stages'] if s['phase']=='T4')/MIB:.2f} MiB"
        for a in "ABC")+"였다.",
        "## 3. 동일 T4 결과의 CPU 품질 평가",
        "아래는 장별 동일 가중 평균이다. SSIM은 높을수록, 세 오차 및 잔차는 낮을수록 좋다. "
        "SSIM은 참조 magnitude의 최댓값과 최솟값 차이를 사용하고 7×7 완전 창의 중심만 평균했다.")
    grid(["지표","유효 장 수",*arms],[[m,overall["A",m,"value"]["valid"],*[cell(a,m,"mean",1,8) for a in arms]]
                                      for m in METRICS])
    qrows = []
    for r in quality:
        if r["arm"]!="C":
            continue
        key = r["case"]
        def diff(k):
            return by_case[key,"C-B",k,"delta"]["median"]
        x,y = diff("magnitude_nmse"),diff("dc")
        qrows.append([key,formatted(r["c_vs_b_relative_l2"],7),formatted(x,8,True),formatted(y,8,True),
                      "NA" if x is None or y is None else "반대" if x*y<0 else "동률 포함" if x*y==0 else "같음"])
    grid(["장","C 대 B 직접 상대 L2","Δ magnitude NMSE","Δ DC 잔차","방향"],qrows)
    add("참조는 각 T4의 관측 ACS 감도와 scale로 full-grid 복소 기준 영상을 만든 후 경로 간 지문을 대조했다. "
        "같은 장·경로의 반복에서 Coarse와 최종 출력이 동일했다. 각 반복을 독립 표본으로 세지 않았다. "
        "B와 C의 최종 영상은 해당 경로의 기존 저장 배열과 정확히 일치했다. 임상적 동등성이나 비열등성은 평가하지 않았다.",
        "## 4. 측정 범위와 검증")
    retries = sorted(out.glob("*-failure.json"))
    affected = [p for p in records if not p["selected"] and "GPU contention" in p["issue"]]
    if retries:
        add(f"실패로 기록된 장·블록 시도는 {len(retries)}건이다. 해당 시도에서 시작된 실행을 모두 집계에서 제외했다. "
            f"GPU 프로세스 또는 전원 변화 감지 건수는 {len(affected)}건이다. "
            "별도 PID 관측만으로 해당 프로세스의 실제 GPU 부하를 판단할 수 없다.")
    gpu = env["cuda"]
    if sensitivity:
        kept = {(r["metric"],r["stat"]):r for r in sensitivity}
        if kept[peak,"delta"]["valid"]==4:
            add("### PID 가시성에 대한 사후 점검",
                f"세 자식 PID가 각각 한 번 이상 관측된 조합 {kept[peak,'delta']['pairs']}개만 남겨 동일한 방식으로 다시 집계했다. "
                f"4장 기준 C−B 피크 중앙값은 {kept[peak,'delta']['median']/MIB:+.2f} MiB, "
                f"시간 차이는 {kept['t4_s','delta']['median']:+.3f}초, 시간비는 {kept['t4_s','ratio']['median']:.3f}배였다. "
                "표집 사이의 외부 부하는 확인할 수 없다. [보조 집계](pid_sensitivity.csv)")
    add("### 환경과 계측 경계",
        f"{gpu['gpu']} · 드라이버 {env['initial']['driver']} · PyTorch {gpu['torch']} · CUDA {gpu['cuda']} · "
        f"cuDNN {gpu['cudnn']} · allocator {gpu['allocator']}. "
        f"별도 프로세스에서 55개 층의 상대 L2 최댓값은 {max(r['relative_l2'] for r in verified['checks']):.7f}였다.",
        "각 프로세스에서 같은 장으로 1회 워밍업한 뒤 T3 1회와 T4 3회를 측정했다. T4는 관측·마스크·잡음·alpha가 GPU에 준비된 상태에서 "
        "ACS, ZF, Coarse 100회, Refine 20회와 최종 DC를 포함한다. GPU 동기화와 구간별 피크 초기화를 적용했다. "
        "파일 입출력, 모델 적재, 패킹, 사후 채점은 T4 밖이다. T4마다 55개 층이 각각 120회 호출됐고 재패킹은 없었다.",
        "T4 프로세스 대표값은 시간 3회의 중앙값과 피크 3회의 최댓값이다. 먼저 같은 블록의 장별 짝 차이를 구하고, "
        "장별로 블록 중앙값을 취한 뒤 각 장을 동일 가중했다. Q1·Q3는 선형 보간이다. 시간 차이에는 노트북 발열과 부스트 변동도 포함될 수 있다.",
        f"선택된 평가 프로세스의 관측 온도 최댓값은 {max((r['max_temp'] for r in selected if r['max_temp'] is not None),default='NA')}°C였다. "
        f"드라이버의 계산 프로세스 목록에서 자식 PID를 관측한 실행은 {sum(r['pid_observed'] for r in selected)}/{n}개였다. "
        "부모가 기록한 시작·종료 구간에는 겹침이 없었다. WSL의 PID 가시성 및 약 5초 표집 간격 때문에 외부 GPU 작업을 완전히 배제할 수 없다. "
        "전원 연결을 기록했다. 드라이버 전력 제한과 OS 전원 프로필은 확인하지 못했다.",
        f"제외한 프로세스는 {sum(not r['selected'] for r in records)}개이며, setup은 평가 통계에서 제외했다. "
        "검증과 측정에 사용한 코드 지문 및 측정 순서는 [동결 명세](plan.json)에 기록했다.",
        "이 결과의 적용 범위는 일반 100k와 기존 validation 4장, 현재 커널 구현 및 장치다. EMA, M4의 활성값 양자화, 독립 test는 포함하지 않았다. "
        "C는 합성곱 패치 전개, 패딩과 출력 재배열을 수행한다. 개별 임시 텐서의 피크 기여도는 이번 계측으로 분리할 수 없다.",
        "[전체 통계](summary.csv) · [블록별 짝 비교](paired.csv) · [장별 품질](quality.csv) · [메모리](memory.csv) · "
        "[시간](times.csv) · [프로세스](processes.csv) · [실패 기록](failures.csv) · [검증 상태](completion.json)")
    (dest/"report.md").write_text("\n".join(text)+"\n")


def summarize(out, dest=None):
    partial = dest is not None
    groups, records, missing = audit(out,partial)
    if partial:
        require(not dest.exists(),"use a new preview directory")
        dest.mkdir(parents=True)
    else:
        dest = out
    raw, contrasts, scores = get_pairs(out,groups)
    summary = aggregate(raw,contrasts)
    visible = {r["id"] for r in records if r.get("pid_observed")}
    kept = [g for g in groups if g["A"]["block"] and all(r["id"] in visible for r in g.values())]
    keys = {(g["A"]["case"],g["A"]["block"]) for g in kept}
    filtered = [x for x in contrasts if (x["case"],x["block"]) in keys and x["series"]=="C-B"
                and x["metric"] in ("t4_peak_allocated","t4_s")]
    sensitivity = [dict(**r,pairs=len(keys)) for r in aggregate([],filtered) if r["scope"]=="overall"]
    verified = load(out/"verified.json")
    store, mem, times, calls = [], [], [], []
    for group in groups:
        for arm,r in group.items():
            base = dict(id=r["id"],block=r["block"],case=r["case"],arm=arm,role=r["role"],attempt=r["attempt"])
            store.extend(dict(**base,tensor_role=v["role"],**{k:x for k,x in v.items() if k!="role"})
                         for v in r["storage"])
            for s in r["stages"]:
                mem.append(dict(**base,**{k:v for k,v in s.items() if k!="seconds"}))
                times.append(dict(**base,phase=s["phase"],repeat=s["repeat"],seconds=s.get("seconds"),
                                  convert_upload_s=r["convert_upload_s"] if s["phase"]=="T1" else None,
                                  pack_s=r["pack_s"] if s["phase"]=="T1" else None))
            calls.extend(dict(**base,name=v["name"],t3_calls=r["stages"][4]["calls_per_layer"],
                              t4_calls_per_repeat=r["stages"][5]["calls_per_layer"],
                              runtime_packs=sum(s.get("runtime_packs",0) for s in r["stages"]))
                         for v in verified["checks"])
    failures = [dict(id=p["id"],kind="process",issue=p["issue"] or "discarded triplet")
                for p in records if not p["selected"]]
    failures.extend(dict(id=f.stem,kind="attempt",issue=load(f)["issue"]) for f in sorted(out.glob("*-failure.json")))
    for r in records:
        r["wall_s"] = r["end"]-r["start"]
    tables = dict(pid_sensitivity=sensitivity,storage=store,memory=mem,times=times,processes=records,failures=failures,quality=scores,
                  layer_checks=verified["checks"],layer_calls=calls,paired=contrasts,summary=summary,
                  process_metrics=raw)
    for name,rows in tables.items():
        table(dest/(name+".csv"),rows)
    write(dest/"completion.json",dict(status="partial" if missing else "complete",missing=missing,
          expected_processes=72,evaluation_processes=len(raw),t4_repeats=len(raw)*3,triplets=len(raw)//3,
          independent_cases=len(scores)//3,setup_processes=sum(p["selected"] and not p["block"] for p in records),
          failed_attempts=sum(f["kind"]=="attempt" for f in failures),
          excluded_processes=sum(f["kind"]=="process" for f in failures),
          nvml_process_peak=None,reason=load(out/"environment.json")["reason"],
          analysis_sha256=sha(Path(__file__)),plan_sha256=sha(out/"plan.json")))
    report(out,dest,summary,records,groups,scores,missing,sensitivity)
    names = [f"{name}.csv" for name in tables]+["report.md","completion.json"]
    if not missing:
        names.append("comparison.png")
    write(dest/"checksums.json",{f:sha(dest/f) for f in names})
    print("Accepted evaluation triplets",len(raw)//3,"/ 24. Missing incl. setup",len(missing))


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--preview",type=Path,help="write a partial report to a separate new directory")
    args=parser.parse_args()
    summarize(args.out.resolve(),args.preview)
