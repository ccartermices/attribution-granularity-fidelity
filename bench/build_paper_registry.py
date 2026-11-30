# -*- coding: utf-8 -*-
"""Collect the canonical number set for R3.NUM.TRACE (v4: rendered tables + result CSV).

Sources and tiers:
 1. paper/render_paper_tables.py's P1/P2/P3 table render results and the decomposition
   printed by main() (the only place where aggregate values exist);
 2. --print stdout of bench/render_gen_tables.py / render_faith_tables.py /
   render_bounds_tables.py (other paper tables);
 3. full-precision values from result CSVs directly read by the renderers (raw values
   of P1/P2 statistical quantities, W6, reliability, etc.);
 4. all numeric values in registry/numbers.json.
"""
import json, os, re, subprocess, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
REG = os.path.join(ROOT, "registry", "numbers.json")
OUT = os.path.join(ROOT, "paper", "registry_paper.json")
BENCH = os.path.join(ROOT, "bench")

entries = {}


def add_text(tag, text):
    """Extract numeric tokens from the rendered text into the registry."""
    for m in re.finditer(r"(?<![\w.\-])-?\d+\.\d+(?![\w.])|-?\d+(?!\.\d)(?![\w.])", text):
        tok = m.group(0)
        try:
            v = float(tok)
        except ValueError:
            continue
        key = f"{tag}:{tok}"
        if key in entries:
            continue
        entries[key] = {"key": key, "value": v, "text": tok,
                        "claim": f"rendered {tag}", "level": "rendered"}


def add_csv(fn):
    path = os.path.join(DATA, fn)
    if not os.path.exists(path):
        print(f"  [warn] missing {fn}")
        return
    df = pd.read_csv(path, low_memory=False)
    for col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        seen = set()
        for v in s:
            f = float(v)
            if f != f or f in (float("inf"), float("-inf")) or f in seen:
                continue
            seen.add(f)
            key = f"{fn}:{col}={f:.10g}"
            entries[key] = {"key": key, "value": f, "text": f"{f:.10g}",
                            "claim": f"{fn}#{col}", "level": "csv"}


# ---- 1) Paper P1/P2/P3 tables + decomposition -------------------------------
sys.path.insert(0, os.path.join(ROOT, "bench"))
os.chdir(ROOT)
try:
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "rpt", os.path.join(ROOT, "paper", "render_paper_tables.py"))
    rpt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rpt)
    d = rpt.A.load()
    add_text("paper:P1", rpt.p1(d))
    add_text("paper:P2", rpt.p2(d))
    p3, dec, slope = rpt.p3_and_decomp()
    add_text("paper:P3", p3)
    add_text("paper:decomp", f"slope={slope:+.4f}")
    for c, t, (tlo, thi), e, r, (lo, hi) in dec:
        add_text("paper:decomp",
                 f"{c} total={t:+.3f} [{tlo:+.3f},{thi:+.3f}] eff={e:+.3f} "
                 f"resid={r:+.3f} [{lo:+.3f},{hi:+.3f}]")
    print("  paper tables ok")
except Exception as e:
    print(f"  [warn] paper tables failed: {e}")

# ---- 2) --print stdout of bench renderers -----------------------------------
for script in ("render_gen_tables.py", "render_faith_tables.py",
               "render_bounds_tables.py", "render_kladder_tables.py",
               "render_law_tables.py"):
    path = os.path.join(BENCH, script)
    if not os.path.exists(path):
        continue
    try:
        r = subprocess.run([sys.executable, path, "--print"], capture_output=True,
                           text=True, timeout=300, cwd=ROOT)
        out = r.stdout
        if r.returncode != 0 and not out:
            print(f"  [warn] {script} rc={r.returncode}: {r.stderr[-200:]}")
            continue
        add_text(script, out)
        print(f"  {script} ok ({len(out)} chars)")
    except Exception as e:
        print(f"  [warn] {script}: {e}")

# ---- 3) Result CSVs ----------------------------------------------------------
for fn in ("k_ladder.csv", "k_ladder_dist.csv", "k_ladder_seeds0_1_2.csv",
           "bound_synth.csv", "bound_real.csv", "bound_reliability.csv",
           "bench_law.csv", "faith_baselines_merged.csv",
           "manifold_synth.csv", "manifold_real.csv",
           "manifold_gen_real.csv", "manifold_gen_stats.csv",
           "manifold_gen_summary.csv", "manifold_gen_null.csv",
           "w6_summary.csv", "w6_anchor.csv", "w6_intervention.csv"):
    add_csv(fn)
    n_csv = 1

# ---- 3.2) 跨 seed 扫描结果（seed_sweep/）---------------------------------------
# 多 seed 稳健性的数字来自这些 CSV 与 seed_summary_table.md，
# 正文报告的是它们的跨 seed 均值与标准差。
# 外部数据集验证（data/external/）
EXT_DIR = os.path.join(DATA, "external")
if os.path.isdir(EXT_DIR):
    for fn in sorted(os.listdir(EXT_DIR)):
        if fn.endswith(".csv"):
            add_csv(os.path.join("external", fn))
    _ext = os.path.join(EXT_DIR, "external_summary.md")
    if os.path.exists(_ext):
        with open(_ext, encoding="utf-8") as fh:
            add_text("external:summary", fh.read())

# 读出目标替换与尺度对照（data/readout_locality/）
# 正文"准则冲突不随数据集固定不变"一节的全部数字来自这里：
# 十个（数据集 × 目标 × 尺度）设定、三 seed、二十条划分，
# 以及由 readout_amp_r2.py 单独写盘的幅度可解释率。
RO_DIR = os.path.join(DATA, "readout_locality")
if os.path.isdir(RO_DIR):
    for fn in sorted(os.listdir(RO_DIR)):
        if fn.endswith(".csv"):
            add_csv(os.path.join("readout_locality", fn))
    for fn in ("scale_control_summary.md",):
        _p = os.path.join(RO_DIR, fn)
        if os.path.exists(_p):
            with open(_p, encoding="utf-8") as fh:
                add_text("readout_locality:summary", fh.read())

SEED_CSV_DIR = os.path.join(DATA, "seed_sweep")
if os.path.isdir(SEED_CSV_DIR):
    for fn in sorted(os.listdir(SEED_CSV_DIR)):
        if fn.endswith(".csv"):
            add_csv(os.path.join("seed_sweep", fn))
    _tbl = os.path.join(SEED_CSV_DIR, "seed_summary_table.md")
    if os.path.exists(_tbl):
        with open(_tbl, encoding="utf-8") as fh:
            add_text("seed_sweep:summary", fh.read())

# ---- 3.5) 渲染报告（30-35、37 号由渲染/分析脚本产出，数字非手写）------------
REPORT_MDS = [
    "29_因果保真基准_进展_20261124.md",
    "30_归因保真两级定律_20261124.md",
    "31_解释单元切分准则_20261124.md",
    "32_生成模型流形判据_20261124.md",
    "34_现成判据对照_20261124.md",
    "35_粒度阶梯稳健性_20261124.md",
    "37_W5W6_干预验证_20261125.md",
]
# 报告放在仓库根目录的 reports/ 下（保持根目录整洁）。
for fn in REPORT_MDS:
    path = os.path.join(ROOT, "reports", fn)
    if not os.path.exists(path):
        path = os.path.join(ROOT, fn)
    if os.path.exists(path):
        add_text(fn.split("_")[0], open(path, encoding="utf-8").read())
        print(f"  {fn} harvested")
    else:
        print(f"  [warn] missing report {fn}")

# ---- 4) registry/numbers.json ------------------------------------------------
n_reg = 0
if os.path.exists(REG):
    rj = json.load(open(REG, encoding="utf-8"))
    items = rj.get("entries") or rj.get("metrics") or {}
    for k, m in items.items():
        v = m.get("value")
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            entries[f"registry:{k}"] = {
                "key": f"registry:{k}", "value": float(v),
                "text": m.get("text") or f"{v:g}",
                "claim": m.get("claim") or k,
                "level": "registry",
            }
            n_reg += 1

out = {
    "registry_version": 2,
    "built_from": "rendered tables + paper renderer CSVs + registry numbers",
    "entries": entries,
}
json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"total numbers: {len(entries)} (registry {n_reg})")
