#!/usr/bin/env python3
# B27 EFEDGE analysis — parses /tmp/b27_efedge_arm_*.log, emits tables,
# results md (/Users/mac/yp_ann/b27_efedge_results.md), and the verdict.
# Modes: s1 (stage-1 table + stage-2 cell pick), final (full tables + verdict),
#        verdict (one line: "ADOPT <ef>" | "NOADOPT <ef> <pct>").
import re, sys, statistics, datetime

G1 = '/Users/mac/yp_ann/logs/b27_efedge_s1.log'
G2 = '/Users/mac/yp_ann/logs/b27_efedge_s2.log'
G2B = '/Users/mac/yp_ann/logs/b27_efedge_s2b.log'
RES = '/Users/mac/yp_ann/b27_efedge_results.md'
BAR = 0.9000
S1_EFS = ['1560', '1600', '1664', '1728', '1792', '1856', '1920']
REC_RE = re.compile(r"\[gate\] ef=(\d+) recall=([\d.]+) \(reps \[([^\]]+)\]\) walk_p50=(\d+)us -> (\d+) QPS M3 \(~(\d+) Xeon-equiv\)")
CTR_RE = re.compile(r"\[gate\] ef=(\d+) counters: pops=(\d+) edge_evals=(\d+) pruned=(\d+) vskip_blocks=(\d+)")


def parse_run(stage, cell, tag, pair):
    path = f'/tmp/b27_efedge_arm_{stage}_{cell}_{tag}_{pair}.log'
    try:
        txt = open(path).read()
    except OSError:
        return None
    m = REC_RE.search(txt)
    c = CTR_RE.search(txt)
    if not m:
        return None
    reps = [float(x) for x in m.group(3).split(',')]
    return dict(ef=m.group(1), recall=float(m.group(2)), reps=reps,
                p50=int(m.group(4)), qps=int(m.group(5)), xeon=int(m.group(6)),
                pops=int(c.group(2)) if c else None,
                eev=int(c.group(3)) if c else None,
                vskip=int(c.group(5)) if c else None)


def load(stage, cells, pairs):
    out = {}  # (cell) -> {tag: {pair: run}}
    for cell in cells:
        d = {'tgt': {}, 'ref': {}}
        for tag in ('tgt', 'ref'):
            for p in range(1, pairs + 1):
                r = parse_run(stage, cell, tag, p)
                if r:
                    d[tag][p] = r
        out[cell] = d
    return out


def s2_cells_from_log():
    out = {}
    for tag, path in (('s2', G2), ('s2b', G2B)):
        cells = []
        try:
            for line in open(path):
                if line.startswith('=== cells:'):
                    cells = [w for w in line.split(':', 1)[1].split() if w.isdigit()]
        except OSError:
            pass
        out[tag] = cells
    return out


def cell_stats(d):
    tgts = [d['tgt'][p] for p in sorted(d['tgt'])]
    refs = [d['ref'][p] for p in sorted(d['ref'])]
    elig = all(min(r['reps']) >= BAR for r in tgts) and len(tgts) > 0
    med_qps = statistics.median([r['qps'] for r in tgts]) if tgts else 0
    pairs_spd = [(r1['qps'] / r2['qps']) for r1, r2 in zip(tgts, refs)] if refs else []
    mean_spd = statistics.mean(pairs_spd) if pairs_spd else 0
    return dict(elig=elig, med_qps=med_qps, mean_spd=mean_spd, tgts=tgts, refs=refs,
                min_recall=min(min(r['reps']) for r in tgts) if tgts else 0)


def fmt_table(data, pairs):
    lines = []
    hdr = "| ef | pair | recall (reps) | walk_p50 us | QPS M3* | Xeon-equiv | pops | vskip |"
    lines.append(hdr)
    lines.append("|---|---|---|---|---|---|---|---|")
    for cell in data:
        d = data[cell]
        st = cell_stats(d)
        tag = 'ELIGIBLE' if st['elig'] else 'below-bar'
        for p in range(1, pairs + 1):
            r = d['tgt'].get(p)
            if r:
                lines.append(f"| {cell} | {p} | {r['recall']:.5f} {r['reps']} | {r['p50']} | {r['qps']} | {r['xeon']} | {r['pops']} | {r['vskip']} |")
        refs = [d['ref'][p] for p in sorted(d['ref'])]
        if refs:
            rq = statistics.median([r['qps'] for r in refs])
            lines.append(f"| {cell} | median(tgt) | {st['min_recall']:.5f} min-rep | | {st['med_qps']:.0f} | | | | {tag} paired-speedup x{st['mean_spd']:.3f} (tgt/ref) vs ref-median {rq:.0f} |")
    return lines


def write_results(s1, s2, verdict_txt, s2b=None):
    now = datetime.datetime.now().isoformat(timespec='seconds')
    md = []
    md.append("# B27 EFEDGE results — the bar-edge free speed (2026-10-20 night)")
    md.append("")
    md.append("Registry: ~/yp_ann/REGISTRY_EFEDGE_20261020.md. Board rule: recall>=0.90 gates entry; ranking pays QPS only.")
    md.append("Protocol: champion manifest argv (rabitq_gate, nq1000 reps2 cand500, YP_BAND=1 YP_VSKIP=1 YP_COUNT_HOPS=1),")
    md.append("v2 fused records (YP_YPT3), YP_DUMP_RES=1 + sweeper on every arm; binary /tmp/yp_efedge_target (HEAD fa20cad9, prof).")
    md.append("Silicon: M3 Pro single-core — M3* scouts; Xeon-equiv = M3/2.4. Background noise tonight (7 zombie launchd agents);")
    md.append("paired interleaved design absorbs it; slow pairs NOT discarded (reported in tables).")
    md.append(f"Pre-registered prediction (anti-circle rule 3): bar-edge ef ~1728-1856, recall 0.900-0.915, paired +8..18%.")
    md.append(f"Generated: {now}")
    md.append("")
    md.append("## Stage 1 — ef ladder x 2 interleaved pairs vs ef2048 incumbent")
    md.append("")
    md.extend(fmt_table(s1, 2))
    md.append("")
    md.append("## Stage 2 — top-2 eligible cells x 3 interleaved pairs")
    md.append("")
    if s2:
        md.extend(fmt_table(s2, 3))
    else:
        md.append("(not run)")
    if s2b:
        md.append("")
        md.append("## Stage 2b — CORRECTED top-2 (ranking bug fix: original s2 picks were the slowest cells)")
        md.append("")
        md.extend(fmt_table(s2b, 3))
    md.append("")
    md.append("## Guards")
    md.append("- per-query RESDUMP FNV bit-identity per ef across pairs: see gate logs (S1/S2 FNV guard sections).")
    md.append("- counters (pops/edge_evals/pruned/vskip) logged every run: gate logs.")
    md.append("- FNVs NOT cross-compared across ef (different ef legitimately changes the walk).")
    md.append("")
    md.append("## Verdict")
    md.append("")
    md.append(verdict_txt)
    md.append("")
    md.append("## LEDGER ENTRY DRAFT (coordinator merges into MEASUREMENT_LEDGER.md)")
    md.append("")
    # ledger draft rows
    rows = []
    for cell in s1:
        st = cell_stats(s1[cell])
        if st['tgts']:
            r = st['tgts'][0]
            rows.append(f"walk R@100 cand500 verify-top100 | yahoo-minilm 1,398,832x384 | 2-bit rotated+s_v 96B v2-records, ef{cell} (EFEDGE s1) | {st['min_recall']:.5f} min-rep, {st['med_qps']:.0f} QPS M3* (~{st['med_qps']/2.4:.0f} Xeon) | yp_ann/logs/b27_efedge_s1.log | 2026-10-20")
    for cell in s2:
        st = cell_stats(s2[cell])
        if st['tgts']:
            rows.append(f"walk R@100 cand500 verify-top100 | yahoo-minilm 1,398,832x384 | 2-bit rotated+s_v 96B v2-records, ef{cell} (EFEDGE s2) | {st['min_recall']:.5f} min-rep, {st['med_qps']:.0f} QPS M3* (~{st['med_qps']/2.4:.0f} Xeon) paired x{st['mean_spd']:.3f} vs ef2048 | yp_ann/logs/b27_efedge_s2.log | 2026-10-20")
    for cell in (s2b or {}):
        st = cell_stats(s2b[cell])
        if st['tgts']:
            rows.append(f"walk R@100 cand500 verify-top100 | yahoo-minilm 1,398,832x384 | 2-bit rotated+s_v 96B v2-records, ef{cell} (EFEDGE s2b) | {st['min_recall']:.5f} min-rep, {st['med_qps']:.0f} QPS M3* (~{st['med_qps']/2.4:.0f} Xeon) paired x{st['mean_spd']:.3f} vs ef2048 | yp_ann/logs/b27_efedge_s2b.log | 2026-10-20")


    md.extend(rows)
    open(RES, 'w').write('\n'.join(md) + '\n')


def compute_verdict():
    s1 = load('s1', S1_EFS, 2)
    s2map = s2_cells_from_log()
    s2 = {}
    for tag in ('s2', 's2b'):
        for c in s2map[tag]:
            d = load(tag, [c], 3)
            if c in d:
                s2[c] = d[c]
    s2c = [c for c in s2 if s2[c]['tgt']]
    st = {c: cell_stats(s2[c]) for c in s2c}
    elig = [c for c in s2c if st[c]['elig'] and st[c]['tgts']]
    allref = [r['qps'] for c in s2 for r in st[c]['refs']]
    ref_med = statistics.median(allref) if allref else 0
    if not elig:
        return None, s1, s2, st, ref_med, 0
    winner = max(elig, key=lambda c: st[c]['med_qps'])
    gain = (st[winner]['med_qps'] - ref_med) / ref_med * 100 if ref_med else 0
    return winner, s1, s2, st, ref_med, gain


mode = sys.argv[1] if len(sys.argv) > 1 else 'final'

if mode == 's1':
    s1 = load('s1', S1_EFS, 2)
    for line in fmt_table(s1, 2):
        print(line)
    st = {c: cell_stats(s1[c]) for c in s1}
    elig = [c for c in S1_EFS if st[c]['elig']]
    ranked = sorted(elig, key=lambda c: st[c]['mean_spd'], reverse=True)  # tgt/ref: highest = fastest
    print(f"S1 eligible cells: {elig}")
    s2picks = ranked[:2]
    if not s2picks:
        print("S1 below-bar cells: " + ", ".join(f"{c}(min-rep {st[c]['min_recall']:.5f})" for c in S1_EFS))
        write_results(s1, {}, "ALL STAGE-1 CELLS BELOW BAR — ef2048 stands; stage 2 not run.")
        print("S2 ")
    else:
        write_results(s1, {}, "stage 1 complete; stage 2 pending.")
        print("S2 " + " ".join(s2picks))
    sys.exit(0)

winner, s1, s2, st, ref_med, gain = compute_verdict()
if mode == 'final':
    if winner is None:
        vtxt = "NO ELIGIBLE CELL in stage 2 (recall >= 0.9000 every rep) — ef2048 STANDS."
    else:
        v = "ADOPT" if gain >= 5.0 else "NO-ADOPT"
        vtxt = (f"Winner cell: ef{winner} (median {st[winner]['med_qps']:.0f} QPS M3*, min-rep recall "
                f"{st[winner]['min_recall']:.5f}). ef2048 same-session median {ref_med:.0f} QPS -> "
                f"paired gain {gain:+.2f}% (gate: >= +5.0%). VERDICT: {v} — "
                + (f"ef{winner} becomes YP_EFS default." if gain >= 5.0 else "ef2048 STANDS."))
    s2map = s2_cells_from_log()
    s2only = {c: load('s2', [c], 3)[c] for c in s2map['s2'] if c in load('s2', [c], 3)}
    s2bonly = {c: load('s2b', [c], 3)[c] for c in s2map['s2b'] if c in load('s2b', [c], 3)}
    write_results(s1, s2only, vtxt, s2b=s2bonly)
    print(vtxt)
    sys.exit(0)

if mode == 'verdict':
    if winner is None:
        print("NOADOPT none")
    elif gain >= 5.0:
        print(f"ADOPT {winner}")
    else:
        print(f"NOADOPT {winner} {gain:.2f}")
