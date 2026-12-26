#!/usr/bin/env python3
"""
analyze_energy.py -- summarise results_energy.csv per mode and convert energy to carbon.

All carbon parameters are INPUTS you must justify with a citation in the paper. Nothing is hard-coded.

  --grid-gco2-kwh      grid carbon intensity (gCO2e/kWh) for the location/time you cite
  --embodied-kg        embodied carbon of the GPU (kgCO2e), e.g. from your Eco-ITAD method or a cited estimate
  --lifetime-queries   queries the GPU is expected to serve over its remaining life (state your assumption)
  --second-life-share  fraction of embodied carbon charged to this workload (0..1); 0 for a reused card
                       if you argue its embodied carbon is already sunk; 1 for a new card. Report BOTH.

Output: per-mode medians/means of latency and energy, plus gCO2e per query (operational and
amortised embodied), as a CSV table you can paste into the paper.
"""
import argparse, csv, statistics as st, collections

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_energy.csv")
    ap.add_argument("--grid-gco2-kwh", type=float, required=True)
    ap.add_argument("--embodied-kg", type=float, required=True)
    ap.add_argument("--lifetime-queries", type=float, required=True)
    ap.add_argument("--second-life-share", type=float, default=1.0)
    ap.add_argument("--out", default="summary_energy.csv")
    a = ap.parse_args()

    by = collections.defaultdict(list)
    with open(a.results, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["source"] == "error": continue
            by[r["mode"]].append(r)

    emb_g_per_q = a.embodied_kg * 1000 * a.second_life_share / a.lifetime_queries
    out = []
    for mode, rs in by.items():
        lat = [float(r["latency_ms"]) for r in rs]
        ej  = [float(r["net_energy_j"]) for r in rs]
        mean_j = st.fmean(ej)
        op_g = mean_j / 3.6e6 * a.grid_gco2_kwh            # J -> kWh -> gCO2e
        out.append({
            "mode": mode, "n": len(rs),
            "latency_ms_median": round(st.median(lat), 1),
            "latency_ms_p95": round(sorted(lat)[int(0.95*(len(lat)-1))], 1),
            "energy_J_mean": round(mean_j, 3),
            "energy_J_median": round(st.median(ej), 3),
            "operational_gCO2e_per_query": f"{op_g:.6f}",
            "embodied_gCO2e_per_query": f"{emb_g_per_q:.6f}",
            "total_gCO2e_per_query": f"{op_g+emb_g_per_q:.6f}",
        })
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    for o in out: print(o)
    print("Saved", a.out)

if __name__ == "__main__":
    main()
