# Smoke test: run A3, CHO, SBGH, ideal-SBGH on the first N UEs of the Zenodo traces (no DDQN).
import sys, os, time, json
SRC, DATA, OUT, N, TMAX = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5])
sys.path.insert(0, SRC)
import pandas as pd
from utils import parse_scenario_file, DECISION_PARAMETER
from simulator_3gpp import simulate_3gpp_handover
from simulator_3gpp_rel16 import simulate_3gpp_cho_handover
from simulator_sbgh import simulate_sbgh_handover, simulate_ideal_sbgh_handover
os.makedirs(OUT, exist_ok=True)
scenario = parse_scenario_file(os.path.join(SRC, "../scenario/sc.txt"))
nG = len(scenario["gnbs"]); interval = 0.1
bands = ['FR1' if scenario['bands'][g['Band_ID']]['Central_Frequency_Hz'] < 7.2e9 else 'FR2' for g in scenario['gnbs']]
dfs = []
for u in range(N):
    row = []
    for g in range(nG):
        df = pd.read_csv(os.path.join(DATA, str(u), str(g), "traces.csv"))
        df = df[df.Time <= TMAX].reset_index(drop=True)
        for c in ["TxPackets", "TxBytes", "RxPackets", "RxBytes", "LostPackets"]:
            df[c + "Diff"] = df[c].diff(); df.loc[0, c + "Diff"] = df.loc[0, c]
        df["Throughput"] = df["RxBytesDiff"] * 8 / interval
        row.append(df)
    dfs.append(row)
intervals = dfs[0][0]["Time"].unique()
pen = {"Latency": 0.020}
for name, fn in [("A3", lambda: simulate_3gpp_handover(N, False, OUT, nG, 5, 3, 0.1, interval, DECISION_PARAMETER, 0.1, 0.1, intervals, dfs, scenario, 1000, pen)),
                 ("CHO", lambda: simulate_3gpp_cho_handover(N, False, OUT, nG, 5, 3, 0.1, interval, DECISION_PARAMETER, 0.1, 0.1, intervals, dfs, scenario, 1000, pen, bands)),
                 ("SBGH", lambda: simulate_sbgh_handover(N, False, OUT, nG, interval, dfs, intervals, scenario, 1000, 5000.0, 1000.0, pen, 0.1)),
                 ("ideal-SBGH", lambda: simulate_ideal_sbgh_handover(N, False, OUT, nG, interval, dfs, intervals, scenario, 1000, 5000.0, 1000.0, pen, 0.1))]:
    t = time.time()
    try:
        fn(); print(f"{name}: ok in {time.time()-t:.1f}s", flush=True)
    except Exception as e:
        import traceback; traceback.print_exc(); print(f"{name}: FAILED {e!r}", flush=True)
