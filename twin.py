"""TwinVoice physics twin: pump-loop model, healthy envelope, fault detection on SKAB replay."""
import glob, os
import numpy as np, pandas as pd

DATA = os.path.join(os.path.dirname(__file__), "data")
FLOW = "Volume Flow RateRMS"
CAL, WIN, THR = 300, 10, 6.0      # calibration seconds, smoothing window, envelope half-width in std devs
A0 = 0.30                          # ASSUMED pump-curve slope relative to baseline loop resistance (uncertain)
A_RANGE = (0.15, 0.50)             # uncertainty range sampled by Monte Carlo
SPEED_LIM = 30.0                   # validated what-if range: speed +-30 %
RES_LIM = (-50.0, 300.0)           # validated range: valve resistance change %
MIN_FLOW = 0.70                    # ASSUMED minimum acceptable flow (fraction of baseline)
MAX_PRESS = 1.25                   # ASSUMED maximum acceptable pressure (fraction of baseline)
_rng = np.random.default_rng(7)

def list_runs():
    return sorted(os.path.relpath(f, DATA)[:-4].replace(os.sep, "/") for f in glob.glob(os.path.join(DATA, "valve*", "*.csv")))

def load(run_id):
    if run_id not in list_runs():
        raise ValueError(f"unknown replay {run_id}")
    return pd.read_csv(os.path.join(DATA, run_id + ".csv"), sep=";", index_col=0, parse_dates=True)

def replay(run_id):
    """Calibrate on the first CAL seconds (healthy), then flag flow outside the healthy envelope."""
    d = load(run_id)
    s = d[FLOW].rolling(WIN).mean()
    base = s.iloc[WIN:CAL]
    mu, sd = float(base.mean()), float(base.std() + 1e-9)
    lo, hi = mu - THR * sd, mu + THR * sd
    flag = ((s < lo) | (s > hi)).fillna(False).to_numpy().copy()
    flag[:CAL] = False
    truth = d["anomaly"].to_numpy().astype(bool)
    onset = int(np.argmax(truth)) if truth.any() else None
    first = int(np.argmax(flag)) if flag.any() else None
    drop = None
    if truth.any():
        drop = float((1 - d[FLOW][truth].mean() / mu) * 100)
    return dict(run_id=run_id, t=list(range(len(d))), flow=[None if np.isnan(x) else round(float(x), 2) for x in s],
                lo=round(lo, 2), hi=round(hi, 2), baseline=round(mu, 2), flag=flag.tolist(), truth=truth.tolist(),
                onset_s=onset, first_alarm_s=first, flow_drop_pct=None if drop is None else round(drop, 1),
                detected=bool(first is not None and truth.any() and flag[truth].any()),
                false_flag_frac_before_fault=float(flag[CAL:onset].mean()) if onset and onset > CAL else 0.0)

def summary(run_id):
    r = replay(run_id)
    return {k: r[k] for k in ("run_id", "baseline", "onset_s", "first_alarm_s", "flow_drop_pct", "detected", "false_flag_frac_before_fault")} | {
        "note": "Baseline calibrated on the first 300 s; onset_s is the labelled fault start in the dataset."}

def benchmark():
    res = [replay(r) for r in list_runs()]
    res = [r for r in res if r["onset_s"] is not None]
    det = [r for r in res if r["detected"]]
    delays = [r["first_alarm_s"] - r["onset_s"] for r in det if r["first_alarm_s"] >= r["onset_s"]]
    return dict(files=len(res), detected=len(det),
                detection_rate=round(len(det) / len(res), 3),
                mean_false_flag_frac=round(float(np.mean([r["false_flag_frac_before_fault"] for r in res])), 4),
                median_delay_s=float(np.median(delays)) if delays else None)

# ---- physics: closed loop, pump head H = H0 s^2 - a Q^2, loop head = K Q^2  =>  Q = s sqrt(H0/(a+K)) ----
def _ratios(speed, kscale, a):
    q = speed * np.sqrt((a + 1.0) / (a + kscale))     # flow relative to baseline
    return q, kscale * q * q                          # pressure ~ K Q^2, relative to baseline

def whatif(speed_change_pct=0.0, valve_resistance_change_pct=0.0, n=2000):
    sp, rs = float(speed_change_pct), float(valve_resistance_change_pct)
    inside = abs(sp) <= SPEED_LIM and RES_LIM[0] <= rs <= RES_LIM[1]
    a = _rng.uniform(*A_RANGE, n)
    q, p = _ratios(1 + sp / 100, 1 + rs / 100, a)
    f = lambda x: dict(median=round((float(np.median(x)) - 1) * 100, 1), low=round((float(np.percentile(x, 5)) - 1) * 100, 1), high=round((float(np.percentile(x, 95)) - 1) * 100, 1))
    qm, pm = float(np.median(q)), float(np.median(p))
    risks = []
    if qm < MIN_FLOW: risks.append(f"Flow falls below the assumed minimum of {int(MIN_FLOW*100)}% of normal: risk of overheating or poor circulation.")
    if pm > MAX_PRESS: risks.append(f"Pressure exceeds the assumed limit of {int(MAX_PRESS*100)}% of normal: check seals and relief valve.")
    if 0.85 > qm >= MIN_FLOW: risks.append("Noticeable flow loss; confirm the process can tolerate it.")
    if not risks: risks.append("No limit breached in the model.")
    return dict(speed_change_pct=sp, valve_resistance_change_pct=rs, flow_change_pct=f(q), pressure_change_pct=f(p), risks=risks,
                inside_validated_range=inside,
                caveats=["Pump-curve slope is an assumed range, not fitted to this pump.", "Limits for minimum flow and maximum pressure are assumptions.",
                         "Speed what-ifs are simulation only; the dataset has no speed changes to verify them."] + ([] if inside else ["OUTSIDE validated range: treat as unreliable."]))

def diagnose_flow_drop(flow_drop_pct):
    """Invert the model: what increase in valve resistance explains a measured flow drop at constant speed?"""
    qr = 1 - float(flow_drop_pct) / 100
    if qr <= 0.2: return dict(error="flow drop too large for the model")
    a = _rng.uniform(*A_RANGE, 2000)
    k = (a + 1) / qr**2 - a
    return dict(flow_drop_pct=float(flow_drop_pct), resistance_increase_pct=dict(median=round((float(np.median(k)) - 1) * 100, 1),
                low=round((float(np.percentile(k, 5)) - 1) * 100, 1), high=round((float(np.percentile(k, 95)) - 1) * 100, 1)),
                likely_cause="Partly closed valve or added line resistance (other causes such as a worn pump or blockage can look similar).")
