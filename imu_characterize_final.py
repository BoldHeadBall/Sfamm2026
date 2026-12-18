                                                                                                    
                                                                                                
 
                                                                                                                                 
                                                                                                                                         
                                                                                                                                    
                                                                                                                             
 
                                                                                                                           
                                                                                                       
                                                                                                    
import csv
import json
import math
import os
import sys
import time
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "characterization")
CAL_PATH = os.path.join(HERE, "imu_calibration.json")
BAUD = 921600
ACC_G = 0.000122                                                
GYRO_DPS = 0.0175                                           
FS = 250.0                                                          
UP = np.array([0.0, 0.0, 1.0])
DOWN = -UP
                                                                                     
MOUNT = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


                                                                                 
def _parse(line):
    try:
        vals = [int(x) for x in line.strip().split(",")]
    except ValueError:
        return None
    if len(vals) not in (13, 14, 19, 20):                                                      
        return None
    return vals


def serial_source(port):
    import serial
    ser = serial.Serial(port, BAUD, timeout=0.05)
    ser.reset_input_buffer()                                                                                  
    buf = b""
    while True:
        chunk = ser.read(4096)
        if not chunk:
            yield None                                                                                
            continue
        buf += chunk
        *lines, buf = buf.split(b"\n")
        for ln in lines:
            v = _parse(ln.decode("ascii", "replace"))
            if v is not None:
                yield v
        if len(buf) > 4096:
            buf = b""


def csv_source(path):
    with open(path) as fh:
        next(fh)
        for ln in fh:
            v = _parse(ln)
            if v is not None:
                yield v


def to_units(vals):
    """one parsed line -> (t_us, acc (n,3) in g, gyro (n,3) in dps)"""
    n = (len(vals) - 1) // 6
    raw = np.array(vals[1:1 + 6 * n], float).reshape(n, 6)
    return vals[0], raw[:, :3] * ACC_G, raw[:, 3:] * GYRO_DPS


def collect(source, seconds=None, max_samples=None, progress=None, peek=None):
    t, A, G = [], [], []
    t0 = time.time()
    try:
        _collect_loop(source, seconds, max_samples, progress, peek, t, A, G, t0)
    except KeyboardInterrupt:
        print("\nstopped by you, using what was recorded")
    return np.array(t, float), np.array(A), np.array(G)


def _collect_loop(source, seconds, max_samples, progress, peek, t, A, G, t0):
    for v in source:
        if v is None:
            if seconds is not None and time.time() - t0 > seconds:
                break
            continue
        tu, a, g = to_units(v)
        t.append(tu)
        A.append(a)
        G.append(g)
        if progress and len(t) % 250 == 0:
            progress(len(t) / FS)
        if peek is not None and len(t) % 500 == 0 and peek(np.array(A), np.array(G), len(t) / FS):                                    
            break
        if max_samples and len(t) >= max_samples:
            break
        if seconds is not None and len(t) / FS > seconds:
            break



def health_check(t, A, G):
    """Did every IMU keep sending live data? Looks for time gaps, readings that froze (identical values = a board that stopped updating),
    zeros, and impossible gravity. Prints one line per IMU."""
    n = A.shape[1]
    dt = np.diff(t) / 1e6
    secs = len(t) / FS
    print(f"\nData health: {len(t)} samples = {secs:.0f} s; sample gaps over 20 ms: {int((dt > 0.02).sum())}"
          + (f" (longest {dt.max() * 1e3:.0f} ms at {np.argmax(dt) / FS:.0f} s)" if len(dt) else ""))
    ok = True
    for k in range(n):
        a = A[:, k]
        change = np.any(np.diff(a, axis=0) != 0, axis=1)
        idx = np.nonzero(change)[0]
        last_change = (idx[-1] + 1) / FS if len(idx) else 0.0
        run, longest, at = 0, 0, 0
        for i, c in enumerate(change):                                                                     
            run = 0 if c else run + 1
            if run > longest:
                longest, at = run, i
        mag = np.linalg.norm(a, axis=1)
        bad = int(((mag < 0.5) | (mag > 1.6)).sum())
        zeros = int((np.abs(a).sum(1) == 0).sum())
        flag = longest / FS > 0.5 or secs - last_change > 1.0 or zeros > 10
        ok = ok and not flag
        print(f"  IMU {k + 1}: last change at {last_change:5.1f} s of {secs:.0f} s, longest frozen stretch {longest / FS:.2f} s (at {at / FS:.0f} s), "
              f"all-zero samples {zeros}, |a| outside 0.5-1.6 g in {bad} samples" + ("   <-- CHECK THIS BOARD" if flag else "   ok"))
    print("  -> " + ("all three boards kept sending live data to the end." if ok else "at least one board froze or went quiet: see above (cable, power, or the I2C/SPI connection of that board)."))


                                                                                                
def allan(x, fs, taus_s):
    """x: samples of a rate (dps). Overlapping Allan deviation at the given averaging times."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    out = []
    for tau in taus_s:
        m = int(round(tau * fs))
        if m < 1 or 2 * m >= len(x):
            out.append(np.nan)
            continue
        avg = (c[m:] - c[:-m]) / m                                                    
        d = avg[m:] - avg[:-m]
        out.append(math.sqrt(0.5 * np.mean(d * d)))
    return np.array(out)


                                                                              
def analyse_static(t, A, G, label=""):
    n = A.shape[1]
    dt = np.diff(t) / 1e6
    dt = dt[(dt > 0) & (dt < 1)]
    fs = 1.0 / dt.mean()
    res = {"samples": int(len(t)), "seconds": float(len(t) / fs), "fs_hz": float(fs), "dt_ms_std": float(dt.std() * 1e3),
           "dt_ms_max": float(dt.max() * 1e3), "late_samples": int((dt > 1.5 / fs).sum()), "imu": {}}
    taus = np.unique(np.round(np.logspace(math.log10(1 / fs), math.log10(max(2.0, len(t) / fs / 4)), 28), 4))
    adev = {}
    for k in range(n):
        a, g = A[:, k], G[:, k]
        am = a.mean(0)
        r = {"acc_mean_g": am.tolist(), "acc_std_mg": (a.std(0) * 1e3).tolist(), "acc_norm_g": float(np.linalg.norm(am)),
             "acc_noise_density_ug_rtHz": (a.std(0) / math.sqrt(fs / 2) * 1e6).tolist(),
             "gyro_bias_dps": g.mean(0).tolist(), "gyro_std_dps": g.std(0).tolist(),
             "gyro_noise_density_dps_rtHz": (g.std(0) / math.sqrt(fs / 2)).tolist()}
                                                                                 
        sec = len(t) // int(fs)
        if sec >= 20:
            gm = g[: sec * int(fs)].reshape(sec, int(fs), 3).mean(1)
            ts = np.arange(sec) / 60.0
            r["gyro_bias_drift_dps_per_min"] = [float(np.polyfit(ts, gm[:, i], 1)[0]) for i in range(3)]
        ad = np.stack([allan(g[:, i], fs, taus) for i in range(3)])                     
        adev[k] = ad
        if sec >= 20:
            r["gyro_bias_instability_dps"] = np.nanmin(ad, axis=1).tolist()
            i1 = int(np.argmin(abs(taus - 1.0)))
            r["gyro_arw_dps_per_rtHz_at_1s"] = ad[:, i1].tolist()                                               
        res["imu"][str(k + 1)] = r
    return res, taus, adev


def print_static(res):
    moved = [k for k, r in res["imu"].items() if max(r["acc_std_mg"]) > 15 or max(r["gyro_std_dps"]) > 2.0]
    if moved:
        print("\n*** WARNING: IMU", ", ".join(moved), "was not still (accel noise > 15 mg or gyro noise > 2 dps): do not use these numbers, repeat the test ***")
    print(f"\n{res['samples']} samples, {res['seconds']:.0f} s, mean rate {res['fs_hz']:.2f} Hz, timestamp jitter {res['dt_ms_std']:.3f} ms, "
          f"worst gap {res['dt_ms_max']:.1f} ms, late samples {res['late_samples']}")
    for k, r in res["imu"].items():
        print(f"\nIMU {k}")
        print("  accel mean g        ", np.round(r["acc_mean_g"], 4), "  |a| =", round(r["acc_norm_g"], 4))
        print("  accel noise rms mg  ", np.round(r["acc_std_mg"], 2))
        print("  gyro bias dps       ", np.round(r["gyro_bias_dps"], 3))
        print("  gyro noise rms dps  ", np.round(r["gyro_std_dps"], 3))
        if "gyro_bias_drift_dps_per_min" in r:
            print("  gyro bias drift dps/min", np.round(r["gyro_bias_drift_dps_per_min"], 4),
                  "   bias instability dps", np.round(r["gyro_bias_instability_dps"], 4))


def static_plot(path, t, G, taus, adev):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    n = G.shape[1]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ts = (t - t[0]) / 1e6
    for k in range(n):
        for i, ls in enumerate("xyz"):
            ax[0].plot(ts[::25], G[::25, k, i], lw=0.7, label=f"IMU {k + 1} {ls}")
            ax[1].loglog(taus, adev[k][i], lw=1, label=f"IMU {k + 1} {ls}")
    ax[0].set(xlabel="time (s)", ylabel="gyro (dps)", title="gyro at rest (every 25th sample)")
    ax[1].set(xlabel="averaging time tau (s)", ylabel="Allan deviation (dps)", title="gyro Allan deviation")
    ax[1].grid(True, which="both", alpha=0.3)
    ax[0].grid(alpha=0.3)
    ax[1].legend(fontsize=6, ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


                                                                                                              
def still_poses(t, A, win=125, gyro=None, gmax=1.5, amax=0.008, min_sep_deg=20.0):
    """Windows (0.5 s) in which all IMUs are still. Returns mean acc per window (m, n, 3), keeping only windows whose
    orientation differs by >= min_sep_deg from every kept one (for the same IMU 1 = the one with the most movement)."""
    n = A.shape[1]
    out = []
    for s in range(0, len(t) - win, win):
        a = A[s:s + win]
        if a.std(0).max() > amax:
            continue
        if gyro is not None and gyro[s:s + win].std(0).max() > gmax:
            continue
        out.append(a.mean(0))
    out = np.array(out)
    if len(out) == 0:
        return out
    keep = []
    for p in out:
        if all(max(math.degrees(math.acos(max(-1, min(1, float(p[k] @ q[k]) / (np.linalg.norm(p[k]) * np.linalg.norm(q[k])))))) for k in range(n)) >= min_sep_deg for q in keep):
            keep.append(p)
    return np.array(keep)


def fit_accel(P, iters=60):
    """P (m, 3) static accelerometer means. Finds offset b and per-axis scale s with | s * (p - b) | = 1 g for every pose
    (Levenberg-Marquardt, no scipy). Returns b, s, rms residual before and after in mg."""
    b, s = np.zeros(3), np.ones(3)
    def resid(b, s):
        return np.linalg.norm((P - b) * s, axis=1) - 1.0
    r0 = resid(b, s)
    lam = 1e-3
    for _ in range(iters):
        v = (P - b) * s
        nv = np.linalg.norm(v, axis=1)[:, None]
        J = np.concatenate([-(v / nv) * s, (v / nv) * (P - b)], axis=1)                                  
        r = nv[:, 0] - 1.0
        H = J.T @ J + lam * np.eye(6)
        step = np.linalg.solve(H, -J.T @ r)
        nb, ns = b + step[:3], s + step[3:]
        if np.sum(resid(nb, ns) ** 2) < np.sum(r ** 2):
            b, s, lam = nb, ns, lam * 0.5
        else:
            lam *= 4
        if np.abs(step).max() < 1e-10:
            break
    return b, s, float(np.sqrt(np.mean(r0 ** 2)) * 1e3), float(np.sqrt(np.mean(resid(b, s) ** 2)) * 1e3)


def coverage(P):
    """How well the poses spread over the sphere: smallest eigenvalue of the covariance of the unit vectors
    (1/3 = perfectly spread; below ~0.03 the fit cannot separate offset from scale along that direction)."""
    u = P / np.linalg.norm(P, axis=1)[:, None]
    return float(np.linalg.eigvalsh(np.cov(u.T, bias=True)).min())


def still_poses_one(a, g, win=125, gmax=3.0, amax=0.015, min_sep_deg=20.0):
    """Still 0.5 s windows of ONE IMU (a, g: (samples, 3)). Tremor is a zero-mean 8-12 Hz wobble: the mean over 0.5 s (about 5 cycles) cancels
    almost all of it, so the limits are only there to reject real movement (accelerometer std < 15 mg, gyro std < 3 dps).
    Returns (kept mean readings, number of still windows, smallest window std seen in mg)."""
    out, best = [], 1e9
    for s0 in range(0, len(a) - win, win):
        w = a[s0:s0 + win]
        sd = float(w.std(0).max())
        best = min(best, sd)
        m = w.mean(0)
        if sd > amax or (g is not None and g[s0:s0 + win].std(0).max() > gmax) or not 0.8 < np.linalg.norm(m) < 1.2:
            continue
        out.append(m)
    keep = []
    for p in out:
        if all(math.degrees(math.acos(max(-1, min(1, float(p @ q) / (np.linalg.norm(p) * np.linalg.norm(q)))))) >= min_sep_deg for q in keep):
            keep.append(p)
    return np.array(keep), len(out), best * 1e3


def analyse_poses(t, A, G):
    n = A.shape[1]
    res = {"poses": 0, "imu": {}}
    cal = {"acc_offset_g": [[0.0] * 3 for _ in range(n)], "acc_scale": [[1.0] * 3 for _ in range(n)], "gyro_bias_dps": None}
    for k in range(n):
        P, n_still, best_mg = still_poses_one(A[:, k], G[:, k] if G is not None else None)
        res["poses"] = max(res["poses"], int(len(P)))
        if len(P) < 6:
            res["imu"][str(k + 1)] = {"error": "only %d different still poses (%d still half-seconds in total, calmest half-second had std %.1f mg): need 10+ in different orientations"
                                      % (len(P), n_still, best_mg)}
            continue
        cov = coverage(P)
        b, s, r0, r1 = fit_accel(P)
                                                                                                                 
                                                                                        
        errs0, errs1 = [], []
        for j in range(len(P)):
            rest = np.delete(P, j, axis=0)
            bb, ss, _, _ = fit_accel(rest)
            errs0.append(np.linalg.norm(P[j]) - 1)
            errs1.append(np.linalg.norm((P[j] - bb) * ss) - 1)
        held0 = float(np.sqrt(np.mean(np.square(errs0))) * 1e3)
        held1 = float(np.sqrt(np.mean(np.square(errs1))) * 1e3)
        sane = len(P) >= 10 and cov >= 0.03 and np.abs(b).max() < 0.3 and s.min() > 0.8 and s.max() < 1.2 and held1 <= 0.7 * held0
        res["imu"][str(k + 1)] = {"offset_g": b.tolist(), "scale": s.tolist(), "rms_before_mg": r0, "rms_after_mg": r1, "poses": int(len(P)),
                                  "heldout_before_mg": held0, "heldout_after_mg": held1, "coverage": cov, "accepted": bool(sane),
                                  "axis_min_g": P.min(0).tolist(), "axis_max_g": P.max(0).tolist()}
        if sane:                                                                                                             
            cal["acc_offset_g"][k], cal["acc_scale"][k] = b.tolist(), s.tolist()
    return res, cal


def print_poses(res):
    print(f"\n{res['poses']} still poses captured")
    for k, r in res["imu"].items():
        if "error" in r:
            print(f"IMU {k}: {r['error']}")
            continue
        print(f"IMU {k}: offset (mg) {np.round(np.array(r['offset_g']) * 1e3, 1)}  scale {np.round(r['scale'], 4)}   "
              f"| |a|-1 g rms: {r['rms_before_mg']:.1f} -> {r['rms_after_mg']:.1f} mg   held-out {r['heldout_before_mg']:.1f} -> {r['heldout_after_mg']:.1f} mg"
              f"   pose spread {r['coverage']:.3f}" + ("" if r["accepted"] else "  -> NOT USED (fewer than 10 poses, too little orientation variety, implausible numbers, or the leave-one-out error did not improve by 30 %)"))
        if not r["accepted"]:
            lo, hi = r["axis_min_g"], r["axis_max_g"]
            print("        what the poses covered (reading in g, each axis should reach about -1 and +1):  " +
                  "   ".join(f"{ax} {l:+.2f}..{h:+.2f}" + ("" if (h - l) > 1.5 else " <- missing") for ax, l, h in zip("xyz", lo, hi)))


                                                                                  
def limb_angle(a_g, cal_k=None):
    """Angle (deg) between the limb and 'hanging' from one accelerometer reading (same math as arm_session.py)."""
    a = np.asarray(a_g, float)
    if cal_k is not None:
        a = (a - np.array(cal_k[0])) * np.array(cal_k[1])
    ab = MOUNT @ (a / np.linalg.norm(a))
                                                                                                                                      
    return math.degrees(math.acos(max(-1.0, min(1.0, float(ab @ UP)))))


def load_cal():
    try:
        with open(CAL_PATH) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def angle_stats(true, meas):
    true, meas = np.array(true, float), np.array(meas, float)
    err = meas - true
    out = {"n": int(len(true)), "mean_error_deg": float(err.mean()), "mae_deg": float(np.abs(err).mean()), "rms_deg": float(np.sqrt((err ** 2).mean())),
           "max_abs_deg": float(np.abs(err).max())}
    if len(true) >= 3 and np.ptp(true) > 1:
        k, c = np.polyfit(true, meas, 1)
        out["slope"], out["intercept_deg"] = float(k), float(c)
    return out



def make_keyfn():
    """returns a function that gives the next typed character without blocking (None = nothing typed)"""
    try:
        import msvcrt                                             
        def key():
            if msvcrt.kbhit():
                c = msvcrt.getwch()
                if c in ("\x00", "\xe0"):                                                               
                    msvcrt.getwch()
                    return None
                return c
            return None
        return key
    except ImportError:
        import select
        import termios
        import tty
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        tty.setcbreak(fd)
        import atexit
        atexit.register(lambda: termios.tcsetattr(fd, termios.TCSADRAIN, old))
        def key():
            if select.select([sys.stdin], [], [], 0)[0]:
                return sys.stdin.read(1)
            return None
        return key


def run_angles(src, k, calk, keyfn, true, meas, rows):
    """Protractor test with a LIVE readout. The angle updates continuously while you move the board.
    Type the true angle (digits) and press Enter: the last 1 s of live data is averaged and stored.  u+Enter = undo, empty Enter = finish."""
    from collections import deque
    win = deque(maxlen=int(FS))                                                                           
    typed, note, t_show = "", "", 0.0
    for v in src:
        key = keyfn()
        while key is not None:
            if key in ("\r", "\n", " ") or ord(key) in (10, 13):
                s = typed.strip()
                typed = ""
                if not s:
                    return true, meas, rows
                if s.lower() == "u":
                    if true:
                        true.pop(); meas.pop(); rows.pop()
                        note = "last entry removed"
                    else:
                        note = "nothing to remove"
                else:
                    try:
                        ta = float(s)
                    except ValueError:
                        ta = None
                        note = "not a number"
                    if ta is not None:
                        a_arr = np.array(win)
                        if len(a_arr) < FS * 0.9:
                            note = "wait a second, not enough data yet"
                        else:
                            angs = np.array([limb_angle(x, calk) for x in a_arr])
                            sd = float(angs.std())
                            if sd > 0.5:
                                note = f"board is still moving (spread {sd:.2f} deg over the last 1 s), NOT recorded; hold still and press Enter again"
                            else:
                                a = a_arr.mean(0)
                                m, m_raw = limb_angle(a, calk), limb_angle(a, None)
                                true.append(ta); meas.append(m)
                                rows.append([ta, round(m, 2), round(m_raw, 2), round(m - ta, 2), round(sd, 2)])
                                note = f"#{len(true)} recorded: true {ta:.1f}, measured {m:.2f} (raw {m_raw:.2f}), error {m - ta:+.2f}, noise {sd:.2f}"
                                print("\r" + " " * 78 + "\r  " + note)
                                note = ""
            elif key in ("\x08", "\x7f"):
                typed = typed[:-1]
            elif key.isprintable():
                typed += key
            else:
                note = f"(unknown key code {ord(key)}; use Space to record)"
            key = keyfn()
        if v is None:
            continue
        _, a, _ = to_units(v)
        win.append(a[k])
        now = time.time()
        if now - t_show > 0.1 and len(win) >= 25:
            t_show = now
            recent = np.array(list(win)[-62:]).mean(0)                                                
            m, m_raw = limb_angle(recent, calk), limb_angle(recent, None)
            spread = float(np.std([limb_angle(x, calk) for x in list(win)[-125:]]))
            state = "still " if spread < 0.5 else "MOVING"
            line = f"IMU{k + 1} {m:6.2f} (raw {m_raw:6.2f}) {state} true: {typed}_ {note[:34]}"
            print("\r" + line.ljust(78)[:78], end="", flush=True)
    return true, meas, rows


                                                                               
def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return
    mode = args.pop(0)
    opt = {}
    for key, cast in (("--seconds", float), ("--imu", int), ("--csv", str)):
        if key in args:
            i = args.index(key)
            opt[key] = cast(args[i + 1])
            del args[i:i + 2]
    port = args[0] if args else "COM3"
    os.makedirs(OUT, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    src = csv_source(opt["--csv"]) if "--csv" in opt else serial_source(port)
    if mode == "static":
        secs = opt.get("--seconds", 180.0)
        print(f"Lay the sleeve flat and still on a table, do not touch it for {secs:.0f} s ...")
        t, A, G = collect(src, seconds=secs, progress=lambda s: print(f"\r  {s:5.0f} s", end="", flush=True))
        raw = os.path.join(OUT, f"static_{stamp}_raw.csv")
        with open(raw, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t_us"] + [f"imu{k + 1}_{c}" for k in range(A.shape[1]) for c in ("ax", "ay", "az", "gx", "gy", "gz")])
            for i in range(len(t)):
                w.writerow([int(t[i])] + [x for k in range(A.shape[1]) for x in (*(A[i, k] / ACC_G).round().astype(int), *(G[i, k] / GYRO_DPS).round().astype(int))])
        health_check(t, A, G)
        res, taus, adev = analyse_static(t, A, G)
        print_static(res)
        with open(os.path.join(OUT, f"static_{stamp}.json"), "w") as fh:
            json.dump(res, fh, indent=1)
        png = static_plot(os.path.join(OUT, f"static_{stamp}.png"), t, G, taus, adev)
        print("\nsaved", raw, "and the json" + (" and the picture" if png else " (install matplotlib for the picture)"))
        print("gyro bias of each IMU (dps), you can paste these into imu_calibration.json -> gyro_bias_dps:",
              [np.round(res['imu'][str(k + 1)]['gyro_bias_dps'], 3).tolist() for k in range(A.shape[1])])
    elif mode == "poses":
        if "--csv" in opt:
            t, A, G = collect(src)
        else:
            need, limit = 10, opt.get("--seconds", 300.0)
            print(f"Turn the sleeve into DIFFERENT positions and HOLD EACH ONE STILL for about 2 s (rest it on a table, a book or your knee).\n"
                  f"Each board needs {need} positions that differ by 20 degrees or more: face up, down, left, right, front, back, and angles in between.\n"
                  f"The counters below show how many different positions each board has. It stops by itself when all three reach {need}\n"
                  f"(or after {limit:.0f} s, change with --seconds). Ctrl+C = stop and use what is there.\n")
            def peek(A_, G_, secs):
                c = [len(still_poses_one(A_[:, k], G_[:, k])[0]) for k in range(A_.shape[1])]
                print(f"\r  {secs:4.0f} s   different still positions:  " + "   ".join(f"IMU {k + 1}: {n:2d}/{need}" for k, n in enumerate(c)) + "   ", end="", flush=True)
                return min(c) >= need
            t, A, G = collect(src, seconds=limit, peek=peek)
            print()
            raw = os.path.join(OUT, f"poses_{stamp}_raw.csv")
            with open(raw, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["t_us"] + [f"imu{k + 1}_{c}" for k in range(A.shape[1]) for c in ("ax", "ay", "az", "gx", "gy", "gz")])
                for i in range(len(t)):
                    w.writerow([int(t[i])] + [x for k in range(A.shape[1]) for x in (*(A[i, k] / ACC_G).round().astype(int), *(G[i, k] / GYRO_DPS).round().astype(int))])
        health_check(t, A, G)
        res, cal = analyse_poses(t, A, G)
        print_poses(res)
        res["created"] = stamp
        with open(os.path.join(OUT, f"poses_{stamp}.json"), "w") as fh:
            json.dump(res, fh, indent=1)
        old = load_cal() or {}
        if not any(r.get("accepted") for r in res["imu"].values()):
            print("\nNothing was accepted, so imu_calibration.json was NOT touched. Repeat the recording (see the numbers above).")
        else:
            for k, r in res["imu"].items():                                                                        
                if not r.get("accepted") and old.get("acc_offset_g") and len(old["acc_offset_g"]) > int(k) - 1:
                    cal["acc_offset_g"][int(k) - 1], cal["acc_scale"][int(k) - 1] = old["acc_offset_g"][int(k) - 1], old["acc_scale"][int(k) - 1]
            cal["gyro_bias_dps"] = old.get("gyro_bias_dps")
            cal["created"] = stamp
            with open(CAL_PATH, "w") as fh:
                json.dump(cal, fh, indent=1)
            print("wrote", CAL_PATH, "(arm_session.py uses it on the next start; delete the file to go back to raw readings)")
    elif mode == "angles":
        k = opt.get("--imu", 3) - 1
        cal = load_cal()
        calk = [cal["acc_offset_g"][k], cal["acc_scale"][k]] if cal else None
        print(f"IMU {k + 1}, calibration {'ON' if calk else 'OFF'}. The angle below updates LIVE while you move the board.\n"
              "Put the board at a known angle from hanging (protractor), hold still until it says 'still', TYPE the true angle in degrees and press Enter.\n"
              "u + Enter = remove the last entry.  Empty Enter = finish and save.\n")
        true, meas, rows = [], [], []
        try:
            run_angles(src, k, calk, make_keyfn(), true, meas, rows)
        except KeyboardInterrupt:
            print("\nstopped with Ctrl+C, saving what was recorded")
        print()
        if true:
            st = angle_stats(true, meas)
            print("\n", json.dumps({k2: round(v, 3) for k2, v in st.items()}))
            path = os.path.join(OUT, f"angles_imu{k + 1}_{stamp}.csv")
            with open(path, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["true_deg", "measured_deg", "measured_raw_deg", "error_deg", "noise_deg"])
                w.writerows(rows)
            print("saved", path)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
