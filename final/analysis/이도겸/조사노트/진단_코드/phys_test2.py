import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "v2pkg")); sys.stdout.reconfigure(encoding="utf-8")
from 이도겸.synth import physics as ph
def run(kind, ev, gmult, deff=None, mins=3, n_box=200):
    rng = np.random.default_rng(0); res = []
    for b in range(n_box):
        box = ph.sample_box(kind, rng); box.G_ac *= gmult
        if deff: box.door_eff = deff
        n = 360; t = np.arange(n) * 10.0; z = np.zeros(n); one = np.ones(n)
        door = z.copy(); on = one.copy(); hk = z.copy(); k = int(mins * 6)
        if ev == "door": door[30:30 + k] = 1.0
        if ev == "defrost": on[30:30 + k] = 0; hk[30:30 + k] = 1.0
        if ev == "off": on[30:30 + k] = 0
        sp = 4.0 if kind == "chilled" else -20.0
        drv = ph.Drivers(t=t, T_amb=np.full(n, 25.0), RH=np.full(n, 70.0), solar=z, door=door, unit_on=on, cap_mult=one, heat_kw=hk, part_ua=z, T_other=z)
        Ta, Tc, F = ph.simulate(box, drv, sp)
        y = ph.to_minutes(t, ph.probe(Ta - sp, 0.8, rng.uniform(0.5, 2.0)), "first")
        pk = int(np.nanargmax(y)); h = y[pk] / 2
        rec = next((kk - pk for kk in range(pk, len(y)) if y[kk] <= h), np.nan)
        step = np.nanmax(np.diff(y[:pk + 1])) if pk > 0 else np.nan
        res.append((y[pk], step, pk - 3, rec))
    return np.nanmedian(np.array(res), 0).round(1)
print("target real bumps: chilled rise 2.7 step 1.6 peak 3 rec 2 | frozen rise 3.3 step 1.9 peak 3 rec 2")
print("kind ev mins gmult -> rise, max 1-min step, min-to-peak, half-rec")
for kind in ("chilled", "frozen"):
    for gm in (1, 5, 10):
        for ev, mins in (("door", 1), ("door", 3), ("door", 5), ("defrost", 2), ("defrost", 10), ("off", 10)):
            print(kind, ev, mins, gm, run(kind, ev, gm, mins=mins))
