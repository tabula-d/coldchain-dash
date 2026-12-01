import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "v2pkg")); sys.stdout.reconfigure(encoding="utf-8")
from 이도겸.synth import physics as ph
def run(kind, ev, tau, Kmult=1.0, heat=1.0, seed=0, n_box=200):
    rng = np.random.default_rng(seed); res = []
    for b in range(n_box):
        box = ph.sample_box(kind, rng); box.K *= Kmult
        n = 360; t = np.arange(n) * 10.0; z = np.zeros(n); one = np.ones(n)
        door = z.copy(); on = one.copy(); hk = z.copy()
        if ev == "door": door[30:30 + 18] = 1.0                      # 3분 개방
        if ev == "defrost": on[30:30 + 60] = 0; hk[30:30 + 60] = 1.0 * heat   # 10분 제상
        if ev == "off": on[30:30 + 60] = 0                            # 10분 정지
        sp = 4.0 if kind == "chilled" else -20.0
        drv = ph.Drivers(t=t, T_amb=np.full(n, 25.0), RH=np.full(n, 70.0), solar=z, door=door, unit_on=on, cap_mult=one, heat_kw=hk, part_ua=z, T_other=z)
        Ta, Tc, F = ph.simulate(box, drv, sp)
        y = ph.to_minutes(t, ph.probe(Ta - sp, 0.8, tau), "first")
        pk = int(np.nanargmax(y)); h = y[pk] / 2
        rec = next((k - pk for k in range(pk, len(y)) if y[k] <= h), np.nan)
        res.append((y[pk], pk - 3, rec))
    r = np.array(res); return np.nanmedian(r, 0).round(1)
print("kind event | tau | Kmult | heat -> peak℃, min to peak, half-recovery min")
for kind in ("chilled", "frozen"):
    for ev in ("door", "defrost", "off"):
        for tau, km, he in ((1.25, 1, 1), (0.3, 1, 1), (1.25, 4, 1), (0.3, 4, 1), (0.3, 4, 0.3)):
            print(kind, ev, tau, km, he, run(kind, ev, tau, km, he))
