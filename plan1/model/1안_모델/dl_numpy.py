"""ColdEye B 지속 예보용 DL 5구조(tcn, gru, lstm, trf, inc)를 numpy(float64)만으로 계산하는 추론기.
torch 로 학습한 가중치(state_dict)를 numpy 배열 dict 로 옮겨 쓰며, 연산은 ex4/dlmodels.py 의 forward 와 같다(dropout 은 추론 시 없음).
  - forward_full(net, x, s): 한 시퀀스 전체(x: (L, 10) 표준화 채널, s: (L, S) 표준화 스칼라) → 로짓 (L,)   [오프라인·검증용]
  - Online(nets): 1분씩 step(x_row) 로 채널을 넣고 out(s_row) 로 현재 분 로짓만 계산   [시연 서버용]
      gru·lstm: 은닉 상태 유지(증분), inc: Inception 중간값 최근 19분 + GRU 상태 증분, tcn·trf: 최근 120분 창(시작 전 0 입력)으로 계산.
입력 만들기(채널 10개·스칼라 7+12+결측 지표, 표준화)도 여기 둔다: raw_channels, norm_x, scalar_row.
torch·scikit-learn 불필요."""
import math
from collections import deque

import numpy as np

W = 120
CTX = W - 1
CH_NAMES = ["up", "lo", "obs", "d1", "d1m", "out", "o_up", "o_out", "o_obs", "has_o"]
CONT = {"up": "obs", "lo": "obs", "d1": "d1m", "o_up": "o_obs"}
TCN_DIL = [1, 2, 4, 8, 16, 32, 56]
INC_KS = (3, 9, 19)
B_CORE = ["e", "exc_now", "peak_exc", "out_frac_ev", "n_out_ev", "since_last_out", "dT_on", "slope_ev", "area_ev",
          "dir_hi", "T_on_exc", "s5_on"]


# ------------------------------------------------------------------ 가중치 내보내기(학습 환경에서만, torch 필요)
def export_state(state, arch, cfg):
    """torch state_dict → numpy float64 dict."""
    P = {k: v.detach().cpu().double().numpy().copy() for k, v in state.items()}
    return dict(arch=arch, cfg=dict(cfg), P=P)


# ------------------------------------------------------------------ 기본 연산 (시간축 우선: (L, C))
def _sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def _lin(P, name, h):
    return h @ P[name + ".weight"].T + P[name + ".bias"]


def _conv1x1(P, name, h):
    return h @ P[name + ".weight"][:, :, 0].T + P[name + ".bias"]


def _conv_valid(P, name, h, dil=1):
    """Conv1d(kernel k, dilation d) 'valid': out[t] = b + Σ_j W[:,:,j] h[t + j·d], 길이 L − (k−1)d."""
    Wt = P[name + ".weight"]; k = Wt.shape[2]; Lo = h.shape[0] - (k - 1) * dil
    out = np.broadcast_to(P[name + ".bias"], (Lo, Wt.shape[0])).copy()
    for j in range(k):
        out += h[j * dil:j * dil + Lo] @ Wt[:, :, j].T
    return out


def _ln(P, name, h, eps=1e-5):
    mu = h.mean(-1, keepdims=True); var = ((h - mu) ** 2).mean(-1, keepdims=True)
    return (h - mu) / np.sqrt(var + eps) * P[name + ".weight"] + P[name + ".bias"]


def _head(P, h, s):
    z = np.maximum(_conv1x1(P, "head.net.0", np.concatenate([h, s], -1)), 0.0)
    return _conv1x1(P, "head.net.3", z)[..., 0]


def gru_step(P, pre, x, h):
    """torch.nn.GRU 한 걸음. x: (in,), h: (w,). 게이트 순서 r, z, n."""
    gi = P[pre + "weight_ih_l0"] @ x + P[pre + "bias_ih_l0"]
    gh = P[pre + "weight_hh_l0"] @ h + P[pre + "bias_hh_l0"]
    w = h.shape[0]
    r = _sig(gi[:w] + gh[:w]); z = _sig(gi[w:2 * w] + gh[w:2 * w])
    n = np.tanh(gi[2 * w:] + r * gh[2 * w:])
    return (1.0 - z) * n + z * h


def lstm_step(P, pre, x, h, c):
    """torch.nn.LSTM 한 걸음. 게이트 순서 i, f, g, o."""
    g = P[pre + "weight_ih_l0"] @ x + P[pre + "bias_ih_l0"] + P[pre + "weight_hh_l0"] @ h + P[pre + "bias_hh_l0"]
    w = h.shape[0]
    i = _sig(g[:w]); f = _sig(g[w:2 * w]); gg = np.tanh(g[2 * w:3 * w]); o = _sig(g[3 * w:])
    c = f * c + i * gg
    return o * np.tanh(c), c


def _width(net):
    return net["cfg"]["width"]


def _trf_mask(L, H, band):
    """ALiBi 띠 마스크. torch 모델과 같게 float32 로 만든 뒤 float64 로 올림(dlmodels.TRF.slopes 는 float32 텐서)."""
    slopes = np.array([2.0 ** (-8.0 * (i + 1) / H) for i in range(H)], np.float32) * 8 / band
    i = np.arange(L)[:, None]; j = np.arange(L)[None, :]; dist = (i - j).astype(np.float32)
    ok = (dist >= 0) & (dist < band)
    m = np.where(ok[None], -slopes[:, None, None] * dist[None], np.float32(-np.inf)).astype(np.float32)
    return m.astype(np.float64)       # (H, L, L)


def _trf_body(P, x, cfg):
    """x: (L, C) → 최종 LayerNorm 뒤 h (L, w). emb 는 왼쪽 0 하나 채움."""
    H = cfg.get("heads", 2); band = 60; nl = 2
    xp = np.concatenate([np.zeros((1, x.shape[1])), x], 0)
    h = _conv_valid(P, "emb", xp)
    L, w = h.shape; dh = w // H
    m = _trf_mask(L, H, band)
    for l in range(nl):
        qkv = _lin(P, f"qkv.{l}", _ln(P, f"ln1.{l}", h))
        q, k, v = qkv[:, :w], qkv[:, w:2 * w], qkv[:, 2 * w:]
        q = q.reshape(L, H, dh).transpose(1, 0, 2); k = k.reshape(L, H, dh).transpose(1, 0, 2); v = v.reshape(L, H, dh).transpose(1, 0, 2)
        sc = q @ k.transpose(0, 2, 1) / math.sqrt(dh) + m
        sc = sc - sc.max(-1, keepdims=True); e = np.exp(sc); a = (e / e.sum(-1, keepdims=True)) @ v       # (H, L, dh)
        h = h + _lin(P, f"o.{l}", a.transpose(1, 0, 2).reshape(L, w))
        f = np.maximum(_lin(P, f"ff.{l}.0", _ln(P, f"ln2.{l}", h)), 0.0)
        h = h + _lin(P, f"ff.{l}.3", f)
    return _ln(P, "lnf", h)


def _tcn_body(P, x):
    """x: (L, C), 이미 왼쪽 문맥이 붙은 입력 → 길이 L − 119 의 relu(h)."""
    h = _conv1x1(P, "inp", x)
    for i, d in enumerate(TCN_DIL):
        c = np.maximum(_conv_valid(P, f"convs.{i}", h, d), 0.0)
        h = h[d:] + _conv1x1(P, f"pw.{i}", c)
    return np.maximum(h, 0.0)


def _inc_block(P, b, hist_list_or_arr, t=None):
    """Inception 블록 한 위치/전체. 전체: arr (L, w) → (L, w)."""
    h = hist_list_or_arr
    outs = []
    for j, k in enumerate(INC_KS):
        hp = np.concatenate([np.zeros((k - 1, h.shape[1])), h], 0)
        outs.append(_conv_valid(P, f"br.{b}.{j}", hp))
    hp = np.concatenate([np.full((2, h.shape[1]), -np.inf), h], 0)
    mp = np.maximum(np.maximum(hp[:-2], hp[1:-1]), hp[2:])
    outs.append(_conv1x1(P, f"br.{b}.3", mp))
    return h + np.maximum(np.concatenate(outs, -1), 0.0)


# ------------------------------------------------------------------ 오프라인: 시퀀스 전체
def forward_full(net, x, s):
    """x: (L, 10), s: (L, S) float64 → 로짓 (L,)."""
    P, a = net["P"], net["arch"]
    L = x.shape[0]
    if a == "tcn":
        h = _tcn_body(P, np.concatenate([np.zeros((CTX, x.shape[1])), x], 0))
    elif a == "trf":
        # 학습·예측(ex4 train_dl_B.py)과 같게: 시퀀스 앞에 119분 0 입력 문맥을 붙이고 그 위치 출력은 버림
        # (문맥 없이 시퀀스만 넣으면 처음 119분 출력이 달라짐 — 0 입력 위치도 주의 대상이기 때문)
        h = _trf_body(P, np.concatenate([np.zeros((CTX, x.shape[1])), x], 0), net["cfg"])[CTX:]
    elif a in ("gru", "lstm"):
        u = np.maximum(_lin(P, "inp", x), 0.0); w = _width(net)
        hh = np.zeros(w); cc = np.zeros(w); h = np.zeros((L, w))
        for t in range(L):
            if a == "gru":
                hh = gru_step(P, "rnn.", u[t], hh)
            else:
                hh, cc = lstm_step(P, "rnn.", u[t], hh, cc)
            h[t] = hh
    elif a == "inc":
        z = _conv1x1(P, "inp", x)
        for b in range(2):
            z = _inc_block(P, b, z)
        w = _width(net); hh = np.zeros(w); h = np.zeros((L, w))
        for t in range(L):
            hh = gru_step(P, "rnn.", z[t], hh); h[t] = hh
    else:
        raise ValueError(a)
    assert h.shape[0] == L
    return _head(P, h, s)


# ------------------------------------------------------------------ 온라인: 1분씩
class _OnlineNet:
    def __init__(self, net):
        self.net = net; self.P = net["P"]; self.a = net["arch"]; w = _width(net)
        self.h = np.zeros(w); self.c = np.zeros(w)
        self.win = deque(maxlen=W)                # tcn·trf: 최근 120분 입력
        self.h0 = deque(maxlen=max(INC_KS)); self.h1 = deque(maxlen=max(INC_KS))
        self.feat = None                          # 현재 분 몸통 출력(머리 앞)

    def _inc_pos(self, b, hist):
        """Inception 블록 b 의 현재 위치(hist 의 마지막) 출력. hist: 최근 ≤19 위치(시작 전은 0 채움 / max-pool 은 제외)."""
        H = np.array(hist); P = self.P; outs = []
        for j, k in enumerate(INC_KS):
            v = H[-k:]
            if len(v) < k:
                v = np.concatenate([np.zeros((k - len(v), H.shape[1])), v], 0)
            outs.append(_conv_valid(P, f"br.{b}.{j}", v)[0])
        outs.append(_conv1x1(P, f"br.{b}.3", H[-3:].max(0)[None])[0])
        return H[-1] + np.maximum(np.concatenate(outs), 0.0)

    def step(self, x):
        P, a = self.P, self.a
        if a in ("tcn", "trf"):
            self.win.append(x); self.feat = None
        elif a in ("gru", "lstm"):
            u = np.maximum(_lin(P, "inp", x[None])[0], 0.0)
            if a == "gru":
                self.h = gru_step(P, "rnn.", u, self.h)
            else:
                self.h, self.c = lstm_step(P, "rnn.", u, self.h, self.c)
            self.feat = self.h
        else:
            self.h0.append(_conv1x1(P, "inp", x[None])[0])
            self.h1.append(self._inc_pos(0, self.h0))
            z = self._inc_pos(1, self.h1)
            self.h = gru_step(P, "rnn.", z, self.h); self.feat = self.h

    def out(self, s):
        P, a = self.P, self.a
        if self.feat is None:
            X = np.array(self.win)
            if len(X) < W:
                X = np.concatenate([np.zeros((W - len(X), X.shape[1])), X], 0)
            if a == "tcn":
                self.feat = _tcn_body(P, X)[-1]
            else:
                self.feat = _trf_body(P, X, self.net["cfg"])[-1]
        return float(_head(P, self.feat[None], s[None])[0])


class Online:
    """한 시퀀스(운행·채널)용. step(x_row: (10,) 표준화 float64) 를 매분 호출, out(s_row) 로 모델별 현재 분 로짓."""
    def __init__(self, nets):
        self.nets = [_OnlineNet(n) for n in nets]
        self.n = 0

    def step(self, x):
        x = np.asarray(x, np.float64)
        for o in self.nets:
            o.step(x)
        self.n += 1

    def logits(self, s):
        s = np.asarray(s, np.float64)
        return np.array([o.out(s) for o in self.nets])


# ------------------------------------------------------------------ 입력 만들기(학습 파이프라인 ex4/dlprep.make_inputs·train_dl_B.py 와 같은 식)
def raw_channels(T, lo, hi, oT=None, ocov=None, olo=None, ohi=None):
    """한 시퀀스의 원값 채널 (L, 10) float32. T: (L,) 온도(결측 nan). 다른 채널: oT (L,) 온도(nan 결측), ocov (L,) bool = 그 분이 다른 채널 격자 안,
    olo/ohi 다른 채널 허용 범위. 다른 채널 없으면 None."""
    T = np.asarray(T, float); L = len(T)
    obs = ~np.isnan(T)
    out = obs & ((T > hi) | (T < lo))
    up = np.where(obs, hi - T, 0.0); lw = np.where(obs, T - lo, 0.0)
    Tp = np.r_[np.nan, T[:-1]]; obsp = np.r_[False, obs[:-1]]
    d1m = obs & obsp
    d1 = np.where(d1m, T - np.where(d1m, Tp, 0.0), 0.0)
    if oT is None:
        o_up = np.zeros(L); o_out = np.zeros(L, bool); o_obs = np.zeros(L, bool); has_o = np.zeros(L, bool)
    else:
        oT = np.asarray(oT, float); ocov = np.asarray(ocov, bool)
        o_obs = ocov & ~np.isnan(oT)
        o_up = np.where(o_obs, ohi - np.where(o_obs, oT, 0.0), 0.0)
        o_out = o_obs & ((oT > ohi) | (oT < olo))
        has_o = np.maximum.accumulate(ocov) if L else ocov
    return np.stack([up, lw, obs, d1, d1m, out, o_up, o_out, o_obs, has_o], 1).astype(np.float32)


def norm_x(X, ch_stats):
    """dlprep.fold_norm 의 채널 부분과 같은 식(float32 배열 X, 통계 python float)."""
    Xn = X.copy()
    for name, mk in CONT.items():
        j = CH_NAMES.index(name); m = X[:, CH_NAMES.index(mk)] > 0
        mu, sd = ch_stats[name]
        Xn[:, j] = np.where(m, np.clip((X[:, j] - float(mu)) / float(sd), -8, 8), 0.0)
    return Xn.astype(np.float32)


def scalar_row(vals7, bcore, smu, ssd, nan_cols):
    """vals7 = (frozen, elapsed, out_frac_sofar, out_60, n_exc_sofar, since_out) 의 학습 캐시 값(float32 반올림),
    bcore = B_CORE 12개(float32 반올림, 결측 nan). → 표준화 스칼라 (S,) float32. train_dl_B.py 와 같은 식."""
    fr, el, of, o60, ne, so = [float(v) for v in vals7]
    S7 = np.array([fr, np.log1p(el), of, o60, np.log1p(ne), np.log1p(241.0 if np.isnan(so) else so), float(np.isnan(so))],
                  np.float64).astype(np.float32).astype(np.float64)
    BC = np.asarray(bcore, np.float64)
    Sraw = np.concatenate([S7, BC])
    Sn = np.nan_to_num((Sraw - np.asarray(smu)) / np.asarray(ssd), nan=0.0)
    IND = np.array([float(np.isnan(BC[B_CORE.index(c)])) for c in nan_cols], np.float32)
    return np.concatenate([Sn, IND]).astype(np.float32)
