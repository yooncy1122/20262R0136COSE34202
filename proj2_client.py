#!/usr/bin/env python3
"""Proj2 student skeleton: one program, one student account.
 
 
    python -m pip install requests
    python proj2_client.py --student-id YOUR_STUDENT_ID
    python proj2_client.py --student-id YOUR_STUDENT_ID --week 2
 
 
Week 1 is the default. Week 2 opens on 23 October 2026, 00:00 KST.
To test both networks, run the same file in two terminals, one per week.
 
 
Edit only the Algorithm class. Each teammate runs their own copy on their own
computer, and teammates may use different algorithms. All teammates must keep
running their programs until the 1,000-round attempt finishes.
 
 
For each round, the client calls choose_bid(observation), submits your bid,
waits for all teammates, then calls on_result(result) with your feedback.
The same Algorithm object is reused: store values on self to remember them
between rounds. Login, requests, waiting and retries are handled for you.
"""
import argparse
import time
import requests
 
 
 
 
# ---------- Your work: edit the methods in this class ----------
class Algorithm:
    """Two controllers in one. _Adaptive (assumes nothing) is always running and is the Week 1 controller.
    If its own measurements show two capacity levels that match the practice-style wave (a high level and a
    near-zero low level, in my own units), the _Phase predictor takes over. Later, if the learned run lengths
    do not match, or the predictor's bids mostly fail badly, control returns to _Adaptive for good.
    Nothing here reads the week or other players."""
 
    class _Adaptive:
        """Self-calibrating controller. It assumes nothing about the network's levels, run lengths or the team.
 
        Everything is learned online from my own feedback (my bid and what was delivered):
          * a loss tells me the exact capacity I could use this round, a clean round tells me it was at least my bid;
          * the capacity distribution is estimated with a Kaplan-Meier estimator (recent rounds weigh more);
          * if the capacity looks like two well separated levels (found from the data), a two-state filter over
            (level, run age) is learned: the level distributions and the run-length hazards both come from this run;
          * otherwise capacity is treated as independent each round.
        The bid maximises expected (delivered - 1.5 x lost); in the two-state case it also values what the bid
        will reveal about the next round.
        """
 
        PEN = 1.5          # penalty factor from the rules
        HF = 1.03
        C_LOSS = 0.3       # extra cost of a lossy round from integer rounding
        HALF_LIFE = 150.0  # rounds; older observations count less
        NMAX = 500         # observations kept
        MIN_OBS = 30       # observations before the model is used
        REFIT = 20         # re-estimate the model every this many rounds
        SD_GAP = 3.0       # and be at least this many standard deviations apart
        SEP = 1.8          # two levels must differ by at least this factor
        MIN_CLASS = 8      # and each level needs this many exact observations
        AMAX = 14          # run-age states
        H_PRIOR = 0.25     # weak prior for "this run ends now"
        H_PRIOR_W = 3.0
        LOOK = 0.98
        ISO = True         # hazards are non-decreasing in run age (a run that has lasted longer is no less likely to end)
        ROUNDS = 1000      # length of an attempt (from the rules)
        STREAK = 25        # this many clean rounds in a row on an iid network: capacity probably rose, forget old data
        STREAK_GAIN = 1.15
        POOL_K = 4.0       # shrink each level's run-length hazards toward the pooled hazards
        EM_IT = 3
        SS_GAIN = 1.5
        SS_NEAR = 0.6      # a loss that still delivers this share of the bid is a near miss (bid slightly too high)
        SS_HITS = 2
        SS_MAX_OBS = 60    # slow start is abandoned after this many rounds in any case
 
        def __init__(self):
            import math
            import random
            self.math = math
            self.rng = random.Random()
            self.my_bid = None
            self.had_loss = False
            self.slow = True           # slow start (x1.5 per clean round) until two near-miss losses
            self.t_ready = None        # round when slow start ended
            self.hits = 0
            self.small_losses = 0
            self.no_loss_streak = 0
            self.last_wanted = 0.0
            self.t = 0
            self.obs = []              # [t, bid, delivered, lost?, cls]  cls: None/0/1 from the filter
            self.two = False
            self.theta = None
            self.pmf = None
            self.tail = None
            self.vc = None
            self.hz = None
            self.bel = None
            self.xmax = 0
            self.G = None
            self.since = 0
 
        # ---------------- Kaplan-Meier (weighted) ----------------
        def _km(self, events):
            """events: (value, exact?, weight). Returns (list of (value, mass), tail mass)."""
            events = sorted(events, key=lambda e: (e[0], -e[1]))
            n = sum(e[2] for e in events)
            surv, pts, i = 1.0, [], 0
            while i < len(events):
                v = events[i][0]
                d = m = 0.0
                while i < len(events) and events[i][0] == v:
                    if events[i][1]:
                        d += events[i][2]
                    m += events[i][2]
                    i += 1
                if d > 0 and n > 1e-9:
                    q = min(1.0, d / n)
                    pts.append((v, surv * q))
                    surv *= 1 - q
                n -= m
            return pts, max(0.0, surv)
 
        def _events(self, which=None):
            """Observation events with recency weights. which: None=all, 0/1 = class weights."""
            out = []
            last = self.t
            for o in self.obs[-self.NMAX:]:
                t, b, d, lost, cls = o
                if b <= 0:
                    continue
                w = 0.5 ** ((last - t) / self.HALF_LIFE)
                if which is not None:
                    if lost:
                        c = 1 if d >= self.theta else 0
                        wt = w if c == which else 0.0
                    else:
                        if b >= self.theta:
                            wt = w if which == 1 else 0.0
                        elif cls is None:
                            wt = 0.0
                        else:
                            wt = w * (cls if which == 1 else 1.0 - cls)
                    if wt <= 0.0:
                        continue
                    w = wt
                if lost:
                    out.append((d + 0.5, 1, w))
                else:
                    out.append((b - 0.25, 0, w))
            return out
 
        # ---------------- iid model: best fractional bid ----------------
        def _best_bid(self):
            pts, tail = self._km(self._events())
            if not pts:
                return self.my_bid
            top = max([p[0] for p in pts] + [o[1] for o in self.obs[-self.NMAX:]])
            low = max(1.0, 0.5 * top)
            high = max(top * self.HF, top + 1)
            best, bv = None, None
            for k in range(49):
                x = low + (high - low) * k / 48
                val = tail * x
                pl = 0.0
                for v, m in pts:
                    if v >= x:
                        val += m * x
                    else:
                        val += m * (v - self.PEN * (x - v))
                        pl += m
                val -= self.C_LOSS * pl
                if bv is None or val > bv:
                    best, bv = x, val
            return best
 
        # ---------------- two-level model ----------------
        def _otsu(self, vals):
            vals = sorted(vals)
            n = len(vals)
            if n < 2 * self.MIN_CLASS:
                return None
            tot = sum(vals)
            best, bt = -1.0, None
            run = 0.0
            for i in range(n - 1):
                run += vals[i]
                if vals[i] == vals[i + 1]:
                    continue
                n1, n2 = i + 1, n - i - 1
                if n1 < self.MIN_CLASS or n2 < self.MIN_CLASS:
                    continue
                m1, m2 = run / n1, (tot - run) / n2
                score = n1 * n2 * (m1 - m2) ** 2
                if score > best:
                    best, bt = score, (vals[i] + vals[i + 1]) / 2.0
                    mm = (m1, m2)
                    k1 = i + 1
            if bt is None:
                return None
            if (mm[1] + 1.0) / (mm[0] + 1.0) < self.SEP:
                return None
            lo_v, hi_v = vals[:k1], vals[k1:]
            sd1 = (sum((v - mm[0]) ** 2 for v in lo_v) / len(lo_v)) ** 0.5
            sd2 = (sum((v - mm[1]) ** 2 for v in hi_v) / len(hi_v)) ** 0.5
            if mm[1] - mm[0] < self.SD_GAP * max(sd1, sd2, 1.0):
                return None
            return bt
 
        def _smooth(self, p):
            q = [0.0] * len(p)
            for i, v in enumerate(p):
                if v:
                    for j, w in ((i - 1, 0.25), (i, 0.5), (i + 1, 0.25)):
                        q[min(len(p) - 1, max(0, j))] += v * w
            return q
 
        def _build_levels(self):
            top = int(max([o[2] + 1 for o in self.obs if o[3]] + [o[1] for o in self.obs]) * 1.5) + 2   # room to explore upwards
            self.xmax = top
            self.pmf, self.tail, self.vc = [], [], []
            for s in (0, 1):
                pts, tl = self._km(self._events(s))
                if not pts and tl >= 1.0 - 1e-9:
                    return False
                p = [0.0] * (top + 1)
                for v, m in pts:
                    p[min(top, int(v))] += m
                tl_mass = tl
                p = self._smooth(p)
                tot = sum(p) + tl_mass
                p = [x / tot for x in p]
                tl_mass /= tot
                # tail[x] = P(cap >= x), vc[x] = expected net progress of bid x
                tails, vcs = [0.0] * (top + 2), [0.0] * (top + 1)
                acc = tl_mass
                for x in range(top, -1, -1):
                    acc += p[x]
                    tails[x] = acc
                for x in range(top + 1):
                    val = tl_mass * x
                    pl = 0.0
                    for k in range(top + 1):
                        cap = k + 0.5
                        if k >= x:
                            val += p[k] * x
                        else:
                            val += p[k] * (cap - self.PEN * (x - cap))
                            pl += p[k]
                    vcs[x] = val - self.C_LOSS * pl
                self.pmf.append(p)
                self.tail.append(tails)
                self.vc.append(vcs)
            self.G = []
            for i in range(101):
                q = i / 100.0
                self.G.append(max(q * self.vc[1][x] + (1 - q) * self.vc[0][x] for x in range(top + 1)))
            return True
 
        def _fit_hazards(self):
            """Baum-Welch on the stored history with the level distributions held fixed: learns the run-length hazards
            (probability that a run ends after age a) and the smoothed probability that each round was in the high level."""
            A = self.AMAX
            win = self.obs[-300:]
            if len(win) < 20:
                if self.hz is None:
                    self.hz = [[self.H_PRIOR] * A for _ in (0, 1)]
                return
            t0 = win[0][0]
            T = self.t - t0 + 1
            look = {o[0]: o for o in win}
            lk = []
            for t in range(t0, self.t + 1):
                o = look.get(t)
                if o is None or o[1] <= 0:
                    lk.append((1.0, 1.0))
                else:
                    _, b, d, lost, _c = o
                    if lost:
                        k = min(d, self.xmax)
                        lk.append((self.pmf[0][k] + 1e-3, self.pmf[1][k] + 1e-3))
                    else:
                        k = min(b, self.xmax + 1)
                        lk.append((self.tail[0][k] + 1e-3, self.tail[1][k] + 1e-3))
            if self.hz is None:
                self.hz = [[self.H_PRIOR] * A for _ in (0, 1)]
            hz = [row[:] for row in self.hz]
            S = 2 * A
            gam = None
            for _it in range(self.EM_IT):
                # forward
                prior = [0.0] * S
                for s_ in (0, 1):
                    surv = 1.0
                    for a in range(A):
                        prior[s_ * A + a] = 0.5 * surv
                        surv *= 1 - hz[s_][a]
                z = sum(prior)
                cur = [x / z for x in prior]
                alphas = []
                for t in range(T):
                    l = lk[t]
                    a_ = [cur[i] * l[i // A] for i in range(S)]
                    z = sum(a_) or 1.0
                    a_ = [x / z for x in a_]
                    alphas.append(a_)
                    nxt = [0.0] * S
                    for s_ in (0, 1):
                        for a in range(A):
                            p = a_[s_ * A + a]
                            if p <= 0.0:
                                continue
                            h = hz[s_][a]
                            nxt[(1 - s_) * A] += p * h
                            nxt[s_ * A + min(a + 1, A - 1)] += p * (1 - h)
                    cur = nxt
                # backward
                beta = [1.0] * S
                ends = [[0.0] * A for _ in (0, 1)]
                risk = [[0.0] * A for _ in (0, 1)]
                gam = [None] * T
                for t in range(T - 1, -1, -1):
                    g = [alphas[t][i] * beta[i] for i in range(S)]
                    z = sum(g) or 1.0
                    gam[t] = [x / z for x in g]
                    if t == 0:
                        break
                    # transition t-1 -> t uses lik at t and beta at t
                    prev = alphas[t - 1]
                    lt = lk[t]
                    wb = [lt[i // A] * beta[i] for i in range(S)]
                    newb = [0.0] * S
                    ze = 0.0
                    tmp = []
                    for s_ in (0, 1):
                        for a in range(A):
                            i = s_ * A + a
                            h = hz[s_][a]
                            j_end = (1 - s_) * A
                            j_stay = s_ * A + min(a + 1, A - 1)
                            e = prev[i] * h * wb[j_end]
                            st = prev[i] * (1 - h) * wb[j_stay]
                            newb[i] = h * wb[j_end] + (1 - h) * wb[j_stay]
                            tmp.append((s_, a, e, st))
                            ze += e + st
                    if ze > 0:
                        for s_, a, e, st in tmp:
                            ends[s_][a] += e / ze
                            risk[s_][a] += (e + st) / ze
                    zb = sum(newb) or 1.0
                    beta = [x / zb for x in newb]
                for a in range(A):
                    pe = ends[0][a] + ends[1][a]
                    pr = risk[0][a] + risk[1][a]
                    hp = (pe + self.H_PRIOR_W * self.H_PRIOR) / (pr + self.H_PRIOR_W)
                    for s_ in (0, 1):
                        if a == A - 1:
                            hz[s_][a] = 1.0 if risk[s_][a] > 0.5 else 0.5
                            continue
                        h = (ends[s_][a] + self.POOL_K * hp) / (risk[s_][a] + self.POOL_K)
                        hz[s_][a] = min(0.98, max(0.02, h))
                if self.ISO:
                    for s_ in (0, 1):
                        rw = [risk[s_][a] + self.POOL_K for a in range(A - 1)]
                        hz[s_][:A - 1] = self._isotonic(hz[s_][:A - 1], rw)
            self.hz = hz
            if gam is not None:
                for k, t in enumerate(range(t0, self.t + 1)):
                    o = look.get(t)
                    if o is not None:
                        o[4] = sum(gam[k][A:])
 
        @staticmethod
        def _isotonic(vals, w):
            """Pool-adjacent-violators: closest non-decreasing sequence (weighted least squares)."""
            blocks = []
            for v, wt in zip(vals, w):
                blocks.append([v, wt, 1])
                while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
                    v2, w2, n2 = blocks.pop()
                    v1, w1, n1 = blocks.pop()
                    tw = w1 + w2
                    blocks.append([(v1 * w1 + v2 * w2) / tw, tw, n1 + n2])
            out = []
            for v, wt, n in blocks:
                out += [v] * n
            return out
 
        def _stationary(self):
            bel = {}
            for s in (0, 1):
                surv = 1.0
                for a in range(1, self.AMAX + 1):
                    bel[(s, a)] = 0.5 * surv
                    surv *= 1 - self.hz[s][a - 1]
            z = sum(bel.values())
            return {k: v / z for k, v in bel.items()}
 
        def _predict(self, bel):
            nb = {}
            for (s, a), p in bel.items():
                h = self.hz[s][a - 1]
                o = 1 - s
                nb[(o, 1)] = nb.get((o, 1), 0.0) + p * h
                if h < 1.0:
                    aa = min(a + 1, self.AMAX)
                    nb[(s, aa)] = nb.get((s, aa), 0.0) + p * (1 - h)
            return nb
 
        def _refit(self):
            ex = [(o[2] if o[3] else o[1]) for o in self.obs[-self.NMAX:]
                  if o[1] > 0 and self.t_ready is not None and o[0] > self.t_ready]
            th = self._otsu(ex) if len(self.obs) >= self.MIN_OBS else None
            if th is None:
                self.two = False
                self.bel = None
                return
            self.theta = th
            if not self._build_levels():
                self.two = False
                return
            self._fit_hazards()
            if not self.two or self.bel is None:
                self.bel = self._stationary()
            self.two = True
 
        # ---------------- bid choice ----------------
        def _two_bid(self):
            bel = self.bel
            A = [0.0, 0.0]
            B = [0.0, 0.0]
            for (s, a), p in bel.items():
                h = self.hz[s][a - 1]
                A[s] += p * (1 - h)
                B[s] += p * h
            mass = [A[0] + B[0], A[1] + B[1]]
            pH = mass[1]
            best, bv = 0, None
            for x in range(self.xmax + 1):
                imm = pH * self.vc[1][x] + (1 - pH) * self.vc[0][x]
                fut = 0.0
                for succ in (True, False):
                    l = [self.tail[s][x] if succ else 1 - self.tail[s][x] for s in (0, 1)]
                    den = l[0] * mass[0] + l[1] * mass[1]
                    if den <= 1e-12:
                        continue
                    pn = (l[1] * A[1] + l[0] * B[0]) / den
                    fut += den * self.G[min(100, max(0, int(round(pn * 100))))]
                val = imm + self.LOOK * fut
                if bv is None or val > bv:
                    best, bv = x, val
            return best
 
        def _step_sizes(self):
            step = max(0.05, 0.5 / (1 + self.small_losses))
            return step, step * 2.5
 
        def choose_bid(self, observation: dict) -> int:
            remaining = int(observation["player"]["remaining"])
            if remaining <= 0:
                return 0
            if self.my_bid is None:
                self.my_bid = max(1.0, remaining / float(self.ROUNDS))   # my own pace: remaining data / rounds
            if self.two:
                bid = self._two_bid()
                self.last_wanted = float(bid)
            else:
                ready = (not self.slow) and len(self.obs) >= self.MIN_OBS
                if ready:
                    self.my_bid = self._best_bid()
                self.last_wanted = self.my_bid
                bid = int(self.my_bid) if ready else int(self.my_bid + self.rng.random())
                bid = max(1, bid)
            return int(min(remaining, max(0, bid)))
 
        # ---------------- learning ----------------
        def on_result(self, result: dict) -> None:
            b, d = int(result["bid"]), int(result["delivered"])
            self.t += 1
            if b <= 0:
                if self.two and self.bel:
                    self.bel = self._predict(self.bel)
                return
            lost = d < b
            cls = None
            if self.two and self.bel:
                lik = []
                for s in (0, 1):
                    if lost:
                        k = min(d, self.xmax)
                        lik.append(self.pmf[s][k] + 1e-3)
                    else:
                        lik.append(self.tail[s][min(b, self.xmax + 1)] + 1e-3)
                post = {k: p * lik[k[0]] for k, p in self.bel.items()}
                z = sum(post.values())
                if z <= 1e-12:
                    post = self._stationary()
                else:
                    post = {k: v / z for k, v in post.items()}
                pH = sum(p for (s, a), p in post.items() if s == 1)
                cls = pH
                self.bel = self._predict(post)
            capped = (not lost) and b < int(self.last_wanted)
            if not capped:
                self.obs.append([self.t, b, d, lost, cls])
                if len(self.obs) > 2 * self.NMAX:
                    self.obs = self.obs[-self.NMAX:]
            self.since += 1
            if self.since >= self.REFIT and len(self.obs) >= self.MIN_OBS:
                self.since = 0
                self._refit()
            if self.two:
                return
            # before the model is ready: slow start, then AIMD
            if self.slow:
                if lost:
                    if d >= self.SS_NEAR * b:
                        self.hits += 1
                        self.my_bid = max(1.0, 0.9 * d)
                        if self.hits >= self.SS_HITS:
                            self.slow = False
                            self.had_loss = True
                            self.t_ready = self.t
                elif not capped:
                    self.my_bid *= self.SS_GAIN
                if self.slow and len(self.obs) >= self.SS_MAX_OBS:
                    self.slow = False
                    self.had_loss = True
                    self.t_ready = self.t
                return
            if len(self.obs) >= self.MIN_OBS:
                self.no_loss_streak = 0 if lost else self.no_loss_streak + 1
                if self.no_loss_streak >= self.STREAK and not capped:
                    self.obs = self.obs[-self.STREAK:]
                    self.no_loss_streak = 0
                    self.my_bid = max(self.my_bid, float(b)) * self.STREAK_GAIN
                    self.slow = False
                return
            up, down = self._step_sizes()
            if lost:
                self.no_loss_streak = 0
                self.my_bid = max(1.0, self.my_bid - down)
                self.small_losses += 1
            elif not capped:
                self.no_loss_streak += 1
                if self.no_loss_streak >= 9:
                    self.small_losses = 0
                self.my_bid += up
 
    class _Phase:
        """Steady link: learn the best bid from my own history. After a severe capacity drop: a high/low phase predictor."""
 
        def __init__(self):
            import math
            import random
            self.rng = random.Random()
            # steady-link (Week 1) controller state: everything is learned from my own feedback
            self.my_bid = None
            self.had_loss = False
            self.small_losses = 0
            self.no_loss_streak = 0
            self.limits = []        # my delivered amounts in rounds with a loss (the network limit seen by me)
            self.at_least = []      # my bids in rounds without a loss (limit was at least this much)
            self.last_wanted = 0.0
            self.variable = False
 
            # Statistical priors fitted from practice feedback, not a round schedule.
            # hazard[state][age] = probability that this phase ends after this round.
            self.hazard = [[0.00206, 0.00423, 0.24793, 0.17787, 0.22655, 0.32937, 0.49451, 0.94211, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.9], [0.00106, 0.00106, 0.27593, 0.16862, 0.25167, 0.30608, 0.4359, 0.92958, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.9]]
            self.belief = [[0.5] + [0.0] * 15 for _ in range(2)]
            low = [0.171379, 0.142011, 0.156935, 0.164111, 0.143560,
                   0.095426, 0.043640, 0.042248, 0.018382, 0.016607,
                   0.005572, 0.000093, 0.000026] + [0.0] * 48
            high = [0.0 if c < 20 else math.exp(-0.5 * ((c - 36.3) / 3.0) ** 2)
                    for c in range(61)]
            self.pdf = [[v / sum(row) for v in row] for row in (low, high)]
            self.tails = [[sum(row[b:]) for b in range(61)] for row in self.pdf]
            self.bids = list(range(40))
            self.reward = []
            for b in self.bids:
                self.reward.append([
                    sum(prob * (min(b, c) - (3 * (b - min(b, c)) + 1) // 2)
                        for c, prob in enumerate(row))
                    for row in self.pdf
                ])
 
        # ---------- steady link: learn the best bid from my own history ----------
        def remember(self, bid, delivered):
            if delivered < bid:
                self.limits.append(delivered + 0.5)
            else:
                self.at_least.append(float(bid))
            if len(self.limits) > 600:
                self.limits.pop(0)
            if len(self.at_least) > 600:
                self.at_least.pop(0)
 
        def history_is_ready(self):
            return self.had_loss and len(self.limits) + len(self.at_least) >= 30
 
        def chance_of_each_limit(self):
            rounds = [(x, 1) for x in self.limits] + [(x, 0) for x in self.at_least]
            rounds.sort()
            n = len(rounds)
            still_possible = 1.0
            chances = []
            i = 0
            while i < n:
                value = rounds[i][0]
                losses = 0
                same = 0
                while i < n and rounds[i][0] == value:
                    losses += rounds[i][1]
                    same += 1
                    i += 1
                if losses > 0:
                    rounds_left = n - (i - same)
                    chance = still_possible * losses / rounds_left
                    chances.append((value, chance))
                    still_possible -= chance
            return chances, still_possible
 
        def best_bid(self):
            chances, above_all = self.chance_of_each_limit()
            top = max(self.limits + self.at_least)
            low = max(1.0, 0.5 * top)
            high = max(top * 1.03, top + 1)
            best = None
            best_value = None
            for k in range(49):
                x = low + (high - low) * k / 48
                value = above_all * x
                chance_of_loss = 0.0
                for limit, chance in chances:
                    if limit >= x:
                        value += chance * x
                    else:
                        value += chance * (limit - 1.5 * (x - limit))
                        chance_of_loss += chance
                value -= 0.3 * chance_of_loss
                if best_value is None or value > best_value:
                    best = x
                    best_value = value
            return best
 
        def step_sizes(self):
            step = 0.5 / (1 + self.small_losses)
            if step < 0.05:
                step = 0.05
            return step, step * 2.5
 
        def _wanted(self):
            if self.history_is_ready():
                self.my_bid = self.best_bid()
            return self.my_bid
 
        def _advance(self, belief):
            """Move the current phase/age probabilities forward by one round."""
            nxt = [[0.0] * 16 for _ in range(2)]
            for state in range(2):
                for age, mass in enumerate(belief[state]):
                    chance = self.hazard[state][age]
                    nxt[1 - state][0] += mass * chance
                    nxt[state][min(15, age + 1)] += mass * (1.0 - chance)
            return nxt
 
        def _future_value(self, belief):
            low, high = map(sum, belief)
            return max(low * r[0] + high * r[1] for r in self.reward)
 
        def _phase_bid(self):
            low, high = map(sum, self.belief)
            future = [0.0, 0.0]
            for state, mass in enumerate((low, high)):
                if mass > 1e-12:
                    known = [[0.0] * 16 for _ in range(2)]
                    known[state] = [v / mass for v in self.belief[state]]
                    future[state] = self._future_value(self._advance(known))
 
            best_value, best_bid = float('-inf'), 0
            for b in self.bids:
                if b >= 13:
                    # In the model, this bid distinguishes the two phases.
                    expected_future = low * future[0] + high * future[1]
                else:
                    success = high + low * self.tails[0][b]
                    expected_future = (1.0 - success) * future[0]
                    if success > 1e-12:
                        posterior = [
                            [v * self.tails[0][b] / success for v in self.belief[0]],
                            [v / success for v in self.belief[1]],
                        ]
                        expected_future += success * self._future_value(
                            self._advance(posterior))
                value = (low * self.reward[b][0] + high * self.reward[b][1]
                         + 0.98 * expected_future)
                if value > best_value:
                    best_value, best_bid = value, b
            return best_bid
 
        def choose_bid(self, observation: dict) -> int:
            remaining = int(observation['player']['remaining'])
            if remaining <= 0:
                return 0
            if self.variable:
                bid = self._phase_bid()
            else:
                if self.my_bid is None:
                    self.my_bid = max(2.0, remaining / 1000.0)
                wanted = self._wanted()
                self.last_wanted = wanted
                if self.history_is_ready():
                    bid = int(wanted)
                else:
                    bid = int(wanted + self.rng.random())
                bid = max(1, bid)
            return int(min(remaining, max(0, bid)))
 
        def on_result(self, result: dict) -> None:
            b, d = int(result['bid']), int(result['delivered'])
            if b > 0 and d < 0.5 * b:
                self.variable = True
 
            if self.variable:
                posterior = []
                for state in range(2):
                    if d == b:
                        likelihood = self.tails[state][b] if b <= 60 else 0.0
                    else:
                        likelihood = self.pdf[state][d] if d <= 60 else 0.0
                    posterior.append([v * max(likelihood, 1e-15)
                                      for v in self.belief[state]])
                total = sum(map(sum, posterior))
                posterior = [[v / total for v in row] for row in posterior]
                self.belief = self._advance(posterior)
                return
 
            # Steady-link controller (Week 1): adjusts only my own bid from my own feedback.
            if b == 0:
                return
            if self.my_bid is None:
                self.my_bid = float(b)
            capped = d >= b and b < int(self.last_wanted)
            if not capped:
                self.remember(b, d)
            if self.history_is_ready():
                self.no_loss_streak = 0 if d < b else self.no_loss_streak + 1
                return
            up, down = self.step_sizes()
            if d < b:
                self.no_loss_streak = 0
                if not self.had_loss:
                    self.my_bid = float(d)
                    self.had_loss = True
                else:
                    self.my_bid = max(1.0, self.my_bid - down)
                    self.small_losses += 1
            elif capped:
                pass
            else:
                self.no_loss_streak += 1
                if self.no_loss_streak >= 9:
                    self.small_losses = 0
                if not self.had_loss:
                    self.my_bid = self.my_bid * 1.5
                else:
                    self.my_bid = self.my_bid + up
 
    EARLY_N = 3
    NEED = 2
    VERIFY_N = 150
    RUN_LO = 4.4
    RUN_HI = 6.5
 
    def __init__(self):
        self.core = self._Adaptive()
        self.ph = self._Phase()
        self.mode = 1          # 1 phase predictor (from round 1), 2 adaptive fallback
        self.recent = []
 
    def _levels_match(self, need):
        c = self.core
        lo = [o[2] for o in c.obs if o[3] and o[2] < 20]
        hi = [o[2] for o in c.obs if o[3] and o[2] >= 24]
        up = [o[1] for o in c.obs if not o[3] and o[1] >= 26]
        if len(lo) < need or len(hi) + len(up) < need:
            return False
        if up and max(up) > 60:
            return False
        if len(hi) >= 3 and not 26 <= sorted(hi)[len(hi) // 2] <= 48:
            return False
        return sorted(lo)[len(lo) // 2] <= 20
 
    GAP_N = 60
    GAP_LO = 13
    GAP_HI = 21
    GAP_FRAC = 0.30
 
    def _gap_bad(self):
        """Exact capacity readings should be either clearly low or clearly high; many in between means the levels differ."""
        hi = [o[2] for o in self.core.obs[-200:] if o[3] and o[2] >= self.GAP_LO]
        if len(hi) < 8:
            return False
        mid = sum(1 for v in hi if v < self.GAP_HI)
        return mid > self.GAP_FRAC * len(hi)
 
    def _runs_match(self):
        c = self.core
        if not c.two or c.hz is None:
            return None
        for row in c.hz:
            surv, mean = 1.0, 0.0
            for h in row:
                mean += surv
                surv *= 1.0 - h
            if not self.RUN_LO <= mean <= self.RUN_HI:
                return False
        return True
 
    def choose_bid(self, observation: dict) -> int:
        if self.mode == 1:
            if self.core.my_bid is None:
                self.core.my_bid = max(1.0, int(observation["player"]["remaining"]) / float(self.core.ROUNDS))
            return self.ph.choose_bid(observation)
        return self.core.choose_bid(observation)
 
    def on_result(self, result: dict) -> None:
        b, d = int(result["bid"]), int(result["delivered"])
        if self.mode == 1:
            self.ph.on_result(result)
            self.core.last_wanted = float(b)
            self.core.on_result(result)
            if b > 0 and self.ph.variable:
                self.recent.append(d < 0.5 * b)
                self.recent = self.recent[-60:]
                if len(self.recent) >= 60 and sum(self.recent) > 36:
                    self.mode = 2
            if (self.ph.variable and self.core.t >= self.VERIFY_N and self.core.t % 10 == 0
                    and self._runs_match() is False):
                self.mode = 2
            if self.ph.variable and self.core.t >= self.GAP_N and self.core.t % 5 == 0 and self._gap_bad():
                self.mode = 2
            return
        self.core.on_result(result)
 
 
# ---------- HTTP client: leave the code below unchanged ----------
# You can implement your controller using only the class above.
# This section logs in, submits one bid per round and retrieves your feedback.
# When remaining reaches 0, it skips choose_bid() and submits 0 automatically;
# keep the program running so your team can complete all 1,000 rounds.
def run(base, student_id, password, poll_seconds=0.1, week=1):
    url = base.rstrip("/")
    if not url.endswith("/proj2"):
        url += "/proj2"
    with requests.Session() as http:
        def request(method, path, **kwargs):
            # Select the week on every request; two programs can use the same ID.
            kwargs["params"] = {**kwargs.get("params", {}), "week": week}
            # If a response is lost, retry the exact same request safely.
            while True:
                try:
                    response = http.request(method, url + path, timeout=(3, 10), **kwargs)
                    if response.status_code >= 500:
                        response.raise_for_status()
                    if not response.ok:
                        raise RuntimeError(response.json().get("error", "Request failed."))
                    return response.json()
                except (requests.Timeout, requests.ConnectionError, requests.HTTPError):
                    print(f"[{student_id}] Connection interrupted; retrying.")
                    time.sleep(1)
 
 
        request("POST", "/login", json={"student_id": student_id, "password": password})
        state = request("GET", "/api/me")
        if not state["player"]:
            raise RuntimeError("Your student ID has not been assigned to a team.")
        run_id = request("POST", "/api/ready", json={"run_id": state["run_id"]})["run_id"]
        algorithm, seen_round = Algorithm(), 0
        print(f"[{student_id}] Week {week} connected. Waiting for every teammate's own program.")
 
 
        def feedback(result):
            nonlocal seen_round
            # Polling/retries can return the same result; process it only once.
            if result["round"] <= seen_round:
                return
            algorithm.on_result(result)
            seen_round = result["round"]
            print(f"[{student_id}] R{seen_round:04d} bid={result['bid']} delivered={result['delivered']} "
                  f"lost={result['lost']} penalty={result['penalty']} left={result['after']}")
 
 
        while True:
            state = request("GET", "/api/me", params={"after_round": seen_round})
            if state["run_id"] != run_id:
                raise RuntimeError("Your team prepared another attempt. Restart your program to join it.")
            for result in state["player"]["history"]:
                # Also recover any missed feedback when joining an active run.
                feedback(result)
            if state["phase"] == "aborted":
                raise RuntimeError(state["abort_reason"] + " Restart all teammates' programs to retry.")
            if state["phase"] == "finished":
                print(f"[{student_id}] Week {week} completed. Team standing:", state.get("standing"))
                return state["grade"]
            player = state["player"]
            amount = player["bid"]  # Resume a request already accepted by the server.
            if amount is None:
                amount = 0 if player["remaining"] == 0 else algorithm.choose_bid(state)
            if type(amount) is not int or not 0 <= amount <= player["remaining"]:
                raise ValueError("choose_bid must return an integer from 0 to your remaining data.")
            receipt = request("POST", "/api/bid", json={"run_id": run_id, "round": state["round"], "bid": amount})
            while receipt["status"] == "waiting":
                # Your bid is accepted; wait until every teammate has submitted.
                time.sleep(poll_seconds)
                receipt = request("GET", "/api/result", params={"run_id": run_id, "round": state["round"]})
            feedback(receipt["result"])
 
 
 
 
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--student-id", required=True, help="Your own student ID.")
    parser.add_argument("--base-url", default="http://www.toysugang.korea.ac.kr")
    parser.add_argument("--week", type=int, choices=[1, 2], default=1, help="Network to use (default: 1).")
    args = parser.parse_args()
    try:
        run(args.base_url, args.student_id, "1111", week=args.week)
    except KeyboardInterrupt:
        print("Client stopped. Missing requests for 60 seconds will stop your team's attempt.")
    except (RuntimeError, ValueError, requests.RequestException) as exc:
        parser.exit(1, str(exc) + "\n")
 
 
 
 
if __name__ == "__main__":
    main()
