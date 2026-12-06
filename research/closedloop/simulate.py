"""Trace-driven closed-loop simulation of SilentAssist (KG intent inference + ErrP rollback).

One simulated session = ``n_goals`` home-control goals for one BCI IV-2a subject paired with one
BNCI 013-2015 ErrP subject. Per goal:

1. The user's goal g* is drawn from P_true = (1 - lam) * habit + lam * uniform, both restricted to
   feasible goals. ``habit`` is a Zipf(1) preference over a per-subject random order of the goals.
   lam = 1 means the KG's habit knowledge is useless (only feasibility and room remain).
2. From the hub (S2, focus 0) the user imagines the shortest-path token toward g* (homeui.OPT).
3. EVIDENCE IS REAL: the decoder posterior for that token is a real, calibrated session-E posterior
   of a trial whose true class is that token's MI class (cycled through the 72 trials per class).
4. The system decides a token, the UI responds, and in ErrP conditions an ErrP decision follows,
   drawn with the subject's REAL cross-session TPR/FPR (errp.py). A detection undoes the step
   (including the README rollback of an executed action).
5. The goal ends when g* has been executed and not rolled back, or after ``max_trials`` MI trials.

Conditions (cumulative ablation of the SilentAssist-CL architecture):
  C0  decoder only: argmax of the MI posterior. This is the paper's setting (no KG, no ErrP).
  C1  + Bayesian intent inference with a uniform goal prior (sequential evidence, no KG).
  C2  + KG goal prior (kgprior.kg_prior: feasibility, room, KG-recorded history).
  C3  decoder + ErrP rollback (undo only).
  C4  decoder + ErrP rollback + immediate second-best re-decision (the fallback of Perrin et al.
      2012, doi:10.1155/2012/578295; Ferrez & Millan 2008 instead cancelled the MI decision).
  C5  full SilentAssist-CL: KG prior + ErrP evidence in the belief + rollback + re-decision.

Bayesian intent inference: a belief b(g) over goals is kept during a goal episode. The token
prior is p(k) = sum_g b(g) [OPT(s, g) = k], floored as (1 - eps) p + eps/4; the decision is
argmax_k p_MI(k | x) p(k); the MI evidence then updates b(g) *= p_MI(OPT(s, g) | x), and an ErrP
outcome updates b(g) *= TPR or FPR (or 1 - TPR, 1 - FPR) depending on whether OPT(s, g) differs
from the token that was applied.
"""
import numpy as np

from . import homeui as H
from .kgprior import kg_prior, uniform_prior

CONDITIONS = {
    "C0": dict(label="Decoder only (open loop; paper setting)", bayes=False, kg=False, errp=False, redecide=False),
    "C1": dict(label="+ Bayesian intent inference (no KG)", bayes=True, kg=False, errp=False, redecide=False),
    "C2": dict(label="+ KG goal prior", bayes=True, kg=True, errp=False, redecide=False),
    "C3": dict(label="Decoder + ErrP rollback", bayes=False, kg=False, errp=True, redecide=False),
    "C4": dict(label="Decoder + ErrP rollback + 2nd-best", bayes=False, kg=False, errp=True, redecide=True),
    "C5": dict(label="Full SilentAssist-CL (KG + ErrP)", bayes=True, kg=True, errp=True, redecide=True),
}
# Goals whose no-op state means "target reached" (absolute set-points). Toggles and relative
# commands (power, temp +/-, channel +/-, volume +/-) are not.
_RELATIVE = ("power", "tempDown", "tempUp", "chDown", "chUp", "volDown", "volUp")
ABSOLUTE = np.array([g["id"].split(".", 1)[1] not in _RELATIVE for g in H.GOALS])


def habit(subject, zipf=1.0):
    r = np.random.default_rng(1000 + subject).permutation(H.G)
    w = 1.0 / (np.arange(1, H.G + 1) ** zipf)
    h = np.empty(H.G)
    h[r] = w
    return h / h.sum()


class Pools:
    """Per-class cycling pools of real calibrated posteriors (one subject)."""

    def __init__(self, P, y, rng):
        self.P, self.rng = P, rng
        self.idx = {k: np.flatnonzero(y == k) for k in range(4)}
        self.order = {k: rng.permutation(self.idx[k]) for k in range(4)}
        self.ptr = {k: 0 for k in range(4)}

    def draw(self, k):
        if self.ptr[k] >= len(self.order[k]):
            self.order[k] = self.rng.permutation(self.idx[k])
            self.ptr[k] = 0
        i = self.order[k][self.ptr[k]]
        self.ptr[k] += 1
        return self.P[i]


def _token_prior(opt_row, b, eps):
    tp = np.bincount(opt_row, weights=b, minlength=4)
    tp = tp / tp.sum()
    return (1.0 - eps) * tp + eps / 4.0


def run_session(P, y, subject, cond, lam, tpr, fpr, seed, n_goals=200, max_trials=30, eps=0.2,
                alpha=1.0, zipf=1.0, t_mi=4.5, t_errp=1.0, learn_history=True):
    """learn_history=False freezes the KG history at zero (post-hoc diagnostic only)."""
    c = CONDITIONS[cond] if isinstance(cond, str) else cond
    seq = [int(v) for v in np.atleast_1d(seed)]
    rng = np.random.default_rng(seq)
    pools = Pools(P, y, np.random.default_rng(seq + [7]))
    hab = habit(subject, zipf)
    home = H.initial_home()
    hist = np.zeros(H.G)
    st = dict(goals=0, success=0, aborted=0, trials=0, checks=0, wrong_exec=0, false_rollback=0,
              tok_ok=0, tok_bad=0, tok_undone=0, trials_success=0)
    for _ in range(n_goals):
        feas = H.feasible(home)
        pt = (1 - lam) * hab * feas / (hab * feas).sum() + lam * feas / feas.sum()
        g_star = int(rng.choice(H.G, p=pt))
        b = kg_prior(feas, hist, alpha) if c["kg"] else uniform_prior()
        ui, trials, done, abort = ("S2", 0), 0, False, False
        st["goals"] += 1
        while trials < max_trials and not done and not abort:
            opt_row = H.OPT[H.STATE_INDEX[ui]]
            k_int = int(opt_row[g_star])
            p = pools.draw(k_int)
            trials += 1
            if c["bayes"]:
                fused = p * _token_prior(opt_row, b, eps)
                b = b * p[opt_row]
                b = b / b.sum()
            else:
                fused = p.copy()
            k = int(np.argmax(fused))
            tried, committed = [], False
            for attempt in range(2 if c["redecide"] else 1):
                nui, ex = H.apply_token(ui, k, home)
                new_home = H.execute(home, ex) if ex is not None else home
                changed = ex is not None and new_home != home
                if c["errp"]:
                    st["checks"] += 1
                    fired = rng.random() < (tpr if k != k_int else fpr)
                    if c["bayes"]:
                        diff = opt_row != k
                        like = np.where(diff, tpr, fpr) if fired else np.where(diff, 1 - tpr, 1 - fpr)
                        b = b * like
                        b = b / b.sum()
                    if fired:
                        if k == k_int and changed and ex == g_star:
                            st["false_rollback"] += 1
                        tried.append(k)
                        if c["redecide"] and attempt == 0:
                            f2 = p * _token_prior(opt_row, b, eps) if c["bayes"] else p.copy()
                            f2[tried] = -1.0
                            k = int(np.argmax(f2))
                            continue
                        break
                ui, committed = nui, True
                if changed:
                    home = new_home
                    if learn_history:
                        hist[ex] += 1                              # KG records sa:Confirmed
                    if ex == g_star:
                        done = True
                    else:
                        st["wrong_exec"] += 1
                        if H.execute(home, g_star) == home:        # g* became a no-op
                            if ABSOLUTE[g_star]:
                                done = True                        # target state already holds
                            else:
                                st["aborted"] += 1
                                abort = True                       # cannot be done as asked
                elif ex is not None and ex == g_star:
                    done = True                                    # (unreachable: g* feasible)
                break
            if committed:
                st["tok_ok" if k == k_int else "tok_bad"] += 1
            else:
                st["tok_undone"] += 1
        st["trials"] += trials
        if done:
            st["success"] += 1
            st["trials_success"] += trials
    st["time_s"] = st["trials"] * t_mi + st["checks"] * t_errp
    return st


def summarise(st):
    n_tok = st["tok_ok"] + st["tok_bad"] + st["tok_undone"]
    mins = st["time_s"] / 60.0
    return {"token_acc": st["tok_ok"] / n_tok,                         # applied token == intended
            "token_err_committed": st["tok_bad"] / n_tok,
            "success_rate": st["success"] / st["goals"],
            "trials_per_goal": st["trials"] / st["goals"],
            "time_per_goal_s": st["time_s"] / st["goals"],
            "goals_per_min": st["success"] / mins if mins > 0 else 0.0,
            "wrong_exec_per_100": 100.0 * st["wrong_exec"] / st["goals"],
            "action_precision": st["success"] / max(1, st["success"] + st["wrong_exec"]),
            "false_rollback_per_100": 100.0 * st["false_rollback"] / st["goals"]}
