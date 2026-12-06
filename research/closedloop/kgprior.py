"""Goal prior from the CogLign knowledge graph.

The resolver (docs/kg.md, ADR 0003 D6-D9) scores a candidate as
    S(d) = gate(d) * (0.35 f_T + 0.30 f_S + 0.20 f_X + 0.15 f_R).
Here the same weights turn into a prior over executable goals:

    P_KG(g)  ∝  gate(g) * (0.35 f_T + 0.30 f_S + 0.20 f_X) * (n_g + alpha)

- gate / f_X: the command changes the device state (a no-op is REJECTed by the policy).
- f_T = 1 for every gated candidate.
- f_S = 1 if the device is in the active room (Master Bedroom); presets count as f_S = 1.
- (n_g + alpha) replaces the 10-event recency feature f_R with the full count of KG-recorded
  sa:Confirmed executions (Laplace alpha = 1). This is a deviation from the POC resolver,
  chosen because a prior needs a normalisable habit term. It is stated in the report.

Without the KG, the system knows nothing about feasibility, room or habits, so its prior is
uniform over all goals (``uniform_prior``).
"""
import numpy as np

from . import homeui as H

W_T, W_S, W_X = 0.35, 0.30, 0.20
ACTIVE_ROOM = "MasterBedroom"
F_S = np.array([1.0 if (H.ROOM[g["dev"]] in (ACTIVE_ROOM, None)) else 0.0 for g in H.GOALS])


def kg_prior(feasible_mask, history_counts, alpha=1.0):
    w = feasible_mask.astype(float) * (W_T + W_S * F_S + W_X) * (history_counts + alpha)
    s = w.sum()
    return w / s if s > 0 else np.full(H.G, 1.0 / H.G)


def uniform_prior():
    return np.full(H.G, 1.0 / H.G)
