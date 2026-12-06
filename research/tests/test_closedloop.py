"""Invariants of the SilentAssist-CL closed-loop simulation (research/closedloop)."""
import numpy as np
import pytest

from closedloop import adapt, homeui as H, kgprior, posteriors, simulate


def test_goal_and_state_tables():
    assert H.G == 37 and len(H.STATES) == 59
    assert H.OPT.shape == (59, 37) and set(np.unique(H.OPT)) <= {0, 1, 2, 3}
    assert H.TOKENS == ("PREVIOUS", "NEXT", "SELECT", "BACK")      # README §2, sfegat.data.TOKENS


def test_initial_feasibility_matches_readme_state():
    f = H.feasible(H.initial_home())
    ids = {H.GOALS[k]["id"] for k in np.flatnonzero(f)}
    assert ids == {"BedroomCeilingLight.on", "BedsideLamp.on", "LivingRoomLight.off",
                   "LivingRoomLight.b25", "LivingRoomLight.b50", "LivingRoomLight.b75",
                   "fan.low", "fan.medium", "fan.high", "ac.power", "ac.tempDown", "ac.tempUp",
                   "ac.modeFan", "ac.modeDry", "tv.power", "preset.NightMode", "preset.AllLightsOff",
                   "preset.CoolingMode", "preset.WatchTV"}


def test_opt_policy_is_shortest_path():
    """Following OPT with a perfect decoder executes every goal in the BFS-minimal number of tokens."""
    home = H.initial_home()
    for g in range(H.G):
        ui, n, ex = ("S2", 0), 0, None
        while ex is None and n < 40:
            ui, ex = H.apply_token(ui, int(H.OPT[H.STATE_INDEX[ui], g]), home)
            n += 1
        assert ex == g, H.GOALS[g]["id"]
        assert n == H.min_tokens(g, home), H.GOALS[g]["id"]


def test_kg_prior_gates_infeasible_goals():
    home = H.initial_home()
    f = H.feasible(home)
    p = kgprior.kg_prior(f, np.zeros(H.G))
    assert abs(p.sum() - 1) < 1e-12 and np.all(p[~f] == 0)
    i_room, i_other = H.GOAL_INDEX["BedsideLamp.on"], H.GOAL_INDEX["LivingRoomLight.off"]
    assert p[i_room] / p[i_other] == pytest.approx(0.85 / 0.55)          # resolver weights


def _perfect(n=72):
    y = np.repeat(np.arange(4), n)
    return np.eye(4)[y] * 0.97 + 0.01, y


def test_perfect_decoder_open_loop():
    P, y = _perfect()
    st = simulate.run_session(P, y, 1, "C0", 0.5, 0.7, 0.2, seed=[1, 0, 50], n_goals=60)
    r = simulate.summarise(st)
    assert r["token_acc"] == 1.0 and r["success_rate"] == 1.0 and r["wrong_exec_per_100"] == 0.0


def test_perfect_errp_removes_wrong_actions():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(4), 72)
    P = rng.dirichlet(np.ones(4), size=len(y))
    P[np.arange(len(y)), y] += 0.25                                     # ~65 % accurate
    P /= P.sum(1, keepdims=True)
    for cond in ("C3", "C4", "C5"):
        st = simulate.run_session(P, y, 2, cond, 0.5, 1.0, 0.0, seed=[2, 0, 50], n_goals=150)
        assert st["wrong_exec"] == 0, cond
    st0 = simulate.run_session(P, y, 2, "C0", 0.5, 1.0, 0.0, seed=[2, 0, 50], n_goals=150)
    assert st0["wrong_exec"] > 0


def test_adapt_none_equals_argmax_and_oracle_fixes_bias():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 4, 288)
    logit = rng.normal(0, 1, (288, 4))
    logit[np.arange(288), y] += 1.5
    logit[:, 0] += 2.5                                                    # strong class bias
    P = np.exp(logit) / np.exp(logit).sum(1, keepdims=True)
    acc0 = (P.argmax(1) == y).mean()
    assert adapt.prequential(P, y, "none") == pytest.approx(acc0)
    assert adapt.prequential(P, y, "oracle", eta=0.05) > acc0 + 0.1
    assert adapt.prequential(P, y, "errp", 0.7, 0.2, eta=0.05) > acc0


def test_temperature_fit_recovers_known_temperature():
    rng = np.random.default_rng(3)
    z = rng.normal(0, 2, (4000, 4))
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    y = np.array([rng.choice(4, p=pi) for pi in p])
    assert posteriors.fit_temperature(z * 2.0, y) == pytest.approx(2.0, rel=0.1)


def test_classic_posteriors_match_reported_accuracy():
    """Parity with docs/improving-results.md §4.1: FB-TS+LR+EA T->E = 1780/2592."""
    d = posteriors.load("FB-TS+LR+EA")
    n = sum(int((d["P"][s].argmax(1) == d["y"][s]).sum()) for s in range(1, 10))
    assert n == 1780
