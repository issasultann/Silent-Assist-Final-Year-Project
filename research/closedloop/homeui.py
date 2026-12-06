"""The SilentAssist 4-token interface and the simulated home, mirrored from the POC.

Menu structure, item order, BACK targets and entry focus follow POC/js/ui/screens.js
(S1, S2, S3, S4, lights/brightness, devices/fan, devices/ac, devices/tv, S6). The initial home
state follows POC/js/config/initial-state.js. Preset effects follow kg/silentassist.ttl §5.

Tokens (README §2): class 0 left hand = PREVIOUS, 1 right hand = NEXT, 2 feet = SELECT,
3 tongue = BACK. Navigation wraps (SA.config.ui.wrap = true).

Simplifications, all stated in the report:
- S5 (result screen) is folded into the screen the action came from: after an action the UI stays.
- Risk tiers are not simulated. Setpoints stay inside the 18-30 °C safe band, so no caregiver step.
- The KG pre-focus option (SA.config.ui.kgPrefocus) is off, as in the POC default.
"""
import numpy as np

PREV, NEXT, SELECT, BACK = 0, 1, 2, 3
TOKENS = ("PREVIOUS", "NEXT", "SELECT", "BACK")
FIXTURES = ("BedroomCeilingLight", "BedsideLamp", "LivingRoomLight")
LEVELS = (25, 50, 75, 100)
FAN_SPEEDS = ("low", "medium", "high")
ROOM = {"BedroomCeilingLight": "MasterBedroom", "BedsideLamp": "MasterBedroom",
        "LivingRoomLight": "LivingRoom", "fan": "MasterBedroom", "ac": "MasterBedroom",
        "tv": "MasterBedroom", "preset": None}


def initial_home():
    """README / initial-state.js: ceiling + bedside OFF, living ON, fan OFF, AC on 24 cool, TV standby."""
    return {"lights": {"BedroomCeilingLight": [False, 100], "BedsideLamp": [False, 100],
                       "LivingRoomLight": [True, 100]},
            "fan": [False, None], "ac": [True, 24, "cool"], "tv": [False, 1, 20]}


# ----------------------------------------------------------------------------------------------
# Goals = executable leaf items. Each has a path of (screen, item index) from the hub (S2).
# ----------------------------------------------------------------------------------------------
def _goals():
    g = []
    for i, fx in enumerate(FIXTURES):
        base = [("S2", 0), ("S3", i)]
        g.append({"id": f"{fx}.on", "dev": fx, "path": base + [(f"S4:{fx}", 0)]})
        g.append({"id": f"{fx}.off", "dev": fx, "path": base + [(f"S4:{fx}", 1)]})
        for j, lv in enumerate(LEVELS):
            g.append({"id": f"{fx}.b{lv}", "dev": fx,
                      "path": base + [(f"S4:{fx}", 2), (f"B:{fx}", j)]})
    for j, it in enumerate(("off",) + FAN_SPEEDS):
        g.append({"id": f"fan.{it}", "dev": "fan", "path": [("S2", 1), ("FAN", j)]})
    for j, it in enumerate(("power", "tempDown", "tempUp", "modeCool", "modeFan", "modeDry")):
        g.append({"id": f"ac.{it}", "dev": "ac", "path": [("S2", 2), ("AC", j)]})
    for j, it in enumerate(("power", "chDown", "chUp", "volDown", "volUp")):
        g.append({"id": f"tv.{it}", "dev": "tv", "path": [("S2", 3), ("TV", j)]})
    for j, it in enumerate(("NightMode", "AllLightsOff", "CoolingMode", "WatchTV")):
        g.append({"id": f"preset.{it}", "dev": "preset", "path": [("S2", 4), ("S6", j)]})
    return g


GOALS = _goals()
G = len(GOALS)
GOAL_INDEX = {g["id"]: k for k, g in enumerate(GOALS)}

# Screens: items are ("child", screen) | ("leaf", goal id) | ("back", None).
SCREENS = {"S1": [("child", "S2"), ("child", "S2")],
           "S2": [("child", "S3"), ("child", "FAN"), ("child", "AC"), ("child", "TV"), ("child", "S6")],
           "S3": [("child", f"S4:{fx}") for fx in FIXTURES],
           "FAN": [("leaf", f"fan.{x}") for x in ("off",) + FAN_SPEEDS] + [("back", None)],
           "AC": [("leaf", f"ac.{x}") for x in ("power", "tempDown", "tempUp", "modeCool", "modeFan",
                                                 "modeDry")] + [("back", None)],
           "TV": [("leaf", f"tv.{x}") for x in ("power", "chDown", "chUp", "volDown", "volUp")]
           + [("back", None)],
           "S6": [("leaf", f"preset.{x}") for x in ("NightMode", "AllLightsOff", "CoolingMode", "WatchTV")]}
PARENT = {"S1": ("S1", 0), "S2": ("S1", 0), "S3": ("S2", 0), "FAN": ("S2", 1), "AC": ("S2", 2),
          "TV": ("S2", 3), "S6": ("S2", 4)}
for _i, _fx in enumerate(FIXTURES):
    SCREENS[f"S4:{_fx}"] = [("leaf", f"{_fx}.on"), ("leaf", f"{_fx}.off"), ("child", f"B:{_fx}"),
                            ("back", None)]
    SCREENS[f"B:{_fx}"] = [("leaf", f"{_fx}.b{lv}") for lv in LEVELS] + [("back", None)]
    PARENT[f"S4:{_fx}"] = ("S3", _i)
    PARENT[f"B:{_fx}"] = (f"S4:{_fx}", 2)

STATES = [(s, f) for s in SCREENS for f in range(len(SCREENS[s]))]
STATE_INDEX = {st: k for k, st in enumerate(STATES)}


def entry_focus(screen, home):
    """screens.js entryFocus: brightness = nearest current level; fan = current speed + 1 or 1."""
    if screen.startswith("B:"):
        lv = home["lights"][screen[2:]][1]
        return int(np.argmin([abs(x - lv) for x in LEVELS]))
    if screen == "FAN":
        on, sp = home["fan"]
        return FAN_SPEEDS.index(sp) + 1 if on and sp in FAN_SPEEDS else 1
    return 0


def _opt(screen, focus, goal):
    """The shortest-path token toward ``goal`` from (screen, focus): what a goal-directed user
    imagines. Off the goal's path -> BACK. On it -> SELECT on the target, else NEXT/PREV by the
    shorter wrapped direction (tie -> NEXT)."""
    if screen == "S1":
        return SELECT
    on_path = dict(goal["path"])
    if screen not in on_path:
        return BACK
    t, n = on_path[screen], len(SCREENS[screen])
    if focus == t:
        return SELECT
    d = (t - focus) % n
    return NEXT if d <= n - d else PREV


# OPT[state, goal] -> token. Precomputed once (59 states x 37 goals).
OPT = np.array([[_opt(s, f, g) for g in GOALS] for (s, f) in STATES], dtype=np.int64)


def apply_token(ui, tok, home):
    """UI transition. Returns (new_ui, executed_goal_index or None). Never mutates ``home``."""
    screen, focus = ui
    items = SCREENS[screen]
    n = len(items)
    if tok == NEXT:
        return (screen, (focus + 1) % n if n >= 2 else focus), None
    if tok == PREV:
        return (screen, (focus - 1) % n if n >= 2 else focus), None
    if tok == BACK:
        return PARENT[screen], None
    kind, ref = items[focus]                                   # SELECT
    if kind == "child":
        return (ref, entry_focus(ref, home)), None
    if kind == "back":
        return PARENT[screen], None
    return ui, GOAL_INDEX[ref]


# ----------------------------------------------------------------------------------------------
# Home state: feasibility (KG f_X: the command changes the device state) and effects.
# ----------------------------------------------------------------------------------------------
def _copy(h):
    return {"lights": {k: list(v) for k, v in h["lights"].items()}, "fan": list(h["fan"]),
            "ac": list(h["ac"]), "tv": list(h["tv"])}


def _effect(home, gid):
    h = _copy(home)
    dev, act = gid.split(".", 1)
    if dev in h["lights"]:
        L = h["lights"][dev]
        if act == "on":
            L[0] = True
        elif act == "off":
            L[0] = False
        elif L[0]:                                             # brightness only when ON
            L[1] = int(act[1:])
    elif dev == "fan":
        h["fan"] = [False, None] if act == "off" else [True, act]
    elif dev == "ac":
        a = h["ac"]
        if act == "power":
            a[0] = not a[0]
        elif a[0] and act == "tempDown" and a[1] > 18:
            a[1] -= 1
        elif a[0] and act == "tempUp" and a[1] < 30:
            a[1] += 1
        elif a[0] and act.startswith("mode"):
            a[2] = act[4:].lower()
    elif dev == "tv":
        t = h["tv"]
        if act == "power":
            t[0] = not t[0]
        elif t[0] and act in ("chDown", "chUp"):
            t[1] = (t[1] - 1 - 1) % 99 + 1 if act == "chDown" else t[1] % 99 + 1
        elif t[0] and act == "volDown" and t[2] > 0:
            t[2] = max(0, t[2] - 5)
        elif t[0] and act == "volUp" and t[2] < 100:
            t[2] = min(100, t[2] + 5)
    elif dev == "preset":                                      # kg/silentassist.ttl §5
        Lh = h["lights"]
        if act == "NightMode":
            Lh["BedroomCeilingLight"][0] = False
            Lh["LivingRoomLight"][0] = False
            h["tv"][0] = False
            h["ac"][1] = 25
        elif act == "AllLightsOff":
            for fx in FIXTURES:
                Lh[fx][0] = False
        elif act == "CoolingMode":
            h["ac"] = [True, 22, "cool"]
            h["fan"] = [True, "medium"]
        elif act == "WatchTV":
            h["tv"][0] = True
            Lh["BedroomCeilingLight"][0] = False
            Lh["BedsideLamp"] = [True, 25]
    return h


def execute(home, g):
    """Return the new home after goal index ``g`` (a no-op returns an equal copy)."""
    return _effect(home, GOALS[g]["id"])


def feasible(home):
    """Boolean mask over GOALS: executing the goal would change the home state (f_X = 1)."""
    return np.array([_effect(home, gg["id"]) != home for gg in GOALS])


def min_tokens(goal_index, home, start=("S2", 0)):
    """Breadth-first minimum number of tokens from ``start`` to executing the goal (tests)."""
    from collections import deque
    seen, q = {start}, deque([(start, 0)])
    while q:
        ui, d = q.popleft()
        for tok in (PREV, NEXT, SELECT, BACK):
            nui, ex = apply_token(ui, tok, home)
            if ex == goal_index:
                return d + 1
            if ex is None and nui not in seen:
                seen.add(nui)
                q.append((nui, d + 1))
    return None
