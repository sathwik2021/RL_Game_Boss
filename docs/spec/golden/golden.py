"""Golden episodes for the Unreal port.
  python golden.py record   -> docs/spec/golden/data/*.json.gz
  python golden.py verify   -> rebuild each episode from its file alone and compare every step
Needs numpy and onnxruntime only (no torch)."""
import copy, dataclasses, gzip, json, os, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "env"), os.path.join(ROOT, "policy")]
os.environ["PLAYER_DEFENSE_OBS"] = "0"
os.environ.pop("BOSS_LEGACY_MECHANICS", None)

import numpy as np
import onnxruntime as ort
import boss_env_phase6 as E
import boss_fight_parallel_env as P

MELEE = {"tank": 12, "swordsman": 11, "knight_sword": 12, "knight_spear": 12, "archer": 11}
DATA = os.path.join(HERE, "data")
SKIP = {"cfg", "party", "_np_random", "_np_random_seed", "action_space", "observation_space",
        "render_mode", "spec", "_rl_actions_for_step", "_rl_archetypes_for_step", "stats", "rng"}

def enc(v):
    if isinstance(v, np.ndarray): return v.tolist()
    if isinstance(v, np.generic): return v.item()
    if isinstance(v, E.SITHBuffer): return v._F.tolist()
    if isinstance(v, set): return sorted(enc(x) for x in v)
    if isinstance(v, dict): return {str(k): enc(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [enc(x) for x in v]
    if isinstance(v, E.PlayerRole): return int(v)
    if v is None or isinstance(v, (bool, int, float, str)): return v
    raise TypeError("unhandled state type %r" % type(v))  # never drop state silently

def attrs(o):
    return {k: enc(v) for k, v in vars(o).items() if k not in SKIP}

def snapshot(env):
    return {"boss": attrs(env._env), "players": [attrs(p) for p in env._env.party],
            "disarm": dataclasses.asdict(env._disarm)}

def restore(obj, snap):
    for k, v in snap.items():
        cur = getattr(obj, k)
        if k == "sith": cur._F = np.array(v); continue
        if k == "role": obj.role = E.PlayerRole(v); obj.stats = E.ROLE_STATS[obj.role]; continue
        if isinstance(cur, np.ndarray): v = np.array(v, dtype=cur.dtype)
        elif isinstance(cur, set): v = set(v)
        elif k == "_dodge_dir_history": v = {int(i): list(x) for i, x in v.items()}
        setattr(obj, k, copy.deepcopy(v))

class Record:
    def __init__(self, rng, stream, tape): self.rng, self.stream, self.tape = rng, stream, tape
    def __getattr__(self, name):
        fn = getattr(self.rng, name)
        def call(*a, **k):
            r = fn(*a, **k)
            self.tape.append([self.stream, name, enc(r if not isinstance(r, np.str_) else str(r))])
            return r
        return call

class Replay:
    def __init__(self, stream, tape): self.stream, self.tape = stream, tape
    def __getattr__(self, name):
        def call(*a, **k):
            s, m, r = self.tape.pop(0)
            assert (s, m) == (self.stream, name), "tape order: wanted %s %s got %s %s" % (s, m, self.stream, name)
            return r
        return call

def set_rngs(env, make):
    env._env.np_random = make(env._env.np_random, "env")
    for i, p in enumerate(env._env.party):
        p.rng = make(p.rng, "player%d" % i)

def make_env(scale):
    cfg = E.Config(MAX_PLAYERS=5, MIN_PLAYERS=5, BOSS_STAT_SCALE=scale)
    return P.BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=cfg)

def setup_party(env, combo):  # same as calibrate_multiagent_policy.py
    for i, arch in enumerate(combo):
        env._slot_archetype["player_%d" % i] = arch
        pl = env._env.party[i]
        pl.role = P.ARCHETYPE_TO_ENGINE_ROLE[arch]
        pl.stats = E.ROLE_STATS[pl.role]
        pl.hp = pl.stats.max_hp

def session(name):
    return ort.InferenceSession(os.path.join(ROOT, "deploy", "onnx", name), providers=["CPUExecutionProvider"])

def act(sess, obs, mask):
    return int(sess.run(None, {"obs": obs[None].astype(np.float32), "action_mask": mask[None]})[1][0])

def episode(mode, combo, scale, seed, boss, players):
    env = make_env(scale)
    env.reset(seed=seed, options={"force_melee_archetype": combo[0]})
    setup_party(env, combo)
    if mode == "disarm": env._disarm.streak = 2  # injected: 3 parries in a row almost never happen by chance
    obs = env._build_all_obs()
    ep = {"mode": mode, "combo": combo, "scale": scale, "seed": seed, "initial": snapshot(env),
          "initial_obs": {k: v.tolist() for k, v in obs.items()}, "steps": []}
    tape = []
    set_rngs(env, lambda r, s: Record(r, s, tape))
    pick = np.random.default_rng(seed + 10_000)  # action fuzzing only, not part of the engine
    while env.agents:
        bmask = env._env.action_masks()
        if mode == "policy": actions = {"boss": act(boss, obs["boss"], bmask)}
        else: actions = {"boss": int(pick.choice(np.flatnonzero(bmask)))}
        for i, arch in enumerate(combo):
            if arch not in MELEE: continue  # mage is scripted
            n = MELEE[arch]
            if mode == "policy":
                m = np.zeros(12, dtype=bool); m[:n] = True
                a = act(players, obs["player_%d" % i], m)
            else:
                a = int(pick.integers(n))
                defend = [k for k, b in E._RL_ACTION_BUCKET_BY_ARCHETYPE[arch].items() if b in ("PARRY", "BLOCK", "DODGE") and k < n]
                if mode in ("defend", "disarm") and defend and pick.random() < 0.6: a = int(pick.choice(defend))
            actions["player_%d" % i] = a
        phase = env._env.boss_phase
        obs, _, term, trunc, _ = env.step(actions)
        # env.agents empties on the last step, so build final observations explicitly
        o = {"boss": env._build_boss_obs()}
        o.update({"player_%d" % i: env._build_player_obs("player_%d" % i) for i in range(5)})
        ep["steps"].append({"actions": actions, "boss_mask": bmask.astype(int).tolist(), "phase_before": phase,
                            "tape": tape[:], "obs": {k: v.tolist() for k, v in o.items()},
                            "state": snapshot(env), "terminated": bool(term["player_0"]),
                            "truncated": bool(trunc["player_0"])})
        tape.clear()
    return ep

def same(a, b, tol=1e-9):
    """ints, bools, strings exact; floats within tol (last-bit differences occur between platforms)."""
    if isinstance(a, dict): return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list): return isinstance(b, list) and len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, float) or isinstance(b, float): return abs(a - b) <= tol
    return a == b

def record():
    table = json.load(open(os.path.join(ROOT, "calibration", "boss_scale_lookup.json")))["table"]
    keys = sorted(table)
    mono = [k for k in keys if len(set(k.split(","))) == 1]
    mixed = [k for k in keys if len(set(k.split(","))) >= 4][::5][:6]
    boss, players = session("boss_policy.onnx"), session("player_policy.onnx")
    os.makedirs(DATA, exist_ok=True)
    for f in os.listdir(DATA): os.remove(os.path.join(DATA, f))
    cover, events, n, seed = Counter(), Counter(), 0, 1000
    for mode, reps in (("policy", 2), ("fuzz", 3), ("defend", 3)):
        for key in mono + mixed:
            for _ in range(reps):
                seed += 1
                ep = episode(mode, key.split(","), table[key]["scale"], seed, boss, players)
                with open(os.path.join(DATA, "%s_%04d.json.gz" % (mode, seed)), "wb") as f:
                    f.write(gzip.compress(json.dumps(ep, separators=(",", ":")).encode(), 9, mtime=0))
                n += 1
                for s in ep["steps"]:
                    cover[(s["actions"]["boss"], s["phase_before"])] += 1
                    events["steps"] += 1
                    events["rng_draws"] += len(s["tape"])
                    events["disarmed_steps"] += s["state"]["boss"]["is_disarmed"]
                last = ep["steps"][-1]["state"]["boss"]
                for k in ("_ep_player_parry_successes", "_ep_player_dodge_successes", "_ep_parry_successes",
                          "_ep_dodge_successes", "_ep_phase_through_hits", "_ep_delays_hit",
                          "_ep_phase2_entered", "_ep_phase3_entered"):
                    events[k] += int(last[k])
    found = 0
    for seed in range(5000, 9000):  # search for seeds where a disarm really happens
        key = mixed[seed % len(mixed)]
        ep = episode("disarm", key.split(","), table[key]["scale"], seed, boss, players)
        hit = sum(s["state"]["boss"]["is_disarmed"] for s in ep["steps"])
        if hit:
            with open(os.path.join(DATA, "disarm_%04d.json.gz" % seed), "wb") as f:
                f.write(gzip.compress(json.dumps(ep, separators=(",", ":")).encode(), 9, mtime=0))
            found += 1; n += 1; events["disarmed_steps"] += hit
        if found == 3: break
    print("episodes", n, dict(events))
    assert found == 3, "disarm scenarios missing"
    for ph in (1, 2, 3):
        print("phase", ph, "boss actions never taken:",
              [a.name for a in E.BossAction if not cover[(int(a), ph)]])

def verify():
    files, bad = sorted(os.listdir(DATA)), 0
    for name in files:
        ep = json.loads(gzip.decompress(open(os.path.join(DATA, name), "rb").read()))
        env = make_env(ep["scale"])
        env.reset(seed=0)  # deliberately wrong seed: everything must come from the file
        restore(env._env, ep["initial"]["boss"])
        for p, s in zip(env._env.party, ep["initial"]["players"]): restore(p, s)
        restore(env._disarm, ep["initial"]["disarm"])
        env._slot_archetype = {"player_%d" % i: a for i, a in enumerate(ep["combo"])}
        env._last_info = env._env._get_info()
        tape = []
        set_rngs(env, lambda r, s: Replay(s, tape))
        for t, step in enumerate(ep["steps"]):
            tape[:] = step["tape"]
            env.step(step["actions"])
            o = {"boss": env._build_boss_obs()}
            o.update({"player_%d" % i: env._build_player_obs("player_%d" % i) for i in range(5)})
            diff = [k for k in o if o[k].tolist() != step["obs"][k]]
            if tape or diff or not same(snapshot(env), step["state"]):
                print("MISMATCH", name, "step", t, "obs", diff, "unused draws", len(tape)); bad += 1; break
    print("verified", len(files), "mismatched", bad)
    sys.exit(1 if bad or not files else 0)

if __name__ == "__main__":
    {"record": record, "verify": verify}[sys.argv[1]]()
