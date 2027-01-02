"""Write inputs + expected actions for the Unreal NNE test. Usage: python make_nne_cases.py <out.bin>
Real observations from the golden policy episodes, each with its real mask and with a random mask."""
import glob, gzip, json, os, struct, sys
import numpy as np
import onnxruntime as ort

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
N = {"tank": 12, "swordsman": 11, "knight_sword": 12, "knight_spear": 12, "archer": 11}
sess = [ort.InferenceSession(os.path.join(ROOT, "deploy", "onnx", f), providers=["CPUExecutionProvider"])
        for f in ("boss_policy.onnx", "player_policy.onnx")]
rng = np.random.default_rng(0)
cases, replay_diff = [], 0

def run(kind, obs, mask):
    return int(sess[kind].run(None, {"obs": obs[None], "action_mask": mask[None]})[1][0])

def add(kind, obs, mask, recorded):
    global replay_diff
    obs = np.asarray(obs, np.float32)
    mask = np.asarray(mask, bool)
    expected = run(kind, obs, mask)
    replay_diff += expected != recorded
    cases.append((kind, obs, mask, expected))
    rand = rng.random(mask.size) < 0.3
    if not rand.any():
        rand[rng.integers(mask.size)] = True
    cases.append((kind, obs, rand, run(kind, obs, rand)))

for f in sorted(glob.glob(os.path.join(ROOT, "docs", "spec", "golden", "data", "policy_*.json.gz"))):
    ep = json.loads(gzip.decompress(open(f, "rb").read()))
    obs = ep["initial_obs"]
    for step in ep["steps"]:
        a = step["actions"]
        add(0, obs["boss"], step["boss_mask"], a["boss"])
        for i, arch in enumerate(ep["combo"]):
            key = "player_%d" % i
            if key in a:
                add(1, obs[key], np.arange(12) < N[arch], a[key])
        obs = step["obs"]

assert cases and replay_diff == 0, "onnx disagrees with recorded actions: %d" % replay_diff
with open(sys.argv[1], "wb") as out:
    out.write(struct.pack("<i", len(cases)))
    for kind, obs, mask, expected in cases:
        out.write(struct.pack("<iii", kind, obs.size, mask.size))
        out.write(obs.astype("<f4").tobytes() + mask.astype(np.uint8).tobytes() + struct.pack("<i", expected))
print("cases", len(cases), "boss", sum(c[0] == 0 for c in cases), "player", sum(c[0] == 1 for c in cases))
