r"""export_onnx.py -- export the frozen player + boss policies to ONNX and PROVE parity.

Run from env/ (rl_boss python), with:
    $env:PYTHONPATH = "..\policy;."
    $env:PLAYER_DEFENSE_OBS = "0"
    pip install onnx onnxruntime        (once, in the rl_boss env)
    python ..\deploy\export_onnx.py ^
        --boss-model ..\rl_boss_sessions_latest\boss_round2\boss_r2_best_1512000.zip ^
        --player-model ..\rl_boss_sessions_latest\boss_round1_snapshot\player_policy_5v1_phase3.zip ^
        --out-dir ..\deploy\onnx --samples 3000

Outputs  deploy/onnx/player_policy.onnx, boss_policy.onnx, export_meta.json
Both graphs take (obs, action_mask[bool]) and return (masked_logits, action = argmax).
Deterministic argmax == how calibration was measured. NO sampling inside the graph.
Exit code != 0 if ONNX Runtime disagrees with the PyTorch policy.
"""
import argparse, json, os, sys
import numpy as np
import torch

sys.path.insert(0, ".")
sys.path.insert(0, "../policy")

from melee_policy import (MELEE_ARCHETYPE_IDX, MELEE_ACTION_SIZES, MAX_MELEE_ACTIONS)  # noqa: E402

PAD_LOGIT = -1.0e4     # same value the policy's nan_to_num gives to -inf padding
MASK_LOGIT = -1.0e8    # MaskableCategorical masking value


# ------------------------------------------------------------------ wrappers
class PlayerExport(torch.nn.Module):
    """All archetype heads are evaluated for every sample and selected with torch.where
    (no boolean indexing -> traceable). feature_path: 'A' trunk->heads, 'B' trunk->mlp_extractor->heads."""

    def __init__(self, policy, feature_path):
        super().__init__()
        self.policy, self.path = policy, feature_path
        self.heads = list(policy.action_heads.items())

    def _features(self, obs):
        f = self.policy.extract_features(obs)
        if isinstance(f, tuple):
            f = f[0]
        if self.path == "B":
            f = self.policy.mlp_extractor.forward_actor(f)
        return f

    def forward(self, obs, mask):
        feats = self._features(obs)
        arch = torch.round(obs[:, 16] * 7.0).long() - 1          # same decode as the policy
        out = torch.full((obs.shape[0], MAX_MELEE_ACTIONS), PAD_LOGIT, dtype=feats.dtype)
        for name, head in self.heads:
            n = MELEE_ACTION_SIZES[name]
            logits = head(feats)                                   # (B, n)
            pad = torch.full((obs.shape[0], MAX_MELEE_ACTIONS - n), PAD_LOGIT, dtype=feats.dtype)
            full = torch.cat([logits, pad], dim=1)
            sel = (arch == MELEE_ARCHETYPE_IDX[name]).unsqueeze(1)
            out = torch.where(sel, full, out)
        out = torch.nan_to_num(out, nan=0.0, posinf=1.0e4, neginf=-1.0e4)
        out = torch.where(mask, out, torch.full_like(out, MASK_LOGIT))
        return out, torch.argmax(out, dim=1)


class BossExport(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, obs, mask):
        f = self.policy.extract_features(obs)
        if isinstance(f, tuple):
            f = f[0]
        lat = self.policy.mlp_extractor.forward_actor(f)
        logits = self.policy.action_net(lat)
        logits = torch.where(mask, logits, torch.full_like(logits, MASK_LOGIT))
        return logits, torch.argmax(logits, dim=1)


# ------------------------------------------------------------------ data
def collect_samples(n):
    """Run the real engine with random actions; return player/boss obs+masks."""
    from boss_env_phase6 import Config
    from boss_fight_parallel_env import BossFightParallelEnv
    cfg = Config(MAX_PLAYERS=5, MIN_PLAYERS=5, BOSS_STAT_SCALE=0.65)
    env = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=cfg)
    rng = np.random.default_rng(0)
    P_obs, P_mask, B_obs, B_mask = [], [], [], []
    valid_idx = set(MELEE_ARCHETYPE_IDX.values())
    ep = 0
    while len(P_obs) < n or len(B_obs) < n:
        obs, _ = env.reset(seed=ep); ep += 1
        for _ in range(60):
            masks = env.action_masks()
            acts = {}
            for a in env.agents:
                m = np.asarray(masks[a], dtype=bool)
                o = np.asarray(obs[a], dtype=np.float32)
                if a == "boss":
                    B_obs.append(o); B_mask.append(m)
                    acts[a] = int(rng.choice(np.where(m)[0]))
                else:
                    arch = int(round(float(o[16]) * 7.0)) - 1
                    if arch in valid_idx:                       # skip scripted mage slots
                        pm = np.zeros(MAX_MELEE_ACTIONS, dtype=bool)
                        pm[:len(m)] = m[:MAX_MELEE_ACTIONS]
                        P_obs.append(o); P_mask.append(pm)
                    acts[a] = int(rng.integers(0, MAX_MELEE_ACTIONS))
            obs, _, term, trunc, _ = env.step(acts)
            if not env.agents or term.get("boss") or trunc.get("boss"):
                break
    return (np.stack(P_obs[:n]), np.stack(P_mask[:n]), np.stack(B_obs[:n]), np.stack(B_mask[:n]))


# ------------------------------------------------------------------ helpers
def torch_truth(model, obs, mask):
    acts, _ = model.predict(obs, deterministic=True, action_masks=mask)
    return np.asarray(acts).reshape(-1)


def export(module, obs, mask, path, in_names=("obs", "action_mask")):
    module.eval()
    with torch.no_grad():
        torch.onnx.export(
            module, (torch.from_numpy(obs[:4]), torch.from_numpy(mask[:4])), path,
            input_names=list(in_names), output_names=["masked_logits", "action"],
            dynamic_axes={"obs": {0: "batch"}, "action_mask": {0: "batch"},
                          "masked_logits": {0: "batch"}, "action": {0: "batch"}},
            opset_version=17, do_constant_folding=True)


def ort_run(path, obs, mask):
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    lg, act = sess.run(None, {"obs": obs, "action_mask": mask})
    return lg, act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boss-model", required=True)
    ap.add_argument("--player-model", required=True)
    ap.add_argument("--out-dir", default="../deploy/onnx")
    ap.add_argument("--samples", type=int, default=3000)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    from boss_training_envs import load_melee_checkpoint
    from train_boss_phase3 import load_boss_checkpoint
    from boss_fight_parallel_env import BOSS_OBS_SIZE

    class _Spaces:                                   # shape-only stand-in for load_boss_checkpoint
        def __init__(self):
            from gymnasium import spaces
            self.observation_space = spaces.Box(-np.inf, np.inf, (BOSS_OBS_SIZE,), np.float32)
            from boss_env_phase6 import BossAction as _BA
            self.action_space = spaces.Discrete(len(_BA))

    print("collecting real engine observations ...", flush=True)
    P_obs, P_mask, B_obs, B_mask = collect_samples(args.samples)
    print(f"  player samples {P_obs.shape}, boss samples {B_obs.shape}")

    ok = True
    meta = {"opset": 17, "obs_player": int(P_obs.shape[1]), "obs_boss": int(B_obs.shape[1]),
            "player_actions": MAX_MELEE_ACTIONS, "boss_actions": int(B_mask.shape[1]),
            "player_head_sizes": MELEE_ACTION_SIZES, "player_archetype_index": MELEE_ARCHETYPE_IDX,
            "player_head_select": "round(obs[16]*7)-1 == archetype index",
            "note": "argmax over masked logits; mask semantics: True = action allowed; "
                    "player mask padded with False to 12; boss obs/mask straight from the engine."}

    # ---------------- player
    pm = load_melee_checkpoint(args.player_model, device="cpu")
    pol = pm.policy.eval()
    truth = torch_truth(pm, P_obs, P_mask)
    chosen = None
    for path_name in ("A", "B"):
        try:
            w = PlayerExport(pol, path_name).eval()
            with torch.no_grad():
                _, a = w(torch.from_numpy(P_obs), torch.from_numpy(P_mask))
            agree = float(np.mean(a.numpy() == truth))
            print(f"  player wrapper path {path_name}: torch-wrapper vs model.predict agreement {agree*100:.2f}%")
            if agree > 0.999:
                chosen = path_name; break
        except Exception as e:                                      # noqa: BLE001
            print(f"  player wrapper path {path_name} failed: {e!r}")
    if chosen is None:
        print("FAIL: no player wrapper reproduces model.predict. Send me this output.")
        sys.exit(2)
    pwrap = PlayerExport(pol, chosen)
    ppath = os.path.join(args.out_dir, "player_policy.onnx")
    export(pwrap, P_obs, P_mask, ppath)
    lg, act = ort_run(ppath, P_obs, P_mask)
    agree = float(np.mean(act == truth))
    print(f"PLAYER onnx vs PyTorch model.predict: action agreement {agree*100:.3f}%  (feature path {chosen})")
    ok &= agree > 0.999

    # ---------------- boss
    from boss_env_phase6 import BossAction
    spaces = _Spaces()
    bm = load_boss_checkpoint(args.boss_model, "cpu", spaces)
    bwrap = BossExport(bm.policy.eval())
    btruth = torch_truth(bm, B_obs, B_mask)
    bpath = os.path.join(args.out_dir, "boss_policy.onnx")
    export(bwrap, B_obs, B_mask, bpath)
    lg, act = ort_run(bpath, B_obs, B_mask)
    bagree = float(np.mean(act == btruth))
    print(f"BOSS   onnx vs PyTorch model.predict: action agreement {bagree*100:.3f}%")
    ok &= bagree > 0.999

    meta["player_feature_path"] = chosen
    meta["boss_action_names"] = [a.name for a in BossAction]
    meta["parity"] = {"player_agreement": agree, "boss_agreement": bagree, "samples": int(args.samples)}
    with open(os.path.join(args.out_dir, "export_meta.json"), "w", encoding="utf8") as f:
        json.dump(meta, f, indent=1)
    print("export_meta.json written")
    if not ok:
        print("FAIL: ONNX does not reproduce the PyTorch policy; do not use these files.")
        sys.exit(3)
    print("PARITY OK")


if __name__ == "__main__":
    main()
