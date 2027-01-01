"""Dump engine constants to docs/spec/constants.json. Values are evaluated, never read from comments."""
import dataclasses, json, os, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "env"), os.path.join(ROOT, "policy")]
os.environ["PLAYER_DEFENSE_OBS"] = "0"
os.environ.pop("BOSS_LEGACY_MECHANICS", None)

import numpy as np
import boss_env_phase6 as E
import boss_fight_parallel_env as P

def plain(v):
    if dataclasses.is_dataclass(v):
        return plain(dataclasses.asdict(v))
    if isinstance(v, dict):
        return {"|".join(map(str, k)) if isinstance(k, tuple) else (k.name if hasattr(k, "name") else str(k)): plain(x)
                for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [plain(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    return v

cfg = E.Config(MAX_PLAYERS=5, BOSS_STAT_SCALE=1.0)
config = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)}
config.update({k: getattr(cfg, k) for k in dir(cfg) if k.isupper()})
config.pop("BOSS_STAT_SCALE")  # per composition: calibration/boss_scale_lookup.json

out = {
    "config": config,
    "boss_actions": {a.name: int(a) for a in E.BossAction},
    "action_vectors": E.ACTION_VECTORS,
    "boss_move_specs[dmg,range,ignore_block,stagger,knockback,multi]": E.BOSS_MOVE_SPECS,
    "attack_move_multipliers[dmg,range]": E.ATTACK_MOVE_MULTIPLIERS,
    "role_stats": E.ROLE_STATS,
    "player_buckets": E._RL_ACTION_BUCKET_BY_ARCHETYPE,
    "archetypes_action_count": P.ARCHETYPES,
    "archetype_order": P.ARCHETYPE_NAMES,
    "archetype_role": {k: v.name for k, v in P.ARCHETYPE_TO_ENGINE_ROLE.items()},
    "sith_alpha": E._SITH_ALPHA,
    "max_dodge_cd": E._MAX_DODGE_CD,
    "max_player_speed": P._MAX_PLAYER_SPEED,
    "boss_obs_offsets": {k: getattr(E, k) for k in dir(E) if k.startswith("OBS_")},
    "boss_obs_size": P.BOSS_OBS_SIZE,
    "player_obs_size": P.PLAYER_OBS_SIZE_NEW,
}
path = os.path.join(ROOT, "docs", "spec", "constants.json")
with open(path, "w", encoding="utf-8", newline="\n") as f:
    json.dump(plain(out), f, indent=1, sort_keys=True)
    f.write("\n")
o = out["boss_obs_offsets"]
print("boss_obs", out["boss_obs_size"], "player_obs", out["player_obs_size"],
      "actions", len(out["boss_actions"]), "cooldown_idx", o["OBS_COOLDOWN"], "pred_idx", o["OBS_PRED_START"])
