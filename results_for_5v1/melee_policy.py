"""
melee_policy.py
===============
Custom MaskableActorCriticPolicy for the Melee archetype group.

Architecture
------------
Input (57 floats)
    ↓
MeleeSharedTrunk  (MLP: 57 → 128 → 128, ReLU)
    ↓
Archetype Router  — reads obs[16] = role_id_norm to identify archetype
    ↓
Separate Action Heads (nn.ModuleDict):
    tank_head         Linear(128 → 12)
    swordsman_head    Linear(128 → 11)
    knight_sword_head Linear(128 → 12)
    knight_spear_head Linear(128 → 12)
    archer_head       Linear(128 → 11)
Shared Value Head     Linear(128 → 1)

Archetype encoding (from boss_fight_parallel_env.py)
------------------------------------------------------
ARCHETYPE_NAMES = ["tank","swordsman","archer","knight_sword","knight_spear","priest","mage"]
obs[16] = (ARCHETYPE_NAMES.index(archetype) + 1) / 7.0

Melee archetypes and their indices:
    tank         → ARCHETYPE_NAMES index 0  → obs[16] = 1/7 ≈ 0.143
    swordsman    → ARCHETYPE_NAMES index 1  → obs[16] = 2/7 ≈ 0.286
    archer       → ARCHETYPE_NAMES index 2  → obs[16] = 3/7 ≈ 0.429
    knight_sword → ARCHETYPE_NAMES index 3  → obs[16] = 4/7 ≈ 0.571
    knight_spear → ARCHETYPE_NAMES index 4  → obs[16] = 5/7 ≈ 0.714

NOTE (added later): archer was added after tank/swordsman/knight_sword/
knight_spear were already trained together in a shared checkpoint. An
existing shared checkpoint saved BEFORE this change has no "archer" key in
its action_heads ModuleDict -- loading it and routing an archer observation
through it will leave that sample's logits at -inf (no head claims it),
which breaks the categorical distribution. Only checkpoints trained AFTER
this file was patched (or a fresh archer-only specialist run) are safe to
use for archer inference.

Critical constraint
-------------------
Unused action slots (e.g. swordsman slot 11 in a 12-slot padded space) MUST be
set to -inf, not 0.0.  Zero logit = valid action after softmax.
-inf logit = impossible after softmax (probability → 0).

Usage
-----
    from melee_policy import MeleePolicy, MELEE_ACTION_SIZES
    model = MaskablePPO(MeleePolicy, env, ...)
"""

from __future__ import annotations

from enum import IntEnum
from typing import Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces
from sb3_contrib.common.maskable.distributions import MaskableCategoricalDistribution
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.type_aliases import Schedule


# ---------------------------------------------------------------------------
# Action enums
# ---------------------------------------------------------------------------

class TankAction(IntEnum):
    SHIELD_BASH    = 0
    MACE_STRIKE    = 1
    OVERHEAD_SMASH = 2
    TAUNT          = 3
    INTERVENE      = 4
    GROUND_STANCE  = 5
    PARRY          = 6
    COUNTER_STRIKE = 7
    CHALLENGE      = 8
    SHIELD_WALL    = 9
    ARMOR_CRUSH    = 10
    RETRIBUTION    = 11


class SwordsmanAction(IntEnum):
    SLASH        = 0
    THRUST       = 1
    RIPOSTE      = 2
    FEINT        = 3
    DEFLECT      = 4
    SIDESTEP     = 5
    EXPOSE       = 6
    BLADE_DANCE  = 7
    DISRUPT      = 8
    VITAL_STRIKE = 9
    READ_OPENING = 10


class KnightSwordAction(IntEnum):
    LIGHT_SLASH      = 0
    HEAVY_SLASH      = 1
    THRUST           = 2
    SWEEP            = 3
    CRUSHING_STRIKE  = 4
    FEINT            = 5
    DASH_ATTACK      = 6
    BIND             = 7
    GUARD_BREAK      = 8
    WAR_CRY          = 9
    COUNTER_CLEAVE   = 10
    SWORDMASTERS_EYE = 11


class KnightSpearAction(IntEnum):
    QUICK_THRUST    = 0
    POWER_THRUST    = 1
    SWEEP_STRIKE    = 2
    VAULT           = 3
    DEFLECT         = 4
    ZONE_CONTROL    = 5
    REPEL           = 6
    SPINNING_STRIKE = 7
    FLANK_STRIKE    = 8
    PINDOWN         = 9
    REACH_ADVANTAGE = 10
    PERFECT_REACH   = 11


class ArcherAction(IntEnum):
    """
    NOTE: these 11 action labels are a naming placeholder for readability only.
    The actual per-action game effects are implemented in the engine
    (boss_fight_parallel_env.py / boss_env_phase6.py), not here -- this enum
    does not need to match any internal skill-effect table to function
    correctly. Only the COUNT (11, matching ARCHETYPES["archer"]=11 in
    boss_fight_parallel_env.py) matters for the head's output dimension.
    """
    QUICK_SHOT     = 0
    POWER_SHOT     = 1
    MULTISHOT      = 2
    KITE_STEP      = 3
    DISENGAGE      = 4
    PIN_SHOT       = 5
    EVASIVE_ROLL   = 6
    RAPID_FIRE     = 7
    MARK_TARGET    = 8
    VOLLEY         = 9
    DEADEYE        = 10


# ---------------------------------------------------------------------------
# Archetype constants
# ---------------------------------------------------------------------------

MELEE_ARCHETYPES: list[str] = ["tank", "swordsman", "knight_sword", "knight_spear", "archer"]

MELEE_ACTION_SIZES: dict[str, int] = {
    "tank":         12,
    "swordsman":    11,
    "knight_sword": 12,
    "knight_spear": 12,
    "archer":       11,
}

# Index of each archetype in boss_fight_parallel_env.ARCHETYPE_NAMES:
#   ["tank","swordsman","archer","knight_sword","knight_spear","priest","mage"]
MELEE_ARCHETYPE_IDX: dict[str, int] = {
    "tank":         0,
    "swordsman":    1,
    "knight_sword": 3,
    "knight_spear": 4,
    "archer":       2,
}

# Reverse lookup: round(obs[16] * 7.0) - 1  →  archetype int index
# obs[16] = (archetype_names_index + 1) / 7.0
OBS16_TO_ARCHETYPE: dict[int, str] = {
    round((idx + 1) / 7.0 * 1000): name
    for name, idx in MELEE_ARCHETYPE_IDX.items()
}

# Maximum action count across all melee archetypes (pad to this width)
MAX_MELEE_ACTIONS: int = max(MELEE_ACTION_SIZES.values())  # 12


# ---------------------------------------------------------------------------
# Feature extractor — shared trunk
# ---------------------------------------------------------------------------

class MeleeSharedTrunk(BaseFeaturesExtractor):
    """
    Shared MLP trunk for all melee archetypes.

    Input:  observation_space.shape[0]  (57 floats for player agents)
    Output: features_dim  (128 by default)

    Architecture:  Linear(57→128) → ReLU → Linear(128→128) → ReLU
    """

    def __init__(self, observation_space: spaces.Box, features_dim: int = 128) -> None:
        super().__init__(observation_space, features_dim)
        obs_dim = int(np.prod(observation_space.shape))
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, features_dim),
            nn.ReLU(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.trunk(obs)


# ---------------------------------------------------------------------------
# MeleePolicy
# ---------------------------------------------------------------------------

class MeleePolicy(MaskableActorCriticPolicy):
    """
    Shared-trunk + per-archetype-head policy for melee player training.

    All four melee archetypes (tank, swordsman, knight_sword, knight_spear)
    share a single MLP trunk but have separate action heads.  The correct head
    is selected per sample using obs[16] (role_id_norm).

    The action space presented to MaskablePPO must be Discrete(MAX_MELEE_ACTIONS=12).
    Unused slots for the swordsman (11 actions) are clamped to -inf before the
    categorical distribution so they have zero probability mass.

    Parameters
    ----------
    observation_space, action_space, lr_schedule
        Passed through from MaskablePPO.  action_space must be Discrete(12).
    **kwargs
        Passed to MaskableActorCriticPolicy.__init__.
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        **kwargs,
    ) -> None:
        # Force our trunk as the features extractor; disable the default MLP
        # extractor layers (net_arch=[]) so MaskableActorCriticPolicy builds no
        # intermediate hidden layers — we handle everything in trunk + heads.
        kwargs.setdefault("features_extractor_class", MeleeSharedTrunk)
        kwargs.setdefault("features_extractor_kwargs", {"features_dim": 128})
        kwargs.setdefault("net_arch", [])       # no extra MLP after trunk
        kwargs.setdefault("ortho_init", True)

        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

    # ------------------------------------------------------------------
    # Build — called by MaskableActorCriticPolicy.__init__ via _build()
    # ------------------------------------------------------------------

    def _build(self, lr_schedule: Schedule) -> None:
        """
        Build trunk, per-archetype action heads, and shared value head.

        Overrides the parent _build to install custom action heads in place of
        the single action_net that MaskableActorCriticPolicy normally creates.
        """
        # Let parent build trunk (features extractor) + mlp_extractor + value_net.
        # The parent will also create self.action_net, which we replace below.
        super()._build(lr_schedule)

        # Replace the single action_net with per-archetype heads.
        # The parent creates action_net = Linear(last_layer_dim, n_actions).
        # We keep value_net untouched (shared value head).
        trunk_dim = self.features_dim  # 128

        self.action_heads = nn.ModuleDict({
            "tank":         nn.Linear(trunk_dim, MELEE_ACTION_SIZES["tank"]),
            "swordsman":    nn.Linear(trunk_dim, MELEE_ACTION_SIZES["swordsman"]),
            "knight_sword": nn.Linear(trunk_dim, MELEE_ACTION_SIZES["knight_sword"]),
            "knight_spear": nn.Linear(trunk_dim, MELEE_ACTION_SIZES["knight_spear"]),
            "archer":       nn.Linear(trunk_dim, MELEE_ACTION_SIZES["archer"]),
        })

        # Null out the parent's action_net so it is never accidentally used.
        # (MaskableActorCriticPolicy calls self.action_net in _get_action_dist_from_latent;
        #  we override that path via forward / evaluate_actions / get_distribution.)
        self.action_net = nn.Identity()

        # Orthogonal init for action heads (same as parent default)
        if self.ortho_init:
            for head in self.action_heads.values():
                nn.init.orthogonal_(head.weight, gain=0.01)
                nn.init.constant_(head.bias, 0.0)

        # Re-init optimizer to include new parameters
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )

    # ------------------------------------------------------------------
    # Archetype routing helpers
    # ------------------------------------------------------------------

    def _get_archetype_idx_from_obs(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Decode archetype integer index from obs[16].

        obs[16] = (ARCHETYPE_NAMES.index(archetype) + 1) / 7.0
        Reverse:  archetype_idx = round(obs[16] * 7.0) - 1

        Returns
        -------
        torch.Tensor of shape (batch,), dtype=torch.long
            Values ∈ {0, 1, 2, 3, 4} for melee archetypes.
        """
        role_val = obs[:, 16]                            # (batch,)
        return torch.round(role_val * 7.0).long() - 1   # (batch,)

    def _get_action_logits(
        self,
        features: torch.Tensor,
        obs: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute padded action logits for the full batch.

        For each sample, routes through the correct archetype head.
        Unused slots (e.g. swordsman slot 11 out of 12) are set to -inf
        so they have zero probability mass after softmax.

        Parameters
        ----------
        features : (batch, 128)  — trunk output
        obs      : (batch, 57)   — raw observation (needed for obs[16])

        Returns
        -------
        logits : (batch, MAX_MELEE_ACTIONS)  = (batch, 12)
        """
        archetype_idx = self._get_archetype_idx_from_obs(obs)   # (batch,)
        batch_size    = features.shape[0]

        # Start with -inf everywhere; only valid slots will be filled.
        logits = torch.full(
            (batch_size, MAX_MELEE_ACTIONS),
            fill_value=float("-inf"),
            device=features.device,
            dtype=features.dtype,
        )

        for arch_name, head in self.action_heads.items():
            arch_int = MELEE_ARCHETYPE_IDX[arch_name]
            mask     = (archetype_idx == arch_int)   # (batch,) bool
            if not mask.any():
                continue

            arch_features = features[mask]            # (k, 128)
            arch_logits   = head(arch_features)       # (k, n_actions)
            n_act         = MELEE_ACTION_SIZES[arch_name]

            # Write valid logits into the padded tensor.
            logits[mask, :n_act] = arch_logits
            # Slots beyond n_act remain -inf (already set above).

        return logits  # (batch, 12)

    # ------------------------------------------------------------------
    # Distribution helpers
    # ------------------------------------------------------------------

    def _build_distribution_from_logits(
        self,
        logits: torch.Tensor,
        action_masks: Optional[torch.Tensor] = None,
    ) -> MaskableCategoricalDistribution:
        """
        Build a MaskableCategoricalDistribution from raw logits.

        API (this sb3_contrib version):
            dist.proba_distribution(action_logits)  — sets up Categorical
            dist.apply_masking(masks)               — zeros-out invalid actions

        The -inf slots from unused archetype action slots are already embedded
        in logits; apply_masking further masks any env-level invalid actions.

        SAFETY NET (added for Phase 2 multi-agent training): a warm-started
        network that has never seen a non-zero ally-observation block can
        produce literal NaN/Inf logits the first time it does -- confirmed
        empirically via sanity_check_multiagent_policy.py and again here at
        rollout-collection time before any gradient update has occurred.
        This is a genuine catch-22 for PPO: this same forward pass is reused
        for BOTH action selection and loss computation, so a NaN logit isn't
        just a bad action -- it becomes a NaN loss, and backprop then
        corrupts every parameter in the network on the very first update.
        Gradient descent cannot train its way out of that; it must never
        reach actual NaN in the first place.
        nan_to_num replaces NaN with 0.0 (-> uniform distribution over
        unmasked actions for that sample -- an uninformed but FINITE and
        harmless fallback) and clamps runaway +-Inf to a large-but-finite
        value so masked (-inf) slots still mask correctly while genuine
        overflow doesn't propagate. This keeps training running long enough
        for gradients from the many NON-degenerate samples in each batch to
        actually reshape the network's response to ally observations --
        which is the whole point of this training phase.
        """
        logits = torch.nan_to_num(logits, nan=0.0, posinf=1e4, neginf=-1e4)
        dist = self.action_dist  # MaskableCategoricalDistribution instance
        dist.proba_distribution(action_logits=logits)
        if action_masks is not None:
            dist.apply_masking(action_masks)
        else:
            dist.apply_masking(None)
        return dist

    # ------------------------------------------------------------------
    # Core forward pass
    # ------------------------------------------------------------------

    def forward(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
        action_masks: Optional[np.ndarray] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass: obs → actions, values, log_probs.

        Called by MaskablePPO.collect_rollouts().
        """
        features = self.extract_features(obs)                  # (batch, 128)
        logits   = self._get_action_logits(features, obs)      # (batch, 12)
        values   = self.value_net(features)                    # (batch, 1)

        # Convert numpy masks to tensor if provided
        masks_tensor: Optional[torch.Tensor] = None
        if action_masks is not None:
            masks_tensor = torch.as_tensor(
                action_masks, dtype=torch.bool, device=self.device
            )

        distribution = self._build_distribution_from_logits(logits, masks_tensor)
        actions      = distribution.get_actions(deterministic=deterministic)
        log_prob     = distribution.log_prob(actions)

        return actions, values, log_prob

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        action_masks: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Evaluate log probability and entropy for PPO gradient update.

        Called by MaskablePPO.train() during the policy update phase.
        """
        features = self.extract_features(obs)              # (batch, 128)
        logits   = self._get_action_logits(features, obs)  # (batch, 12)
        values   = self.value_net(features)                # (batch, 1)

        distribution = self._build_distribution_from_logits(logits, action_masks)
        log_prob = distribution.log_prob(actions)
        entropy  = distribution.entropy()

        return values, log_prob, entropy

    def get_distribution(
        self,
        obs: torch.Tensor,
        action_masks: Optional[torch.Tensor] = None,
    ) -> MaskableCategoricalDistribution:
        """
        Get the current policy distribution (used during rollout collection
        when MaskablePPO calls policy.get_distribution directly).
        """
        features = self.extract_features(obs)
        logits   = self._get_action_logits(features, obs)
        return self._build_distribution_from_logits(logits, action_masks)

    def predict_values(self, obs: torch.Tensor) -> torch.Tensor:
        """Value head only (used by GAE / advantage computation)."""
        features = self.extract_features(obs)
        return self.value_net(features)

    # ------------------------------------------------------------------
    # predict() — used by model.predict() at inference time
    # ------------------------------------------------------------------

    def _predict(
        self,
        observation: torch.Tensor,
        deterministic: bool = False,
        action_masks: Optional[np.ndarray] = None,
    ) -> torch.Tensor:
        features = self.extract_features(observation)
        logits   = self._get_action_logits(features, observation)

        masks_tensor: Optional[torch.Tensor] = None
        if action_masks is not None:
            masks_tensor = torch.as_tensor(
                action_masks, dtype=torch.bool, device=self.device
            )

        distribution = self._build_distribution_from_logits(logits, masks_tensor)
        return distribution.get_actions(deterministic=deterministic)
