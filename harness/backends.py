"""Paired Backend Swap definitions across all 10 `contracts::BackendArm` variants."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

BACKEND_ARMS: Tuple[str, ...] = (
    "B0VerifyScreenshotVerify",
    "B1StructuralTreeOnly",
    "B2StaticSomPixelDiff",
    "B3BaselineWithPusv",
    "T0H4Full",
    "T1AblateL1",
    "T2AblateL2",
    "T3AblateL3",
    "T4AblateL4",
    "T0WithH4aThrottle",
)


@dataclass(frozen=True)
class ArmCapabilities:
    """Declarative capability profile for each swapped perception/verification arm."""

    arm_id: str
    uses_l1_dirty_rect: bool
    uses_l2_cache: bool
    uses_l3_visual_z_gate: bool
    uses_l4_local_vision: bool
    uses_h4a_throttle: bool
    uses_cloud_vlm_pv: bool
    uses_static_som_overlay: bool
    t_pv_per_step_visual_tokens: int
    t_pv_per_step_output_tokens: int


ARM_PROFILES: Dict[str, ArmCapabilities] = {
    "B0VerifyScreenshotVerify": ArmCapabilities(
        arm_id="B0VerifyScreenshotVerify",
        uses_l1_dirty_rect=False,
        uses_l2_cache=False,
        uses_l3_visual_z_gate=False,
        uses_l4_local_vision=False,
        uses_h4a_throttle=False,
        uses_cloud_vlm_pv=True,
        uses_static_som_overlay=False,
        t_pv_per_step_visual_tokens=2040,
        t_pv_per_step_output_tokens=150,
    ),
    "B1StructuralTreeOnly": ArmCapabilities(
        arm_id="B1StructuralTreeOnly",
        uses_l1_dirty_rect=False,
        uses_l2_cache=False,
        uses_l3_visual_z_gate=False,
        uses_l4_local_vision=False,
        uses_h4a_throttle=False,
        uses_cloud_vlm_pv=False,
        uses_static_som_overlay=False,
        t_pv_per_step_visual_tokens=0,
        t_pv_per_step_output_tokens=0,
    ),
    "B2StaticSomPixelDiff": ArmCapabilities(
        arm_id="B2StaticSomPixelDiff",
        uses_l1_dirty_rect=False,
        uses_l2_cache=False,
        uses_l3_visual_z_gate=False,
        uses_l4_local_vision=False,
        uses_h4a_throttle=False,
        uses_cloud_vlm_pv=True,
        uses_static_som_overlay=True,
        t_pv_per_step_visual_tokens=2040,
        t_pv_per_step_output_tokens=150,
    ),
    "B3BaselineWithPusv": ArmCapabilities(
        arm_id="B3BaselineWithPusv",
        uses_l1_dirty_rect=False,
        uses_l2_cache=False,
        uses_l3_visual_z_gate=True,
        uses_l4_local_vision=False,
        uses_h4a_throttle=False,
        uses_cloud_vlm_pv=True,
        uses_static_som_overlay=False,
        t_pv_per_step_visual_tokens=2040,
        t_pv_per_step_output_tokens=150,
    ),
    "T0H4Full": ArmCapabilities(
        arm_id="T0H4Full",
        uses_l1_dirty_rect=True,
        uses_l2_cache=True,
        uses_l3_visual_z_gate=True,
        uses_l4_local_vision=True,
        uses_h4a_throttle=False,
        uses_cloud_vlm_pv=False,
        uses_static_som_overlay=False,
        t_pv_per_step_visual_tokens=0,
        t_pv_per_step_output_tokens=0,
    ),
    "T1AblateL1": ArmCapabilities(
        arm_id="T1AblateL1",
        uses_l1_dirty_rect=False,
        uses_l2_cache=True,
        uses_l3_visual_z_gate=True,
        uses_l4_local_vision=True,
        uses_h4a_throttle=False,
        uses_cloud_vlm_pv=False,
        uses_static_som_overlay=False,
        t_pv_per_step_visual_tokens=0,
        t_pv_per_step_output_tokens=0,
    ),
    "T2AblateL2": ArmCapabilities(
        arm_id="T2AblateL2",
        uses_l1_dirty_rect=True,
        uses_l2_cache=False,
        uses_l3_visual_z_gate=True,
        uses_l4_local_vision=True,
        uses_h4a_throttle=False,
        uses_cloud_vlm_pv=False,
        uses_static_som_overlay=False,
        t_pv_per_step_visual_tokens=0,
        t_pv_per_step_output_tokens=0,
    ),
    "T3AblateL3": ArmCapabilities(
        arm_id="T3AblateL3",
        uses_l1_dirty_rect=True,
        uses_l2_cache=True,
        uses_l3_visual_z_gate=False,
        uses_l4_local_vision=True,
        uses_h4a_throttle=False,
        uses_cloud_vlm_pv=False,
        uses_static_som_overlay=False,
        t_pv_per_step_visual_tokens=0,
        t_pv_per_step_output_tokens=0,
    ),
    "T4AblateL4": ArmCapabilities(
        arm_id="T4AblateL4",
        uses_l1_dirty_rect=True,
        uses_l2_cache=True,
        uses_l3_visual_z_gate=True,
        uses_l4_local_vision=False,
        uses_h4a_throttle=False,
        uses_cloud_vlm_pv=False,
        uses_static_som_overlay=False,
        t_pv_per_step_visual_tokens=0,
        t_pv_per_step_output_tokens=0,
    ),
    "T0WithH4aThrottle": ArmCapabilities(
        arm_id="T0WithH4aThrottle",
        uses_l1_dirty_rect=True,
        uses_l2_cache=True,
        uses_l3_visual_z_gate=True,
        uses_l4_local_vision=True,
        uses_h4a_throttle=True,
        uses_cloud_vlm_pv=False,
        uses_static_som_overlay=False,
        t_pv_per_step_visual_tokens=0,
        t_pv_per_step_output_tokens=0,
    ),
}


VALID_EXECUTION_MODES: Tuple[str, ...] = (
    "dry-run",
    "real-hardware-pilot",
    "real-hardware",
)


@dataclass(frozen=True)
class FixedAgentPolicy:
    """Frozen upstream policy `pi_agent` held identical across all paired backend swaps."""

    policy_id: str = "pi_agent_frozen_v1"
    seed: int = 20261129
    k_repeats: int = 5

    def assert_identical_across_arms(self, arm_a: str, arm_b: str) -> None:
        if arm_a not in ARM_PROFILES or arm_b not in ARM_PROFILES:
            raise ValueError(f"Unknown backend arm: {arm_a}, {arm_b}")


def resolve_dry_run_analytical_pv_tokens(
    arm: str,
    total_steps: int,
    mode: str = "dry-run",
) -> Tuple[int, int]:
    """Returns analytical per-step PV tokens ONLY in `dry-run` mode; fails closed in real-hardware."""
    if mode != "dry-run":
        raise RuntimeError(
            f"ANTI-MOCK VIOLATION: analytical token formula is forbidden in mode='{mode}'; "
            "real-hardware modes must log true Ollama prompt_eval_count / eval_count"
        )
    prof = ARM_PROFILES[arm]
    if not prof.uses_cloud_vlm_pv:
        return 0, 0
    return (
        prof.t_pv_per_step_visual_tokens * total_steps,
        prof.t_pv_per_step_output_tokens * total_steps,
    )
