# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

"""BAM actuator for Feetech servos (STS3215 control law) in mjlab."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from bam.mjlab import BamActuator, BamActuatorCfg
from mjlab.actuator.actuator import ActuatorCmd


@dataclass(kw_only=True)
class FeetechBamActuatorCfg(BamActuatorCfg):
    def build(self, entity, target_ids, target_names) -> "FeetechBamActuator":
        return FeetechBamActuator(self, entity, target_ids, target_names)


class FeetechBamActuator(BamActuator):
    """The STS3215 control law follows a rate-limited internal target, which the pinned bam
    never initialises in its mjlab backend. Start it at the measured joint position on the
    first step after every reset."""

    _fresh: torch.Tensor | None = None

    def initialize(self, mj_model, model, data, device) -> None:
        super().initialize(mj_model, model, data, device)
        self._fresh = torch.ones(data.nworld, 1, dtype=torch.bool, device=device)
        self._bam_model.actuator.q_target_smooth = torch.zeros(
            data.nworld, len(self._target_ids_list), dtype=torch.float32, device=device
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        if self._fresh is not None:
            self._fresh[slice(None) if env_ids is None else env_ids] = True

    def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
        act = self._bam_model.actuator
        act.q_target_smooth = torch.where(self._fresh, cmd.pos, act.q_target_smooth)
        self._fresh[:] = False
        return super().compute(cmd)
