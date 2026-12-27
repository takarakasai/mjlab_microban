# Copyright 2026 Marc Duclusaud

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

import os
import numpy as np
from pathlib import Path

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

# "hd1910" (Feetech HD-1910-C001) or "xl330" (Dynamixel XL330-M288-T, original build).
SERVO_MODEL: str = os.environ.get("MICROBAN_SERVO", "hd1910")

_ROBOT_DIR = Path(os.path.dirname(__file__))
MICROBAN_XML: Path = _ROBOT_DIR / "microban" / ("robot_hd1910.xml" if SERVO_MODEL == "hd1910" else "robot.xml")
assert MICROBAN_XML.exists(), f"XML not found: {MICROBAN_XML}"

def get_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICROBAN_XML))

HOME_FRAME = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.168), #0.1676),
    joint_pos={
        "head": float(np.deg2rad(0.0)),
        "left_shoulder_roll": float(np.deg2rad(10.0)),
        "right_shoulder_roll": float(np.deg2rad(-10.0)),
        "left_shoulder_pitch": float(np.deg2rad(0.0)),
        "right_shoulder_pitch": float(np.deg2rad(0.0)),
        "left_elbow": float(np.deg2rad(-20.0)),
        "right_elbow": float(np.deg2rad(-20.0)),
        "left_hip_roll": float(np.deg2rad(5.0)),
        "right_hip_roll": float(np.deg2rad(-5.0)),
        "left_hip_pitch": float(np.deg2rad(-10.0)),
        "right_hip_pitch": float(np.deg2rad(-10.0)),
        "left_hip_yaw": float(np.deg2rad(0.0)),
        "right_hip_yaw": float(np.deg2rad(0.0)),
        "left_knee": float(np.deg2rad(0.0)),
        "right_knee": float(np.deg2rad(0.0)),
        "left_ankle_roll": float(np.deg2rad(-5.0)),
        "right_ankle_roll": float(np.deg2rad(5.0)),
        "left_ankle_pitch": float(np.deg2rad(0.0)),
        "right_ankle_pitch": float(np.deg2rad(0.0)),
    },
    joint_vel={r".*": 0.0},
)

FULL_COLLISION = CollisionCfg(
    geom_names_expr=(r".*_collision",),
    condim={r"^(left|right)_foot_collision$": 3, r".*_collision": 1},
    priority={r"^(left|right)_foot_collision$": 1},
    friction={r"^(left|right)_foot_collision$": (1.0,)},
)

from bam.mjlab import BamActuatorCfg

from mjlab_microban.robot.hd1910_actuator import FeetechBamActuatorCfg

if SERVO_MODEL == "hd1910":
    # HD-1910 BAM m6 fit (STS3215 control law). kp_fw is the HD-1910 firmware P register:
    # the robot walks at 6 (microban src/constants.py HD1910_PD_RL). max_current is the
    # protection current written by microban's hd1910_setup.py (500 x 6.5 mA).
    actuators = FeetechBamActuatorCfg(
        json_path=str(_ROBOT_DIR / "params" / "hd1910_m6.json"),
        target_names_expr=(r".*",),
        kp_fw=6,
        vin_range=(7.0, 8.0),
        vin_drop_gain_range=(0.0, 0.2),
        vin_min=6.0,
        max_current=3.25,
        delay_min_lag=2,  # microban's `make sim` uses 2
        delay_max_lag=6,
    )
else:
    actuators = BamActuatorCfg(
        motor_name="xl330",
        model="m6",
        target_names_expr=(r".*",),
        kp_fw=125,
        vin_range=(7.0, 8.0),
        vin_drop_gain_range=(0.0, 0.2),
        vin_min=6.0,
        max_current=1.75,
        delay_min_lag=3,
        delay_max_lag=6,
    )

# -- Old actuator (XML position, MuJoCo default) --
# actuators = XmlActuatorCfg(
#     target_names_expr=(r".*",),
#     delay_min_lag=0,
#     delay_max_lag=3,
# )

MICROBAN_ROBOT_CFG = EntityCfg(
    spec_fn=get_spec,
    init_state=HOME_FRAME,
    collisions=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(actuators,),
        soft_joint_pos_limit_factor=0.9,
    ),
)

if __name__ == "__main__":
    import mujoco.viewer as viewer
    from mjlab.scene import Scene, SceneCfg
    from mjlab.terrains import TerrainEntityCfg

    SCENE_CFG = SceneCfg(
        terrain=TerrainEntityCfg(terrain_type="plane"),
        entities={"robot": MICROBAN_ROBOT_CFG},
    )

    scene = Scene(SCENE_CFG, device="cuda:0")
    model = scene.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("init_state").id)
    viewer.launch(model, data=data)