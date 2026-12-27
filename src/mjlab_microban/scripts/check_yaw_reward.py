# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

"""Why is the yaw rate (not) tracked? Prints, per command, the mean yaw rate, the squared
roll/pitch rate, and mjlab's combined reward, the yaw-only one and
the one on the 0.5 s mean, each as is and with the mean yaw rate shifted onto the command.

Usage: uv run python src/mjlab_microban/scripts/check_yaw_reward.py CHECKPOINT [DEVICE]
"""
import sys
import torch
from dataclasses import asdict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
import mjlab_microban.tasks
DEV = sys.argv[2] if len(sys.argv) > 2 else "cpu"
T="Mjlab-Velocity-Microban"; cfg=load_env_cfg(T,play=True); cfg.scene.num_envs=24
env=RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg,device=DEV))
r=load_runner_cls(T)(env,asdict(load_rl_cfg(T)),device=DEV)
r.load(sys.argv[1],load_cfg={"actor":True},strict=True,map_location=DEV)
pi=r.get_inference_policy(device=DEV); e=env.unwrapped; rob=e.scene["robot"]
C=torch.tensor([[0.5,0,0],[-.5,0,0],[0,.3,0],[0,0,1.5]]).repeat(6,1).to(DEV)
term=e.command_manager.get_term("twist"); obs=env.get_observations(); Z=[];X=[]
with torch.inference_mode():
  for k in range(250):
    term.vel_command_b[:]=C; term.time_left[:]=99; term.is_standing_env[:]=False; term.is_heading_env[:]=False; term.is_world_env[:]=False
    obs,_,d,_=env.step(pi(obs))
    if k>50: w=rob.data.root_link_ang_vel_b; Z.append(w[:,2].clone()); X.append((w[:,:2]**2).sum(1))
Z=torch.stack(Z);X=torch.stack(X)
for i,c in enumerate(C[:4]):
  z=Z[:,i::4]; x=X[:,i::4]; ez=(z-c[2])**2
  m=lambda q: torch.exp(-(q.unfold(0,25,1).mean(-1)-c[2])**2/.5).mean()
  zc=z-z.mean(0)+c[2]; ec=(zc-c[2])**2; f=lambda q: torch.exp(-q/.5).mean()
  print(c.tolist(),"yaw %.2f xy2 %.2f | mjlab %.2f -> %.2f | yaw-only %.2f -> %.2f | 0.5 s mean %.2f -> %.2f"%(z.mean(),x.mean(),f(ez+x),f(ec+x),f(ez),f(ec),m(z),m(zc)))
