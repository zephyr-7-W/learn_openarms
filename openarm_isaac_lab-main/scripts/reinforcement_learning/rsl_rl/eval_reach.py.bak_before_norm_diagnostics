# Copyright 2025 Enactic, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--eval_seconds", type=float, default=40.0, help="Evaluation duration in simulation seconds.")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import time
import csv
import torch

from isaaclab.utils.math import combine_frame_transforms, quat_error_magnitude

from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import openarm.tasks  # noqa: F401

# PLACEHOLDER: Extension template (do not remove this comment)


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Play with RSL-RL agent."""
    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # override configurations with non-hydra CLI arguments
    agent_cfg: RslRlBaseRunnerCfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    checkpoint_dir = os.path.dirname(resume_path)
    log_dir = os.path.join(checkpoint_dir, "eval_scale040_skip_reset")
    os.makedirs(log_dir, exist_ok=True)

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(resume_path)

    # obtain the trained policy for inference
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # extract the neural network module
    # we do this in a try-except to maintain backwards compatibility.
    try:
        # version 2.3 onwards
        policy_nn = runner.alg.policy
    except AttributeError:
        # version 2.2 and below
        policy_nn = runner.alg.actor_critic

    # extract the normalizer
    if hasattr(policy_nn, "actor_obs_normalizer"):
        normalizer = policy_nn.actor_obs_normalizer
    elif hasattr(policy_nn, "student_obs_normalizer"):
        normalizer = policy_nn.student_obs_normalizer
    else:
        normalizer = None

    # export policy to onnx/jit
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")

    base_env = env.unwrapped
    dt = base_env.step_dt

    # Find the end-effector body
    robot = base_env.scene["robot"]

    # Retrieve the arm action term and preserve its joint ordering.
    action_term = base_env.action_manager.get_term("arm_action")
    joint_names = list(action_term._joint_names)
    joint_ids = torch.as_tensor(
        action_term._joint_ids,
        dtype=torch.long,
        device=robot.data.joint_pos.device,
    )

    if len(joint_names) != action_term.action_dim:
        raise RuntimeError(
            f"Joint name count ({len(joint_names)}) does not match "
            f"action dimension ({action_term.action_dim})."
        )

    print(f"[EVAL] Action term joints: {joint_names}")

    body_ids, body_names = robot.find_bodies("openarm_hand")

    if len(body_ids) != 1:
        raise RuntimeError(
            f"Expected exactly one openarm_hand body, found: {body_names}"
        )

    ee_body_id = body_ids[0]

    print(f"[EVAL] End-effector body: {body_names[0]}")
    print(f"[EVAL] Simulation step: {dt:.6f} seconds")
    print(f"[EVAL] Requested duration: {args_cli.eval_seconds:.1f} seconds")

    # Reset environment and initialize evaluation
    obs = env.get_observations()
    max_steps = max(1, int(args_cli.eval_seconds / dt))

    position_errors = []
    orientation_errors = []
    records = []
    joint_records = []
    reset_steps_skipped = 0

    # Run policy and measure the actual end-effector pose
    with torch.inference_mode():
        for timestep in range(max_steps):
            if not simulation_app.is_running():
                print("[EVAL] Simulation app stopped early.")
                break

            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)

            # Skip samples returned after an automatic episode reset.
            if bool(dones[0].item()):
                reset_steps_skipped += 1
                continue

            # Read the current command and robot state
            command = base_env.command_manager.get_command("ee_pose")

            desired_pos_w, desired_quat_w = combine_frame_transforms(
                robot.data.root_pos_w,
                robot.data.root_quat_w,
                command[:, :3],
                command[:, 3:7],
            )

            actual_pos_w = robot.data.body_pos_w[:, ee_body_id]
            actual_quat_w = robot.data.body_quat_w[:, ee_body_id]

            # Position error in meters
            pos_error = torch.linalg.vector_norm(
                actual_pos_w - desired_pos_w, dim=-1
            )

            # Orientation error in radians
            ori_error = quat_error_magnitude(
                actual_quat_w, desired_quat_w
            )

            # This evaluation uses one environment
            p_err = float(pos_error[0].item())
            o_err = float(ori_error[0].item())

            actual_xyz = actual_pos_w[0].cpu().tolist()
            target_xyz = desired_pos_w[0].cpu().tolist()

            position_errors.append(p_err)
            orientation_errors.append(o_err)

            records.append([
                timestep,
                timestep * dt,
                p_err,
                o_err,
                o_err * 180.0 / 3.141592653589793,
                *actual_xyz,
                *target_xyz,
            ])

            # Capture joint diagnostics for this simulation step.
            actual_joint_pos = (
                robot.data.joint_pos[0, joint_ids].detach().cpu().tolist()
            )
            raw_joint_actions = (
                action_term.raw_actions[0].detach().cpu().tolist()
            )
            processed_joint_targets = (
                action_term.processed_actions[0].detach().cpu().tolist()
            )
            joint_soft_limits = (
                robot.data.soft_joint_pos_limits[0, joint_ids]
                .detach()
                .cpu()
                .tolist()
            )

            lower_limits = [limit[0] for limit in joint_soft_limits]
            upper_limits = [limit[1] for limit in joint_soft_limits]

            joint_records.append([
                timestep,
                timestep * dt,
                p_err,
                *actual_xyz,
                *target_xyz,
                *actual_joint_pos,
                *raw_joint_actions,
                *processed_joint_targets,
                *lower_limits,
                *upper_limits,
            ])

            if (timestep + 1) % max(1, int(5.0 / dt)) == 0:
                print(
                    f"[EVAL] {((timestep + 1) * dt):6.1f}s | "
                    f"Position error: {p_err:.4f} m | "
                    f"Orientation error: {o_err:.4f} rad"
                )

    print(f"[EVAL] Skipped {reset_steps_skipped} episode-reset samples.")

    # Save joint diagnostics to a separate CSV file.
    joint_output_csv = os.path.join(
        log_dir, "eval_reach_joint_diagnostics.csv"
    )

    joint_header = [
        "step",
        "sim_time_s",
        "position_error_m",
        "ee_actual_x",
        "ee_actual_y",
        "ee_actual_z",
        "ee_target_x",
        "ee_target_y",
        "ee_target_z",
    ]

    joint_header += [f"actual_{name}_rad" for name in joint_names]
    joint_header += [f"raw_action_{name}" for name in joint_names]
    joint_header += [f"target_{name}_rad" for name in joint_names]
    joint_header += [f"soft_lower_{name}_rad" for name in joint_names]
    joint_header += [f"soft_upper_{name}_rad" for name in joint_names]

    with open(joint_output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(joint_header)
        writer.writerows(joint_records)

    print(f"[EVAL] Joint diagnostics saved to: {joint_output_csv}")

    # Save per-step measurements
    output_csv = os.path.join(log_dir, "eval_reach_metrics.csv")

    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "step",
            "sim_time_s",
            "position_error_m",
            "orientation_error_rad",
            "orientation_error_deg",
            "actual_x",
            "actual_y",
            "actual_z",
            "target_x",
            "target_y",
            "target_z",
        ])
        writer.writerows(records)

    # Print summary statistics
    if position_errors:
        pos = torch.tensor(position_errors)
        ori = torch.tensor(orientation_errors)

        print("\\n========== REACH EVALUATION RESULTS ==========")
        print(f"Checkpoint: {resume_path}")
        print(f"Samples: {len(position_errors)}")
        print(f"Actual simulation duration: {len(position_errors) * dt:.2f} s")

        print("\\nPosition error (meters):")
        print(f"  Mean:   {pos.mean().item():.4f}")
        print(f"  Median: {pos.median().item():.4f}")
        print(f"  Std:    {pos.std(unbiased=False).item():.4f}")
        print(f"  Min:    {pos.min().item():.4f}")
        print(f"  Max:    {pos.max().item():.4f}")
        print(f"  <= 5 cm:  {(pos <= 0.05).float().mean().item() * 100:.2f}%")
        print(f"  <= 10 cm: {(pos <= 0.10).float().mean().item() * 100:.2f}%")

        print("\\nOrientation error:")
        print(f"  Mean: {ori.mean().item():.4f} rad "
              f"({ori.mean().item() * 180.0 / 3.141592653589793:.2f} deg)")
        print(f"  Max:  {ori.max().item():.4f} rad "
              f"({ori.max().item() * 180.0 / 3.141592653589793:.2f} deg)")

        print(f"\\nCSV saved to: {output_csv}")
        print("==============================================")
    else:
        print("[EVAL] No evaluation samples were collected.")

    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
