import argparse
import json
import math
import socket
import threading

import torch
import gymnasium as gym

from isaaclab.app import AppLauncher


TCP_HOST = "127.0.0.1"
TCP_PORT = 8765


parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)

args = parser.parse_args([
    "--headless",
    "--livestream", "1",
    "--device", "cuda:0",
])

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import omni.usd
from pxr import Usd, UsdGeom

import isaaclab_tasks
import openarm.tasks

from openarm.tasks.manager_based.openarm_manipulation.unimanual.reach.config.joint_pos_env_cfg import (
    OpenArmReachEnvCfg_PLAY,
)


def tcp_server(joint_limits, targets, targets_lock, stop_event):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((TCP_HOST, TCP_PORT))
    server.listen(8)
    server.settimeout(0.5)

    print(
        f"TCP_CONTROL_LISTENING {TCP_HOST}:{TCP_PORT}",
        flush=True,
    )

    try:
        while not stop_event.is_set():
            try:
                conn, address = server.accept()
            except socket.timeout:
                continue

            with conn:
                conn.settimeout(2.0)

                try:
                    stream = conn.makefile("r", encoding="utf-8")
                    line = stream.readline()

                    if not line:
                        continue

                    request = json.loads(line)

                    joint_name = request.get("joint")
                    angle_deg = request.get("angle_deg")

                    if joint_name not in joint_limits:
                        response = {
                            "ok": False,
                            "error": "Unknown joint name",
                        }
                    elif (
                        isinstance(angle_deg, bool)
                        or not isinstance(angle_deg, (int, float))
                        or not math.isfinite(angle_deg)
                    ):
                        response = {
                            "ok": False,
                            "error": "angle_deg must be a finite number",
                        }
                    else:
                        lower_deg, upper_deg = joint_limits[joint_name]

                        if not lower_deg <= angle_deg <= upper_deg:
                            response = {
                                "ok": False,
                                "error": "Target angle is outside joint limits",
                                "min_deg": lower_deg,
                                "max_deg": upper_deg,
                            }
                        else:
                            with targets_lock:
                                targets[joint_name] = math.radians(
                                    float(angle_deg)
                                )

                            response = {
                                "ok": True,
                                "joint": joint_name,
                                "angle_deg": float(angle_deg),
                            }

                    conn.sendall(
                        (json.dumps(response) + "\n").encode("utf-8")
                    )

                except Exception as exc:
                    response = {
                        "ok": False,
                        "error": str(exc),
                    }
                    try:
                        conn.sendall(
                            (json.dumps(response) + "\n").encode("utf-8")
                        )
                    except OSError:
                        pass

    finally:
        server.close()
        print("TCP_CONTROL_STOPPED", flush=True)


def main():
    task_name = "Isaac-Reach-OpenArm-Play-v0"

    print("Creating OpenArm environment...", flush=True)

    env_cfg = OpenArmReachEnvCfg_PLAY()

    # Disable automatic episode timeout and random joint reset.
    env_cfg.terminations.time_out = None
    env_cfg.events.reset_robot_joints = None

    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = "cuda:0"
    env_cfg.sim.use_fabric = False

    env = gym.make(task_name, cfg=env_cfg)
    env.reset()

    unwrapped = env.unwrapped
    action_manager = unwrapped.action_manager
    action_term = action_manager.get_term("arm_action")

    # Read-only USD Stage hierarchy diagnostics.
    stage = omni.usd.get_context().get_stage()

    robot_roots = [
        prim for prim in stage.Traverse()
        if prim.GetName() == "Robot"
        and prim.GetPath().pathString.startswith("/World/envs/")
    ]

    print("\\n===== USD INSTANCE DIAGNOSTICS =====", flush=True)

    for root in robot_roots:
        for prim in Usd.PrimRange(
            root, Usd.TraverseInstanceProxies()
        ):
            path_string = prim.GetPath().pathString
            type_name = prim.GetTypeName()

            print(
                f"INSTANCE_CHECK: {path_string} "
                f"| type={type_name} "
                f"| instance={prim.IsInstance()} "
                f"| proxy={prim.IsInstanceProxy()} "
                f"| instanceable={prim.IsInstanceable()}",
                flush=True,
            )

    print("\\n===== USD VISUAL MESH TRANSFORMS =====", flush=True)

    for root in robot_roots:
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if prim.GetTypeName() != "Mesh":
                continue
            if "/visuals/" not in prim.GetPath().pathString:
                continue

            xformable = UsdGeom.Xformable(prim)
            local_matrix = xformable.GetLocalTransformation()
            world_matrix = xformable.ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )

            print(
                f"VISUAL_WORLD: {prim.GetPath()} "
                f"world_matrix={world_matrix}",
                flush=True,
            )

            print(
                f"VISUAL_MESH: {prim.GetPath()} "
                f"local_matrix={local_matrix}",
                flush=True,
            )

    print("\n===== USD ROBOT STAGE TREE =====", flush=True)

    if not robot_roots:
        print("No Robot root prim found under /World/envs", flush=True)

    for root in robot_roots:
        root_path = root.GetPath().pathString
        print(f"ROBOT_ROOT: {root_path}", flush=True)

        for prim in stage.Traverse():
            prim_path = prim.GetPath().pathString

            if not prim_path.startswith(root_path + "/"):
                continue

            type_name = prim.GetTypeName()

            try:
                visibility = UsdGeom.Imageable(prim).ComputeVisibility()
            except Exception:
                visibility = "N/A"

            print(
                f"PRIM: {prim_path} | type={type_name} "
                f"| visibility={visibility}",
                flush=True,
            )

            if type_name == "Mesh":
                xformable = UsdGeom.Xformable(prim)
                for op in xformable.GetOrderedXformOps():
                    print(
                        f"  XFORM_OP: {op.GetOpName()} "
                        f"| value={op.Get()}",
                        flush=True,
                    )

    # Read-only articulation structure diagnostics.
    robot = action_term._asset

    print("\\n===== ARTICULATION STRUCTURE =====", flush=True)
    print(f"robot_cfg_prim_path={robot.cfg.prim_path}", flush=True)
    print(f"joint_names={list(robot.data.joint_names)}", flush=True)
    print(f"body_names={list(robot.data.body_names)}", flush=True)

    try:
        print(
            f"body_pos_w_shape={tuple(robot.data.body_pos_w.shape)}",
            flush=True,
        )
    except Exception as exc:
        print(f"body_pos_w_error={exc}", flush=True)

    joint_names = list(action_term._joint_names)
    scale_values = action_term._scale[0].detach().cpu().tolist()
    offset_values = action_term._offset[0].detach().cpu().tolist()

    if action_term._clip is None:
        raise RuntimeError("arm_action has no joint position limits")

    clip_values = action_term._clip[0].detach().cpu().tolist()

    if len(joint_names) != 7:
        raise RuntimeError(
            f"Expected 7 arm joints, got {len(joint_names)}"
        )

    if action_manager.total_action_dim != 7:
        raise RuntimeError(
            f"Expected action dimension 7, "
            f"got {action_manager.total_action_dim}"
        )

    joint_limits = {}

    print("===== RUNTIME ARM ACTION =====", flush=True)

    for index, name in enumerate(joint_names):
        scale = float(scale_values[index])
        offset = float(offset_values[index])
        lower_rad = float(clip_values[index][0])
        upper_rad = float(clip_values[index][1])

        if abs(scale) < 1e-9:
            raise RuntimeError(f"Invalid action scale for {name}")

        joint_limits[name] = (
            math.degrees(lower_rad),
            math.degrees(upper_rad),
        )

        print(
            f"{index}: {name}, "
            f"scale={scale:.4f}, "
            f"offset_rad={offset:.6f}, "
            f"limit_deg=({joint_limits[name][0]:.2f}, "
            f"{joint_limits[name][1]:.2f})",
            flush=True,
        )

    print("===== ACTION CONFIGURATION =====", flush=True)
    print(
        f"num_envs={unwrapped.num_envs}, "
        f"action_dim={action_manager.total_action_dim}",
        flush=True,
    )

    actions = torch.zeros(
        (unwrapped.num_envs, action_manager.total_action_dim),
        device=unwrapped.device,
    )

    targets = {
        name: float(offset_values[index])
        for index, name in enumerate(joint_names)
    }

    targets_lock = threading.Lock()
    stop_event = threading.Event()

    server_thread = threading.Thread(
        target=tcp_server,
        args=(joint_limits, targets, targets_lock, stop_event),
        daemon=True,
    )
    server_thread.start()

    print("OPENARM WEB VIEW STARTED", flush=True)

    debug_counter = 0

    try:
        while simulation_app.is_running():
            with torch.inference_mode():
                with targets_lock:
                    current_targets = targets.copy()

                for index, name in enumerate(joint_names):
                    scale = float(scale_values[index])
                    offset = float(offset_values[index])
                    target = current_targets[name]

                    actions[0, index] = (target - offset) / scale

                env.step(actions)

                debug_counter += 1
                if debug_counter == 120:
                    import carb
                    from isaaclab.sim import SimulationContext

                    settings = carb.settings.get_settings()
                    sim_context = SimulationContext.instance()

                    print("\n===== LIVE RENDER STATE =====", flush=True)
                    for key in [
                        "/app/window/enabled",
                        "/app/livestream/enabled",
                        "/app/xr/enabled",
                        "/isaaclab/render/offscreen",
                        "/isaaclab/render/active_viewport",
                        "/isaaclab/render/rtx_sensors",
                        "/physics/fabricUpdateTransformations",
                    ]:
                        print(f"{key} = {settings.get(key)}", flush=True)

                    print("has_gui =", sim_context.has_gui(), flush=True)
                    print("render_mode =", sim_context.render_mode, flush=True)
                    print("render_viewport =", sim_context._render_viewport, flush=True)
                    print("offscreen_render =", sim_context._offscreen_render, flush=True)
                    print("fabric_enabled =", sim_context.is_fabric_enabled(), flush=True)

                if debug_counter % 120 == 0:
                    robot = action_term._asset
                    robot_joint_names = list(robot.data.joint_names)

                    actual_values = (
                        robot.data.joint_pos[0].detach().cpu().tolist()
                    )
                    target_values = (
                        robot.data.joint_pos_target[0].detach().cpu().tolist()
                    )
                    raw_values = (
                        action_term._raw_actions[0].detach().cpu().tolist()
                    )
                    processed_values = (
                        action_term._processed_actions[0].detach().cpu().tolist()
                    )

                    print(
                        "\\n===== OPENARM JOINT DIAGNOSTICS =====",
                        flush=True,
                    )

                    for i, name in enumerate(joint_names):
                        robot_index = robot_joint_names.index(name)

                        print(
                            f"{name}: "
                            f"web={math.degrees(current_targets[name]):.2f} deg, "
                            f"raw={raw_values[i]:.4f}, "
                            f"processed={math.degrees(processed_values[i]):.2f} deg, "
                            f"physx_target={math.degrees(target_values[robot_index]):.2f} deg, "
                            f"actual={math.degrees(actual_values[robot_index]):.2f} deg",
                            flush=True,
                        )

                    stage = omni.usd.get_context().get_stage()

                    link_path = "/World/envs/env_0/Robot/openarm_link4"
                    link_prim = stage.GetPrimAtPath(link_path)

                    visual_path = (
                        link_path
                        + "/visuals/openarm_link4_visual/mesh"
                    )
                    visual_prim = stage.GetPrimAtPath(visual_path)

                    cache = UsdGeom.XformCache(Usd.TimeCode.Default())

                    link_world = cache.GetLocalToWorldTransform(link_prim)
                    visual_world = cache.GetLocalToWorldTransform(visual_prim)

                    print(
                        "\\n===== RUNTIME USD LINK VS VISUAL =====",
                        flush=True,
                    )
                    print(f"USD_LINK_WORLD: {link_world}", flush=True)
                    print(f"USD_VISUAL_WORLD: {visual_world}", flush=True)

                    body_positions = (
                        robot.data.body_pos_w[0].detach().cpu().tolist()
                    )
                    body_quaternions = (
                        robot.data.body_quat_w[0].detach().cpu().tolist()
                    )

                    print(
                        "\\n===== OPENARM BODY WORLD POSITIONS =====",
                        flush=True,
                    )

                    for body_name, pos in zip(
                        robot.data.body_names, body_positions
                    ):
                        print(
                            f"{body_name}: "
                            f"x={pos[0]:.4f}, "
                            f"y={pos[1]:.4f}, "
                            f"z={pos[2]:.4f}",
                            flush=True,
                        )

                    print(
                        "\\n===== OPENARM BODY WORLD QUATERNIONS =====",
                        flush=True,
                    )

                    for body_name, quat in zip(
                        robot.data.body_names, body_quaternions
                    ):
                        print(
                            f"{body_name}: "
                            f"w={quat[0]:.5f}, "
                            f"x={quat[1]:.5f}, "
                            f"y={quat[2]:.5f}, "
                            f"z={quat[3]:.5f}",
                            flush=True,
                        )

    finally:
        stop_event.set()
        server_thread.join(timeout=2.0)
        env.close()


try:
    main()
finally:
    simulation_app.close()
