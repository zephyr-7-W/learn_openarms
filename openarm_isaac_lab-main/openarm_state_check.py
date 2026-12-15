from isaaclab.app import AppLauncher

app_launcher = AppLauncher({"headless": True})

import torch
import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationContext
from isaaclab.assets import Articulation

from source.openarm.openarm.tasks.manager_based.openarm_manipulation.assets.openarm_unimanual import OPEN_ARM_CFG


def main():
    print("\n===== CREATE SIMULATION =====")

    sim_cfg = sim_utils.SimulationCfg(
        dt=1.0 / 120.0,
        device="cuda:0",
    )
    sim = SimulationContext(sim_cfg)

    ground_cfg = sim_utils.GroundPlaneCfg()
    ground_cfg.func("/World/GroundPlane", ground_cfg)

    light_cfg = sim_utils.DistantLightCfg(
        intensity=2000.0,
        color=(0.75, 0.75, 0.75),
    )
    light_cfg.func("/World/Light", light_cfg)

    print("\n===== SPAWN OPENARM =====")

    robot_cfg = OPEN_ARM_CFG.replace(
        prim_path="/World/OpenArm",
    )
    robot = Articulation(robot_cfg)

    print("\n===== RESET SIMULATION =====")
    sim.reset()

    dt = sim.get_physics_dt()

    for _ in range(30):
        sim.step()
        robot.update(dt)

    print("\n===== ROBOT INFORMATION =====")
    print("Number of joints:", robot.num_joints)
    print("Number of bodies:", robot.num_bodies)

    print("\n===== JOINT NAMES =====")
    for index, name in enumerate(robot.joint_names):
        print(f"{index}: {name}")

    print("\n===== BODY NAMES =====")
    for index, name in enumerate(robot.body_names):
        print(f"{index}: {name}")

    print("\n===== ACTUAL JOINT POSITIONS =====")
    positions = robot.data.joint_pos[0].cpu().tolist()
    velocities = robot.data.joint_vel[0].cpu().tolist()

    for name, pos, vel in zip(robot.joint_names, positions, velocities):
        print(
            f"{name}: "
            f"position={pos:.4f} rad, "
            f"velocity={vel:.4f} rad/s"
        )

    print("\n===== OPENARM STATE CHECK SUCCESS =====")

    sim.stop()


if __name__ == "__main__":
    try:
        main()
    finally:
        app_launcher.app.close()
