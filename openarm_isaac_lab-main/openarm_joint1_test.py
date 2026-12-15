import math

from isaaclab.app import AppLauncher

app_launcher = AppLauncher({"headless": True})

import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationContext
from isaaclab.assets import Articulation

from source.openarm.openarm.tasks.manager_based.openarm_manipulation.assets.openarm_unimanual import OPEN_ARM_CFG


def print_joint_state(robot, title):
    print(f"\n===== {title} =====")

    positions = robot.data.joint_pos[0].cpu().tolist()

    for name, position in zip(robot.joint_names, positions):
        print(f"{name}: {math.degrees(position):.2f} deg")


def run_steps(sim, robot, dt, steps):
    for _ in range(steps):
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)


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

    robot = Articulation(
        OPEN_ARM_CFG.replace(
            prim_path="/World/OpenArm",
        )
    )

    sim.reset()

    # Explicitly reset the articulation to its configured initial state.
    robot.reset()

    dt = sim.get_physics_dt()

    initial_target = robot.data.default_joint_pos.clone()
    robot.set_joint_position_target(initial_target)

    # Allow the robot to settle at its initial pose.
    run_steps(sim, robot, dt, 120)

    print_joint_state(robot, "INITIAL JOINT STATE")

    # Move joint1 by a small amount: +5 degrees.
    target = initial_target.clone()
    target[:, 0] += math.radians(5.0)

    print("\n===== MOVE JOINT1 +5 DEGREES =====")
    robot.set_joint_position_target(target)
    run_steps(sim, robot, dt, 240)

    print_joint_state(robot, "AFTER MOVEMENT")

    # Return all joints to their configured initial positions.
    print("\n===== RETURN TO INITIAL POSITION =====")
    robot.set_joint_position_target(initial_target)
    run_steps(sim, robot, dt, 240)

    print_joint_state(robot, "FINAL JOINT STATE")

    print("\n===== JOINT1 TEST COMPLETED =====")

    sim.stop()


if __name__ == "__main__":
    try:
        main()
    finally:
        app_launcher.app.close()
