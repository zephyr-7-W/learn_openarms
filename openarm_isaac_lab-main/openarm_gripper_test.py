import math

from isaaclab.app import AppLauncher

app_launcher = AppLauncher({"headless": True})

import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationContext
from isaaclab.assets import Articulation

from source.openarm.openarm.tasks.manager_based.openarm_manipulation.assets.openarm_unimanual import OPEN_ARM_CFG


def run_steps(sim, robot, dt, steps):
    for _ in range(steps):
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)


def print_gripper_state(robot, title):
    print(f"\n===== {title} =====")

    for i, name in enumerate(robot.joint_names):
        if "finger" in name:
            position = robot.data.joint_pos[0, i].item()
            print(f"{name}: {position:.5f} rad ({math.degrees(position):.2f} deg)")


def main():
    sim = SimulationContext(
        sim_utils.SimulationCfg(
            dt=1.0 / 120.0,
            device="cuda:0",
        )
    )

    ground = sim_utils.GroundPlaneCfg()
    ground.func("/World/GroundPlane", ground)

    light = sim_utils.DistantLightCfg(intensity=2000.0)
    light.func("/World/Light", light)

    robot = Articulation(
        OPEN_ARM_CFG.replace(prim_path="/World/OpenArm")
    )

    sim.reset()
    robot.reset()

    dt = sim.get_physics_dt()

    initial_target = robot.data.default_joint_pos.clone()

    robot.set_joint_position_target(initial_target)
    run_steps(sim, robot, dt, 180)

    print_gripper_state(robot, "INITIAL GRIPPER STATE")

    # Move both fingers toward the closed position.
    close_target = initial_target.clone()
    close_target[:, 7] = 0.02
    close_target[:, 8] = 0.02

    print("\n===== MOVE GRIPPER TOWARD CLOSED POSITION =====")
    robot.set_joint_position_target(close_target)
    run_steps(sim, robot, dt, 240)

    print_gripper_state(robot, "CLOSED TARGET STATE")

    # Return both fingers to the initial open position.
    print("\n===== OPEN GRIPPER =====")
    robot.set_joint_position_target(initial_target)
    run_steps(sim, robot, dt, 240)

    print_gripper_state(robot, "FINAL GRIPPER STATE")

    print("\n===== GRIPPER TEST COMPLETED =====")

    sim.stop()


if __name__ == "__main__":
    try:
        main()
    finally:
        app_launcher.app.close()
