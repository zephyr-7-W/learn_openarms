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


def print_arm_state(robot, title):
    print(f"\n===== {title} =====")
    positions = robot.data.joint_pos[0].cpu().tolist()

    for i in range(7):
        print(f"{robot.joint_names[i]}: {math.degrees(positions[i]):.2f} deg")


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

    print_arm_state(robot, "INITIAL STATE")

    for i in range(7):
        joint_name = robot.joint_names[i]

        print(f"\n===== TEST {joint_name} =====")

        target = initial_target.clone()
        target[:, i] += math.radians(3.0)

        robot.set_joint_position_target(target)
        run_steps(sim, robot, dt, 180)

        actual = math.degrees(robot.data.joint_pos[0, i].item())
        print(f"After +3 deg command: {actual:.2f} deg")

        robot.set_joint_position_target(initial_target)
        run_steps(sim, robot, dt, 180)

        actual = math.degrees(robot.data.joint_pos[0, i].item())
        print(f"After return command: {actual:.2f} deg")

    print_arm_state(robot, "FINAL STATE")
    print("\n===== ALL JOINT TESTS COMPLETED =====")

    sim.stop()


if __name__ == "__main__":
    try:
        main()
    finally:
        app_launcher.app.close()
