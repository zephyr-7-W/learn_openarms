"""Collision-aware OpenArm RRT reach demo for Isaac Sim 4.5+.

The planner uses Lula's RRT implementation. USD table/cube bounds are mirrored
as planning obstacles, while the robot description supplies arm geometry,
collision spheres, joint limits, and self-collision exclusions.
"""

from pathlib import Path
import builtins
import os

import numpy as np
import omni
import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Gf, PhysxSchema, Usd, UsdGeom


ARM_ROOT = "/openarm"
TOOL_FRAME = "openarm_link7"
TABLE_PATH = "/World/GraspDemo/Table"
CUBE_PATH = "/World/GraspDemo/GraspCube"
ARM_JOINT_NAMES = ["openarm_joint%d" % i for i in range(1, 8)]
# Isaac Sim's Script Editor may execute a temporary copy under /tmp/carb.*;
# __file__ therefore does not reliably point back to this workspace.
DEFAULT_CONFIG_DIR = Path("/home/zephyr/projects/Isaac_Sim/openarms/test/collision_avoidance")
CONFIG_DIR = Path(os.environ.get("OPENARM_LULA_CONFIG_DIR", str(DEFAULT_CONFIG_DIR))).expanduser()
URDF_PATH = CONFIG_DIR / "openarm.urdf"
ROBOT_DESCRIPTION_PATH = CONFIG_DIR / "openarm_robot_description.yaml"
RRT_CONFIG_PATH = CONFIG_DIR / "openarm_rrt_config.yaml"

TARGET_OFFSET_M = np.array([0.08, 0.0, 0.04], dtype=float)
OBSTACLE_MARGIN_M = 0.025
MAX_CSPACE_STEP_RAD = 0.025


old = getattr(builtins, "_openarm_collision_rrt_subscription", None)
if old is not None:
    old.unsubscribe()
    builtins._openarm_collision_rrt_subscription = None

state = {
    "phase": "wait_for_play",
    "robot": None,
    "rrt": None,
    "visualizer": None,
    "actions": [],
    "action_index": 0,
    "obstacle_objects": [],
    "subscription": None,
    "finished": False,
}


def _world_bounds(prim):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return np.asarray(bounds.GetMin(), dtype=float), np.asarray(bounds.GetMax(), dtype=float)


def _planning_obstacle(path, label):
    """Create an invisible cuboid proxy Lula can track as a world obstacle."""
    from omni.isaac.core.objects import VisualCuboid

    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        raise RuntimeError("Missing obstacle prim: " + path)
    lower, upper = _world_bounds(prim)
    center = (lower + upper) * 0.5
    size = upper - lower + 2.0 * OBSTACLE_MARGIN_M
    proxy_path = "/World/OpenArmRRTObstacles/" + label
    old_proxy = stage.GetPrimAtPath(proxy_path)
    if old_proxy.IsValid():
        stage.RemovePrim(proxy_path)
    proxy = VisualCuboid(
        prim_path=proxy_path,
        name="openarm_rrt_" + label,
        position=center,
        size=1.0,
        scale=size,
        color=np.array([0.9, 0.2, 0.1]),
    )
    proxy_prim = stage.GetPrimAtPath(proxy_path)
    visibility = proxy_prim.GetAttribute("visibility")
    if visibility:
        visibility.Set(UsdGeom.Tokens.invisible)
    state["obstacle_objects"].append(proxy)
    state["rrt"].add_obstacle(proxy)
    print("RRT obstacle %s center=%s size=%s (margin %.3f m)" % (
        label, tuple(np.round(center, 3)), tuple(np.round(size, 3)), OBSTACLE_MARGIN_M))


def _preflight_and_plan():
    print("Lula model config directory:", CONFIG_DIR)
    missing = [str(p) for p in (URDF_PATH, ROBOT_DESCRIPTION_PATH, RRT_CONFIG_PATH) if not p.is_file()]
    if missing:
        raise RuntimeError(
            "OpenArm Lula model files are missing. Generate them with Isaac Sim's "
            "Lula Robot Description Editor and save them in %s. Missing: %s" % (
                CONFIG_DIR, ", ".join(missing))
        )

    from isaacsim.core.prims import SingleArticulation
    from omni.isaac.motion_generation import PathPlannerVisualizer
    from omni.isaac.motion_generation.lula import RRT

    stage = omni.usd.get_context().get_stage()
    arm = stage.GetPrimAtPath(ARM_ROOT)
    if not arm.IsValid():
        raise RuntimeError("OpenArm articulation missing at " + ARM_ROOT)
    for path in (TABLE_PATH, CUBE_PATH):
        if not stage.GetPrimAtPath(path).IsValid():
            raise RuntimeError("Required scene obstacle missing: " + path)

    # Enable PhysX self-collision during execution as a second, runtime guard.
    articulation_api = PhysxSchema.PhysxArticulationAPI.Apply(arm)
    articulation_api.CreateEnabledSelfCollisionsAttr(True)

    robot = SingleArticulation(prim_path=ARM_ROOT, name="openarm_collision_rrt")
    robot.initialize()
    if not robot.handles_initialized:
        raise RuntimeError("PhysX articulation handles are not initialized.")
    missing_dofs = [name for name in ARM_JOINT_NAMES if name not in robot.dof_names]
    if missing_dofs:
        raise RuntimeError("Missing OpenArm DOFs: " + ", ".join(missing_dofs))

    rrt = RRT(
        robot_description_path=str(ROBOT_DESCRIPTION_PATH),
        urdf_path=str(URDF_PATH),
        rrt_config_path=str(RRT_CONFIG_PATH),
        end_effector_frame_name=TOOL_FRAME,
    )
    state["robot"] = robot
    state["rrt"] = rrt
    _planning_obstacle(TABLE_PATH, "table")
    _planning_obstacle(CUBE_PATH, "cube")

    link7 = stage.GetPrimAtPath(ARM_ROOT + "/" + TOOL_FRAME)
    if not link7.IsValid():
        raise RuntimeError("Tool frame missing: " + ARM_ROOT + "/" + TOOL_FRAME)
    tool_position = np.asarray(
        UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(link7).ExtractTranslation(),
        dtype=float,
    )
    target_position = tool_position + TARGET_OFFSET_M
    tool_rotation = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(link7).ExtractRotation()
    quaternion = tool_rotation.GetQuat()
    target_orientation = np.array([
        float(quaternion.GetReal()),
        float(quaternion.GetImaginary()[0]),
        float(quaternion.GetImaginary()[1]),
        float(quaternion.GetImaginary()[2]),
    ])
    rrt.set_end_effector_target(target_position, target_orientation)
    rrt.update_world()

    visualizer = PathPlannerVisualizer(robot, rrt)
    actions = visualizer.compute_plan_as_articulation_actions(
        max_cspace_dist=MAX_CSPACE_STEP_RAD
    )
    if not actions:
        raise RuntimeError("RRT found no collision-free path to the target.")

    state["visualizer"] = visualizer
    state["actions"] = list(actions)
    state["action_index"] = 0
    state["phase"] = "execute"
    print("Collision-aware RRT path planned: %d interpolated actions" % len(actions))
    print("Measured tool start (m):", tuple(np.round(tool_position, 4)))
    print("Tool target (m):", tuple(np.round(target_position, 4)))
    print("Collision model: table + cube proxy boxes, robot collision spheres, self-collision pairs")


def _update(_event):
    if state["finished"] or not omni.timeline.get_timeline_interface().is_playing():
        return
    try:
        if state["phase"] == "wait_for_play":
            _preflight_and_plan()
            return
        if state["phase"] == "execute":
            actions = state["actions"]
            index = state["action_index"]
            if index >= len(actions):
                state["phase"] = "complete"
                state["finished"] = True
                print("===== COLLISION-AWARE RRT REACH COMPLETE =====")
                return
            state["robot"].apply_action(actions[index])
            state["action_index"] = index + 1
    except Exception as exc:
        state["finished"] = True
        state["phase"] = "failed"
        print("COLLISION-AWARE RRT ERROR: %s" % exc)


app = omni.kit.app.get_app()
state["subscription"] = app.get_update_event_stream().create_subscription_to_pop(
    _update, name="OpenArm_Collision_Aware_RRT"
)
builtins._openarm_collision_rrt_subscription = state["subscription"]
print("Collision-aware RRT script loaded. Press Play to run preflight and plan.")
