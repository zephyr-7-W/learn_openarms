"""Cartesian end-effector motion demo for the OpenArm USD scene.

Run this in Isaac Sim's Script Editor with the OpenArm scene open, then press
Play. The demo reads the seven revolute-joint axes directly from USD and uses
a damped-least-squares Jacobian IK controller. It moves the current tool frame
by a small world-space offset while preserving its measured orientation, then
returns to the starting pose. No URDF/Lula robot description is required.

This is an educational reach demo, not a collision-aware motion planner.
"""

import builtins
import time

import numpy as np
import omni
import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Gf, Usd, UsdPhysics, UsdGeom


ARM_ROOT = "/openarm"
JOINT_NAMES = ["openarm_joint%d" % i for i in range(1, 8)]
JOINT_PATHS = [ARM_ROOT + "/joints/" + name for name in JOINT_NAMES]
GRIPPER_NAME = "openarm_finger_joint1"

# Starting target is generated from the measured tool pose at Play. Change the
# offset (meters) to choose a different Cartesian goal. The tool orientation is
# held at its measured starting orientation; set a WXYZ quaternion below to
# request a specific world-space orientation instead.
TARGET_OFFSET_WORLD_M = np.array([0.04, 0.0, 0.0], dtype=float)
TARGET_ORIENTATION_WXYZ = None  # e.g. [1.0, 0.0, 0.0, 0.0]

POSITION_TOLERANCE_M = 0.008
ORIENTATION_TOLERANCE_RAD = 0.10
STABLE_FRAMES_REQUIRED = 15
MAX_JOINT_STEP_RAD = 0.025
DAMPING = 0.08
ROTATION_WEIGHT_M_PER_RAD = 0.15
MAX_PHASE_SECONDS = 20.0
TOOL_OFFSET_IN_LINK7_M = np.zeros(3, dtype=float)


_old = getattr(builtins, "_openarm_cartesian_ik_subscription", None)
if _old is not None:
    _old.unsubscribe()
    builtins._openarm_cartesian_ik_subscription = None

state = {
    "phase": "wait_for_play",
    "subscription": None,
    "finished": False,
    "robot": None,
    "joint_indices": None,
    "drives": None,
    "joint_prims": None,
    "tool_body_path": None,
    "start_position": None,
    "goal_position": None,
    "start_rotation": None,
    "goal_rotation": None,
    "phase_target_position": None,
    "phase_target_rotation": None,
    "phase_time": 0.0,
    "stable_frames": 0,
    "last_time": None,
    "last_report_time": 0.0,
}


def _vec3(value):
    return np.array([float(value[0]), float(value[1]), float(value[2])], dtype=float)


def _normalize(value):
    norm = float(np.linalg.norm(value))
    if norm < 1.0e-10:
        raise RuntimeError("Encountered a zero-length vector while building the Jacobian.")
    return value / norm


def _world_transform(prim_path):
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise RuntimeError("Missing prim: " + prim_path)
    return UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim)


def _rotation_matrix(matrix):
    # Gf uses row-vector transforms; transpose its 3x3 basis for NumPy column vectors.
    return np.array([[float(matrix[j][i]) for j in range(3)] for i in range(3)], dtype=float)


def _rotation_error(target, current):
    # Spatial rotation error in world coordinates, valid for small controller steps.
    return 0.5 * (
        np.cross(current[:, 0], target[:, 0])
        + np.cross(current[:, 1], target[:, 1])
        + np.cross(current[:, 2], target[:, 2])
    )


def _joint_world_axis_and_origin(joint_prim):
    rel0 = joint_prim.GetRelationship("physics:body0")
    bodies = rel0.GetTargets() if rel0 else []
    if not bodies:
        raise RuntimeError("Joint has no physics:body0: " + str(joint_prim.GetPath()))
    body_path = str(bodies[0])
    body_matrix = _world_transform(body_path)

    joint_api = UsdPhysics.RevoluteJoint(joint_prim)
    axis_value = joint_api.GetAxisAttr().Get()
    if isinstance(axis_value, str):
        axis_token = axis_value.upper()
        axis_map = {
            "X": np.array([1.0, 0.0, 0.0]),
            "Y": np.array([0.0, 1.0, 0.0]),
            "Z": np.array([0.0, 0.0, 1.0]),
        }
        if axis_token not in axis_map:
            raise RuntimeError("Unsupported revolute joint axis token: " + axis_value)
        axis_local = axis_map[axis_token]
    else:
        axis_local = _vec3(axis_value)
    local_pos = joint_api.GetLocalPos0Attr().Get()
    local_rot = joint_api.GetLocalRot0Attr().Get()
    if local_pos is None or local_rot is None:
        raise RuntimeError("Joint frame is incomplete: " + str(joint_prim.GetPath()))

    # Transform the joint's authored axis from joint frame to world frame.
    # USD joint local rotations are commonly Quatf, so match them with Vec3f.
    rotated_axis = local_rot.Transform(Gf.Vec3f(*axis_local.tolist()))
    world_axis = _normalize(_vec3(body_matrix.TransformDir(rotated_axis)))
    world_origin = _vec3(body_matrix.Transform(Gf.Vec3d(*_vec3(local_pos).tolist())))
    return world_axis, world_origin


def _tool_pose():
    matrix = _world_transform(state["tool_body_path"])
    local_tool = Gf.Vec3d(*TOOL_OFFSET_IN_LINK7_M.tolist())
    position = _vec3(matrix.Transform(local_tool))
    rotation = _rotation_matrix(matrix)
    return position, rotation


def _build_jacobian(tool_position):
    jacobian = np.zeros((6, 7), dtype=float)
    for index, joint_prim in enumerate(state["joint_prims"]):
        axis, origin = _joint_world_axis_and_origin(joint_prim)
        jacobian[:3, index] = np.cross(axis, tool_position - origin)
        jacobian[3:, index] = axis
    return jacobian


def _set_phase(name, position, rotation):
    state["phase"] = name
    state["phase_target_position"] = np.asarray(position, dtype=float).copy()
    state["phase_target_rotation"] = np.asarray(rotation, dtype=float).copy()
    state["phase_time"] = 0.0
    state["stable_frames"] = 0
    print("Cartesian phase %s target (m): %s" % (name, tuple(np.round(position, 4))))


def _stop(message):
    print(message)
    subscription = state["subscription"]
    if subscription is not None:
        subscription.unsubscribe()
        state["subscription"] = None
    if getattr(builtins, "_openarm_cartesian_ik_subscription", None) is subscription:
        builtins._openarm_cartesian_ik_subscription = None
    state["finished"] = True
    state["phase"] = "finished"


def _initialize():
    from isaacsim.core.prims import SingleArticulation

    stage = omni.usd.get_context().get_stage()
    if stage is None or not stage.GetPrimAtPath(ARM_ROOT).IsValid():
        raise RuntimeError("OpenArm articulation not found at " + ARM_ROOT)

    robot = SingleArticulation(prim_path=ARM_ROOT, name="openarm_cartesian_ik_demo")
    robot.initialize()
    if not robot.handles_initialized:
        raise RuntimeError("PhysX articulation handles are not initialized.")
    dof_names = list(robot.dof_names)
    missing = [name for name in JOINT_NAMES + [GRIPPER_NAME] if name not in dof_names]
    if missing:
        raise RuntimeError("Missing articulation DOFs: " + ", ".join(missing))

    joint_prims = []
    drives = []
    for path in JOINT_PATHS:
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise RuntimeError("Missing arm joint prim: " + path)
        drive = UsdPhysics.DriveAPI.Get(prim, "angular")
        if not drive or not drive.GetTargetPositionAttr().IsValid():
            raise RuntimeError("Missing angular drive target: " + path)
        joint_prims.append(prim)
        drives.append(drive)

    rel1 = joint_prims[-1].GetRelationship("physics:body1")
    bodies = rel1.GetTargets() if rel1 else []
    if not bodies:
        raise RuntimeError("Joint 7 does not identify its child link (physics:body1).")

    state["robot"] = robot
    state["joint_indices"] = np.array([dof_names.index(name) for name in JOINT_NAMES], dtype=int)
    state["drives"] = drives
    state["joint_prims"] = joint_prims
    state["tool_body_path"] = str(bodies[0])

    position, rotation = _tool_pose()
    state["start_position"] = position.copy()
    state["start_rotation"] = rotation.copy()
    state["goal_position"] = position + TARGET_OFFSET_WORLD_M
    if TARGET_ORIENTATION_WXYZ is None:
        state["goal_rotation"] = rotation.copy()
    else:
        w, x, y, z = [float(v) for v in TARGET_ORIENTATION_WXYZ]
        quaternion = Gf.Quatd(w, Gf.Vec3d(x, y, z))
        # Build the rotation with Gf's quaternion transform of the basis vectors.
        basis = [quaternion.Transform(Gf.Vec3d(1, 0, 0)),
                 quaternion.Transform(Gf.Vec3d(0, 1, 0)),
                 quaternion.Transform(Gf.Vec3d(0, 0, 1))]
        state["goal_rotation"] = np.column_stack([_vec3(v) for v in basis])

    print("Preflight: articulation and seven revolute joint frames READY")
    print("DOF order:", dof_names)
    print("Tool frame:", state["tool_body_path"])
    print("Tool start position (m):", tuple(np.round(position, 4)))
    print("Target position (m):", tuple(np.round(state["goal_position"], 4)))
    print("Orientation target: measured starting orientation" if TARGET_ORIENTATION_WXYZ is None else
          "Orientation target WXYZ: %s" % (TARGET_ORIENTATION_WXYZ,))
    _set_phase("move_to_cartesian_goal", state["goal_position"], state["goal_rotation"])


def _update(_event):
    if state["finished"]:
        return
    if not omni.timeline.get_timeline_interface().is_playing():
        state["last_time"] = time.perf_counter()
        return

    now = time.perf_counter()
    previous = state["last_time"]
    state["last_time"] = now
    dt = min(max(now - previous, 0.0), 0.05) if previous is not None else 0.0

    try:
        if state["phase"] == "wait_for_play":
            _initialize()
            return

        if state["phase"] == "settle_goal":
            return
        if state["phase"] == "settle_return":
            return

        state["phase_time"] += dt
        target_position = state["phase_target_position"]
        target_rotation = state["phase_target_rotation"]
        actual_position, actual_rotation = _tool_pose()
        position_error = target_position - actual_position
        orientation_error = _rotation_error(target_rotation, actual_rotation)
        position_norm = float(np.linalg.norm(position_error))
        orientation_norm = float(np.linalg.norm(orientation_error))

        jacobian = _build_jacobian(actual_position)
        weighted_jacobian = jacobian.copy()
        weighted_jacobian[3:, :] *= ROTATION_WEIGHT_M_PER_RAD
        weighted_error = np.concatenate((position_error, ROTATION_WEIGHT_M_PER_RAD * orientation_error))
        normal = weighted_jacobian @ weighted_jacobian.T + (DAMPING ** 2) * np.eye(6)
        delta_q = weighted_jacobian.T @ np.linalg.solve(normal, weighted_error)
        largest = float(np.max(np.abs(delta_q)))
        if largest > MAX_JOINT_STEP_RAD:
            delta_q *= MAX_JOINT_STEP_RAD / largest

        measured_rad = np.asarray(state["robot"].get_joint_positions(state["joint_indices"]), dtype=float)
        command_rad = measured_rad + delta_q
        for index, drive in enumerate(state["drives"]):
            drive.GetTargetPositionAttr().Set(float(np.degrees(command_rad[index])))

        settled = position_norm <= POSITION_TOLERANCE_M and orientation_norm <= ORIENTATION_TOLERANCE_RAD
        state["stable_frames"] = state["stable_frames"] + 1 if settled else 0
        if now - state["last_report_time"] > 1.0:
            print("%s: position error=%.4f m orientation error=%.4f rad stable=%d/%d" % (
                state["phase"], position_norm, orientation_norm,
                state["stable_frames"], STABLE_FRAMES_REQUIRED))
            state["last_report_time"] = now

        if state["stable_frames"] >= STABLE_FRAMES_REQUIRED:
            if state["phase"] == "move_to_cartesian_goal":
                _set_phase("return_to_start", state["start_position"], state["start_rotation"])
            else:
                _stop("===== CARTESIAN IK DEMO COMPLETE: returned to start pose =====")
        elif state["phase_time"] > MAX_PHASE_SECONDS:
            _stop("CARTESIAN IK TIMEOUT: target may be unreachable or singular; stopping safely.")
    except Exception as exc:
        _stop("CARTESIAN IK ERROR: %s" % exc)


app = omni.kit.app.get_app()
state["subscription"] = app.get_update_event_stream().create_subscription_to_pop(
    _update, name="OpenArm_Cartesian_IK_Demo"
)
builtins._openarm_cartesian_ik_subscription = state["subscription"]
print("Script loaded. Press Play to run the Cartesian IK reach-and-return demo.")
