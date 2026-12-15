"""OpenArm pick, place, and return-home sequence for Isaac Sim Script Editor.

Before running this script:
1. Load the OpenArm scene and run 10_GRASP_DEMO_SCENE_CREATED.py once.
2. Run this script, then press Play if the timeline is stopped.

The arm first moves smoothly from its current commanded pose to PREGRASP_DEG.
The place pose and grasp poses are the poses already used by tests 17-21.
This controller drives the existing USD joint drives; it does not create an
artificial attachment between the gripper and the cube.
"""

import time
import builtins

import numpy as np
import omni
import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Usd, UsdGeom, UsdPhysics


# ---------------------------------------------------------------------------
# USD paths
# ---------------------------------------------------------------------------
JOINT_PATHS = [
    "/openarm/joints/openarm_joint1",
    "/openarm/joints/openarm_joint2",
    "/openarm/joints/openarm_joint3",
    "/openarm/joints/openarm_joint4",
    "/openarm/joints/openarm_joint5",
    "/openarm/joints/openarm_joint6",
    "/openarm/joints/openarm_joint7",
]
GRIPPER_PATH = "/openarm/joints/openarm_finger_joint1"
TABLE_PATH = "/World/GraspDemo/Table"
CUBE_PATH = "/World/GraspDemo/GraspCube"


# ---------------------------------------------------------------------------
# Poses (angular drive targets use degrees; gripper drive uses meters)
# ---------------------------------------------------------------------------
PREGRASP_DEG = np.array(
    [-0.030, 0.062, 0.051, 67.715, 0.035, 0.265, -62.001], dtype=float
)
LOWER_DEG = np.array(
    [-7.477, -9.401, 15.155, 104.664, -6.821, 9.952, -27.933], dtype=float
)
PLACE_DEG = np.array(
    [-46.7237, 47.1844, 34.4639, 51.3376, 37.2112, 3.7879, -45.4395],
    dtype=float,
)

# Default OpenArm pose from openarm_unimanual.py. This is the final home pose.
HOME_DEG = np.array([90.0, 0.0, -90.0, 90.0, 0.0, 0.0, 0.0], dtype=float)

OPEN_POSITION_M = 0.043
CLOSE_POSITION_M = 0.001


# ---------------------------------------------------------------------------
# Phase durations (seconds while the timeline is playing)
# ---------------------------------------------------------------------------
STARTUP_SETTLE_SECONDS = 0.8
STARTUP_ALIGN_SECONDS = 6.0
LOWER_SECONDS = 3.0
CLOSE_SECONDS = 1.5
GRASP_HOLD_SECONDS = 0.8
LIFT_SECONDS = 3.0
TRANSFER_SECONDS = 12.0
PLACE_SETTLE_SECONDS = 2.5
RELEASE_SETTLE_SECONDS = 1.2
GRASP_VERIFY_SECONDS = 0.6
RETREAT_SECONDS = 3.0
RETURN_TO_PREGRASP_SECONDS = 8.0
RETURN_HOME_SECONDS = 8.0

PATH_POINTS = 200
RETREAT_POINTS = 30


def smoothstep(value):
    """Cubic easing with zero velocity at both ends."""
    value = max(0.0, min(1.0, float(value)))
    return value * value * (3.0 - 2.0 * value)


def set_arm_pose(degrees, drives):
    for value, drive in zip(degrees, drives):
        drive.GetTargetPositionAttr().Set(float(value))


def interpolate_arm(start_degrees, end_degrees, progress, drives):
    eased = smoothstep(progress)
    pose = start_degrees + eased * (end_degrees - start_degrees)
    set_arm_pose(pose, drives)


def build_place_path():
    """Build a smooth joint-space path from pregrasp to the configured place pose."""
    path = []
    for index in range(PATH_POINTS + 1):
        progress = index / PATH_POINTS
        eased = smoothstep(progress)
        path.append(PREGRASP_DEG + eased * (PLACE_DEG - PREGRASP_DEG))
    return np.asarray(path)


PLACE_PATH_DEG = build_place_path()
print("Pick/place path points:", len(PLACE_PATH_DEG))
print(
    "Maximum adjacent path step (deg):",
    float(np.max(np.abs(np.diff(PLACE_PATH_DEG, axis=0)))),
)


# Stop a previous copy, including one launched from a separate Script Editor
# execution namespace in the same Isaac Sim Python process.
_previous_builtin_subscription = getattr(
    builtins, "_openarm_pick_place_subscription", None
)
if _previous_builtin_subscription is not None:
    _previous_builtin_subscription.unsubscribe()
    builtins._openarm_pick_place_subscription = None

_previous_state = globals().get("state")
if isinstance(_previous_state, dict):
    _previous_subscription = _previous_state.get("subscription")
    if (
        _previous_subscription is not None
        and _previous_subscription is not _previous_builtin_subscription
    ):
        _previous_subscription.unsubscribe()

state = {
    "phase": "wait_for_play",
    "phase_elapsed": 0.0,
    "last_wall_time": None,
    "last_progress_log": -1,
    "last_index": -1,
    "subscription": None,
    "finished": False,
    "arm_drives": None,
    "gripper_attr": None,
    "startup_pose": None,
    "table_min": None,
    "table_max": None,
    "cube_initial_position": None,
    "lift_reference_z": None,
    "cube_max_lift_z": None,
    "grasp_verified": False,
    "place_verified": False,
    "release_sample_position": None,
}


def stop_controller():
    subscription = state["subscription"]
    if subscription is not None:
        subscription.unsubscribe()
        state["subscription"] = None
        if getattr(builtins, "_openarm_pick_place_subscription", None) is subscription:
            builtins._openarm_pick_place_subscription = None
    state["finished"] = True


def get_world_position(prim_path):
    """Return a fresh world-space XYZ position from the current USD stage."""
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise RuntimeError("Prim disappeared during simulation: " + prim_path)
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    translation = cache.GetLocalToWorldTransform(prim).ExtractTranslation()
    return tuple(float(translation[i]) for i in range(3))


def cube_is_on_demo_table(position):
    """Check that the cube center is over the top of the demo table."""
    min_bound = state["table_min"]
    max_bound = state["table_max"]
    # Demo cube is 4 cm wide. Keep its center at least 2 cm inside the table.
    half_cube = 0.02
    x, y, z = position
    return (
        min_bound[0] + half_cube <= x <= max_bound[0] - half_cube
        and min_bound[1] + half_cube <= y <= max_bound[1] - half_cube
        and max_bound[2] - 0.025 <= z <= max_bound[2] + 0.12
    )


def load_and_check_scene():
    """Resolve all required USD prims before issuing any motion target."""
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("No USD stage is open.")

    arm_drives = []
    startup_targets = []
    for path in JOINT_PATHS:
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise RuntimeError("Missing arm joint: " + path)
        drive = UsdPhysics.DriveAPI.Get(prim, "angular")
        if not drive or not drive.GetTargetPositionAttr().IsValid():
            raise RuntimeError("Missing angular drive/target: " + path)
        arm_drives.append(drive)
        target_value = drive.GetTargetPositionAttr().Get()
        if target_value is None or not np.isfinite(float(target_value)):
            target_value = HOME_DEG[len(startup_targets)]
        startup_targets.append(float(target_value))

    gripper_prim = stage.GetPrimAtPath(GRIPPER_PATH)
    if not gripper_prim.IsValid():
        raise RuntimeError("Missing gripper joint: " + GRIPPER_PATH)
    gripper_drive = UsdPhysics.DriveAPI.Get(gripper_prim, "linear")
    if not gripper_drive or not gripper_drive.GetTargetPositionAttr().IsValid():
        raise RuntimeError("Missing gripper linear drive/target: " + GRIPPER_PATH)

    table_prim = stage.GetPrimAtPath(TABLE_PATH)
    if not table_prim.IsValid():
        raise RuntimeError(
            "Demo table not found. Run test/10_GRASP_DEMO_SCENE_CREATED.py first."
        )
    if not table_prim.HasAPI(UsdPhysics.CollisionAPI):
        raise RuntimeError("Demo table has no collision API: " + TABLE_PATH)

    bounds_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]
    )
    table_range = bounds_cache.ComputeWorldBound(table_prim).ComputeAlignedRange()
    table_min = table_range.GetMin()
    table_max = table_range.GetMax()
    state["table_min"] = tuple(float(table_min[i]) for i in range(3))
    state["table_max"] = tuple(float(table_max[i]) for i in range(3))

    cube_prim = stage.GetPrimAtPath(CUBE_PATH)
    if not cube_prim.IsValid():
        raise RuntimeError(
            "Demo cube not found. Run test/10_GRASP_DEMO_SCENE_CREATED.py first."
        )
    if not cube_prim.HasAPI(UsdPhysics.CollisionAPI):
        raise RuntimeError("Demo cube has no collision API: " + CUBE_PATH)
    if not cube_prim.HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError("Demo cube is not a rigid body: " + CUBE_PATH)

    state["arm_drives"] = arm_drives
    state["gripper_attr"] = gripper_drive.GetTargetPositionAttr()
    state["startup_pose"] = np.asarray(startup_targets, dtype=float)
    state["cube_initial_position"] = get_world_position(CUBE_PATH)
    print("Preflight: 7 arm drives, gripper drive, table, and dynamic cube READY")
    print("Cube start position (m):", tuple(round(v, 4) for v in state["cube_initial_position"]))
    print("Table world bounds (m):", state["table_min"], "to", state["table_max"])


def enter_phase(phase):
    state["phase"] = phase
    state["phase_elapsed"] = 0.0
    state["last_progress_log"] = -1
    state["last_index"] = -1


def update_sequence(_event):
    if state["finished"]:
        return

    timeline = omni.timeline.get_timeline_interface()
    wall_time = time.perf_counter()
    if not timeline.is_playing():
        # Reset the wall-clock baseline so a pause cannot advance a phase timer.
        state["last_wall_time"] = wall_time
        return

    previous_wall_time = state["last_wall_time"]
    state["last_wall_time"] = wall_time
    if previous_wall_time is not None and state["phase"] != "wait_for_play":
        state["phase_elapsed"] += max(0.0, wall_time - previous_wall_time)

    try:
        if state["phase"] == "wait_for_play":
            load_and_check_scene()
            start_error = float(np.max(np.abs(state["startup_pose"] - PREGRASP_DEG)))
            if start_error <= 0.5:
                enter_phase("startup_settle")
                print("Current joint targets already match PREGRASP (max error %.2f deg)." % start_error)
            else:
                enter_phase("align_pregrasp")
                print(
                    "Smoothly aligning from current joint targets to PREGRASP over %.1f s."
                    % STARTUP_ALIGN_SECONDS
                )
            print("===== PICK AND PLACE STARTED =====")
            print("Sequence: align -> settle -> lower -> close -> lift -> place -> release -> home")
            return

        elapsed = state["phase_elapsed"]
        arm_drives = state["arm_drives"]
        gripper_attr = state["gripper_attr"]
        phase = state["phase"]

        if phase == "align_pregrasp":
            progress = min(elapsed / STARTUP_ALIGN_SECONDS, 1.0)
            interpolate_arm(state["startup_pose"], PREGRASP_DEG, progress, arm_drives)
            gripper_attr.Set(OPEN_POSITION_M)
            if progress >= 1.0:
                set_arm_pose(PREGRASP_DEG, arm_drives)
                enter_phase("startup_settle")
                print("PREGRASP reached smoothly; stabilizing before the pick.")

        elif phase == "startup_settle":
            # Apply the known starting targets once, then let PhysX settle before motion.
            if state["last_index"] < 0:
                set_arm_pose(PREGRASP_DEG, arm_drives)
                gripper_attr.Set(OPEN_POSITION_M)
                state["last_index"] = 0
            if elapsed >= STARTUP_SETTLE_SECONDS:
                enter_phase("lower")
                print("Startup settle complete; lower phase running (%0.1f s)." % LOWER_SECONDS)

        elif phase == "lower":
            progress = min(elapsed / LOWER_SECONDS, 1.0)
            interpolate_arm(PREGRASP_DEG, LOWER_DEG, progress, arm_drives)
            gripper_attr.Set(OPEN_POSITION_M)
            if progress >= 1.0:
                set_arm_pose(LOWER_DEG, arm_drives)
                enter_phase("close")
                print("Arm at grasp pose; closing gripper.")
            else:
                progress_bucket = int(elapsed)
                if progress_bucket > state["last_progress_log"]:
                    state["last_progress_log"] = progress_bucket
                    print("Lower phase progress: %d%%" % int(progress * 100))

        elif phase == "close":
            gripper_attr.Set(CLOSE_POSITION_M)
            if elapsed >= CLOSE_SECONDS:
                enter_phase("grasp_hold")
                print("Gripper close command held.")

        elif phase == "grasp_hold":
            gripper_attr.Set(CLOSE_POSITION_M)
            if elapsed >= GRASP_HOLD_SECONDS:
                cube_position = get_world_position(CUBE_PATH)
                state["lift_reference_z"] = cube_position[2]
                state["cube_max_lift_z"] = cube_position[2]
                enter_phase("lift")
                print("Lifting cube toward pregrasp height.")

        elif phase == "lift":
            progress = min(elapsed / LIFT_SECONDS, 1.0)
            interpolate_arm(LOWER_DEG, PREGRASP_DEG, progress, arm_drives)
            gripper_attr.Set(CLOSE_POSITION_M)
            cube_position = get_world_position(CUBE_PATH)
            state["cube_max_lift_z"] = max(state["cube_max_lift_z"], cube_position[2])
            if progress >= 1.0:
                set_arm_pose(PREGRASP_DEG, arm_drives)
                enter_phase("verify_grasp")
                print("Lift motion complete; checking whether the cube followed the gripper.")

        elif phase == "verify_grasp":
            set_arm_pose(PREGRASP_DEG, arm_drives)
            gripper_attr.Set(CLOSE_POSITION_M)
            cube_position = get_world_position(CUBE_PATH)
            state["cube_max_lift_z"] = max(state["cube_max_lift_z"], cube_position[2])
            if elapsed >= GRASP_VERIFY_SECONDS:
                max_lift_delta = state["cube_max_lift_z"] - state["lift_reference_z"]
                held_lift_delta = cube_position[2] - state["lift_reference_z"]
                print(
                    "Cube lift check (m): max=%.4f, held=%.4f"
                    % (max_lift_delta, held_lift_delta)
                )
                if max_lift_delta < 0.025 or held_lift_delta < 0.015:
                    print("GRASP VERIFICATION FAILED: cube did not rise enough; skipping transfer.")
                    gripper_attr.Set(OPEN_POSITION_M)
                    stop_controller()
                    return
                state["grasp_verified"] = True
                enter_phase("transfer")
                print("Grasp verified; moving to place pose.")

        elif phase == "transfer":
            progress = min(elapsed / TRANSFER_SECONDS, 1.0)
            index = min(int(progress * PATH_POINTS), PATH_POINTS)
            if index != state["last_index"]:
                set_arm_pose(PLACE_PATH_DEG[index], arm_drives)
                state["last_index"] = index
            gripper_attr.Set(CLOSE_POSITION_M)
            if progress >= 1.0:
                set_arm_pose(PLACE_DEG, arm_drives)
                enter_phase("place_settle")
                print("At configured place pose; allowing motion to settle.")

        elif phase == "place_settle":
            set_arm_pose(PLACE_DEG, arm_drives)
            gripper_attr.Set(CLOSE_POSITION_M)
            if elapsed >= PLACE_SETTLE_SECONDS:
                gripper_attr.Set(OPEN_POSITION_M)
                enter_phase("release_settle")
                print("Gripper opened; releasing cube.")

        elif phase == "release_settle":
            set_arm_pose(PLACE_DEG, arm_drives)
            gripper_attr.Set(OPEN_POSITION_M)
            cube_position = get_world_position(CUBE_PATH)
            if (
                elapsed >= RELEASE_SETTLE_SECONDS * 0.5
                and state["release_sample_position"] is None
            ):
                state["release_sample_position"] = cube_position
            if elapsed >= RELEASE_SETTLE_SECONDS:
                start_position = state["release_sample_position"]
                drift = float(
                    np.linalg.norm(
                        np.asarray(cube_position) - np.asarray(start_position)
                    )
                ) if start_position is not None else float("inf")
                on_table = cube_is_on_demo_table(cube_position)
                state["place_verified"] = on_table and drift <= 0.02
                print("Cube position after release (m):", tuple(round(v, 4) for v in cube_position))
                if state["place_verified"]:
                    print("PLACE VERIFICATION: on table and stable (drift %.4f m)." % drift)
                else:
                    print(
                        "PLACE VERIFICATION FAILED: on_table=%s, drift=%.4f m (limit 0.0200 m)."
                        % (on_table, drift)
                    )
                enter_phase("retreat")
                print("Release wait complete; retreating from place pose.")

        elif phase == "retreat":
            progress = min(elapsed / RETREAT_SECONDS, 1.0)
            offset = int(progress * RETREAT_POINTS)
            index = PATH_POINTS - offset
            set_arm_pose(PLACE_PATH_DEG[index], arm_drives)
            gripper_attr.Set(OPEN_POSITION_M)
            if progress >= 1.0:
                set_arm_pose(PLACE_PATH_DEG[PATH_POINTS - RETREAT_POINTS], arm_drives)
                enter_phase("return_pregrasp")
                print("Short retreat complete; returning along approach path.")

        elif phase == "return_pregrasp":
            progress = min(elapsed / RETURN_TO_PREGRASP_SECONDS, 1.0)
            start_index = PATH_POINTS - RETREAT_POINTS
            index = start_index - int(progress * start_index)
            set_arm_pose(PLACE_PATH_DEG[index], arm_drives)
            gripper_attr.Set(OPEN_POSITION_M)
            if progress >= 1.0:
                set_arm_pose(PREGRASP_DEG, arm_drives)
                enter_phase("return_home")
                print("Back at pregrasp; moving to home pose.")

        elif phase == "return_home":
            progress = min(elapsed / RETURN_HOME_SECONDS, 1.0)
            interpolate_arm(PREGRASP_DEG, HOME_DEG, progress, arm_drives)
            gripper_attr.Set(OPEN_POSITION_M)
            if progress >= 1.0:
                set_arm_pose(HOME_DEG, arm_drives)
                enter_phase("complete")
                print("===== PICK/PLACE SEQUENCE FINISHED =====")
                print("Grasp verified:", state["grasp_verified"])
                print("Place verified:", state["place_verified"])
                print("Gripper: OPEN; arm: HOME")
                stop_controller()

    except Exception as exc:
        print("PICK/PLACE CONTROLLER ERROR:", str(exc))
        print("No further targets will be issued. Inspect the stage and console.")
        stop_controller()


app = omni.kit.app.get_app()
state["subscription"] = app.get_update_event_stream().create_subscription_to_pop(
    update_sequence,
    name="OpenArm_PickPlace_ReturnHome",
)
builtins._openarm_pick_place_subscription = state["subscription"]
print("Script loaded. Start the timeline to run the preflight and sequence.")
