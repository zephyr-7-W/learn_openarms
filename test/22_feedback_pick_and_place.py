"""Feedback-based OpenArm pick/place controller for Isaac Sim Script Editor.

Run 10_GRASP_DEMO_SCENE_CREATED.py once to create the table and dynamic cube,
then run this script and press Play. The controller reads actual articulation
positions and velocities from PhysX. Arm phases only advance after all seven
measured joint positions are within tolerance and settled for several frames.

Joint target/actual/error/velocity samples are written to:
    /tmp/openarm_feedback_pick_place.csv

Isaac Sim 4.5 API used here: isaacsim.core.prims.SingleArticulation.
Angular measurements from that API are radians; this script logs degrees.
"""

import builtins
import csv
import time

import numpy as np
import omni
import omni.kit.app
import omni.timeline
import omni.usd
from isaacsim.core.prims import SingleArticulation
from pxr import Usd, UsdGeom, UsdPhysics


# ---------------------------------------------------------------------------
# Scene paths and joint names
# ---------------------------------------------------------------------------
ARM_ROOT = "/openarm"
JOINT_NAMES = [f"openarm_joint{i}" for i in range(1, 8)]
JOINT_PATHS = [f"{ARM_ROOT}/joints/{name}" for name in JOINT_NAMES]
GRIPPER_NAME = "openarm_finger_joint1"
GRIPPER_PATH = f"{ARM_ROOT}/joints/{GRIPPER_NAME}"
TABLE_PATH = "/World/GraspDemo/Table"
CUBE_PATH = "/World/GraspDemo/GraspCube"


# ---------------------------------------------------------------------------
# Joint poses inherited from the previously validated sequence (degrees)
# ---------------------------------------------------------------------------
HOME_DEG = np.array([90.0, 0.0, -90.0, 90.0, 0.0, 0.0, 0.0], dtype=float)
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

OPEN_POSITION_M = 0.043
CLOSE_POSITION_M = 0.001


# ---------------------------------------------------------------------------
# Trajectory timing and feedback thresholds
# ---------------------------------------------------------------------------
ALIGN_SECONDS = 6.0
LOWER_SECONDS = 3.0
LIFT_SECONDS = 3.0
TRANSFER_SECONDS = 12.0
RETREAT_SECONDS = 3.0
RETURN_PREGRASP_SECONDS = 8.0
RETURN_HOME_SECONDS = 8.0
CLOSE_MIN_SECONDS = 1.2
CLOSE_TIMEOUT_SECONDS = 4.0
OPEN_TIMEOUT_SECONDS = 4.0
PLACE_SETTLE_SECONDS = 2.5
RELEASE_SETTLE_SECONDS = 1.2
GRASP_VERIFY_SECONDS = 0.6

ARM_POSITION_TOL_DEG = 1.5
# The measured joint velocity in the first feedback run settled around
# 3.168 deg/s while position error was below 0.7 deg. Keep a modest margin.
ARM_VELOCITY_TOL_DEG_S = 4.0
GRIPPER_POSITION_TOL_M = 0.003
GRIPPER_VELOCITY_TOL_M_S = 0.01
STABLE_FRAMES = 12
MAX_SETTLE_SECONDS = 10.0
LOG_INTERVAL_SECONDS = 0.2
LOG_PATH = "/tmp/openarm_feedback_pick_and_place.csv"

PATH_POINTS = 200
RETREAT_POINTS = 30


def smoothstep(value):
    value = max(0.0, min(1.0, float(value)))
    return value * value * (3.0 - 2.0 * value)


def build_place_path():
    points = []
    for index in range(PATH_POINTS + 1):
        progress = index / PATH_POINTS
        points.append(PREGRASP_DEG + smoothstep(progress) * (PLACE_DEG - PREGRASP_DEG))
    return np.asarray(points)


PLACE_PATH_DEG = build_place_path()


# Stop an earlier copy of this feedback script if it is re-run in the same
# Isaac Sim Python process.
_old_subscription = getattr(builtins, "_openarm_feedback_pick_place_subscription", None)
if _old_subscription is not None:
    _old_subscription.unsubscribe()
    builtins._openarm_feedback_pick_place_subscription = None

state = {
    "phase": "wait_for_play",
    "phase_elapsed": 0.0,
    "last_wall_time": None,
    "last_log_time": 0.0,
    "last_progress_bucket": -1,
    "settle_frames": 0,
    "finished": False,
    "subscription": None,
    "articulation": None,
    "joint_indices": None,
    "gripper_index": None,
    "arm_drives": None,
    "gripper_attr": None,
    "target_deg": None,
    "move_start_deg": None,
    "move_target_deg": None,
    "move_duration": 0.0,
    "move_timeout": 0.0,
    "move_next_phase": None,
    "move_log": None,
    "table_min": None,
    "table_max": None,
    "cube_start_position": None,
    "lift_reference_z": None,
    "cube_max_lift_z": None,
    "grasp_verified": False,
    "place_verified": False,
    "release_sample_position": None,
    "log_file": None,
    "log_writer": None,
    "run_start": None,
}


def enter_phase(phase):
    state["phase"] = phase
    state["phase_elapsed"] = 0.0
    state["settle_frames"] = 0
    state["last_progress_bucket"] = -1


def stop_controller():
    subscription = state["subscription"]
    if subscription is not None:
        subscription.unsubscribe()
        state["subscription"] = None
        if getattr(builtins, "_openarm_feedback_pick_place_subscription", None) is subscription:
            builtins._openarm_feedback_pick_place_subscription = None
    log_file = state["log_file"]
    if log_file is not None:
        try:
            log_file.flush()
            log_file.close()
        except Exception:
            pass
        state["log_file"] = None
    state["finished"] = True


def get_world_position(prim_path):
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise RuntimeError("Prim disappeared during simulation: " + prim_path)
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    translation = cache.GetLocalToWorldTransform(prim).ExtractTranslation()
    return tuple(float(translation[i]) for i in range(3))


def cube_is_on_table(position):
    table_min = state["table_min"]
    table_max = state["table_max"]
    half_cube = 0.02  # Demo cube is 4 cm wide.
    x, y, z = position
    return (
        table_min[0] + half_cube <= x <= table_max[0] - half_cube
        and table_min[1] + half_cube <= y <= table_max[1] - half_cube
        and table_max[2] - 0.025 <= z <= table_max[2] + 0.12
    )


def read_feedback():
    articulation = state["articulation"]
    positions = np.asarray(articulation.get_joint_positions(), dtype=float)
    velocities = np.asarray(articulation.get_joint_velocities(), dtype=float)
    indices = state["joint_indices"]
    arm_positions_deg = np.degrees(positions[indices])
    arm_velocities_deg_s = np.degrees(velocities[indices])
    gripper_index = state["gripper_index"]
    return (
        arm_positions_deg,
        arm_velocities_deg_s,
        float(positions[gripper_index]),
        float(velocities[gripper_index]),
    )


def write_feedback_log(now, actual_deg, velocity_deg_s, gripper_actual, gripper_velocity):
    writer = state["log_writer"]
    if writer is None:
        return
    phase = state["phase"]
    targets = state["target_deg"]
    for i, name in enumerate(JOINT_NAMES):
        writer.writerow(
            [
                "%.4f" % (now - state["run_start"]),
                phase,
                name,
                "angular_deg",
                "%.6f" % targets[i],
                "%.6f" % actual_deg[i],
                "%.6f" % (targets[i] - actual_deg[i]),
                "%.6f" % velocity_deg_s[i],
            ]
        )
    writer.writerow(
        [
            "%.4f" % (now - state["run_start"]),
            phase,
            GRIPPER_NAME,
            "linear_m",
            "%.6f" % state["gripper_attr"].Get(),
            "%.6f" % gripper_actual,
            "%.6f" % (state["gripper_attr"].Get() - gripper_actual),
            "%.6f" % gripper_velocity,
        ]
    )
    state["log_file"].flush()


def print_joint_report(label, actual_deg, velocity_deg_s):
    targets = state["target_deg"]
    print("--- Joint feedback: %s ---" % label)
    for i, name in enumerate(JOINT_NAMES):
        print(
            "%s target=%8.3f deg actual=%8.3f deg error=%7.3f deg velocity=%7.3f deg/s"
            % (
                name,
                targets[i],
                actual_deg[i],
                targets[i] - actual_deg[i],
                velocity_deg_s[i],
            )
        )


def load_and_initialize():
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("No USD stage is open.")
    root_prim = stage.GetPrimAtPath(ARM_ROOT)
    if not root_prim.IsValid():
        raise RuntimeError("OpenArm articulation root not found: " + ARM_ROOT)

    robot = SingleArticulation(prim_path=ARM_ROOT, name="openarm_feedback_controller")
    robot.initialize()
    if not robot.handles_initialized:
        raise RuntimeError("PhysX articulation handles did not initialize for " + ARM_ROOT)

    dof_names = list(robot.dof_names)
    missing = [name for name in JOINT_NAMES + [GRIPPER_NAME] if name not in dof_names]
    if missing:
        raise RuntimeError("Articulation is missing DOFs: " + ", ".join(missing))

    arm_drives = []
    for path in JOINT_PATHS:
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise RuntimeError("Missing arm joint: " + path)
        drive = UsdPhysics.DriveAPI.Get(prim, "angular")
        if not drive or not drive.GetTargetPositionAttr().IsValid():
            raise RuntimeError("Missing angular drive/target: " + path)
        arm_drives.append(drive)

    gripper_prim = stage.GetPrimAtPath(GRIPPER_PATH)
    if not gripper_prim.IsValid():
        raise RuntimeError("Missing gripper joint: " + GRIPPER_PATH)
    gripper_drive = UsdPhysics.DriveAPI.Get(gripper_prim, "linear")
    if not gripper_drive or not gripper_drive.GetTargetPositionAttr().IsValid():
        raise RuntimeError("Missing gripper linear drive: " + GRIPPER_PATH)

    table_prim = stage.GetPrimAtPath(TABLE_PATH)
    cube_prim = stage.GetPrimAtPath(CUBE_PATH)
    if not table_prim.IsValid() or not cube_prim.IsValid():
        raise RuntimeError("Demo table/cube missing; run test/10_GRASP_DEMO_SCENE_CREATED.py first.")
    if not table_prim.HasAPI(UsdPhysics.CollisionAPI):
        raise RuntimeError("Demo table has no collision API.")
    if not cube_prim.HasAPI(UsdPhysics.CollisionAPI) or not cube_prim.HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError("Demo cube must have collision and rigid body APIs.")

    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    table_range = bounds.ComputeWorldBound(table_prim).ComputeAlignedRange()
    table_min, table_max = table_range.GetMin(), table_range.GetMax()

    state["articulation"] = robot
    state["joint_indices"] = np.asarray([dof_names.index(name) for name in JOINT_NAMES], dtype=int)
    state["gripper_index"] = dof_names.index(GRIPPER_NAME)
    state["arm_drives"] = arm_drives
    state["gripper_attr"] = gripper_drive.GetTargetPositionAttr()
    measured_initial_deg = np.degrees(robot.get_joint_positions(state["joint_indices"]))
    initial_targets = []
    for i, drive in enumerate(arm_drives):
        target = drive.GetTargetPositionAttr().Get()
        initial_targets.append(measured_initial_deg[i] if target is None else float(target))
    state["target_deg"] = np.asarray(initial_targets, dtype=float)
    state["table_min"] = tuple(float(table_min[i]) for i in range(3))
    state["table_max"] = tuple(float(table_max[i]) for i in range(3))
    state["cube_start_position"] = get_world_position(CUBE_PATH)
    state["run_start"] = time.perf_counter()

    state["log_file"] = open(LOG_PATH, "w", newline="")
    state["log_writer"] = csv.writer(state["log_file"])
    state["log_writer"].writerow(
        ["wall_seconds", "phase", "joint", "unit", "target", "actual", "error", "actual_velocity"]
    )

    print("Preflight: articulation, 7 arm drives, gripper, table, and cube READY")
    print("Measured DOF order:", dof_names)
    print("Cube start position (m):", tuple(round(v, 4) for v in state["cube_start_position"]))
    print("Table world bounds (m):", state["table_min"], "to", state["table_max"])
    print("CSV feedback log:", LOG_PATH)


def set_arm_target(target_deg):
    target_deg = np.asarray(target_deg, dtype=float)
    for value, drive in zip(target_deg, state["arm_drives"]):
        drive.GetTargetPositionAttr().Set(float(value))
    state["target_deg"] = target_deg.copy()


def set_gripper_target(position_m):
    state["gripper_attr"].Set(float(position_m))


def begin_move(phase, target_deg, duration, next_phase, actual_deg=None):
    if actual_deg is None:
        actual_deg = read_feedback()[0]
    state["move_start_deg"] = np.asarray(actual_deg, dtype=float).copy()
    state["move_target_deg"] = np.asarray(target_deg, dtype=float).copy()
    state["move_duration"] = float(duration)
    state["move_timeout"] = float(duration) + MAX_SETTLE_SECONDS
    state["move_next_phase"] = next_phase
    state["move_log"] = -1
    enter_phase(phase)
    print("Phase %s: target duration %.1f s; feedback convergence required." % (phase, duration))


def update_move(elapsed, actual_deg, velocity_deg_s):
    duration = state["move_duration"]
    progress = min(elapsed / duration, 1.0)
    eased = smoothstep(progress)
    commanded = state["move_start_deg"] + eased * (
        state["move_target_deg"] - state["move_start_deg"]
    )
    set_arm_target(commanded)

    target_reached = progress >= 1.0
    if target_reached:
        set_arm_target(state["move_target_deg"])
        error = np.abs(state["move_target_deg"] - actual_deg)
        stable = (
            float(np.max(error)) <= ARM_POSITION_TOL_DEG
            and float(np.max(np.abs(velocity_deg_s))) <= ARM_VELOCITY_TOL_DEG_S
        )
        state["settle_frames"] = state["settle_frames"] + 1 if stable else 0
        progress_bucket = int(elapsed)
        if progress_bucket > state["move_log"]:
            state["move_log"] = progress_bucket
            print(
                "%s feedback: max error %.3f deg, max speed %.3f deg/s, stable %d/%d frames"
                % (
                    state["phase"],
                    float(np.max(error)),
                    float(np.max(np.abs(velocity_deg_s))),
                    state["settle_frames"],
                    STABLE_FRAMES,
                )
            )
        if state["settle_frames"] >= STABLE_FRAMES:
            print_joint_report(state["phase"], actual_deg, velocity_deg_s)
            next_phase = state["move_next_phase"]
            if next_phase == "lower":
                begin_move("lower", LOWER_DEG, LOWER_SECONDS, "close", actual_deg)
            elif next_phase == "close":
                enter_phase("close")
                set_gripper_target(CLOSE_POSITION_M)
                print_joint_report("lower", actual_deg, velocity_deg_s)
                print("Arm is settled at the grasp pose; closing gripper.")
            elif next_phase == "verify_grasp":
                enter_phase("verify_grasp")
                print_joint_report("lift", actual_deg, velocity_deg_s)
                print("Lift settled; verifying the cube remains elevated.")
            elif next_phase == "lift":
                state["lift_reference_z"] = get_world_position(CUBE_PATH)[2]
                state["cube_max_lift_z"] = state["lift_reference_z"]
                begin_move("lift", PREGRASP_DEG, LIFT_SECONDS, "verify_grasp", actual_deg)
                print("Cube lift reference z: %.4f m" % state["lift_reference_z"])
            elif next_phase == "transfer":
                begin_move("transfer", PLACE_DEG, TRANSFER_SECONDS, "place_settle", actual_deg)
            elif next_phase == "place_settle":
                enter_phase("place_settle")
                set_arm_target(PLACE_DEG)
                set_gripper_target(CLOSE_POSITION_M)
                print("Transfer targets reached; waiting for measured pose and velocity to settle.")
            elif next_phase == "retreat":
                target = PLACE_PATH_DEG[PATH_POINTS - RETREAT_POINTS]
                begin_move("retreat", target, RETREAT_SECONDS, "return_pregrasp", actual_deg)
            elif next_phase == "return_pregrasp":
                begin_move("return_pregrasp", PREGRASP_DEG, RETURN_PREGRASP_SECONDS, "return_home", actual_deg)
            elif next_phase == "return_home":
                begin_move("return_home", HOME_DEG, RETURN_HOME_SECONDS, "complete", actual_deg)
            elif next_phase == "complete":
                print("===== FEEDBACK PICK/PLACE COMPLETE =====")
                print("Grasp verified:", state["grasp_verified"])
                print("Place verified:", state["place_verified"])
                print("Arm returned home; gripper open.")
                enter_phase("complete")
                stop_controller()
        elif elapsed > state["move_timeout"]:
            print("MOTION TIMEOUT in phase:", state["phase"])
            print_joint_report(state["phase"], actual_deg, velocity_deg_s)
            stop_controller()


def update_sequence(_event):
    if state["finished"]:
        return

    timeline = omni.timeline.get_timeline_interface()
    now = time.perf_counter()
    if not timeline.is_playing():
        state["last_wall_time"] = now
        return

    previous = state["last_wall_time"]
    state["last_wall_time"] = now
    if previous is not None and state["phase"] != "wait_for_play":
        state["phase_elapsed"] += max(0.0, now - previous)

    try:
        if state["phase"] == "wait_for_play":
            load_and_initialize()
            actual_deg = read_feedback()[0]
            set_gripper_target(OPEN_POSITION_M)
            print("===== FEEDBACK PICK/PLACE STARTED =====")
            begin_move("align_pregrasp", PREGRASP_DEG, ALIGN_SECONDS, "lower", actual_deg)
            return

        actual_deg, velocity_deg_s, gripper_actual, gripper_velocity = read_feedback()
        if now - state["last_log_time"] >= LOG_INTERVAL_SECONDS:
            write_feedback_log(now, actual_deg, velocity_deg_s, gripper_actual, gripper_velocity)
            state["last_log_time"] = now

        phase = state["phase"]
        elapsed = state["phase_elapsed"]

        if phase in {"align_pregrasp", "lower", "lift", "transfer", "retreat", "return_pregrasp", "return_home"}:
            if phase in {"align_pregrasp", "lower"}:
                set_gripper_target(OPEN_POSITION_M)
            elif phase in {"lift", "transfer"}:
                set_gripper_target(CLOSE_POSITION_M)
            else:
                set_gripper_target(OPEN_POSITION_M)
            update_move(elapsed, actual_deg, velocity_deg_s)

        elif phase == "close":
            set_arm_target(LOWER_DEG)
            set_gripper_target(CLOSE_POSITION_M)
            settled = abs(gripper_velocity) <= GRIPPER_VELOCITY_TOL_M_S
            state["settle_frames"] = state["settle_frames"] + 1 if settled else 0
            if elapsed >= CLOSE_MIN_SECONDS and state["settle_frames"] >= STABLE_FRAMES:
                print("Gripper settled at %.4f m; checking grasp by measured cube lift." % gripper_actual)
                begin_move("lift", PREGRASP_DEG, LIFT_SECONDS, "verify_grasp", actual_deg)
                state["lift_reference_z"] = get_world_position(CUBE_PATH)[2]
                state["cube_max_lift_z"] = state["lift_reference_z"]
            elif elapsed > CLOSE_TIMEOUT_SECONDS:
                print("GRIPPER CLOSE TIMEOUT: actual=%.4f m velocity=%.4f m/s" % (gripper_actual, gripper_velocity))
                stop_controller()

        elif phase == "verify_grasp":
            set_arm_target(PREGRASP_DEG)
            set_gripper_target(CLOSE_POSITION_M)
            cube_position = get_world_position(CUBE_PATH)
            state["cube_max_lift_z"] = max(state["cube_max_lift_z"], cube_position[2])
            if elapsed >= GRASP_VERIFY_SECONDS:
                max_lift = state["cube_max_lift_z"] - state["lift_reference_z"]
                held_lift = cube_position[2] - state["lift_reference_z"]
                print("Cube lift feedback check: max=%.4f m, held=%.4f m" % (max_lift, held_lift))
                if max_lift < 0.025 or held_lift < 0.015:
                    print("GRASP VERIFICATION FAILED; stopping before transfer.")
                    set_gripper_target(OPEN_POSITION_M)
                    stop_controller()
                    return
                state["grasp_verified"] = True
                begin_move("transfer", PLACE_DEG, TRANSFER_SECONDS, "place_settle", actual_deg)

        elif phase == "place_settle":
            set_arm_target(PLACE_DEG)
            set_gripper_target(CLOSE_POSITION_M)
            error = float(np.max(np.abs(PLACE_DEG - actual_deg)))
            speed = float(np.max(np.abs(velocity_deg_s)))
            if error <= ARM_POSITION_TOL_DEG and speed <= ARM_VELOCITY_TOL_DEG_S:
                state["settle_frames"] += 1
            else:
                state["settle_frames"] = 0
            if state["settle_frames"] >= STABLE_FRAMES and elapsed >= 0.25:
                print_joint_report("place_settle", actual_deg, velocity_deg_s)
                enter_phase("release")
                print("Place pose reached and settled; opening gripper.")
            elif elapsed > MAX_SETTLE_SECONDS:
                print("PLACE POSE DID NOT SETTLE; stopping before release.")
                stop_controller()

        elif phase == "release":
            set_arm_target(PLACE_DEG)
            set_gripper_target(OPEN_POSITION_M)
            if (
                abs(gripper_actual - OPEN_POSITION_M) <= GRIPPER_POSITION_TOL_M
                and abs(gripper_velocity) <= GRIPPER_VELOCITY_TOL_M_S
            ):
                state["settle_frames"] += 1
            else:
                state["settle_frames"] = 0
            if state["settle_frames"] >= STABLE_FRAMES:
                enter_phase("release_settle")
                print("Gripper open confirmed by measured joint position.")
            elif elapsed > OPEN_TIMEOUT_SECONDS:
                print("GRIPPER OPEN TIMEOUT: actual=%.4f m error=%.4f m" % (gripper_actual, abs(gripper_actual - OPEN_POSITION_M)))
                stop_controller()

        elif phase == "release_settle":
            set_arm_target(PLACE_DEG)
            set_gripper_target(OPEN_POSITION_M)
            cube_position = get_world_position(CUBE_PATH)
            if elapsed >= RELEASE_SETTLE_SECONDS * 0.5 and state["release_sample_position"] is None:
                state["release_sample_position"] = cube_position
            if elapsed >= RELEASE_SETTLE_SECONDS:
                start_pos = state["release_sample_position"]
                drift = float(np.linalg.norm(np.asarray(cube_position) - np.asarray(start_pos))) if start_pos else float("inf")
                on_table = cube_is_on_table(cube_position)
                state["place_verified"] = on_table and drift <= 0.02
                print("Cube after release (m):", tuple(round(v, 4) for v in cube_position))
                print("Place verification: on_table=%s drift=%.4f m" % (on_table, drift))
                begin_move("retreat", PLACE_PATH_DEG[PATH_POINTS - RETREAT_POINTS], RETREAT_SECONDS, "return_pregrasp", actual_deg)

    except Exception as exc:
        print("FEEDBACK CONTROLLER ERROR:", str(exc))
        stop_controller()


app = omni.kit.app.get_app()
state["subscription"] = app.get_update_event_stream().create_subscription_to_pop(
    update_sequence,
    name="OpenArm_Feedback_PickPlace",
)
builtins._openarm_feedback_pick_place_subscription = state["subscription"]
print("Script loaded. Press Play to initialize PhysX feedback and run the sequence.")
