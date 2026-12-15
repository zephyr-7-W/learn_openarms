
import numpy as np
import time
import omni
import omni.usd
import omni.kit.app
import omni.timeline
from pxr import UsdPhysics

# ============================================================
# Configuration
# ============================================================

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

Q_START_DEG = np.array([
    -0.030, 0.062, 0.051,
    67.715, 0.035, 0.265, -62.001
], dtype=float)

Q_SAFE_DEG = np.array([
    -46.7237, 47.1844, 34.4639,
    51.3376, 37.2112, 3.7879, -45.4395
], dtype=float)

TRANSFER_SECONDS = 12.0
STABILIZE_SECONDS = 2.5
RELEASE_WAIT_SECONDS = 1.2
RETREAT_SECONDS = 3.0

RETREAT_POINTS = 30
TOTAL_POINTS = 200

# ============================================================
# Environment checks
# ============================================================

timeline = omni.timeline.get_timeline_interface()

if not timeline.is_playing():
    print("ERROR: Simulation is not playing.")
    print("Press Play and run this script again.")
    raise RuntimeError("Simulation is not playing")

stage = omni.usd.get_context().get_stage()

joint_drives = []

for path in JOINT_PATHS:
    prim = stage.GetPrimAtPath(path)

    if not prim.IsValid():
        raise RuntimeError("Missing joint: " + path)

    drive = UsdPhysics.DriveAPI.Get(prim, "angular")

    if not drive:
        raise RuntimeError("Missing angular drive: " + path)

    attr = drive.GetTargetPositionAttr()

    if not attr.IsValid():
        raise RuntimeError("Missing target position: " + path)

    joint_drives.append(drive)

gripper_prim = stage.GetPrimAtPath(GRIPPER_PATH)

if not gripper_prim.IsValid():
    raise RuntimeError("Missing gripper joint")

gripper_drive = UsdPhysics.DriveAPI.Get(
    gripper_prim, "linear"
)

if not gripper_drive:
    raise RuntimeError("Missing gripper linear drive")

print("===== EXECUTION PRECHECK =====")
print("Seven arm drives: READY")
print("Gripper drive: READY")
print("Simulation: PLAYING")

# ============================================================
# Build the validated joint-space path
# ============================================================

q_start = np.radians(Q_START_DEG)
q_safe = np.radians(Q_SAFE_DEG)

q_path = []

for i in range(TOTAL_POINTS + 1):
    t = i / TOTAL_POINTS
    s = 3.0 * t * t - 2.0 * t * t * t

    q = q_start + s * (q_safe - q_start)
    q_path.append(q)

q_path = np.array(q_path)

max_step = np.max(
    np.abs(np.degrees(np.diff(q_path, axis=0)))
)

print("Path points:", len(q_path))
print("Maximum joint step deg:", max_step)

# ============================================================
# Motion controller
# ============================================================

state = {
    "phase": "transfer",
    "phase_start": time.monotonic(),
    "last_index": -1,
    "subscription": None,
    "finished": False,
}

def set_arm_targets(q):
    for i, drive in enumerate(joint_drives):
        drive.GetTargetPositionAttr().Set(
            float(np.degrees(q[i]))
        )

def stop_controller():
    sub = state["subscription"]

    if sub is not None:
        sub.unsubscribe()
        state["subscription"] = None

    state["finished"] = True

def update_motion(event):
    if state["finished"]:
        return

    now = time.monotonic()
    elapsed = now - state["phase_start"]
    phase = state["phase"]

    try:

        # ----------------------------------------------------
        # Phase 1: Transfer while keeping the gripper closed
        # ----------------------------------------------------

        if phase == "transfer":

            progress = min(
                elapsed / TRANSFER_SECONDS, 1.0
            )

            index = min(
                int(progress * TOTAL_POINTS),
                TOTAL_POINTS
            )

            if index != state["last_index"]:
                set_arm_targets(q_path[index])
                state["last_index"] = index

            if progress >= 1.0:
                set_arm_targets(q_safe)

                state["phase"] = "stabilize"
                state["phase_start"] = now

                print("TRANSFER COMPLETE")
                print("Waiting for arm to stabilize")

        # ----------------------------------------------------
        # Phase 2: Hold at the release pose
        # ----------------------------------------------------

        elif phase == "stabilize":

            set_arm_targets(q_safe)

            if elapsed >= STABILIZE_SECONDS:

                print("OPENING GRIPPER")

                gripper_drive.GetTargetPositionAttr().Set(
                    0.043
                )

                state["phase"] = "release_wait"
                state["phase_start"] = now

        # ----------------------------------------------------
        # Phase 3: Allow the cube to settle
        # ----------------------------------------------------

        elif phase == "release_wait":

            set_arm_targets(q_safe)

            if elapsed >= RELEASE_WAIT_SECONDS:

                print("CUBE RELEASED")
                print("Starting short retreat")

                state["phase"] = "retreat"
                state["phase_start"] = now

        # ----------------------------------------------------
        # Phase 4: Reverse the final 30 path points
        # ----------------------------------------------------

        elif phase == "retreat":

            progress = min(
                elapsed / RETREAT_SECONDS, 1.0
            )

            reverse_index = int(
                TOTAL_POINTS -
                progress * RETREAT_POINTS
            )

            reverse_index = max(
                TOTAL_POINTS - RETREAT_POINTS,
                min(reverse_index, TOTAL_POINTS)
            )

            set_arm_targets(q_path[reverse_index])

            if progress >= 1.0:

                set_arm_targets(
                    q_path[TOTAL_POINTS - RETREAT_POINTS]
                )

                print("===== PLACE OPERATION COMPLETE =====")
                print("Cube release: DONE")
                print("Arm retreat: DONE")
                print("Gripper remains open")

                stop_controller()

    except Exception as exc:
        print("MOTION CONTROLLER ERROR:", str(exc))
        print("Controller stopped. Inspect the simulation.")
        stop_controller()

# ============================================================
# Start non-blocking update callback
# ============================================================

app = omni.kit.app.get_app()

state["subscription"] = (
    app.get_update_event_stream().create_subscription_to_pop(
        update_motion,
        name="OpenArmSafePlaceController"
    )
)

print("===== PLACE OPERATION STARTED =====")
print("Transfer duration:", TRANSFER_SECONDS, "seconds")
print("Gripper will remain closed during transfer")
print("Monitor the robot throughout the operation")


