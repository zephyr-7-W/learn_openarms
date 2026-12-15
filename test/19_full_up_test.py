import time
import omni
from pxr import UsdPhysics

stage = omni.usd.get_context().get_stage()

JOINT_PATHS = [
    "/openarm/joints/openarm_joint1",
    "/openarm/joints/openarm_joint2",
    "/openarm/joints/openarm_joint3",
    "/openarm/joints/openarm_joint4",
    "/openarm/joints/openarm_joint5",
    "/openarm/joints/openarm_joint6",
    "/openarm/joints/openarm_joint7",
]

PREGRASP_DEG = [
    -0.030, 0.062, 0.051, 67.715,
    0.035, 0.265, -62.001
]

LOWER_DEG = [
    -7.477, -9.401, 15.155, 104.664,
    -6.821, 9.952, -27.933
]

GRIPPER_PATH = "/openarm/joints/openarm_finger_joint1"

OPEN_POSITION = 0.043
CLOSE_POSITION = 0.001

LOWER_DURATION = 3.0
CLOSE_DURATION = 1.5
LIFT_DURATION = 3.0

drives = []

for path in JOINT_PATHS:
    prim = stage.GetPrimAtPath(path)

    if not prim.IsValid():
        raise RuntimeError("Missing joint: " + path)

    drive = UsdPhysics.DriveAPI.Get(prim, "angular")

    if not drive:
        raise RuntimeError("Angular drive missing: " + path)

    drives.append(drive.GetTargetPositionAttr())

gripper_prim = stage.GetPrimAtPath(GRIPPER_PATH)
gripper_drive = UsdPhysics.DriveAPI.Get(gripper_prim, "linear")

if not gripper_prim.IsValid() or not gripper_drive:
    raise RuntimeError("Gripper linear drive not found")

gripper_attr = gripper_drive.GetTargetPositionAttr()

state = {
    "phase": "lower",
    "phase_start": time.perf_counter(),
    "subscription": None,
    "finished": False
}

def smooth(t):
    t = max(0.0, min(1.0, t))
    return 3.0*t*t - 2.0*t*t*t

def set_arm(start, target, t):
    s = smooth(t)

    for i, attr in enumerate(drives):
        value = start[i] + s*(target[i] - start[i])
        attr.Set(float(value))

def update_grasp(event):
    now = time.perf_counter()
    elapsed = now - state["phase_start"]

    if state["phase"] == "lower":
        t = min(elapsed / LOWER_DURATION, 1.0)

        set_arm(PREGRASP_DEG, LOWER_DEG, t)
        gripper_attr.Set(OPEN_POSITION)

        if t >= 1.0:
            set_arm(LOWER_DEG, LOWER_DEG, 1.0)
            state["phase"] = "close"
            state["phase_start"] = now
            print("===== ARM LOWERED =====")

    elif state["phase"] == "close":
        gripper_attr.Set(CLOSE_POSITION)

        if elapsed >= CLOSE_DURATION:
            state["phase"] = "hold"
            state["phase_start"] = now
            print("===== GRIPPER CLOSED =====")

    elif state["phase"] == "hold":
        gripper_attr.Set(CLOSE_POSITION)

        if elapsed >= 0.8:
            state["phase"] = "lift"
            state["phase_start"] = now
            print("===== LIFT STARTED =====")

    elif state["phase"] == "lift":
        t = min(elapsed / LIFT_DURATION, 1.0)

        set_arm(LOWER_DEG, PREGRASP_DEG, t)
        gripper_attr.Set(CLOSE_POSITION)

        if t >= 1.0:
            set_arm(PREGRASP_DEG, PREGRASP_DEG, 1.0)
            state["finished"] = True
            state["phase"] = "complete"

            if state["subscription"] is not None:
                state["subscription"].unsubscribe()
                state["subscription"] = None

            print("===== GRASP SEQUENCE COMPLETE =====")
            print("Arm returned to pre-grasp pose.")
            print("Gripper remains closed.")

stream = omni.kit.app.get_app().get_update_event_stream()

state["subscription"] = stream.create_subscription_to_pop(
    update_grasp,
    name="OpenArm_Physical_Grasp"
)

timeline = omni.timeline.get_timeline_interface()

if not timeline.is_playing():
    timeline.play()

print("===== GRASP SEQUENCE STARTED =====")


