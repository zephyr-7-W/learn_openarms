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

START_DEG = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

TARGET_DEG = [
    -0.030,
    0.062,
    0.051,
    67.715,
    0.035,
    0.265,
    -62.001
]

DURATION = 4.0

drives = []

for path in JOINT_PATHS:
    prim = stage.GetPrimAtPath(path)

    if not prim.IsValid():
        raise RuntimeError("Missing joint: " + path)

    drive = UsdPhysics.DriveAPI.Get(prim, "angular")

    if not drive:
        raise RuntimeError("Angular drive not found: " + path)

    drives.append(drive.GetTargetPositionAttr())

state = {
    "start_time": time.perf_counter(),
    "subscription": None,
    "finished": False
}

def update_pregrasp(event):
    elapsed = time.perf_counter() - state["start_time"]
    t = min(elapsed / DURATION, 1.0)

    s = 3.0 * t * t - 2.0 * t * t * t

    for i, attr in enumerate(drives):
        angle = START_DEG[i] + s * (TARGET_DEG[i] - START_DEG[i])
        attr.Set(float(angle))

    if t >= 1.0 and not state["finished"]:
        state["finished"] = True

        for i, attr in enumerate(drives):
            attr.Set(float(TARGET_DEG[i]))

        print("===== PRE-GRASP MOTION COMPLETE =====")
        print("All seven joint targets have reached the IK solution.")

        if state["subscription"] is not None:
            state["subscription"].unsubscribe()
            state["subscription"] = None

stream = omni.kit.app.get_app().get_update_event_stream()

state["subscription"] = stream.create_subscription_to_pop(
    update_pregrasp,
    name="OpenArm_PreGrasp_Motion"
)

timeline = omni.timeline.get_timeline_interface()

if not timeline.is_playing():
    timeline.play()

print("===== PRE-GRASP MOTION STARTED =====")
print("Duration:", DURATION, "seconds")
