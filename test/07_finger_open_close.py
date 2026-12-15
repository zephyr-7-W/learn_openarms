
import omni
import omni.kit.app
from pxr import UsdPhysics
import time

stage = omni.usd.get_context().get_stage()
app = omni.kit.app.get_app()

prim = stage.GetPrimAtPath(
    "/openarm/joints/openarm_finger_joint1"
)

drive = UsdPhysics.DriveAPI.Get(prim, "linear")

if not drive:
    raise RuntimeError("Linear drive not found")

OPEN_POSITION = 0.043
CLOSE_POSITION = 0.001
DURATION = 3.0

def smooth_step(t):
    return t * t * (3.0 - 2.0 * t)

def move_gripper(target):
    start = drive.GetTargetPositionAttr().Get()
    start = float(start if start is not None else 0.0)

    target = max(0.0, min(0.044, float(target)))
    start_time = time.monotonic()
    subscription = [None]

    print("Start position:", start)
    print("Target position:", target)

    def update(event):
        elapsed = time.monotonic() - start_time
        t = min(elapsed / DURATION, 1.0)
        value = start + (target - start) * smooth_step(t)

        drive.GetTargetPositionAttr().Set(value)

        if t >= 1.0:
            subscription[0].unsubscribe()
            subscription[0] = None
            print("Motion completed:", target)

    subscription[0] = app.get_update_event_stream().create_subscription_to_pop(
        update,
        name="OpenArmGripperFullRange"
    )

def open_gripper():
    move_gripper(OPEN_POSITION)

def close_gripper():
    move_gripper(CLOSE_POSITION)

print("Controller ready.")
print("Run open_gripper() or close_gripper().")

