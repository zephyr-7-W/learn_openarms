import omni
from pxr import UsdPhysics

stage = omni.usd.get_context().get_stage()

JOINT_PATH = "/openarm/joints/openarm_finger_joint1"
prim = stage.GetPrimAtPath(JOINT_PATH)

if not prim.IsValid():
    raise RuntimeError("Gripper joint not found")

drive = UsdPhysics.DriveAPI.Get(prim, "linear")

if not drive:
    raise RuntimeError("Linear drive not found")

OPEN_POSITION = 0.043

drive.GetTargetPositionAttr().Set(OPEN_POSITION)

timeline = omni.timeline.get_timeline_interface()

if not timeline.is_playing():
    timeline.play()

print("===== GRIPPER OPEN COMMAND SENT =====")
print("Target position:", OPEN_POSITION, "m")
