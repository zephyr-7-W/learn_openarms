import omni
from pxr import UsdPhysics

stage = omni.usd.get_context().get_stage()

joint_targets = {
    1: 10.0,
    2: 10.0,
    3: 10.0,
    4: 10.0,
    5: 10.0,
    6: 10.0,
    7: 10.0,
}

print("===== SETTING OPENARM JOINT TARGETS =====")

for joint_id, target in joint_targets.items():
    path = f"/openarm/joints/openarm_joint{joint_id}"
    prim = stage.GetPrimAtPath(path)

    if not prim.IsValid():
        print(f"Joint {joint_id}: NOT FOUND")
        continue

    drive = UsdPhysics.DriveAPI.Get(prim, "angular")

    if not drive:
        print(f"Joint {joint_id}: NO DRIVE")
        continue

    drive.GetTargetPositionAttr().Set(target)
    print(f"Joint {joint_id}: target = {target} degrees")

print("===== TARGETS SET =====")
