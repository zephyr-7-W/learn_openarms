
import omni
from pxr import UsdPhysics

stage = omni.usd.get_context().get_stage()

print("===== OPENARM JOINT INFORMATION =====")

for i in range(1, 8):
    path = f"/openarm/joints/openarm_joint{i}"
    prim = stage.GetPrimAtPath(path)

    if not prim.IsValid():
        print(f"NOT FOUND: {path}")
        continue

    print(f"\nJoint: {path}")
    print(f"Type: {prim.GetTypeName()}")

    drive = UsdPhysics.DriveAPI.Get(prim, "angular")

    if drive:
        print("Drive: Available")
        print("Stiffness:", drive.GetStiffnessAttr().Get())
        print("Damping:", drive.GetDampingAttr().Get())
        print("Max Force:", drive.GetMaxForceAttr().Get())
        print("Target Position:", drive.GetTargetPositionAttr().Get())
    else:
        print("Drive: Not found")

print("\n===== INSPECTION COMPLETE =====")

