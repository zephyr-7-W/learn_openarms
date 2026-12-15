
import omni
from pxr import UsdPhysics

stage = omni.usd.get_context().get_stage()

finger_names = [
    "openarm_finger_joint1",
    "openarm_finger_joint2",
    "openarm_hand_joint"
]

print("===== OPENARM GRIPPER INSPECTION =====")

for name in finger_names:
    path = f"/openarm/joints/{name}"
    prim = stage.GetPrimAtPath(path)

    print("\nJoint:", name)

    if not prim.IsValid():
        print("Status: NOT FOUND")
        continue

    print("Joint Type:", prim.GetTypeName())

    for drive_type in ["angular", "linear"]:
        drive = UsdPhysics.DriveAPI.Get(prim, drive_type)

        if drive:
            print("Drive Type:", drive_type)
            print("Drive Mode:", drive.GetTypeAttr().Get())
            print("Target Position:", drive.GetTargetPositionAttr().Get())
            print("Target Velocity:", drive.GetTargetVelocityAttr().Get())
            print("Stiffness:", drive.GetStiffnessAttr().Get())
            print("Damping:", drive.GetDampingAttr().Get())
            print("Max Force:", drive.GetMaxForceAttr().Get())

    joint = UsdPhysics.Joint(prim)

    for attr_name in ["physics:lowerLimit", "physics:upperLimit"]:
        attr = prim.GetAttribute(attr_name)
        if attr and attr.IsValid():
            print(attr_name, ":", attr.Get())

print("\n===== INSPECTION COMPLETE =====")

