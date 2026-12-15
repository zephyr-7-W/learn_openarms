
import omni
from pxr import UsdPhysics

stage = omni.usd.get_context().get_stage()

finger_names = [
    "openarm_finger_joint1",
    "openarm_finger_joint2"
]

print("===== GRIPPER LINEAR DRIVE REPORT =====")

for name in finger_names:
    path = f"/openarm/joints/{name}"
    prim = stage.GetPrimAtPath(path)

    print("\nJoint:", name)

    if not prim.IsValid():
        print("NOT FOUND")
        continue

    drive = UsdPhysics.DriveAPI.Get(prim, "linear")

    if not drive:
        print("LINEAR DRIVE NOT FOUND")
        continue

    print("Type:", drive.GetTypeAttr().Get())
    print("Target Position:", drive.GetTargetPositionAttr().Get())
    print("Target Velocity:", drive.GetTargetVelocityAttr().Get())
    print("Stiffness:", drive.GetStiffnessAttr().Get())
    print("Damping:", drive.GetDampingAttr().Get())
    print("Max Force:", drive.GetMaxForceAttr().Get())

    for attr_name in [
        "physics:lowerLimit",
        "physics:upperLimit"
    ]:
        attr = prim.GetAttribute(attr_name)
        if attr and attr.IsValid():
            print(attr_name, ":", attr.Get())

print("\n===== REPORT COMPLETE =====")


import omni
from pxr import UsdPhysics

stage = omni.usd.get_context().get_stage()

path = "/openarm/joints/openarm_finger_joint2"
prim = stage.GetPrimAtPath(path)

print("===== FINGER JOINT 2 DETAILS =====")

if prim.IsValid():
    print("Prim Type:", prim.GetTypeName())

    for drive_type in ["linear", "angular"]:
        drive = UsdPhysics.DriveAPI.Get(prim, drive_type)
        print("\nDrive:", drive_type)

        if drive:
            print("Type:", drive.GetTypeAttr().Get())
            print("Target Position:", drive.GetTargetPositionAttr().Get())
            print("Stiffness:", drive.GetStiffnessAttr().Get())
            print("Damping:", drive.GetDampingAttr().Get())
        else:
            print("Not found")

    print("\nApplied Schemas:")
    print(prim.GetAppliedSchemas())

    print("\nJoint Relationships:")
    for rel in prim.GetRelationships():
        print(rel.GetName(), ":", rel.GetTargets())

else:
    print("JOINT NOT FOUND")

print("\n===== INSPECTION COMPLETE =====")


