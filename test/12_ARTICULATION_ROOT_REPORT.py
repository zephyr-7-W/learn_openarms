
import omni
from pxr import UsdPhysics

stage = omni.usd.get_context().get_stage()

print("===== ARTICULATION ROOT REPORT =====")

for prim in stage.Traverse():
    if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        print("Articulation Root:", prim.GetPath())

print("\n===== ARM JOINT CONFIGURATION =====")

for i in range(1, 8):
    path = f"/openarm/joints/openarm_joint{i}"
    prim = stage.GetPrimAtPath(path)

    print("\nJoint:", path)

    if not prim.IsValid():
        print("NOT FOUND")
        continue

    print("Type:", prim.GetTypeName())

    for attr_name in [
        "physics:axis",
        "physics:lowerLimit",
        "physics:upperLimit",
        "physics:localPos0",
        "physics:localPos1",
        "physics:localRot0",
        "physics:localRot1"
    ]:
        attr = prim.GetAttribute(attr_name)

        if attr and attr.IsValid():
            print(attr_name, ":", attr.Get())

print("\n===== REPORT COMPLETE =====")

