
import omni
from pxr import UsdPhysics, PhysxSchema

stage = omni.usd.get_context().get_stage()

print("===== OPENARM ROOT INSPECTION =====")

root = stage.GetPrimAtPath("/openarm")

if root.IsValid():
    print("Root Path:", root.GetPath())
    print("Root Type:", root.GetTypeName())
    print("Applied Schemas:", root.GetAppliedSchemas())

    print(
        "Has ArticulationRoot:",
        root.HasAPI(UsdPhysics.ArticulationRootAPI)
    )

    print(
        "Has PhysX Articulation:",
        root.HasAPI(PhysxSchema.PhysxArticulationAPI)
    )
else:
    print("OPENARM ROOT NOT FOUND")

print("\n===== ROBOT BODY CONNECTIONS =====")

for i in range(1, 8):
    path = f"/openarm/joints/openarm_joint{i}"
    prim = stage.GetPrimAtPath(path)

    if not prim.IsValid():
        continue

    print("\nJoint:", path)

    for rel_name in ["physics:body0", "physics:body1"]:
        rel = prim.GetRelationship(rel_name)

        if rel:
            print(rel_name, ":", rel.GetTargets())

print("\n===== INSPECTION COMPLETE =====")

