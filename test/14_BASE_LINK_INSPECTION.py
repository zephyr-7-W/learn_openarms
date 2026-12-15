import omni
from pxr import UsdPhysics, PhysxSchema

stage = omni.usd.get_context().get_stage()

print("===== BASE LINK INSPECTION =====")

paths = [
    "/openarm",
    "/openarm/openarm_link0",
    "/openarm/openarm_link1",
    "/openarm/openarm_link7"
]

for path in paths:
    prim = stage.GetPrimAtPath(path)

    print("\nPrim:", path)

    if not prim.IsValid():
        print("NOT FOUND")
        continue

    print("Type:", prim.GetTypeName())
    print("Parent:", prim.GetParent().GetPath())
    print("Applied Schemas:", prim.GetAppliedSchemas())
    print("RigidBodyAPI:", prim.HasAPI(UsdPhysics.RigidBodyAPI))
    print("ArticulationRootAPI:", prim.HasAPI(UsdPhysics.ArticulationRootAPI))
    print("PhysxArticulationAPI:", prim.HasAPI(PhysxSchema.PhysxArticulationAPI))

print("\n===== JOINTS UNDER OPENARM =====")

for prim in stage.Traverse():
    if not str(prim.GetPath()).startswith("/openarm/joints/"):
        continue

    if prim.IsA(UsdPhysics.Joint):
        print(
            prim.GetPath(),
            "Type:", prim.GetTypeName(),
            "Body0:", prim.GetRelationship("physics:body0").GetTargets(),
            "Body1:", prim.GetRelationship("physics:body1").GetTargets()
        )

print("\n===== INSPECTION COMPLETE =====")
