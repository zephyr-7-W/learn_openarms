import omni
from pxr import UsdPhysics

stage = omni.usd.get_context().get_stage()

print("===== OPENARM USD CHECK =====")

for path in [
    "/openarm",
    "/openarm/openarm_link0",
    "/openarm/openarm_link7",
    "/openarm/joints/openarm_joint1",
    "/openarm/joints/openarm_joint7"
]:
    prim = stage.GetPrimAtPath(path)

    print("\nPath:", path)
    print("Valid:", prim.IsValid())

    if prim.IsValid():
        print("Type:", prim.GetTypeName())
        print(
            "ArticulationRoot:",
            prim.HasAPI(UsdPhysics.ArticulationRootAPI)
        )

print("\n===== CHECK COMPLETE =====")
