import omni
from pxr import UsdPhysics, PhysxSchema

stage = omni.usd.get_context().get_stage()

base_path = "/openarm/openarm_link0"
base = stage.GetPrimAtPath(base_path)

print("===== CONFIGURE ARTICULATION ROOT =====")

if not base.IsValid():
    print("ERROR: Base link not found:", base_path)

else:
    if not base.HasAPI(UsdPhysics.ArticulationRootAPI):
        UsdPhysics.ArticulationRootAPI.Apply(base)
        print("ArticulationRootAPI applied.")

    else:
        print("ArticulationRootAPI already exists.")

    print("\n===== VERIFY =====")
    print("Base Link:", base.GetPath())
    print("RigidBodyAPI:", base.HasAPI(UsdPhysics.RigidBodyAPI))
    print(
        "ArticulationRootAPI:",
        base.HasAPI(UsdPhysics.ArticulationRootAPI)
    )
    print(
        "PhysxArticulationAPI:",
        base.HasAPI(PhysxSchema.PhysxArticulationAPI)
    )

print("\n===== CONFIGURATION COMPLETE =====")
