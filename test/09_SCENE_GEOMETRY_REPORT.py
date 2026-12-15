
import omni
from pxr import UsdGeom, UsdPhysics

stage = omni.usd.get_context().get_stage()
cache = UsdGeom.XformCache()

print("===== SCENE GEOMETRY REPORT =====")

for prim in stage.Traverse():
    name = prim.GetName().lower()

    if any(key in name for key in [
        "ground", "floor", "table", "plane",
        "base", "link0", "link1"
    ]):
        print("\nPrim:", prim.GetPath())
        print("Type:", prim.GetTypeName())

        try:
            pos = cache.GetLocalToWorldTransform(
                prim
            ).ExtractTranslation()

            print(
                "World Position:",
                tuple(round(float(v), 4) for v in pos)
            )
        except Exception:
            pass

        if prim.HasAPI(UsdPhysics.CollisionAPI):
            print("Collision: Enabled")

        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            print("Rigid Body: Enabled")

print("\n===== REPORT COMPLETE =====")

