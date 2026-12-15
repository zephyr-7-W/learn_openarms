
import omni
from pxr import UsdGeom

stage = omni.usd.get_context().get_stage()

print("===== OPENARM END EFFECTOR INSPECTION =====")

keywords = [
    "tcp",
    "ee",
    "finger",
    "hand",
    "link7"
]

for prim in stage.Traverse():
    name = prim.GetName().lower()

    if any(key in name for key in keywords):
        try:
            xform = UsdGeom.Xformable(prim)
            matrix = xform.ComputeLocalToWorldTransform(
                UsdGeom.XformCache().GetTime()
            )
            position = matrix.ExtractTranslation()

            print(
                prim.GetPath(),
                "World Position:",
                (
                    round(position[0], 4),
                    round(position[1], 4),
                    round(position[2], 4)
                )
            )
        except Exception:
            print(prim.GetPath())

print("===== INSPECTION COMPLETE =====")

