
import omni
from pxr import UsdGeom, UsdPhysics

stage = omni.usd.get_context().get_stage()
cache = UsdGeom.XformCache()

print("===== OPENARM CURRENT STATE =====")

for i in range(1, 8):
    path = f"/openarm/joints/openarm_joint{i}"
    prim = stage.GetPrimAtPath(path)

    print("\nJoint:", i)

    if not prim.IsValid():
        print("NOT FOUND")
        continue

    drive = UsdPhysics.DriveAPI.Get(prim, "angular")

    if drive:
        print("Target Position:",
              drive.GetTargetPositionAttr().Get())

        print("Target Velocity:",
              drive.GetTargetVelocityAttr().Get())

for path in [
    "/openarm/openarm_link7",
    "/openarm/openarm_ee_tcp",
    "/openarm/openarm_left_finger",
    "/openarm/openarm_right_finger",
    "/World/GraspDemo/GraspCube"
]:
    prim = stage.GetPrimAtPath(path)

    print("\nPrim:", path)

    if prim.IsValid():
        matrix = cache.GetLocalToWorldTransform(prim)
        pos = matrix.ExtractTranslation()

        print(
            "World Position:",
            tuple(round(float(v), 4) for v in pos)
        )
    else:
        print("NOT FOUND")

print("\n===== STATE REPORT COMPLETE =====")

