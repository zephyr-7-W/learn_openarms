
import omni
from pxr import UsdGeom, UsdPhysics, Gf, Sdf

stage = omni.usd.get_context().get_stage()

ROOT = "/World/GraspDemo"

# Remove previous demo objects
old_root = stage.GetPrimAtPath(ROOT)
if old_root.IsValid():
    stage.RemovePrim(ROOT)

# Create demo root
root = UsdGeom.Xform.Define(stage, ROOT)

# ==========================================
# Create static table
# ==========================================

table_path = ROOT + "/Table"

table = UsdGeom.Cube.Define(stage, table_path)
table.CreateSizeAttr(1.0)

table_xform = UsdGeom.Xformable(table)
table_xform.AddTranslateOp().Set(
    Gf.Vec3d(0.35, 0.0, 0.12)
)
table_xform.AddScaleOp().Set(
    Gf.Vec3f(0.45, 0.50, 0.04)
)

UsdPhysics.CollisionAPI.Apply(table.GetPrim())

# ==========================================
# Create dynamic grasp object
# ==========================================

cube_path = ROOT + "/GraspCube"

cube = UsdGeom.Cube.Define(stage, cube_path)
cube.CreateSizeAttr(1.0)

cube_xform = UsdGeom.Xformable(cube)
cube_xform.AddTranslateOp().Set(
    Gf.Vec3d(0.35, 0.0, 0.18)
)
cube_xform.AddScaleOp().Set(
    Gf.Vec3f(0.04, 0.04, 0.04)
)

cube_prim = cube.GetPrim()

UsdPhysics.CollisionAPI.Apply(cube_prim)
UsdPhysics.RigidBodyAPI.Apply(cube_prim)

mass_api = UsdPhysics.MassAPI.Apply(cube_prim)
mass_api.CreateMassAttr(0.05)

print("===== GRASP DEMO SCENE CREATED =====")
print("Table:", table_path)
print("Cube:", cube_path)
print("Cube size: 0.04 x 0.04 x 0.04 meters")
print("Cube mass: 0.05 kg")
print("===== COMPLETE =====")

