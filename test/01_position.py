import omni
import omni.usd
from pxr import UsdPhysics

stage = omni.usd.get_context().get_stage()

print("===== OPENARM JOINT SCAN =====")

for prim in stage.Traverse():
    if prim.GetTypeName() == "PhysicsRevoluteJoint":
        print("Joint:", prim.GetPath())

print("===== SCAN COMPLETE =====")
