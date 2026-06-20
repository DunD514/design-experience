import pybullet as p
import pybullet_data
import time

# =====================================
# Start PyBullet
# =====================================

p.connect(p.GUI)

p.setAdditionalSearchPath(pybullet_data.getDataPath())

p.setGravity(0, 0, -9.81)

# =====================================
# Camera
# =====================================

p.resetDebugVisualizerCamera(
    cameraDistance=3,
    cameraYaw=45,
    cameraPitch=-35,
    cameraTargetPosition=[0, 0, 0]
)

# =====================================
# Ground
# =====================================

p.loadURDF("plane.urdf")

# =====================================
# Robot
# =====================================

robot = p.loadURDF(
    "r2d2.urdf",
    [0, 0, 0.1]
)

p.addUserDebugText(
    "ROBOT",
    [0, 0, 1],
    textColorRGB=[0, 1, 0],
    textSize=2
)

# =====================================
# Bottle
# =====================================

bottle_visual = p.createVisualShape(
    shapeType=p.GEOM_CYLINDER,
    radius=0.15,
    length=0.5,
    rgbaColor=[1, 0, 0, 1]
)

bottle_collision = p.createCollisionShape(
    shapeType=p.GEOM_CYLINDER,
    radius=0.15,
    height=0.5
)

bottle = p.createMultiBody(
    baseMass=1,
    baseCollisionShapeIndex=bottle_collision,
    baseVisualShapeIndex=bottle_visual,
    basePosition=[1, 0, 0.25]
)

p.addUserDebugText(
    "BOTTLE",
    [1, 0, 0.8],
    textColorRGB=[1, 0, 0],
    textSize=2
)

print("Robot ID:", robot)
print("Bottle ID:", bottle)

# =====================================
# Simulation Loop
# =====================================

while True:

    p.stepSimulation()

    time.sleep(1 / 240)