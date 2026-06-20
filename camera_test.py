import pybullet as p
import pybullet_data
import cv2
import numpy as np
import time

# ====================================
# Start PyBullet
# ====================================

p.connect(p.GUI)

p.setAdditionalSearchPath(pybullet_data.getDataPath())

p.setGravity(0, 0, -9.81)

# ====================================
# GUI Camera
# ====================================

p.resetDebugVisualizerCamera(
    cameraDistance=4,
    cameraYaw=45,
    cameraPitch=-30,
    cameraTargetPosition=[1, 0, 0]
)

# ====================================
# Ground
# ====================================

p.loadURDF("plane.urdf")

# ====================================
# Robot
# ====================================

robot = p.loadURDF(
    "r2d2.urdf",
    [0, 0, 0],
    useFixedBase=True
)

print("Robot loaded")

# ====================================
# Bottle
# ====================================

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
    basePosition=[2, 0, 0.25]
)

print("Bottle loaded")

# ====================================
# Save Image Once
# ====================================

saved = False

# ====================================
# Main Loop
# ====================================

while True:

    # Fixed camera looking at robot and bottle

    view_matrix = p.computeViewMatrix(
        cameraEyePosition=[0, -3, 1.5],
        cameraTargetPosition=[2, 0, 0.25],
        cameraUpVector=[0, 0, 1]
    )

    projection_matrix = p.computeProjectionMatrixFOV(
        fov=60,
        aspect=640 / 480,
        nearVal=0.1,
        farVal=20
    )

    width, height, rgbImg, depthImg, segImg = p.getCameraImage(
        width=640,
        height=480,
        viewMatrix=view_matrix,
        projectionMatrix=projection_matrix,
        renderer=p.ER_BULLET_HARDWARE_OPENGL
    )

    frame = np.array(rgbImg, dtype=np.uint8)

    frame = frame.reshape(
        (height, width, 4)
    )

    frame = frame[:, :, :3]

    frame = cv2.cvtColor(
        frame,
        cv2.COLOR_RGB2BGR
    )

    cv2.imshow(
        "Robot Camera",
        frame
    )

    if not saved:
        cv2.imwrite(
            "robot_view.jpg",
            frame
        )
        print("robot_view.jpg saved")
        saved = True

    key = cv2.waitKey(1)

    if key == 27:
        break

    p.stepSimulation()

    time.sleep(1 / 30)

cv2.destroyAllWindows()
p.disconnect()