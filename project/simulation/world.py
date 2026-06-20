import pybullet as p
import pybullet_data
import os
import time

class SimulationWorld:
    """
    Manages the PyBullet environment, including the ground plane, walls,
    obstacles, and target objects (e.g., the bottle to retrieve).
    """
    def __init__(self, use_gui=True, gravity=-9.81):
        self.use_gui = use_gui
        self.gravity = gravity
        self.physics_client = None
        self.obstacles = []
        self.bottle_id = None
        self.bottle_pos = [1.0, 1.0, 0.125] # default position

    def connect(self):
        """Connects to PyBullet physics server."""
        if self.use_gui:
            self.physics_client = p.connect(p.GUI)
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)
            # Position debug camera to view the scene nicely
            p.resetDebugVisualizerCamera(
                cameraDistance=3.5,
                cameraYaw=45,
                cameraPitch=-35,
                cameraTargetPosition=[0, 0, 0.2]
            )
        else:
            self.physics_client = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, self.gravity)
        self.load_environment()

    def load_environment(self):
        """Loads ground plane, walls, obstacles, and targets."""
        # Ground plane
        p.loadURDF("plane.urdf")

        # Create room walls (4 walls to box the robot in, making it a safe navigation space)
        # Wall dimensions: halfExtents = [length, width, height]
        wall_thickness = 0.1
        wall_height = 0.5
        room_size = 3.0 # 6m x 6m room (from -3 to +3)

        # Collision & Visual shapes for walls
        wall_col_x = p.createCollisionShape(p.GEOM_BOX, halfExtents=[room_size, wall_thickness, wall_height])
        wall_col_y = p.createCollisionShape(p.GEOM_BOX, halfExtents=[wall_thickness, room_size, wall_height])
        
        wall_vis_blue = p.createVisualShape(p.GEOM_BOX, halfExtents=[room_size, wall_thickness, wall_height], rgbaColor=[0.2, 0.4, 0.8, 1])
        wall_vis_red = p.createVisualShape(p.GEOM_BOX, halfExtents=[wall_thickness, room_size, wall_height], rgbaColor=[0.8, 0.2, 0.2, 1])

        # Spawn boundary walls
        # North wall
        w_north = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=wall_col_x, baseVisualShapeIndex=wall_vis_blue, basePosition=[0, room_size, wall_height])
        # South wall
        w_south = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=wall_col_x, baseVisualShapeIndex=wall_vis_blue, basePosition=[0, -room_size, wall_height])
        # East wall
        w_east = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=wall_col_y, baseVisualShapeIndex=wall_vis_red, basePosition=[room_size, 0, wall_height])
        # West wall
        w_west = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=wall_col_y, baseVisualShapeIndex=wall_vis_red, basePosition=[-room_size, 0, wall_height])

        self.obstacles.extend([w_north, w_south, w_east, w_west])

        # Spawn some internal obstacles for navigation testing
        obs_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.25, 0.25, 0.4])
        obs_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.25, 0.25, 0.4], rgbaColor=[0.6, 0.6, 0.6, 1])
        
        o1 = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=obs_col, baseVisualShapeIndex=obs_vis, basePosition=[-1.0, 1.0, 0.4])
        o2 = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=obs_col, baseVisualShapeIndex=obs_vis, basePosition=[1.0, -1.0, 0.4])
        
        self.obstacles.extend([o1, o2])

        # Spawn the target bottle (Red cylinder)
        self.spawn_bottle(self.bottle_pos)

    def spawn_bottle(self, position):
        """Spawns the target bottle at the specified position."""
        if self.bottle_id is not None:
            p.removeBody(self.bottle_id)

        self.bottle_pos = position
        bottle_radius = 0.12
        bottle_height = 0.45

        bottle_visual = p.createVisualShape(
            shapeType=p.GEOM_CYLINDER,
            radius=bottle_radius,
            length=bottle_height,
            rgbaColor=[1, 0, 0, 1]
        )

        bottle_collision = p.createCollisionShape(
            shapeType=p.GEOM_CYLINDER,
            radius=bottle_radius,
            height=bottle_height
        )

        # Place cylinder base on the ground (its center is at height/2)
        z_pos = position[2] if len(position) > 2 else bottle_height / 2.0

        self.bottle_id = p.createMultiBody(
            baseMass=1.0,
            baseCollisionShapeIndex=bottle_collision,
            baseVisualShapeIndex=bottle_visual,
            basePosition=[position[0], position[1], z_pos]
        )

        # Add text label above bottle
        p.addUserDebugText(
            "BOTTLE",
            [position[0], position[1], z_pos + 0.3],
            textColorRGB=[1, 0, 0],
            textSize=1.5,
            lifeTime=0 # Persistent
        )

    def step(self):
        """Steps the physics simulation."""
        p.stepSimulation()

    def get_bottle_pose(self):
        """Returns the current [x, y, z] position and [x, y, z, w] orientation of the bottle."""
        if self.bottle_id is None:
            return None, None
        return p.getBasePositionAndOrientation(self.bottle_id)

    def disconnect(self):
        """Disconnects PyBullet physics client."""
        if self.physics_client is not None:
            p.disconnect(self.physics_client)
            self.physics_client = None
