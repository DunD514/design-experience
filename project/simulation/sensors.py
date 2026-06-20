import pybullet as p
import numpy as np
import time

class SimulatedIMU:
    """
    Simulates a 6-axis IMU (3-axis accelerometer, 3-axis gyroscope).
    Computes proper acceleration (including gravity) and angular velocities,
    rotated into the robot's local body frame.
    """
    def __init__(self, robot, dt=1.0/240.0):
        self.robot = robot
        self.dt = dt
        self.gravity = np.array([0.0, 0.0, -9.81])
        
        # Keep track of previous velocity for numerical acceleration differentiation
        self.prev_linear_vel = np.array([0.0, 0.0, 0.0])
        self.reset()

    def reset(self):
        """Resets the internal velocity tracker."""
        if self.robot.id is not None:
            lin_vel, _ = self.robot.get_velocity()
            self.prev_linear_vel = np.array(lin_vel)

    def read(self):
        """
        Reads the simulated IMU.
        Returns:
            accel: numpy array [ax, ay, az] (proper acceleration in local frame, m/s^2)
            gyro: numpy array [gx, gy, gz] (angular velocity in local frame, rad/s)
        """
        pos, orn = self.robot.get_pose()
        lin_vel, ang_vel = self.robot.get_velocity()

        # Convert list velocities to numpy arrays
        lin_vel = np.array(lin_vel)
        ang_vel = np.array(ang_vel)

        # 1. Compute world acceleration via finite difference: a = (v - v_prev) / dt
        world_accel = (lin_vel - self.prev_linear_vel) / self.dt
        self.prev_linear_vel = lin_vel.copy()

        # 2. Add gravity offset to compute PROPER acceleration
        # (an accelerometer at rest on the ground reads +9.81 m/s^2 upwards)
        proper_world_accel = world_accel - self.gravity

        # 3. Rotate world measurements into local body frame
        # Get rotation matrix from quaternion
        rot_matrix = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)
        # Body frame = R^T * World frame
        local_accel = rot_matrix.T.dot(proper_world_accel)
        local_gyro = rot_matrix.T.dot(ang_vel)

        return local_accel, local_gyro


class SimulatedCamera:
    """
    Simulates a camera mounted on the robot's 'camera_link'.
    Provides RGB frames and depth maps.
    """
    def __init__(self, robot, width=640, height=480, fov=60.0, near=0.05, far=10.0):
        self.robot = robot
        self.width = width
        self.height = height
        self.fov = fov
        self.near = near
        self.far = far
        self.aspect = width / height

    def get_projection_matrix(self):
        """Computes and returns the camera projection matrix."""
        return p.computeProjectionMatrixFOV(
            fov=self.fov,
            aspect=self.aspect,
            nearVal=self.near,
            farVal=self.far
        )

    def capture(self):
        """
        Captures RGB and Depth frames from the camera's perspective.
        Returns:
            rgb: RGB image (H x W x 3 uint8 numpy array)
            depth: Depth map (H x W float32 numpy array, values in meters)
        """
        # Get camera link pose in world coordinates
        cam_pos, cam_orn = self.robot.get_link_pose("camera_link")

        # In URDF, camera local coordinate frame:
        # X is forward, Y is left, Z is up (or similar). Let's define the view vector.
        # Rotation matrix of camera link
        rot_matrix = np.array(p.getMatrixFromQuaternion(cam_orn)).reshape(3, 3)

        # Forward vector is camera local X-axis (column 0 of rot_matrix)
        forward = rot_matrix[:, 0]
        # Up vector is camera local Z-axis (column 2 of rot_matrix)
        up = rot_matrix[:, 2]

        # Look at target point 1m in front of camera
        target = np.array(cam_pos) + forward * 1.0

        view_matrix = p.computeViewMatrix(
            cameraEyePosition=cam_pos,
            cameraTargetPosition=target.tolist(),
            cameraUpVector=up.tolist()
        )

        proj_matrix = self.get_projection_matrix()

        # Render image
        conn_info = p.getConnectionInfo()
        if conn_info and conn_info.get('connectionMethod') == p.GUI:
            renderer = p.ER_BULLET_HARDWARE_OPENGL
        else:
            renderer = p.ER_TINY_RENDERER

        width, height, rgb_img, depth_img, seg_img = p.getCameraImage(
            width=self.width,
            height=self.height,
            viewMatrix=view_matrix,
            projectionMatrix=proj_matrix,
            renderer=renderer
        )

        # Process RGB image (reshape and extract RGB)
        rgb = np.array(rgb_img, dtype=np.uint8).reshape((self.height, self.width, 4))
        rgb = rgb[:, :, :3] # Slice off alpha channel

        # Process Depth image
        # PyBullet depth is normalized between [0, 1]. Convert to actual distance (meters):
        # depth = far * near / (far - (far - near) * depth_normalized)
        depth_normalized = np.array(depth_img, dtype=np.float32).reshape((self.height, self.width))
        depth = self.far * self.near / (self.far - (self.far - self.near) * depth_normalized)

        return rgb, depth, view_matrix, proj_matrix
