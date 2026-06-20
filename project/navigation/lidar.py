import pybullet as p
import numpy as np
import math

class SimulatedLiDAR:
    """
    Simulates a 2D LiDAR sensor mounted on the robot's 'lidar_link'.
    Uses PyBullet's fast batch raycasting to simulate laser beams.
    """
    def __init__(self, robot, num_rays=180, fov_deg=360.0, max_range=5.0, min_range=0.15):
        self.robot = robot
        self.num_rays = num_rays
        self.fov_rad = math.radians(fov_deg)
        self.max_range = max_range
        self.min_range = min_range
        
        # Calculate angle increments
        # For a 360-degree LiDAR, angles range from -pi to +pi
        half_fov = self.fov_rad / 2.0
        self.angles = np.linspace(-half_fov, half_fov, num_rays, endpoint=False)

    def scan(self):
        """
        Executes a LiDAR scan.
        Returns:
            ranges: list of float values (distance in meters, capped at max_range)
            angles: list of beam angles in radians
            hit_positions: list of [x, y, z] world coordinates of hits
        """
        try:
            lidar_pos, lidar_orn = self.robot.get_link_pose("lidar_link")
        except ValueError:
            # Fallback to base link if lidar_link is missing
            lidar_pos, lidar_orn = self.robot.get_pose()

        # Rotation matrix of LiDAR link to align rays with robot orientation
        rot_matrix = np.array(p.getMatrixFromQuaternion(lidar_orn)).reshape(3, 3)

        ray_from_positions = []
        ray_to_positions = []

        for angle in self.angles:
            # Ray direction in local LiDAR frame (yaw around Z axis)
            local_dir = np.array([math.cos(angle), math.sin(angle), 0.0])
            
            # Rotate direction into world frame
            world_dir = rot_matrix.dot(local_dir)
            
            # Start/End points in world frame
            # Offset start slightly by min_range to avoid colliding with the robot body
            start_pt = np.array(lidar_pos) + world_dir * self.min_range
            end_pt = np.array(lidar_pos) + world_dir * self.max_range
            
            ray_from_positions.append(start_pt.tolist())
            ray_to_positions.append(end_pt.tolist())

        # Perform parallel batch ray casting in PyBullet
        results = p.rayTestBatch(ray_from_positions, ray_to_positions)

        ranges = []
        hit_positions = []

        for i, res in enumerate(results):
            hit_body = res[0]
            hit_fraction = res[2] # Fraction in [0, 1]
            hit_pos = res[3] # [x, y, z] in world coordinates

            # Re-cast past robot self-hits to find environment obstacles behind the body
            if hit_body == self.robot.id and hit_fraction < 1.0:
                dir_vec = np.array(ray_to_positions[i]) - np.array(ray_from_positions[i])
                past_frac = min(hit_fraction + 0.005, 0.99)
                start_pt = (np.array(ray_from_positions[i]) + dir_vec * past_frac).tolist()
                retry = p.rayTest(start_pt, ray_to_positions[i])
                if retry[0] != -1 and retry[0] != self.robot.id and retry[2] < 1.0:
                    hit_body = retry[0]
                    hit_pos = retry[3]
                    hit_fraction = past_frac + retry[2] * (1.0 - past_frac)

            if hit_body == self.robot.id:
                ranges.append(self.max_range)
                hit_positions.append(ray_to_positions[i])
            elif hit_fraction >= 1.0:
                ranges.append(self.max_range)
                hit_positions.append(ray_to_positions[i])
            else:
                dist = self.min_range + hit_fraction * (self.max_range - self.min_range)
                ranges.append(dist)
                hit_positions.append(list(hit_pos))

        return ranges, self.angles.tolist(), hit_positions
