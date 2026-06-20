import numpy as np
import math

class ObjectLocalizer:
    """
    Localizes detected objects in 3D world coordinates.
    Integrates depth-map back-projection and falls back to size-prior
    estimation for monocular cameras when depth is unavailable.
    """
    def __init__(self, camera_fov_y=60.0, image_width=640, image_height=480):
        self.fov_y = math.radians(camera_fov_y)
        self.width = image_width
        self.height = image_height

        # Precompute focal lengths for monocular height-prior fallback
        # f = H / (2 * tan(fov_y / 2))
        self.f_y = self.height / (2.0 * math.tan(self.fov_y / 2.0))
        # f_x assuming square pixels
        self.f_x = self.f_y

        # Physical height prior of the target bottle (0.45 meters)
        self.bottle_height_prior = 0.45

    def localize(self, detection, depth_map=None, view_matrix=None, proj_matrix=None, robot_pose=None):
        """
        Localizes a detection in 3D world coordinates.
        Returns:
            [x, y, z]: 3D world coordinates of the object, or None if localization fails.
        """
        x1, y1, x2, y2 = detection['bbox']
        
        # Bounding box center in pixels
        u = int((x1 + x2) / 2.0)
        v = int((y1 + y2) / 2.0)

        # Bounding box height in pixels
        bbox_height = max(1.0, float(y2 - y1))

        # Clamp center pixels
        u = max(0, min(self.width - 1, u))
        v = max(0, min(self.height - 1, v))

        # Determine distance to object (depth)
        depth = None

        if depth_map is not None:
            y_min, y_max = max(0, int(y1)), min(self.height, int(y2))
            x_min, x_max = max(0, int(x1)), min(self.width, int(x2))
            if y_max > y_min and x_max > x_min:
                # Use center 40% of bbox to avoid floor/background contamination
                bh, bw = y_max - y_min, x_max - x_min
                cy0 = y_min + int(bh * 0.3)
                cy1 = y_min + int(bh * 0.7)
                cx0 = x_min + int(bw * 0.3)
                cx1 = x_min + int(bw * 0.7)
                patch = depth_map[cy0:cy1, cx0:cx1]
                valid_depths = patch[(patch > 0.05) & (patch < 9.9) & (~np.isnan(patch))]
                if len(valid_depths) > 0:
                    depth = float(np.median(valid_depths))
                else:
                    depth = None
            else:
                depth = None

        # Fallback to monocular size-prior estimation if depth is unavailable
        if depth is None:
            depth = (self.f_y * self.bottle_height_prior) / bbox_height
            depth = max(0.3, min(3.0, depth))
            print(f"[Perception] Monocular depth fallback activated: estimated depth = {depth:.2f}m")

        # 1. Coordinate projection in PyBullet simulation (using view and projection matrices)
        if view_matrix is not None and proj_matrix is not None:
            # Normalized Device Coordinates (NDC)
            u_ndc = (2.0 * u / self.width) - 1.0
            v_ndc = 1.0 - (2.0 * v / self.height)
            
            # Extract elements from projection matrix
            # PyBullet projection matrix is 1D column-major (16 elements)
            # p_matrix = [P00, P10, P20, P30, P01, P11, ...]
            # P00 = proj_matrix[0], P11 = proj_matrix[5]
            p00 = proj_matrix[0]
            p11 = proj_matrix[5]

            # In PyBullet camera space, camera looks along negative Z-axis.
            # Z_cam = -depth
            z_cam = -depth
            x_cam = (u_ndc * depth) / p00
            y_cam = (v_ndc * depth) / p11

            # Camera coordinate vector [X_c, Y_c, Z_c, 1]
            p_cam = np.array([x_cam, y_cam, z_cam, 1.0])

            # View matrix transforms world -> camera. Invert it to get camera -> world.
            v_mat = np.array(view_matrix).reshape(4, 4).T # PyBullet is column-major, transpose to get row-major
            v_mat_inv = np.linalg.inv(v_mat)

            # Reconstruct world position
            p_world = v_mat_inv.dot(p_cam)
            world_pos = p_world[:3] / p_world[3]
            
            return world_pos.tolist()

        # 2. Fallback projection using simple camera geometry (for real-world/Jetson Nano)
        # Assuming camera is mounted at a known relative position on the robot
        if robot_pose is not None:
            # Calculate coordinates relative to camera frame:
            # Standard camera frame: Z is forward, X is right, Y is down
            z_cam = depth
            x_cam = (u - (self.width / 2.0)) * depth / self.f_x
            y_cam = (v - (self.height / 2.0)) * depth / self.f_y

            # Convert relative camera coordinates to robot frame, and then to world frame.
            # For simplicity, if robot has a hardcoded camera link location (e.g. xyz="0.15 0 0.15" in URDF):
            cam_offset_x = 0.15
            cam_offset_y = 0.0
            cam_offset_z = 0.15

            # Robot frame coordinates:
            # X_robot points forward (corresponds to Z_cam)
            # Y_robot points left (corresponds to -X_cam)
            # Z_robot points up (corresponds to -Y_cam)
            x_robot = cam_offset_x + z_cam
            y_robot = cam_offset_y - x_cam
            z_robot = cam_offset_z - y_cam

            # Transform robot frame [x_robot, y_robot, z_robot] to world frame using robot_pose [rx, ry, ryaw]
            rx, ry, ryaw = robot_pose
            cos_yaw = math.cos(ryaw)
            sin_yaw = math.sin(ryaw)

            x_world = rx + x_robot * cos_yaw - y_robot * sin_yaw
            y_world = ry + x_robot * sin_yaw + y_robot * cos_yaw
            z_world = z_robot # Assuming flat ground

            return [x_world, y_world, z_world]

        return None
