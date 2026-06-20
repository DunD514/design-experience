import math
import numpy as np

class PathNavigator:
    """
    Follows a 2D path using a look-ahead steering controller (Pure Pursuit style)
    and integrates reactive obstacle avoidance using real-time LiDAR scan readings.
    """
    def __init__(self, kp_linear=1.0, kp_angular=2.5, max_linear_speed=0.3, max_angular_speed=1.0):
        self.kp_linear = kp_linear
        self.kp_angular = kp_angular
        self.max_linear_speed = max_linear_speed
        self.max_angular_speed = max_angular_speed
        
        # Look-ahead distance for path following
        self.look_ahead_dist = 0.3 # meters
        
        # Obstacle avoidance parameters
        self.collision_threshold = 0.35 # meters (front obstacle distance)
        self.safety_slowdown_dist = 0.65 # meters (start slowing down)
        self._stuck_counter = 0
        self._stuck_threshold = 480  # ~2s at 240Hz

    def navigate(self, current_pose, path, lidar_ranges, lidar_angles, target_pos=None, robot=None, bottle_id=None):
        """
        Calculates linear and angular velocities to follow the path while avoiding obstacles.
        
        current_pose: [x, y, yaw]
        path: List of [x, y] waypoints
        lidar_ranges: List of ranges from latest LiDAR scan
        lidar_angles: List of beam angles in radians
        target_pos: Optional [x, y, z] target object coordinates to ignore in scans
        robot: Optional Robot instance to query link poses for self-collision filtering
        bottle_id: Optional target bottle ID to filter out grasped bottle from scans
        
        Returns:
             v: linear velocity command (m/s)
             w: angular velocity command (rad/s)
             arrived: bool (True if path completed)
        """
        if not path or len(path) == 0:
            return 0.0, 0.0, True

        x, y, yaw = current_pose

        # Filter out self-collisions with robot arm and grasped payload
        filtered_ranges = list(lidar_ranges)
        if robot is not None:
            import pybullet as p
            ignore_positions = []
            # Gather robot link positions in world coordinates
            for link_name in ["link1", "link2", "link3", "link4", "gripper"]:
                try:
                    pos, _ = robot.get_link_pose(link_name)
                    ignore_positions.append(pos)
                except:
                    pass
            # Gather bottle position in world coordinates if held
            if bottle_id is not None:
                try:
                    pos, _ = p.getBasePositionAndOrientation(bottle_id)
                    ignore_positions.append(pos)
                except:
                    pass

            for idx, (r, angle) in enumerate(zip(lidar_ranges, lidar_angles)):
                # Calculate world position of this lidar hit point
                hit_x = x + r * math.cos(yaw + angle)
                hit_y = y + r * math.sin(yaw + angle)

                is_self = False
                for pos in ignore_positions:
                    d = math.sqrt((hit_x - pos[0])**2 + (hit_y - pos[1])**2)
                    if d < 0.25:  # filter radius of 25cm
                        is_self = True
                        break
                if is_self:
                    filtered_ranges[idx] = 5.0  # Set to max range (no obstacle)

        # 1. Find the target waypoint on the path
        # Find the first waypoint that is further than the look-ahead distance,
        # or default to the last waypoint if all are closer (we are near the end).
        # Find the index of the closest waypoint to the robot
        closest_idx = 0
        min_dist = float('inf')
        for idx, pt in enumerate(path):
            dist = math.sqrt((pt[0] - x)**2 + (pt[1] - y)**2)
            if dist < min_dist:
                min_dist = dist
                closest_idx = idx

        # Search forward from the closest waypoint to find the look-ahead target
        target_pt = None
        target_idx = closest_idx
        for idx in range(closest_idx, len(path)):
            pt = path[idx]
            dist = math.sqrt((pt[0] - x)**2 + (pt[1] - y)**2)
            if dist > self.look_ahead_dist:
                target_pt = pt
                target_idx = idx
                break
        
        if target_pt is None:
            # If no point is beyond look-ahead, pick the final goal point
            target_pt = path[-1]
            target_idx = len(path) - 1

        # Check if we have arrived at the final goal
        final_goal = path[-1]
        dist_to_goal = math.sqrt((final_goal[0] - x)**2 + (final_goal[1] - y)**2)
        if dist_to_goal < 0.20:  # Arrival threshold (20 cm)
            return 0.0, 0.0, True

        # 2. Calculate steering heading error
        # Target coordinate in local robot frame
        dx = target_pt[0] - x
        dy = target_pt[1] - y
        
        # Global angle to target
        target_angle = math.atan2(dy, dx)
        
        # Heading error wrapped to [-pi, pi]
        heading_error = target_angle - yaw
        heading_error = math.atan2(math.sin(heading_error), math.cos(heading_error))

        # 3. Reactive Obstacle Avoidance using LiDAR
        # Calculate target relative angle and distance if available
        rel_target_angle = None
        dist_to_target = None
        if target_pos is not None:
            tdx = target_pos[0] - x
            tdy = target_pos[1] - y
            dist_to_target = math.sqrt(tdx*tdx + tdy*tdy)
            angle_to_target = math.atan2(tdy, tdx)
            rel_target_angle = angle_to_target - yaw
            rel_target_angle = math.atan2(math.sin(rel_target_angle), math.cos(rel_target_angle))

        # Look at the front cone (-45 to +45 degrees) for obstacles
        min_front_dist = float('inf')
        left_obst_count = 0
        right_obst_count = 0

        for r, angle in zip(filtered_ranges, lidar_angles):
            # Check if this ray is hitting the target cylinder (ignored for obstacle avoidance)
            is_target = False
            if target_pos is not None and rel_target_angle is not None:
                angle_diff = angle - rel_target_angle
                angle_diff = math.atan2(math.sin(angle_diff), math.cos(angle_diff))
                # Cylinder radius is 0.12m. We mask out within angle tolerance and distance
                if abs(angle_diff) < 0.35:
                    expected_r = dist_to_target - 0.12
                    if abs(r - expected_r) < 0.25 or r < dist_to_target:
                        is_target = True

            if is_target:
                continue

            # Check only beams in front of the robot (-45 to 45 deg)
            if -math.pi/4 <= angle <= math.pi/4:
                if r < min_front_dist:
                    min_front_dist = r
                
                # Check where obstacles are (left vs right)
                if r < self.safety_slowdown_dist:
                    if angle > 0: # Left side
                        left_obst_count += 1
                    else: # Right side
                        right_obst_count += 1

        # Determine base speeds
        v_cmd = self.max_linear_speed
        w_cmd = self.kp_angular * heading_error

        # If heading error is large, rotate in place first
        if abs(heading_error) > math.pi / 4: # > 45 degrees
            v_cmd = 0.0
            # Steer at max angular speed scaled by error
            w_cmd = np.clip(self.kp_angular * heading_error, -self.max_angular_speed, self.max_angular_speed)
            return v_cmd, w_cmd, False

        # Obstacle avoidance logic
        if min_front_dist < self.safety_slowdown_dist:
            # Scale down linear velocity proportionally
            scale = (min_front_dist - self.collision_threshold) / (self.safety_slowdown_dist - self.collision_threshold)
            scale = max(0.0, min(1.0, scale))
            v_cmd = v_cmd * scale
            
            # If extremely close, stop and turn away from obstacles
            if min_front_dist < self.collision_threshold:
                self._stuck_counter += 1
                if self._stuck_counter > self._stuck_threshold:
                    # Stuck recovery: creep forward with slight turn toward goal
                    v_cmd = 0.05
                    w_cmd = np.clip(self.kp_angular * heading_error, -0.4, 0.4)
                    self._stuck_counter = 0
                    return float(v_cmd), float(w_cmd), False

                v_cmd = 0.0
                
                # Turn away from the side with more/closer obstacles
                if left_obst_count > right_obst_count:
                    # Obstacles on left, turn right (CW, negative angular)
                    w_cmd = -self.max_angular_speed
                else:
                    # Obstacles on right, turn left (CCW, positive angular)
                    w_cmd = self.max_angular_speed

        else:
            self._stuck_counter = 0

        # Clip commands to safety limits
        v_cmd = np.clip(v_cmd, 0.0, self.max_linear_speed)
        w_cmd = np.clip(w_cmd, -self.max_angular_speed, self.max_angular_speed)

        return float(v_cmd), float(w_cmd), False
