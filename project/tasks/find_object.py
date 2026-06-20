import time
import math

class FindObjectTask:
    """
    Implements the behavior to find and locate a target object (e.g. 'bottle').
    Rotates the robot slowly in place, captures camera feeds, runs YOLO,
    and localizes the object's 3D position in world coordinates when found.
    """
    def __init__(self, robot, camera, detector, localizer, target_class='bottle'):
        self.robot = robot
        self.camera = camera
        self.detector = detector
        self.localizer = localizer
        self.target_class = target_class

        self.spin_speed = 1.5  # rad/s — slower spin for better camera coverage
        self.min_confidence = 0.55
        self.target_pos_world = None
        self.search_start_time = None
        self.timeout = 30.0

        self.last_run_time = 0.0
        self.run_dt = 0.5  # 2 Hz detection during search

        # Temporal filtering: require consecutive detections before declaring found
        self.consecutive_hits = 0
        self.required_hits = 2
        self.last_target_det = None

    def start(self):
        """Starts/resets the search task."""
        self.target_pos_world = None
        self.search_start_time = time.time()
        self.last_run_time = 0.0
        self.consecutive_hits = 0
        self.last_target_det = None
        print(f"[Task:Find] Searching for target class: '{self.target_class}'...")

    def _match_detection(self, det):
        if det['class'] == self.target_class and det['conf'] >= self.min_confidence:
            return True
        # Sim-only alias for red cylinder geometry
        if self.target_class == 'bottle' and det['class'] == 'fire hydrant' and det['conf'] >= self.min_confidence:
            return True
        return False

    def update(self, view_matrix, proj_matrix):
        """
        Executes one step of the search task.
        Returns:
            status: 'searching', 'found', or 'failed' (timeout)
            result: [x, y, z] world coordinates if found, else None
        """
        if self.search_start_time is None:
            self.start()

        if time.time() - self.search_start_time > self.timeout:
            print("[Task:Find] Search timed out without finding target.")
            self.robot.set_wheel_velocities(0.0, 0.0)
            return 'failed', None

        self.robot.set_wheel_velocities(0.0, self.spin_speed)

        curr_time = time.time()
        if curr_time - self.last_run_time < self.run_dt:
            return 'searching', None
        self.last_run_time = curr_time

        # Stop rotation during capture for stable detection and localization
        self.robot.set_wheel_velocities(0.0, 0.0)

        rgb, depth, cap_view, cap_proj = self.camera.capture()
        if rgb is None:
            self.robot.set_wheel_velocities(0.0, self.spin_speed)
            return 'searching', None
        if cap_view is not None:
            view_matrix = cap_view
        if cap_proj is not None:
            proj_matrix = cap_proj

        detections = self.detector.detect(rgb)

        best_det = None
        for det in detections:
            if self._match_detection(det):
                if best_det is None or det['conf'] > best_det['conf']:
                    best_det = det

        if best_det is not None:
            self.consecutive_hits += 1
            self.last_target_det = best_det
            print(f"[Task:Find] Hit {self.consecutive_hits}/{self.required_hits}: "
                  f"'{best_det['class']}' conf={best_det['conf']:.2f}")
        else:
            self.consecutive_hits = 0
            self.last_target_det = None
            # Resume spinning while searching
            self.robot.set_wheel_velocities(0.0, self.spin_speed)
            return 'searching', None

        if self.consecutive_hits < self.required_hits or self.last_target_det is None:
            self.robot.set_wheel_velocities(0.0, self.spin_speed)
            return 'searching', None

        self.robot.set_wheel_velocities(0.0, 0.0)
        print(f"[Task:Find] Target '{self.target_class}' confirmed "
              f"(conf={self.last_target_det['conf']:.2f})")

        robot_pos, robot_orn = self.robot.get_pose()
        import pybullet as p
        robot_yaw = p.getEulerFromQuaternion(robot_orn)[2]

        world_pos = self.localizer.localize(
            self.last_target_det,
            depth_map=depth,
            view_matrix=view_matrix,
            proj_matrix=proj_matrix,
            robot_pose=[robot_pos[0], robot_pos[1], robot_yaw]
        )

        if world_pos is not None:
            self.target_pos_world = world_pos
            print(f"[Task:Find] Localized target at World Coordinates: "
                  f"[X={world_pos[0]:.2f}, Y={world_pos[1]:.2f}, Z={world_pos[2]:.2f}]")
            return 'found', world_pos

        print("[Task:Find] Warning: Target detected but localization failed. Continuing search.")
        self.consecutive_hits = 0
        self.robot.set_wheel_velocities(0.0, self.spin_speed)
        return 'searching', None
