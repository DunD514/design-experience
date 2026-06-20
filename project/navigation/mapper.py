import numpy as np
import math

class OccupancyGridMapper:
    """
    Builds and maintains a 2D occupancy grid map of the environment
    using robot odometry and LiDAR scans. Uses log-odds mapping.
    """
    def __init__(self, width=200, height=200, resolution=0.05, origin_offset=[-5.0, -5.0]):
        self.width = width
        self.height = height
        self.resolution = resolution
        self.origin_x = origin_offset[0]
        self.origin_y = origin_offset[1]

        # Log-odds representation: 0.0 is unknown (probability 0.5)
        self.grid_log_odds = np.zeros((self.width, self.height), dtype=np.float32)

        # Mapping parameters
        self.l_occ = 0.85     # log-odds increment for occupied cells (probability ~0.7)
        self.l_free = 0.4    # log-odds decrement for free cells (probability ~0.4)
        self.l_min = -2.0     # lower bound on log-odds (prob ~0.12)
        self.l_max = 3.5      # upper bound on log-odds (prob ~0.97)

        # Helper array to track if a cell was updated in the current scan
        self.updated_cells = np.zeros((self.width, self.height), dtype=bool)

    def world_to_grid(self, x, y):
        """Converts world coordinates [x, y] to grid cell coordinates [gx, gy]."""
        gx = int(math.floor((x - self.origin_x) / self.resolution))
        gy = int(math.floor((y - self.origin_y) / self.resolution))
        return gx, gy

    def grid_to_world(self, gx, gy):
        """Converts grid cell coordinates [gx, gy] to world coordinates [x, y]."""
        x = gx * self.resolution + self.origin_x + self.resolution / 2.0
        y = gy * self.resolution + self.origin_y + self.resolution / 2.0
        return x, y

    def is_in_grid(self, gx, gy):
        """Checks if grid cell is within map boundaries."""
        return 0 <= gx < self.width and 0 <= gy < self.height

    def get_line_points(self, x0, y0, x1, y1):
        """
        Bresenham's Line Algorithm to trace cells from start (x0, y0) to end (x1, y1).
        Returns a list of coordinate tuples (x, y) along the line.
        """
        points = []
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        x, y = x0, y0
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1

        if dx > dy:
            err = dx / 2.0
            while x != x1:
                points.append((x, y))
                err -= dy
                if err < 0:
                    y += sy
                    err += dx
                x += sx
        else:
            err = dy / 2.0
            while y != y1:
                points.append((x, y))
                err -= dx
                if err < 0:
                    x += sx
                    err += dy
                y += sy
        
        points.append((x, y))
        return points

    def update_map(self, robot_x, robot_y, robot_yaw, ranges, angles, max_range):
        """
        Updates the occupancy grid map based on a single LiDAR scan and robot pose.
        """
        gx_robot, gy_robot = self.world_to_grid(robot_x, robot_y)
        if not self.is_in_grid(gx_robot, gy_robot):
            return # Robot is out of map bounds

        # Set of cells updated in this scan to prevent double updates
        free_cells = set()
        occupied_cells = set()

        for dist, angle in zip(ranges, angles):
            # Compute world angle of beam
            beam_yaw = robot_yaw + angle
            
            # Hit point in world coordinates
            hit_x = robot_x + dist * math.cos(beam_yaw)
            hit_y = robot_y + dist * math.sin(beam_yaw)
            
            gx_hit, gy_hit = self.world_to_grid(hit_x, hit_y)
            
            # Trace the ray from robot to hit point
            # Clamp endpoints to grid boundary to avoid crashing
            gx_hit_clamped = max(0, min(self.width - 1, gx_hit))
            gy_hit_clamped = max(0, min(self.height - 1, gy_hit))

            ray_cells = self.get_line_points(gx_robot, gy_robot, gx_hit_clamped, gy_hit_clamped)

            # If there was a hit (distance is less than max range), the last cell is occupied
            is_hit = (dist < max_range - 0.05) and self.is_in_grid(gx_hit, gy_hit)

            if is_hit:
                occupied_cells.add((gx_hit_clamped, gy_hit_clamped))
                # All cells before the hit are free
                for cell in ray_cells[:-1]:
                    if cell not in occupied_cells:
                        free_cells.add(cell)
            else:
                # All cells along the ray are free
                for cell in ray_cells:
                    free_cells.add(cell)

        # Apply log-odds updates
        for gx, gy in free_cells:
            if self.is_in_grid(gx, gy):
                self.grid_log_odds[gx, gy] = max(self.grid_log_odds[gx, gy] - self.l_free, self.l_min)

        for gx, gy in occupied_cells:
            if self.is_in_grid(gx, gy):
                # Occupied updates take precedence over free updates
                self.grid_log_odds[gx, gy] = min(self.grid_log_odds[gx, gy] + self.l_occ, self.l_max)

    def get_occupancy_grid(self):
        """
        Converts the log-odds grid into a standard occupancy representation:
        -1: Unknown
         0: Free
        100: Occupied
        """
        grid = np.full(self.grid_log_odds.shape, -1, dtype=np.int8)
        
        # Calculate probabilities from log-odds: p = 1 / (1 + exp(-l))
        probs = 1.0 / (1.0 + np.exp(-self.grid_log_odds))

        # Thresholding:
        # Prob < 0.35 -> Free (0)
        # Prob > 0.65 -> Occupied (100)
        # Otherwise -> Unknown (-1) (includes cells near 0.5 log-odds)
        
        grid[probs < 0.35] = 0
        grid[probs > 0.65] = 100
        
        # Re-mark pristine cells (exactly 0 log-odds) as unknown (-1)
        grid[self.grid_log_odds == 0.0] = -1
        
        return grid
