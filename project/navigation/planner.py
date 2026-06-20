import heapq
import math
import numpy as np

class AStarPlanner:
    """
    Implements A* path planning on the occupancy grid map.
    Includes obstacle inflation to ensure the robot doesn't collide
    with walls/obstacles due to its physical size.
    """
    def __init__(self, mapper, safety_radius=0.25):
        self.mapper = mapper
        # Safety radius in meters -> convert to grid cells
        self.safety_radius = safety_radius
        self.inflation_cells = int(math.ceil(safety_radius / mapper.resolution))

    def compute_distance_map(self, occupancy_grid):
        """
        Computes a distance map from each cell to the nearest obstacle.
        Used for fast collision checking with inflation.
        """
        # If mapping is empty, return simple checks
        pass

    def is_cell_safe(self, gx, gy, grid):
        """Checks if a cell is inside the map and far enough from obstacles."""
        if not self.mapper.is_in_grid(gx, gy):
            return False

        # In occupancy_grid, 100 is occupied, -1 is unknown, 0 is free.
        # We treat both occupied and unknown close boundaries as obstacles for safety.
        # Check a square of size (2*inflation_cells + 1) around the cell
        r = self.inflation_cells
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                nx, ny = gx + dx, gy + dy
                if not self.mapper.is_in_grid(nx, ny):
                    # Edge of map is considered an obstacle
                    return False
                if grid[nx, ny] == 100: # Occupied
                    # If Euclidean distance is less than inflation radius
                    if dx*dx + dy*dy <= r*r:
                        return False
                if grid[nx, ny] == -1:  # Unknown — treat as blocked for safe planning
                    if dx*dx + dy*dy <= r*r:
                        return False
        return True

    def plan(self, start_world, goal_world):
        """
        Plans a path from start_world [x, y] to goal_world [x, y].
        Returns:
            path: List of [x, y] world waypoints, or None if no path found.
        """
        grid = self.mapper.get_occupancy_grid()

        gx_start, gy_start = self.mapper.world_to_grid(start_world[0], start_world[1])
        gx_goal, gy_goal = self.mapper.world_to_grid(goal_world[0], goal_world[1])

        # Validate start and goal. If start/goal are inside obstacles,
        # find the nearest safe cell.
        if not self.is_cell_safe(gx_start, gy_start, grid):
            gx_start, gy_start = self.find_nearest_safe_cell(gx_start, gy_start, grid)
        if not self.is_cell_safe(gx_goal, gy_goal, grid):
            gx_goal, gy_goal = self.find_nearest_safe_cell(gx_goal, gy_goal, grid)

        if gx_start is None or gx_goal is None:
            return None

        # A* algorithm initialization
        # Open list element: (f_score, (gx, gy))
        open_set = []
        heapq.heappush(open_set, (0.0, (gx_start, gy_start)))

        # Tracking structures
        came_from = {}
        g_score = { (gx_start, gy_start): 0.0 }
        f_score = { (gx_start, gy_start): self.heuristic((gx_start, gy_start), (gx_goal, gy_goal)) }

        visited = set()

        # 8-connected grid movement actions (dx, dy, cost)
        actions = [
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))
        ]

        while open_set:
            _, current = heapq.heappop(open_set)
            
            if current == (gx_goal, gy_goal):
                # Reconstruct path
                return self.reconstruct_path(came_from, current)

            if current in visited:
                continue
            visited.add(current)

            gx, gy = current

            for dx, dy, step_cost in actions:
                neighbor = (gx + dx, gy + dy)
                
                # Check bounds and safety
                if not self.is_cell_safe(neighbor[0], neighbor[1], grid):
                    continue

                tentative_g_score = g_score[current] + step_cost

                if neighbor not in g_score or tentative_g_score < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score
                    h_score = self.heuristic(neighbor, (gx_goal, gy_goal))
                    f_score[neighbor] = tentative_g_score + h_score
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))

        return None # No path found

    def heuristic(self, p1, p2):
        """Euclidean distance heuristic."""
        return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    def find_nearest_safe_cell(self, gx, gy, grid, search_limit=30):
        """BFS search to find the nearest safe cell if start/goal is inside an obstacle."""
        queue = [(gx, gy)]
        visited = {(gx, gy)}
        
        while queue:
            cx, cy = queue.pop(0)
            if self.is_cell_safe(cx, cy, grid):
                return cx, cy

            # Check neighbors
            for dx, dy in [(1,0), (-1,0), (0,1), (0,-1), (1,1), (1,-1), (-1,1), (-1,-1)]:
                nx, ny = cx + dx, cy + dy
                if self.mapper.is_in_grid(nx, ny) and (nx, ny) not in visited:
                    dist = math.sqrt((nx - gx)**2 + (ny - gy)**2)
                    if dist <= search_limit:
                        visited.add((nx, ny))
                        queue.append((nx, ny))
        return None, None

    def reconstruct_path(self, came_from, current):
        """Traces back the path from goal to start and converts to world coords."""
        grid_path = [current]
        while current in came_from:
            current = came_from[current]
            grid_path.append(current)
        grid_path.reverse()

        # Convert to world coordinates
        world_path = []
        for gx, gy in grid_path:
            x, y = self.mapper.grid_to_world(gx, gy)
            world_path.append([x, y])

        # Smooth path slightly by removing redundant collinear nodes
        return self.smooth_path(world_path)

    def smooth_path(self, path):
        """Basic path smoothing by removing points that are collinear."""
        if len(path) <= 2:
            return path
        
        smoothed = [path[0]]
        for i in range(1, len(path) - 1):
            p_prev = smoothed[-1]
            p_curr = path[i]
            p_next = path[i+1]
            
            # Vector 1 and 2
            v1_x, v1_y = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
            v2_x, v2_y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
            
            # Check if they are collinear (cross product close to 0)
            cross_prod = v1_x * v2_y - v1_y * v2_x
            dot_prod = v1_x * v2_x + v1_y * v2_y
            
            # If they are collinear, skip the current point
            if abs(cross_prod) > 1e-4 or dot_prod < 0:
                smoothed.append(p_curr)
                
        smoothed.append(path[-1])
        return smoothed
