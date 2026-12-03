"""Plan collision-free routes and turn them into continuous action chunks.

Use a direct route when the goal is visible and A* when an obstacle
blocks the way. Simplify the resulting waypoints, then replay bounded
(x, y) movement commands through the simulator. Pad the chunk with
zero actions if the gripper reaches the goal before the horizon.
"""

import math
import heapq

from .env import (
    is_position_valid,
    is_segment_clear,
    step,
    MAX_STEP_PX,
)

NEIGHBOR_OFFSETS = ((1, 0), (-1, 0), (0, 1), (0, -1))
POSITION_TOLERANCE = 1e-6
EXPERT_CLEARANCE = 1.5


def is_expert_segment_clear(start, end):
    """Check a planning segment with extra clearance around each obstacle."""
    return is_segment_clear(start, end, extra_clearance=EXPERT_CLEARANCE)


def nearest_grid_position(pos):
    """Takes a fractional position, finds the four surrounding integer grid points, 
    sorts them by Euclidean distance, and returns the nearest collision-free grid point"""
    x, y = pos
    candidates = [
        (math.floor(x), math.floor(y)),
        (math.floor(x), math.ceil(y)),
        (math.ceil(x), math.floor(y)),
        (math.ceil(x), math.ceil(y)),
    ]

    candidates = list(set(candidates))

    candidates.sort(key=lambda point: (math.hypot(x - point[0], y - point[1]), point))
    
    for point in candidates:
        if is_expert_segment_clear(pos, point):
            return point

    return None


def a_star(start_cell, goal_cell):
    """Searches a route through A* algorithm with integer grid points only."""

    def h(cell):
        return abs(cell[0] - goal_cell[0]) + abs(cell[1] - goal_cell[1])

    if not is_expert_segment_clear(start_cell, start_cell):
        return None
    if not is_expert_segment_clear(goal_cell, goal_cell):
        return None
    
    frontier = []

    g_score = {start_cell: 0}
    came_from = {}
    heapq.heappush(frontier, (h(start_cell), 0, start_cell))

    while frontier:
        _, g, current = heapq.heappop(frontier)
        if g != g_score[current]:
            continue

        if current == goal_cell:
            path = [current]
            while path[-1] != start_cell:
                path.append(came_from[path[-1]])
            path.reverse()
            return path

        x, y = current
        neighbors = [(x + dx, y + dy) for dx, dy in NEIGHBOR_OFFSETS]
        
        for neighbor in neighbors:
            if is_expert_segment_clear(current, neighbor):
                new_g = g_score[current] + 1
                if new_g < g_score.get(neighbor, math.inf):
                    g_score[neighbor] = new_g
                    came_from[neighbor] = current
                    heapq.heappush(frontier, (new_g + h(neighbor), new_g, neighbor))

    return None


def validate_endpoint(pos, name):
    """Validates that a position is within the workspace and not inside an obstacle."""
    if not is_position_valid(pos):
        raise ValueError(
            f"{name} position {pos} is outside the workspace."
        )

    if not is_expert_segment_clear(pos, pos):
        raise ValueError(
            f"{name} position {pos} is inside an obstacle."
        )


def plan_path(start, goal):
    """Plans a path from start to goal, returning a list of waypoints."""
    start, goal = tuple(start), tuple(goal)

    validate_endpoint(start, "Start")
    validate_endpoint(goal, "Goal")

    if start == goal:
        return [start]

    if is_expert_segment_clear(start, goal):
        return [start, goal]

    else:
        start_cell = nearest_grid_position(start)
        goal_cell = nearest_grid_position(goal)

        if start_cell is None:
            raise ValueError(f"No valid grid position found near start {start}.")
        if goal_cell is None:
            raise ValueError(f"No valid grid position found near goal {goal}.")

        path_cells = a_star(start_cell, goal_cell)

        if path_cells is None:
            raise ValueError("No path found between start and goal.")

        if path_cells[0] != start:
            path_cells.insert(0, start)
        if path_cells[-1] != goal:
            path_cells.append(goal)
        return path_cells


def simplify_path(path):
    """Simplifies a path by removing unnecessary waypoints while ensuring collision-free segments."""
    if not path:
        return []
    
    simplified = [path[0]]
    current = 0

    while current < len(path) - 1:
        for i in range(len(path)-1, current, -1):
            if is_expert_segment_clear(simplified[-1], path[i]):
                simplified.append(path[i])
                current = i
                break
        else:
            raise ValueError(f"No clear segment from waypoint {path[current]}")

    return simplified


def expert_action_chunk(start, goal, horizon):
    """Generates a chunk of expert actions from start to goal, up to the specified horizon."""
    waypoints = simplify_path(plan_path(start, goal))

    actions = []

    idx = 1
    current_pos = start

    while idx < len(waypoints) and len(actions) < horizon:
        waypoint = waypoints[idx]
        offset_x = waypoint[0] - current_pos[0]
        offset_y = waypoint[1] - current_pos[1]
        scale = max(MAX_STEP_PX, abs(offset_x), abs(offset_y))
        action = (offset_x/scale, offset_y/scale)
        actions.append(action)

        new_pos = step(current_pos, action)

        if new_pos == current_pos:
            raise ValueError("Unable to find a valid action")

        if math.sqrt((new_pos[0] - waypoint[0])**2 + (new_pos[1] - waypoint[1])**2) < POSITION_TOLERANCE:
            idx += 1

        current_pos = new_pos

    actions.extend([(0.0, 0.0)] * (horizon - len(actions)))
    return actions
