""" 
A 64x64 RGB workspace with 3 coloured target dots (Red, Green, Blue),
8 obstacles (Gray), and a white 2-DOF point-mass gripper. 
Positions are continuous coordinates (x, y) in [2, 61].
"""

import torch
import random

IMG_SIZE = 64
MAX_STEP_PX = 3                            # pixels moved per unit action (1.0)
TARGET_RADIUS = 1                          # radius of target dot in pixels (size of 3x3 square)
GRIPPER_RADIUS = 1                         # radius of gripper dot in pixels (size of 3x3 square)
PADDING = 1.5                              # half-width of the gripper
OBSTACLE_RADIUS = 2                        # pixel radius of a 5x5 obstacle

WORKSPACE_MIN = 2.0
WORKSPACE_MAX = 61.0

COLOURS = {
    "red":   torch.tensor([1.0, 0.0, 0.0]),
    "green": torch.tensor([0.0, 1.0, 0.0]),
    "blue":  torch.tensor([0.0, 0.0, 1.0]),
}
OBSTACLE_COLOUR = torch.tensor([0.5, 0.5, 0.5])
GRIPPER_COLOUR = torch.tensor([1.0, 1.0, 1.0])

# Perimeter tabletop target slots aligned within 4x4 patch centers
TARGET_SLOTS = [
    (4.5, 4.5),  (22.5, 4.5),  (40.5, 4.5),  (58.5, 4.5), 
    (4.5, 22.5),                             (58.5, 22.5),
    (4.5, 40.5),                             (58.5, 40.5),
    (4.5, 58.5), (22.5, 58.5), (40.5, 58.5), (58.5, 58.5)
]

OBSTACLE_SLOTS = [
    (14, 14),  (14, 32),  (14, 50),
    (32, 14),             (32, 50),
    (50, 14),  (50, 32),  (50, 50),
]


def render_env(gripper_pos, targets):
    """Render a 64x64x3 RGB float tensor with 3x3 coloured target dots, 5x5 obstacles, and a 3x3 white gripper."""
    img = torch.zeros(IMG_SIZE, IMG_SIZE, 3, dtype=torch.float32)

    def draw_square(pos, colour, radius=1):
        cx, cy = int(round(float(pos[0]))), int(round(float(pos[1])))
        x0, x1 = max(0, cx - radius), min(IMG_SIZE, cx + radius + 1)
        y0, y1 = max(0, cy - radius), min(IMG_SIZE, cy + radius + 1)
        img[y0:y1, x0:x1] = colour

    for colour_name, t_pos in targets.items():
        draw_square(t_pos, COLOURS[colour_name], radius=TARGET_RADIUS)

    for o_pos in OBSTACLE_SLOTS:
        draw_square(o_pos, OBSTACLE_COLOUR, radius=OBSTACLE_RADIUS)
    
    draw_square(gripper_pos, GRIPPER_COLOUR, radius=GRIPPER_RADIUS)

    return img


def sample_env_state():
    """Spawn the gripper in the central workspace and 3 coloured target dots at distinct perimeter slots."""
    gripper_pos = [random.uniform(28.0, 37.0), random.uniform(28.0, 37.0)]
    chosen_slots = random.sample(TARGET_SLOTS, 3)
    targets = {}
    for colour_name, (sx, sy) in zip(["red", "green", "blue"], chosen_slots):
        targets[colour_name] = [sx + random.uniform(-0.8, 0.8), sy + random.uniform(-0.8, 0.8)]
    return gripper_pos, targets


def obstacle_bounds(extra_clearance=0.0):
    """Return obstacle bounds for the gripper centre with optional extra clearance."""
    bounds = []
    half_width = OBSTACLE_RADIUS + 0.5 + PADDING + extra_clearance
    for cx, cy in OBSTACLE_SLOTS:
        bounds.append(
            (
                cx - half_width,
                cy - half_width,
                cx + half_width,
                cy + half_width,
            )
        )
    return bounds


def line_intersects_rect(start, end, rect_min, rect_max):
    """
    Slab method

    Returns True if the line segment intersects or touches
    the axis-aligned rectangle.
    """
    t_enter, t_exit = 0.0, 1.0

    for origin, destination, lower, upper in zip(start, end, rect_min, rect_max):
        delta = destination - origin

        if abs(delta) < 1e-10:
            if not lower <= origin <= upper:
                return False
            continue

        first, last = sorted(((lower - origin) / delta, (upper - origin) / delta))
        t_enter = max(t_enter, first)
        t_exit = min(t_exit, last)

        if t_enter > t_exit:
            return False

    return True


def is_position_valid(pos):
    """Check whether a position lies within workspace boundaries."""
    x, y = pos
    return (WORKSPACE_MIN <= x <= WORKSPACE_MAX and WORKSPACE_MIN <= y <= WORKSPACE_MAX)

def is_segment_clear(start, end, extra_clearance=0.0):
    """Check the swept gripper against the workspace and expanded obstacles."""

    if not is_position_valid(start) or not is_position_valid(end):
        return False

    for (x0, y0, x1, y1) in obstacle_bounds(extra_clearance):
        if line_intersects_rect(start, end, (x0, y0), (x1, y1)):
            return False
    return True


def step(gripper_pos, action):
    """Steps the gripper based on action if collision free."""
    gx, gy = gripper_pos
    dx, dy = action

    dx = max(-1, min(1, dx))
    dy = max(-1, min(1, dy))

    new_gripper_pos = (gx + MAX_STEP_PX*dx, gy + MAX_STEP_PX*dy)

    if is_segment_clear(gripper_pos, new_gripper_pos):
        return new_gripper_pos
    
    return gripper_pos
