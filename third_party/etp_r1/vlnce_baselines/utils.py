import math


def get_camera_orientations12():
    base_angle_deg = 30
    base_angle_rad = math.pi / 6
    orient_dict = {}
    for k in range(1, 12):
        orient_dict[str(base_angle_deg * k)] = [0.0, base_angle_rad * k, 0.0]
    return orient_dict
