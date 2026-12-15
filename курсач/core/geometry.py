import math
import numpy as np


def calculate_joint_angle(point_a, point_b, point_c):
    a = np.array(point_a)
    b = np.array(point_b)
    c = np.array(point_c)

    # считаем угол через арктангенс
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = float(np.abs(radians * 180.0 / np.pi))

    if angle > 180.0:
        angle = 360.0 - angle

    return round(angle, 1)


def calculate_vertical_tilt(top_point, bottom_point):
    dx = abs(bottom_point[0] - top_point[0])
    dy = abs(bottom_point[1] - top_point[1])
    angle = math.degrees(math.atan2(dx, max(dy, 1e-6)))
    return round(angle, 1)


def calculate_midpoint(point_1, point_2):
    return (
        (point_1[0] + point_2[0]) // 2,
        (point_1[1] + point_2[1]) // 2,
    )