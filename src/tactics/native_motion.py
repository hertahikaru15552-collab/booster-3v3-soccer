"""Type conversions between the SDK's per-tick data and the C++ motion kernel."""
import ctypes as ct
import math
from ._control_lib import bind

D = ct.c_double
I = ct.c_int
P = ct.POINTER(D)
_walk = bind("walk_velocity", I, P, P, D, D, D, D, P)
_detour = bind("detour", I, P, P, P, I, D, D, D, I, P)
_avoid = bind("avoid_yaw", I, P, I, D, D, P, I, D, D, D, D, P)
heading = bind("heading_error", D, D)
_transform = bind("transform_xy", None, D, D, P, I, P)
_range = bind("kick_range", I, I, P, D, D, D, D, D)


def pose_vector(pose):
    return (D*3)(pose.x, pose.y, pose.theta)


def transform(x, y, pose, to_field):
    result = (D*2)()
    _transform(x, y, pose_vector(pose), to_field, result)
    return tuple(result)


def walk(pose, target, arrive, hold, config):
    result = (D*2)()
    mode = _walk(pose_vector(pose), pose_vector(target), arrive, hold,
                 config.max_linear_speed, config.max_angular_speed, result)
    return mode, *result


def detour(pose, target, obstacles, side, config):
    triples = [v for o in obstacles for v in (o.x, o.y, o.radius)]
    via = (D*3)()
    new_side = _detour(pose_vector(pose), pose_vector(target), (D*len(triples))(*triples),
                       len(triples)//3, config.obstacle_start_ignore_distance,
                       config.obstacle_target_ignore_distance, config.obstacle_safety_margin, side, via)
    return new_side, tuple(via)


def avoid(pose, player, intent, neighbors, config):
    pairs = [v for p in neighbors for v in (p.x, p.y)]
    result = D()
    changed = _avoid(pose_vector(pose), player, intent.vx, intent.vyaw, (D*len(pairs))(*pairs),
                     len(pairs)//2, config.yaw_avoid_min_distance_m, config.yaw_avoid_horizon_sec,
                     config.yaw_avoid_bias_max, config.max_angular_speed, ct.byref(result))
    return result.value if changed else None


def in_range(state, distance, now, enter, exit_distance, exit_delay):
    since = D(math.nan if state.far_since is None else state.far_since)
    active = _range(state.active, ct.byref(since), distance, now, enter, exit_distance, exit_delay)
    state.far_since = None if math.isnan(since.value) else since.value
    state.active = bool(active)
    return state.active
