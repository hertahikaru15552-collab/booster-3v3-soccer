"""Regression for a nearly collinear obstacle switching the detour direction."""
from src.soccer_framework import Pose2D, SoccerConfig
from src.tactics import native_motion
from src.tactics.navigation import Obstacle


def test_nearly_collinear_obstacle_preserves_the_reference_side():
    start = Pose2D(2.5925620670941463, 1.2111144894491046, 1.0118162183352077)
    target = Pose2D(3.2289482432775927, 2.228470196545994, start.theta)
    obstacle = Obstacle(2.884239064511559, 1.6774025218685122, .48)
    side, via = native_motion.detour(start, target, [obstacle], 0, SoccerConfig().strategy)
    assert side == -1
    assert abs(via[0] - 3.477696560318078) < 1e-12
    assert abs(via[1] - 1.3061772524281685) < 1e-12
