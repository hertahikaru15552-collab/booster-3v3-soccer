"""Motion controller that combines avoidance, walking control, and kick commands.

The controller translates "where to go" into a :class:`RobotCommand` while
keeping path detours, yaw-avoidance bias, and unicycle walking control together.
It is a reactive controller with no global path planning: each tick computes
detour points from current obstacles and outputs velocity directly.

The biped base is most stable with ``vx + vyaw`` commands. Lateral ``vy`` is
left at zero in combined movement commands, so avoidance is split into path
detours that change the target and yaw avoidance that changes angular velocity.

PLAY and READY share walking parameters. The remaining phase difference is the
``avoid_opponents`` flag: off for PLAY, on for READY and recovery paths.
"""

from __future__ import annotations

from . import native_motion

from ..soccer_framework import (
    BallState,
    KickIntent,
    MoveIntent,
    Pose2D,
    RobotCommand,
    SoccerConfig,
    PlayContext,
)
from .geometry import field_to_relative, normalize_angle
from .kick_hysteresis import KickHysteresis
from .navigation import ObstacleCollector
from .geometry import TeamFieldFrame


_ARRIVE_DISTANCE = 0.15


class MotionController:
    """Reactive motion controller that integrates avoidance, walking control, and kicking.

    A full :meth:`move_to_target` call follows this flow:

    1. **Path detour**: find the first blocking obstacle on the original path and
    create a side via point as the new target; side choice is remembered across ticks.
    2. **Walking control**: compute unicycle velocity, ``vx + vyaw``, toward the possibly adjusted target.
    3. **Yaw avoidance**: add vyaw bias when nearby teammates or opponents require extra turning.

    The three layers change different quantities, target / velocity / angular
    velocity, and never touch ``vy``, satisfying biped constraints.
    """

    def __init__(
        self,
        config: SoccerConfig,
        field: TeamFieldFrame,
        kicker: KickHysteresis,
        obstacles: ObstacleCollector,
    ):
        self._config = config
        self._field = field
        self._kicker = kicker
        self._obstacles = obstacles
        self._avoid_side_by_player: dict[int, float] = {}

    # Public interface

    def move_to_target(
        self,
        player_id: int,
        context: PlayContext,
        target: Pose2D,
        reason: str,
        arrive_distance: float | None = None,
        hold_vyaw: float = 0.0,
        avoid_opponents: bool = False,
    ) -> RobotCommand:
        """Generate a movement command with avoidance applied.

        ``arrive_distance`` overrides the arrival threshold; ``hold_vyaw`` keeps a
        nonzero turn rate after arrival; ``avoid_opponents`` includes opponents in
        yaw avoidance. PLAY passes False so chasers are not pushed away from opponents,
        while READY/recovery/opponent restarts pass True.
        """
        robot = context.teammates.get(player_id)
        if robot is None or robot.pose is None:
            return RobotCommand.stop(f"{reason}: waiting for pose")

        # Path detour: compute via point
        adjusted_target = self._avoidance_target(player_id, robot.pose, target, context)
        adjusted_reason = (
            f"{reason} via obstacle" if adjusted_target != target else reason
        )

        # Walking control: compute vx + vyaw
        arrive_dist = _ARRIVE_DISTANCE if arrive_distance is None else arrive_distance
        command = self._compute_velocity(
            robot.pose,
            adjusted_target,
            adjusted_reason,
            arrive_dist,
            hold_vyaw,
        )

        # Yaw avoidance: add vyaw bias
        return self._apply_yaw_avoidance(
            player_id,
            context,
            command,
            avoid_opponents,
        )

    def kick_command(
        self,
        player_id: int,
        context: PlayContext,
        kick_theta: float,
        reason: str,
        power: float | None = None,
    ) -> RobotCommand:
        """Generate a kick command and mark the player as kicking to trigger kick hysteresis."""
        ball = context.known_ball
        robot = context.teammates.get(player_id)
        if robot is None or robot.pose is None:
            return RobotCommand.stop(f"{reason}: waiting for pose")
        self._kicker.mark_kicking(player_id)
        rel_ball = field_to_relative(ball.x, ball.y, robot.pose)
        return RobotCommand(
            intent=KickIntent(
                direction=normalize_angle(kick_theta - robot.pose.theta),
                power=self._config.strategy.soccer_kick_power if power is None else power,
                ball_x=rel_ball.x,
                ball_y=rel_ball.y,
            ),
            reason=reason,
        )

    def approach_target(
        self,
        ball: BallState,
        kick_theta: float,
        approach_offset: float = 0.4,
    ) -> Pose2D:
        """Approach target behind the ball: step back by ``approach_offset`` opposite the kick direction, then clamp inside the field."""
        return self._field.clamp_inside_field(
            Pose2D(
                x=ball.x - approach_offset,
                y=ball.y,
                theta=kick_theta,
            )
        )

    def _avoidance_target(self, player_id, start, target, context):
        obstacles = self._obstacles.collect_all(player_id, context)
        side, via = native_motion.detour(start, target, obstacles,
                                        self._avoid_side_by_player.get(player_id, 0),
                                        self._config.strategy)
        if side:
            self._avoid_side_by_player[player_id] = side
            return self._field.clamp_inside_field(Pose2D(*via))
        self._avoid_side_by_player.pop(player_id, None)
        return target

    def _compute_velocity(self, pose, target, reason, arrive_distance, hold_vyaw):
        mode, vx, yaw = native_motion.walk(pose, target, arrive_distance, hold_vyaw, self._config.strategy)
        if mode == 1:
            return RobotCommand.stop(f"{reason}: arrived")
        suffix = ("", ": arrived", ": active hold", " align", " turn")[mode]
        return RobotCommand(intent=MoveIntent(vx=vx, vyaw=yaw), reason=reason+suffix)

    def _apply_yaw_avoidance(self, player_id, context, command, include_opponents):
        intent = command.intent
        robot = context.teammates.get(player_id)
        if not isinstance(intent, MoveIntent) or abs(intent.vx) < 1e-6 or robot is None or robot.pose is None:
            return command
        neighbors = [r.pose for i, r in context.teammates.items() if i != player_id and r.pose is not None]
        if include_opponents:
            neighbors.extend(r.pose for r in context.opponents.values() if r.pose is not None)
        yaw = native_motion.avoid(robot.pose, player_id, intent, neighbors, self._config.strategy)
        if yaw is None:
            return command
        return RobotCommand(intent=MoveIntent(vx=intent.vx, vy=intent.vy, vyaw=yaw),
                            reason=f"{command.reason} yaw avoid")
