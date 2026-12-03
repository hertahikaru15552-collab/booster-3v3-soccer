"""Small, deterministic tactical models. No ROS or robot hardware dependency.

All coordinates use the official team frame (+x attacks). Scores are heuristics,
not probabilities. Speed assumptions need calibration in the official simulator.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from ..soccer_framework import PlayContext, Pose2D, SetPlay, SoccerConfig
from .geometry import TeamFieldFrame, clamp, normalize_angle


@dataclass(frozen=True)
class CompetitiveTuning:
    switch_margin_sec: float = 0.65
    minimum_role_sec: float = 1.2
    keeper_reach_m: float = 2.2
    keeper_advantage_sec: float = 0.4
    support_spacing_m: float = 1.6
    lane_radius_m: float = 0.65
    progress_timeout_sec: float = 6.0
    recovery_duration_sec: float = 0.9
    progress_m: float = 0.15
    max_shot_distance_m: float = 6.0
    enable_sweeper_keeper: bool = True
    enable_power_shot_commit: bool = True
    enable_formation_111: bool = True
    enable_restart_wall: bool = True
    enable_weakside_mark: bool = True
    enable_arc_support: bool = True
    enable_calibrated_cannon: bool = True
    enable_restart_cone_wall: bool = True
    enable_goal_kick_clear_lane: bool = True
    enable_early_arc_and_rebound: bool = True
    cannon_power: float = 4.5
    allow_direct_throw_in_shot: bool = False
    # A 13 m shot has not been demonstrated at the calibrated power.
    allow_direct_goal_kick_shot: bool = False


def distance(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def valid_pose(pose) -> bool:
    return pose is not None and all(math.isfinite(v) for v in
                                   (pose.x, pose.y, pose.theta))


def segment_distance(point, start, end) -> float:
    dx, dy = end.x - start.x, end.y - start.y
    denom = dx * dx + dy * dy
    t = clamp(((point.x - start.x) * dx + (point.y - start.y) * dy)
              / max(denom, 1e-9), 0.0, 1.0)
    return math.hypot(point.x - start.x - t * dx, point.y - start.y - t * dy)


def arrival_time(pose, target, config, obstacles=()) -> float:
    """Approximate turn + travel + corridor detour cost in seconds."""
    if not valid_pose(pose):
        return math.inf
    d = distance(pose, target)
    turn = abs(normalize_angle(math.atan2(target.y - pose.y, target.x - pose.x)
                               - pose.theta)) if d > 0.05 else 0.0
    speed = max(0.1, config.strategy.max_linear_speed)
    yaw = max(0.1, config.strategy.max_angular_speed)
    detours = sum(1 for p in obstacles if distance(pose, p) > 0.1
                  and distance(target, p) > 0.7
                  and segment_distance(p, pose, target) < 0.6)
    return d / speed + turn / yaw + min(detours, 3) * 0.5 / speed


@dataclass(frozen=True)
class ActionChoice:
    kind: str
    target: Pose2D
    score: float


class ActionPlanner:
    def __init__(self, config: SoccerConfig, tuning: CompetitiveTuning):
        self.config, self.tuning = config, tuning
        self.field = TeamFieldFrame(config)

    def lane(self, start, end, context, exclude=(), *, shot=False) -> float:
        poses = [r.pose for pid, r in context.teammates.items()
                 if pid not in exclude and valid_pose(r.pose)]
        poses += [r.pose for r in context.opponents.values() if valid_pose(r.pose)]
        if shot:
            # A marker behind the ball can challenge the kicker, but cannot
            # block the outgoing shot. Keep defenders at the goal mouth.
            dx, dy = end.x - start.x, end.y - start.y
            poses = [p for p in poses if (p.x - start.x) * dx + (p.y - start.y) * dy > 0]
        return min((clamp(segment_distance(p, start, end)
                          / self.tuning.lane_radius_m, 0.0, 1.0) for p in poses),
                   default=1.0)

    @staticmethod
    def goal_kick_lane_clear(ball, target, teammates):
        dx, dy = target.x - ball.x, target.y - ball.y
        length = math.hypot(dx, dy)
        if length < .01:
            return False
        dx, dy = dx / length, dy / length
        for mate in teammates:
            x, y = mate.x - ball.x, mate.y - ball.y
            if 0. < x * dx + y * dy < 2.5 and abs(x * dy - y * dx) <= .45:
                return False
        return True

    def goal_kick_outlet(self, pid, context, allowed):
        ball, game = context.known_ball, context.known_game
        teammates = [(i,r.pose) for i,r in context.teammates.items()
                     if i != pid and valid_pose(r.pose) and allowed(game,i)]
        opponents = [r.pose for r in context.opponents.values() if valid_pose(r.pose)]
        options = [(Pose2D(p.x,p.y), i) for i,p in teammates if p.x > ball.x+1.0 and abs(p.y)>=2.
                   and all(distance(p,q)>=1. for q in opponents)]
        # The furthest diagonal offers a last exit if a teammate blocks a straight kick.
        for dx,dy in ((6.8,2.8),(3.2,3.4),(1.5,3.8),(.65,3.8)):
            for side in (-1,1):
                options.append((self.field.clamp_inside_field(Pose2D(ball.x+dx, side*dy)),None))
        choices = []
        for target, receiver in options:
            if self.tuning.enable_goal_kick_clear_lane and not self.goal_kick_lane_clear(
                    ball,target,[p for _,p in teammates]):
                continue
            lane = self.lane(ball,target,context,(pid,receiver),shot=True)
            quality = lane + .02 * (target.x-ball.x) + (.20 if receiver is not None else 0.)
            choices.append(ActionChoice('goal_kick_long',target,quality))
        return max(choices,key=lambda a:a.score,default=ActionChoice('goal_kick_wait',Pose2D(ball.x,ball.y),0.))

    def restart_choice(self, pid, context, allowed):
        game, ball = context.known_game, context.known_ball
        if not game.is_restart_for_team(self.config.team_id):
            return None
        goal = self.field.opponent_goal_x()
        goal_kick = game.set_play == SetPlay.GOAL_KICK
        throw = game.set_play == SetPlay.THROW_IN and ball.x > .5 and distance(ball,Pose2D(goal,0)) <= 6.8
        corner = game.set_play == SetPlay.CORNER_KICK and ball.x > .5
        if not (goal_kick or throw or corner):
            return None
        dx = max(.001,goal-ball.x)
        half = self.config.goal_width / 2.
        opening = math.atan2(half-ball.y,dx)-math.atan2(-half-ball.y,dx)
        direct = (self.tuning.allow_direct_goal_kick_shot if goal_kick else
                  opening >= math.radians(10) and (corner or self.tuning.allow_direct_throw_in_shot))
        mates = [r.pose for i,r in context.teammates.items() if i!=pid and valid_pose(r.pose) and allowed(game,i)]
        keeper = max((r.pose for r in context.opponents.values() if valid_pose(r.pose)),
                     key=lambda p:p.x,default=None)
        shots = []
        if direct:
            for y in (-.8,0.,.8):
                target=Pose2D(goal,y)
                lane=self.lane(ball,target,context,(pid,),shot=True)
                if lane < (.72 if goal_kick else .55):
                    continue
                if goal_kick and self.tuning.enable_goal_kick_clear_lane and not self.goal_kick_lane_clear(ball,target,mates):
                    continue
                separation=abs(y-keeper.y) if keeper and keeper.x>goal-3 else 0.
                shots.append(ActionChoice('goal_kick_shot' if goal_kick else 'shot',target,lane+.20*min(separation,2.)))
        if shots:
            return max(shots,key=lambda a:a.score)
        if goal_kick:
            return self.goal_kick_outlet(pid,context,allowed)
        # Cross behind the approaching forward rather than across the end line.
        x=goal-self.config.penalty_area_length-.35
        targets=[Pose2D(x,y) for y in (0.,-.9,.9)]
        return max((ActionChoice('restart_cross',p,self.lane(ball,p,context,(pid,),shot=True))
                    for p in targets),key=lambda a:a.score)

    def choose(self, player_id: int, context: PlayContext, allowed,
               *, clearance=False, prev_choice: ActionChoice | None = None) -> ActionChoice:
        from .targeting.attack import should_make_restart_touch
        ball, game = context.known_ball, context.known_game
        robot = context.teammates[player_id].pose
        if self.tuning.enable_calibrated_cannon:
            special = self.restart_choice(player_id,context,allowed)
            if special is not None:
                return special
        candidates = []
        # Restart touches keep their official semantic: do not shoot directly.
        restart = should_make_restart_touch(self.config, game)
        goal_x = self.field.opponent_goal_x()
        # At an almost closed angle, leave the end line with the ball in play.
        # The measured opening is the angle between the two physical posts.
        half_width = self.config.goal_width / 2.
        if (self.tuning.enable_power_shot_commit and not clearance and not game.has_kicking_team()
                and game.set_play.value == 'NONE' and ball.x > goal_x - 1.1 and abs(ball.y) > half_width + .15):
            dx = max(.001,goal_x-ball.x)
            near = math.atan2(abs(ball.y)-half_width,dx)
            far = math.atan2(abs(ball.y)+half_width,dx)
            if far-near < math.radians(10.):
                target = self.field.clamp_inside_field(Pose2D(ball.x-1.3, ball.y-math.copysign(.9,ball.y)))
                return ActionChoice('cutback', target, 1.)
        if not clearance and not restart and goal_x - ball.x > 0.05:
            half = self.config.goal_width / 2 - 0.25
            upgraded = self.tuning.enable_power_shot_commit
            goal_y = (-half, -.5*half, 0., .5*half, half) if upgraded else (-half, 0., half)
            gk = min((r.pose for r in context.opponents.values() if valid_pose(r.pose)),
                     key=lambda p: abs(goal_x-p.x), default=None)
            for y in goal_y:
                target = Pose2D(goal_x, y)
                d = distance(ball, target)
                lane = self.lane(ball, target, context, (player_id,), shot=True)
                # Inside the box a contested finish can still beat a short
                # advance. Its lane score still penalizes aiming at a defender.
                close_finish = d <= self.config.penalty_area_length and abs(ball.y) <= self.config.goal_width
                threshold = .65
                shot_range = self.tuning.max_shot_distance_m
                if upgraded:
                    close_finish = d <= 3.2 and abs(ball.y) <= self.config.goal_width
                    threshold = .35 if ball.x > 2.8 and d <= 4.5 else .50
                    shot_range = 6.8
                if d <= shot_range and (lane >= threshold or close_finish):
                    score = 2.0 + lane - 0.10 * d - self.turn_cost(robot, ball, target)
                    if upgraded and gk is not None and gk.x > goal_x-3.:
                        score += .35 * min(1., abs(y-gk.y)/1.2)
                    candidates.append(ActionChoice("shot", target, score))
        if not clearance:
            for pid, teammate in sorted(context.teammates.items()):
                p = teammate.pose
                if pid == player_id or not allowed(game, pid) or not valid_pose(p):
                    continue
                gain, d = p.x - ball.x, distance(ball, p)
                lane = self.lane(ball, p, context, (player_id, pid))
                pressure = min((distance(p, o.pose) for o in context.opponents.values()
                                if valid_pose(o.pose)), default=5.0)
                if gain >= 0.5 and d >= 1.0 and lane >= 0.7 and pressure >= 0.8:
                    score = 0.8 + lane + min(gain / 4, 1) - 0.08 * d
                    score -= self.turn_cost(robot, ball, p)
                    candidates.append(ActionChoice("pass", Pose2D(p.x, p.y), score))
        # Short forward alternatives; inward choices win near touchlines.
        advance = 3.0 if clearance else 1.5
        live = not game.has_kicking_team() and game.set_play.value == 'NONE'
        stabilize = self.tuning.enable_power_shot_commit and live
        offsets = (-1.5, 0.0, 1.5)
        if stabilize and not clearance:
            offsets = (-1.5 if ball.y > 3.2 else -0.9, 0.0, 1.5 if ball.y < -3.2 else 0.9)
        for dy in offsets:
            target = self.field.clamp_inside_field(Pose2D(ball.x + advance, ball.y * 0.6 + dy))
            lane = self.lane(ball, target, context, (player_id,))
            score = lane + 0.15 * (target.x - ball.x) - 0.08 * abs(target.y)
            score -= self.turn_cost(robot, ball, target)
            candidates.append(ActionChoice("clear" if clearance else "advance", target, score))
        if not stabilize or prev_choice is None:
            return max(candidates, key=lambda c: c.score)
        previous = math.atan2(prev_choice.target.y - ball.y, prev_choice.target.x - ball.x)
        protect_shot = prev_choice.kind == 'advance' and any(
            c.kind == 'shot' and self.lane(ball, c.target, context, (player_id,), shot=True) >= .72
            for c in candidates)
        def score(c):
            angle = math.atan2(c.target.y - ball.y, c.target.x - ball.x)
            delta = abs(normalize_angle(angle - previous))
            if protect_shot and c.kind == 'advance':
                return c.score
            if c.kind == prev_choice.kind and delta < .45:
                return c.score + .28
            return c.score + (.16 if delta < .35 else 0.)
        return max(candidates, key=score)

    @staticmethod
    def turn_cost(robot, ball, target):
        return 0.15 * abs(normalize_angle(
            math.atan2(target.y - ball.y, target.x - ball.x) - robot.theta)) / math.pi


class ProgressWatch:
    """Bounded recovery after sustained lack of approach/ball progress."""
    def __init__(self, tuning):
        self.tuning = tuning
        self.reset()

    def reset(self):
        self.owner = None
        self.since = 0.0
        self.best = math.inf
        self.ball = None
        self.until = 0.0

    def update(self, owner, pose, ball, target, now, timeout_sec: float | None = None):
        d = distance(pose, target)
        if owner != self.owner:
            self.reset()
            self.owner, self.since, self.best, self.ball = owner, now, d, Pose2D(ball.x, ball.y)
        if now < self.until:
            return True
        if d < self.best - self.tuning.progress_m or distance(ball, self.ball) > 0.3:
            self.since, self.best, self.ball = now, d, Pose2D(ball.x, ball.y)
        if now - self.since >= (self.tuning.progress_timeout_sec if timeout_sec is None else timeout_sec):
            self.until = now + self.tuning.recovery_duration_sec
            self.since, self.best = self.until, d
            return True
        return False
