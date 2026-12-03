"""Competitive V0.1: one ball owner, bounded keeper, support and cover."""
from __future__ import annotations

import math
from typing import NamedTuple

from ..soccer_framework import GameState, Pose2D, RobotRuntimeStatus, SetPlay
from ..tactics.competitive import (
    ActionChoice, ActionPlanner, CompetitiveTuning, ProgressWatch, arrival_time, distance, segment_distance, valid_pose,
)
from ..tactics.geometry import clamp
from .playbook import Playbook, RoleAssignment
from .role import RoleStrategy
from .nodes import AttackSubtreeConfig, MoveToTarget, build_attack_subtree


class KickCommit(NamedTuple):
    pid: int
    kind: str
    theta: float
    origin: Pose2D
    started_at: float


class CompetitiveRole(RoleStrategy):
    def __init__(self, name, playbook):
        self.name, self.playbook = name, playbook

    def build_subtree(self, kit, player_id):
        p = self.playbook
        if self.name in {"chaser", "goalkeeper"}:
            return build_attack_subtree(kit, player_id, AttackSubtreeConfig(
                target_fn=lambda ctx: p.targets[player_id],
                kick_target_fn=lambda ctx: p.actions[player_id].target,
                kick_power_fn=lambda ctx: p.kick_power_for(player_id, ctx),
                wants_kick_fn=lambda ctx: p.owner == player_id and not p.recovering
                    and p.actions[player_id].kind != "goal_kick_wait",
                reason_fn=lambda: p.reasons.get(player_id, "competitive hold"),
                kick_reason_fn=lambda target: "competitive " + p.actions[player_id].kind,
                hold_vyaw=0.0,
            ))
        return MoveToTarget(
            kit, player_id, lambda ctx: p.targets[player_id],
            reason_fn=lambda: p.reasons.get(player_id, "competitive support"), hold_vyaw=0.0,
        )


class CompetitivePlaybook(Playbook):
    def __init__(self, kit, tuning=None):
        super().__init__(kit)
        self.tuning = tuning or CompetitiveTuning()
        self.planner = ActionPlanner(kit.config, self.tuning)
        self.progress = ProgressWatch(self.tuning)
        self.now = 0.0
        self.statuses = {}
        self.token = None
        self.last_ball = None
        self.last_remaining = None
        self.reset()
        for name in ("chaser", "supporter", "goalkeeper", "defender"):
            self.register_role(CompetitiveRole(name, self))

    def reset(self):
        self._last_choice = {}
        self._kick_commit = None
        self._lane_wait = None
        self.owner = None
        self.changed_at = -math.inf
        self.targets = {}
        self.actions = {}
        self.reasons = {}
        self.recovering = False
        self.progress.reset()

    def observe(self, context, now, statuses):
        game, ball = context.game_state, context.ball
        dt = now - self.now
        self.now, self.statuses = now, statuses
        valid = (game is not None and game.state == GameState.PLAYING and not game.stopped
                 and ball is not None and math.isfinite(ball.x) and math.isfinite(ball.y))
        if not valid:
            self.reset()
            self.token = self.last_ball = self.last_remaining = None
            return
        token = (game.first_half, game.game_phase, game.set_play, game.kicking_team,
                 tuple((t.team_number, t.score) for t in game.teams))
        jumped = self.last_ball is not None and distance(ball, self.last_ball) > 2.5
        restarted = self.last_remaining is not None and game.secs_remaining > self.last_remaining + 2
        if token != self.token or dt < 0 or dt > 0.5 or jumped or restarted:
            self.reset()
        self.token = token
        self.last_ball = Pose2D(ball.x, ball.y)
        self.last_remaining = game.secs_remaining

    def available(self, pid, context):
        robot = context.teammates.get(pid)
        status = self.statuses.get(pid)
        return (robot is not None and valid_pose(robot.pose)
                and self.kit.is_player_allowed(context.known_game, pid)
                and (not isinstance(status, RobotRuntimeStatus) or status.is_fall_down_normal))

    def assign_roles(self, context):
        # A subclass may have assigned a direct outlet or a receiver after our last tick.
        previous = self.actions.get(self.owner)
        if previous is None or previous.kind == 'direct' or getattr(self, 'phase', '') == 'meet':
            self._kick_commit = None
            self._last_choice.clear()
        self.targets, self.actions, self.reasons = {}, {}, {}
        ball, game = context.ball, context.game_state
        if (ball is None or game is None or game.state != GameState.PLAYING or game.stopped
                or not math.isfinite(ball.x) or not math.isfinite(ball.y)):
            self.reset()
            return RoleAssignment()
        available = [pid for pid in self.kit.config.player_ids if self.available(pid, context)]
        if not available:
            self.reset()
            return RoleAssignment()
        keeper = self.kit.config.goalkeeper_player_id()
        field_players = [pid for pid in available if pid != keeper]
        opponents = [r.pose for r in context.opponents.values() if valid_pose(r.pose)]
        costs = {}
        for pid in available:
            obstacles = opponents + [r.pose for other, r in context.teammates.items()
                                      if other != pid and valid_pose(r.pose)]
            costs[pid] = arrival_time(context.teammates[pid].pose, ball, self.kit.config, obstacles)
        candidates = list(field_players)
        # The keeper retains its identity, and only owns nearby dangerous balls.
        own_x = self.kit.field.own_goal_x()
        live = game.set_play.value == 'NONE' and not game.has_kicking_team()
        gate = self.tuning.enable_sweeper_keeper and live
        keeper_emergency = False
        if keeper in available:
            kp = context.teammates[keeper].pose
            reach = 2.60 if gate else self.tuning.keeper_reach_m
            if self.owner == keeper:
                reach += .35 if gate else .30
            dangerous = (own_x + (-0.15 if gate else 0.05) < ball.x < own_x + self.kit.config.penalty_area_length + (.25 if gate else 0.)
                         and abs(ball.y) < self.kit.config.goal_area_width / 2 + (.20 if gate else 0.))
            opponent_eta = min((arrival_time(p, ball, self.kit.config) for p in opponents), default=math.inf)
            field_eta = min((costs[pid] for pid in field_players), default=math.inf)
            margin = .15 if gate else self.tuning.keeper_advantage_sec
            better_than_field = costs[keeper] + margin < field_eta
            vx, vy = getattr(self, 'speed', (0.,0.))
            incoming = (gate and vx < -.55 and costs[keeper] < field_eta
                        and distance(kp, Pose2D(ball.x + .6*vx, ball.y + .6*vy)) < .95)
            d_kp = distance(kp, ball)
            emergency = incoming or d_kp < (.68 if gate else .65) or (gate and self.owner == keeper
                and ball.x < own_x + self.kit.config.goal_area_length + 1.10
                and d_kp < .95 and self.now + 1e-9 < self.changed_at + 2.6)
            keeper_emergency = gate and dangerous and d_kp <= reach and emergency
            if dangerous and d_kp <= reach and (
                    emergency or (better_than_field and costs[keeper] + (.10 if gate else .2) < opponent_eta)):
                candidates.append(keeper)
        chosen = min(candidates, key=lambda pid: (costs[pid], pid)) if candidates else None
        if keeper_emergency:
            chosen = keeper
        elif self.owner in candidates and chosen is not None and chosen != self.owner:
            if (self.now - self.changed_at < self.tuning.minimum_role_sec
                    or costs[chosen] + self.tuning.switch_margin_sec >= costs[self.owner]):
                chosen = self.owner
        chosen = self.choose_owner(chosen, costs, candidates, context)
        if chosen != self.owner:
            self._kick_commit = None
            self._last_choice.clear()
            self.owner, self.changed_at = chosen, self.now
            self.progress.reset()
        own_goal_kick = game.is_restart_for_team(self.kit.config.team_id) and game.set_play == SetPlay.GOAL_KICK
        clear_lane = own_goal_kick and self.tuning.enable_goal_kick_clear_lane
        if not clear_lane or chosen is None:
            self._lane_wait = None
        mapping = {}
        # Cover the keeper's space while it clears, or if it is unavailable.
        cover = None
        helpers = [pid for pid in field_players if pid != self.owner]
        if helpers and (self.owner == keeper or keeper not in available):
            cover = min(helpers, key=lambda pid: distance(context.teammates[pid].pose, Pose2D(own_x + 0.8, 0)))
        for pid in available:
            if pid == keeper:
                mapping[pid] = "goalkeeper"
                target = self.guard_target(ball)
                if clear_lane and self.owner != keeper:
                    goal = Pose2D(self.kit.field.opponent_goal_x(),0.)
                    if target.x > ball.x-.35 or segment_distance(target,ball,goal)<1.10:
                        x,y = own_x+.35, -math.copysign(1.15,ball.y if abs(ball.y)>.2 else 1.)
                        target = Pose2D(x,y,math.atan2(ball.y-y,ball.x-x))
                self.targets[pid] = target
                self.reasons[pid] = "competitive goalkeeper guard"
            elif pid == self.owner:
                mapping[pid] = "chaser"
            else:
                mapping[pid] = "defender" if pid == cover else "supporter"
                if clear_lane:
                    side = -ball.y if abs(ball.y)>.3 else (1 if pid%2 else -1)
                    if len(helpers)>1 and abs(ball.y)>.3 and pid!=min(helpers):
                        side = -side
                    x,y = clamp(own_x+4.2,-3.2,-1.5),math.copysign(2.6,side)
                    self.targets[pid] = Pose2D(x,y,math.atan2(ball.y-y,ball.x-x))
                else:
                    self.targets[pid] = self.support_target(pid, context, cover=(pid == cover))
                self.reasons[pid] = "competitive cover" if pid == cover else "competitive support"
        self.recovering = False
        if self.owner is not None:
            pid = self.owner
            choice = self.planner.choose(pid, context, lambda game, other: self.available(other, context),
                                         clearance=(pid == keeper or ball.x < own_x + 2.0) and not (own_goal_kick and self.tuning.enable_calibrated_cannon),
                                         prev_choice=self._last_choice.get(pid))
            if clear_lane:
                mates=[context.teammates[i].pose for i in available if i!=pid]
                if not self.planner.goal_kick_lane_clear(ball,choice.target,mates):
                    choice=self.planner.goal_kick_outlet(pid,context,lambda g,i:self.available(i,context))
            self.actions[pid] = choice
            if choice.kind == 'goal_kick_wait':
                if self._lane_wait is None or self._lane_wait[0]!=pid:
                    self._lane_wait=(pid,self.now)
                pose=context.teammates[pid].pose
                if self.now-self._lane_wait[1] <= .6:
                    self.targets[pid]=Pose2D(pose.x,pose.y,pose.theta)
                else:
                    side = -1 if ball.y>0 else 1
                    self.targets[pid]=self.kit.field.clamp_inside_field(
                        Pose2D(ball.x-.48,ball.y+.40*side,math.atan2(-.40*side,.48)))
                self.reasons[pid]='competitive goal kick lane blocked'
                self.kit.kicker.clear_player(pid)
                return RoleAssignment(mapping)
            self._lane_wait=None
            theta = math.atan2(choice.target.y - ball.y, choice.target.x - ball.x)
            approach = self.kit.motion.approach_target(ball, theta, 0.22 if pid == keeper else 0.4)
            if clear_lane or choice.kind in ('goal_kick_shot','goal_kick_long','restart_cross'):
                gap=.22 if pid==keeper else .4
                approach=Pose2D(ball.x-gap*math.cos(theta),ball.y-gap*math.sin(theta),theta)
            self.targets[pid] = self.kit.field.clamp_inside_field(approach)
            self.reasons[pid] = "competitive approach " + choice.kind
            # Recovery also suppresses kick-mode re-entry for a bounded interval.
            self.recovering = self.progress.update(
                pid, context.teammates[pid].pose, ball, approach, self.now,
                timeout_sec=2.8 if live and self.tuning.enable_power_shot_commit and ball.x < own_x + 3.5 else None)
            if self.recovering:
                side = 1 if pid % 2 else -1
                self.targets[pid] = self.kit.field.clamp_inside_field(Pose2D(
                    approach.x - 0.3, approach.y + side * 0.7, theta))
                self.reasons[pid] = "competitive recovery"
                self.kit.kicker.clear_player(pid)
        return RoleAssignment(mapping)

    def _apply_kick_commit(self, context):
        pid = self.owner
        choice = self.actions.get(pid)
        if (not self.tuning.enable_power_shot_commit or self.recovering or choice is None
                or choice.kind == 'direct' or context.known_game.has_kicking_team()
                or context.known_game.set_play.value != 'NONE'):
            self._kick_commit = None
            self._last_choice.clear()
            return
        ball = context.known_ball
        near_goal = ball.x < self.kit.field.own_goal_x() + 3.5
        d = distance(context.teammates[pid].pose, ball)
        theta = math.atan2(choice.target.y - ball.y, choice.target.x - ball.x)
        lock = self._kick_commit
        if lock is None:
            if d < .72 and self.kit.kicker.is_active(pid) and not (near_goal and math.cos(theta) < .05):
                self._kick_commit = KickCommit(pid, choice.kind, theta, Pose2D(ball.x, ball.y), self.now)
        elif (lock.pid != pid or self.now - lock.started_at > 1.0
              or distance(ball, lock.origin) > .35 or d > .95
              or (choice.kind in ('cutback','shot') and lock.kind != choice.kind)
              or (near_goal and math.cos(lock.theta) < .05)):
            self._kick_commit = None
        else:
            # Keep the ray when it meets a touchline, retaining a goal target for shots.
            dx, dy = math.cos(lock.theta), math.sin(lock.theta)
            aim = Pose2D(ball.x + 2.5 * dx, ball.y + 2.5 * dy)
            edge = self.kit.field.clamp_inside_field(aim, margin=0.0)
            lengths = [2.5]
            if abs(dx) > 1e-6:
                lengths.append((edge.x - ball.x) / dx)
            if abs(dy) > 1e-6:
                lengths.append((edge.y - ball.y) / dy)
            length = min(lengths)
            if length > .05:
                aim = Pose2D(ball.x + length * dx, ball.y + length * dy)
                self.actions[pid] = ActionChoice(lock.kind, aim, choice.score)
                gap = .24 if lock.kind == 'box_clear' else .22 if pid == self.kit.config.goalkeeper_player_id() else .4
                approach = self.kit.motion.approach_target(ball, lock.theta, gap)
                self.targets[pid] = self.kit.field.clamp_inside_field(approach)
                self.reasons[pid] = 'competitive approach ' + lock.kind
            else:
                self._kick_commit = None
        self._last_choice[pid] = self.actions[pid]

    def choose_owner(self, chosen, costs, candidates, context):
        return chosen

    def kick_power_for(self, pid, context):
        config = self.kit.config
        if not self.tuning.enable_power_shot_commit:
            return config.strategy.soccer_kick_power
        from ..tactics.targeting.attack import should_make_restart_touch
        game, ball = context.known_game, context.known_ball
        choice = self.actions.get(pid)
        if self.tuning.enable_calibrated_cannon and choice:
            power = self.tuning.cannon_power
            kind = choice.kind
            if game.is_restart_for_team(config.team_id):
                if game.set_play == SetPlay.GOAL_KICK:
                    if kind == 'goal_kick_shot':
                        return power
                    if kind == 'goal_kick_long':
                        return .75*power
                if game.set_play in (SetPlay.THROW_IN,SetPlay.CORNER_KICK):
                    if kind == 'restart_cross':
                        return min(power,max(2.6,.55*power))
                    attacking = ball.x>.5 and (game.set_play==SetPlay.CORNER_KICK or
                        (self.tuning.allow_direct_throw_in_shot and distance(ball,Pose2D(self.kit.field.opponent_goal_x(),0.))<=6.8))
                    if attacking and kind == 'shot':
                        return .85*power
            elif not game.has_kicking_team() and game.set_play==SetPlay.NONE:
                if kind == 'shot':
                    far=distance(ball,Pose2D(self.kit.field.opponent_goal_x(),0.))>2.8
                    return min(power,max(4.5,.85*power) if far else max(3.5,.60*power))
                if kind in ('clear','box_clear'):
                    return min(power,max(3.5,.65*power))
        if should_make_restart_touch(config, game):
            return 1.5
        if game.is_restart_for_team(config.team_id) and game.set_play in (SetPlay.CORNER_KICK, SetPlay.GOAL_KICK):
            return 2.6
        choice = self.actions.get(pid)
        if not choice:
            return config.strategy.soccer_kick_power
        if choice.kind == 'shot':
            return 3.5 if distance(ball, Pose2D(self.kit.field.opponent_goal_x(), 0.)) > 3. else 2.6
        if choice.kind in ('box_clear', 'clear'):
            return 3.0 if pid == config.goalkeeper_player_id() else 2.7
        if choice.kind == 'cutback':
            return 1.65
        if choice.kind == 'advance':
            pressed = any(valid_pose(r.pose) and distance(ball, r.pose) < 1.4 for r in context.opponents.values())
            if ball.x < -.5 and pressed and self.planner.lane(ball, choice.target, context, (pid,), shot=True) >= .72:
                return 2.2
            return 1.65
        return 1.5

    def guard_target(self, ball):
        own_x = self.kit.field.own_goal_x()
        # Shade the shooting angle while staying goal-side of a close ball.
        # A bounded arc also keeps the keeper near the post for wide crosses.
        dx = max(0.0, ball.x - own_x)
        sweeper = self.tuning.enable_sweeper_keeper
        if sweeper and ball.x > .5:
            x, y = own_x + 1.65, clamp(ball.y*.18,-.65,.65)
            return Pose2D(x,y,math.atan2(ball.y-y,ball.x-x))
        radius = self.kit.config.goal_area_length + (.85 if sweeper else .50)
        fraction = min(0.65, radius / max(0.01, math.hypot(dx, ball.y)))
        x = own_x + max(0.20, dx * fraction)
        post_limit = self.kit.config.goal_width / 2 - (.10 if sweeper else .20)
        y = clamp(ball.y * fraction, -post_limit, post_limit)
        return Pose2D(x, y, math.atan2(ball.y - y, ball.x - x))

    def anchor_target(self, pid, context):
        from ..tactics.competitive import segment_distance
        ball = context.known_ball
        own = self.kit.field.own_goal_x()
        arc = False
        if ball.x >= 0:
            x = clamp(ball.x - 3., -2.8, 1.)
            game = context.known_game
            if self.tuning.enable_arc_support and game.set_play == SetPlay.NONE and not game.has_kicking_team():
                early = self.tuning.enable_early_arc_and_rebound
                arc = ball.x > (1.2 if early else 3.2) and not any(valid_pose(r.pose) and r.pose.x < .8
                                               for r in context.opponents.values())
                if arc:
                    x = clamp(ball.x - 2.2, .8, 3.8) if early else clamp(ball.x - 2.4, 1.2, 3.6)
            elif ball.x > 4.6 and not any(valid_pose(r.pose) and r.pose.x < ball.x - 2.5
                                        for r in context.opponents.values()):
                x = clamp(ball.x - 2.4, .5, 2.4)
            y = clamp(ball.y*.42,-1.65,1.65)
            if arc and ((early and ball.x>2.2 and abs(ball.y)>1.8) or (not early and abs(ball.y)>2.)):
                y = clamp(ball.y * .25, -1.4, 1.4)
        else:
            x = max(own+1.5, ball.x-1.9)
            y = clamp(ball.y * clamp((x-own)/max(.2,ball.x-own),0.,1.)*.85,-2.2,2.2)
        goal = Pose2D(self.kit.field.opponent_goal_x(),0.)
        teammates = [r.pose for i,r in context.teammates.items() if i!=pid and self.available(i,context)]
        ys = [y,clamp(y-1.1,-2.8,2.8),clamp(y+1.1,-2.8,2.8)]
        spacing = 1.5 if arc else 1.4
        if ball.x < 0 or arc:
            # Include the nearest legal spacing boundary when all three primary anchors are crowded.
            for mate in teammates:
                dx=abs(x-mate.x)
                if dx<spacing:
                    dy=math.sqrt(spacing**2-dx**2)+.01
                    ys.extend((clamp(mate.y-dy,-2.8,2.8),clamp(mate.y+dy,-2.8,2.8)))
        candidates=[self.kit.field.clamp_inside_field(Pose2D(x,cy)) for cy in ys]
        def cost(p):
            clearance=min((distance(p,q) for q in teammates),default=math.inf)
            return ((ball.x<0 or arc) and clearance<spacing,
                    abs(p.y-y) + 4*max(0.,1.6-distance(p,ball))
                    + 4*max(0.,1.5-clearance) + 3*max(0.,.85-segment_distance(p,ball,goal)))
        p=min(candidates,key=cost)
        return Pose2D(p.x,p.y,math.atan2(ball.y-p.y,ball.x-p.x))

    def support_target(self, pid, context, *, cover=False):
        ball = context.known_ball
        own_x = self.kit.field.own_goal_x()
        if self.tuning.enable_formation_111 and not cover:
            return self.anchor_target(pid, context)
        if cover:
            x, y = own_x + 0.9, clamp(ball.y * 0.2, -0.8, 0.8)
        elif ball.x < 0:
            x = max(own_x + 1.0, ball.x - 1.8)
            ratio = (x - own_x) / max(0.2, ball.x - own_x)
            y = ball.y * clamp(ratio, 0, 1)
        else:
            pose = context.teammates[pid].pose
            side = 1 if pose.y > 0.2 else -1 if pose.y < -0.2 else (1 if pid % 2 else -1)
            # Keep one outlet behind the ball through midfield. The supporter
            # overlaps gradually as the ball reaches the attacking penalty area.
            box_front = self.kit.field.opponent_goal_x() - self.kit.config.penalty_area_length
            overlap = clamp((ball.x - 0.5 * box_front) / max(0.1, 0.5 * box_front), 0, 1)
            x = ball.x - 1.8 + 2.6 * overlap
            y = ball.y + side * self.tuning.support_spacing_m
        # Candidate placement accounts for shot corridor, spacing and touchlines.
        preferred = self.kit.field.clamp_inside_field(Pose2D(x, y))
        candidates = [preferred] + [self.kit.field.clamp_inside_field(Pose2D(x, y + offset))
                                   for offset in (-1.6, 1.6)]
        from ..tactics.competitive import segment_distance
        def cost(p):
            c = distance(p, preferred)
            c += 4 * max(0, 1.3 - distance(p, ball))
            for other, r in context.teammates.items():
                if other != pid and valid_pose(r.pose):
                    c += 3 * max(0, 1.2 - distance(p, r.pose))
            if self.owner is not None:
                c += 3 * max(0, 0.7 - segment_distance(
                    p, ball, Pose2D(self.kit.field.opponent_goal_x(), 0)))
            return c
        p = min(candidates, key=cost)
        return Pose2D(p.x, p.y, math.atan2(ball.y - p.y, ball.x - p.x))
