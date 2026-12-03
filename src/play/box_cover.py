"""Defend a second ball with a short, reachable inside run in team coordinates."""
import math

from ..soccer_framework import Pose2D
from ..tactics.competitive import ActionChoice, arrival_time, distance, segment_distance
from ..tactics.geometry import clamp
from ..tactics.restart_defense import weakside_target
from .competitive import CompetitivePlaybook


class BoxCoverPlaybook(CompetitivePlaybook):
    def reset(self):
        super().reset()
        self.screen = None
        self.phase = 'normal'

    def open_play(self, context):
        game = context.known_game
        return game.set_play.value == 'NONE' and not game.has_kicking_team()

    def in_danger(self, ball, context):
        if not self.open_play(context):
            return False
        own_x = self.kit.field.own_goal_x()
        return (own_x - (.15 if self.tuning.enable_sweeper_keeper else 0.) < ball.x < own_x + self.kit.config.penalty_area_length + .45
                and abs(ball.y) < self.kit.config.penalty_area_width / 2 + .35)

    def choose_owner(self, chosen, costs, candidates, context):
        ball = context.ball
        old = self.owner
        keeper = self.kit.config.goalkeeper_player_id()
        if (not self.in_danger(ball, context) or old not in candidates
                or keeper in (old, chosen)):
            return chosen
        other = next((i for i in candidates if i != old and i != keeper), None)
        if other is None:
            return chosen
        press, cover = (context.teammates[i].pose for i in (old, other))
        # Retain an engaged marker; hand over when the ball has gone goal-side
        # and the cover can reach it first, including time to turn.
        beaten = ball.x < press.x - .22 and distance(press, ball) > .58
        if beaten and costs[other] + .20 < costs[old]:
            return other
        if distance(press, ball) < .95:
            return old
        return chosen

    def support_target(self, pid, context, *, cover=False):
        ball = context.known_ball
        if not self.in_danger(ball, context):
            return super().support_target(pid, context, cover=cover)
        keeper = self.kit.config.goalkeeper_player_id()
        goalie = context.teammates.get(keeper)
        outing = (self.owner == keeper or goalie is None or goalie.pose is None
                  or (distance(goalie.pose, ball) < .85 and goalie.pose.x > self.kit.field.own_goal_x()+.6))
        own = self.kit.field.own_goal_x()
        pose = context.teammates[pid].pose
        if (self.tuning.enable_weakside_mark and not cover and pid != keeper
                and self.available(keeper, context) and self.available(self.owner, context)
                and own - .5 <= goalie.pose.x <= own + 2.
                and abs(goalie.pose.y) <= self.kit.config.goal_width / 2 + .35
                and (self.owner == keeper or distance(context.teammates[self.owner].pose, ball) < 1.35)):
            others = [r.pose for i, r in context.teammates.items() if i != pid and self.available(i, context)]
            mark = weakside_target(context, own, ball, others, live=True)
            if mark is not None:
                self.phase, self.screen = 'weakside_mark', pid
                return mark
        if (self.tuning.enable_early_arc_and_rebound and not outing and not cover
                and pid != keeper and self.available(keeper,context) and self.available(self.owner,context)
                and own-.5 <= goalie.pose.x <= own+2. and abs(goalie.pose.y) <= self.kit.config.goal_width/2+.35
                and distance(context.teammates[self.owner].pose,ball)<1.35):
            mates=[r.pose for i,r in context.teammates.items() if i!=pid and self.available(i,context)]
            if weakside_target(context,own,ball,mates,live=True) is None:
                x=clamp(max(own+2.2,ball.x+1.15),own+2.2,own+3.4)
                y=clamp(ball.y*.35,-1.5,1.5)
                options=[y]
                for mate in mates:
                    if abs(x-mate.x)<1.4:
                        offset=math.sqrt(1.4**2-(x-mate.x)**2)+.015
                        options.extend((mate.y-offset,mate.y+offset))
                feasible=[cy for cy in options if abs(cy)<=2.8 and
                          all(distance(Pose2D(x,cy),mate)>=1.4 for mate in mates)]
                if feasible:
                    cy=min(feasible,key=lambda v:abs(v-y))
                    self.phase,self.screen='arc_rebound',pid
                    return Pose2D(x,cy,math.atan2(ball.y-cy,ball.x-x))
        if self.tuning.enable_formation_111 and self.owner == keeper and not cover:
            x = clamp(max(own + 1.85, ball.x + .75), own + 1.85, own + 3.40)
            ys = (clamp(ball.y * .55, -1.5, 1.5), clamp(ball.y * .15, -.9, .9),
                  clamp(ball.y - (1.0 if ball.y >= 0 else -1.0), -1.8, 1.8))
            others = [r.pose for i, r in context.teammates.items() if i != pid and self.available(i, context)]
            def rebound_cost(p):
                spacing = sum(2.5 * max(0., 1.4 - distance(p, other)) for other in others)
                return .55 * arrival_time(pose, p, self.kit.config) + spacing + .7 * abs(distance(p, ball) - 1.35)
            target = min((self.kit.field.clamp_inside_field(Pose2D(x, y)) for y in ys), key=rebound_cost)
            self.phase = 'goal_cover'
            return Pose2D(x, target.y, math.atan2(ball.y - target.y, ball.x - x))
        goal = Pose2D(own+.20,0)
        if outing and (cover or self.owner != keeper):
            anchors = [Pose2D(own+(.40 if self.tuning.enable_formation_111 else .30),clamp(ball.y*f,-.7,.7)) for f in (.12,.32)]
        else:
            # Each anchor is behind the contest; allow earlier protection on
            # the same ray when a deeper anchor would require a long turn.
            anchors = [Pose2D(ball.x+(goal.x-ball.x)*f,ball.y*(1-f)) for f in (.37,.56,.72)]
        def cost(p):
            return (.58*arrival_time(pose,p,self.kit.config)
                    +1.15*abs(distance(p,ball)-1.05)+.6*segment_distance(p,ball,goal))
        target = min(anchors,key=cost)
        self.phase = 'goal_cover' if outing else 'inside_cover'
        self.screen = pid
        return Pose2D(target.x,target.y,math.atan2(ball.y-target.y,ball.x-target.x))

    def assign_roles(self, context):
        self.phase, self.screen = 'normal', None
        roles = super().assign_roles(context)
        if self.owner is None or not self.in_danger(context.ball,context) or self.recovering:
            self._apply_kick_commit(context)
            return roles
        ball = context.ball
        # Prefer an outward diagonal with positive gain. Near the center both
        # wings compete on actual obstruction and turn time.
        sign = 1 if ball.y >= 0 else -1
        sides = (sign,) if abs(ball.y) > (.25 if self.tuning.enable_power_shot_commit else .55) else (sign,-sign)
        pose = context.teammates[self.owner].pose
        candidates = [self.kit.field.clamp_inside_field(Pose2D(ball.x+dx,s*(max(abs(ball.y),1.0)+dy)))
                      for s in sides for dx,dy in ((3.2,1.35),(2,2.2),(3.8,.7))]
        previous = self._last_choice.get(self.owner)
        prev_theta = None
        if self.tuning.enable_power_shot_commit and previous is not None and previous.kind == 'box_clear':
            prev_theta = math.atan2(previous.target.y - ball.y, previous.target.x - ball.x)
        def quality(p):
            angle = math.atan2(p.y - ball.y, p.x - ball.x)
            stable = (prev_theta is not None and math.cos(prev_theta) > .15
                      and math.sin(prev_theta) * math.sin(angle) > 0
                      and abs(math.remainder(angle - prev_theta, 2 * math.pi)) < .45)
            return ((.30 if stable else 0.) + 1.8*self.planner.lane(ball,p,context,(self.owner,))
                    -.25*abs(math.remainder(math.atan2(p.y-ball.y,p.x-ball.x)-pose.theta,2*math.pi))
                    +.08*(p.x-ball.x))
        dest = max(candidates,key=quality)
        self.actions[self.owner] = ActionChoice('box_clear',dest,quality(dest))
        yaw=math.atan2(dest.y-ball.y,dest.x-ball.x)
        self.targets[self.owner]=self.kit.field.clamp_inside_field(self.kit.motion.approach_target(ball,yaw,.24))
        self.reasons[self.owner]='competitive approach box_clear'
        self._apply_kick_commit(context)
        return roles

