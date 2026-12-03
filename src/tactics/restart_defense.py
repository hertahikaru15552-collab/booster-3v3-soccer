"""Legal set-play positioning using only observations in the team's field frame."""
import math

from ..soccer_framework import Pose2D, SetPlay
from .competitive import distance, segment_distance, valid_pose
from .geometry import clamp, normalize_angle


MARKED_RESTARTS = (SetPlay.THROW_IN, SetPlay.CORNER_KICK, SetPlay.DIRECT_FREE_KICK,
                   SetPlay.INDIRECT_FREE_KICK)


def weakside_target(context, own, ball, teammates, *, live):
    """Find the goal-side shoulder of an observed runner in team coordinates."""
    opponents = [(i, r.pose) for i, r in context.opponents.items() if valid_pose(r.pose)]
    nearest = min(opponents, key=lambda item: (distance(item[1], ball), item[0]), default=None)
    if nearest is None:
        return None
    kicker = nearest[0] if distance(nearest[1], ball) < 1.35 else None
    depth, width = (4.2, 2.6) if live else (4.5, 2.8)
    goal = Pose2D(own + .30, 0.)
    threats = [(distance(p, goal), i, p) for i, p in opponents
               if i != kicker and p.x <= 0 and own - .2 < p.x < own + depth and abs(p.y) < width
               and (not live or distance(p, ball) > .90)]
    if not threats:
        return None
    length, _, runner = min(threats)
    if length < 1e-6:
        return None
    dx, dy = (goal.x - runner.x) / length, -runner.y / length
    # Try the nominated point first, then small shifts along the same marking line.
    for inset in (.70, .45, .95, .25, 1.15):
        step = min(inset, length)
        x = clamp(runner.x + step * dx, own + 1.10, own + 2.80)
        y = clamp(runner.y + step * dy, -1.65, 1.65)
        p = Pose2D(x, y, math.atan2(ball.y - y, ball.x - x))
        if ((x - runner.x) * dx + (y - runner.y) * dy > 0
                and all(distance(p, mate) >= (1.30 if live else 1.25) for mate in teammates)):
            return p
    return None


def cone_destination(pid, context, kit, mark_runner):
    game, ball = context.known_game, context.known_ball
    own = kit.field.own_goal_x()
    keeper = kit.config.goalkeeper_player_id()
    fields = {i:r.pose for i,r in context.teammates.items() if i!=keeper and
              valid_pose(r.pose) and kit.is_player_allowed(game,i)}
    sign = math.copysign(1., ball.y)
    def facing(x,y):
        p=kit.field.clamp_inside_field(Pose2D(x,y))
        return Pose2D(p.x,p.y,math.atan2(ball.y-p.y,ball.x-p.x))
    if game.set_play == SetPlay.GOAL_KICK and ball.x > 0:
        deep=min(fields,key=lambda i:(distance(fields[i],Pose2D(own,0)),i),default=None)
        if pid not in (deep,keeper):
            return facing(-.45,-sign*1.7)
        x = own+.65 if pid==keeper else own+4.8
        y = ball.y*(x-own)/max(.01,ball.x-own)
        return facing(x,clamp(y,-.85,.85) if pid==keeper else y)
    if game.set_play not in MARKED_RESTARTS or ball.x>=-1.5:
        return None
    goalie = facing(own+.55,clamp(.22*ball.y,-.8,.8))
    if pid==keeper:
        return goalie
    if pid not in fields:
        return None
    first = min(fields,key=lambda i:(distance(fields[i],ball),i))
    dx,dy=own-ball.x,sign*.35-ball.y
    theta=math.atan2(dy,dx)
    x=max(own+1.35,ball.x+2.18*math.cos(theta))
    if abs(x-ball.x)>2.18:
        return None
    near=facing(x,ball.y+math.copysign(math.sqrt(max(0.,2.18**2-(x-ball.x)**2)),dy))
    if pid==first:
        return near
    radius=kit.config.strategy.opponent_restart_avoid_distance_m+.35
    if mark_runner:
        others=[r.pose for i,r in context.teammates.items() if i!=pid and valid_pose(r.pose) and kit.is_player_allowed(game,i)]
        mark=weakside_target(context,own,ball,others,live=False)
        if safe_waypoint(fields[pid],mark,ball,kit.field,radius) is not None:
            return mark
    # The two rays converge. Move farther along the far-post ray if the nominal
    # 2.45 m point overlaps the first defender. Rotating off the line exposes the post.
    theta=math.atan2(-sign*.65-ball.y,own-ball.x)
    ux,uy=math.cos(theta),math.sin(theta)
    length=2.45
    for mate,gap in ((near,.85),(goalie,1.10)):
        dx,dy=mate.x-ball.x,mate.y-ball.y
        along=dx*ux+dy*uy
        disc=gap**2-(dx*uy-dy*ux)**2
        if disc>0 and abs(length-along)<math.sqrt(disc):
            length=along+math.sqrt(disc)+.001
    if length > distance(ball,Pose2D(own,-sign*.65)):
        return None
    p=facing(ball.x+length*ux,ball.y+length*uy)
    if distance(p,near)<.85 or distance(p,goalie)<1.10:
        return None
    return p


def wall_destination(pid, context, kit, weakside_enabled=False, cone_enabled=False):
    if cone_enabled and kit.is_opponent_restart(context.known_game):
        p=cone_destination(pid,context,kit,weakside_enabled)
        start=context.teammates[pid].pose
        radius=kit.config.strategy.opponent_restart_avoid_distance_m+.35
        if valid_pose(start) and safe_waypoint(start,p,context.known_ball,kit.field,radius) is not None:
            return p
    ball = context.known_ball
    keeper = kit.config.goalkeeper_player_id()
    own = kit.field.own_goal_x()
    if pid == keeper:
        x, y = own + .80, clamp(ball.y*.28, -.95, .95)
    else:
        fields = [(distance(r.pose,ball),i) for i,r in context.teammates.items()
                  if i != keeper and valid_pose(r.pose) and kit.is_player_allowed(context.known_game,i)]
        if not fields:
            return None
        if pid == min(fields)[1]:
            dx, dy = own+.3-ball.x, -ball.y
            length = max(.01, math.hypot(dx,dy))
            x,y = max(own+1.4,ball.x+2.35*dx/length), ball.y+2.35*dy/length
        elif ball.x < .5:
            game = context.known_game
            if (weakside_enabled and ball.x < own + 4.8 and game.set_play in MARKED_RESTARTS
                    and kit.is_opponent_restart(game)):
                others = [r.pose for i, r in context.teammates.items()
                          if i != pid and valid_pose(r.pose) and kit.is_player_allowed(game, i)]
                mark = weakside_target(context, own, ball, others, live=False)
                radius = kit.config.strategy.opponent_restart_avoid_distance_m + .35
                if safe_waypoint(context.teammates[pid].pose, mark, ball, kit.field, radius) is not None:
                    return mark
            x,y = own+2.3,clamp(ball.y*.18,-.75,.75)
        else:
            x,y = min(-.5,ball.x-2.8),clamp(ball.y*.25,-1.2,1.2)
    p=kit.field.clamp_inside_field(Pose2D(x,y))
    return Pose2D(p.x,p.y,math.atan2(ball.y-p.y,ball.x-p.x))


def safe_waypoint(start, dest, ball, field, radius):
    if dest is None or distance(ball,dest) < radius+.15 or distance(start,ball)<radius:
        return None
    if segment_distance(ball,start,dest)>=radius:
        return dest
    start_angle=math.atan2(start.y-ball.y,start.x-ball.x)
    dest_angle=math.atan2(dest.y-ball.y,dest.x-ball.x)
    sweep=normalize_angle(dest_angle-start_angle)
    # A chord at this turning radius remains outside the circle if both legs pass the distance check.
    candidates=[]
    for arc in (sweep, sweep-math.copysign(2*math.pi,sweep)):
        for fraction in (.5,.33,.67):
            angle=start_angle+arc*fraction
            x=ball.x+(radius+.35)*math.cos(angle)
            y=ball.y+(radius+.35)*math.sin(angle)
            via=Pose2D(x,y,math.atan2(ball.y-y,ball.x-x))
            if field.clamp_inside_field(via)!=via:
                continue
            if min(segment_distance(ball,start,via),segment_distance(ball,via,dest))>=radius:
                candidates.append(via)
    return min(candidates,key=lambda p:distance(start,p)+distance(p,dest),default=None)


def translation_is_safe(command, pose, ball, radius):
    # The walking controller may bend a planned straight leg around another robot.
    # Recheck its actual body velocity for the next control interval plus braking margin.
    move=command.intent
    vx,vy=getattr(move,'vx',0.),getattr(move,'vy',0.)
    if not vx and not vy:
        return True
    c,s=math.cos(pose.theta), math.sin(pose.theta)
    end=Pose2D(pose.x+.35*(c*vx-s*vy),pose.y+.35*(s*vx+c*vy))
    return segment_distance(ball,pose,end)>=radius
