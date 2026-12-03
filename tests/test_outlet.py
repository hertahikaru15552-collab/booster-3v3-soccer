import math
import pytest
from test_competitive import context,setup,decide
from src.soccer_framework import Pose2D, RobotState, SetPlay
from src.play.short_outlet import ShortOutlet

def open_scene(team=1, y=1):
    kit,_=setup(team)
    p=ShortOutlet(kit)
    c=context(team,(-1.75,.75*y),((-2.05,.72*y,.18*y),(-.12,1.34*y,.12*y),(-6.5,0,0)))
    c.opponents={i:RobotState(i,Pose2D(*xyz),10) for i,xyz in enumerate(((1.8,-2.4*y,math.pi),(3.9,-1*y,math.pi),(6.6,0,math.pi)),1)}
    return p,c

@pytest.mark.parametrize('side',[1,-1])
def test_open_play_can_release_immediately_and_lock(side):
    p,c=open_scene(y=side)
    decide(p,c)
    assert p.pending and p.actions[p.owner].kind=='direct'
    pending=p.pending
    assert p.accepted(p.owner) and not p.accepted(p.owner)
    mate=c.teammates[pending.receiver]
    mate.pose=Pose2D(mate.pose.x,mate.pose.y+.22,mate.pose.theta)
    decide(p,c,10.1)
    assert p.committed.target==pending.target and p.targets[pending.receiver].x==pending.target.x

def test_new_lead_has_gain_for_the_runner_and_is_reachable():
    p,c=open_scene()
    decide(p,c)
    if p.pending.style=='lead':
        assert p.pending.target.x>=c.teammates[p.pending.receiver].pose.x+.38
    p.runner=2
    p.recent=None
    mate=Pose2D(-1.0,1.1,0.)
    aim=p.select_target(c.ball,.7,c.teammates[1].pose,mate,[Pose2D(3,-2,math.pi)])
    assert aim and aim[1]=='lead' and aim[0].x>=mate.x+.38
    assert math.hypot(aim[0].x-c.ball.x,aim[0].y-c.ball.y)<=3.5

def test_moving_ball_forecast_and_danger_cancel():
    p,c=open_scene()
    decide(p,c)
    c.ball.x-=.25;c.ball.last_seen_at=10.10
    p.observe(c,10.10,{})
    assert p.touch_point(c.ball,c.teammates[1].pose)[0].x<c.ball.x
    c.ball.x,c.ball.y=-5.1,1.0
    decide(p,c,10.20)
    assert p.committed is None and p.pending is None and p.actions[p.owner].kind=='box_clear'

def test_restart_and_close_attack_retain_d():
    p,c=open_scene()
    c.game_state.set_play=SetPlay.CORNER_KICK;c.game_state.kicking_team=1
    decide(p,c);assert not p.pending
    p,c=open_scene();c.ball.x=4.2;c.teammates[1].pose=Pose2D(3.95,.75,0)
    decide(p,c);assert not p.pending and p.actions[p.owner].kind!='direct'

def test_blocked_lane_rejected():
    p,c=open_scene()
    first=c.ball;src=c.teammates[1].pose;rec=c.teammates[2].pose
    opponents=[Pose2D(-1.45,.86,0),Pose2D(-.35,1.22,math.pi)]
    assert p.select_target(first,.5,src,rec,opponents) is None

