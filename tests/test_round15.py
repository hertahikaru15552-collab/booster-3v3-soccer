"""Round 15 integration through the same playbook and BT as the signed package."""
import math

import py_trees
import pytest

from src.behavior_tree import TeamStrategyTree
from src.play.short_outlet import ShortOutlet
from src.soccer_framework import KickIntent, Pose2D, SetPlay
from src.tactics.competitive import ActionChoice, CompetitiveTuning, distance, segment_distance
from src.tactics.restart_defense import safe_waypoint, translation_is_safe, wall_destination
from test_competitive import Provider, context, decide, setup
from test_macro import opponent
from test_weakarc import live, restart


def book_for(kit, **options):
    defaults = dict(enable_calibrated_cannon=True, cannon_power=6.5,
                    allow_direct_goal_kick_shot=True, allow_direct_throw_in_shot=True)
    defaults.update(options)
    return ShortOutlet(kit, CompetitiveTuning(**defaults))


def setplay(kind, ball, poses=None):
    c = context(ball=ball, **({'poses': poses} if poses else {}))
    c.known_game.kicking_team = 1
    c.known_game.set_play = kind
    return c


def choose(book, c):
    return book.planner.choose(1, c, lambda game, i: book.available(i, c))


def power(book, c, act):
    book.actions[1] = act
    return book.kick_power_for(1, c)


def test_clear_goal_kick_prefers_keeper_far_side():
    kit, _ = setup()
    b = book_for(kit)
    c = setplay(SetPlay.GOAL_KICK, (-5.8, 0), ((-6.1, 0, 0), (-3, 2.6, 0), (-6.5, -1, 0)))
    opponent(c, 6.7, .75)
    act = choose(b, c)
    assert act.kind == 'goal_kick_shot' and act.target.y == -.80
    assert power(b, c, act) == 6.5


def test_blocked_and_unconfirmed_goal_kicks_go_wide():
    kit, _ = setup()
    c = setplay(SetPlay.GOAL_KICK, (-5.8, 0), ((-6.1, 0, 0), (-3, 2.6, 0), (-6.5, -1, 0)))
    b = book_for(kit, allow_direct_goal_kick_shot=False)
    assert choose(b, c).kind == 'goal_kick_long'
    opponent(c, -4.5, 0)
    b = book_for(kit)
    act = choose(b,c)
    assert act.kind == 'goal_kick_long' and abs(act.target.y) >= 2
    assert power(b,c,act) == pytest.approx(6.5*.75)


@pytest.mark.parametrize('kind,allow,expected', [(SetPlay.THROW_IN,True,'shot'),(SetPlay.THROW_IN,False,'restart_cross'),
    (SetPlay.CORNER_KICK,False,'shot')])
def test_attacking_restart_legality_gate(kind,allow,expected):
    kit, _ = setup()
    b = book_for(kit, allow_direct_throw_in_shot=allow)
    c = setplay(kind,(3.6,3.6))
    act = choose(b,c)
    assert act.kind == expected
    assert power(b,c,act) == pytest.approx(6.5*(.85 if expected=='shot' else .55))


@pytest.mark.parametrize('kind',[SetPlay.NONE,SetPlay.INDIRECT_FREE_KICK])
def test_restricted_restart_remains_indirect(kind):
    kit, _ = setup()
    b = book_for(kit)
    c = setplay(kind,(3,0))
    act = choose(b,c)
    assert act.kind not in ('shot','goal_kick_shot')
    assert power(b,c,act) == 1.5


def test_narrow_open_and_corner_angles():
    kit, _ = setup()
    b = book_for(kit)
    c = context(ball=(6.9,3.9))
    assert choose(b,c).kind == 'cutback'
    c.known_game.set_play = SetPlay.CORNER_KICK
    c.known_game.kicking_team = 1
    assert choose(b,c).kind == 'restart_cross'


@pytest.mark.parametrize('kind,x,ratio',[('shot',2.4,.85),('shot',4.4,.6),('box_clear',-5.,.65),('clear',-5.,.65)])
def test_calibrated_live_power(kind,x,ratio):
    kit, _ = setup()
    b = book_for(kit)
    c = context(ball=(x,0))
    assert power(b,c,ActionChoice(kind,Pose2D(7,0),1)) == pytest.approx(6.5*ratio)


@pytest.mark.parametrize('team,side',[(1,1),(1,-1),(2,1),(2,-1)])
def test_cone_wall_spacing_and_safe_motion(team,side):
    kit, c = restart(team,side)
    del c.opponents[2]
    pts = [wall_destination(i,c,kit,True,True) for i in (1,2,3)]
    assert distance(c.ball,pts[0]) == pytest.approx(2.18)
    # At these coordinates the two nominal wall points are only 0.346 m apart.
    # Preserve the far-goal ray and use the closest legal depth beyond 2.45 m.
    assert 2.45 <= distance(c.ball,pts[1]) < 3.2
    assert segment_distance(pts[1],c.ball,Pose2D(-7,-.65*side)) < 1e-6
    assert distance(pts[0],pts[1]) >= .85 and distance(pts[1],pts[2]) >= 1.1
    assert pts[2].x == pytest.approx(-6.45)
    py_trees.blackboard.Blackboard.clear()
    tree=TeamStrategyTree(kit,book_for(kit),Provider(c))
    tree.tick(now=10)
    for i, dest in enumerate(pts,1):
        start=c.teammates[i].pose
        via=safe_waypoint(start,dest,c.ball,kit.field,1.95)
        assert via and segment_distance(c.ball,start,via)>=1.95
        assert translation_is_safe(tree.last_commands[i],start,c.ball,1.95)


def test_cone_wall_retains_weakside_runner():
    kit,c = restart()
    assert wall_destination(2,c,kit,True,True) == wall_destination(2,c,kit,True,False)


@pytest.mark.parametrize('y',[-2.,0.,2.])
def test_opponent_goal_kick_central_line(y):
    kit,c=restart()
    c.ball.x,c.ball.y=5.8,y
    c.known_game.set_play=SetPlay.GOAL_KICK
    c.teammates[1].pose=Pose2D(-.2,1)
    c.teammates[2].pose=Pose2D(-3,-2)
    for pid,x in ((2,-2.2),(3,-6.35)):
        p=wall_destination(pid,c,kit,True,True)
        assert p.x == pytest.approx(x) and p.y == pytest.approx(y*(x+7)/12.8)
    assert -.99 < wall_destination(1,c,kit,True,True).x <= 0


def test_goal_kick_helpers_clear_even_when_cannon_disabled():
    kit,_=setup()
    c=setplay(SetPlay.GOAL_KICK,(-5.8,.2),((-6.05,.2,0),(-4.6,0,0),(-6.6,.2,0)))
    b=book_for(kit,enable_calibrated_cannon=False)
    decide(b,c)
    assert b.owner == 1
    assert b.targets[2].x >= -3.5 and abs(b.targets[2].y)>=2
    assert b.targets[3].x == pytest.approx(-6.65) and b.targets[3].y<0


def test_keeper_kicking_sends_helpers_to_opposite_sides():
    kit,_=setup()
    b=book_for(kit)
    c=setplay(SetPlay.GOAL_KICK,(-6.1,.65),((-1,0,0),(-2,.5,0),(-6.3,.65,0)))
    decide(b,c)
    assert b.owner==3 and b.targets[1].y*b.targets[2].y<0


def test_actual_teammate_in_front_gets_a_safe_angle_or_no_kick():
    kit,_=setup()
    b=book_for(kit)
    c=setplay(SetPlay.GOAL_KICK,(-5.8,0),((-6.12,0,0),(-4.95,0,0),(-6.6,-.9,0)))
    py_trees.blackboard.Blackboard.clear()
    tree=TeamStrategyTree(kit,b,Provider(c))
    tree.tick(now=10)
    a=b.actions[1]
    if a.kind=='goal_kick_wait':
        assert not isinstance(tree.last_commands[1].intent,KickIntent)
    else:
        assert segment_distance(c.teammates[2].pose,c.ball,a.target)>.45


def test_guarded_box_rebound_and_owner_retained():
    kit,c=live()
    del c.opponents[2]
    b=book_for(kit)
    decide(b,c)
    assert b.owner==1 and b.phase=='arc_rebound'
    p=b.targets[2]
    assert -4.8 <= p.x <= -3.6 and all(distance(p,c.teammates[i].pose)>=1.4 for i in (1,3))
    assert p.theta == pytest.approx(math.atan2(c.ball.y-p.y,c.ball.x-p.x))


def test_early_arc_and_counter_guard():
    kit,_=setup()
    b=book_for(kit)
    c=context(ball=(1.8,.4))
    assert b.anchor_target(2,c).x == pytest.approx(.8)
    opponent(c,.5,1)
    assert b.anchor_target(2,c).x == pytest.approx(-1.2)


def test_off_switches_restore_parent_power_and_arc():
    kit,_=setup()
    b=book_for(kit,enable_calibrated_cannon=False,enable_early_arc_and_rebound=False)
    c=context(ball=(1.8,.2))
    assert b.anchor_target(2,c).x == pytest.approx(-1.2)
    assert power(b,c,ActionChoice('shot',Pose2D(7,0),1))==3.5

