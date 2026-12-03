import math

import py_trees
import pytest
from test_competitive import context, setup, decide, Provider
from src.behavior_tree import TeamStrategyTree
from src.play.short_outlet import ShortOutlet
from src.soccer_framework import Pose2D, RobotState, SetPlay, KickIntent
from src.tactics.competitive import ActionChoice, CompetitiveTuning, distance, segment_distance
from src.tactics.restart_defense import safe_waypoint, wall_destination


def opponent(c, x,y,i=1):
    c.opponents[i]=RobotState(i,Pose2D(x,y),10)


def test_anchor_covers_counter_and_follows_unmarked_finish():
    kit,_=setup()
    book=ShortOutlet(kit, CompetitiveTuning(enable_arc_support=False))
    c=context(ball=(4.,1.))
    assert book.support_target(2,c).x <= 1.
    c.ball.x=5.2
    opponent(c,6,.85)
    assert book.support_target(2,c).x == 2.4
    opponent(c,1.,-1.,2)
    assert book.support_target(2,c).x == 1.


def test_anchor_defends_central_corridor_and_spaces_other_player():
    kit,_=setup();book=ShortOutlet(kit);c=context(ball=(-1.,2.),poses=((-2.9,.9,0),(-3,-1,0),(-6,0,0)))
    p=book.support_target(2,c)
    assert p.x == pytest.approx(-2.9)
    assert distance(p,c.teammates[1].pose)>=1.4
    assert p.theta == pytest.approx(math.atan2(c.ball.y-p.y,c.ball.x-p.x))


def test_sweeper_forecasts_approaching_ball_before_close_gate():
    kit,_=setup();book=ShortOutlet(kit);c=context(ball=(-4.8,0),poses=((-2.,1,0),(-3.,2,0),(-6.15,0,0)))
    book.observe(c,10,{})
    book.owner,book.changed_at=1,9.7
    opponent(c,-4.9,0)
    book.speed=(-1.8,0)
    book.assign_roles(c)
    assert book.owner==3
    book.owner,book.changed_at,book.speed=1,9.7,(1.8,0)
    book.assign_roles(c)
    assert book.owner!=3


def test_guard_covers_near_post_and_steps_up_on_attack():
    book=ShortOutlet(setup()[0])
    assert book.guard_target(Pose2D(2,4)).x==pytest.approx(-5.35)
    assert book.guard_target(Pose2D(2,4)).y==pytest.approx(.65)
    assert book.guard_target(Pose2D(-5,4)).y==pytest.approx(book.kit.config.goal_width/2-.1)


@pytest.mark.parametrize('kind,pid,bx,expected',[
    ('shot',1,2.4,3.5),('shot',1,4.3,2.6),('clear',3,-5.5,3.),('box_clear',2,-5.5,2.7),
    ('advance',1,-1.,2.2),('advance',1,1.,1.65),('direct',2,-1.,1.5),('pass',1,1.,1.5)])
def test_power_per_action(kind,pid,bx,expected):
    book=ShortOutlet(setup()[0],CompetitiveTuning(enable_calibrated_cannon=False));c=context(ball=(bx,0))
    opponent(c,bx-.75,.2)
    book.actions[pid]=ActionChoice(kind,Pose2D(bx+2,0),1.)
    assert book.kick_power_for(pid,c)==expected


@pytest.mark.parametrize('restart,power',[(SetPlay.NONE,1.5),(SetPlay.THROW_IN,1.5),
    (SetPlay.INDIRECT_FREE_KICK,1.5),(SetPlay.GOAL_KICK,2.6),(SetPlay.CORNER_KICK,2.6)])
def test_restart_power_precedes_shot(restart,power):
    book=ShortOutlet(setup()[0],CompetitiveTuning(enable_calibrated_cannon=False));c=context(ball=(4.9,0))
    c.known_game.kicking_team=1;c.known_game.set_play=restart
    book.actions[1]=ActionChoice('shot',Pose2D(7,0),1.)
    assert book.kick_power_for(1,c)==power


def test_goalkeeper_far_corner_and_power_reach_real_tree():
    py_trees.blackboard.Blackboard.clear()
    kit,_=setup();book=ShortOutlet(kit,CompetitiveTuning(enable_calibrated_cannon=False))
    c=context(ball=(2.,0),poses=((1.71,0,0),(-2,2,0),(-6,0,0)))
    opponent(c,6.85,.85)
    tree=TeamStrategyTree(kit,book,Provider(c));tree.tick(now=10)
    assert book.actions[1].kind=='shot' and book.actions[1].target.y<0
    assert isinstance(tree.last_commands[1].intent,KickIntent)
    assert tree.last_commands[1].intent.power==3.5


@pytest.mark.parametrize('restart',[SetPlay.THROW_IN,SetPlay.CORNER_KICK])
@pytest.mark.parametrize('team',[1,2])
def test_restart_wall_real_tree_moves_three_players_safely(restart,team):
    py_trees.blackboard.Blackboard.clear()
    kit,_=setup(team);book=ShortOutlet(kit)
    c=context(team,(-2.5,4.2),((-2.8,1.2,0),(-4.1,-1.2,0),(-5.8,-.7,0)))
    c.known_game.kicking_team=3-team;c.known_game.set_play=restart
    tree=TeamStrategyTree(kit,book,Provider(c));tree.tick(now=10)
    for i,cmd in tree.last_commands.items():
        dest=wall_destination(i,c,kit)
        assert distance(dest,c.ball)>=2.1
        via=safe_waypoint(c.teammates[i].pose,dest,c.ball,kit.field,1.95)
        assert via and segment_distance(c.ball,c.teammates[i].pose,via)>=1.95
        assert cmd.reason.startswith('restart wall')
        assert not isinstance(cmd.intent,KickIntent)


def test_crossing_exclusion_disk_stops_or_uses_verified_waypoint():
    kit,_=setup();b=Pose2D(0,0);start=Pose2D(-3,0);end=Pose2D(3,0)
    via=safe_waypoint(start,end,b,kit.field,1.95)
    assert via!=end
    if via is not None:
        assert min(segment_distance(b,start,via),segment_distance(b,via,end))>=1.95
    assert safe_waypoint(start,Pose2D(.8,0),b,kit.field,1.95) is None


def test_disabled_wall_retains_legacy_stop_outside_disk():
    py_trees.blackboard.Blackboard.clear()
    kit,_=setup();book=ShortOutlet(kit,CompetitiveTuning(enable_restart_wall=False))
    c=context(ball=(1,4));c.known_game.kicking_team=2;c.known_game.set_play=SetPlay.THROW_IN
    tree=TeamStrategyTree(kit,book,Provider(c));tree.tick(now=10)
    assert all('clear of ball' in v.reason for v in tree.last_commands.values())
