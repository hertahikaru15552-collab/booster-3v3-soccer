import math
import pytest
from test_competitive import context, setup, decide
from src.play.box_cover import BoxCoverPlaybook
from src.soccer_framework import Pose2D, SetPlay
from src.tactics.competitive import CompetitiveTuning, distance

@pytest.mark.parametrize("side",[1,-1])
def test_inside_cover_and_outward_clear(side):
    kit,_=setup()
    p=BoxCoverPlaybook(kit,CompetitiveTuning(enable_early_arc_and_rebound=False))
    c=context(ball=(-4.6,side*1.9),poses=((-4.85,side*1.8,0),(-5.8,side*.65,0),(-6.7,0,0)))
    decide(p,c)
    assert p.owner==1 and p.screen==2
    assert -7<p.targets[2].x<c.ball.x and 0<side*p.targets[2].y<1.9
    assert p.actions[1].kind=='box_clear' and p.actions[1].target.x>c.ball.x
    assert p.actions[1].target.y*side>1.9
    c.ball.x,c.ball.y=-5.68,side*.7
    decide(p,c,10.2)
    assert p.owner==2 and p.screen==1

@pytest.mark.parametrize("team",[1,2])
def test_restart_and_support_in_attack(team):
    kit,_=setup(team);p=BoxCoverPlaybook(kit, CompetitiveTuning(enable_formation_111=False))
    c=context(team,(-4.6,1.4));c.known_game.kicking_team=team
    c.known_game.set_play=SetPlay.CORNER_KICK
    decide(p,c)
    assert p.phase=='normal' and all(a.kind!='box_clear' for a in p.actions.values())
    c=context(team,(4.1,1),((3.9,1,0),(3,-1,0),(-6,0,0)))
    decide(p,c)
    assert p.targets[2].x>=c.ball.x and p.phase=='normal'

