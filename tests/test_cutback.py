import pytest
from test_competitive import setup,context
from src.play.short_outlet import ShortOutlet
from src.soccer_framework import Pose2D
from src.tactics.competitive import ActionChoice

@pytest.mark.parametrize('side',[-1,1])
def test_endline_failures_and_successful_cross_have_separate_angles(side):
    book=ShortOutlet(setup()[0])
    for x,y in ((6.863,4.117),(6.755,2.884)):
        c=context(ball=(x,side*y))
        a=book.planner.choose(1,c,lambda *_:False)
        assert a.kind=='cutback' and a.target.x<x and abs(a.target.y)<y
    c=context(ball=(6.564,side*2.181))
    assert book.planner.choose(1,c,lambda *_:False).kind=='shot'


def test_cutback_releases_old_shot_ray():
    book=ShortOutlet(setup()[0]);c=context(ball=(6.755,2.884),poses=((6.82,3.02,0),(1,0,0),(-6,0,0)))
    book.owner=1;book.now=10
    book.kit.kicker.mark_kicking(1)
    book.actions[1]=ActionChoice('shot',Pose2D(7,0),2.)
    book._apply_kick_commit(c)
    assert book._kick_commit.kind=='shot'
    book.actions[1]=book.planner.choose(1,c,lambda *_:False)
    book._apply_kick_commit(c)
    assert book.actions[1].kind=='cutback' and book._kick_commit is None
