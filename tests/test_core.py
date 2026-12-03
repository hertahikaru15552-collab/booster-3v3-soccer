"""Round 12 regression boundaries in official team coordinates."""
import math

from test_competitive import context, decide, setup
from src.play.box_cover import BoxCoverPlaybook
from src.soccer_framework import Pose2D
from src.tactics.competitive import ActionChoice, CompetitiveTuning, distance


def book(**flags):
    return BoxCoverPlaybook(setup()[0], CompetitiveTuning(**flags))


def contest(x=-6, keeper_dist=.45):
    return context(ball=(x, 0), poses=((x-.04, 0, 0), (-3, 2, 0), (x-keeper_dist, 0, math.pi)))


def test_recent_chaser_cedes_to_close_keeper_even_facing_away():
    for d in (.45, .30):
        p, c = book(), contest(keeper_dist=d)
        decide(p, c)
        p.owner, p.changed_at = 1, 9.6
        decide(p, c, 10.1)
        assert p.owner == 3


def test_goal_line_is_live_for_keeper_and_box_clear():
    p, c = book(), contest(-7.08)
    c.teammates[3].pose = Pose2D(-6.78, 0)
    decide(p, c)
    assert p.owner == 3 and p.actions[3].kind == 'box_clear'


def test_hold_is_bounded_by_depth_and_time():
    for x, age, owner in ((-5.35, 2.59, 3), (-5.35, 2.60, 1), (-4.8, 2.0, 1)):
        p, c = book(), contest(x, .78)
        decide(p, c)
        p.owner, p.changed_at = 3, 10.1 - age
        decide(p, c, 10.1)
        assert p.owner == owner


def test_rebound_split_preserves_cover_and_both_team_frames():
    for team in (1, 2):
        for side in (-1, 1):
            p = BoxCoverPlaybook(setup(team)[0])
            c = context(team, (-6.45, side*.5), ((-6.55, 0, 0), (-4.3, 1, 0), (-6.7, side*.45, 0)))
            roles = decide(p, c)
            assert p.owner == 3 and roles.role_of(1) == 'defender'
            cover, outlet = p.targets[1], p.targets[2]
            assert cover.x < -6.5 and outlet.x >= -5.15
            assert min(distance(outlet, cover), distance(outlet, c.teammates[3].pose)) > 1.4
            assert p.phase == 'goal_cover'


def test_planner_stabilizes_small_lane_changes_and_takes_open_shot():
    p, c = book(), context(ball=(-2, 0))
    level = [.65]
    def lane(start, end, *args, **kwargs):
        if kwargs.get('shot'):
            return .9
        return level[0] if end.y > 0 else 1.30-level[0] if end.y < 0 else 0.
    p.planner.lane = lane
    prev = ActionChoice('advance', Pose2D(-.5, .9), 1.)
    for level[0] in (.64, .66, .64):
        prev = p.planner.choose(1, c, lambda *_: False, prev_choice=prev)
        assert prev.target.y > 0
    c.ball.x = 3.
    assert p.planner.choose(1, c, lambda *_: False, prev_choice=prev).kind == 'shot'


def test_commit_preserves_direction_then_releases_at_each_boundary():
    for exit_by in ('time', 'ball', 'distance', 'shot'):
        p, c = book(), context(ball=(0,0), poses= ((-.26,0,0),(-3,2,0),(-6,0,0)))
        decide(p, c)
        p.kit.kicker.mark_kicking(1)
        p.actions[1] = ActionChoice('advance', Pose2D(2,0), 1.)
        p._apply_kick_commit(c)
        assert p._kick_commit is not None
        p.now += .8
        p.actions[1] = ActionChoice('advance', Pose2D(2,1), 1.)
        p._apply_kick_commit(c)
        assert p.actions[1].target.y == 0 and p.targets[1].x < c.ball.x
        if exit_by == 'time':
            p.now += .21
        elif exit_by == 'ball':
            c.ball.x = .36
        elif exit_by == 'distance':
            c.teammates[1].pose = Pose2D(-1., 0.)
        else:
            p.actions[1] = ActionChoice('shot', Pose2D(7,1), 3.)
        p._apply_kick_commit(c)
        assert p._kick_commit is None


def test_no_own_goal_lock_or_direct_outlet_lock():
    p, c = book(), contest()
    decide(p, c)
    p.kit.kicker.mark_kicking(3)
    for kind, x in (('box_clear', -7), ('direct', -3)):
        p.actions[3] = ActionChoice(kind, Pose2D(x, 0), 1.)
        p._apply_kick_commit(c)
        assert p._kick_commit is None


def test_clears_outward_and_recovers_quicker_near_goal():
    for side in (-1, 1):
        c, p = contest(), book()
        c.ball.y = side * .35
        decide(p, c)
        assert side * p.actions[3].target.y > .35
        for i in range(1, 30):
            decide(p, c, 10 + i*.1)
        assert p.recovering and p._kick_commit is None


def test_disabled_flags_restore_field_owner_at_emergency_boundary():
    p = book(enable_sweeper_keeper=False, enable_power_shot_commit=False, enable_formation_111=False)
    c = contest()
    decide(p, c)
    assert p.owner == 1 and p._kick_commit is None and not p._last_choice
