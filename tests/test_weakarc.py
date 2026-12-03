import math

import py_trees
import pytest

from src.behavior_tree import TeamStrategyTree
from src.play.short_outlet import ShortOutlet
from src.soccer_framework import Pose2D, SetPlay
from src.soccer_framework.types import KICKING_TEAM_NONE
from src.tactics.competitive import CompetitiveTuning, distance, segment_distance
from src.tactics.restart_defense import safe_waypoint, translation_is_safe, wall_destination, weakside_target
from test_competitive import Provider, context, decide, setup
from test_macro import opponent


def restart(team=1, side=1):
    kit, _ = setup(team)
    c = context(team, (-4.5, 4.4 * side), ((-4.0, 2.1 * side, 0), (-4, -1.4 * side, 0),
                                            (-6.65, .95 * side, 0)))
    opponent(c, c.ball.x, c.ball.y)
    opponent(c, -5.2, -.5 * side, 2)
    c.known_game.kicking_team = 3 - team
    c.known_game.set_play = SetPlay.THROW_IN
    return kit, c


def live():
    kit, c = restart()
    c.known_game.kicking_team = KICKING_TEAM_NONE
    c.known_game.set_play = SetPlay.NONE
    c.ball.x, c.ball.y = -5.45, 1.45
    c.teammates[1].pose = Pose2D(-5.38, 1.65, 0)
    opponent(c, c.ball.x, c.ball.y)
    return kit, c


@pytest.mark.parametrize('team', [1, 2])
@pytest.mark.parametrize('side', [1, -1])
def test_second_wall_moves_to_goal_side_and_avoids_ball(team, side):
    kit, c = restart(team, side)
    p = wall_destination(2, c, kit, True)
    runner, goal = c.opponents[2].pose, Pose2D(-6.7, 0)
    assert segment_distance(p, runner, goal) < 1e-6
    assert distance(p, runner) == pytest.approx(.70)
    assert p.theta == pytest.approx(math.atan2(c.ball.y - p.y, c.ball.x - p.x))
    assert min(distance(p, c.teammates[i].pose) for i in (1, 3)) >= 1.25
    assert distance(c.ball, p) >= 2.10
    start = c.teammates[2].pose
    via = safe_waypoint(start, p, c.ball, kit.field, 1.95)
    assert min(segment_distance(c.ball, start, via), segment_distance(c.ball, via, p)) >= 1.95
    py_trees.blackboard.Blackboard.clear()
    tree = TeamStrategyTree(kit, ShortOutlet(kit), Provider(c))
    tree.tick(now=10)
    assert tree.last_commands[2].reason.startswith('restart wall')
    assert translation_is_safe(tree.last_commands[2], start, c.ball, 1.95)
    for pid in (1, 3):
        assert wall_destination(pid, c, kit, True) == wall_destination(pid, c, kit, False)


@pytest.mark.parametrize('set_play', [SetPlay.CORNER_KICK, SetPlay.DIRECT_FREE_KICK, SetPlay.INDIRECT_FREE_KICK])
def test_other_supported_restarts(set_play):
    kit, c = restart()
    c.known_game.set_play = set_play
    assert wall_destination(2, c, kit, True).y < 0


@pytest.mark.parametrize('case', ['midline', 'own_throw', 'goal_kick', 'blocked_route', 'no_runner'])
def test_restart_reverts_to_parent_destination(case):
    kit, c = restart()
    if case == 'midline':
        c.ball.x = 0.
    elif case == 'own_throw':
        c.known_game.kicking_team = 1
    elif case == 'goal_kick':
        c.known_game.set_play = SetPlay.GOAL_KICK
    elif case == 'blocked_route':
        c.ball.x, c.ball.y = -4.8, -.1
        c.teammates[1].pose = Pose2D(-4.8, -.15)
        opponent(c, c.ball.x, c.ball.y)
    else:
        del c.opponents[2]
    assert wall_destination(2, c, kit, True) == wall_destination(2, c, kit, False)


def test_runner_selection_excludes_kicker_and_uses_closest_eligible_to_goal():
    _, c = live()
    opponent(c, -4.0, -.6, 4)
    opponent(c, 2, 0, 3)
    opponent(c, float('nan'), 0, 5)
    expected = weakside_target(c, -7., c.ball, [], live=True)
    assert expected and distance(expected, c.opponents[2].pose) == pytest.approx(.7)
    del c.opponents[2]
    assert distance(weakside_target(c, -7., c.ball, [], live=True), c.opponents[4].pose) == pytest.approx(.7)


def test_live_mark_press_and_spacing_through_role_assignment():
    kit, c = live()
    book = ShortOutlet(kit)
    roles = decide(book, c)
    assert book.owner == 1 and roles.role_of(2) == 'supporter' and book.phase == 'weakside_mark'
    p = book.targets[2]
    assert p.y < 0 and p.x < c.opponents[2].pose.x
    assert p.theta == pytest.approx(math.atan2(c.ball.y - p.y, c.ball.x - p.x))
    assert min(distance(p, c.teammates[i].pose) for i in (1, 3)) >= 1.30
    # A ball behind the press can genuinely reach the screen first.
    c.ball.x, c.ball.y = p.x, p.y
    c.teammates[2].pose = Pose2D(p.x - .16, p.y)
    decide(book, c, now=10.1)
    assert book.owner == 2 and book.actions[2].kind == 'box_clear'


@pytest.mark.parametrize('case', ['cover', 'press_far', 'keeper_out', 'keeper_missing', 'near_ball', 'no_space'])
def test_live_mark_release_conditions(case):
    kit, c = live()
    new, old = ShortOutlet(kit), ShortOutlet(kit, CompetitiveTuning(enable_weakside_mark=False))
    new.owner = old.owner = 1
    if case == 'press_far':
        c.teammates[1].pose = Pose2D(-3, 2)
    elif case == 'keeper_out':
        c.teammates[3].pose = Pose2D(-4.4, 0.)
    elif case == 'keeper_missing':
        c.teammates[3].pose = None
    elif case == 'near_ball':
        opponent(c, c.ball.x, c.ball.y - .6, 2)
    elif case == 'no_space':
        c.teammates[3].pose = Pose2D(-5.85, -.28)
    assert new.support_target(2, c, cover=case == 'cover') == old.support_target(2, c, cover=case == 'cover')


@pytest.mark.parametrize('side', [-1, 1])
def test_arc_support_moves_but_front_player_keeps_ball(side):
    kit, _ = setup()
    c = context(ball=(6, side * 3.5), poses=((5.8, side * 3.5, 0), (1, 0, 0), (-6, 0, 0)))
    opponent(c, 1.8, 2)
    book, old = ShortOutlet(kit, CompetitiveTuning(enable_early_arc_and_rebound=False)), ShortOutlet(kit, CompetitiveTuning(enable_arc_support=False))
    decide(book, c)
    decide(old, c)
    target = book.targets[2]
    assert target.x == pytest.approx(3.6) and target.y == pytest.approx(side * .875)
    assert old.targets[2].x == 1.
    assert book.owner == old.owner == 1 and book.actions[1] == old.actions[1]
    assert book.pending is None


@pytest.mark.parametrize('defender_x,expected', [(.5, 1.), (.799, 1.), (.8, 3.6)])
def test_arc_releases_at_observed_counter_threshold(defender_x, expected):
    kit, _ = setup()
    c = context(ball=(6, -3.5))
    opponent(c, defender_x, -.5)
    assert ShortOutlet(kit, CompetitiveTuning(enable_early_arc_and_rebound=False)).support_target(2, c).x == pytest.approx(expected)


def test_arc_uses_spacing_boundary_and_faces_ball():
    kit, _ = setup()
    c = context(ball=(6, -3.5), poses=((3.6, -.875, 0), (1, 1, 0), (-6, 0, 0)))
    p = ShortOutlet(kit, CompetitiveTuning(enable_early_arc_and_rebound=False)).support_target(2, c)
    assert p.x == pytest.approx(3.6) and distance(p, c.teammates[1].pose) >= 1.5
    assert p.theta == pytest.approx(math.atan2(c.ball.y - p.y, c.ball.x - p.x))


def test_own_throw_keeps_parent_targets_and_actions():
    kit, c = restart()
    c.known_game.kicking_team = 1
    c.ball.x = 6.
    opponent(c, 1.8, 2, 2)
    new, old = ShortOutlet(kit), ShortOutlet(kit, CompetitiveTuning(enable_arc_support=False, enable_weakside_mark=False))
    decide(new, c)
    decide(old, c)
    assert (new.owner, new.targets, new.actions) == (old.owner, old.targets, old.actions)
