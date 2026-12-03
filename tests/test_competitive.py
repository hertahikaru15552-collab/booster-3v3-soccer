"""Offline model and real behavior-tree contracts; no physics/runtime claim."""
import copy
import math
import random

import py_trees
import pytest

from src.runtime import SoccerKit
from src.play import PLAYBOOKS
from src.play.competitive import CompetitivePlaybook
from src.behavior_tree import TeamStrategyTree
from src.soccer_framework import (
    BallState, GameControlState, GameState, PlayContext, PlayContextProvider,
    Pose2D, RobotState, RobotRuntimeStatus, SoccerConfig, Penalty, SetPlay,
    KickIntent, MoveIntent, StopIntent, NoopIntent,
)
from src.tactics.competitive import ActionPlanner, CompetitiveTuning, arrival_time, distance


def context(team=1, ball=(0, 0), poses=((-1, 0, 0), (-2, 2, 0), (-6.5, 0, 0))):
    game = GameControlState(state=GameState.PLAYING, secs_remaining=500, last_seen_at=10)
    return PlayContext(game_state=game, ball=BallState(*ball, last_seen_at=10),
        teammates={i: RobotState(i, Pose2D(*p), 10) for i, p in enumerate(poses, 1)})


def setup(team=1):
    names = ('robot1', 'robot2', 'robot3') if team == 1 else ('robot4', 'robot5', 'robot6')
    kit = SoccerKit(SoccerConfig(team_id=team, robot_names=names))
    return kit, CompetitivePlaybook(kit)


def decide(p, ctx, now=10, statuses=None):
    p.observe(ctx, now, statuses or {})
    return p.assign_roles(ctx)


def test_registration_retains_official_baseline():
    kit, _ = setup()
    assert isinstance(PLAYBOOKS.create_default(kit), CompetitivePlaybook)
    assert PLAYBOOKS.create('default', kit).__class__.__name__ == 'DefaultPlaybook'


def test_arrival_accounts_for_heading_and_obstacles():
    cfg = SoccerConfig()
    target = Pose2D(0, 0)
    assert arrival_time(Pose2D(-1, 0, math.pi), target, cfg) > arrival_time(Pose2D(-2, 0), target, cfg)
    assert arrival_time(Pose2D(-3, 0), target, cfg, [Pose2D(-1.5, 0)]) > arrival_time(Pose2D(-3, 0), target, cfg)


def test_chaser_prefers_arrival_over_distance():
    _, p = setup()
    c = context(poses=((-1, 0, math.pi), (-2, 0, 0), (-6.5, 0, 0)))
    assert decide(p, c).role_of(2) == 'chaser'


def test_switch_hysteresis_and_clear_improvement():
    _, p = setup()
    c = context(poses=((-2, 0, 0), (-2.1, 0, 0), (-6.5, 0, 0)))
    decide(p, c)
    assert p.owner == 1
    c.teammates[2].pose = Pose2D(-1.95, 0)
    for n in range(1, 25):
        decide(p, c, 10 + n / 10)
        assert p.owner == 1
    c.teammates[2].pose = Pose2D(-0.4, 0)
    decide(p, c, 12.5)
    assert p.owner == 2


@pytest.mark.parametrize('unavailable', ['penalty', 'fallen', 'missing'])
def test_unavailable_owner_replaced_immediately(unavailable):
    _, p = setup()
    c = context()
    decide(p, c)
    statuses = {}
    if unavailable == 'penalty':
        c.known_game.get_player_state(1, 1).penalty = Penalty.PUSHING
    elif unavailable == 'fallen':
        statuses[1] = RobotRuntimeStatus(fall_down_state='fallen')
    else:
        c.teammates[1].pose = None
    roles = decide(p, c, 10.1, statuses)
    assert p.owner == 2 and roles.role_of(1) == 'none'


def test_keeper_clears_with_single_owner_and_cover():
    _, p = setup()
    c = context(ball=(-6, 0), poses=((-2, 0, math.pi), (-1, 2, math.pi), (-6.4, 0, 0)))
    roles = decide(p, c)
    assert p.owner == 3
    assert not roles.players_of('chaser')
    assert len(roles.players_of('defender')) == 1
    assert p.actions[3].kind == 'clear'


def test_keeper_does_not_chase_midfield_or_unwinnable_ball():
    _, p = setup()
    c = context(ball=(-3, 0))
    decide(p, c)
    assert p.owner != 3
    c.ball = BallState(-5, 0, 10)
    c.opponents[4] = RobotState(4, Pose2D(-5.1, 0), 10)
    decide(p, c, 10.1)
    assert p.owner != 3


def test_missing_keeper_gets_cover():
    _, p = setup()
    c = context()
    c.teammates[3].pose = None
    roles = decide(p, c)
    assert roles.role_of(3) == 'none'
    assert len(roles.players_of('chaser')) == len(roles.players_of('defender')) == 1


@pytest.mark.parametrize("team", [1, 2])
def test_keeper_shades_shot_without_passing_ball_or_post(team):
    kit, _ = setup(team)
    p = CompetitivePlaybook(kit, CompetitiveTuning(enable_sweeper_keeper=False))
    goal = kit.field.own_goal_x()
    # Ball from the 0.1.0 away match, shortly before the second goal conceded.
    ball = Pose2D(-4.70, 3.317)
    target = p.guard_target(ball)
    assert goal + 0.45 < target.x < ball.x
    assert 0.7 < target.y < kit.config.goal_width / 2
    mirrored = p.guard_target(Pose2D(ball.x, -ball.y))
    assert mirrored.x == pytest.approx(target.x)
    assert mirrored.y == pytest.approx(-target.y)
    close = p.guard_target(Pose2D(goal + 0.6, 0.2))
    assert goal < close.x < goal + 0.6
    central = p.guard_target(Pose2D(-4.02, -0.041))
    assert central.x == pytest.approx(goal + 1.5, abs=0.01)
    assert abs(central.y) < 0.1


def test_all_unavailable_stops_assignments():
    _, p = setup()
    c = context()
    for r in c.teammates.values():
        r.pose = None
    assert not decide(p, c).by_player


@pytest.mark.parametrize("team", [1, 2])
def test_support_stays_goal_side_through_midfield_then_overlaps(team):
    kit, _ = setup(team)
    p = CompetitivePlaybook(kit, CompetitiveTuning(enable_formation_111=False))
    c = context(team)
    def support_x(bx):
        c.ball.x = bx
        return p.support_target(2, c).x
    assert abs(support_x(-0.01) - support_x(0.01)) < 0.05
    assert support_x(1) < 0
    assert support_x(2) < 1
    assert support_x(4.5) > 4.5


@pytest.mark.parametrize('change', ['pause', 'score', 'half', 'restart', 'clock', 'teleport'])
def test_memory_resets(change):
    _, p = setup()
    c = context()
    decide(p, c)
    if change == 'pause': c.known_game.stopped = True
    if change == 'score': c.known_game.teams[0].score = 1
    if change == 'half': c.known_game.first_half = False
    if change == 'restart': c.known_game.set_play = SetPlay.THROW_IN
    if change == 'clock': c.known_game.secs_remaining = 600
    if change == 'teleport': c.ball.x = 4
    p.observe(c, 10.1, {})
    assert p.owner is None


def test_recovery_is_bounded_and_stops_kick_reentry():
    _, p = setup()
    c = context()
    for n in range(65): decide(p, c, 10 + n * 0.1)
    assert p.recovering
    decide(p, c, 16.95)
    assert not p.recovering


def test_ball_progress_prevents_recovery():
    _, p = setup()
    c = context()
    for n in range(80):
        c.ball.x = n * 0.03
        decide(p, c, 10 + n * 0.1)
        assert not p.recovering


def test_open_goal_shoots_and_center_block_uses_other_target():
    kit, p = setup()
    c = context(ball=(4, 0), poses=((3.5, 0, 0), (2, 2, 0), (-6.5, 0, 0)))
    decide(p, c)
    assert p.actions[p.owner].kind == 'shot'
    c.opponents[4] = RobotState(4, Pose2D(6.8, 0), 10)
    decide(p, c, 10.1)
    choice = p.actions[p.owner]
    assert choice.kind == 'shot' and abs(choice.target.y) > 0.5


def test_restart_no_direct_shot():
    _, p = setup()
    c = context(ball=(4, 0))
    c.known_game.kicking_team = 1
    c.known_game.set_play = SetPlay.INDIRECT_FREE_KICK
    decide(p, c)
    assert p.actions[p.owner].kind != 'shot'


def test_trailing_marker_does_not_block_outgoing_shot():
    _, p = setup()
    c = context(ball=(3.4, 0), poses=((3.0, 0, 0), (0, 2, 0), (-6, 0, 0)))
    c.opponents[1] = RobotState(1, Pose2D(3.15, 0), 10)
    c.opponents[2] = RobotState(2, Pose2D(6.8, 0), 10)
    decide(p, c)
    action = p.actions[p.owner]
    assert action.kind == "shot" and abs(action.target.y) > 0.5


def test_contested_close_finish_respects_restart():
    _, p = setup()
    c = context(ball=(5.8, 0), poses=((5.5, 0, 0), (1, 2, 0), (-6, 0, 0)))
    c.opponents[1] = RobotState(1, Pose2D(6.05, 0), 10)
    decide(p, c)
    assert p.actions[p.owner].kind == "shot"
    c.known_game.kicking_team = p.kit.config.team_id
    c.known_game.set_play = SetPlay.INDIRECT_FREE_KICK
    decide(p, c, 10.1)
    assert p.actions[p.owner].kind != "shot"


def test_pass_to_open_forward_teammate_and_reject_penalized_receiver():
    _, p = setup()
    c = context(ball=(0, 0), poses=((-0.4, 0, 0), (3, 2, 0), (-6.5, 0, 0)))
    decide(p, c)
    assert p.actions[p.owner].kind == 'pass'
    c.known_game.get_player_state(1, 2).penalty = Penalty.PUSHING
    decide(p, c, 10.1)
    assert p.actions[p.owner].kind != 'pass'


def test_team_identity_does_not_mirror_coordinates():
    decisions = []
    for team in (1, 2):
        _, p = setup(team)
        decide(p, context(team))
        decisions.append((p.owner, p.targets, p.actions))
    assert decisions[0] == decisions[1]


class Provider(PlayContextProvider):
    def __init__(self, ctx): self.ctx = ctx
    def start(self): pass
    def stop(self): pass
    def get_snapshot(self): return copy.deepcopy(self.ctx)
    def set_game_state(self, gs): self.ctx.game_state = gs


@pytest.mark.parametrize('case', ['normal', 'pause', 'no_ball', 'stale', 'nan', 'ready', 'opponent_restart', 'keeper'])
@pytest.mark.parametrize('team', [1, 2])
def test_real_tree_emits_legal_commands(case, team):
    py_trees.blackboard.Blackboard.clear()
    kit, p = setup(team)
    c = context(team)
    if case == 'pause': c.known_game.stopped = True
    if case == 'no_ball': c.ball = None
    if case == 'stale': c.ball.last_seen_at = 1
    if case == 'nan': c.ball.x = math.nan
    if case == 'ready': c.known_game.state = GameState.READY
    if case == 'opponent_restart':
        c.known_game.kicking_team = 3 - team
        c.known_game.set_play = SetPlay.DIRECT_FREE_KICK
    if case == 'keeper':
        c.ball.x = -6
        c.teammates[1].pose = Pose2D(-2, 0, math.pi)
    tree = TeamStrategyTree(kit, p, Provider(c))
    tree.tick(now=10)
    cmds = tree.last_commands
    assert set(cmds) == {1, 2, 3}
    assert sum(isinstance(c.intent, KickIntent) for c in cmds.values()) <= 1
    if case in {'pause', 'no_ball', 'stale', 'nan'}:
        assert all(isinstance(c.intent, (StopIntent, NoopIntent)) for c in cmds.values())
    if case == 'opponent_restart':
        assert not any(isinstance(c.intent, KickIntent) for c in cmds.values())
    for c in cmds.values():
        if isinstance(c.intent, MoveIntent):
            assert all(math.isfinite(v) for v in (c.intent.vx, c.intent.vy, c.intent.vyaw))
            assert abs(c.intent.vx) <= kit.config.strategy.max_linear_speed
            assert abs(c.intent.vyaw) <= kit.config.strategy.max_angular_speed


def test_randomized_decision_invariants():
    rng = random.Random(20261118)
    for team in (1, 2):
        _, p = setup(team)
        for n in range(250):
            poses = [(rng.uniform(-6.7, 6.7), rng.uniform(-4.2, 4.2), rng.uniform(-math.pi, math.pi)) for _ in range(3)]
            c = context(team, (rng.uniform(-6.8, 6.8), rng.uniform(-4.3, 4.3)), poses)
            roles = decide(p, c, 10 + n / 10)
            assert len(roles.players_of('chaser')) <= 1
            for target in p.targets.values():
                assert all(math.isfinite(v) for v in (target.x, target.y, target.theta))
                assert -7 <= target.x <= 7 and -4.5 <= target.y <= 4.5
            if p.owner == 3: assert not roles.players_of('chaser')
