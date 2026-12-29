import numpy as np
import torch

from methods.j94.scoring import score_strict
from methods.j94.reward import P, init_reward_stage, step_reward


def test_truncated_flight_has_no_touchdown():
    trace = np.zeros((720, 13))
    trace[:550, :2] = 50
    trace[:, 2] = 0.5
    trace[:, 5] = 1
    result = score_strict(trace, early_reset=True)
    assert result['missing'] and result['fall'] and not result['passed']


def test_fall_without_flight_is_counted():
    trace = np.zeros((1500, 13))
    trace[:, :2] = 50
    result = score_strict(trace)
    assert result['fall'] and result['missing']


def test_upright_gradient_and_bounded_penalty():
    state = torch.zeros(2, 68)
    state[:, 0] = 1
    state[:, 6] = torch.tensor([-1., 1.])
    state.requires_grad_()
    x = torch.ones(2)
    reward, *_ = step_reward(state.detach(), state, torch.zeros(2, 8),
                             torch.ones(2, 10, 2), torch.ones(2, 2), x * 0,
                             x, x, x, init_reward_stage(2, 'cpu'))
    reward.sum().backward()
    assert torch.isfinite(state.grad).all()
    assert P(torch.tensor([-1., 2., 1e6]), 1.).tolist() == [0., 4., 16.]


def test_actor_rollout_propagates_state_and_controller(monkeypatch):
    from methods.j94 import train
    from methods.j94.replay import ReplayBuffer
    from methods.j94.policy import J94Policy
    from methods.j94.world_model import WorldModel

    monkeypatch.setattr(train, '_ACTION_CENTER', np.zeros(8))
    monkeypatch.setattr(train, '_ACTION_HALF', np.ones(8))
    wm, pol = WorldModel(), J94Policy()
    replay = ReplayBuffer(capacity=100)
    states = np.zeros((11, 68), np.float32)
    states[:, 0], states[:, 6] = 1, -1
    replay.add_episode(dict(s=states, done=np.zeros(10), intent=np.zeros((10, 4)),
                            obs_cur=np.zeros((11, 36)), ctrl_sent=np.zeros((10, 8)),
                            go_latch=np.zeros(10), u_exec=np.zeros((10, 8)), mu=1.,
                            fixed_intent=False, target_rad=0.))
    predictions, controllers = [], []
    model_step, controller_step = wm.step, train.step_cstate

    def model(s, *args):
        if predictions:
            assert s is predictions[-1] and s.requires_grad
        result = model_step(s, *args)
        predictions.append(result[0])
        return result

    def controller(policy, cs, *args, **kwargs):
        if controllers:
            assert cs is controllers[-1]
        result = controller_step(policy, cs, *args, **kwargs)
        controllers.append(result[4])
        return result

    monkeypatch.setattr(wm, 'step', model)
    monkeypatch.setattr(train, 'step_cstate', controller)
    opt = torch.optim.Adam
    info = train.full_actor_critic_step(
        pol, wm, replay, None, 'task', 'cpu', opt(pol.actor_task_params()), None,
        opt(pol.critic_task.parameters()), None, H=3, B=4, rng=np.random.default_rng(0))
    assert len(predictions) == len(controllers) == 3
    assert info['wm_grad_max'] == 0 and info['grad_sum_task_enc'] > 0
