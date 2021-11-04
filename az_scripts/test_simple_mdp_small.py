import numpy as np
import sys
PACKAGE_PARENT = '../'
sys.path.insert(0, '../')
from envs.toy_env_small import ToyEnv, PolicyWithValue
from particle_filtering.ol_uct import OL_MCTS
from pure_mcts.mcts_dpw import MCTSStochastic

env = ToyEnv(horizon=2)
model = PolicyWithValue(env=env, random=False)
model2 = PolicyWithValue(env=env, random=True)
epsilon = 0.01
P = np.ones((7, 2)) / 2
# P[0, 0] -= epsilon
# P[0, 1] += epsilon
P[2, 0] -= epsilon
P[2, 1] += epsilon
P[3, 1] -= epsilon
P[3, 0] += epsilon
model3 = PolicyWithValue(env=env, random=True, P=P)

mcts_maker = OL_MCTS
stochastic = False

mcts_params = dict(gamma=1.)
mcts_params['depth_based_bias'] = False
mcts_params['alpha'] = 1.
mcts_params['sampler'] = 'uniform'
if not stochastic:
    mcts_params['variance'] = False
    mcts_params['ql'] = False
    mcts_params['alpha_lr'] = 0.2
    mcts_params['beta_lr'] = 1.


def tree_maker(env, mod=None):
    try:
        na = env.action_space.n
    except Exception as e:
        na = np.inf
    return mcts_maker(root_index=None, root=None, model=mod, na=na, **mcts_params)


planner = tree_maker(env, mod=model)
planner2 = tree_maker(env, mod=model2)
planner3 = tree_maker(env, mod=None)
planner4 = tree_maker(env, mod=model3)
env.reset()
planner.search(n_mcts=1000, c=1., Env=env, mcts_env=None)
_, P, V = planner.return_results(temp=1., on_visits=True, greedy=False)
print("AZ with optimal policy")
print("P:", P)
print("V:", V)

planner2.search(n_mcts=10000, c=1., Env=env, mcts_env=None)
_, P, V = planner2.return_results(temp=1., on_visits=True, greedy=False)
print("AZ with random policy")
print("P:", P)
print("V:", V)

planner3.search(n_mcts=10000, c=1., Env=env, mcts_env=None)
_, P, V = planner3.return_results(temp=1., on_visits=True, greedy=False)
print("No policy")
print("P:", P)
print("V:", V)

planner4.search(n_mcts=10000, c=1., Env=env, mcts_env=None)
_, P, V = planner4.return_results(temp=1., on_visits=True, greedy=False)
print("biased policy")
print("P:", P)
print("V:", V)


# planner.visualize()
# planner2.visualize()
# planner3.visualize()
# planner4.visualize()