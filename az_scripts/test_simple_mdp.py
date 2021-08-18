import numpy as np
import sys
PACKAGE_PARENT = '../'
sys.path.insert(0, '../')
from envs.toy_env import ToyEnv, PolicyWithValue
from particle_filtering.ol_uct import OL_MCTS
from pure_mcts.mcts_dpw import MCTSStochastic

env = ToyEnv(horizon=4)
model = PolicyWithValue(env=env, random=False)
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
planner2 = tree_maker(env, mod=None)
env.reset()
planner.search(n_mcts=10000, c=1., Env=env, mcts_env=None)
_, P, V = planner.return_results(temp=1., on_visits=False)
print("On Qs")
print("P:", P)
print("V:", V)
planner2.search(n_mcts=10000, c=1., Env=env, mcts_env=None)

_, P, V = planner.return_results(temp=1., on_visits=True)
print("On Counts")
print("P:", P)
print("V:", V)
planner.visualize()
planner2.visualize()