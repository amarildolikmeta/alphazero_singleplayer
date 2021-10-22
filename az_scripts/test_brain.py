import os
import sys
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # AMARILDO SEI UN EROE
import numpy as np
PACKAGE_PARENT = '..'
SCRIPT_DIR = os.path.realpath(os.path.dirname(__file__))
sys.path.append(os.path.normpath(os.path.join(SCRIPT_DIR, PACKAGE_PARENT)))
from models.network import AzeroBrain
from particle_filtering.ol_uct import OL_MCTS
from pure_mcts.mcts_dpw import MCTSStochastic
from run_azero import initialize_args
from utils.parser_setup import parse_game_params, parse_mcts_params_az
from rl.make_game import make_game
import time
PATH = "logs/az/Trading-v0/edo/1_current_model.h5"
# PATH = "logs/az/Minigolf/50_0_135_None_1_True_20000_50_5_60_60_256_0.0001_50_False_100_0.3_constant_FC_Golf_False_0.99_mean_False/1_current_model.h5"
PATH = "logs/az/Trading-v0/edo_dpw/best_model.h5"
# PATH = "logs/az/Trading-v0/edo_dpw/5_current_model.h5"


def az(args, tree_maker, env_maker, load_path, n_episodes=100):
    env = env_maker()
    s = env.reset()
    amcts_model = tree_maker(env)
    current_brain = AzeroBrain(OBS_DIM, ACT_DIM, args["network_type"])
    current_brain.load(load_path)
    amcts_model.brain = current_brain
    rets = []
    for ep in range(n_episodes):
        done = False
        i = 0
        depth_amcts = args["n_mcts"]
        ret = 0
        s = env.reset()
        while not done:
            # p, v = amcts_model.brain.predict_one(s)
            # start = time.time()
            amcts_model.search(n_mcts=depth_amcts, c=args['c'], Env=env, mcts_env=None, add_noise=args['add_noise'])
            # end = time.time()
            # print("Search time:", end - start)
            _, pi, V = amcts_model.return_results(args['temp'], on_visits=True, greedy=True)
            # training_tree.visualize()
            action = np.random.choice(len(pi), p=pi)
            i += 1
            s, reward, done, info = env.step(action)
            ret += reward
            amcts_model.forward(action, s, reward)
            # ENV.render()
        rets.append(ret)
        print("Average Return:", np.mean(rets))
        print("CI +=:", np.std(rets) / np.sqrt(ep + 1))

if __name__ == '__main__':
    np.random.seed()
    args = initialize_args()
    args_dict = vars(args)
    game = args_dict['game']
    game_params = parse_game_params(args)


    def env_maker():
        env = make_game(game, game_params)
        return env

    if args_dict['stochastic']:
        mcts_maker = MCTSStochastic
    else:
        mcts_maker = OL_MCTS
    mcts_params = parse_mcts_params_az(args_dict)

    def tree_maker(env):
        try:
            na = env.action_space.n
        except Exception as e:
            na = np.inf
        return mcts_maker(root_index=None, root=None, model=None, na=na, **mcts_params)


    env = env_maker()
    state = env.reset()
    OBS_DIM = state.shape
    ACT_DIM = env.action_space.n
    args_dict["obs_dim"] = OBS_DIM
    args_dict["act_dim"] = ACT_DIM

    ENV = env
    az(args_dict, tree_maker, env_maker, load_path=PATH)
