import copy
import sys, os
import numpy as np
from os import makedirs
from os.path import exists
import random
import tensorflow as tf
import json
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import logging
tf.get_logger().setLevel(logging.ERROR)
tf.logging.set_verbosity(tf.logging.ERROR)
import argparse
import time
import warnings
warnings.filterwarnings("ignore", message=r"Passing", category=FutureWarning)
PACKAGE_PARENT = '../'
sys.path.insert(0, '../')
# sys.path.append(os.path.normpath(os.path.join(SCRIPT_DIR, PACKAGE_PARENT)))
from rl.azero.alphazero import Azero
from rl.azero.parallel_sampler import ParallelSampler
from rl.azero.callbacks import SaveInfo, CheckpointModel, TestModel
from utils.parser_setup import setup_parser, parse_game_params, parse_alg_name, parse_mcts_params_az
from rl.make_game import make_game
from particle_filtering.ol_uct import OL_MCTS
from pure_mcts.mcts_dpw import MCTSStochastic

# TODO: fix randomness and seeds
# TODO: split logs


def strtobool(v):
    if v.lower() in ("yes", "true", "True", "y", "1"):
        return True
    else:
        return False


def argument_parser():
    CLI = argparse.ArgumentParser()
    CLI.add_argument(
        "--n_mcts",
        type=int,
        default=100,
        help="number of searches")
    CLI.add_argument(
        "--seed",
        type=int,
        default=0,
        help="random seed")
    CLI.add_argument(
        "--n_epochs",
        type=int,
        default=50,
        help="number of training epochs")
    CLI.add_argument(
        "--n",
        type=int,
        default=1,
        help="number used to label identical run")
    CLI.add_argument(
        "--HER",
        type=str,
        default="None",
        choices=["None"], #, "Naive", "Naive_posterior", "Posterior", "PosteriorFuture", "Loss"
        help="HER strategy")
    CLI.add_argument(
        "--k",
        type=int,
        default=1,
        help="HER parameter")
    CLI.add_argument(
        "--retrospective",
        type=strtobool,
        choices=[True, False],
        default=True,
        help="Using a retrospective strategy for value targets")
    CLI.add_argument(
        "--mem_max_capacity",
        type=int,
        default=20000,
        help="Max memory capacity")
    CLI.add_argument(
        "--horizon",
        type=int,
        default=50,
        help="maximum episode length")
    CLI.add_argument(
        "--max_processes",
        type=int,
        default=10,
        help="number of process")
    CLI.add_argument(
        "--sample_size",
        type=int,
        default=30,
        help="number of episodes to play")
    CLI.add_argument(
        "--test_size",
        type=int,
        default=10,
        help="number of episodes to test")
    CLI.add_argument(
        "--batch_size",
        type=int,
        default=256,
        help="training batch size")
    CLI.add_argument(
        "--lr",
        type=float,
        default=0.0001,
        help="optimizer learning rate")
    CLI.add_argument(
        "--init_episodes",
        type=int,
        default=50,
        help="episodes used to initially populate replay buffer")
    CLI.add_argument(
        "--enable_pitting",
        nargs="?",
        type=strtobool,
        choices=[True, False],
        default=True,
        help="Enable the pitting phase between the old and the new model")
    CLI.add_argument(
        "--n_batches",
        nargs="?",
        type=int,
        default=100,
        help="number of batches (of batch_size elements) to train at each train step")
    CLI.add_argument(
        "--fraction_new_experiences",
        nargs="?",
        type=float,
        default=0.3,
        help="number of batches (of batch_size elements) to train at each train step")
    CLI.add_argument(
        "--HER_decay_mode",
        nargs="?",
        type=str,
        default="constant",
        choices=["linear", "exp", "constant"],
        help="Scheduler decay mode for HER probability")
    CLI.add_argument(
        "--network_type",
        type=str,
        default="FC_Trade",
        choices=["FC_Trade", "FC_Golf", "FC", "CNN"],
        help="Network Architecture")
    CLI.add_argument(
        "--add_noise",
        type=strtobool,
        choices=[True, False],
        default=False,
        help="Add noise to root exploration during training")
    CLI.add_argument(
        "--frequency_test",
        nargs="?",
        type=int,
        default=20,
        help="number of epochs between tests")
    CLI.add_argument(
        "--pv_loss_ratio",
        nargs="?",
        type=float,
        default=100,
        help="ratio between policy and value loss")
    CLI.add_argument(
        "--use_torch",
        nargs="?",
        type=strtobool,
        choices=[True, False],
        default=True,
        help="Use pytorch implementation")
    CLI.add_argument(
        "--no_gpu",
        nargs="?",
        type=strtobool,
        choices=[True, False],
        default=True,
        help="Use pytorch implementation")
    return CLI


def create_dir(args, args2):
    # Create path dir if not exists
    for key, value in args.items():

        if key == "path_results" or key == "n" or key == "note: " or key == "random_seed": continue  # Skip over unwanted items
        if key not in args2: continue
        args["path_results"] += str(value) + "_"
    args["path_results"] = args["path_results"][:-1]
    args["path_results"] += "/"
    if not exists(args["path_results"]):
        print("Directory {} created".format(args["path_results"]))
        try:
            makedirs(args["path_results"])
        except:
            pass
    args["path"] = args["path_results"]
    args["path_results"] += str(args["n"]) + "_"
    print(args["path_results"])


def initialize_args():
    CLI = argument_parser()
    [argsA, extrasA] = CLI.parse_known_args()

    args = copy.deepcopy(vars(argsA))
    args_ = setup_parser(parent=argsA, extras=extrasA)
    args_dict = vars(args_)
    args["note: "] = "Da qui in poi questi paramentri NON sono modificabili da linea di comando"
    args["path_results"] = args_dict['path_results'] = "logs/az/" + args_.game + "/"
    if args_.stochastic:
        alg = 'dpw'
        if args_dict['alpha'] == 1.:
            alg = 'az'
    else:
        alg = 'ol'
    args["path_results"] = args_dict['path_results'] = args["path_results"] + alg + '/'
    args["value_strategy"] = args_dict['value_strategy'] = "mean"
    seed = args['seed']
    if seed == 0:
        np.random.seed()
        seed = np.random.randint(0, 1000000)
    args["random_seed"] = args_dict['random_seed'] = seed
    np.random.seed(args["random_seed"])
    random.seed(args["random_seed"])
    # tf.random.random_seed(args["random_seed"])
    args["gamma"] = args_dict['gamma']
    args["boltzmann"] = args_dict['boltzmann'] = False
    if args["boltzmann"]:
        args["temp"] = args_dict['temp'] = 0.1
    # args["network_type"] = args_dict['network_type'] = "FC_Trade" #"FC"  # CNN or FC
    create_dir(args_dict, args)
    return args_


def main():
    args = initialize_args()
    # args = {**args, **args_2}
    args_dict = vars(args)

    with open(args_dict["path"] + '/parameters.json', 'w') as fp:
        json.dump(args_dict, fp)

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
    obs_dim = state.shape
    act_dim = env.action_space.n
    args_dict["obs_dim"] = obs_dim
    args_dict["act_dim"] = act_dim
    sampler = None
    if args_dict['max_processes'] > 1:
        sampler_params = dict(
            n_workers=min(args_dict['max_processes'], args_dict['test_size']),
            seed=args_dict['seed'] + 4000
        )
        sampler = ParallelSampler(make_env=env_maker, make_tree=tree_maker, args=args_dict,
                                  **sampler_params)

    amcts_model = Azero(env_maker, tree_maker, args_dict, sampler=sampler)
    saveinfo_callback = SaveInfo(check_freq=1, save_path=args_dict["path_results"], verbose=False)
    checkpoint_callback = CheckpointModel(check_freq=1, save_path=args_dict["path_results"], verbose=False)
    test_model_callback = TestModel(check_freq=args_dict["frequency_test"], save_path=args_dict["path_results"],
                                    test_size=args_dict['test_size'], verbose=False, sampler=sampler,
                                    tree_maker=tree_maker)
    start = time.time()
    # we have initialized everything, now the program starts
    amcts_model.learn(callbacks=[checkpoint_callback, test_model_callback, saveinfo_callback])
    end = time.time()
    print("Finished in ", end-start, " seconds!")
    if sampler is not None:
        sampler.close()


if __name__ == '__main__': main()
