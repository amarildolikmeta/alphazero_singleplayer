import argparse
import os

from utils.logging import Logger


def check_parameters(parsed_args):
    if not parsed_args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


def parse_game_params(args):
    game_params = {'horizon': args.max_ep_len}
    # Accept custom grid if the environment requires it
    if args.game == 'Taxi' or args.game == 'TaxiEasy':
        game_params['grid'] = args.grid
        game_params['box'] = True
        # TODO modify this to return to original taxi problem
    elif args.game in ['RiverSwim-continuous', 'MountainCar', 'Cartpole']:
        game_params['fail_prob'] = args.fail_prob
        if args.game in ['RiverSwim-continuous']:
            game_params['dim'] = args.chain_dim
    elif args.game == 'RaceStrategy':
        game_params['scale_reward'] = args.scale_reward
    elif args.game in ['RaceStrategy-full', 'RaceStrategy-v1', 'RaceStrategy-v2']:
        game_params['scale_reward'] = args.scale_reward
        game_params['n_cores'] = args.max_xgb_workers
    return game_params


def parse_alg_name(args):
    alg = "dpw/"
    if args.multiagent:
        alg ="multiagent"
    elif not args.stochastic:
        if args.unbiased:
            if args.variance:
                alg = 'ol_uct_var/'
            else:
                if args.bayesian:
                    alg = 'ol_uct_bayesian/'
                elif args.q_learning:
                    alg = "q_learning_ol_uct/"
                elif args.ucth:
                    alg = "q_learning_ol_uct_h/"
                elif args.power:
                    alg = 'ol_power_uct/'
                elif args.sarsa:
                    alg = 'ol_sarsa_uct/'
                else:
                    alg = 'ol_uct/'
        else:
            alg = 'pf_uct'
            if args.second_version:
                alg += '_2'
            elif args.third_version:
                alg += '_3'
            alg += '/'
    return alg

def setup_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--game', default='Blackjack_pi-v0', help='Training environment')
    parser.add_argument('--grid', type=str, default="grid.txt", help='TXT file specfying the game grid')
    parser.add_argument('--n_ep', type=int, default=1, help='Number of episodes')
    parser.add_argument('--n_mcts', type=int, default=20, help='Number of MCTS traces per step')
    parser.add_argument('--chain_dim', type=int, default=10, help='Chain dimension')
    parser.add_argument('--fail_prob', type=float, default=0.4, help='Fail probability in riverswim')
    parser.add_argument('--max_ep_len', type=int, default=50, help='Maximum number of steps per episode')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--c', type=float, default=1.5, help='UCT constant')
    parser.add_argument('--cdpw', type=float, default=1, help='DPW constant')
    parser.add_argument('--temp', type=float, default=1.0,
                        help='Temperature in normalization of counts to policy target')
    parser.add_argument('--gamma', type=float, default=1.0, help='Discount parameter')
    parser.add_argument('--alpha', type=float, default=0.6, help='progressive widening parameter')
    parser.add_argument('--data_size', type=int, default=1000, help='Dataset size (FIFO)')
    parser.add_argument('--batch_size', type=int, default=32, help='Minibatch size')
    parser.add_argument('--n_experiments', type=int, default=1, help='Number of experiments')
    parser.add_argument('--window', type=int, default=25, help='Smoothing window for visualization')
    parser.add_argument('--stochastic', action='store_true')
    parser.add_argument('--alpha_test', action='store_true')
    parser.add_argument('--visualize', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--eval_freq', type=int, default=20, help='Evaluation_frequency')
    parser.add_argument('--eval_episodes', type=int, default=50, help='Episodes of evaluation')
    parser.add_argument('--delta_alpha', type=float, default=0.2, help='progressive widening parameter')
    parser.add_argument('--min_alpha', type=float, default=0, help='progressive widening parameter')
    parser.add_argument('--max_alpha', type=float, default=2, help='progressive widening parameter')
    parser.add_argument('--n_hidden_layers', type=int, default=2, help='Number of hidden layers in NN')
    parser.add_argument('--n_hidden_units', type=int, default=16, help='Number of units per hidden layers in NN')
    parser.add_argument('--n_epochs', type=int, default=10, help='Number of epochs of training for the NN')
    parser.add_argument('--parallel', action='store_true')
    parser.add_argument('--use_sampler', action='store_true')
    parser.add_argument('--n_workers', type=int, default=4, help='Number of parallel workers')
    parser.add_argument('--mcts_only', action='store_true')
    parser.add_argument('--show_plots', action='store_true')
    parser.add_argument('--particles', type=int, default=0,
                        help='Numbers of particles to approximate state distributions')
    parser.add_argument('--unbiased', action='store_true', help='Use the unbiased particle algorithm')
    parser.add_argument('--biased', action='store_true', help='Use the biased particle algorithm')
    parser.add_argument('--variance', action='store_true', help='use variance based selection policy')
    parser.add_argument('--max_workers', type=int, default=100, help='Maximum number of parallel workers')
    parser.add_argument('--budget', type=int, default=1000, help='Computational budget')

    # Budget scheduler args
    parser.add_argument('--budget_scheduler', action='store_true', help='Enable budget scheduler')
    parser.add_argument('--slope', type=float, default=1.0, help='Constant regulating the slope for the scheduler '
                                                                 'decay')
    parser.add_argument('--min_depth', type=int, default=1, help='Minimum depth to apply the scheduler')
    parser.add_argument('--min_budget', type=int, default=1, help='Minimum budget value to be returned by the '
                                                                  'scheduler')

    # OL args
    parser.add_argument('--depth_based_bias', action='store_true', help='use depth based bias')
    parser.add_argument('--csi', type=float, default=1., help='Constant regulating the variance-based bias')
    parser.add_argument('--bayesian', action='store_true', help='Enables Bayesian OL UCT in place of regular OL UCT')
    parser.add_argument('--q_learning', action='store_true', help='Enables Q-learning OL UCT in place of regular OL UCT')
    parser.add_argument('--ucth', action='store_true', help='Enables Q-learning OL UCT-H in place of regular OL UCT')
    parser.add_argument('--power', action='store_true', help='Enables Power OL UCT in place in place of regular OL UCT')
    parser.add_argument('--p', type=float, default=100, help='Parameter for Power OL UCT')
    parser.add_argument('--beta', type=float, default=2., help='For mixed QL is the constant for learning rate schedule, '
                                                               'for sarsa is the lambda parameter')
    parser.add_argument('--sarsa', action='store_true', help='Use sarsa-lambda-OL-UCT in place of regular OL UCT')

    # Hyperparameter optimization args
    parser.add_argument('--opt_iters', type=int, default=20, help='Number of hyperparameter tries,'
                                                                  ' only used in hyperparameter tuning')
    parser.add_argument('--db', action='store_true', help="Use MongoDB parallelization for hyperparameters tuning")
    parser.add_argument('--dbname', type=str, default="exp_0", help="Name of the db to be used for the experiment")
    parser.add_argument('--min_alpha_hp', type=float, default=0.5, help='Minimum alpha in hyperopt for pf_uct')

    parser.add_argument('--scale_reward', action='store_true', help='scale the reward of the race environment')
    parser.add_argument('--render', action='store_true', help='render the environment')
    parser.add_argument('--second_version', action='store_true', help='only for pf_uct2')
    parser.add_argument('--third_version', action='store_true', help='only for pf_uct3')

    # Race strategy model arguments
    parser.add_argument('--max_xgb_workers', type=int, default=1, help="Number of threads to be used by each XGB model,"
                                                                        "only used for RaceStrategy environment")
    parser.add_argument('--multiagent', action='store_true', help='only for RaceStrategy-v2/v1')

    #Neptune commands
    parser.add_argument('--neptune', action='store_true', help='Enables logging on neptune.ai, requires API token'
                                                               'environment variable to be set')
    parser.add_argument('--exp_name', default=None, type=str, help='Additional tag to identify experiment')

    parsed = parser.parse_args()

    # TODO check if conflicting planners are enabled

    Logger(enable_neptune=parsed.neptune, verbosity_level=int(parsed.verbose), experiment_name=parsed.exp_name)

    return parsed
