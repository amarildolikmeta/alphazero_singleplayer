import argparse
import numpy as np


def parse_game_params(args):
    game_params = {'horizon': args.max_ep_len}
    # Accept custom grid if the environment requires it
    if args.game in ['Trading-v0', 'TradingSim', 'OptionHedging', 'Optionsim']:
        if args.model_name == 'knn':
            # prepare_data
            game_params["hourly"] = args.hourly
            if args.hourly:
                args.subsampling = 1
            game_params["subsampling"] = args.subsampling
            game_params["distance"] = args.distance
            game_params["n_neighbors"] = args.n_neighbors
            game_params["sampler"] = args.trajectory_sampler
            game_params["rollout_depth"] = max(args.search_depth, args.rollout_depth)
            game_params["planning_frequency"] = args.planning_frequency
            if args.planning_frequency > 1:
                args.rollout_depth = -1
                game_params["rollout_depth"] = args.search_depth * args.planning_frequency
            from trading_paper.DataFactory import DataFactory
            DataFactory.getDataset(args)
        game_params['fees'] = args.fees
        game_params["log_actions"] = args.log_actions
        game_params["save_dir"] = args.path_results
        game_params["time_lag"] = args.time_lag
        game_params["model_name"] = args.model_name
        game_params["ret_state"] = args.ret_state
        if args.game in ['TradingSim']:
            game_params["spread"] = args.spread
            game_params["fixed_dates"] = args.fixed_dates
            game_params["no_cost_planning"] = args.no_cost_planning
            game_params["start_date"] = args.start_date
            game_params["end_date"] = args.end_date
            game_params["cal_freq"] = args.cal_freq
            game_params["date_format"] = args.date_format
            game_params["data_name"] = args.data_name
        elif args.game in ['OptionHedging', 'Optionsim']:
            game_params["reward_type"] = args.reward_type
            game_params["state_type"] = args.state_type
            game_params["risk_aversion"] = args.risk_aversion
            if args.game in ['Optionsim']:
                game_params["data_name"] = args.data_name
    elif args.game in ['Trading_discrete-v0']:
        game_params['max_ret'] = args.max_ret
        game_params['n_ret'] = args.n_ret
        game_params['fees'] = args.fees
        game_params["log_actions"] = args.log_actions
    elif args.game == 'Taxi' or args.game == 'TaxiEasy':
        game_params['grid'] = args.grid
        game_params['box'] = args.box
    elif args.game == 'GridworldDiscrete':
        game_params['scale_reward'] = args.scale_reward
        game_params['fail_prob'] = args.fail_prob
    elif args.game in ['RiverSwim-continuous', 'MountainCar', 'Cartpole', 'RiverSwim']:
        game_params['fail_prob'] = args.fail_prob
        if args.game in ['RiverSwim-continuous', 'RiverSwim']:
            game_params['dim'] = args.chain_dim
    elif args.game == 'RaceStrategy':
        game_params['scale_reward'] = args.scale_reward
    elif args.game in ['RaceStrategy-full', 'RaceStrategy-v1']:
        game_params['scale_reward'] = args.scale_reward
        game_params['n_cores'] = args.max_xgb_workers
    elif args.game in ['Point']:
        game_params['noise'] = args.noise_point
        game_params['difficulty'] = args.difficulty
    return game_params


def parse_alg_name(args):
    alg = "dpw/"
    if args.model_based:
        alg = 'model_based/'
    elif not args.stochastic:
        if args.unbiased:
            if args.variance:
                alg = 'p_uct_var/'
            else:
                alg = 'p_uct/'
        else:
            alg = 'pf_uct'
            if args.second_version:
                alg += '_2'
            elif args.third_version:
                alg += '_3'
            alg += '/'
    return alg


def setup_parser(parent=None, extras=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--game', default='Blackjack_pi-v0', help='Training environment')
    parser.add_argument('--grid', type=str, default="grid.txt", help='TXT file specfying the game grid')
    parser.add_argument('--n_ep', type=int, default=1, help='Number of episodes')
    parser.add_argument('--n_mcts', type=int, default=100, help='Number of MCTS traces per step')
    parser.add_argument('--chain_dim', type=int, default=10, help='Chain dimension')
    parser.add_argument('--fail_prob', type=float, default=0.1, help='Fail probability in riverswim')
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
    parser.add_argument('--depth_based_bias', action='store_true', help='use depth based bias')

    # Budget scheduler args
    parser.add_argument('--budget_scheduler', action='store_true', help='Enable budget scheduler')
    parser.add_argument('--slope', type=float, default=1.0, help='Constant regulating the slope for the scheduler '
                                                                 'decay')
    parser.add_argument('--min_budget', type=int, default=1, help='Minimum budget value to be returned by the '
                                                                  'scheduler')

    # Hyperparameter optimization args
    parser.add_argument('--opt_iters', type=int, default=20, help='Number of hyperparameter tries,'
                                                                  ' only used in hyperparameter tuning')
    parser.add_argument('--mid', type=float, default=0.0, help='Constant regulating the middle point of the slope')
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
    parser.add_argument('--model_based', action='store_true', help='Use the model_based algorithm')
    parser.add_argument('--box', action='store_true', help='Used for Taxi environment')
    parser.add_argument('--on_visits', action='store_true', help='Make final selection based on action counts')

    # trading env arguments
    parser.add_argument('--fees', type=float, default=0.0, help='Fees for transaction costs')
    parser.add_argument('--max_ret', type=float, default=0.07, help='Maximum return in case of discrete environment')
    parser.add_argument('--n_ret', type=int, default=20, help='Number of returns in case of discrete environment')
    parser.add_argument('--log_actions', action='store_true', help='Write excel file and plot graphs')
    parser.add_argument('--time_lag', type=int, default=2, help='Window size for simulator in trading environment')
    parser.add_argument('--ret_state', action='store_true', help='true uses returns, false uses prices in state')
    parser.add_argument('--estimate_env', action='store_true', help='use a true env in particle tests')

    # point env arguments
    parser.add_argument('--noise_point', type=float, default=0.1, help='Noise in the Point mujoco environment')
    parser.add_argument('--difficulty', type=str, default='medium', choices=['easy', 'medium', 'hard', 'harder'],
                        help='Difficulty of the setup')

    # Trade env parameters

    # Trading simulator environment
    parser.add_argument('--model_name', type=str, default='gbm', help='Model to use for the simulator',
                        choices=['lstm', 'gbm', 'arima', 'vasicek', 'knn'])
    parser.add_argument('--start_date', type=str, default='01/03/17', help='Starting date of time series'),
    parser.add_argument('--end_date', type=str, default='10/07/18', help='Starting date of time series'),
    parser.add_argument('--cal_freq', type=int, default=1, help='How often to recalibrate the model'),
    parser.add_argument('--date_format', type=str, default='%d/%m/%y %H:%M', help='Format of the date column')
    parser.add_argument('--data_name', type=str, default='SP.csv', help='Name of the data file')
    parser.add_argument('--fixed_search_depth', action='store_true', help='Use a fixed depth for planning')
    parser.add_argument('--search_depth', type=int, default='30', help='Search depth (used if fixed search depth)')
    parser.add_argument('--rollout_depth', type=int, default='-1', help='Rollout depth (used if fixed search depth)')
    parser.add_argument('--action_sampler', type=str, default='uniform', help='Action sampler for DPW',
                        choices=['uniform', 'delta_hedging', 'delta_hedging_g'])
    parser.add_argument('--epsilon', type=float, default=0.1, help='Interval around delta_hedging action sampler')
    parser.add_argument('--state_type', type=str, default='accounting', help='accounting or cash flow',
                        choices=['accounting', 'cashflow'])
    parser.add_argument('--reward_type', type=str, default='abs', help='decide the reward transformation',
                        choices=['abs', 'min', 'mv', 'exp', 'var', 'pl', 'delta_diff'])
    parser.add_argument('--risk_aversion', type=float, default=0.05, help='risk aversion constant for mv or exp')
    parser.add_argument('--spread', action='store_true', help='Use spread as a measure of cost')
    parser.add_argument('--fixed_dates', action='store_true', help='Use a fixed list of dates to test (for debug)')
    parser.add_argument('--no_cost_planning', action='store_true', help='Do not apply trading costs during planning')

    # KNN parameters
    parser.add_argument('--dataset', type=str, default='trading_paper/dataset/forex.csv', help='Training dataset')
    parser.add_argument('--target_column', type=str, default='Price', help='Target column in dataset')
    parser.add_argument('--date_column', type=str, default='referenceDate', help='Date column in dataset')
    parser.add_argument('--subsampling', type=int, default=1, help="Frequency of subsampling original")
    parser.add_argument('--distance', type=str, default="euclidean", help='Clustering distance measure',
                        choices=['euclidean', 'DTW'])
    parser.add_argument('--n_neighbors', type=int, default=100, help="Number of neighbors")
    parser.add_argument('--trajectory_sampler', type=str, default="uniform", help='Neighbor sampler',
                        choices=['uniform', 'distance'])
    parser.add_argument('--hourly', action='store_true', help='sample neighbours based on hour')
    parser.add_argument('--rollout_policy', type=str, default='uniform', help='rollout policy used in trading',
                        choices=['uniform', 'fixed_action', 'zero'])
    parser.add_argument('--planning_frequency', type=int, default=1, help="Frequency of planning decisions")

    # QL parameters
    parser.add_argument('--ql', action='store_true', help='use QL update')
    parser.add_argument('--alpha_lr', type=float, default=0.2, help='lr parameter for QL update')
    parser.add_argument('--beta_lr', type=float, default=1, help='lr parameter for QL update')
    if parent is None:
        args = parser.parse_args()
    else:
        args = parser.parse_args(extras, namespace=parent)
    # global epsilon
    # epsilon = args.epsilon
    return args


def make_action_sampler(sampler, env, eps=0):
    # global epsilon
    if sampler == 'uniform':
        def sampler(state, n_children=1):
            return env.action_space.sample()
    elif sampler == 'delta_hedging':
        if eps is None:
            eps = 0.

        from envs.option_hedging import OptionHedging
        if not isinstance(env, OptionHedging):
            raise ValueError("Delta hedging sampler is only valid for OptionHedging environment")

        def sampler(state, n_children=1):
            delta = state[2]
            current_portfolio = state[3]
            assert 0 <= delta <= 1
            # low = max(0, delta - eps)
            # high = min(1, delta + eps)

            # bound = 1/3*(delta-current_portfolio)
            # low = min(delta, current_portfolio + bound)
            # high = max(delta, current_portfolio + bound)

            high = max(delta+eps, current_portfolio)
            high = min(1, high)
            low = min(delta-eps, current_portfolio)
            low = max(0, low)

            new_action = np.array([env.np_random.uniform(low=low, high=high)])
            # so we do delta as first choice or during rollouts or if current portfolio = delta
            if n_children==0 or eps==0 or current_portfolio==delta:
                new_action = np.array([delta])
            # else:
            #     print('delta',delta, 'action', new_action)

            return new_action
    elif sampler == 'delta_hedging_g':
        if eps is None:
            eps = 0.

        from envs.option_hedging import OptionHedging
        if not isinstance(env, OptionHedging):
            raise ValueError("Delta hedging sampler is only valid for OptionHedging environment")

        def sampler(state , n_children=1):
            delta = state[2]
            current_portfolio = state[3]
            assert 0 <= delta <= 1

            low = min(delta, current_portfolio)
            high = max(delta, current_portfolio)
            mean = 2/3*delta + 1/3*current_portfolio
            sigma = abs(delta-current_portfolio)/3
            new_action =  [np.clip(env.np_random.normal(loc=mean, scale=sigma), a_min=low, a_max=high)]

            # low = max(0, delta - 3 * eps)
            # high = min(1, delta + 3 * eps)
            # new_action =  [np.clip(env.np_random.normal(loc=delta, scale=eps), a_min=low, a_max=high)]
            # print("Epsilon:" + str(eps))
            if n_children == 0 or eps==0:
                new_action = [delta]
            return new_action
    else:
        raise ValueError("Action-sampler not implemented")
    return sampler


def make_rollout_policy(rollout, env, last_action):
    # global epsilon
    if rollout == 'uniform':
        def sampler(state):
            return env.action_space.sample()
    elif rollout == 'fixed_action':
        def sampler(state):
            return last_action
    elif rollout == 'zero':

        def sampler(state):
            return 1
    else:
        raise ValueError("Rollout policy not implemented")
    return sampler


def parse_mcts_params_az(args):
    mcts_params = dict(gamma=args['gamma'])
    mcts_params['depth_based_bias'] = args['depth_based_bias']
    mcts_params['alpha'] = args['alpha']
    mcts_params['sampler'] = args['action_sampler']
    if not args['stochastic']:
        mcts_params['variance'] = args['variance']
        mcts_params['ql'] = args['ql']
        mcts_params['alpha_lr'] = args['alpha_lr']
        mcts_params['beta_lr'] = args['beta_lr']

    return mcts_params