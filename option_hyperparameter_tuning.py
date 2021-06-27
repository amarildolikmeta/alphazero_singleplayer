import os, pickle
import numpy as np
from itertools import product

from agent import agent
from utils.parser_setup import setup_parser, parse_game_params, parse_alg_name
import time
results = []
base_dir = ''


def my_product(inp):
    return (dict(zip(inp.keys(), values)) for values in product(*inp.values()))


def objective(keywords, params):

    keywords['on_visits'] = params['on_visits']
    keywords['game_params']['reward_type'] = params['reward_type']
    keywords['game_params']['risk_aversion'] = params['risk_aversion'][0]
    keywords['game_params']['fees'] = params['fees'][0]
    # keywords['c'] = params['risk_aversion'][1]
    keywords['c']= params['fees'][1]
    keywords['max_ep_len'] = params['max_ep_length']
    keywords['game_params']['horizon'] = params['max_ep_length']

    if not keywords['game'] == 'OptionHedging':
        keywords['game_params']['data_name'] = params['data_name']

        keywords['out_dir'] = base_dir + str(params['data_name']) + '/' + str(params['reward_type']) + '/ra_' +str(
            params['risk_aversion'][0]) + '/v_' + str(params['on_visits'])  + '/f_' + str(params['fees'][0]) + '/'
    else:
        keywords['out_dir'] = base_dir + str(params['reward_type']) + '/ra_' +str(
            params['risk_aversion'][0]) + '/v_' + str(params['on_visits'])  + '/f_' + str(params['fees'][0]) + '/'

    print("Saving results in:" + keywords['out_dir'])
    if not os.path.exists(keywords['out_dir']):
        os.makedirs(keywords['out_dir'])

    np.random.seed()
    _, _, _, _, _, offline_scores = agent(**keywords)

    means = offline_scores[0][0]
    print("Mean return:", np.mean(means))
    print("Standard deviation:", np.std(means))
    results.append((params, np.mean(means), np.std(means), len(means)))

    return -np.mean(means)


if __name__ == '__main__':

    args = setup_parser()
    out_dir = ""
    # if not os.path.exists(out_dir):
    #     os.makedirs(out_dir)

    if not args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    game_params = parse_game_params(args)

    # Setup budget schedule parameters
    scheduler_params = None

    if args.budget_scheduler:
        assert args.min_budget < args.budget, "Minimum budget for the scheduler cannot be larger " \
                                              "than the overall budget"
        assert args.slope >= 1.0, "Slope lesser than 1 causes weird schedule function shapes"
        scheduler_params = {"slope": args.slope,
                            "min_budget": args.min_budget,
                            "mid": args.mid}
    alg = parse_alg_name(args)
    start_time = time.time()
    time_str = str(start_time)
    out_dir = "logs/option_opt/" +str(args.game) + '/' + str(time.time()) + '/'+ alg + str(args.budget) + "/"
    base_dir = out_dir
    keys = {"game": args.game,
            "n_ep": args.n_ep,
            "n_mcts": args.n_mcts,
            "max_ep_len": args.max_ep_len,
            "budget": args.budget,
            "lr": args.lr,
            "c": args.c,
            "gamma": args.gamma,
            "data_size": args.data_size,
            "batch_size": args.batch_size,
            "temp": args.temp,
            "n_hidden_layers": args.n_hidden_layers,
            "n_hidden_units": args.n_hidden_units,
            "stochastic": args.stochastic,
            "alpha": args.alpha,
            "numpy_dump_dir": out_dir,
            "visualize": args.visualize,
            "eval_freq": args.eval_freq,
            "eval_episodes": args.eval_episodes,
            "pre_process": None,
            "game_params": game_params,
            "n_epochs": args.n_epochs,
            "parallelize_evaluation": args.parallel,
            "mcts_only": args.mcts_only,
            "n_workers": args.n_workers,
            "use_sampler": args.use_sampler,
            "particles": args.particles,
            "variance": args.variance,
            "unbiased": args.unbiased,
            "biased": args.biased,
            "depth_based_bias": args.depth_based_bias,
            "max_workers": args.max_workers,
            "scheduler_params": scheduler_params,
            'out_dir': out_dir,
            'second_version': args.second_version,
            'third_version': args.third_version,
            'fixed_search_depth': args.fixed_search_depth,
            'search_depth': args.search_depth,
            'action_sampler': args.action_sampler,
            'on_visits': args.on_visits,
            'epsilon': args.epsilon,
            "rollout_policy": args.rollout_policy,
            "ql": args.ql,
            "alpha_lr": args.alpha_lr,
            "beta_lr": args.beta_lr,
            "rollout_depth": args.rollout_depth
    }

    if args.game=="OptionHedging":
        # common params
        on_visits = [True]
        reward_type = ['pl', 'var']

        # this depends on the size of the underlying, with ES1 @3700 should be 0.125
        fees = [[1, 0.09], [5, 0.5], [10, 0.5]]
        # fees = [[0.01, 0.02], [0.05, 0.02], [0.1, 0.02], [0.5, 0.05], [1, 0.09], [5, 0.5]]

        max_ep_length = [210]
        # risk_aversion = [[0.01, 0.05], [0.1, 0.09], [0.5, 0.1], [1, 0.2]]
        # [0.001, 0.009], già fatto con 231
        risk_aversion = [[0, 0]]
        param_list = []

        options = {"on_visits": on_visits, "reward_type": reward_type, "risk_aversion": risk_aversion, "fees": fees,
                   "max_ep_length": max_ep_length}
        param_list1 = list(my_product(options))
        param_list += param_list1

        for i, p in enumerate(param_list):
            objective(keywords=keys, params=p)
            if i % 10 == 0:
                print('done', i, '/', len(param_list))

    # remember to set mult correctly!!
    # TAN 0.2, ICLN 0.01, SX7E 0.05, SPX 0.25

    else:
        # common params
        on_visits = [True]
        reward_type = ['var']
        # ['abs', 'min', 'mv', 'exp', 'var', 'pl', 'delta_diff']
        #
        # ######################################### ICLN #######################################
        # fees = [[0.01, 0.02], [0.05, 0.02], [0.10, 0.02], [0.50, 0.05], [1.00, 0.09], [5.00, 0.5]]
        fees = [ [1.00, 0.09], [5.00, 0.5], [10.00, 0.6]]

        # risk_aversion = [[0.000001, 0.01], [0.000100, 0.01], [0.001000, 0.01], [0.010000, 0.01], [0.100000, 0.01], [0.500000, 0.01], [1.000000,0.01]]
        risk_aversion = [[0.000000, 0]]

        max_ep_length = [360]
        # data_name = ["ICLN22vol.csv", "ICLN23vol.csv", "ICLN24vol.csv", "ICLN25vol.csv"]
        data_name = ["ICLN23vol.csv"]

        param_list = []

        options = {"on_visits": on_visits,"reward_type": reward_type, "risk_aversion": risk_aversion, "fees": fees, "data_name" : data_name, "max_ep_length": max_ep_length}

        param_list1 = list(my_product(options))
        param_list += param_list1

        for i,p in enumerate(param_list):
            objective(keywords=keys, params=p)
            if i%10 == 0:
                print('done', i, '/', len(param_list))

        ######################################### SX7E #######################################
        # fees = [[0.01, 0.02], [0.05, 0.02], [0.10, 0.02], [0.5, 0.05], [1.00, 0.09], [5.00, 0.5]]
        fees = [[1.00, 0.09], [5.00, 0.5], [10.00, 0.6]]

        # risk_aversion = [[0.000001, 0.01],[0.000100, 0.01],[0.001000, 0.01], [0.010000, 0.01], [0.100000, 0.01], [0.500000, 0.01], [1.000000, 0.01]]
        risk_aversion = [[0.00000, 0]]

        max_ep_length = [552]
        data_name = ["SX7E89vol.csv", "SX7E90vol.csv", "SX7E91vol.csv", "SX7E92vol.csv"]

        param_list = []

        options = {"on_visits": on_visits,"reward_type": reward_type, "risk_aversion": risk_aversion, "fees": fees, "data_name" : data_name, "max_ep_length": max_ep_length}

        param_list1 = list(my_product(options))
        param_list += param_list1

        for i, p in enumerate(param_list):
            objective(keywords=keys, params=p)
            if i % 10 == 0:
                print('done', i, '/', len(param_list))

        ######################################### SPXC #######################################
        # fees = [[0.05, 0.1], [0.1, 0.1], [0.5, 0.1], [1, 0.5], [1.5, 0.9], [2,1]]
        # max_ep_length = [231]
        # data_name = ["SPXC3700vol.csv", "SPXC3800vol.csv", "SPXC3900vol.csv"]
        # # risk_aversion = [[0.000001, 0.1],[0.0001, 0.1], [0.001, 0.1], [0.01, 0.1], [0.1, 0.1], [0.5, 0.1], [1, 0.1]]
        # risk_aversion = [[0, 0]]
        #
        # param_list = []
        # options = {"on_visits": on_visits,"reward_type": reward_type, "risk_aversion": risk_aversion, "fees": fees, "data_name" : data_name, "max_ep_length": max_ep_length}
        #
        # param_list1 = list(my_product(options))
        # param_list += param_list1
        #
        # for i, p in enumerate(param_list):
        #     objective(keywords=keys, params=p)
        #     if i % 10 == 0:
        #         print('done', i, '/', len(param_list))
        #
        ######################################### TAN #######################################
        # fees = [[0.01, 0.02], [0.05, 0.02], [0.1, 0.02], [0.5, 0.05], [1, 0.09], [5, 0.5]]
        # max_ep_length = [70]
        # data_name = ["TAN88vol.csv", "TAN89vol.csv", "TAN91vol.csv", "TAN92vol.csv"]
        # # risk_aversion = [[0.000001, 0.01], [0.0001, 0.01], [0.001,0.01], [0.01,0.01], [0.1,0.01], [0.5,0.01], [1,0.01] ]
        # risk_aversion = [[0, 0.]]
        # param_list = []
        #
        # options = {"on_visits": on_visits,"reward_type": reward_type, "risk_aversion": risk_aversion, "fees": fees, "data_name" : data_name, "max_ep_length": max_ep_length}
        # param_list1 = list(my_product(options))
        # param_list += param_list1
        #
        # for i,p in enumerate(param_list):
        #     objective(keywords=keys, params=p)
        #     if i%10 == 0:
        #         print('done', i, '/', len(param_list))