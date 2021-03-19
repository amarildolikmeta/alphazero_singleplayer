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
    keywords['game_params']['risk_aversion'] = params['risk_aversion']
    keywords['game_params']['fees'] = params['fees']

    keywords['out_dir'] = base_dir + str(params['reward_type']) + '/ra_' +str(
        params['risk_aversion']) + '/v_' + str(params['on_visits'])  + '/f_' + str(params['fees']) + '/'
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
            "rollout_policy": args.rollout_policy
    }

    # common params
    on_visits = [False, True]
    # this depends on the size of the underlying, with ES1 @3700 should be 0.125
    fees = [2]
    param_list = []
    # exp params
    # reward_type = ['exp']
    # risk_aversion = [20, 40]
    # options = {"on_visits": on_visits,"reward_type": reward_type, "risk_aversion": risk_aversion, "fees": fees}
    # param_list += list(my_product(options))

    # mean variance parms
    reward_type = ['mv']
    risk_aversion = [0.0005 ,0.001, 0.005, 0.1, 0.5]
    options = {"on_visits": on_visits,"reward_type": reward_type, "risk_aversion": risk_aversion, "fees": fees}
    param_list1 = list(my_product(options))
    param_list += param_list1

    # abs, var, min params
    # reward_type = ['abs', 'var', 'min']
    # risk_aversion = [0]
    # options = {"on_visits": on_visits, "reward_type": reward_type, "risk_aversion": risk_aversion, "fees": fees}
    # param_list2 = list(my_product(options))
    # param_list += param_list2

    # If a DB is available allocate accordingly the Trials object
    for i,p in enumerate(param_list):
        objective(keywords=keys, params=p)
        if i%10 == 0:
            print('done', i, '/', len(param_list))


