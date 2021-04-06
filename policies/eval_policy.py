import numpy as np
import time
import multiprocessing
from tqdm import trange
import copy
from utils import plotter
import os
USE_TQDM = True


def parallelize_eval_policy(wrapper, n_episodes=100, add_terminal=False, verbose=True, interactive=False,
                            max_len=200, max_workers=12, out_dir=None, fixed_search_depth=False,
                            search_depth=30, rollout_depth=-1):
    rewards_per_timestep = []
    ep_lengths = []
    action_counts = []

    # Run the evaluation on multiple threads
    start = time.time()
    n_workers = min(n_episodes, multiprocessing.cpu_count())
    n_workers = min(n_workers, max_workers)

    if out_dir is not None:
        if not os.path.exists(out_dir):
            os.makedirs(out_dir)
        res = []
    iterations = max(n_episodes // n_workers, 1)
    remainder = n_episodes % n_workers if n_workers < n_episodes else 0

    for it in range(iterations):
        p = multiprocessing.Pool(n_workers)
        results = p.starmap(evaluate, [(add_terminal, copy.deepcopy(wrapper), i, interactive, max_len,
                                        fixed_search_depth, search_depth, rollout_depth, verbose) for i in
                                   range(n_workers)])
        print("Time to perform evaluation episodes:", time.time() - start, "s")

        # Unpack results
        for r in results:
            rewards_per_timestep.append(np.array(r[0]))
            ep_lengths.append(np.array(r[1]))
            action_counts.append(r[2])
            if out_dir is not None:
                res.append(np.sum(r[0]))
                np.save(out_dir + '/results.npy', res)
        # p.join()
        p.close()
    if remainder > 0:
        p = multiprocessing.Pool(remainder)
        results = p.starmap(evaluate, [(add_terminal, copy.deepcopy(wrapper), i, interactive, max_len,
                                        fixed_search_depth, search_depth, rollout_depth, verbose) for i in
                                       range(remainder)])
        print("Time to perform evaluation episodes:", time.time() - start, "s")

        # Unpack results
        for r in results:
            rewards_per_timestep.append(np.array(r[0]))
            ep_lengths.append(np.array(r[1]))
            action_counts.append(r[2])
            if out_dir is not None:
                res.append(np.sum(r[0]))
                np.save(out_dir + '/results.npy', res)
        # p.join()
        p.close()

    total_rewards = [np.sum(rew) for rew in rewards_per_timestep]
    avg = np.mean(total_rewards)
    std = np.std(total_rewards)
    if verbose or True:
        print("Average Return = {0} +- {1}".format(avg, std))
    wrapper.reset()
    return total_rewards, rewards_per_timestep, ep_lengths, action_counts


def eval_policy(wrapper, n_episodes=100, add_terminal=False, verbose=True, interactive=False, max_len=200,
                visualize=False, out_dir=None, render=False, fixed_search_depth=False, search_depth=30,
                rollout_depth=-1):
    rewards_per_timestep = []
    ep_lengths = []
    action_counts = []
    if out_dir is not None:
        if not os.path.exists(out_dir):
            os.makedirs(out_dir)
        res = []
    for i in trange(n_episodes) if USE_TQDM else range(n_episodes):
        if not USE_TQDM:
            print('Evaluated ' + str(i) + ' of ' + str(n_episodes), end='\r')

        rew, t, count = evaluate(add_terminal, wrapper, i, interactive, max_len, fixed_search_depth, search_depth,
                                 rollout_depth, verbose, visualize=visualize,  render=render)
        rewards_per_timestep.append(np.array(rew))
        if out_dir is not None:
            res.append(np.sum(rew))
            np.save(out_dir + '/results.npy', res)
        ep_lengths.append(t)
        action_counts.append(count)

    total_rewards = [np.sum(rew) for rew in rewards_per_timestep]
    avg = np.mean(total_rewards)
    std = np.std(total_rewards)
    if verbose or True:
        print("Average Return = {0} +- {1}".format(avg, std))
    wrapper.reset()
    return total_rewards, rewards_per_timestep, ep_lengths, action_counts


def evaluate(add_terminal, wrapper, i, interactive, max_len, fixed_search_depth, search_depth, rollout_depth,
             verbose, visualize=False, render=False):

    action_counter = 0
    n_agents = wrapper.agents_count
    start = time.time()
    s = wrapper.reset()
    t = 0
    rew = []
    ninf={}
    inf = {}
    while t//n_agents <= max_len:
        s = np.concatenate([s, [0]]) if add_terminal else s
        depth = max_len - t
        if fixed_search_depth:
            depth = search_depth
        a = wrapper.pi_wrapper(s, t, depth, rollout_depth=rollout_depth)
        # print("Step  " + str(t + 1))
        # Check if the action is a pit_stop
        if hasattr(wrapper.get_mcts(), 'num_resamplings'):
            num_resamplings = wrapper.get_mcts().num_resamplings
            action_counter += num_resamplings
        elif a == 0:
            action_counter += 1

        ns, r, done, inf = wrapper.step(a)
        if a == 1 and r > 1e-5:
            print("What")
        # saving real steps for trading and option hedging envs
        if "save_path" in inf:
            save_path = inf['save_path']
            if bool(save_path):
                with open(save_path, 'a') as text_file:
                    if "return" in inf:
                        prices = str(inf['return'][0])
                    elif "r_d" in inf:
                        # option hedging env
                        prices = ','.join(str(e) for e in s)
                        prices = prices + ',' + str(inf['r_d'])
                        toprint = prices+','+str(a[0])+','+str(r)+'\n'
                    else:
                        # trading env
                        prices = ','.join(str(e) for e in ns[:-1])
                        toprint = str(inf['date']) + ',' + prices+','+str(a-1)+','+str(r)+'\n'
                    text_file.write(toprint)

        if visualize:
            wrapper.visualize()
        if render:
            wrapper.render()

        s = ns
        if interactive:
            print("Reward=%f" % r)
            input()
        rew.append(r)
        t += 1
        if done:
            break
        else:
            wrapper.forward(a, s, r)
    if "save_path" in inf:
        if "initial_price" in inf:
            initial_price = inf['initial_price']
        else:
            initial_price = False
        plotter.data_p(inf['save_path'], initial_price)

    if verbose:
        print("Episode {0}: Return = {1}, Duration = {2}, Time = {3} s".format(i, rew, t, time.time() - start))

    # signature = wrapper.get_env().index_to_box(wrapper.get_env().get_signature()['state'])
    if hasattr(wrapper.get_mcts(), 'num_resamplings'):
        action_counter /= t
    return rew, t, action_counter
