from scipy.signal import lfilter
import numpy as np
from collections import deque
from os import urandom
from utils import plotter

def run_random_policy(env_maker, seed, args, n_episodes=100, env=None):
    if env is None:
        env = env_maker()
    # Random seed per process
    np.random.seed(seed)
    gamma, K_goals = args
    memories = deque()
    for i in range(n_episodes):
        S, done = env.reset()
        experiences = []
        states_buffer = []
        ep_rewards = []
        while not done:
            action = np.random.randint(env.n_actions)
            S_, reward, done, info = env.step(action)
            P = np.zeros(env.n_actions)
            P[action] = 1.
            experiences.append((S, P))
            ep_rewards.append(reward)
            states_buffer.append((S_, None))  # STD_HER
            S = S_
        r = ep_rewards[::-1]
        a = [1, -gamma]
        b = [1]
        y = lfilter(b, a, x=r) # Discounted rewards (reversed)
        values = y[::-1]
        memories.extend([(S, P, v) for (S, P), v in zip(experiences, values)])

        """
        Apply HER by sampling k targets from visited states. No Tree reweight
        """
        HER_memories = her_posterior(env=env, k=K_goals, experiences=experiences, gamma=gamma,
                                     states_buffer=states_buffer)
        memories.extend(HER_memories)
    return memories


def her_posterior_future(env, k, states_buffer, experiences, gamma):
    """
    Apply HER by sampling k targets from future states. No Tree reweight
    """

    HER_memories = []

    for i, _ in enumerate(states_buffer[:-1]):

        future_states = states_buffer[i:]
        oldS, P = experiences[i]
        len_future_states = len(future_states)

        n_goals = min(k, len_future_states)

        idxs = np.random.choice(len_future_states, size=n_goals, replace=False)
        future_states = np.asarray(future_states)
        new_goals = future_states[idxs]

        for new_goal, _ in new_goals:

            tmp_states = []
            tmp_rewards = []

            for S, _ in future_states:

                tmp_states.append(env.current_state_to_S(S["current_state"], new_goal["current_state"]))
                new_reward, info = env.get_reward(S["current_state"], new_goal["current_state"], evaluate=True)
                tmp_rewards.append(new_reward)

                if info['solved']:
                    break  # Maybe it exists a solution before the end of the episode

            # Compute new values
            r = tmp_rewards[::-1]
            a = [1, -gamma]
            b = [1]
            y = lfilter(b, a, x=r)  # Discounted rewards (reversed)
            new_values = y[::-1]

            # Save just the first step
            HER_memories.append((tmp_states[0], P, new_values[0]))
    return HER_memories


def her_posterior(env, k, states_buffer, experiences, gamma):
    """
    Apply HER by sampling k targets from visited states. No Tree reweight
    """
    n_goals = min(k, len(states_buffer))
    if n_goals == 1:
        new_goals = [states_buffer[-1]]
    else:
        idxs = np.random.choice(len(states_buffer), size=n_goals, replace=False)
        states_buffer = np.asarray(states_buffer)
        new_goals = states_buffer[idxs]
    HER_memories = []
    for new_goal, _ in new_goals:
        new_states = []
        new_rewards = []
        for S, _ in states_buffer:
            new_states.append(env.current_state_to_S(S["current_state"], new_goal["current_state"]))
            new_reward, info = env.get_reward(S["current_state"], new_goal["current_state"], evaluate=True)
            new_rewards.append(new_reward)
            if info['solved']:
                break  # Maybe it exists a solution before the end of the episode

        # Compute new values
        r = new_rewards[::-1]
        a = [1, -gamma]
        b = [1]
        y = lfilter(b, a, x=r)  # Discounted rewards (reversed)
        new_values = y[::-1]
        HER_memories += [(S, P, v) for S, (oldS, P), v in zip(new_states, experiences, new_values)]
    return HER_memories


def run_episodes(mcts_maker, env_maker, weights, seed, args, n_episodes=1, tree=None, HER_prob=1):
    """
    Does not depend on the number of players (single-player == two-players)
    NOTE: Non è importante la reward qui. Anzi, non conta nulla se non lo stato
          finale a cui arrivi. Per questo è "naturale" un env che restituisce None
          se non sono arrivato alla fine dell'episodio.
    """
    # Random seed per process
    np.random.seed(seed)
    env = env_maker()
    if tree is None:
        mcts = mcts_maker(env)
    else:
        mcts = tree

    memories = deque()
    training_tree = mcts
    training_tree.set_brain_weights(weights, args)
    depth_amcts = args["n_mcts"]

    HER_type = args["HER"]
    if HER_type != "None":
        if np.random.rand() > HER_prob:
            HER_type = "None"

    for i in range(n_episodes):
        training_tree.reset()
        experiences = []
        if HER_type == "Posterior" or HER_type == "PosteriorFuture":
            states_buffer = []
        done = False
        ep_rewards = []
        t = 0
        S = env.reset()
        while not done:
            greedy = t >= 5
            training_tree.search(n_mcts=depth_amcts, c=args['c'], Env=env, mcts_env=None, add_noise=args['add_noise'])
            _, pi, V = training_tree.return_results(args['temp'], on_visits=True, greedy=greedy)
            # training_tree.visualize()
            action = np.random.choice(len(pi), p=pi)
            if HER_type == "Posterior" or HER_type == "PosteriorFuture":
                states_buffer.append((S, action))  # STD_HER
            P = pi
            S_, reward, done, info = env.step(action)
            t += 1
            # print("Finished Step:", t)
            experiences.append((S, P))
            ep_rewards.append(reward)

            training_tree.forward(action, S_, reward)
            S = S_
            if (HER_type == "Posterior" or HER_type == "PosteriorFuture") and done:
                states_buffer.append((S_, None))  # STD_HER

        r = ep_rewards[::-1]
        a = [1, -args['gamma']]
        b = [1]
        y = lfilter(b, a, x=r)  # Discounted rewards (reversed)
        values = y[::-1]

        memories.extend([(S, P, v) for (S, P), v in zip(experiences, values)])
        if HER_type == "Posterior":
            HER_memories = her_posterior(env=env, states_buffer=states_buffer, k=training_tree.args["k"],
                                         gamma=training_tree.gamma, experiences=experiences)
            memories.extend(HER_memories)
        if HER_type == "PosteriorFuture":
            HER_memories = her_posterior_future(env=env, states_buffer=states_buffer, k=training_tree.args["k"],
                                         gamma=training_tree.gamma, experiences=experiences)
            memories.extend(HER_memories)
    return memories


def my_argmax(listy):
        """
        It works like numpy.argmax but it returns a random index if multiple max are found
        """
        occurencies = np.argwhere(listy == np.amax(listy))
        return occurencies[np.random.randint(0, len(occurencies))][0]


def test_model(epoch_print, env, training_tree, weights, args, n_episodes=1):
    # Random seed per process
    np.random.seed(int.from_bytes(urandom(4), byteorder='little'))
    training_tree.set_brain_weights(weights, args)
    results = []
    for i in range(n_episodes):
        file_name = None
        training_tree.reset()
        env.reset()
        done = False
        info = {"return": 0,
                "length": 0}
        depth_amcts = args["n_mcts"]
        t = 0
        while not done:
            # print("INIZIO:")
            greedy = True
            training_tree.search(n_mcts=depth_amcts, c=args['c'], Env=env, mcts_env=None)
            _, pi, V = training_tree.return_results(args['temp'], on_visits=True, greedy=greedy)
            action = np.random.choice(len(pi), p=pi)
            # action = my_argmax(pi)
            S_, reward, done, ep_info = env.step(action)
            training_tree.forward(action, S_, reward)
            t += 1
            info["length"] += 1
            info["return"] += reward
            if "distance" in ep_info:
                info["distance"] = ep_info["distance"]

            # for trading env, create another results file
            if "save_path" in ep_info:
                save_path = ep_info['save_path']
                if bool(save_path):
                    if file_name==None:
                    #     create file
                        import os
                        file_name = os.path.join(save_path + '_epoch_' + str(epoch_print)+ '_episode_' + str(i) + "_" '.csv')
                        text_file = open(file_name, 'w')
                        s = 't,'
                        for j in range(env.time_lag):
                            s += 'p' + str(j) + ','
                        s += 'a,r\n'
                        text_file.write(s)
                        text_file.close()

                    with open(file_name, 'a') as text_file:
                        # trading env
                        prices = ','.join(str(e) for e in S_[:-1])
                        toprint = str(ep_info['date']) + ',' + prices + ',' + str(action - 1) + ',' + str(reward) + '\n'
                        text_file.write(toprint)
                        text_file.close()
        results.append(info)

        # for trading env, plot results
        if "save_path" in ep_info:
            if "initial_price" in ep_info:
                initial_price = ep_info['initial_price']
            else:
                initial_price = False
            plotter.data_p(file_name, initial_price)

    return results
