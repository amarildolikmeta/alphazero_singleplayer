import numpy as np
from mdp import random_mdp
from matplotlib import pyplot
import time
from rl.make_game import make_game
from utils.parser_setup import setup_parser, parse_game_params


def generate_mdp(num_states, num_actions, game=None, game_params=None):
    if game is not None:
        mdp = make_game(game, game_params=game_params)
        return mdp
    mdp = random_mdp(n_states=num_states, n_actions=num_actions)
    for s in range(num_states):
        good_action = np.random.choice(num_actions)
        for a in range(num_actions):
            mdp.P[s, a, :] = mdp.P[s, good_action, :]
    mdp.reset()
    return mdp


def make_factored_mdp(mdp):
    n_states = mdp.P.shape[0]
    n_actions = mdp.P.shape[1]
    n_factored_states = n_states * n_actions
    P = np.zeros((n_factored_states, n_actions, n_factored_states)

    for a in range(n_actions):
        P[:, a, n_states:]


if __name__ == '__main__':
    args = setup_parser()
    game_params = parse_game_params(args)
    action_length = 10
    num_actions = 3
    num_states = 10
    gamma = 1.
    alpha = 0.9
    num_deterministic = 7
    if args.estimate_env:
        game = args.game
    else:
        game = None
    mdp = generate_mdp(num_states, num_actions, game=game, game_params=game_params)
    num_actions = mdp.P.shape[1]
    action_sequence = np.random.choice(num_actions, size=action_length)
    s = mdp.reset()

    estimator = Estimator(mdp, action_sequence, gamma=gamma)
    n = 200
    budget = args.budget
    bins = 50
    samples = n
    num_experiments = n

    fig, ax = pyplot.subplots()

    # ax.set_xlim([0, 100])
    print("Doing " + str(n) + " MC estimations with " + str(budget) + " budget")
    start = time.time()
    estimations_mc = estimator.run_monte_carlo_estimation(n, budget)
    end = time.time()
    print("Time Elapsed:" + str(end - start))


    # sns.distplot(estimations_mc, ax=ax, kde=True, label='MC', color='c')
    #
    print("Doing " + str(n) + " Particle BH estimations with " + str(budget) + " budget")
    start = time.time()
    estimations_particle_bh = estimator.run_particle_estimation(n, budget)
    end = time.time()
    print("Time Elapsed:" + str(end - start))

    true_mean_samples = 20000
    estimations_mc_true = estimator.run_monte_carlo_estimation(true_mean_samples, 10)
    true_mean = np.mean(estimations_mc_true, axis=0)
    # mean_mc = np.mean(estimations_mc, axis=0)
    # std_hat_mc = np.std(estimations_mc, ddof=1, axis=0)
    error_mc = ((true_mean - np.array(estimations_mc)) ** 2).mean(axis=0)
    error_std_mc = ((true_mean - np.array(estimations_mc)) ** 2).std(axis=0)
    xs = list(range(action_length))
    ax.plot(xs, error_mc, label='error mc')
    lower_mc = error_mc - 2 * error_std_mc / np.sqrt(num_experiments)
    upper_mc = error_mc + 2 * error_std_mc / np.sqrt(num_experiments)
    pyplot.fill_between(xs, lower_mc, upper_mc, alpha=0.2, color='c')

    # mean_bh = np.mean(estimations_particle_bh, axis=0)
    # std_hat_bh = np.std(estimations_particle_bh, ddof=1, axis=0)
    error_bh = ((true_mean - np.array(estimations_particle_bh)) ** 2).mean(axis=0)
    error_std_bh = ((true_mean - np.array(estimations_particle_bh)) ** 2).std(axis=0)
    ax.plot(xs, error_bh, label='error bh')
    lower_bh = error_bh - 2 * error_std_bh / np.sqrt(num_experiments)
    upper_bh = error_bh + 2 * error_std_bh / np.sqrt(num_experiments)
    pyplot.fill_between(xs, lower_bh, upper_bh, alpha=0.2, color='purple')
    ax.set_xlabel("Depth")
    ax.set_ylabel("Error")
    pyplot.legend()
    pyplot.show()


    mean_mc = np.array(estimations_mc).mean(axis=0)
    mean_bh = np.array(estimations_particle_bh).mean(axis=0)
    std_mc = np.array(estimations_mc).std(axis=0)
    std_bh = np.array(estimations_particle_bh).std(axis=0)
    pyplot.plot(true_mean, label='true mean')
    pyplot.plot(mean_mc, label='mc mean')
    pyplot.plot(mean_bh, label='particle  mean')
    pyplot.title(args.game)
    pyplot.legend()
    pyplot.show()

    pyplot.plot((mean_mc - true_mean) ** 2, label='bias_mc squared')
    pyplot.plot((mean_bh - true_mean) ** 2, label='bias_particle squared')
    # pyplot.legend()
    # pyplot.show()

    pyplot.plot(std_mc ** 2, label='variance mc')
    pyplot.plot(std_bh ** 2, label='variance particle')
    pyplot.legend()
    pyplot.show()

    print()