import json
import os
from datetime import datetime

from envs.race_strategy_event import RaceEnv
import numpy as np

from tqdm import trange
import copy

import scipy.stats

def mean_confidence_interval(data, confidence=0.95):
    a = 1.0 * np.array(data)
    n = len(a)
    m, se = np.mean(a), scipy.stats.sem(a)
    h = se * scipy.stats.t.ppf((1 + confidence) / 2., n-1)
    return m, h, m-h, m+h

MAX_P = [1]
PROB_1 = [0.95, 0.05]
PROB_2 = [0.95, 0.025, 0.025]
PROB_3 = [0.91, 0.03, 0.03, 0.03]
PROBS = {1: MAX_P, 2: PROB_1, 3: PROB_2, 4: PROB_3}

if __name__ == '__main__':

    today = datetime.now()
    timestamp = today.strftime('%Y-%m-%d_%H-%M')

    config = './envs/configs/race_strategy_event_env_config.json'

    policy_type = "default"

    default_policy = False
    vse_policy = False

    if policy_type == 'vse':
        vse_policy = True
        default_policy = False
    elif policy_type == 'default':
        default_policy = True
        vse_policy = False


    with open(config) as config_file:
        default_params = json.load(config_file)
        config_file.close()

    race_list = ['Monza_2018', 'Sochi_2017', 'Shanghai_2018', 'Spa_2017', 'Melbourne_2017', 'Suzuka_2015', 'Suzuka_2016', 'Spielberg_2017', 'SaoPaulo_2018', 'Catalunya_2017']

    for race in race_list:
        print("### {} ###".format(race))

        # Backup old config file
        os.rename(r'envs/configs/race_strategy_event_env_config.json',
                  r'envs/configs/race_strategy_event_env_config_backup.json')

        tokens = race.split('_')
        default_params['track'] = tokens[0]
        default_params['year'] = tokens[1]

        with open('envs/configs/race_strategy_event_env_config.json', 'w') as config_file:
            json.dump(default_params, config_file)
            config_file.close()

        env = RaceEnv(horizon=100, scale_reward=False, start_lap=8,
                      config_path='./envs/configs/race_strategy_event_env_config.json')

        rews = []

        for _ in trange(100):
            env.reset(quantile_strategies=False)
            # env.enable_search_mode()
            lap = 8
            step_counter = 0

            done = False
            cumulative = np.zeros(env.agents_number)
            while not done:
                agent = env.get_next_agent()
                if default_policy:
                    actions = env.get_default_strategy(agent)
                    # actions = env.get_available_actions(agent)
                    prob = PROBS[len(actions)]
                    action = np.random.choice(actions, p=prob)
                    step_counter += 1
                    # if action > 0:
                    #     print(lap, env.map_action_to_compound(action))

                if not (vse_policy or default_policy):
                    action = 0

                    # Catalunya 2017 true
                    if race == 'Catalunya_2017':
                        if lap == 14:
                            action = 2
                        elif lap == 37:
                            action = 1

                    #Australia 2017 true
                    elif race == 'Melbourne_2017':
                        if lap == 23:
                            action = env.map_compound_to_action("A3")

                    # Brazil 2018 true
                    elif race == 'SaoPaulo_2018':
                        if lap == 27:
                            action = env.map_compound_to_action("A3")
                        elif lap == 53:
                            action = env.map_compound_to_action("A5")

                    # Suzuka 2016 True
                    elif race == 'Suzuka_2016':
                        if lap == 12:
                            action = env.map_compound_to_action("A1")
                        elif lap == 34:
                            action = env.map_compound_to_action("A3")

                    # Suzuka 2015 true
                    elif race == 'Suzuka_2015':
                        if lap == 13:
                            action = env.map_compound_to_action("A1")
                        elif lap == 30:
                            action = env.map_compound_to_action("A1")

                    # Austria 2017 true
                    elif race == 'Spielberg_2017':
                        if lap == 34:
                            action = env.map_compound_to_action("A4")

                    # China 2018 true
                    elif race == 'Shanghai_2018':
                        if lap == 20:
                            action = env.map_compound_to_action("A3")

                    # Spa 2017 true
                    elif race == 'Spa_2017':
                        if lap == 13:
                            action = env.map_compound_to_action("A3")
                        elif lap == 29:
                            action = env.map_compound_to_action("A5")

                    # Sochi 2017 true
                    elif race == 'Sochi_2017':
                        if lap == 34:
                            action = env.map_compound_to_action("A4")

                    elif race == 'Monza_2018':
                        if lap == 1:
                            action = env.map_compound_to_action("A4")
                        elif lap == 29:
                            action = env.map_compound_to_action("A5")

                    else:
                        print("No true strategy for race", race)
                        exit()

                if vse_policy:
                    action = 0

                s, r, done, _ = env.partial_step(action, agent)
                # TODO state compression
                # sig = env.get_signature()
                # env.set_signature(sig)

                # print(env.used_compounds)
                # print(env._pit_counts)
                # env = copy.deepcopy(env)
                cumulative += r
                lap += 1
                if done:
                    rews.append(cumulative.tolist())
            env.save_results(policy_type + "/" + race +"/" + timestamp)
        # print(rews)
        mean_ci = mean_confidence_interval(rews)
        print("Mean and 95% ci: {} +- {}".format(mean_ci[0].squeeze(), mean_ci[1].squeeze()))
        rews = np.array(rews)

        save_location = "data/RaceStrategy-v2/{}_policy/results_unnorm_{}.npy".format(policy_type, race)
        np.save(save_location, rews)
        print()

    # Remove config file and restore backup
    os.remove(r'envs/configs/race_strategy_event_env_config.json')
    os.rename(r'envs/configs/race_strategy_event_env_config_backup.json',
              r'envs/configs/race_strategy_event_env_config.json')

