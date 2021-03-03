import gym
from gym import spaces
import numpy as np
import pandas as pd
import os
import errno
from scipy.stats import norm
from gym.utils import seeding
import matplotlib.pyplot as plt


def generate_hedging(**game_params):
    if game_params is None:
        game_params = {}
    return OptionHedging(**game_params)


class OptionHedging(gym.Env):
    """European Option environment
    """
    def __init__(self, csv_path=None, reward_type='abs', risk_aversion=0.05, horizon=60, fees=0., state_type='accounting', ppd=5, save_dir='',
                 log_actions=True, time_lag=0):
        # divide into cash flow formulation and accounting formulation

        ################################################################
        ##############      environment parameters     #################
        ################################################################
        self.ppd = ppd
        self._t = 0
        self.K = 100
        #If we want 60 days until expiry, we also have day 0, so add an extra day
        self.horizon = horizon
        self.reward_type = reward_type
        self.risk_aversion = risk_aversion
        self.transaction = float(fees)
        self.state_type = state_type

        #  file logging
        sd = self.seed()
        self.log_actions = log_actions
        if self.log_actions:
            try:
                os.makedirs(os.path.join(save_dir, "state_action"))
            except OSError as e:
                if e.errno != errno.EEXIST:
                    raise  # This was not a "directory exist" error..
            self.file_name = os.path.join(save_dir, 'state_action', str(sd[0]) + '.csv')
            # print('saving in ', self.file_name)
            text_file = open(self.file_name, 'w')
            s = 'u_p,o_p,d,c_p,ttm,r_d,a,r\n'
            if state_type=='cashflow':
                s = 'u_p,c_p,ttm,r_d,a,r\n'
            text_file.write(s)
            text_file.close()
        ################################################################
        ##############      model parameters     #################
        ################################################################

        self.r = 0
        self.sigma = 0.2

        ################################################################

        self.action_space = spaces.Box(low=np.array([0]), high=np.array([1]), dtype=np.float)

        # underlying price,  current portfolio, ttm,
        if self.state_type == 'cashflow':
            self.observation_space = spaces.Box(low=np.array([0., 0., 0.]), high=np.array([2, 1, 1]))

        # underlying price, option price, delta, current portfolio, ttm  - when hedging a portfolio,
        # you don't look at the value but at the greeks and the daily gain
        elif self.state_type == 'accounting':
            self.observation_space = spaces.Box(low=np.array([0., 0., 0., 0., 0.]), high=np.array([2, 2, 1, 1, 1]))

        # delta, current portfolio
        elif self.state_type == 'delta':
            self.observation_space = spaces.Box(low=np.array([0., 0.]), high=np.array([1, 1]))
        else:
            print("specify a state type!!")

        if csv_path:
            print('#################### loading dataset ##########################')
            csv_path = os.path.join(csv_path)
            self.data = pd.read_csv(csv_path, index_col=0)
            print('dataset name ', csv_path)


    def write_file(self, s_a):
        with open(self.file_name, 'a') as text_file:
            prices = ','.join(str(e) for e in s_a[:-1])
            toprint = prices + ',' + str(s_a[-1]) + '\n'
            text_file.write(toprint)

    def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def get_state(self):

        # underlying price,  current portfolio, ttm,
        if self.state_type == 'cashflow':
            state = [self.uprice, self.current_portfolio, self.ttm]

        # underlying price, option price, delta, current portfolio, ttm  - when hedging a portfolio,
        # you don't look at the value but at the greeks and the daily gain
        elif self.state_type == 'accounting':
            state = [self.uprice, self.oprice, self.delta, self.current_portfolio, self.ttm]

        # delta, current portfolio (multiple ttms and strikes) - when hedging a portfolio,
        # you don't look at the value but at the greeks and the daily gain
        elif self.state_type == 'delta':
            state = [self.delta, self.ttm]

        return state

    def get_GBM(self):
        bm = self.np_random.normal(0, 1)

        # sigma: percentage volatility
        # r: percentage drift
        dt = 1 / (365 * self.ppd)
        tmp_exp = self.r - 0.5 * self.sigma ** 2
        s = np.exp(tmp_exp * dt + self.sigma * bm * np.sqrt(dt))
        ret = (s-1)*self.uprice
        self.uprice = self.uprice*s

        return ret

    def get_BS(self):
        self.ttm = (self.horizon - self._t)/self.ppd
        if self.ttm<=0:
            ct = max(0, self.uprice - self.K)
            dt = 0
            if ct>0:
                dt = 1
        else:
            Dt = self.ttm/365
            d1 = 1 / (self.sigma * np.sqrt(Dt)) * (np.log(self.uprice / self.K) + (self.r + np.square(self.sigma) / 2) * Dt)
            d2 = d1 - self.sigma * np.sqrt(Dt)
            PV = self.K * np.exp(-self.r * Dt)
            ct = norm.cdf(d1) * self.uprice - norm.cdf(d2) * PV
            pt = PV - self.uprice + ct
            dt = norm.cdf(d1)
        return ct, dt

    def get_reward(self):

        mult = self.transaction
        new_ret = self.get_GBM()
        new_oprice, new_delta = self.get_BS()
        Doption = new_oprice - self.oprice

        pl_delta = Doption - new_ret * self.delta
        transaction_costs_delta = mult * (np.abs(self.delta_diff) + 0.01 * np.square(self.delta_diff))
        if self.state_type == 'cashflow':
            pl_delta = - new_ret * self.delta
            if self.ttm<=0:
                pl_delta = new_oprice + pl_delta
        pl_delta = pl_delta - transaction_costs_delta

        self.delta_diff = new_delta - self.delta
        self.delta = new_delta

        action_diff = self.current_portfolio - self.previous_portfolio
        pl_model = Doption - new_ret * self.current_portfolio

        if self.state_type == 'cashflow':
            pl_model = - new_ret * self.current_portfolio
            if self.ttm<=0:
                pl_model = new_oprice + pl_model
        transaction_costs = mult * (np.abs(action_diff) + 0.01 * np.square(action_diff))
        pl_model = pl_model - transaction_costs
        self.oprice = new_oprice

        if self.reward_type == 'abs':
            reward = -abs(pl_model)
            dreward = -abs(pl_delta)
        elif self.reward_type == 'min':
            reward = min(0, pl_model)
            dreward = min(0, pl_delta)
        elif self.reward_type == 'mv':
            reward = pl_model - self.risk_aversion * np.square(pl_model)
            dreward = pl_delta - self.risk_aversion * np.square(pl_model)

        elif self.reward_type == 'exp':
            c = self.risk_aversion
            reward = -np.exp(-c * pl_model+3)
            # const = -15 * np.log(10) / c
            # if pl_model > const:
            #     reward = -np.exp(-c * pl_model)
            # else:
            #     reward = -10 ** 15 + c * (10 ** 15) * (pl_model - const)
            dreward = -np.exp(-c * pl_delta+3)
        elif self.reward_type == 'var':
            reward = -np.square(pl_model)
            dreward = -np.square(pl_delta)

        else:
            reward = pl_model
            dreward = pl_delta

        return reward, dreward

    def step(self, action):
        self._t += 1
        self.previous_portfolio, self.current_portfolio = self.current_portfolio, action[0]
        reward, dreward = self.get_reward()


        if self._t >= self.horizon:
            terminal = True
        else:
            terminal = False

        if self.log_actions:
            # 'u_p, o_p, d, a, r, r_d'
            return self.get_state(), reward, terminal, {'save_path': self.file_name, 'r_d': dreward, 'delta': self.delta, 'oprice': self.oprice}
        else:
            return self.get_state(), reward, terminal, {}

    def reset(self):
        self._t = 0
        self.delta_diff = 0
        self.ttm = (self.horizon - self._t)/self.ppd
        self.uprice = self.K
        self.oprice, self.delta = self.get_BS()
        self.previous_portfolio = self.delta
        self.current_portfolio = self.delta

        self.done = False
        return self.get_state()

    def get_signature(self):
        sig = {'state': np.copy(self.get_state()),
               'p_port': self.previous_portfolio,
               't': self._t,
               'd_dif': self.delta_diff}
        if self.state_type == 'cashflow':
            sig = {'state': np.copy(self.get_state()),
                   'p_port': self.previous_portfolio,
                   't': self._t,
                   'd_dif': self.delta_diff,
                   'oprice': self.oprice,
                   'delta': self.delta}
        return sig

    def set_signature(self, sig):
        self._t = sig['t']
        self.delta_diff = sig['d_dif']
        self.previous_portfolio = sig['p_port']
        if self.state_type == 'cashflow':
            self.oprice = sig['oprice']
            self.delta = sig['delta']
            self.uprice, self.current_portfolio, self.ttm = sig['state'][:]

        # underlying price, option price, delta, current portfolio, ttm  - when hedging a portfolio,
        # you don't look at the value but at the greeks and the daily gain
        elif self.state_type == 'accounting':
            self.uprice, self.oprice, self.delta, self.current_portfolio, self.ttm = sig['state'][:]

        # delta, current portfolio (multiple ttms and strikes) - when hedging a portfolio,
        # you don't look at the value but at the greeks and the daily gain
        elif self.state_type == 'delta':
            self.delta, self.ttm = sig['state'][:]

if __name__ == '__main__':
    mdp = OptionHedging()
    s = mdp.reset()
    ret = 0
    uprice = [100]
    oprice = [s[1]]
    delta = [50]
    rewards = [0]
    a = 0.5
    for i in range(1,306):

        s, r, done, prices = mdp.step(a)
        # underlying price, option price, delta, current portfolio, ttm  - when hedging a portfolio,
        # you don't look at the value but at the greeks and the daily gain underlying price, currentportfolio, ttm

        uprice += [s[0]]
        oprice += [s[1]]
        delta += [s[2]*100]
        rewards += [r]
        mdp.set_signature(mdp.get_signature())
        ret += r
        if done:
            print("Return:", ret)
            s = mdp.reset()

    print(s)
    # plt.plot(delta)
    plt.plot(uprice)

    plt.show()
    plt.plot(oprice)
    plt.show()

    plt.plot(rewards)
    plt.show()