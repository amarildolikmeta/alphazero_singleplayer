import gym
import numpy as np
from gym import spaces
from gym.utils import seeding
from gym import register
import time
import errno
import os
from statsmodels.tsa.arima_process import arma_generate_sample


def generate_trade(**game_params):
    if game_params is None:
        game_params = {}
    return Trade(**game_params)


class Trade(gym.Env):
    def __init__(self, fees=0.001, time_lag=60, horizon=20, log_actions=True, save_dir='', model_name="gbm", ret_state=True):
        # price history, previous portfolio, time
        observation_low = np.concatenate([np.full(time_lag, -1), [-1.0]])
        observation_high = np.concatenate([np.full(time_lag, +1), [+1.0]])
        self.observation_space = spaces.Box(low=observation_low, high=observation_high)
        self.action_space = spaces.Discrete(n=3)

        # Internals
        self.previous_portfolio = 0
        self.current_portfolio = 0
        self.time_lag = time_lag
        self.horizon = horizon
        self.ret_window = np.asarray([0]*self.time_lag)
        self.fees = fees
        self.current_datetime = 0
        # self.actions = []
        # self.current_ret = [0]
        self.process = model_name
        if self.process == 'arma':
            self.ARMA_vec = []
        elif self.process == 'gbm':
            self.model = [0,0.2]
            # self.model = [-0.000055, 0.00011]
        #     equivalent to annual sigma = 20% and 0 drift
        elif self.process == 'vasicek':
            self.model = [10, 100, 1]
        self._t = 0
        self.ret_state=ret_state
        if self.ret_state:
            print("using returns in state, with a " + self.process + " process and fees of " + str(self.fees))
        else:
            print("using prices in state, with a " + self.process + " process and fees of " + str(self.fees))
        self.initial_price=100

        # start logging file
        sd = self.seed()
        self.log_actions = log_actions
        if self.log_actions:
            try:
                os.makedirs(os.path.join(save_dir, "state_action"))
            except OSError as e:
                if e.errno != errno.EEXIST:
                    raise  # This was not a "directory exist" error..
            self.file_name = os.path.join(save_dir, 'state_action', str(sd[0]))
            # if
            # self.file_name = os.path.join(save_dir, 'state_action', str(sd[0]) + '.csv')
            # text_file = open(self.file_name, 'w')
            # s = 't,'
            # for j in range(time_lag):
            #     s += 'p' + str(j) + ','
            # s += 'a,r\n'
            # text_file.write(s)
            # text_file.close()

            # print('\n writing actions in ' + self.file_name)

            # reset action file
        # self.reset()

    def write_file(self, s_a):
        with open(self.file_name, 'a') as text_file:
                prices = ','.join(str(e) for e in s_a[:-1])
                toprint = prices+','+str(s_a[-1])+'\n'
                text_file.write(toprint)

    def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def get_state(self):
        return np.append(self.ret_window, self.current_portfolio)

    def get_reward(self):
        if self.process == 'gbm':
            new_ret = self.gbm()
        elif self.process == 'vasicek':
            new_ret = self.vasicek()
        elif self.process == 'arma':
            new_ret = self.ARMA()
        else:
            print('select an implemented process')

        pl = self.current_portfolio * new_ret - \
                abs(self.current_portfolio - self.previous_portfolio) * self.fees

        # transform with logistic in [0,1] for algorithm
        # pl = 1/(1+np.exp(-4*pl))
        ############### notice we are multiplying reward by 1000!!! #####################
        return pl*10

    def gbm(self):
        bm = self.np_random.normal(0, 1)
        dt = 1/365

        # m_hat = self.model[0]
        # v_hat = self.model[1]
        # s = np.exp(m_hat + np.sqrt(v_hat) * bm)

        # sigma: percentage volatility
        # r: percentage drift

        r = self.model[0]
        sigma = self.model[1]
        tmp_exp = r - 0.5 * sigma ** 2
        s = np.exp(tmp_exp * dt + sigma * bm * np.sqrt(dt))
        # we are not considering anymore returns but price diffs
        s_ret = (s - 1)*self.rates
        self.rates = s*self.rates

        if self.ret_state:
            self.ret_window = np.append(self.ret_window[1:], s_ret.tolist())
        else:
            self.ret_window = np.append(self.ret_window[1:], self.rates.tolist())

        return s_ret

    def vasicek(self):
        # theta: long term mean
        # alpha: reversion speed
        # sigma: instantaneous volatility

        alpha = self.model[0]
        theta = self.model[1]
        sigma = self.model[2]

        # dt = 1 / self.horizon
        dt = 1/365
        bm = self.np_random.normal(0, 1)
        dr = alpha * (theta - self.rates) * dt + sigma * bm * np.sqrt(dt)
        # we are not considering anymore returns but price diffs
        s_ret = dr
        self.rates = self.rates + dr

        if self.ret_state:
            self.ret_window = np.append(self.ret_window[1:], s_ret.tolist())
        else:
            self.ret_window = np.append(self.ret_window[1:], self.rates.tolist())
        return s_ret

    def ARMA(self):
        # parameters taken from fitting to SP500, see test2
        # scale gives noise variance
        dr = self.ARMA_vec[self._t]
        s_ret = dr/self.rates
        self.rates = self.rates + dr
        self.ret_window = np.append(self.ret_window[1:],s_ret)

        return s_ret

    def step(self, action):
        if self._t >= self.horizon:
            return self.get_state(), 0, True, {}
        try:
            action = int(action) - 1
        except:
            print("What")
        self.previous_portfolio, self.current_portfolio = self.current_portfolio, action
        # if self.log_actions == True:
        #     self.write_file(self.get_state())

        reward = self.get_reward()
        self._t += 1
        if self._t >= self.horizon:
            terminal = True
        else:
            terminal = False
        if self.log_actions:
            return self.get_state(), reward, terminal, {'save_path': self.file_name,
                                                        'initial_price': self.initial_price,
                                                        'date': self.current_datetime}
        else:
            return self.get_state(), reward, terminal, {}

    def reset(self):
        self._t = 0

        if self.process == 'arma':
            arparams = np.array([0.10034001, -0.18860634, -0.82178623])
            maparams = np.array([-0.09202774, 0.13069337, 0.94766374, -0.06252217, 0.05726013])
            ar = np.r_[1, -arparams]
            ma = np.r_[1, maparams]
            self.ARMA_vec = arma_generate_sample(ar, ma, self.horizon, distrvs=self.np_random.normal, scale=1)

        self.previous_portfolio = 0
        self.current_portfolio = 0
        self.rates = self.initial_price
        self.ret_window = [0] * self.time_lag
        if not self.ret_state:
            self.ret_window = np.append(self.ret_window[1:], self.rates)

        self.done = False
        return self.get_state()

    def get_signature(self):
        sig = {'state': np.copy(self.get_state()),
               't': self._t}
        return sig

    def set_signature(self, sig):
        self.current_portfolio = sig['state'][-1]
        self.ret_window = sig['state'][:-1]
        self._t = sig['t']

register(
    id='Trading-v0',
    entry_point='envs.trading:Trade'
)

if __name__ == '__main__':
    from random import randint

    t0 = time.time()
    horizon = 300
    mdp = Trade(model_name='vasicek', fees=0.001, horizon=300)
    # mdp.process = 'vasicek'
    s = mdp.reset()
    ep_ret = 0
    n = 1000
    total_ret = []
    for i in range(1, horizon*n):
        ft0 = time.time()
        a = randint(0, 2)
        s, r, done, prices = mdp.step(a)
        # print("Reward:" + str(r) + " State:" + str(s) )
        mdp.set_signature(mdp.get_signature())
        ep_ret += r
        # print(prices)
        if done:
            #print("Return:", ep_ret)
            total_ret += [ep_ret]
            rt0 = time.time()
            s = mdp.reset()
            ep_ret = 0
            # print(s)
    t1 = time.time()
    print("time is ", t1-t0)
    print('average return' , np.average(total_ret))
    print('std ', np.std(total_ret))
    print('CI +- ', np.std(total_ret) / np.sqrt(n))