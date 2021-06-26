import numpy as np
import time
from envs.option_hedging import OptionHedging
import pandas as pd
import copy
import os
from trading_paper import SDE_calibrations


def generate_hedging_sim(**game_params):
    if game_params is None:
        game_params = {}
    return Optionsim(**game_params)


class Optionsim(OptionHedging):

    def __init__(self, data_name='SPXC3800vol.csv', reward_type='abs', risk_aversion=5, horizon=210, fees=0., state_type='accounting', ppd=8, save_dir='',
                 log_actions=True, time_lag=0, date_format = "%Y-%m-%d %H:%M"):
        # date_format = "%d/%m/%Y %H:%M"
        # date_format = "%Y-%m-%d %H:%M"
        super(Optionsim, self).__init__( reward_type, risk_aversion, horizon, fees, state_type, ppd, save_dir, log_actions)

        self.date_format = date_format
        self.cal_gbm = False
        self.model = None
        self.load_model_and_data(data_name)
        self.during_search = False

        self.K = self.df['K'][0]
        self.ttm_list = self.df['TTM'].values*365

    def date_parser(self, x):
            return pd.to_datetime(x, format=self.date_format)

    def load_model_and_data(self, model_path):
        # Load data
        path = (os.path.join(os.getcwd(), 'trading_paper', 'options'))
        df = pd.read_csv(os.path.join(path, model_path), parse_dates=['Dates'],
                         date_parser=self.date_parser)

        assert len(df) >= self.horizon
        self.df = df[-self.horizon-1:].reset_index(drop=True)

        if self.cal_gbm:
            df_u = pd.read_csv(os.path.join(path, 'ESH1.csv'), parse_dates=['Dates'],
                             date_parser=self.date_parser)
             # df_train used for calibration,
            df_u['log_diff'] = np.append(np.log(df_u['Open'][1:].values) - np.log(df_u['Open'][:-1].values),0)
            df_u = df_u.set_index(pd.DatetimeIndex(df_u['Dates']))
            df_u = df_u.between_time('8:00', '20:00')
            df_train  = df_u[ (df_u['Dates'] <= self.df['Dates'][0])][-60:]
            self.df_u = df_u
            self.model = SDE_calibrations.GBM_calibration_op(df_train['log_diff'].values)



    def set_search(self):
        self.during_search = True

    def get_reward(self):

        mult = self.transaction
        new_uprice =self.df['uprice'][self._t]
        new_ret = new_uprice - self.uprice

        new_delta = self.df['delta'][self._t]
        new_oprice = self.df['Mid'][self._t]
        Doption = new_oprice - self.oprice

        pl_delta = Doption - new_ret * self.delta
        transaction_costs_delta = mult * (np.abs(self.delta_diff) + 0.01 * np.square(self.delta_diff))
        pl_delta = pl_delta - transaction_costs_delta

        action_diff = self.current_portfolio - self.previous_portfolio
        pl_model = Doption - new_ret * self.current_portfolio

        transaction_costs = mult * (np.abs(action_diff) + 0.01 * np.square(action_diff))
        pl_model = pl_model - transaction_costs

        self.delta_diff = new_delta - self.delta
        self.delta = new_delta
        self.uprice = new_uprice
        self.oprice = new_oprice
        self.ttm = self.ttm_list[self._t]
        self.sigma = self.df['IMV'][self._t]
        self.sigma_gbm = self.df['IMV'][self._t]
        if self.cal_gbm:
            self.r = self.model[0]
            self.sigma_gbm = self.model[1]

        reward, dreward = super(Optionsim, self).reward_transform(pl_model, pl_delta)
        return reward, dreward

    def reset(self):
        super(Optionsim, self).reset()
        self.uprice = self.df['uprice'][self._t]
        self.oprice = self.df['Mid'][self._t]
        self.delta = self.df['delta'][self._t]
        self.sigma = self.df['IMV'][self._t]
        self.sigma_gbm = self.df['IMV'][self._t]
        if self.cal_gbm:
            self.sigma_gbm = self.model[1]
            self.r = self.model[0]
        self.previous_portfolio = self.delta
        self.current_portfolio = self.delta

        self.done = False
        return self.get_state()

    def get_signature(self):
        sig = super(Optionsim, self).get_signature()
        sig['last_model_state'] = self.model
        # add sigma
        return sig

    def set_signature(self, sig):
        super(Optionsim, self).set_signature(sig)
        self.model = sig['last_model_state']
    #     add sigma

    def step(self, action):
        self._t += 1
        self.previous_portfolio, self.current_portfolio = self.current_portfolio, action[0]
        if self.during_search:
            reward, dreward = super(Optionsim, self).get_reward()
        elif self.cal_gbm and not self.during_search:
            self.update()
            reward, dreward = self.get_reward()
        else:
            reward, dreward = self.get_reward()


        if self._t >= self.horizon-1:
            terminal = True
        else:
            terminal = False

        if self.log_actions:
            # 'u_p, o_p, d, a, r, r_d'
            return self.get_state(), reward, terminal, {'save_path': self.file_name, 'r_d': dreward, 'delta': self.delta, 'oprice': self.oprice}
        else:
            return self.get_state(), reward, terminal, {}

    def update(self):
        # update df_train as with sliding window adding new point
        df_train = self.df_u[(self.df_u['Dates'] <= self.df['Dates'][self._t])][-12:]
        if df_train.shape[0] <= 5:
            print("time is: ", self._t)
            print('Calibration data is too small!')
        self.model = SDE_calibrations.GBM_calibration_op(df_train['log_diff'].values)


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    t0 = time.time()
    date_format = "%d/%m/%Y %H:%M"
    mdp = Optionsim(date_format=date_format, csv_path='SPXC3800vol.csv')
    s = mdp.reset()
    sig = mdp.get_signature()
    ret = 0
    to_plot = 1

    true_data = [s[to_plot]]
    for i in range(1, mdp.df.shape[0]):
        a = [0.5]
        s, r, done, prices = mdp.step(a)
        ret += r
        if done:
            print("Return:", ret)
            rt0 = time.time()
            s = mdp.reset()
            break
        true_data.append(s[to_plot])

    plt.plot(true_data, label='true_data')
    # plt.show()

    for j in range(10):
        mdp_search = Optionsim(csv_path='SPXC3800vol.csv')
        mdp_search.set_signature(sig)
        mdp_search.set_search()
        s = mdp_search.reset()
        # print(s)
        sim_data = [s[to_plot]]
        for i in range(1, mdp.df.shape[0]):
            a = [0.5]
            s, r, done, prices = mdp_search.step(a)
            # print(s)
            ret += r
            if done:
                print("Return:", ret)
                rt0 = time.time()
                # s = mdp_search.reset()
                break
            sim_data.append(s[to_plot])
        plt.plot(sim_data, label='sim_data_' + str(j))
    plt.legend()
    plt.show()