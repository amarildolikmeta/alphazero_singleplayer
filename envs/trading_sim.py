import numpy as np
import time
from envs.trading import Trade
import joblib
import pandas as pd
import copy
import os
from trading_paper import SDE_calibrations
from sklearn.neighbors import KNeighborsClassifier
import datetime
from trading_paper.DataFactory import DataFactory
# import dtwco
from scipy.spatial.distance import euclidean
import heapq


def generate_trade_sim(**game_params):
    if game_params is None:
        game_params = {}
    return TradeSim(**game_params)


class TradeSim(Trade):

    def __init__(self, fees=0.001, time_lag=5, horizon=30, log_actions=True, save_dir='',
                 model_path='models/', model_name='vasicek', start_date='01/03/2017', end_date='10/07/2018',
                 data_name='SP.csv', cal_freq=1, date_format='%d/%m/%Y %H:%M', distance='minkowski', n_neighbors=100,
                 starting_opt_date='2019-01-01 00:01', ending_opt_date='2019-12-31 23:59', subsampling=5,
                 sampler='uniform', rollout_depth=3, planning_frequency=1, hourly=False, spread=False,
                 fixed_dates=False, no_cost_planning=False):
        super(TradeSim, self).__init__(fees, time_lag, horizon, log_actions, save_dir, model_name=model_name)

        self.cal_freq = cal_freq
        self.date_format = date_format
        if 'H' in date_format and not model_name == 'knn':
            start_date += str(' 0:0')
            end_date += str(' 0:0')
        self.start_date = self.date_parser(start_date)
        self.end_date = self.date_parser(end_date)
        self.model_name = model_name
        self.load_model_and_data(model_path, data_name)
        self.during_search = False
        self.n_neighbors = n_neighbors
        self.current_sample = None
        self.starting_opt_date = pd.to_datetime(starting_opt_date, format=self.date_format)
        self.ending_opt_date = pd.to_datetime(ending_opt_date, format=self.date_format)
        self.subsampling = subsampling
        self.sampler = sampler
        self.rollout_depth = rollout_depth
        self.planning_frequency = planning_frequency
        self.hourly = hourly
        self.distance = distance
        self.spread = spread
        self.fixed_dates = fixed_dates
        self.starting_dates = ["2019-01-05 10:00", "2019-01-15 10:00", "2019-02-05 10:00", "2019-02-15 10:00",
                               "2019-03-05 10:00", "2019-03-15 10:00", "2019-04-05 10:00", "2019-04-15 10:00",
                               "2019-05-05 10:00", "2019-05-15 10:00", "2019-06-05 10:00", "2019-06-15 10:00",
                               "2019-07-05 10:00", "2019-07-15 10:00", "2019-08-05 10:00", "2019-08-15 10:00",
                               "2019-09-05 10:00", "2019-09-15 10:00", "2019-10-05 10:00", "2019-10-15 10:00",
                               "2019-11-05 10:00", "2019-11-15 10:00", "2019-12-05 10:00", "2019-12-15 10:00",]
        self.no_cost_planning = no_cost_planning
        if no_cost_planning:
            self._planning_fees = fees

    def date_parser(self, x):
        return pd.to_datetime(x, format=self.date_format)

    def sample_date(self, start, end, n):
        start_u = start.value // 10 ** 9
        end_u = end.value // 10 ** 9
        return pd.DatetimeIndex((10 ** 9 * self.np_random.randint(start_u, end_u, n, dtype=np.int64)).view('M8[ns]'))

    def load_model_and_data(self, model_path, dataset):
        path = (os.path.join(os.getcwd(), 'trading_paper'))
        if self.model_name == 'knn':
            # data = DataFactory.getDataset(path + '/logs/knn/data.gz')
            pass
            # self.X = data['X_train']
            # self.Y = data['Y_train']
            # self.next_returns = data['next_returns']
            # self.prices = data['prices']
            # self.price = data['price']
            #
            # self.knn = KNeighborsClassifier(metric=self.metric)
            # self.knn.fit(self.X, self.Y)
        else:
            # Load data
            df = pd.read_csv(os.path.join(path, model_path, dataset), parse_dates=['referenceDate'],
                             date_parser=self.date_parser)
            diff = df['Price'].values[1:] / df['Price'].values[:-1] - 1
            diff = np.insert(diff, 0, 0)
            df['Returns'] = diff
            self.df = df

            # df_train used for calibration,
            df_train = df[(df['referenceDate'] >= self.start_date) & (df['referenceDate'] <= self.end_date)]
            initial_index = df_train.index.values[0]
            self.current_index = df_train.index.values[-1]
            self.train_data_num = self.current_index - initial_index
            print('using ', self.train_data_num, ' datapoints to calibrate the model')

            # self.data used for the online planning excercise
            self.data = df[self.current_index - self.time_lag:].reset_index(drop=True)

            # Load model
            if self.model_name == 'lstm':
                from trading_paper.utils import make_model
                # Load data scaler
                self.scaler = joblib.load(model_path + '/scaler.gz')
                # Scale data
                target_index = self.data.columns.get_loc('Price')
                df_log = self.scaler.transform(
                    self.data.iloc[:, target_index].astype('float32').values.reshape(-1, 1))  # Close index
                self.data = pd.DataFrame(df_log).values.flatten()

                model_params = joblib.load(model_path + '/model_params.gz')
                model = make_model(self.model_name, **model_params)
                model.load(model_path + '/model.gz')

            elif self.model_name == 'gbm':
                # models are just the calibrated parameters
                model = SDE_calibrations.GBM_calibration(df_train['Price'].values)

            elif self.model_name == 'arima':
                pass
            elif self.model_name == 'vasicek':
                # models are just the calibrated parameters
                model = SDE_calibrations.vasicek_calibation(df_train['Price'].values)

            self.model = model

    def set_search(self):
        self.during_search = True
        if self.no_cost_planning:
            self.fees = 0.
        if self.model_name == 'knn' and (self.current_sample is None or self.samples is None):

            X_train, next_returns, next_spreads = DataFactory.get_windows(self.current_datetime,
                                                                          subsampling=self.subsampling,
                                                                          hourly=self.hourly,
                                                                          spread=self.spread)

            # if self._t >= self.rollout_depth:
            #     X_train = np.concatenate([X_train,
            #                               np.array(self.observed_windows[:-self.rollout_depth]).reshape(
            #                                   (-1, self.time_lag))])
            #     next_returns = np.concatenate([next_returns,
            #                               np.array(self.observed_next_returns).reshape(
            #                                   (-1, self.rollout_depth))])
            if self.distance == 'DTW':
                # metric = DTW
                def metric(x, y):
                    pass
                    # return dtwco.dtw(x, y, constraint='itakura', dist_only=True)

                metric = metric
                metric_ = metric
                self.skip = True
            else:
                metric = 'minkowski'
                metric_ = euclidean
                self.skip = False
            if self.skip:
                X_train = X_train[::X_train.shape[1] // 2]

            # knn = KNeighborsClassifier(metric=metric)
            # knn._fit(X_train)
            # distances, indices = knn.kneighbors(X=self.ret_window.reshape(1, -1), n_neighbors=self.n_neighbors,
            #                                     return_distance=True)
            # distances = distances[0]
            # indices = indices[0]

            d = np.zeros(X_train.shape[0])
            for i in range(d.shape[0]):
                d[i] = metric_(self.ret_window, X_train[i])
            top_k = heapq.nsmallest(self.n_neighbors, enumerate(d), key=lambda x: x[1])
            indices, distances = zip(*top_k)
            indices = np.array(list(indices))
            distances = np.array(list(distances))
            if distances[0] == 0:
                distances = distances[1:]
                indices = indices[1:]
            weights = 1 / (distances + 1e-10)
            self.probabilities = weights / np.sum(weights)
            self.indices = indices
            self.X = X_train
            self.out = next_returns
            self.generate_rollouts(self.indices, next_returns, next_spreads)
            self.current_sample = self.sample_trajectory()
            self.current_sample_t = 0
        elif self.model_name == 'knn':
            self.current_sample = self.sample_trajectory()
            self.current_sample_t = 0

    def sample_trajectory(self):
        if self.sampler == 'uniform':
            n = len(self.samples)
            sample = self.samples[self.np_random.choice(n)]
        elif self.sampler == 'distance':
            n = self.probabilities.shape[0]
            sample = self.samples[self.np_random.choice(n, p=self.probabilities)]
        else:
            raise ValueError("Sampler not defined")
        return sample

    def generate_rollouts(self, indices, out, next_spreads=None):
        # samples are list of tuples (price, return)
        self.samples = []
        for i, index in enumerate(indices):
            o = out[indices[i]]
            if self.spread:
                next_spread = next_spreads[indices[i]]
            pred = []
            last_val = self.current_price
            for j in range(o.shape[0]):
                p = (1 + o[j]) * last_val
                if self.spread:
                    pred.append((p, o[j], next_spread[j]))
                else:
                    pred.append((p, o[j]))
                last_val = p
            pred = np.array(pred)
            self.samples.append(pred)

    def forecast(self):
        out_logits, self.last_state = self.model.forward(self.ret_window.reshape((1, self.time_lag, 1)),
                                                         self.last_state)
        return out_logits[-1]

    def get_reward(self):

        if self.during_search:
            if self.model_name == 'lstm':
                new_ret = self.forecast()
                self.ret_window = np.append(self.ret_window[1:], new_ret)
                pl = self.current_portfolio * new_ret - abs(
                    self.current_portfolio - self.previous_portfolio) * self.fees
            elif self.model_name == 'knn':
                new_ret = self.current_sample[self.current_sample_t][1]
                self.current_sample_t += 1
                self.ret_window = np.append(self.ret_window[1:], new_ret)
                if self.spread:
                    new_spread = self.current_sample[self.current_sample_t - 1][2]
                    pl = self.current_portfolio * new_ret * self.current_price - abs(
                        self.current_portfolio - self.previous_portfolio) * new_spread / 2
                else:
                    pl = self.current_portfolio * new_ret * self.current_price - abs(
                        self.current_portfolio - self.previous_portfolio) * self.fees
                self.current_price = self.current_price * (new_ret + 1)
            else:
                pl = super(TradeSim, self).get_reward()
        else:
            if self.model_name == 'knn':
                new_ret = self.next_returns[self._t]
                self.current_datetime = self.date_times[self._t]
            else:
                new_ret = self.data['Returns'][self.time_lag + self._t]
                self.current_datetime = self.data['referenceDate'][self.time_lag + self._t]
            if self.model_name == 'knn':
                # prima di appendere a ret_window
                self.observed_windows.append(np.array(self.ret_window))
                self.next_return_queue.append(new_ret)
                if self._t >= self.rollout_depth - 1:
                    self.observed_next_returns.append(np.array(self.next_return_queue))
                    self.next_return_queue = self.next_return_queue[1:]
            self.ret_window = np.append(self.ret_window[1:], new_ret)
            if self.spread and self.model_name == 'knn':
                new_spread = self.next_spread[self._t]
                pl = self.current_portfolio * new_ret * self.current_price - \
                     abs(self.current_portfolio - self.previous_portfolio) * new_spread / 2
            else:
                pl = self.current_portfolio * new_ret * self.current_price - \
                     abs(self.current_portfolio - self.previous_portfolio) * self.fees
            self.current_price = self.current_price * (new_ret + 1)
        return pl

    def reset(self, i=None):
        super(TradeSim, self).reset()
        self._t = 0
        if self.model_name == 'knn':
            self.current_sample_t = 0
            self.samples = None
            self.current_sample = None
            if self.fixed_dates:
                self.start_date = self.starting_dates[i % len(self.starting_dates)]
            else:
                self.start_opt = self.sample_date(self.starting_opt_date,
                                                  self.ending_opt_date - pd.Timedelta(minutes=self.horizon),
                                                  n=1).to_pydatetime()[0]
                self.start_opt = pd.to_datetime(pd.to_datetime(self.start_opt).date())
                self.start_opt = self.start_opt + pd.Timedelta(hours=10)
            self.ret_window, self.start_opt = DataFactory.get_returns(self.start_opt)
            self.current_price, self.start_opt = DataFactory.get_price(self.start_opt)
            self.initial_price = self.current_price
            self.current_datetime = self.start_opt  # + pd.Timedelta(minutes=self.time_lag)
            self.observed_windows = []
            self.observed_next_returns = []
            self.next_return_queue = []
            self.next_returns, self.date_times = DataFactory.next_returns(self.start_opt, self.horizon)
            self.next_prices, self.date_times = DataFactory.next_prices(self.start_opt, self.horizon)
            if self.spread:
                self.next_spread, self.date_times = DataFactory.next_spread(self.start_opt, self.horizon)
        else:
            self.ret_window = self.data['Returns'][:self.time_lag + self._t].values
            self.rates = self.data['Price'][self.time_lag + self._t]
            self.initial_price = self.data['Price'][self.time_lag + self._t]
            self.current_datetime = self.data['referenceDate'][self.time_lag + self._t]
            if self.model_name == 'lstm':
                self.ret_window = self.data[:self.time_lag].flatten()
                self.last_state = copy.deepcopy(self.model.get_init_state())
        return self.get_state()

    def get_signature(self):
        if self.model_name == 'lstm':
            sig = {'state': np.copy(self.get_state()),
                   'last_model_state': np.copy(self.last_state),
                   't': self._t}
        elif self.model_name == 'knn':
            sig = {'state': np.copy(self.get_state()),
                   'current_sample': np.copy(self.current_sample),
                   'current_sample_t': self.current_sample_t,
                   'current_price': self.current_price,
                   'next_return_queue': np.copy(self.next_return_queue),
                   't': self._t}
        else:
            sig = super(TradeSim, self).get_signature()
            sig['last_model_state'] = copy.deepcopy(self.model)
        return sig

    def set_signature(self, sig):
        if self.model_name == 'lstm':
            self.current_portfolio = sig['state'][-1]
            self.ret_window = sig['state'][:-1]
            self._t = sig['t']
            self.model = copy.deepcopy(sig['last_model_state'])
        elif self.model_name == 'knn':
            self.current_portfolio = sig['state'][-1]
            self.ret_window = sig['state'][:-1]
            self._t = sig['t']
            self.current_price = sig['current_price']
            self.current_sample = self.sample_trajectory()
            self.current_sample_t = sig['current_sample_t']
            self.next_return_queue = sig['next_return_queue'].tolist()
            if self.current_sample_t != 0:
                print("What")
        else:
            super(TradeSim, self).set_signature(sig)

    def step(self, action):
        if self.during_search and self.model_name == 'knn' and self.planning_frequency > 1:
            reward = 0
            for i in range(self.planning_frequency):
                state, r, terminal, info = super(TradeSim, self).step(action)
                reward += r
                if terminal:
                    break
        else:
            state, reward, terminal, info = super(TradeSim, self).step(action)

        if not self.during_search and self._t % self.cal_freq == 0 and not self.model_name == 'knn':
            self.update()

        return state, reward, terminal, info

    def update(self):
        # update df_train as with sliding window adding new point
        # self.df_train[1:]
        # self.data[]

        self.current_index = self.df[self.df['referenceDate'] == self.current_datetime].index[0]
        initial_index = self.current_index - self.train_data_num
        self.start_date = self.df['referenceDate'][initial_index]

        df_train = self.df[initial_index:self.current_index]
        # df_train = self.df[(self.df['referenceDate'] >= self.start_date) & (self.df['referenceDate'] <= self.end_date)]
        if df_train.shape[0] <= 5:
            print("time is: ", self._t)
            print('Calibration data is too small!')
        if self.model_name == 'lstm':
            pass
        elif self.model_name == 'gbm':
            self.model = SDE_calibrations.GBM_calibration(df_train['Price'].values)

        elif self.model_name == 'arima':
            pass
        elif self.model_name == 'vasicek':
            self.model = SDE_calibrations.vasicek_calibation(df_train['Price'].values)


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    t0 = time.time()
    mdp = TradeSim()
    s = mdp.reset()
    sig = mdp.get_signature()
    ret = 0
    true_data = []
    for i in range(1, 100):
        a = 2
        s, r, done, prices = mdp.step(a)
        ret += r
        if done:
            print("Return:", ret)
            rt0 = time.time()
            s = mdp.reset()
            break
        true_data.append(mdp.ret_window[-1])

    plt.plot(true_data, label='true_data')
    plt.show()

    for j in range(5):
        mdp_search = TradeSim()
        mdp_search.set_signature(sig)
        mdp_search.set_search()
        s = mdp_search.reset()
        sim_data = []
        for i in range(1, 100):
            a = 2
            s, r, done, prices = mdp_search.step(a)
            ret += r - 0.5
            if done:
                print("Return:", ret)
                rt0 = time.time()
                s = mdp_search.reset()
                break
            sim_data.append(mdp_search.ret_window[-1])
        plt.plot(sim_data, label='sim_data_' + str(j))
    plt.legend()
    plt.show()
