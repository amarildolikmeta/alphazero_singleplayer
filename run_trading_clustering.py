import pandas as pd
import numpy as np
from scipy.spatial import distance
from trading_paper.utils import parse_args, read_data_forex
from sklearn.neighbors import KNeighborsClassifier
import sys
import warnings
import matplotlib.pyplot as plt
import time
import joblib
from dtw import *
import dtwco
import heapq
from scipy.spatial.distance import euclidean

if not sys.warnoptions:
    warnings.simplefilter('ignore')


def DTW(a, b):
    # an = a.size
    # bn = b.size
    # pointwise_distance = distance.cdist(a.reshape(-1, 1), b.reshape(-1, 1))
    # cumdist = np.matrix(np.ones((an + 1, bn + 1)) * np.inf)
    # cumdist[0, 0] = 0
    #
    # for ai in range(an):
    #     for bi in range(bn):
    #         minimum_cost = np.min([cumdist[ai, bi + 1],
    #                                cumdist[ai + 1, bi],
    #                                cumdist[ai, bi]])
    #         cumdist[ai + 1, bi + 1] = pointwise_distance[ai, bi] + minimum_cost
    #
    # return cumdist[an, bn]
    # distance, _ = fastdtw(a, b, dist=euclidean)
    # return distance
    dist = dtw(a, b)
    return dist.distance

def inverse_transform(o, last_val):
    pred = []
    for j in range(args.test_size):
        p = last_val + o[j] * (last_val + 1)
        pred.append(p)
        last_val = p
    pred = np.array(pred).flatten()
    return pred


def sample_date(start, end, n):
    start_u = start.value // 10 ** 9
    end_u = end.value // 10 ** 9
    return pd.DatetimeIndex((10 ** 9 * np.random.randint(start_u, end_u, n, dtype=np.int64)).view('M8[ns]'))


def get_returns(data, start_date):
    try:
        returns = data[['Return', 'nextPrice']].loc[start_date]
        prices = returns['nextPrice']
        returns = returns['Return']
    except:
        returns = data[['Return', 'nextPrice']].loc[(data.index >= start_date)]
        start_date = returns.index[0]
        returns = returns.iloc[0]
        prices = returns['nextPrice']
        returns = returns['Return']
    return np.array(returns), start_date, np.array(prices)


def get_prices(data, start_date):
    try:
        returns = data['Price'].loc[start_date]
    except:
        returns = data['Price'].loc[(data.index >= start_date)]
        start_date = returns.index[0]
        returns = returns.iloc[0]
    return np.array(returns), start_date


def get_windows(data, until, subsampling=1, hourly=False, step=1):
    data = data[['Return', 'nextReturns', 'nextPrice']].loc[(data.index <= until)]
    if hourly:
        hour = data.index.hour
        curr_hour = until.hour
        if curr_hour == 0:
            data = data.iloc[(hour == 23) | (hour <= 1)]
        elif curr_hour == 23:
            data = data.iloc[(hour >= 22) | (hour == 0)]
        else:
            data = data.iloc[(hour >= curr_hour - 1) & (hour <= curr_hour + 1)]
    next_neturns = np.stack(data['nextReturns'].values)
    returns = np.stack(data['Return'].values)
    prices = np.stack(data['nextPrice'].values)
    #dates = data.index
    if subsampling > 1:
        n = next_neturns.shape[0] // subsampling
        indices = np.random.choice(next_neturns.shape[0], n, replace=False)
        next_neturns = next_neturns[indices]
        returns = returns[indices]
        prices = prices[indices]
    #    dates = dates[indices]
    returns = returns[:-returns.shape[1]]
    next_neturns = next_neturns[:-returns.shape[1]]
    prices = prices[:-prices.shape[1]]
    if step != 1:
        returns = returns[::step]
        prices = prices[::step]
        next_neturns = next_neturns[::step]
    return returns, next_neturns, prices#, dates


def generate_rollouts(indices, out, ret_window):
    # samples are list of tuples (price, return)
    samples = []
    for i, index in enumerate(indices):
        o = out[indices[i]]
        pred = []
        last_val = ret_window[-1]
        for j in range(o.shape[0]):
            # p = last_val + o[j] * (last_val + 1)
            p = (1 + o[j]) * last_val
            pred.append((p, o[j]))
            last_val = p
        pred = np.array(pred)
        samples.append(pred)
    return samples


def next_returns(data, start_date, horizon):
    data = data['rets'].loc[(data.index >= start_date)]
    next_returns = data.iloc[:horizon]
    dates = data.iloc[:horizon].index
    return next_returns.values, dates


def next_prices(data, start_date, horizon):
    data = data['Price'].loc[(data.index >= start_date)]
    next_returns = data.iloc[:horizon]
    dates = data.iloc[:horizon].index
    return next_returns.values, dates


if __name__ == '__main__':
    args = parse_args()
    base_dir = args.log_dir + 'knn'
    dist = args.distance
    if dist == 'DTW':
        #metric = DTW
        metric = lambda x, y: dtwco.dtw(x, y, constraint='itakura', dist_only=True)
        metric_ = metric
    else:
        metric = 'minkowski'
        metric_ = euclidean

    start = time.time()
    df = read_data_forex(
        dataset=args.dataset, start_date=args.start_date, end_date=args.end_date, date_column='referenceDate',
        target_column='Price', window=args.window, test_size=args.test_size,
        date_format=args.date_format, next_prices=True)

    end = time.time()
    print("Time to load dataset:" + str(end - start) + " seconds!")
    starting_opt_date = '2019-01-01 00:01'
    ending_opt_date = '2019-12-31 23:59'
    starting_opt_date = pd.to_datetime(starting_opt_date, format=args.date_format)
    ending_opt_date = pd.to_datetime(ending_opt_date, format=args.date_format)

    start_opt = sample_date(starting_opt_date, ending_opt_date - pd.Timedelta(minutes=args.test_size),
                            n=1).to_pydatetime()[0]
    start_opt = pd.to_datetime(pd.to_datetime(start_opt).date())
    start_opt = start_opt + pd.Timedelta(hours=17)
    ret_window, start_opt, price_window = get_returns(df, start_opt)
    # price_window, start_opt = get_prices(df, start_opt)
    returns, _ = next_returns(df, start_opt, args.test_size)
    # next_price, dates = next_prices(df, start_opt, args.test_size)
    # next_price = np.array(next_price.tolist()).flatten()
    start = time.time()
    X_train, next_returns, prices = get_windows(df, start_opt, subsampling=args.subsampling, hourly=args.hourly,
                                                step=1 if args.distance != 'DTW' else args.window)

    end = time.time()
    print("Time to get windows of interest:" + str(end - start) + " seconds!")
    neigh = KNeighborsClassifier(metric=metric)
    start = time.time()
    neigh._fit(X_train)
    end = time.time()
    print("Time to build neighbors index:" + str(end - start) + " seconds!")



    fig, axs = plt.subplots(nrows=1, ncols=2)

    start = time.time()
    distances, indices = neigh.kneighbors(X=ret_window.reshape(1, -1), n_neighbors=args.n_neighbors,
                                         return_distance=True)
    end = time.time()
    print("Time to find neighbors:" + str(end - start) + " seconds!")

    start = time.time()
    d = np.zeros(X_train.shape[0])
    for i in range(d.shape[0]):
        d[i] = metric_(ret_window, X_train[i])
    ind_, d_  = zip(*(heapq.nsmallest(args.n_neighbors, enumerate(d), key=lambda x: x[1])))
    end = time.time()

    print("Time to index and find neighbors:" + str(end - start) + " seconds!")
    distances = distances[0]
    indices = indices[0]

    print(indices)
    print(ind_)
    if distances[0] == 0:
        distances = distances[1:]
        indices = indices[1:]
    samples = generate_rollouts(indices, next_returns, price_window[:args.window - 1])

    for i, sample in enumerate(samples):
        pred = []
        for j in range(len(sample)):
            pred.append(sample[j][0])

        # plotting = ret_window.flatten().tolist() + pred
        plotting = pred
        plotting_2 = prices[indices[i]].tolist()

        axs[0].plot(plotting, label='sim_' + str(i) + '_d=' + str(distances[i]))
        axs[1].plot(plotting_2, label='original' + str(i))  # out[indeces[0, i]].flatten().tolist()
    # pred = []
    # last_val = price_window[args.window - 1]
    # o = returns[:args.test_size]
    # for j in range(o.shape[0]):
    #     # p = last_val + o[j] * (last_val + 1)
    #     p = (1 + o[j]) * last_val
    #     pred.append(p)
    #     last_val = p
    # pred = np.array(pred)
    # axs[0].plot(pred, label='sim_' + str(i) + '_d=' + str(0))
    axs[0].set_title("Prediction")
    axs[1].set_title("Original Data")
    # test_sequence = np.concatenate([ret_window, returns[:args.test_size]])
    next_price = np.array(price_window[args.window:]).flatten()
    test_sequence = next_price[:args.test_size]
    axs[0].plot(test_sequence, label='true', marker='x')
    axs[1].axvline(x=args.window)
    plt.suptitle(dist)
    axs[0].legend()
    axs[1].legend()
    plt.show()
