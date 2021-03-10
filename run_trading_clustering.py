import pandas as pd
import numpy as np
from scipy.spatial import distance
from trading_paper.utils import parse_args, read_data_forex
from sklearn.neighbors import KNeighborsClassifier
import sys
import warnings
import matplotlib.pyplot as plt
import joblib

if not sys.warnoptions:
    warnings.simplefilter('ignore')


def DTW(a, b):
    an = a.size
    bn = b.size
    pointwise_distance = distance.cdist(a.reshape(-1, 1), b.reshape(-1, 1))
    cumdist = np.matrix(np.ones((an + 1, bn + 1)) * np.inf)
    cumdist[0, 0] = 0

    for ai in range(an):
        for bi in range(bn):
            minimum_cost = np.min([cumdist[ai, bi + 1],
                                   cumdist[ai + 1, bi],
                                   cumdist[ai, bi]])
            cumdist[ai + 1, bi + 1] = pointwise_distance[ai, bi] + minimum_cost

    return cumdist[an, bn]


def inverse_transform(o, last_val):
    pred = []
    for j in range(args.test_size):
        p = last_val + o[j] * (last_val + 1)
        pred.append(p)
        last_val = p
    pred = np.array(pred).flatten()
    return pred


if __name__ == '__main__':
    args = parse_args()
    base_dir = args.log_dir + 'knn'
    dist = args.distance
    if dist == 'DTW':
        metric = DTW
    else:
        metric = 'minkowski'
    if not args.read_data:
        # def date_parser(x):
        #     return pd.to_datetime(x, format=args.date_format)
        #
        #
        # # Read Dataset
        # df = pd.read_csv(args.dataset, parse_dates=[args.date_column], date_parser=date_parser)
        # df = df[(df[args.date_column] >= args.start_date) & (df[args.date_column] <= args.end_date)]
        #
        # # Scale Data
        # target_index = df.columns.get_loc(args.target_column)
        # price = df.iloc[:, target_index].astype('float32').values.reshape(-1, 1)
        # returns = price[1:] / price[:-1] - 1
        # np.insert(returns, 0, [0], axis=0)
        #
        # df_log = pd.DataFrame(returns)
        # X_train = df_log.iloc[: -args.test_size].values
        # X_test = df_log.iloc[-args.test_size - args.window:].values
        # Y_train = df_log.iloc[1: -args.test_size].values
        #
        # X_train = X_train
        # X = []
        # y = []
        # next_returns = []
        # prices = []
        # p = 1 / args.subsampling
        # for i in range(args.window, X_train.shape[0] - args.test_size):
        #     if i % 50000 == 0:
        #         print("Finished row %d" % (i))
        #     if np.random.rand() >= p:
        #         continue
        #     d = X_train[i - args.window:i, 0]
        #     X.append(d)
        #     y.append([np.random.choice(3)])
        #     o = X_train[i: i + args.test_size]
        #     o = o.flatten()
        #     next_returns.append(o)
        #     prices.append(price[i - args.window:i + args.test_size, 0])
        # X_train, Y_train = np.array(X), np.array(y)
        # next_returns = np.array(next_returns)
        # prices = np.array(prices)
        # X = []
        # y = []
        # for i in range(args.window, X_test.shape[0]):
        #     d = X_test[i - args.window:i, 0]
        #     X.append(d)
        #     y.append([np.random.choice(3)])
        # X_test, Y_test = np.array(X), np.array(y)
        # # build model
        # # dist = 'Euclidean'
        # # dist = 'DTW'
        # last_value = price[-args.test_size - 1, 0]
        # test_window = price[-args.test_size - args.window:-args.test_size].flatten().tolist()
        # test_sequence = price[-args.test_size - args.window:].flatten()
        X_train, Y_train, X_test, next_returns, prices, price, last_value, test_window, test_sequence = read_data_forex(
            dataset=args.dataset, start_date=args.start_date, end_date=args.end_date, date_column=args.date_column,
            target_column=args.target_column, window=args.window, test_size=args.test_size, subsampling=args.subsampling
        )
        data = {
            "X_train": X_train,
            "Y_train": Y_train,
            "X_test": X_test,
            "next_returns": next_returns,
            "prices": prices,
            "last_value": last_value,
            "test_window": test_window,
            "test_sequence": test_sequence,
            "price": price

        }

        print("Dataset size: " + str(X_train.shape[0]) + " rows")
        joblib.dump(data, base_dir + '/data.gz')

    else:
        data = joblib.load(base_dir + '/data.gz')
        X_train = data['X_train']
        X_test = data['X_test']
        Y_train = data['Y_train']
        next_returns = data['next_returns']
        test_sequence = data['test_sequence']
        test_window = data['test_window']
        last_value = data['last_value']
        prices = data['prices']

    if args.plot_clustering:
        neigh = KNeighborsClassifier(metric=metric)
        neigh.fit(X_train, Y_train)

        fig, axs = plt.subplots(nrows=1, ncols=2)

        distances, indeces = neigh.kneighbors(X=X_test[0].reshape(1, -1), return_distance=True,
                                              n_neighbors=args.n_neighbors)
        for i in range(indeces.shape[1]):
            o = next_returns[indeces[0, i]]

            pred = []
            last_val = last_value
            for j in range(args.test_size):
                p = last_val * (o[j] + 1)
                pred.append(p)
                last_val = p
            pred = np.array(pred).flatten()
            pred = pred.tolist()

            plotting = test_window + pred
            plotting_2 = prices[indeces[0, i]].tolist()

            axs[0].plot(plotting, label='sim_' + str(i) + '_d=' + str(distances[0, i]))
            axs[1].plot(plotting_2, label='original' + str(i))  # out[indeces[0, i]].flatten().tolist()
        axs[0].set_title("Prediction")
        axs[1].set_title("Original Data")
        axs[0].plot(test_sequence, label='true')
        axs[1].axvline(x=args.window)
        plt.suptitle(dist)
        axs[0].legend()
        axs[1].legend()
        plt.show()
