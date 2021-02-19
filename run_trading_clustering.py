import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from trading_paper.utils import make_model, parse_args, anchor, run_training_lstm, evaluate_lstm,\
    run_training_lstm_keras, read_and_split
from sklearn.neighbors import KNeighborsClassifier
import sys
import warnings
import matplotlib.pyplot as plt
import time
import os
import joblib

if not sys.warnoptions:
    warnings.simplefilter('ignore')


if __name__ == '__main__':
    args = parse_args()


    def date_parser(x):
        return pd.to_datetime(x, format=args.date_format)


    #Read Dataset
    df = pd.read_csv(args.dataset, parse_dates=[args.date_column], date_parser=date_parser)
    df = df[(df[args.date_column] >= args.start_date) & (df[args.date_column] <= args.end_date)]
    print("Dataset size: " + str(df.shape[0]) + " rows")

    # Scale Data
    target_index = df.columns.get_loc(args.target_column)
    df = df.iloc[:, target_index].astype('float32').values.reshape(-1, 1)
    surplus = (df.shape[0] - args.test_size) - ((df.shape[0] - args.test_size) // args.window) * args.window
    if surplus > 1:
        df = df[:-surplus + 1]
    minmax = MinMaxScaler().fit(df)  # Close index
    df_log = minmax.transform(df)  # Close index
    # make in range [1, 2]
    df_log = pd.DataFrame(df_log)

    X_train = df_log.iloc[: -args.test_size - 1].values
    X_test = df_log.iloc[-args.test_size - args.window:].values
    Y_train = df_log.iloc[1: -args.test_size].values

    X_train = X_train + 1
    X = []
    y = []
    out = []
    input = []
    for i in range(args.window, X_train.shape[0]):
        d = X_train[i - args.window:i, 0]
        d = (d[1:] - d[:-1]) / (d[:-1])
        X.append(d)
        y.append([np.random.choice(3)])
        o = []
        for j in range(args.window):
            try:
                o.append((X_train[i + j] - X_train[i + j - 1]) / X_train[i + j - 1])
            except:
                o.append(0)
        # out.append(X_train[i:i+args.test_size, 0] - 1)
        out.append(o)
        input.append(X_train[i - args.window:i, 0] - 1)
    X_train, Y_train = np.array(X), np.array(y)
    out = np.array(out)
    input = np.array(input)
    X = []
    y = []
    for i in range(args.window, X_test.shape[0]):
        d = X_test[i - args.window:i, 0]
        d = (d[1:] - d[:-1]) / (d[:-1])
        X.append(d)
        y.append([np.random.choice(3)])
    X_test, Y_test = np.array(X), np.array(y)
    # X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
    # Y_train = Y_train.reshape(-1, 1)
    #
    # X = []
    # y = []
    # for i in range(args.window, X_test.shape[0]):
    #     X.append(X_test[i - args.window:i, 0])
    #     y.append(X_test[i, 0])
    # X_test, y_test = np.array(X), np.array(y)
    # X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))
    #
    # if args.delta_target:
    #     X_train = X_train + 1
    #     for i in range(Y_train.shape[0]):
    #         Y_train[i] = (Y_train[i] + 1 - X_train[i, -1, 0]) / X_train[i, -1, 0]
    #     X_test = X_test + 1
    #     Y_train = (Y_train + 1 - X_train) / X_train

    # df_log, X_train, X_test, Y_train, minmax = read_and_split(dataset=args.dataset, target_column=args.target_column,
    #                                                       date_column=args.date_column, start_date=args.start_date,
    #                                                       end_date=args.end_date, date_parser=date_parser,
    #                                                       test_size=args.test_size, window=args.window,
    #                                                       delta_target=args.delta_target)
    # build model

    neigh = KNeighborsClassifier(n_neighbors=args.stochastic_samples)
    neigh.fit(X_train, Y_train)

    fig, axs = plt.subplots(nrows=1, ncols=1)

    axs.plot(df_log.iloc[-args.test_size - args.window:].values.flatten(), label='true')
    _, indeces = neigh.kneighbors(X=X_test[0].reshape(1, -1))
    for i in range(indeces.shape[1]):
        o = out[indeces[0, i]]
        pred = []
        last_val = df_log.iloc[args.window, 0]
        for j in range(args.window):
            p = last_val + o[j] * (last_val + 1)
            pred.append(p)
            last_val = p
        pred = np.array(pred).flatten() + 0.7
        pred = pred.tolist()
        plotting = df_log.iloc[-args.test_size - args.window:-args.test_size].values.flatten().tolist() + pred
        axs.plot(plotting, label='sim_' + str(i)) #out[indeces[0, i]].flatten().tolist()
    plt.legend()
    plt.show()
