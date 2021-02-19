import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from trading_paper.utils import make_model, parse_args, anchor, run_training_lstm, evaluate_lstm,\
    run_training_lstm_keras, read_and_split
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


    # Read Dataset
    # df = pd.read_csv(args.dataset, parse_dates=[args.date_column], date_parser=date_parser)
    # df = df[(df[args.date_column] >= args.start_date) & (df[args.date_column] <= args.end_date)]
    # print("Dataset size: " + str(df.shape[0]) + " rows")
    #
    # # Scale Data
    # target_index = df.columns.get_loc(args.target_column)
    # df = df.iloc[:, target_index].astype('float32').values.reshape(-1, 1)
    # surplus = (df.shape[0] - args.test_size) - ((df.shape[0] - args.test_size) // args.window) * args.window
    # if surplus > 1:
    #     df = df[:-surplus + 1]
    # minmax = MinMaxScaler().fit(df)  # Close index
    # df_log = minmax.transform(df)  # Close index
    # # make in range [1, 2]
    # df_log = pd.DataFrame(df_log)
    # X_train = df_log.iloc[: -args.test_size - 1].values
    # X_test = df_log.iloc[-args.test_size - args.window:].values
    # Y_train = df_log.iloc[1: -args.test_size].values
    #
    #
    # X = []
    # y = []
    # for i in range(args.window, X_train.shape[0]):
    #     X.append(X_train[i - args.window:i, 0])
    #     y.append(X_train[i, 0])
    # X_train, Y_train = np.array(X), np.array(y)
    # X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
    # Y_train = Y_train.reshape(-1, 1)

    # (740, 60, 1)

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
        #Y_train = (Y_train + 1 - X_train) / X_train

    df_log, X_train, X_test, Y_train, minmax = read_and_split(dataset=args.dataset, target_column=args.target_column,
                                                          date_column=args.date_column, start_date=args.start_date,
                                                          end_date=args.end_date, date_parser=date_parser,
                                                          test_size=args.test_size, window=args.window,
                                                          delta_target=args.delta_target)
    # build model
    model_params = {
        'size': df_log.shape[1],
        'output_size': df_log.shape[1],
        'learning_rate': args.lr,
        'num_layers': args.n_layers,
        'size_layer': args.size_layer,
        'dropout_rate': args.dropout_rate
    }
    if 'cnn' in args.model:
        model_params['kernel_size'] = args.kernel_size
        model_params['n_attn_heads'] = args.n_attn_heads
    elif 'lstm' == args.model:
        model_params['stochastic'] = args.stochastic
        model_params['init_logstd'] = args.init_logstd
    elif 'keras' in args.model:
        model_params['window'] = args.window
        run_training_lstm = run_training_lstm_keras
    results = []
    base_dir = args.log_dir + '/' + args.model + '/'
    fig, axs = plt.subplots(nrows=1, ncols=2)

    def inverse_transform(data):
        data = data.reshape(-1, 1)
        if args.delta_target:
            return minmax.inverse_transform(data - 1)
        else:
            return minmax.inverse_transform(data)

    axs[0].plot(inverse_transform(df_log.iloc[: -args.test_size - 1].values + (1 if args.delta_target else 0)),
                label='true_values', marker='o')
    axs[1].plot(inverse_transform(df_log.iloc[-args.test_size - args.window:].values + (1 if args.delta_target else 0)),
                label='true_values',
                marker='o')
    for i in range(args.n_experiments):
        np.random.seed()
        print("Running Experiment " + str(i))
        model = make_model(args.model, **model_params)
        tf_path = base_dir + str(time.time()) if not args.debug else None
        if not args.debug and not os.path.exists(tf_path):
            os.makedirs(tf_path)
        if 'lstm' in args.model:
            bidirectional = 'bidir' in args.model

            model, last_state, predictions = run_training_lstm(X=X_train, Y=Y_train, model=model, window=args.window,
                                                               n_epochs=args.n_epochs, tf_path=tf_path,
                                                               delta_target=args.delta_target)

            num_samples = args.stochastic_samples if args.stochastic or True else 1
            init_state = model.get_init_state()
            true_predict, simulation_predict = evaluate_lstm(df_test=X_test, model=model, window=args.window,
                                                             init_state=init_state, stochastic=args.stochastic,
                                                             num_samples=args.stochastic_samples,
                                                             delta_target=args.delta_target)
            true_predict = inverse_transform(np.array(true_predict))
            predictions = inverse_transform(np.array(predictions))
            for j in range(num_samples):
                simulation_predict[j] = inverse_transform(np.array(simulation_predict[j]))
            if args.anchor:
                true_predict = anchor(true_predict, args.anchor_weight)
                predictions = anchor(predictions, args.anchor_weight)
                for j in range(num_samples):
                    simulation_predict[j] = anchor(simulation_predict[j], args.anchor_weight)
            results.append((true_predict, simulation_predict))
            axs[0].plot(predictions, label='predict_' + str(i + 1), marker='x')
            axs[1].plot(true_predict, label='good_predict_' + str(i + 1), marker='x')
            for j in range(num_samples):
                axs[1].plot(simulation_predict[j], label='simulation_predict_' + str(i + 1) + '_' + str(j + 1))

        # save model and parameters
        if not args.debug:
            joblib.dump(minmax, tf_path + '/scaler.gz')
            joblib.dump(model_params, tf_path + '/model_params.gz')
            model.save(tf_path + '/model.gz')
        model.close()


    for ax in axs:
        ax.legend()
        ax.set_xlabel('Time')
        ax.set_ylabel("Value")
    plt.suptitle("S&P window:" + str(args.window))
    axs[0].set_title('Train Data')
    axs[1].set_title('Test Data')
    plt.show()
