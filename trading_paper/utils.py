import numpy as np
import argparse
from tqdm import tqdm
import copy
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def calculate_accuracy(real, predict):
    real = np.array(real) + 1
    predict = np.array(predict) + 1
    percentage = 1 - np.sqrt(np.mean(np.square((real - predict) / real)))
    return percentage * 100


def anchor(signal, weight):
    buffer = []
    last = signal[0]
    for i in signal:
        smoothed_val = last * weight + (1 - weight) * i
        buffer.append(smoothed_val)
        last = smoothed_val
    return buffer


def make_model(model_name, **model_args):
    import tensorflow as tf
    from trading_paper.models import LSTM, BidirectionalLSTM, GRU, BidirectionalGRU, LSTMKeras, CNN
    name_to_model = {
        'lstm': LSTM,
        'bidir_lstm': BidirectionalLSTM,
        'gru': GRU,
        'bidir_gru': BidirectionalGRU,
        'cnn': CNN,
        'lstm_keras': LSTMKeras
    }
    if 'keras' not in model_name:
        tf.reset_default_graph()
    if model_name in name_to_model.keys():

        model = name_to_model[model_name](**model_args)
    else:
        raise ValueError(model_name + " model not implemented!")

    return model


def run_training_lstm(X, Y, model, window=5, n_epochs=300, tf_path='', delta_target=False):
    import tensorflow as tf
    pbar = tqdm(range(n_epochs), desc='train loop')
    writer = None
    if tf_path != '' and tf_path is not None:
        writer = tf.summary.FileWriter(tf_path)
        counter = 0
    init_value = model.get_init_state()
    for i in pbar:
        state = copy.deepcopy(init_value)
        total_loss, total_acc = [], []
        for k in range(X.shape[0]):
            batch_x = X[k]
            batch_y = np.expand_dims(Y[k], axis=0)
            logits, state, loss = model.update(batch_x, batch_y, state)
            total_loss.append(loss)
            accuracy = calculate_accuracy(batch_y[:, 0], logits[:, 0])
            total_acc.append(accuracy)
            if writer and k % 25 == 0:

                summaries = [tf.Summary.Value(tag="loss", simple_value=loss),
                             tf.Summary.Value(tag="accuracy", simple_value=accuracy)]
                summary = tf.Summary(value=summaries)
                writer.add_summary(summary, counter)
                counter += 1

        pbar.set_postfix(cost=np.mean(total_loss), acc=np.mean(total_acc))
    predictions = np.zeros((X.shape[0] + X.shape[1], X.shape[-1]))
    predictions[0:X.shape[1]] = X[0][:]
    state = copy.deepcopy(init_value)

    for k in range(X.shape[0]):
        logits, state = model.forward(X[k], state)
        if delta_target:
            logits = (logits + 1) * X[k, -1]
        predictions[k + X.shape[1]] = logits[-1]

    return model, state, predictions


def run_training_lstm_keras(X, Y, model, window=5, n_epochs=300, tf_path='', delta_target=False, batch_size=1):
    model.model.fit(X, Y, epochs=n_epochs, batch_size=batch_size, validation_split=0.2)
    predictions = np.zeros((X.shape[0] + X.shape[1], X.shape[-1]))
    predictions[0:X.shape[1]] = X[0]

    predictions[X.shape[1]:] = model.model.predict(X, batch_size=1)

    if delta_target:
        for i in range(0, X.shape[0]):
            predictions[i + X.shape[1]] = (predictions[i + X.shape[1]] + 1) * X[i, -1]

    return model, model.lstm.states, predictions


def evaluate_lstm(df_test, model, init_state, window=5, stochastic=False,  num_samples=5, delta_target=False):
    # if not stochastic:
    #     num_samples = 1
    test_size = df_test.shape[0]
    true_predict = [] + df_test[0].flatten().tolist()
    simulation_predict = [[] + df_test[0].flatten().tolist() for _ in range(num_samples)]
    current_window = df_test[0]
    last_state = copy.deepcopy(init_state)
    simulation_current_window = [copy.deepcopy(df_test[0]) for _ in range(num_samples)]
    last_simulation_state = [copy.deepcopy(init_state) for _ in range(num_samples)]
    for i in range(test_size):
        current_window = df_test[i]
        out_logits, last_state = model.forward(current_window, last_state)
        if delta_target:
            out_logits = current_window[-1] * (out_logits + 1)
        true_predict.append(out_logits[-1])
        # current_window = np.append(current_window, [df_test[window + i]], axis=0)
        # current_window = np.delete(current_window, (0), axis=0)
        for j in range(num_samples):
            out_logits_simulation, last_simulation_state[j] = model.forward(simulation_current_window[j],
                                                                            last_simulation_state[j],
                                                                            stochastic=stochastic)
            if delta_target:
                out_logits_simulation = simulation_current_window[j][-1] * (out_logits_simulation + 1)
            simulation_predict[j].append(out_logits_simulation[-1])
            simulation_current_window[j] = np.append(simulation_current_window[j], [out_logits_simulation[-1]], axis=0)
            simulation_current_window[j] = np.delete(simulation_current_window[j], (0), axis=0)

    return true_predict, simulation_predict


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='trading_paper/dataset/S&P.csv', help='Training dataset')
    parser.add_argument('--target_column', type=str, default='Price', help='Target column in dataset')
    parser.add_argument('--date_column', type=str, default='referenceDate', help='Date column in dataset')
    parser.add_argument('--date_format', type=str, default='%d/%m/%Y', help='Format of date column in dataset')
    parser.add_argument('--n_epochs', type=int, default=300, help='Number of training epochs')
    parser.add_argument('--n_layers', type=int, default=1, help='Number hidden layers')
    parser.add_argument('--size_layer', type=int, default=128, help='Number of hidden units')
    parser.add_argument('--kernel_size', type=int, default=3, help='Kernel size for CNN model')
    parser.add_argument('--n_attn_heads', type=int, default=16, help='Number of attention heads for CNN model')
    parser.add_argument('--lr', type=float, default=0.01, help='Optimizer learning rate')
    parser.add_argument('--dropout_rate', type=float, default=0.8, help='Dropout rate')
    parser.add_argument('--stochastic', action='store_true', help='Make a stochastic model')
    parser.add_argument('--init_logstd', type=float, default=-1, help='Initial model variance')
    parser.add_argument('--stochastic_samples', type=int, default=5, help='Number of samples in stochastic models')
    parser.add_argument('--anchor', action='store_true', help='Smooth the output')
    parser.add_argument('--anchor_weight', type=float, default=0.3, help='Smoothness parameter')
    parser.add_argument('--start_date', type=str, default='2018-07-10', help='Starting date of the train dataset')
    parser.add_argument('--end_date', type=str, default='2019-07-10', help='Ending date of the train dataset')
    parser.add_argument('--test_size', type=int, default=30, help='Size of test dataset')
    parser.add_argument('--n_experiments', type=int, default=1, help='Number of models to train')
    parser.add_argument('--window', type=int, default=5, help='Number of days in input')
    parser.add_argument('--model', type=str, default="lstm", help='Model architecture',
                        choices=['lstm', 'bidir_lstm', 'gru', 'bidir_gru', 'attention', 'cnn', 'lstm_keras'])
    parser.add_argument('--log_dir', type=str, default='trading_paper/logs/', help='Tensorboard directory')
    parser.add_argument('--debug', action='store_true', help="Debug mode (Don't save logs)")
    parser.add_argument('--delta_target', action='store_true', help="Use delta as output")
    parser.add_argument('--subsampling', type=int, default=1, help="Frequency of subsampling original")
    parser.add_argument('--distance', type=str, default="euclidean", help='Clustering distance measure',
                        choices=['euclidean', 'DTW', 'gru', 'bidir_gru', 'attention', 'cnn', 'lstm_keras'])
    parser.add_argument('--n_neighbors', type=int, default=5, help="Number of neighbors")
    parser.add_argument('--read_data', action='store_true', help="Read pre-prepared dataset")
    parser.add_argument('--plot_clustering', action='store_true', help="")
    parser.add_argument('--hourly', action='store_true', help="")
    return parser.parse_args()


def tf_switch(condition, then_expression, else_expression):
    """Switches between two operations depending on a scalar value (int or bool).
    Note that both `then_expression` and `else_expression`
    should be symbolic tensors of the *same shape*.

    # Arguments
        condition: scalar tensor.
        then_expression: TensorFlow operation.
        else_expression: TensorFlow operation.
    """
    import tensorflow as tf
    x_shape = copy.copy(then_expression.get_shape())
    x = tf.cond(tf.cast(condition, 'bool'),
                lambda: then_expression,
                lambda: else_expression)
    x.set_shape(x_shape)
    return x


def read_and_split(dataset, target_column, date_column, start_date, end_date, date_parser, test_size, window,
                   delta_target=False):
    df = pd.read_csv(dataset, parse_dates=[date_column], date_parser=date_parser)
    df = df[(df[date_column] >= start_date) & (df[date_column] <= end_date)]
    print("Dataset size: " + str(df.shape[0]) + " rows")

    # Scale Data
    target_index = df.columns.get_loc(target_column)
    df = df.iloc[:, target_index].astype('float32').values.reshape(-1, 1)
    surplus = (df.shape[0] - test_size) - ((df.shape[0] - test_size) // window) * window
    if surplus > 1:
        df = df[:-surplus + 1]
    minmax = MinMaxScaler().fit(df)  # Close index
    df_log = minmax.transform(df)  # Close index
    # make in range [1, 2]
    df_log = pd.DataFrame(df_log)
    X_train = df_log.iloc[: -test_size - 1].values
    X_test = df_log.iloc[-test_size - window:].values
    Y_train = df_log.iloc[1: -test_size].values

    X = []
    y = []
    for i in range(window, X_train.shape[0]):
        X.append(X_train[i - window:i, 0])
        y.append(X_train[i, 0])
    X_train, Y_train = np.array(X), np.array(y)
    X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
    Y_train = Y_train.reshape(-1, 1)

    X = []
    y = []
    for i in range(window, X_test.shape[0]):
        X.append(X_test[i - window:i, 0])
        y.append(X_test[i, 0])
    X_test, y_test = np.array(X), np.array(y)
    X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

    if delta_target:
        X_train = X_train + 1
        for i in range(Y_train.shape[0]):
            Y_train[i] = (Y_train[i] + 1 - X_train[i, -1, 0]) / X_train[i, -1, 0]
        X_test = X_test + 1

    return df_log, X_train, X_test, Y_train, minmax


def read_data_forex(dataset, date_format, start_date, end_date, date_column, target_column, window, test_size=1,
                    next_prices=False, use_spread=False):
    def date_parser(x):
        return pd.to_datetime(x, format=date_format)

    # Read Dataset
    df = pd.read_csv(dataset, parse_dates=[date_column], date_parser=date_parser)
    df = df[(df[date_column] >= start_date) & (df[date_column] <= end_date)]

    # Scale Data
    target_index = df.columns.get_loc(target_column)
    date_index = df.columns.get_loc(date_column)
    price = df.iloc[:, target_index].astype('float32').values.reshape(-1, 1)
    if use_spread:
        spread_index = df.columns.get_loc("Spread")
        spread = df.iloc[:, spread_index].astype('float32').values.reshape(-1, 1)
    returns = price[1:] / price[:-1] - 1
    returns = np.insert(returns, 0, [0], axis=0)
    df['rets'] = returns


    df_log = pd.DataFrame(returns)
    X_train = df_log.iloc[:].values # -test_size

    X_train = X_train
    X = []
    y = []
    next_returns = []
    prices = []
    if use_spread:
        next_spreads = []
    for i in range(window, X_train.shape[0] - test_size):
        if i % 50000 == 0:
            print("Finished row %d" % (i))
        d = X_train[i - window:i, 0]
        X.append(d)
        y.append([np.random.choice(3)])
        o = X_train[i: i + test_size]
        o = o.flatten()
        next_returns.append(o)
        if next_prices:
            prices.append(price[i - window:i + test_size, 0])
        if use_spread:
            o = spread[i: i + test_size]
            o = o.flatten()
            next_spreads.append(o)
    X_train, Y_train = np.array(X), np.array(y)
    next_returns = np.array(next_returns)
    if use_spread:
        next_spreads = np.array(next_spreads)
    curr_price = price[window - 1:-test_size - 1]
    price = price[window:-test_size]
    # price = np.insert(price, -1, price[-1], axis=0)
    # build model
    # dist = 'Euclidean'
    # dist = 'DTW'
    # last_value = price[-test_size - 1, 0]
    # test_window = price[-test_size - window:-test_size].flatten().tolist()
    # test_sequence = price[-test_size - window:].flatten()
    data = df[[date_column, 'rets']].iloc[window:-test_size]
    data = pd.DataFrame(data)#.set_index([date_column])
    #X_train = np.concatenate([X_train, np.tile(X_train[-1], (test_size, 1))])
    #next_returns = np.concatenate([next_returns, np.tile(next_returns[-1], (test_size, 1))])
    #prices = np.concatenate([prices, np.tile(prices[-1], (test_size, 1))])
    #returns[:-1] = returns[1:]
    # returns = returns[window:-test_size].flatten()
    # dates['rets'] = pd.Series(returns)
    data['Return'] = X_train.tolist()
    data['nextReturns'] = next_returns.tolist()
    data['Price'] = price
    if use_spread:
        spread = spread[window:-test_size]
        data['Spread'] = spread
        data['nextSpreads'] = next_spreads.tolist()
    data['CurrentPrice'] = curr_price
    if next_prices:
        prices = np.array(prices)
        data['nextPrice'] = prices.tolist()
    data = data.set_index([date_column])
    #return X_train, Y_train, next_returns, prices, price, last_value, test_window, test_sequence
    return data