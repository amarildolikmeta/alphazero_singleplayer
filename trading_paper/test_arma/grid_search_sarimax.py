# grid search sarima hyperparameters for monthly car sales dataset
from math import sqrt
from multiprocessing import cpu_count
from joblib import Parallel
from joblib import delayed
from warnings import catch_warnings
from warnings import filterwarnings
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.arima_model import ARIMA as ARIMA2
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error
import pandas as pd
import numpy as np
import os
# https://machinelearningmastery.com/how-to-grid-search-sarima-model-hyperparameters-for-time-series-forecasting-in-python/

# one-step sarima forecast
def sarima_forecast(history, config):
    order, sorder, trend = config
    # define model
    model = SARIMAX(history, order=order, seasonal_order=sorder, trend=trend, enforce_stationarity=False, enforce_invertibility=False)
    # fit model

    model_fit = model.fit(disp=False)
    # make one step forecast
    yhat = model_fit.predict(len(history), len(history))
    return model_fit, yhat

# one-step arima forecast
def arima_forecast1(history, config, n_test):
    order, trend = config
    # define model
    model = ARIMA(history, order=order, trend='n', enforce_stationarity=False, enforce_invertibility=False)
    # Valid options include ‘statespace’, ‘innovations_mle’, ‘hannan_rissanen’
    print('start_params', model.start_params)
    # model_fit = model.fit(method='statespace', start_params=params)
    model_fit = model.fit(method='statespace')
    print(model_fit.arparams)
    print(model_fit.maparams)
    yhat = model_fit.predict(len(history), len(history)+n_test)
    return model_fit, yhat

def arima_forecast2(history, config, n_test):
    order, trend = config
    # define model
    model2 = ARIMA2(history, order=order)
    # fit model
    # lbfgs, bfgs, newton, nm, cg, ncg, powell
    try:
        model_fit2 = model2.fit(maxiter=500, trend=trend, solver='cg', full_output=1, disp=False)
        if not model_fit2.mle_retvals['converged']:
            # print('did not converge, trying ncg')
            model_fit2 = model2.fit(maxiter=500, trend=trend, solver='ncg',  full_output=1, disp=False)
            # print(' ncg converged: ', model_fit2.mle_retvals['converged'])
            if not model_fit2.mle_retvals['converged']:
                model_fit2 = model2.fit(maxiter=500, trend=trend, solver='nm', full_output=1, disp=False)
                print(' nm converged: ', model_fit2.mle_retvals['converged'])
                if not model_fit2.mle_retvals['converged']:
                    model_fit2 = model2.fit(maxiter=500, trend=trend, solver='powell', full_output=1, disp=False)
                    print(' powerll converged: ', model_fit2.mle_retvals['converged'])
        yhat = model_fit2.predict(len(history), len(history) + n_test)
        yhat = history[-1] + yhat.cumsum()

    except Exception as e:
        print('Exception is:', e)
        yhat = np.ones(n_test+1)
        model_fit2 = False

    return model_fit2, yhat

# root mean squared error or rmse
def measure_rmse(actual, predicted):
    return sqrt(mean_squared_error(actual, predicted))

# split a univariate dataset into train/test sets
def train_test_split(data, n_test):
    return data[:-n_test], data[-n_test:]

# walk-forward validation for univariate data
def walk_forward_validation(data, n_test, cfg, arima):
    # split dataset
    train, test = train_test_split(data, n_test)
    # seed history with training dataset
    history = [x for x in train]

    model_fit, yhat = arima_forecast2(history, cfg, len(test)-1)
    error = measure_rmse(test, yhat)

    return error, model_fit

# score a model, return None on failure
def score_model(data, n_test, cfg, arima, debug=False):
    result = None
    # convert config to a key
    key = str(cfg)
    # show all warnings and fail on exception if debugging
    if debug:
        result = walk_forward_validation(data, n_test, cfg, arima)
    else:
        # one failure during model validation suggests an unstable config
        try:
            # never show warnings when grid searching, too noisy
            with catch_warnings():
                filterwarnings("ignore")
                result = walk_forward_validation(data, n_test, cfg, arima)
        except:
            error = None
    # check for an interesting result
    # if result is not None:
    #     print('> Model[%s] RMSE = %.7f' % (key, result[0]))
    return (key, result)

# grid search configs
def grid_search(data, cfg_list, n_test, arima, parallel=True):
    scores = None
    if parallel:
        # execute configs in parallel
        executor = Parallel(n_jobs=cpu_count(), backend='multiprocessing')
        tasks = (delayed(score_model)(data, n_test, cfg, arima) for cfg in cfg_list)
        scores = executor(tasks)
    else:
        scores = [score_model(data, n_test, cfg, arima) for cfg in cfg_list]
    # remove empty results
    scores = [r for r in scores if r[1] != None]
    # sort configs by error, asc
    scores.sort(key=lambda tup: tup[1])
    return scores

# create a set of sarima configs to try
def arima_configs():
    models = list()
    # define config lists
    p_params = [1, 2,5,10]
    d_params = [1]
    q_params = [1,2,5,10]
    t_params = ['nc', 'c']
    # t_params = ['n','c','t','ct']
    # create config instances
    for p in p_params:
        for d in d_params:
            for q in q_params:
                for t in t_params:
                    cfg = [(p,d,q), t]
                    models.append(cfg)
    return models

# create a set of sarima configs to try
def sarima_configs():
    models = list()
    # define config lists
    p_params = [0, 1, 2, 5]
    d_params = [0, 1, 2]
    q_params = [0, 1, 2, 5]
    t_params = ['n','c','t','ct']
    P_params = [0]
    D_params = [0]
    Q_params = [0]
    m_params = [0]
    # create config instances
    for p in p_params:
        for d in d_params:
            for q in q_params:
                for t in t_params:
                    for P in P_params:
                        for D in D_params:
                            for Q in Q_params:
                                for m in m_params:
                                    cfg = [(p,d,q), (P,D,Q,m), t]
                                    models.append(cfg)
    return models

def date_parser(x):
    return pd.to_datetime(x, format="%d/%m/%Y %H:%M")

def load_data(path, dataset):
    # Load data
    df = pd.read_csv(os.path.join(path, dataset), parse_dates=['referenceDate'],
                     date_parser=date_parser)
    return df

if __name__ == '__main__':
    # load dataset
    path = (os.path.join(os.getcwd(), '../models'))
    data_name = 'EURUSD_2020.csv'
    series = load_data(path, data_name)
    data = series['Price'].values
    print(data.shape)
    # data split
    n_test = 12
    search = True
    # model configs
    arima= True
    if arima:
        cfg_list = arima_configs()
    else:
        cfg_list = sarima_configs()
    max_range = 60*24*10
    # grid search
    for i in range(0, 12000, 120):
        if i/120 %10 == 0:
            print('done iteration', i / 120)
        if search:
            scores = grid_search(data[i:i+120], cfg_list, n_test, arima)
            print('done iteration', i/120)
            # list top 3 configs
            for cfg, error in scores[:5]:
                print(cfg, error)
        else:
            error, model_fit = walk_forward_validation(data[i:i+120], n_test, [(2,1,2),"nc"], arima)
            if model_fit:
                print('ar', model_fit.arparams)
                print('ma', model_fit.maparams)
                print('RMSE', error)

