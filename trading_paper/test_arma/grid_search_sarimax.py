from math import sqrt
from multiprocessing import cpu_count
from joblib import Parallel
from joblib import delayed
from warnings import catch_warnings
from warnings import filterwarnings
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.arima_model import ARIMA as ARIMA2
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error, r2_score
import pandas as pd
import numpy as np
import os
import errno
from pmdarima.arima import ADFTest, auto_arima
import matplotlib.pyplot as plt

# import warnings
# from sklearn.exceptions import ConvergenceWarning
# warnings.filterwarnings("error", category=ConvergenceWarning)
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
            print('did not converge, trying ncg')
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

    except ValueError as e:
        print('Exception is:', e)
        yhat = np.ones(n_test+1)
        model_fit2 = False

    return model_fit2, yhat

# root mean squared error or rmse
def measure_rmse(actual, predicted):
    return sqrt(mean_squared_error(actual, predicted))

def measure_rsquared(actual, predicted):
    return r2_score(actual, predicted)

# split a univariate dataset into train/test sets
def train_test_split(data, n_test):
    return data[:-n_test], data[-n_test:]

# walk-forward validation for univariate data
def walk_forward_validation(data, n_test, cfg):
    # split dataset
    train, test = train_test_split(data, n_test)
    # seed history with training dataset
    history = [x for x in train]

    model_fit, yhat = arima_forecast2(history, cfg, len(test)-1)
    try:
        rmse = measure_rmse(test, yhat)
        rsquared = measure_rsquared(test, yhat)
    except ValueError as e:
        print('Exception is:', e)
        rmse = 2
    return rmse, rsquared, model_fit

# score a model, return None on failure
def score_model(data, n_test, cfg, arima, debug=False):
    result = None
    # convert config to a key
    key = str(cfg)
    # show all warnings and fail on exception if debugging
    if debug:
        rmse, rsquared, model_fit  = walk_forward_validation(data, n_test, cfg)
    else:
        # one failure during model validation suggests an unstable config
        try:
            # never show warnings when grid searching, too noisy
            with catch_warnings():
                filterwarnings("ignore")
                rmse, rsquared, model_fit  = walk_forward_validation(data, n_test, cfg)
        except:
            error = None
    # check for an interesting result
    # if result is not None:
    #     print('> Model[%s] RMSE = %.7f' % (key, result[0]))
    return (key, rmse, rsquared)

# grid search configs
def grid_search(data, cfg_list, n_test, arima, parallel=False):
    # scores = None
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
    p_params = [1, 2, 5, 10]
    d_params = [1]
    q_params = [1, 2, 5, 10]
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
    # return pd.to_datetime(x, format="%Y-%m-%d %H:%M")
    return pd.to_datetime(x, format="%m/%d/%y %H:%M")
def load_data(path, dataset):
    # Load data
    df = pd.read_csv(os.path.join(path, dataset), parse_dates=['referenceDate'],
                     date_parser=date_parser)
    df.set_index('referenceDate', inplace = True)
    return df

def subsample(data, num):
    return data.iloc[::num, :].reset_index(drop=True)

def autoarima(data, n_test):
    adf_test = ADFTest(alpha = 0.05)
    print(adf_test.should_diff(data))
    train, test = train_test_split(data, n_test)
    # ‘newton’ for Newton-Raphson
    # ‘nm’ for Nelder-Mead
    # ‘bfgs’ for Broyden-Fletcher-Goldfarb-Shanno (BFGS)
    # ‘lbfgs’ for limited-memory BFGS with optional box constraints
    # ‘powell’ for modified Powell’s method
    # ‘cg’ for conjugate gradient
    # ‘ncg’ for Newton-conjugate gradient
    # ‘basinhopping’ for global basin-hopping solver
    arima_model = auto_arima(train, max_p=30, max_q=30, max_d=5, model='lbfgs', seasonal=True,
                             suppress_warnings=False, random=True, return_valid_fits=False )
    # arima_model = auto_arima(train, error_action='ignore', seasonal=True, m=75)
    print(arima_model.summary())
    print(arima_model)
    yhat = pd.DataFrame(arima_model.predict(n_periods=len(test)),index=test.index)
    yhat.columns=['predicted_price']
    rmse = measure_rmse(test, yhat)
    rsquared = measure_rsquared(test, yhat)
    print(rmse)
    print(rsquared)
    plt.plot(train)
    plt.plot(test)
    plt.plot(yhat)
    plt.show()
    return arima_model

def white_noise_test(series):
    returns = series[1:]/series[:-1]-1
    print(' Ljung-Box Test, if lp-value > 0.05 the current point and lagged point are independent')
    print(sm.stats.acorr_ljungbox(returns, lags=100, return_df=True, boxpierce=True))
    plt.hist(returns, range=(-0.001,0.001), bins=30)
    plt.show()
    sm.graphics.tsa.plot_acf(returns, lags=100)
    plt.show()
    sm.graphics.tsa.plot_pacf(returns, lags=100)
    plt.show()

if __name__ == '__main__':
    # load dataset
    path = (os.path.join(os.getcwd(), '../models'))
    data_name = 'SP.csv'
    subsample_value = 5
    # data split
    n_test = 30
    n_calibrate = 50
    search = False
    ar=1
    ma=1
    n_days = 100 # days to evaluate
    arima = True # use arima or sarima
    auto = True
    max_range = 60 * 24 * n_days
    orig_data = load_data(path, data_name)
    series = subsample(orig_data,subsample_value)


    series = series['Price'].values
    white_noise_test(series)
    returns_s = series[1:] / series[:-1] - 1
    for i in range(0, max_range, n_calibrate):
        autoarima(orig_data[i:i + n_calibrate], n_test)

    if not auto:

        data = series['Price'].values
        print(data.shape)
        # if not doing grid search then print results to file
        if not search:
            try:
                save_dir = os.path.join(os.getcwd(), "results")
                os.makedirs(save_dir)
            except OSError as e:
                if e.errno != errno.EEXIST:
                    raise  # This was not a "directory exist" error..
            file_name = os.path.join(save_dir, 'params.csv')

            text_file = open(file_name, 'w')

            ar_p = ','.join('ar' + str(e) for e in range(1,ar+1))
            ma_p = ','.join('ma' + str(e) for e in range(1,ma+1))
            s = 't,' + ar_p + ',' + ma_p +',rmse, r2 \n'

            text_file.write(s)
            text_file.close()


        if arima:
            cfg_list = arima_configs()
        else:
            cfg_list = sarima_configs()

        # grid search
        for i in range(0, max_range, n_calibrate):
            if search:
                scores = grid_search(data[i:i+n_calibrate], cfg_list, n_test, arima)
                print('done iteration', i/n_calibrate)
                # list top 3 configs
                for cfg, error in scores[:5]:
                    print(cfg, error)
            else:
                rmse, rsquared, model_fit = walk_forward_validation(data[i:i+120], n_test, [(ar,1,ma),"nc"])
                if model_fit:

                    with open(file_name, 'a') as text_file:
                        arparams = ','.join(str(e) for e in model_fit.arparams)
                        maparams = ','.join(str(e) for e in model_fit.maparams)
                        toprint = str(i/120) + ',' + arparams + ',' + maparams +','+str(rmse)+','+ str(rsquared) + '\n'
                        text_file.write(toprint)

            if i/120 %10 == 0:
                print('done iteration', i / 120)
