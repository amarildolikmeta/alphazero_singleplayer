import pandas as pd
import numpy as np
import joblib
from trading_paper.utils import read_data_forex


class DataFactory:
    dataset = None

    def __init__(self):
        self.dataset = None

    @staticmethod
    def getDataset(args=None):
        if DataFactory.dataset is None:
            DataFactory.read_dataset(args)

        # return DataFactory.dataset.df
        return DataFactory.dataset

    @staticmethod
    def read_dataset(args):
        # X_train, _, _, next_returns, prices, price, _, _, _ = read_data_forex(
        #     dataset=args.dataset, start_date=args.start_date, end_date=args.end_date, date_column='referenceDate',
        #     target_column='Price', window=args.time_lag, test_size=1, subsampling=args.subsampling,
        #     date_format=args.date_format
        # )
        # DataFactory.X = DataFactory.dataset = X_train
        # DataFactory.next_returns = next_returns
        # DataFactory.prices = prices
        # DataFactory.price = price

        test_size = args.rollout_depth if args.rollout_depth > args.search_depth else args.search_depth
        if args.planning_frequency > 1:
            test_size = args.planning_frequency * args.search_depth
        df = read_data_forex(
            dataset=args.dataset, start_date=args.start_date, end_date=args.end_date, date_column='referenceDate',
            target_column='Price', window=args.time_lag, test_size=test_size,
            date_format=args.date_format, use_spread=args.spread)
        # mgr = Manager()
        # ns = mgr.Namespace()
        # ns.df = df
        # DataFactory.dataset = ns
        DataFactory.dataset = df

    @staticmethod
    def get_returns(start_date):
        data = DataFactory.getDataset()
        try:
            returns = data['Return'].loc[start_date]
        except:
            returns = data['Return'].loc[(data.index >= start_date)]
            start_date = returns.index[0]
            returns = returns.iloc[0]
        return np.array(returns), start_date

    @staticmethod
    def next_returns(start_date, horizon):
        data = DataFactory.getDataset()
        data = data['rets'].loc[(data.index >= start_date)]
        next_returns = data.iloc[:horizon]
        dates = data.iloc[1:horizon +1].index
        return next_returns.values, dates

    @staticmethod
    def next_prices(start_date, horizon):
        data = DataFactory.getDataset()
        data = data['Price'].loc[(data.index >= start_date)]
        next_prices= data.iloc[:horizon]
        dates = data.iloc[1:horizon+1].index
        return next_prices.values, dates

    @staticmethod
    def next_spread(start_date, horizon):
        data = DataFactory.getDataset()
        data = data['Spread'].loc[(data.index >= start_date)]
        next_prices = data.iloc[:horizon]
        dates = data.iloc[1:horizon + 1].index
        return next_prices.values, dates


    @staticmethod
    def get_price(start_date):
        data = DataFactory.getDataset()
        try:
            prices = data['CurrentPrice'].loc[start_date]
        except:
            prices = data['CurrentPrice'].loc[(data.index >= start_date)]
            start_date = prices.index[0]
            prices = prices.iloc[0]
        return np.array(prices), start_date

    @staticmethod
    def get_prices(start_date):
        data = DataFactory.getDataset()
        try:
            prices = data['Price'].loc[start_date]
        except:
            prices = data['Price'].loc[(data.index >= start_date)]
            start_date = prices.index[0]
            prices = prices.iloc[0]
        return np.array(prices), start_date


    @staticmethod
    def get_windows(until, subsampling=1, hourly=False, spread=False):
        data = DataFactory.getDataset()
        columns = ['Return', 'nextReturns']
        next_spreads = None
        if spread:
            columns.append("nextSpreads")
        data = data[columns].loc[(data.index <= until)]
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
        if spread:
            next_spreads = np.stack(data['nextSpreads'].values)
        #dates = data.index
        if subsampling > 1:
            n = next_neturns.shape[0] // subsampling
            indices = np.random.choice(next_neturns.shape[0], n, replace=False)
            next_neturns = next_neturns[indices]
            returns = returns[indices]
            if spread:
                next_spreads = next_spreads[indices]
        #    dates = dates[indices]
        returns = returns[:-returns.shape[1]]
        next_neturns = next_neturns[:-returns.shape[1]]
        if spread:
            next_spreads = next_spreads[:-returns.shape[1]]
        return returns, next_neturns, next_spreads#, dates
