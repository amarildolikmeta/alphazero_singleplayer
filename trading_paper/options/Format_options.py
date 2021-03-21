import os
import pandas as pd
import numpy as np
from scipy.stats import norm
from scipy import optimize


def date_parser(x):
    return pd.to_datetime(x, format= "%d/%m/%Y %H:%M")

def get_BS(sigma, params):
    r = params['r']
    Dt = params['ttm']
    K = params['K']
    uprice = params['uprice']
    call_price = params['call_price']

    d1 = 1 / (sigma * np.sqrt(Dt)) * (np.log(uprice / K) + (r + np.square(sigma) / 2) * Dt)
    d2 = d1 - sigma * np.sqrt(Dt)
    PV = K * np.exp(-r * Dt)
    ct = norm.cdf(d1) * uprice - norm.cdf(d2) * PV
    pt = PV - uprice + ct
    dt = norm.cdf(d1)
    return dt
    
def get_vol(sigma, params):
    r = params['r']
    Dt = params['ttm']
    call_price = params['call_price']
    K = params['K']
    uprice = params['uprice']

    d1 = 1 / (sigma * np.sqrt(Dt)) * (np.log(uprice / K) + (r + np.square(sigma) / 2) * Dt)
    d2 = d1 - sigma * np.sqrt(Dt)
    PV = K * np.exp(-r * Dt)
    ct = norm.cdf(d1) * uprice - norm.cdf(d2) * PV

    to_minimize = (call_price - ct)**2
    return to_minimize

expiry = date_parser('18/03/2021 16:00')
K = 87
instrument = 'SX7E'
underlying = pd.read_csv(instrument + '.csv' , parse_dates=['Dates'], date_parser=date_parser)
option_price = pd.read_csv(instrument+ '_' +str(K)+'.csv', parse_dates=['Dates'], date_parser=date_parser)

r = 0.
vol = [0.07]
delta = []
ttm = []
underlying_mod = underlying[(underlying['Dates'] >= option_price['Dates'][0])].reset_index(drop=True)
for t in range(0, len(underlying_mod)):
    assert underlying_mod['Dates'][t] == option_price['Dates'][t]
    ttm += [(expiry - underlying_mod['Dates'][t]).total_seconds()/(365*24*60*60)]
    call_price = option_price['Mid'][t]
    uprice = underlying_mod['Open'][t]

    params={'call_price': call_price, 'ttm': ttm[t], 'uprice':uprice, 'K':K, 'r':r}
    res2 = optimize.minimize_scalar(get_vol, args=params, bounds=(0.009,3), method='bounded')
    vol += [res2.x]
    delta += [get_BS(res2.x, params)]

option_price['IMV'] = vol[1:]
option_price['TTM'] = ttm
option_price['delta'] = delta
option_price['uprice'] = underlying_mod['Open']
option_price['K'] = np.ones(option_price.shape[0])*K
option_price.to_csv(instrument+str(K)+'vol.csv')