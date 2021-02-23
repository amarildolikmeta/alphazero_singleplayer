import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import pandas as pd

def get_GBM2(uprice, ppd, seed):
    np.random.seed(seed)
    r=0.0
    sigma = 0.01
    dt = 1 / (365 * ppd)
    bm = np.random.normal(0, np.sqrt(dt))
    ret = uprice * (r * dt + sigma * bm)
    uprice = uprice + ret
    # uprice =100
    return ret, uprice


def get_GBM(uprice, ppd, seed):
    np.random.seed(seed)
    bm = np.random.normal(0, 1)
    r = 0.0
    sigma = 0.06
    dt = 1 / (365 * ppd)
    tmp_exp = r - 0.5 * sigma ** 2
    s = np.exp(tmp_exp * dt + sigma * bm * np.sqrt(dt))
    ret = (s - 1) * uprice
    uprice = uprice * s
    return ret, uprice


def get_BS(ttm, uprice):
    K = 100
    # dt = 1 / (365 * 5)
    sigma = 0.01
    r = 0

    if ttm <= 0:
        ct = max(0, uprice - K)
        delta = 0
        if ct > 0:
            delta = 1
    else:
        Dt = ttm /(3*365)
        d1 = 1 / (sigma * np.sqrt(Dt)) * (np.log(uprice / K) + (r + np.square(sigma) / 2) * Dt)
        d2 = d1 - sigma * np.sqrt(Dt)
        PV = K * np.exp(-r * Dt)
        ct = norm.cdf(d1) * uprice - norm.cdf(d2) * PV
        pt = PV - uprice + ct
        delta = norm.cdf(d1)
    return ct, delta


if __name__ == '__main__':
    # np.random.seed(1)
    returns = []
    ppd = 10
    uprice = [100]
    oprice = []
    rew = []
    delta = []
    TTM = []
    for j in range(100*ppd,-1,-1):
        t = [j]*ppd
        t = [j/ppd]
        TTM += t

    for i,ttm in enumerate(TTM):

        oprice1, delta1 = get_BS(ttm, uprice[i])
        oprice += [oprice1]
        delta += [delta1]
        sd = i * 1000
        ret, uprice1 = get_GBM2(uprice[i], ppd, sd)
        uprice += [uprice1]



    # dataf.to_csv('data_dump.csv')
    plt.plot(uprice)
    plt.show()
    plt.plot(oprice)
    plt.show()
    plt.plot(delta)
    plt.show()
    rew = np.array(oprice[1:])-np.array(oprice[:-1]) - np.array(delta[:-1])*(np.array(uprice[1:-1])-np.array(uprice[:-2]))
    dic = {'underlying': uprice[:-2],
           'option': oprice[:-1],
           'delta': delta[:-1],
           'rew':rew}
    dataf = pd.DataFrame.from_dict(dic)
    plt.plot(rew)
    plt.show()
    print(np.sum(rew))

