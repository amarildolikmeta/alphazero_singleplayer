import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import pandas as pd


def get_GBM2(uprice, ppd):
    # GBM implemented with Euler Maruyama method,
    # https://en.wikipedia.org/wiki/Euler%E2%80%93Maruyama_method#:~:text=In%20It%C3%B4%20calculus%2C%20the%20Euler,equations%20to%20stochastic%20differential%20equations.
    # questo e quello sotto dovrebbero essere dequivalenti
    r=0.0
    sigma = 0.6
    dt = 1 / (365 * ppd) #rendo il tutto nella stessa unita di misura
    bm = np.random.normal(0, 1)
    ret = uprice * (r * dt + sigma * bm * np.sqrt(dt))
    uprice = uprice + ret
    return ret, uprice


def get_GBM(uprice, ppd):
    # GBM implemented with solution
    # https: // en.wikipedia.org / wiki / Geometric_Brownian_motion
    bm = np.random.normal(0, 1)
    r = 0.0
    sigma = 0.6
    dt = 1 / (365 * ppd) #rendo il tutto nella stessa unita di misura
    tmp_exp = r - 0.5 * sigma ** 2
    s = np.exp(tmp_exp * dt + sigma * bm * np.sqrt(dt))
    ret = (s - 1) * uprice
    uprice = uprice * s
    return ret, uprice


def get_BS(ttm, uprice):
    # Black and scholes model for call option price
    #     https://en.wikipedia.org/wiki/Black%E2%80%93Scholes_model
    K = 100 #strike price, non toccare
    # dt = 1 / (365 * 5)
    sigma = 0.6 #uguale a quello del GBM
    r = 0 #tenendolo a zero dovrebbe semplificare le cose

    if ttm <= 0:
        ct = max(0, uprice - K)
        delta = 0
        if ct > 0:
            delta = 1
    else:
        Dt = ttm /(365) #rendo il tutto nella stessa unita di misura
        d1 = 1 / (sigma * np.sqrt(Dt)) * (np.log(uprice / K) + (r + np.square(sigma) / 2) * Dt)
        d2 = d1 - sigma * np.sqrt(Dt)
        PV = K * np.exp(-r * Dt)
        ct = norm.cdf(d1) * uprice - norm.cdf(d2) * PV
        pt = PV - uprice + ct
        delta = norm.cdf(d1)
    return ct, delta


def generate_data():
    ppd = 17  # how many steps per day, the larger the closer the rewards should be to 0
    uprice = [100]  # initial price, shouldn't affect anything
    TTM = []
    days = 100
    for j in range(days, -1, -1):
        #  qui c'é la domanda se far il TTM frazionario oppure solo giorni interi con TTM2 ma non dovrebbe cambiare molto

        t = [j]*ppd
        TTM += t

    TTM2 = []
    for i in range(days*ppd, -1, -1):
        t = [i/ppd]
        TTM2 += t
    oprice = []
    rew = []
    delta = []


    # Scegliere qui tra TTM e TTM2, danno risultati abbastanza diversi anche se non me lo aspettavo
    for i, ttm in enumerate(TTM2):

        oprice1, delta1 = get_BS(ttm, uprice[i])
        oprice += [oprice1]
        delta += [delta1]

        ret, uprice1 = get_GBM2(uprice[i], ppd)
        uprice += [uprice1]

    rew = np.array(oprice[1:])-np.array(oprice[:-1]) -\
          np.array(delta[:-1])*(np.array(uprice[1:-1])-np.array(uprice[:-2]))
    return uprice, oprice, delta, rew


if __name__ == '__main__':
    # np.random.seed(1)
    returns = []
    ppd = 140 # how many steps per day, the larger the closer the rewards should be to 0
    uprice = [100] # initial price, shouldn't affect anything
    TTM = []
    uprice, oprice, delta, rew = generate_data()
    print('oprice', oprice[1])
    #  qui sotto solo plot
    # plt.plot(uprice, label='uprice')
    # plt.plot(oprice, label='oprice')
    # plt.legend()
    # plt.show()
    # plt.plot(delta)
    # plt.show()
    # dic = {'underlying': uprice[:-2],
    #        'option': oprice[:-1],
    #        'delta': delta[:-1],
    #        'rew': rew}
    # dataf = pd.DataFrame.from_dict(dic)
    # dataf.to_csv('data_dump.csv')
    plt.scatter([i for i in range(rew.shape[0])], rew, s=0.5)
    # plt.ylim([-0.001, 0.05])
    plt.show()
    print('return che in media dovrebbero essere circa 0 ', np.sum(rew))

    rs = []
    # Faccio n esperimenti
    n = 10
    np.random.seed(10)
    for i in range(n):
        uprice, oprice, delta, rew = generate_data()
        plt.scatter([i for i in range(rew.shape[0])], rew, s=0.5)
        plt.ylim([-0.01, 0.03])
        plt.show()
        rs.append(rew[1:-1].sum())

    print("Media:" + str(np.mean(rs)))
    print("CI:+/-" + str(2 * np.std(rs) / np.sqrt(n)))
