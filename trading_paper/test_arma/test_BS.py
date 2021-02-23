import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import pandas as pd


def get_GBM2(uprice, ppd, seed):
    # GBM implemented with Euler Maruyama method,
    # https://en.wikipedia.org/wiki/Euler%E2%80%93Maruyama_method#:~:text=In%20It%C3%B4%20calculus%2C%20the%20Euler,equations%20to%20stochastic%20differential%20equations.
    # questo e quello sotto dovrebbero essere dequivalenti
    np.random.seed(seed)
    r=0.0
    sigma = 0.2
    dt = 1 / (365 * ppd) #rendo il tutto nella stessa unita di misura
    bm = np.random.normal(0, np.sqrt(dt))
    ret = uprice * (r * dt + sigma * bm)
    uprice = uprice + ret
    return ret, uprice


def get_GBM(uprice, ppd, seed):
    # GBM implemented with solution
    # https: // en.wikipedia.org / wiki / Geometric_Brownian_motion
    np.random.seed(seed)
    bm = np.random.normal(0, 1)
    r = 0.0
    sigma = 0.2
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
    sigma = 0.2 #uguale a quello del GBM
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
    ppd = 50  # how many steps per day, the larger the closer the rewards should be to 0
    uprice = [100]  # initial price, shouldn't affect anything
    TTM = []
    for j in range(60, -1, -1):
        #  qui c'é la domanda se far il TTM frazionario oppure solo giorni interi con TTM2 ma non dovrebbe cambiare molto

        t = [j]*ppd
        TTM += t

    TTM2 = []
    for i in range(60*ppd, -1, -1):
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
        sd = i * 1000
        # forse il seed é gestito un po male qua
        np.random.seed()
        sd = np.random.randint(low=0, high=10000000)
        ret, uprice1 = get_GBM2(uprice[i], ppd, seed=sd)
        uprice += [uprice1]

    rew = np.array(oprice[1:])-np.array(oprice[:-1]) -\
          np.array(delta[:-1])*(np.array(uprice[1:-1])-np.array(uprice[:-2]))
    return uprice, oprice, delta, rew


if __name__ == '__main__':
    # np.random.seed(1)
    returns = []
    ppd = 50 # how many steps per day, the larger the closer the rewards should be to 0
    uprice = [100] # initial price, shouldn't affect anything
    TTM = []
    uprice, oprice, delta, rew = generate_data()
    #  qui sotto solo plot
    plt.plot(uprice, label='uprice')
    plt.plot(oprice, label='oprice')
    plt.legend()
    plt.show()
    plt.plot(delta)
    plt.show()
    dic = {'underlying': uprice[:-2],
           'option': oprice[:-1],
           'delta': delta[:-1],
           'rew': rew}
    dataf = pd.DataFrame.from_dict(dic)
    # dataf.to_csv('data_dump.csv')
    plt.scatter([i for i in range(rew.shape[0])], rew, s=0.5)
    plt.show()
    print('return che in media dovrebbero essere circa 0 ', np.sum(rew))

    rs = []
    # Faccio 100 esperimenti
    n = 100
    for i in range(n):
        uprice, oprice, delta, rew = generate_data()
        rs.append(rew[1:-1].sum())

    print("Media:" + str(np.mean(rs)))
    print("CI:+/-" + str(2 * np.std(rs) / np.sqrt(n)))
