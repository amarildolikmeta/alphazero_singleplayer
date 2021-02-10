import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import errno
import os
import ntpath
import seaborn as sns
from datetime import datetime, timedelta


def data_p(path, initial_price):
    df = pd.read_csv(path)
    if not df.empty:
        pre, ext = os.path.splitext(path)
        spath, s_num = ntpath.split(pre)
        try:
            spath = os.path.join(spath, "images")
            os.makedirs(spath)
        except OSError as e:
            if e.errno != errno.EEXIST:
                raise  # This was not a "directory exist" error..
        file_name = os.path.join(spath, s_num )

        if bool(initial_price):
            plot_policy_actions(df, file_name)
            plot_reward(df, file_name, initial_price)
            if df.shape[0]<=100:
                plot_trading(df, file_name, initial_price)
        else:
            plot_hedging(df, file_name)
    else:
        print("empty dataframe, removing ")
        os.remove(path)

def plot_hedging(df, save_path):

    plt.plot(df['d'],  "-b", label="delta hedge\nret="+str(df['r_d'].sum(0)))
    plt.plot(df['a'],  "-r", label="action\nret="+ str(df['r'].sum(0)))
    plt.legend(loc="upper left")

    plt.savefig(save_path)
    plt.close()

def plot_reward(df, save_path, initial_price):
    df = df.append(pd.Series(0, index=df.columns), ignore_index=True)
    price = [initial_price]
    for i, perc in enumerate(df[df.columns[-3]]):
        price.append(price[i] * (1 + perc))
    df['price'] = price[:-1]

    cr = [0]
    # modify this if the reward goes through some normalization function
    for rew in df['r'][:-1]:
        norm = rew
        cr.append(cr[-1] + norm)

    df['Cum_rew'] = cr

    fig, host = plt.subplots()
    fig.subplots_adjust(right=0.75)

    par1 = host.twinx()

    tkw = dict(size=4, width=1.5)


    p3, = host.plot(df['price'], "b-", label="Stock price", zorder=1)
    p1, = par1.plot(df['Cum_rew'], "m-", label="Cumulated Rewards")

    # host.set_xlim(0, 2)
    # host.set_ylim(99.5, 100.5)
    # par1.set_ylim(-0.009, 0.009)

    host.set_xlabel("Timesteps")
    host.set_ylabel("Stock price")
    par1.set_ylabel("Cumulated Rewards")

    par1.yaxis.label.set_color(p1.get_color())
    host.tick_params(axis='y', colors=p3.get_color(), **tkw)
    host.ticklabel_format(useOffset=False)
    host.yaxis.label.set_color(p3.get_color())

    par1.tick_params(axis='y', colors=p1.get_color(), **tkw)
    host.tick_params(axis='x', **tkw)
    # plt.ticklabel_format(axis="y", style="plain", scilimits=(0, 0))
    xint = range(0,df.shape[0]+1)
    plt.xticks(xint)
    # plt.show()
    # folder= os.path.dirname(os.path.abspath(path))
    # save_path
    plt.savefig(save_path + 'reward.png')

    plt.close()

def plot_trading(df, save_path, initial_price):
    df = df.append(pd.Series(0, index=df.columns), ignore_index=True)
    price = [initial_price]
    for i, perc in enumerate(df[df.columns[-3]]):
        price.append(price[i] * (1 + perc))
    df['price'] = price[:-1]

    cr = [0]
    # modify this if the reward goes through some normalization function
    for rew in df['r'][:-1]:
        norm = rew
        cr.append(cr[-1] + norm)

    df['Cum_rew'] = cr

    fig, host = plt.subplots()
    fig.subplots_adjust(right=0.75)

    par1 = host.twinx()

    tkw = dict(size=4, width=1.5)

    df['Signal'] = df['a'] - df['a'].shift(1)
    df['Signal'].iat[0] = df['a'].iloc[0]

    p3 = host.scatter(df.index[(df['Signal'] < 0) & (df['a'] != 0)], df['price'][(df['Signal'] < 0) & (df['a'] != 0)], marker="v", color='r', zorder=2)
    p3 = host.scatter(df.index[(df['Signal'] > 0) & (df['a'] != 0)], df['price'][(df['Signal'] > 0) & (df['a'] != 0)], marker="^", color='g', zorder=2)
    p3 = host.scatter(df.index[(df['Signal'] != 0) & (df['a'] == 0)], df['price'][(df['Signal'] != 0) & (df['a'] == 0)], marker="o", color='k', zorder=2)

    p3, = host.plot(df['price'], "b-", label="Stock price", zorder=1)
    p1, = par1.plot(df['Cum_rew'], "m-", label="Cumulated Rewards")

    # host.set_xlim(0, 2)
    # host.set_ylim(99.5, 100.5)
    # par1.set_ylim(-0.009, 0.009)

    host.set_xlabel("Timesteps")
    host.set_ylabel("Stock price")
    par1.set_ylabel("Cumulated Rewards")

    par1.yaxis.label.set_color(p1.get_color())
    host.tick_params(axis='y', colors=p3.get_color(), **tkw)
    host.ticklabel_format(useOffset=False)
    host.yaxis.label.set_color(p3.get_color())

    par1.tick_params(axis='y', colors=p1.get_color(), **tkw)
    host.tick_params(axis='x', **tkw)
    # plt.ticklabel_format(axis="y", style="plain", scilimits=(0, 0))
    xint = range(0,df.shape[0]+1)
    plt.xticks(xint)
    # plt.show()
    # folder= os.path.dirname(os.path.abspath(path))
    # save_path
    plt.savefig(save_path + 'trading_path.png')

    plt.close()


def plot_policy_actions(df, folder):
    def date_parser(x):
            return pd.to_datetime(x, format='%Y-%m-%d %H:%M:%S')

    dates = df['t']
    dates = date_parser(dates)
    actions = df['a']
    list_days = dates.dt.strftime('%Y-%m-%d')
    list_test_days = list(dict.fromkeys(list_days))


    # l_minutes = dates.dt.strftime('%H-%M')
    # minutes = list(dict.fromkeys(l_minutes))

    day_length = 60 * 24
    minut = datetime.strptime('00:00', "%H:%M")
    minutes = []
    for t in range(0, day_length):
        minutes += [minut.strftime('%H-%M')]
        minut = minut+ timedelta(minutes=1)

    # l_minutes = minutes.strftime('%H-%M')
    # minutes = list(dict.fromkeys(l_minutes))

    m_max = int(max(dates.dt.strftime('%H-%M'))[-2:])
    h_max = int(max(dates.dt.strftime('%H-%M'))[:2])
    m_min = int(min(dates.dt.strftime('%H-%M'))[-2:])
    h_min = int(min(dates.dt.strftime('%H-%M'))[:2])

    def policy_visualisation(actions, dates_set):
        dates_set = dates_set.reset_index(drop=True)
        actions_by_day = np.zeros((len(list_test_days), day_length))
        mask = np.zeros_like(actions_by_day)
        current_day = dates_set[0].strftime('%Y-%m-%d')
        day_idx = 0
        for i in range(len(actions)):
            if dates_set[i].strftime('%Y-%m-%d') != current_day:
                current_day = dates_set[i].strftime('%Y-%m-%d')
                day_idx += 1
            m = dates_set[i].minute
            h = dates_set[i].hour
            hm_idx = int(m + h*60)
            actions_by_day[day_idx, hm_idx] = actions[i]
            mask[day_idx, hm_idx] = 1
        mask = 1 - mask
        return actions_by_day, mask

    actions_by_day, mask = policy_visualisation(actions.values, dates)

    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor('white')
    ac = pd.DataFrame(actions_by_day, index=list_test_days, columns=minutes)
    g = sns.heatmap(ac, mask=mask, cmap="YlGnBu")
    g.set_facecolor('xkcd:salmon')
    plt.savefig(folder+'actions.png')

if __name__ == '__main__':
    # path ='/Users/edoardovittori/Code/alphazero_singleplayer/Results_10022021/Trading/DPW/gbm/12451994743687502326.csv'
    path = '/Users/edoardovittori/Code/alphazero_singleplayer/Results_10022021/Trading/DPW/vasicek/4655568032282097671.csv'
    # path ='/Users/edoardovittori/Code/alphazero_singleplayer/Results_10022021/Trading/P_UCT/vasicek/4052485137083167853.csv'
    data_p(path, 100)
