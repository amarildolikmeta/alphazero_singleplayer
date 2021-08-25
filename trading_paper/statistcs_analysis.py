import os
import pandas as pd
import numpy as np
import argparse
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.transforms import BlendedGenericTransform
import matplotlib.colors

plt.rcParams.update({'font.size': 14})

from pathlib import Path
import statistics

def avg(all_groups):
    return [statistics.mean(i) for i in zip(*all_groups)]

def stdev(all_groups):
    return [statistics.stdev(i) for i in zip(*all_groups)]

def cum_list(data):
    return [np.cumsum(ar) for ar in data]

def boot(col):
    sample_avg = []
    alpha = 0.99
    num_samples = 100
    for n in range(0, num_samples):
        sample = np.random.choice(col, size=len(col), replace=True)
        sample_avg += [np.average(np.array(sample))]
    order = np.sort(sample_avg)
    lower = np.percentile(order, 100 * (1 - alpha) / 2)
    upper = np.percentile(order, 100 * (alpha + ((1 - alpha) / 2)))
    return lower, upper

def confidence_bootstrap(data):
    conf_boot_lower = []
    conf_boot_upper = []
    if type(data) is list:
        for i in range(0,len(data[0])):
            col = [row[i] for row in data]
            lower, upper = boot(col)
            conf_boot_lower += [lower]
            conf_boot_upper += [upper]
    return conf_boot_lower, conf_boot_upper

def hist_plot(sum_rew, sum_rew_d, title, ra, mult_path, sum_costs, sum_costs_d):
    bin_list = [-0.35, -0.3, -0.25, -0.2, -0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35]
    x = np.array(sum_rew) - np.array(sum_rew_d)
    limit = np.min([np.abs(np.min(x)), np.max(x)])
    bins = list(np.arange(-limit, limit + limit / 15, 2 * limit / 15))
    N, bins, patches = plt.hist(x, density=True, facecolor='red', alpha=0.5, bins=bins[1:], rwidth=0.9, align='left')
    for i in range(0, len(bins) - 1):
        if bins[i] > 0:
            patches[i].set_facecolor('blue')
    grz = mpatches.Patch(color='blue', alpha=0.5, label="Return MCTS -  Delta>0")
    lsz = mpatches.Patch(color='red', alpha=0.5, label="Return MCTS - Delta<0")
    # plt.legend(handles=[grz,lsz], loc='upper left', frameon="False")
    Path("images").mkdir(parents=True, exist_ok=True)
    filename1 = os.path.join('images', "hist_rew_" + str(ra) + "_mult_train_" + str(mult_path) + ".pdf")
    plt.title(title)
    plt.savefig(filename1)
    plt.clf()
    # plt.show()

    bin_list2 = [0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25, 0.275, 0.3, 0.325, 0.35, 0.375]
    # plt.hist(sum_costs, density=True, facecolor='blue', bins=bin_list2, alpha=0.5, edgecolor='black', rwidth=0.5, label="MCTS Hedge")
    # plt.hist(sum_costs_d, density=True, facecolor='orange', bins=bin_list2, alpha=0.5, edgecolor='black', rwidth=0.5, label="Delta Hedge")
    plt.hist([sum_costs, sum_costs_d], density=True, color=['blue', 'orange'], alpha=0.5, bins=bin_list2, rwidth=0.9,
             label=["Costs MCTS", "Costs Delta"])
    plt.legend(loc='upper right', frameon="False")
    filename2 = os.path.join('images', "hist_costs_" + str(ra) + "_mult_train_" + str(mult_path) + ".pdf")
    plt.title(title)
    plt.savefig(filename2)
    plt.clf()

def hist_plot_pareto(sum_rew, sum_rew_d, sum_costs, sum_costs_d, colors, counter, ra, root, mult_path, ax4, ax5, fig5):
    start = root.find('000') + 4
    met = root[start:start + 2]

    agent_ret = np.average(sum_rew)
    delta_ret = np.average(sum_rew_d)
    agent_ret_var = np.var(sum_rew)
    delta_ret_var = np.var(sum_rew_d)
    y = agent_ret - delta_ret
    x = agent_ret_var - delta_ret_var
    ax4.scatter( x, y, s=30**2, c=colors[counter])

    ax4.annotate("cos"+ str(mult_path) + met+ra, ( x , y), alpha=0.6)
    # ax4.scatter(delta_ret_var, delta_ret, s=30**2, c='blue')
    # ax4.annotate( ra, ( z, delta_ret))
    # limit = np.min([np.abs(np.min(x)), np.max(x)])

    # plt.legend(handles=[grz,lsz], loc='upper left', frameon="False")
    Path("images").mkdir(parents=True, exist_ok=True)
    # filename1 = os.path.join('images', "hist_rew_" + str(ra) + "_mult_train_" + str(mult_path) + ".pdf")
    # ax4.title(title)
    # plt.savefig(filename1)
    # plt.clf()
    # plt.show()

    agent_costs = np.average(sum_costs)
    delta_costs = np.average(sum_costs_d)
    agent_costs_var = np.var(sum_costs)
    delta_costs_var = np.var(sum_costs_d)

    y2 = agent_costs - delta_costs
    x2 = agent_costs_var - delta_costs_var
    ax5.scatter(x, y2, s=30 ** 2, c=colors[counter])
    ax5.annotate("cos" + str(mult_path) + met + ra, (x, y2), alpha=0.6)

    # ax5.legend(loc='upper right', frameon="False")
    filename2 = os.path.join('images', "hist_costs_" + str(ra) + "_mult_train_" + str(mult_path) + ".pdf")
    # ax5.title(title)
    fig5.savefig(filename2)
    # plt.clf()

def calculate_info(sum_rew, sum_rew_d, sum_costs, sum_costs_d, root, mult_path):
    start = root.find('000') + 4
    met = root[start:start + 2]

    agent_ret = np.average(sum_rew)
    delta_ret = np.average(sum_rew_d)
    agent_ret_var = np.var(sum_rew)
    delta_ret_var = np.var(sum_rew_d)
    y = agent_ret - delta_ret
    x = agent_ret_var - delta_ret_var

    agent_costs = np.average(sum_costs)
    delta_costs = np.average(sum_costs_d)

    y2 = agent_costs - delta_costs

    return [mult_path, x, y, y2]

def plot_cum_rew(all_actions, all_rew, results, rew_costs_d, plt_l, plt_u, name, rt, ra, mult_path):
    # Create new figure and two subplots, sharing both axes
    fig3, (ax3, ax4) = plt.subplots(1, 2, sharey=False, figsize=(10, 5))

    conf_lower_actions, conf_upper_actions = confidence_bootstrap(all_actions)
    ys_a = np.array(avg(all_actions))
    ax3.plot(results['d'][plt_l:plt_u], color='b', alpha=0.9, linewidth=0.9)
    AXIS_FONT_SIZE = 20
    ax3.plot(ys_a, 'r', linewidth=0.8)
    ax3.fill_between(list(range(0, len(all_actions[0]))), conf_lower_actions, conf_upper_actions, alpha=0.5, color='r',
                     linewidth=0)


    ax3.set_ylabel('Hedging portfolio', fontsize=AXIS_FONT_SIZE)

    conf_rew_lower, conf_rew_upper = confidence_bootstrap(np.cumsum(all_rew, axis=1).tolist())
    ys = np.cumsum(avg(all_rew))
    ax4.plot(np.cumsum(rew_costs_d), color='b', alpha=0.9, label='Delta', linewidth=1.1)
    ax4.plot(ys, 'r', label='MCTS', linewidth=0.8)
    ax4.fill_between(list(range(0, len(all_rew[0]))), conf_rew_lower, conf_rew_upper, alpha=0.3, color='r', linewidth=0.1)
    ax4.set_ylabel('Return', fontsize=AXIS_FONT_SIZE)
    ax4.yaxis.tick_right()

    # ax3.grid(True)
    # ax4.grid(True)

    TICKS_FONT_SIZE = 16
    ax3.set_xlabel('Time-steps', fontsize=AXIS_FONT_SIZE)
    ax4.set_xlabel('Time-steps', fontsize=AXIS_FONT_SIZE)
    ax3.tick_params(labelsize=TICKS_FONT_SIZE)
    ax4.tick_params(labelsize=TICKS_FONT_SIZE)
    ax3.ticklabel_format(style='sci', scilimits=(0, 0), axis='y')
    ax3.yaxis.offsetText.set_fontsize(TICKS_FONT_SIZE + 2)
    fig3.legend(bbox_to_anchor=(0.835, 1), loc='upper center',
                bbox_transform=BlendedGenericTransform(fig3.transFigure, ax3.transAxes))

    # Add legend
    # fig3.legend((line3, line4),
    #             ('label 3', 'label 4'),
    #             loc = 'upper center',
    #             bbox_to_anchor = [0.5, -0.05],
    #             bbox_transform = BlendedGenericTransform(fig3.transFigure, ax3.transAxes))
    # # Make space for the legend beneath the subplots
    plt.subplots_adjust(bottom=0.2)

    Path("images").mkdir(parents=True, exist_ok=True)

    filename1 = os.path.join('images', name + "_cum_rew_" + rt + ra + "f_" + str(mult_path) +".png")
    # filename2 = os.path.join('images', name + "_action_" + rt + ra + ".pdf")

    fig3.savefig(filename1)
    fig3.clf()
    plt.close(fig3)

def print_data(sum_rew, sum_rew_d, sum_costs, sum_costs_d, name, name2, ra):
    f = open("guru99.txt", "a")
    delta_rew = np.array(sum_rew) - np.array(sum_rew_d)
    lower_rew, upper_rew = boot(delta_rew)

    delta_costs = np.array(sum_costs) - np.array(sum_costs_d)
    lower_costs, upper_costs = boot(delta_costs)

    if name2 == name:
        f.write(ra + ',')
        # We are printing delta pl +- 99% conf interval and costs +- 99% confidence interval
        print('&', "{:.4f}".format((np.average(delta_rew))), '&',
              "{:.4f}".format(((upper_rew-lower_rew)/2)), '&',
              "{:.4f}".format((np.average(delta_costs))), '&',
              "{:.4f}".format(((upper_costs-lower_costs)/2)), end = " ")
    else:
        f.write('\n' + ra + ',')
        print('\\\\ \n', name, '&', "{:.4f}".format((np.average(delta_rew))), '&',
              "{:.4f}".format(((upper_rew - lower_rew) / 2)), '&',
              "{:.4f}".format((np.average(delta_costs))), '&',
              "{:.4f}".format(((upper_costs - lower_costs) / 2)), end=" ")
    name2 = name
    f.close()
    return name2


# print('ret no costs        ,', np.average(sum_rew_nocosts), ', delta ,', np.average(sum_rew_nocosts_d))
# print('ret-var no costs    ,', np.var(sum_rew_nocosts), ', delta ,', np.var(sum_rew_nocosts_d))
# print('ret-vola no costs   ,', np.average(var_rew_nocosts), ', delta ,', np.average(var_rew_nocosts_d))
#
# print('sum costs           ,', np.average(sum_costs), ', delta ,', np.average(sum_costs_d),",", bool(np.average(sum_costs) < np.average(sum_costs_d)))
# print('ret original reward ,', np.average(sum_orig_rew), ', delta ,', np.average(sum_orig_rew_d),",", bool(np.average(sum_orig_rew) > np.average(sum_orig_rew_d)))
# print('ret-vola costs      ,', np.average(var_rew), ', delta ,', np.average(var_rew_d),",",  bool(np.average(var_rew_d) > np.average(var_rew)))
# print('return with costs   ,', np.average(sum_rew), ', delta ,', np.average(sum_rew_d),",", bool(np.average(sum_rew) > np.average(sum_rew_d)))
# print('ret-var costs       ,', np.var(sum_rew), ', delta ,', np.var(sum_rew_d),",", bool(np.var(sum_rew) < np.var(sum_rew_d)))

def run_script(paramdict):
    results_script = []
    sum_rew_tot = []
    sum_costs_tot=[]
    all_actions_tot = []
    root_tot=[]

    mypath = os.path.join("..", "logs", str(paramdict['file_name']))
    # remember to set mult correctly!!
    # TAN 0.2, ICLN 0.01, SX7E 0.05, SPX 0.25
    paths = []


    paths_orig = []


    name = 'hey'
    name2 = 'hello'
    counter = 0

    if paramdict['mult_value'] == 0:
        print("reading mult from path")
        mult = 0
    else:
        mult = paramdict['mult_value']
        print("mult will be", mult)

    if paramdict['plot_pareto']==True:
        fig5, (ax4, ax5) = plt.subplots(1, 2, sharey=False, figsize=(40, 20))
        colors = ['red', 'green', 'purple', 'orange', 'cyan', 'maroon', 'peru', 'magenta' ,'olive', 'grey', 'yellow', 'black', 'red', 'green', 'purple', 'orange', 'cyan', 'maroon', 'peru', 'magenta' ]

    # print(mypath)
    for root, dirs, files in os.walk(mypath):
        # print(mypath)
        if root.endswith('state_action'):
            plt_l = 0
            plt_u = -1
            # print(root)
            sum_rew_nocosts = []
            sum_rew_nocosts_d = []
            sum_costs = []
            sum_costs_d = []
            sum_rew = []
            sum_rew_d = []
            var_rew = []
            var_rew_d = []
            sum_orig_rew = []
            sum_orig_rew_d = []
            risk_aversion=0
            rew_nocosts_d=0
            var_rew_nocosts = []
            var_rew_nocosts_d =[]
            all_rew = []
            all_actions = []
            rew_costs_d = []

            start = root.find('ra_')
            start1 = start + 3
            end1 = root.find('v_')
            ra = str(float(root[start1:end1-1]))

            start2 = len(mypath)
            end2 = root.find('vol')
            name = str(root[start2:end2])
            rt = str(root[end2 + 8 : start - 1])

            # fee = root.find('f_')
            # fee =str(root[fee+2:fee+6])

            title = str(root[start2:end1])
            mult_path=0

            for name_file in files:

                if name_file.endswith((".csv")):
                    to_open = os.path.join(root, name_file)
                    # print(to_open)
                    results = pd.read_csv(to_open)
                    start = to_open.find('f_') + 2
                    end = to_open.find('state_action') - 1
                    mult_path = float(to_open[start: end])
                    if paramdict['mult_value'] == 0:
                        mult = mult_path
                    else:
                        mult = paramdict['mult_value']
                        # fees = mult_path


                    if not results.empty:
                        # print('fees multiplier', mult)
                        # u_p	o_p	d	c_p	ttm	r_d	a r
                        o_diff = results['o_p'][1:].values-results['o_p'][:-1].values
                        u_diff = results['u_p'][1:].values-results['u_p'][:-1].values
                        # action
                        rew_nocosts = o_diff - results['a'][:-1].values*u_diff
                        ac_diff = results['a'][1:].values-results['a'][:-1].values
                        costs = mult*(np.abs(ac_diff) + 0.01 * np.square(ac_diff))
                        costs = np.append(0,costs[:-1])
                        rew_costs = rew_nocosts - costs
                        ra_reward = rew_costs - risk_aversion * np.square(rew_costs)

                        # delta
                        rew_nocosts_d = o_diff - results['d'][:-1].values*u_diff
                        ac_diff_d = results['d'][1:].values-results['d'][:-1].values
                        costs_d = mult*(np.abs(ac_diff_d) + 0.01 * np.square(ac_diff_d))
                        costs_d = np.append(0, costs_d[:-1])
                        rew_costs_d = rew_nocosts_d - costs_d
                        ra_reward_d = rew_costs_d - risk_aversion * np.square(rew_costs_d)

                        sum_rew_nocosts += [np.sum(rew_nocosts)]
                        sum_rew_nocosts_d += [np.sum(rew_nocosts_d)]
                        var_rew_nocosts += [np.var(rew_nocosts)]
                        var_rew_nocosts_d += [np.var(rew_nocosts_d)]

                        sum_costs += [np.sum(costs)]
                        sum_costs_d += [np.sum(costs_d)]
                        sum_rew += [np.sum(rew_costs)]
                        sum_rew_d += [np.sum(rew_costs_d)]
                        var_rew += [np.var(rew_costs)]
                        var_rew_d += [np.var(rew_costs_d)]
                        sum_orig_rew += [np.sum(results['r'].values)]
                        sum_orig_rew_d += [np.sum(results['r_d'].values)]

                        all_rew +=[rew_costs]
                        all_actions += [results['a'][plt_l:plt_u].values]

            if paramdict['plot'] == True and paramdict['plot_hist']==False:
                plot_cum_rew(all_actions, all_rew, results, rew_costs_d, plt_l, plt_u, name, rt, ra, mult_path)
                name2 = print_data(sum_rew, sum_rew_d, sum_costs, sum_costs_d, name, name2, ra)

            if paramdict['plot_hist']==True:
                # hist_plot(sum_rew, sum_rew_d)
                hist_plot(sum_rew, sum_rew_d, title, ra, mult_path, sum_costs, sum_costs_d)

            if paramdict['plot_pareto']==True:
                hist_plot_pareto(sum_rew, sum_rew_d, sum_costs, sum_costs_d, colors, counter, ra, root, mult_path, ax4,
                                 ax5, fig5)

            results_script += [calculate_info(sum_rew, sum_rew_d, sum_costs, sum_costs_d, root, mult_path)]
            sum_rew_tot += [np.array(sum_rew) - np.array(sum_rew_d)]
            sum_costs_tot += [np.array(sum_costs) - np.array(sum_costs_d)]
            all_actions_tot += [all_actions]
            root_tot += [root]
            counter = counter + 1

    return results_script, sum_rew_tot, sum_costs_tot, all_actions_tot, root_tot, results
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--file_name', type=str)
    parser.add_argument('--plot', type=bool, default=False)
    parser.add_argument('--plot_hist', type=bool, default=False)
    parser.add_argument('--plot_pareto', type=bool, default=False)
    parser.add_argument('--mult_value', type=float, default=0)
    args = parser.parse_args()

    paramdict = {'file_name': args.file_name,
                 'plot': args.plot,
                 'plot_hist': args.plot_hist,
                 'plot_pareto': args.plot_pareto,
                 'mult_value': args.mult_value}
    # print(args.file_name)
    res = run_script(paramdict)
    # print(res)
