import os
import pandas as pd
import numpy as np
import argparse
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 14})

from pathlib import Path
import time
import statistics

parser = argparse.ArgumentParser()
parser.add_argument('--file_name', type=str)
parser.add_argument('--plot', type=bool, default=False)
parser.add_argument('--plot_hist', type=bool, default=False)
parser.add_argument('--mult_value', type=float, default=0)
args = parser.parse_args()
print(args.file_name)

mypath = os.path.join("..","logs", str(args.file_name))
# remember to set mult correctly!!
paths = []
paths_orig = []

def avg(all_groups):
    return [statistics.mean(i) for i in zip(*all_groups)]

def stdev(all_groups):
    return [statistics.stdev(i) for i in zip(*all_groups)]

def cum_list(data):
    return [np.cumsum(ar) for ar in data]

name = 'hey'
name2 = 'hello'

if args.mult_value == 0:
    print("reading mult from path")
    mult = 0
else:
    mult = args.mult_value
    print("mult will be", mult)


for root, dirs, files in os.walk(mypath):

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
        sum_orig_rew_d =[]
        risk_aversion=0.
        rew_nocosts_d=0
        var_rew_nocosts = []
        var_rew_nocosts_d =[]
        all_rew = []
        all_actions = []
        rew_costs_d = []

        start = root.find('ra_')
        start1 = start + 3
        end1 = root.find('v_') - 1
        ra = str(float(root[start1:end1]))

        start2 = len(mypath) + 1
        end2 = root.find('vol')
        name = str(root[start2:end2])
        rt = str(root[end2 + 8:start - 1])

        title = str(root[start2:end1])
        mult_path=0

        if args.plot == True:
            fig1 = plt.figure(1)
            ax1 = fig1.add_subplot()
            fig2 = plt.figure(2)
            ax2 = fig2.add_subplot()
            # fig3 = plt.figure(3)
            # ax3 = fig3.add_subplot()
            # fig5 = plt.figure(5)
            # ax5 = fig5.add_subplot()

        for name_file in files:

            if name_file.endswith((".csv")):
                to_open = os.path.join(root, name_file)
                results = pd.read_csv(to_open)
                start = to_open.find('f_') + 2
                end = to_open.find('state_action') - 1
                mult_path = float(to_open[start: end])
                if args.mult_value == 0:
                    mult = mult_path
                else:
                    mult = args.mult_value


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
                    all_actions += [results['a'][plt_l:plt_u]]
                    # if args.plot ==True:
                        # ax1.plot(np.cumsum(results['r'][plt_l:plt_u]), 'r')
                        # ax1.plot(np.cumsum(rew_costs), 'r', label='MCTS')
                        # ax2.plot(results['a'][plt_l:plt_u], 'r', label='MCTS')
                        # ax3.plot(results['r'][plt_l:plt_u], 'r')
                        # ax5.plot(rew_nocosts[plt_l:plt_u], 'r')
        if args.plot == True and args.plot_hist==False:
            # ax1.plot(np.cumsum(results['r_d'][plt_l:plt_u]), 'b')
            conf = 2* np.array(stdev(cum_list(all_rew))) / np.sqrt(len(all_rew))
            ys = np.cumsum(avg(all_rew))
            ax1.plot(ys, 'r', label='MCTS')
            ax1.fill_between(list(range(0,len(all_rew[0]))),ys -conf,ys +conf, alpha=0.3, color='r', linewidth=0)
            ax1.plot(np.cumsum(rew_costs_d), color='b', alpha=0.7, label='Delta')
            ax1.set_xlabel('time-step')
            ax1.set_ylabel('cumulated reward')

            conf_a = 2*np.array(stdev(all_actions)) / np.sqrt(len(all_actions))
            ys_a = np.array(avg(all_actions))
            ax2.plot(ys_a, 'r', label='MCTS')
            ax2.fill_between(list(range(0,len(all_actions[0]))),ys_a-conf_a,ys_a +conf_a, alpha=0.5, color='r', linewidth=0)
            ax2.plot(results['d'][plt_l:plt_u],  color='b', alpha=0.7,  label='Delta')
            ax2.set_xlabel('time-step')
            ax2.set_ylabel('underlying portfolio')


            # ax3.plot(results['r_d'][plt_l:plt_u], 'b')
            # plt.figure(4)
            # plt.plot(results['u_p'][plt_l:plt_u], 'b')
            # ax5.plot(rew_nocosts_d[plt_l:plt_u], 'b')
            # start = root.find('ra_')
            # start1 = start + 3
            # end1=root.find('v_')-1
            # ra = str(float(root[start1:end1]))
            #
            #
            # start2 = len(mypath)+1
            # end2 = root.find('vol')
            # name=str(root[start2:end2])
            # rt = str(root[end2+8:start - 1])
            #
            # title = str(root[start2:end1])

            # to_open = os.path.join(root, name)
            Path("images").mkdir(parents=True, exist_ok=True)

            filename1 = os.path.join('images', name + "_cum_rew_" + rt + ra +".pdf")
            filename2 = os.path.join('images', name + "_action_" + rt + ra + ".pdf")

            # fig1.legend(bbox_to_anchor=(0.9, 0.85))
            # fig2.legend(bbox_to_anchor=(0.9, 0.85))
            ax1.set_title(title)
            ax2.set_title(title)
            fig1.savefig(filename1)
            fig2.savefig(filename2)
            # plt.show()
            fig1.clf()
            fig2.clf()
            # name1 = name
            f = open("guru99.txt", "a")


            if name2 == name:
                f.write(ra  + ',')
                print( '&', "{:.4f}".format((np.average(sum_rew)-np.average(sum_rew_d))),'&',"{:.4f}".format((np.var(sum_rew))),'&',"{:.4f}".format((np.average(sum_costs) - np.average(sum_costs_d))), end=" ")
            else:
                f.write('\n'+ra + ',')
                print('\\\\ \n', name, '&', "{:.4f}".format((np.average(sum_rew)-np.average(sum_rew_d))), '&',"{:.4f}".format((np.var(sum_rew))),'&',"{:.4f}".format((np.average(sum_costs) - np.average(sum_costs_d))), end=" ")
            name2 = name
            f.close()
        # print('ret no costs        ,', np.average(sum_rew_nocosts), ', delta ,', np.average(sum_rew_nocosts_d))
        # print('ret-var no costs    ,', np.var(sum_rew_nocosts), ', delta ,', np.var(sum_rew_nocosts_d))
        # print('ret-vola no costs   ,', np.average(var_rew_nocosts), ', delta ,', np.average(var_rew_nocosts_d))
        #
        # print('sum costs           ,', np.average(sum_costs), ', delta ,', np.average(sum_costs_d),",", bool(np.average(sum_costs) < np.average(sum_costs_d)))
        # print('ret original reward ,', np.average(sum_orig_rew), ', delta ,', np.average(sum_orig_rew_d),",", bool(np.average(sum_orig_rew) > np.average(sum_orig_rew_d)))
        # print('ret-vola costs      ,', np.average(var_rew), ', delta ,', np.average(var_rew_d),",",  bool(np.average(var_rew_d) > np.average(var_rew)))
        # print('return with costs   ,', np.average(sum_rew), ', delta ,', np.average(sum_rew_d),",", bool(np.average(sum_rew) > np.average(sum_rew_d)))
        # print('ret-var costs       ,', np.var(sum_rew), ', delta ,', np.var(sum_rew_d),",", bool(np.var(sum_rew) < np.var(sum_rew_d)))

        if args.plot_hist:
            bin_list = [-0.35, -0.3, -0.25, -0.2, -0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35]
            x = np.array(sum_rew)-np.array(sum_rew_d)
            limit = np.min([np.abs(np.min(x)), np.max(x)])
            bins = list(np.arange(-limit, limit + limit / 15, 2 * limit / 15))
            n, bins, patches = plt.hist(x, align='left', rwidth=0.8, bins=bins[1:])
            N, bins, patches = plt.hist(x, density=True, facecolor='red', alpha=0.5, bins=bins[1:], rwidth=0.9, align='left')
            for i in range(0, len(bins) - 1):
                if bins[i] > 0:
                    patches[i].set_facecolor('blue')
            grz = mpatches.Patch(color='blue', alpha=0.5, label="Return MCTS -  Delta>0")
            lsz = mpatches.Patch(color='red', alpha=0.5, label="Return MCTS - Delta<0")
            # plt.legend(handles=[grz,lsz], loc='upper left', frameon="False")
            Path("images").mkdir(parents=True, exist_ok=True)
            filename1 = os.path.join('images', "hist_rew_" + str(ra) + "_mult_train_" + str(mult_path) +".pdf")
            plt.title(title)
            plt.savefig(filename1)
            plt.clf()
            # plt.show()

            bin_list2 = [0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25, 0.275, 0.3, 0.325, 0.35, 0.375]
            # plt.hist(sum_costs, density=True, facecolor='blue', bins=bin_list2, alpha=0.5, edgecolor='black', rwidth=0.5, label="MCTS Hedge")
            # plt.hist(sum_costs_d, density=True, facecolor='orange', bins=bin_list2, alpha=0.5, edgecolor='black', rwidth=0.5, label="Delta Hedge")
            plt.hist([sum_costs, sum_costs_d], density=True, color=['blue','orange'], alpha=0.5, bins=bin_list2,  rwidth=0.9,
                     label=["Costs MCTS","Costs Delta"])
            plt.legend(loc='upper right', frameon="False")
            filename2 = os.path.join('images',"hist_costs_" + str(ra) + "_mult_train_" + str(mult_path) +".pdf")
            plt.title(title)
            plt.savefig(filename2)
            plt.clf()
            # plt.show()
            # plt.show()

        # if np.average(sum_rew) > np.average(sum_rew_d):
        #     print('%%%%%%%% good parameter combination %%%%%%%%%')
        #     paths += [root]
        # if np.average(sum_orig_rew) > np.average(sum_orig_rew_d):
        #     paths_orig += [root]


print('\n %%%%%%%% best parameter combinations %%%%%%%%%')
for p in paths:
    print(p)
print('%%%%%%%% beat in terms of reward %%%%%%%%%')
for p in paths_orig:
    print(p)