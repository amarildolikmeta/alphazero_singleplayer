import os
import pandas as pd
import numpy as np
import argparse
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--file_name', type=str)
parser.add_argument('--plot', type=bool, default=False)
args = parser.parse_args()
print(args.file_name)

mypath = os.path.join("..","logs", str(args.file_name))
# remember to set mult correctly!!
mult = 0.05
paths = []
paths_orig = []
for root, dirs, files in os.walk(mypath):
    if root.endswith('/state_action'):
        plt_l = 0
        plt_u = -1
        print(root)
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

        if args.plot:
            fig1 = plt.figure(1)
            ax1 = fig1.add_subplot()
            fig2 = plt.figure(2)
            ax2 = fig2.add_subplot()
            fig3 = plt.figure(3)
            ax3 = fig3.add_subplot()
        # fig5 = plt.figure(5)
        # ax5 = fig5.add_subplot()
        for name in files:

            if name.endswith((".csv")):
                to_open = os.path.join(root, name)
                results = pd.read_csv(to_open)
                start = to_open.find('f_')+2
                end = to_open.find('state_action')-1
                if start==1:
                    mult = 0.5
                else:
                    mult = float(to_open[start: end])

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

                    if args.plot:
                        ax1.plot(np.cumsum(results['r'][plt_l:plt_u]), 'r')
                        ax2.plot(results['a'][plt_l:plt_u], 'r')
                        ax3.plot(results['r'][plt_l:plt_u], 'r')
                        # ax5.plot(rew_nocosts[plt_l:plt_u], 'r')
            if args.plot:
                ax1.plot(np.cumsum(results['r_d'][plt_l:plt_u]), 'b')
                ax2.plot(results['d'][plt_l:plt_u], 'b')
                ax3.plot(results['r_d'][plt_l:plt_u], 'b')
                # plt.figure(4)
                # plt.plot(results['u_p'][plt_l:plt_u], 'b')
                # ax5.plot(rew_nocosts_d[plt_l:plt_u], 'b')

        plt.show()
        print('ret no costs        ', np.average(sum_rew_nocosts), ' delta ', np.average(sum_rew_nocosts_d))
        print('ret-var no costs    ', np.var(sum_rew_nocosts), ' delta', np.var(sum_rew_nocosts_d))
        print('ret-vola no costs   ', np.average(var_rew_nocosts), ' delta', np.average(var_rew_nocosts_d))

        print('sum costs           ', np.average(sum_costs), ' delta ', np.average(sum_costs_d), bool(np.average(sum_costs) < np.average(sum_costs_d)))
        print('ret original reward ', np.average(sum_orig_rew), ' delta ', np.average(sum_orig_rew_d), bool(np.average(sum_orig_rew) > np.average(sum_orig_rew_d)))
        print('ret-vola costs      ', np.average(var_rew), ' delta ', np.average(var_rew_d),  bool(np.average(var_rew_d) > np.average(var_rew)))
        print('return with costs   ', np.average(sum_rew), ' delta ', np.average(sum_rew_d), bool(np.average(sum_rew) > np.average(sum_rew_d)))
        print('ret-var costs       ', np.var(sum_rew), ' delta ', np.var(sum_rew_d), bool(np.var(sum_rew) < np.var(sum_rew_d)))
        if np.average(sum_rew) > np.average(sum_rew_d) and np.var(sum_rew) < np.var(sum_rew_d):
            print('%%%%%%%% good parameter combination %%%%%%%%%')
            paths += [root]
        if np.average(sum_orig_rew) > np.average(sum_orig_rew_d):
            paths_orig += [root]

print('%%%%%%%% best parameter combinations %%%%%%%%%')
for p in paths:
    print(p)
print('%%%%%%%% beat in terms of reward %%%%%%%%%')
for p in paths_orig:
    print(p)