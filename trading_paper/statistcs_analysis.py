import os
import pandas as pd
import numpy as np
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--file_name')
args = parser.parse_args()
print(args.file_name)

mypath = os.path.join("..","logs", str(args.file_name))
# remember to set mult correctly!!
mult = 0.05
paths = []
paths_orig = []
for root, dirs, files in os.walk(mypath):
    if root.endswith('/state_action'):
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
        var_rew_nocosts = []
        var_rew_nocosts_d =[]

        for name in files:

            if name.endswith((".csv")):
                to_open = os.path.join(root, name)
                results = pd.read_csv(to_open)
                start = to_open.find('f_')+2
                end = to_open.find('state_action')-1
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
                    rew_costs = rew_nocosts - costs

                    # delta
                    rew_nocosts_d = o_diff - results['d'][:-1].values*u_diff
                    ac_diff_d = results['d'][1:].values-results['d'][:-1].values
                    costs_d = mult*(np.abs(ac_diff_d) + 0.01 * np.square(ac_diff_d))
                    rew_costs_d = rew_nocosts_d - costs_d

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

        print('ret no costs action ', np.average(sum_rew_nocosts), ' delta ', np.average(sum_rew_nocosts_d))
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