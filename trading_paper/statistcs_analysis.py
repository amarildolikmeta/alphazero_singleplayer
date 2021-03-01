import os
import pandas as pd
import numpy as np

mypath = os.path.join("..","logs")
mult = 0.01

for root, dirs, files in os.walk(mypath):
    if root.endswith('/state_action'):
        for name in files:
            if name.endswith((".csv")):
                to_open = os.path.join(root, name)
                results = pd.read_csv(to_open)
                if not results.empty:
                    print(to_open)
                    # u_p	o_p	d	c_p	ttm	r_d	a	r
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
                    costs_d = mult*(np.abs(ac_diff) + 0.01 * np.square(ac_diff))
                    rew_costs_d = rew_nocosts_d - costs_d


                    print('return no costs action ', np.sum(rew_nocosts), ' delta ', np.sum(rew_nocosts_d))
                    sum_costs = np.sum(costs)
                    sum_costs_d = np.sum(costs_d)
                    print('only costs action ', sum_costs, ' delta ',sum_costs_d, bool(sum_costs<sum_costs_d))
                    print( 'return variance no costs ', np.var(rew_nocosts), ' delta', np.var(rew_nocosts_d))
                    sum_rew = np.sum(rew_costs)
                    sum_rew_d = np.sum(rew_costs_d)
                    print('return with costs ', sum_rew, ' delta ',sum_rew_d , bool(sum_rew>sum_rew_d))
                    var_rew = np.var(rew_costs)
                    var_rew_d = np.var(rew_costs_d)
                    print( 'return variance costs', var_rew, ' delta ',var_rew_d , bool(var_rew<var_rew_d))
# for root,dirs,files in os.walk(directory):
#     for file in files:
#        if file.endswith(".csv"):
#            to_open = os.path.join(root, dirs[0], file)
#            print(to_open)
#            f=open(to_open, 'r')
#
#            #  perform calculation
#            f.close()
#

