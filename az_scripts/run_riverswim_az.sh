#!/usr/bin/env bash

# RUN AZ HER Posterior
for ((i=0;i<5;i+=1))
do
    taskset -c 0-21 ../venv/bin/python run_azero.py --seed 0 --n=$i --sample_size 100 --mem_max_capacity 200000 --n_epochs 100 --n_mcts 50 --game=RiverSwim-continuous  --gamma=0.99  --max_ep_len=20 --chain_dim 7   --temp=0 --c=1    --scale_reward  --fail_prob 0.1 --init_episodes 100 --on_visits --max_processes 3 &
done