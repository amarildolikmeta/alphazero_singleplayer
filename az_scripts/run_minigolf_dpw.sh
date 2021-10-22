#!/usr/bin/env bash

# RUN AZ
for ((i=0;i<5;i+=1))
do
    taskset -c 21-41 ../venv/bin/python run_azero.py --n=$i --sample_size 60 --mem_max_capacity 400000 --n_epochs 1000 --n_mcts 70 --game=Minigolf  --gamma=0.99  --max_ep_len=20   --c=2    --scale_reward  --fail_prob 0.1 --on_visits --max_processes 5  --network_type FC_Golf --stochastic --alpha 0.75 --temp=0 --seed 0  --init_episodes 50  --lr 0.0001  --test_size 60 &
done