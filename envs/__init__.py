from envs.taxi import generate_taxi
from envs.chain import generate_chain
from envs.loop import generate_loop
from envs.river_swim import generate_river
from envs.six_arms import generate_arms
from envs.three_arms import generate_arms as generate_three_arms
from envs.taxi_easy import generate_taxi_easy
from envs.collect_wrapper import generate_collect_stochastic
from envs.bridge_wrapper import generate_bridge_stochastic
from envs.river_swim_continuous import generate_river_continuous
from envs.race_strategy import generate_race
from envs.cliff_continuous_mono import generate_cliff
from envs.trading import generate_trade
from envs.trading_discrete import generate_trade as generate_trade_discrete
from envs.toy_env import generate_toy
from envs.continous_gridworld import generate_gridworld
from envs.gridworld import generate_gridworld as generate_gridworld_discrete
from envs.continuous_mountaincar import generate_mountain
from envs.carpole import generate_cartpole
from envs.race_strategy_full import generate_race_full
from envs.trading_sim import generate_trade_sim
from envs.option_hedging_sim import generate_hedging_sim
from envs.option_hedging import generate_hedging