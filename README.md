This project is about a decentralized grid-
based learning method for safe swarm navigation. The
goal is to guide multiple agents from their defined starting
positions to their respective goal positions while using only
local information and avoiding collisions. A PPO-based
actor-critic learning method, with a direction-encoder
network, yields a learned shared-policy to guide agents
with a generalized local observation window, direction-
channel encoding of nearby motion, and a direction-speed
action space to reach their goal in a grid-based space.
The model is tested on random start-goal scenarios and
shape-based formation scenarios. The results show that the
decentralized encoder-based learned policy reaches travel
times close to a centralized Conflict-Based Search baseline
for smaller cases while reducing collisions compared with
a vanilla MLP policy.
