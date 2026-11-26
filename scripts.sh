
# Memory Maze 2D DreamerV3 #

# Train
env_name=memory_maze_2d-15x15 run_name=dv3_mmaze2d_15x15 python3 main.py -c configs/DreamerV3/dreamer_v3_tbtt.py --load_last

# Eval
env_name=memory_maze_2d-15x15 run_name=dv3_mmaze2d_15x15 python3 main.py -c configs/DreamerV3/dreamer_v3_tbtt.py --load_last --mode evaluation

# Eval TT-MBRL
env_name=memory_maze_2d-15x15 run_name=dv3_mmaze2d_15x15 override_config='{"ttmbrl": true}' python3 main.py -c configs/DreamerV3/dreamer_v3_tbtt.py --load_last --mode evaluation



# Memory Maze 2D TWISTER #

# Train
env_name=memory_maze_2d-15x15 run_name=twister_mmaze2d_15x15 python3 main.py -c configs/TWISTER/twister.py --load_last

# Eval
env_name=memory_maze_2d-15x15 run_name=twister_mmaze2d_15x15 python3 main.py -c configs/TWISTER/twister.py --load_last --mode evaluation

# Eval TT-MBRL
env_name=memory_maze_2d-15x15 run_name=twister_mmaze2d_15x15 override_config='{"ttmbrl": true}' python3 main.py -c configs/TWISTER/twister.py --load_last --mode evaluation



# Memory Maze DreamerV3 #

# Train
env_name=memory_maze-15x15 run_name=dv3_mmaze_15x15 python3 main.py -c configs/DreamerV3/dreamer_v3_tbtt.py --load_last

# Eval
env_name=memory_maze-15x15 run_name=dv3_mmaze_15x15 python3 main.py -c configs/DreamerV3/dreamer_v3_tbtt.py --load_last --mode evaluation

# Eval TT-MBRL
env_name=memory_maze-15x15 run_name=dv3_mmaze_15x15 override_config='{"ttmbrl": true}' python3 main.py -c configs/DreamerV3/dreamer_v3_tbtt.py --load_last --mode evaluation



# Memory Maze TWISTER #

# Train Memory Maze TWISTER
env_name=memory_maze-15x15 run_name=twister_mmaze_15x15 override_config='{}' python3 main.py -c configs/TWISTER/twister.py --load_last

# Eval Memory Maze TWISTER
env_name=memory_maze-15x15 run_name=twister_mmaze_15x15 override_config='{}' python3 main.py -c configs/TWISTER/twister.py --load_last --mode evaluation

# TT-MBRL Memory Maze TWISTER
env_name=memory_maze-15x15 run_name=twister_mmaze_15x15 override_config='{"ttmbrl": true}' python3 main.py -c configs/TWISTER/twister.py --load_last --mode evaluation
