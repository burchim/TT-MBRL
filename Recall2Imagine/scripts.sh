
# Memory Maze 2D R2I #

# Train
python recall2imagine/train.py --configs mmaze2d --task mmaze2d_15x15 --logdir ./my_log_dir/mmaze2d_15x15 --checkpoint_dir ./my_log_dir/mmaze2d_15x15

# Eval
python recall2imagine/train.py --configs mmaze2d --task mmaze2d_15x15 --logdir ./my_log_dir/mmaze2d_15x15 --checkpoint_dir ./my_log_dir/mmaze2d_15x15 --run.script eval_only --run.from_checkpoint ./my_log_dir/mmaze2d_15x15/checkpoint.ckpt

# Eval TT-MBRL
python recall2imagine/train.py --configs mmaze2d --task mmaze2d_15x15 --logdir ./my_log_dir/mmaze2d_15x15 --checkpoint_dir ./my_log_dir/mmaze2d_15x15 --run.script eval_only_ttmbrl --run.from_checkpoint ./my_log_dir/mmaze2d_15x15/checkpoint.ckpt



# Memory Maze R2I #

# Train (2GPUs)
python recall2imagine/train.py --configs mmaze --task gym_memory_maze:MemoryMaze-15x15-v0 --logdir ./my_log_dir/mmaze_15x15 --checkpoint_dir ./my_log_dir/mmaze_15x15 --jax.train_devices 0 1

# Eval
python recall2imagine/train.py --configs mmaze --task gym_memory_maze:MemoryMaze-15x15-v0 --logdir ./my_log_dir/mmaze_15x15 --checkpoint_dir ./my_log_dir/mmaze_15x15 --run.script eval_only --run.from_checkpoint ./my_log_dir/mmaze_15x15/checkpoint.ckpt

# Eval TT-MBRL
python recall2imagine/train.py --configs mmaze --task gym_memory_maze:MemoryMaze-15x15-v0 --logdir ./my_log_dir/mmaze_15x15 --checkpoint_dir ./my_log_dir/mmaze_15x15 --run.script eval_only_ttmbrl --run.from_checkpoint ./my_log_dir/mmaze_15x15/checkpoint.ckpt
