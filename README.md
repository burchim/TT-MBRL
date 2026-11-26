# Encoding Memory in World Models with Test-Time Model-Based Reinforcement Learning (TT-MBRL)

This is the official repository of TT-MBRL (Test-Time Model-Based Reinforcement Learning).

**Read TT-MBRL paper on [Arxiv](https://arxiv.org/abs/2611.09625)**

<img src='media/imagine.gif' width="100%"/>

## Installation

This repository includes TT-MBRL implementation for Dreamer/TWISTER and R2I. For R2I installation and training, please refer to [Recall2Imagine/README.md](Recall2Imagine/README.md) in the [Recall2Imagine](Recall2Imagine) sub directory.

Clone GitHub repository and set up environment
```
git clone https://github.com/burchim/TT-MBRL && cd TT-MBRL
pip install -r requirements.txt
```

## Training

Run the following command to train the DreamerV3 agent on Memory Maze 2D 15x15:
```
env_name=memory_maze_2d-15x15 run_name=my_run_name python3 main.py -c configs/DreamerV3/dreamer_v3_tbtt.py --load_last
```

The training run will automatically create a new callback directory (callbacks/my_run_name/memory_maze_2d-15x15 for this example) to save model checkpoints, replay buffer and training logs. The "--load_last" flag will load the last checkpoint and continue training from an existing callback directory. 

Run the following command to train the DreamerV3 agent on Memory Maze 15x15:
```
env_name=memory_maze-15x15 run_name=my_run_name python3 main.py -c configs/DreamerV3/dreamer_v3_tbtt.py --load_last
```

Warning: By default, Memory Maze experiments will instantiate 32 parallel environments, which will require a significant amount of RAM (~80GB). The number of environment instances can be reduced by overriding the "num_envs" hyperparameter. However, this may result in slower training.

A set of training and evaluation example scripts for DreamerV3/TWISTER and R2I can be found in [scripts.sh](scripts.sh) and [Recall2Imagine/scripts.sh](Recall2Imagine/scripts.sh). 

## Evaluation

Load agent last checkpoint and start standard evaluation (without TT-MBRL):
```
env_name=memory_maze_2d-15x15 run_name=my_run_name python3 main.py -c configs/DreamerV3/dreamer_v3_tbtt.py --load_last --mode evaluation
```

Load agent last checkpoint and start evaluation with TT-MBRL:
```
env_name=memory_maze_2d-15x15 run_name=my_run_name override_config='{"ttmbrl": true}' python3 main.py -c configs/DreamerV3/dreamer_v3_tbtt.py --load_last --mode evaluation
```

### Visualize experiments logs

```
tensorboard --logdir ./callbacks
```

### Override hyperparameters

Overriding model config hyperparameters:

```
env_name=memory_maze_2d-15x15 run_name=my_run_name override_config='{"epochs": 10, "epoch_length": 1000}' python3 main.py -c configs/DreamerV3/dreamer_v3_tbtt.py 
```

## Script options

```
# Args
-c / --config_file              type=str   default="configs/TWISTER/twister.py" help="Python configuration file containing model hyperparameters"
-m / --mode                     type=str   default="training"                   help="Mode: training, evaluation, pass"
-i / --checkpoint               type=str   default=None                         help="Load model from checkpoint name"
--cpu                           action="store_true"                             help="Load model on cpu"
--load_last                     action="store_true"                             help="Load last model checkpoint"
--wandb                         action="store_true"                             help="Initialize wandb logging"
--verbose_progress_bar          type=int   default=1                            help="Verbose level of progress bar display"

# Training
--saving_period_epoch           type=int   default=1                            help="Model saving every 'n' epochs"
--log_figure_period_step        type=int   default=None                         help="Log figure every 'n' steps"
--log_figure_period_epoch       type=int   default=1                            help="Log figure every 'n' epochs"
--step_log_period               type=int   default=100                          help="Training step log period"
--keep_last_k                   type=int   default=3                            help="Keep last k checkpoints"

# Eval
--eval_period_epoch             type=int   default=5                            help="Model evaluation every 'n' epochs"
--eval_period_step              type=int   default=None                         help="Model evaluation every 'n' steps"

# Info
--show_dict                     action="store_true"                             help="Show model state dict summary"
--show_modules                  action="store_true"                             help="Show model named modules"
```

## Citation

If this code or paper is helpful in your research, please use the following citation:

```
@article{burchi2026encoding,
  title={Encoding Memory in World Models with Test-Time Model-Based Reinforcement Learning},
  author={Burchi, Maxime and Dharejo, Fayaz Ali and Timofte, Radu},
  journal={arXiv preprint arXiv:2611.09625},
  year={2026}
}
```

## Acknowledgments

Official DreamerV3 Implementation: [https://github.com/danijar/dreamerv3](https://github.com/danijar/dreamerv3)  
Official RecallToImagine (R2I) Implementation: [https://github.com/chandar-lab/Recall2Imagine](https://github.com/chandar-lab/Recall2Imagine)