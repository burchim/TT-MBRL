import nnet
import os
import json

# Env name
env_name = os.environ["env_name"]
print("DreamerV3 selected env_name: {}".format(env_name))

# Override Config
override_config = os.environ.get("override_config", {})
if isinstance(override_config, str):
    override_config = json.loads(override_config)
print("override_config:", override_config)
override_config["traj_buffer"] = False
override_config["tbtt"] = True

# Model
model = nnet.models.DreamerV3(env_name=env_name, override_config=override_config)
model.compile()

# Training
precision = model.config.precision
grad_init_scale = model.config.grad_init_scale
epochs = model.config.epochs
epoch_length = model.config.epoch_length

# Callback Path
if os.environ.get("run_name", False):
    callback_path = "callbacks/DreamerV3/{}/{}".format(os.environ["run_name"], env_name)
else:
    callback_path = "callbacks/DreamerV3/{}".format(env_name)

# Replay Buffer
training_dataset = nnet.datasets.ReplayBufferTBTT(
    num_workers=0,
    batch_size=model.config.batch_size,
    root=callback_path,
    buffer_capacity=model.config.buffer_capacity,
    epoch_length=epoch_length,
    sample_length=model.config.L,
    start_index_shift=model.config.time_limit // model.config.batch_size
)
model.set_replay_buffer(training_dataset)

# Evaluation Dataset
evaluation_dataset = nnet.datasets.VoidDataset(num_steps=model.config.eval_episodes)