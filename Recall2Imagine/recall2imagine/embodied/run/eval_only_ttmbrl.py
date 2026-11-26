import embodied
import numpy as np
import jax.numpy as jnp
import jax

def eval_only_ttmbrl(agent, env, replay_train, logger, args, config):

  # Step
  step = logger.step
  print('Observation space:', env.obs_space)
  print('Action space:', env.act_space)

  # Init lists
  scores = []
  lengths = []

  def per_episode(ep):

    # Add score and length
    length = len(ep['reward']) - 1
    score = float(ep['reward'].astype(np.float64).sum())
    scores.append(score)
    lengths.append(length)
    print(f'Episode has {length} steps and return {score:.1f}.')

    # Load checkpoint
    checkpoint.load(args.from_checkpoint)

    # Empty Buffer
    eval_replay_buffer[0] = {}

    # Reset step
    ttmbrl_step[0] = 0

  def per_step(tran, env_i):

    # Add sample to eval replay buffer
    for key, value in tran.items():
      if key not in eval_replay_buffer[0]:
        eval_replay_buffer[0][key] = []
      eval_replay_buffer[0][key].append(value)

  def make_dataset_train():

    dummy = replay_train.serializer.dummy_chunk()
    batch_buffer = {
        k: np.zeros((2, config.ttmbrl_batch_train, *v.shape), dtype=v.dtype)
        for k, v in dummy.items()
    }
    flip = 0
    
    while True:

        for worker_id in range(config.ttmbrl_batch_train):
          replay_train.sample(flip, worker_id, batch_buffer)

        yield {k: v[flip] for k, v in batch_buffer.items()}

  def concat_batches(batch1, batch2, axis=0):
    device = jax.devices('gpu')[0]
    batch1 = jax.device_put(batch1, device)
    batch2 = jax.device_put(batch2, device)
    return jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a, b], axis=axis), batch1, batch2)

  def tile_tensor(tensor):
    current_length = tensor.shape[1]
    repeats = (config.batch_length + current_length - 1) // current_length
    tiled = np.tile(tensor, [1, repeats] + [1] * (tensor.ndim - 2))
    tiled = tiled[:, :config.batch_length]
    return jax.device_put(tiled)
  
  def train_step(tran, worker):

    if ttmbrl_step[0] % config.ttmbrl_period == 0:

      assert config.ttmbrl_batch_test > 0 or config.ttmbrl_batch_train > 0

      # Test
      if len(eval_replay_buffer[0]["reward"]) < config.batch_length:

        if config.ttmbrl_batch_test > 0 and config.ttmbrl_batch_train > 0:

          assert config.ttmbrl_batch_test == config.ttmbrl_batch_train          

          # Create test batch
          batch_np = {key: np.expand_dims(np.stack(value, axis=0), axis=0) for key, value in eval_replay_buffer[0].items()}
          batch_np.pop("log_entropy")

          # Sample Train batch
          batch_train = next(dataset_train)
          batch_train.pop("id")
          batch_train_np = jax.device_get(batch_train)

          # Concat train-test along time axis to reach batch_length
          batch = {key: np.concatenate([batch_train_np[key][:, :-len(eval_replay_buffer[0]["reward"])], batch_np[key]], axis=1) for key in batch_train_np.keys()}
          batch = {key: jax.device_put(value) for key, value in batch.items()}

        elif config.ttmbrl_batch_test > 0 and config.ttmbrl_batch_train == 0:

          # Tile test batch
          batch = {key: tile_tensor(np.expand_dims(np.stack(value, axis=0), axis=0)) for key, value in eval_replay_buffer[0].items()}
          batch.pop("log_entropy")

      else:
            
        # Sample index start index
        index = np.random.randint(0, len(eval_replay_buffer[0]["reward"]) - config.batch_length + 1)

        # Slice and stack
        batch = {key: np.expand_dims(np.stack(value[index:index+config.batch_length], axis=0), 0) for key, value in eval_replay_buffer[0].items()}

        # Set is_first
        batch["is_first"][:, 0] = True

        # Move test batch to device
        batch = {key: jax.device_put(value) for key, value in batch.items()}
        batch.pop("log_entropy")

      # Train
      if config.ttmbrl_batch_train > 0:

        # Sample Train
        batch_train = next(dataset_train)
        batch_train.pop("id")

        if config.ttmbrl_batch_test > 0:

          # Concat test-train along batch axis
          batch = concat_batches(batch, batch_train)

        else:

          batch = jax.device_put(batch_train)

      # Train step
      outs, state[0], mets = agent.train(batch, state[0])

    ttmbrl_step[0] += 1

  dataset_train = make_dataset_train()

  state = [None]
  ttmbrl_step = [0]
  eval_replay_buffer = [{}]

  # Driver
  driver = embodied.Driver(env)
  driver.on_episode(lambda ep, worker: per_episode(ep))
  driver.on_step(lambda tran, _: step.increment())
  driver.on_step(lambda tran, env_i: per_step(tran, env_i))
  driver.on_step(train_step)

  # Load checkpoint
  checkpoint = embodied.Checkpoint()
  checkpoint.step = step
  checkpoint.agent = agent
  checkpoint.replay = replay_train
  checkpoint.load(args.from_checkpoint)
  replay_train.limiter.want_sample = lambda: (True, '')

  # Eval 100 episodes
  print('Start evaluation loop.')
  policy = lambda *args: agent.policy(*args, mode='eval')
  driver(policy, episodes=100)

  # Print scores
  assert len(scores) == len(lengths)
  print("Average over {} episodes".format(len(scores)))
  mean_score = sum(scores) / len(scores)
  mean_length = sum(lengths) / len(lengths)
  print("mean_score:", mean_score)
  print("mean_length:", mean_length)
