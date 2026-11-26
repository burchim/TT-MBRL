import embodied
import numpy as np

def eval_only(agent, env, logger, args):

  # Step
  step = logger.step
  print('Observation space:', env.obs_space)
  print('Action space:', env.act_space)

  # Init lists
  scores = []
  lengths = []

  # Add score and length
  def per_episode(ep):
    length = len(ep['reward']) - 1
    score = float(ep['reward'].astype(np.float64).sum())
    scores.append(score)
    lengths.append(length)
    print(f'Episode has {length} steps and return {score:.1f}.')

  # Driver
  driver = embodied.Driver(env)
  driver.on_episode(lambda ep, worker: per_episode(ep))
  driver.on_step(lambda tran, _: step.increment())

  # Load checkpoint
  checkpoint = embodied.Checkpoint()
  checkpoint.agent = agent
  checkpoint.load(args.from_checkpoint, keys=['agent'])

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