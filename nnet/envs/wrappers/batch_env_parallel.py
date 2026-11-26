# Copyright 2026, Maxime Burchi.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# PyTorch
import torch

# Neural Nets
from nnet import structs
from nnet import envs

# Other
import multiprocessing
mp = multiprocessing.get_context('spawn')

class BatchEnvParallel:

    def __init__(self, env_class, env_params, time_limit, num_envs):

        self.num_envs = num_envs
        self.env_class = env_class
        self.num_actions = env_class.num_actions
        self.action_repeat = env_class.action_repeat
        self.num_states = len(env_class.obs_space)
        self.fps = env_class.fps

        self.input_queues = []
        self.output_queue = mp.Queue()

        # Start Processes
        for env_i in range(self.num_envs):
            input_q = mp.Queue()
            mp.Process(target=self.step_loop, args=(env_i, env_class, env_params, time_limit, input_q, self.output_queue)).start()
            self.input_queues.append(input_q)
        
    def step_loop(self, env_i, env_class, env_params, time_limit, input_queue, output_queue):

        # Create Env
        env = envs.wrappers.ResetOnException(
            envs.wrappers.TimeLimit(
                env_class(**env_params), 
                time_limit=time_limit[env_i] if isinstance(time_limit, list) else time_limit
            )
        )

        # Step loop
        while True:

            # Wait for action
            action = input_queue.get()
            if not isinstance(action, str):
                action = torch.from_numpy(action)

            # Reset
            if action=="reset":
                obs = env.reset()
            # Env Step
            else:
                obs = env.step(action)

            # Send obs
            output_queue.put((env_i, structs.AttrDict({key: value.numpy() for key, value in obs.items()})))

    def sample(self):

        actions = torch.stack([self.env_class.sample() for env_i in range(self.num_envs)], dim=0)

        return actions
    
    def step(self, actions):

        return self.step_parallel(actions)
        
    def reset(self, env_i=None):

        return self.step_parallel(actions=["reset" for _ in range(self.num_envs)], env_i=env_i)

    def step_parallel(self, actions, env_i=None):

        # Select all envs
        if env_i is None:
            env_is = range(self.num_envs)
        # Select a single env
        else:
            env_is = [env_i]

        # Send action
        for i in env_is:
            if isinstance(actions[i], str):
                self.input_queues[i].put(actions[i])
            else:
                self.input_queues[i].put(actions[i].numpy())

        # Wait for all workers to respond
        batch_obs = structs.AttrDict(
            state=[None for _ in range(self.num_envs)],
            reward=[None for _ in range(self.num_envs)],
            done=[None for _ in range(self.num_envs)],
            is_first=[None for _ in range(self.num_envs)],
            is_last=[None for _ in range(self.num_envs)],
            error=[None for _ in range(self.num_envs)],
        )
        for _ in range(len(env_is)):
            worker_id, result = self.output_queue.get()
            batch_obs.state[worker_id] = torch.from_numpy(result.state)
            batch_obs.reward[worker_id] = torch.from_numpy(result.reward)
            batch_obs.done[worker_id] = torch.from_numpy(result.done)
            batch_obs.is_first[worker_id] = torch.from_numpy(result.is_first)
            batch_obs.is_last[worker_id] = torch.from_numpy(result.is_last)
            batch_obs.error[worker_id] = torch.from_numpy(result.error)

        # Stack envs
        if env_i is None:
            return structs.AttrDict({key: torch.stack(value, dim=0) for key, value in batch_obs.items()})
            
        # Select env
        else:
            return structs.AttrDict({key: value[env_i] for key, value in batch_obs.items()})