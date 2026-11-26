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
import torchvision

# NeuralNets
from nnet.structs import AttrDict

# Gym
import gym

# Other
from collections import deque 

class MemoryMaze2d:

    """
    
    actions: 5
        0: noop
        1: left
        2: right
        3: up
        4: down
    
    """

    obs_space = (["image", (3, 64, 64), torch.uint8],)
    act_space = [(5,)]
    num_actions = 5
    action_repeat = 1
    fps = 2
    
    def __init__(
            self,
            maze_size="15x15",
            img_size=(5, 5),
    ):
        
        assert maze_size in ["9x9", "11x11", "13x13", "15x15"]

        # desactivate logging: "WARNING:absl:Cannot set velocity on Entity with no free joint."
        from absl import logging
        logging.set_verbosity(logging.ERROR)

        self.env_id = {
            "9x9": "memory_maze:MemoryMaze-9x9-ExtraObs-v0",
            "11x11": "memory_maze:MemoryMaze-11x11-ExtraObs-v0",
            "13x13": "memory_maze:MemoryMaze-13x13-ExtraObs-v0",
            "15x15": "memory_maze:MemoryMaze-15x15-ExtraObs-v0",
        }[maze_size]
        
        self.maze_size = maze_size
        self.img_size = img_size

        self.env = gym.make(self.env_id)

        self.colors = [
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],

            [255, 0, 255],
            [255, 255, 0],
            [0, 255, 255],
        ]


    @staticmethod
    def sample():
    
        return torch.nn.functional.one_hot(torch.randint(low=0, high=5, size=()), num_classes=5).type(torch.float32)
    
    def best(self):

        # action_name, dy, dx
        actions = [
            (torch.tensor(1), 0, -1),
            (torch.tensor(2), 0, 1),
            (torch.tensor(3), -1, 0),
            (torch.tensor(4), 1, 0),
        ]

        visited = set()
        queue = deque()

        # queue entries: (current_position, first_action)
        queue.append((self.pos, None))
        visited.add(tuple(self.pos))

        while queue:
            (x, y), first_action = queue.popleft()

            for action, dy, dx in actions:
                nx = x + dx
                ny = y + dy
                next_pos = (nx, ny)

                if (
                    (self.maze_layout[:, 1+ny, 1+nx] != torch.tensor([0, 0, 0], dtype=torch.uint8)).any() and
                    next_pos not in visited
                ):
                    visited.add(tuple(next_pos))

                    # set the first action only once (from the start)
                    next_first_action = action if first_action is None else first_action

                    if next_pos == tuple(self.targets_pos[self.target_id]):
                        return torch.nn.functional.one_hot(next_first_action, num_classes=self.num_actions).type(torch.float32)

                    queue.append((next_pos, next_first_action))

    def reset(self):

        # Reset Env
        state = self.env.reset()

         # Set Position
        self.pos = [int(state['agent_pos'][0]), int(state['agent_pos'][1])]

        # Set targets Pos
        self.targets_pos = [[int(y), int(x)] for y, x in state['targets_pos']]

        # Maze Layout, uint8
        self.maze_layout = 255 * torch.tensor(state['maze_layout']).unsqueeze(dim=0).repeat(3, 1, 1)

        # Set Targets
        for color, (x, y) in zip(self.colors, self.targets_pos):
            assert (self.maze_layout[:, y, x] == torch.tensor([255, 255, 255], dtype=torch.uint8)).all()
            self.maze_layout[:, y, x] = torch.tensor(color, dtype=torch.uint8)

        # Set Current Target
        self.target_id = torch.randint(0, len(self.targets_pos), ()).item()

        # Add Walls
        maze_layout_walls = torch.zeros((3, int(self.maze_size.split("x")[0]) + 2, int(self.maze_size.split("x")[1]) + 2))
        maze_layout_walls[:, 1:-1, 1:-1] = self.maze_layout
        self.maze_layout = maze_layout_walls

        # Get Observation
        obs = self.get_obs()

        # Reward
        reward = torch.tensor(0.0, dtype=torch.float32)

        # Done
        done = torch.tensor(False, dtype=torch.float32)

        # Is First
        is_first = torch.tensor(True, dtype=torch.float32)

        # Is_last
        is_last = torch.tensor(False, dtype=torch.float32)

        return AttrDict(state=obs, reward=reward, done=done, is_first=is_first, is_last=is_last)

    def get_obs(self):

        # target Color
        obs = torch.ones((3, 5, 5), dtype=torch.uint8) * torch.tensor(self.colors[self.target_id], dtype=torch.uint8).unsqueeze(dim=-1).unsqueeze(dim=-1)

        # layout
        obs[:, 1:-1, 1:-1] = self.maze_layout[:, self.pos[1]:self.pos[1]+3, self.pos[0]:self.pos[0]+3]

        # Resize Obs
        obs = torchvision.transforms.functional.resize(obs, size=self.img_size, interpolation=torchvision.transforms.InterpolationMode.NEAREST)

        return obs
    
    def get_new_target_id(self):

        while 1:
            target_id = torch.randint(0, len(self.targets_pos), ()).item()
            if target_id != self.target_id:
                return target_id

    def step(self, action):

        action = action.item()

        assert 0 <= action <= 4, "Possible actions are 0 (noop), 1 (move left), 2 (move right), 3 (move up) and 4 (move down). Received {}.".format(action)

        if action == 0:

            # Return State
            reward = 0

        elif action == 1:

            # Can move
            if (self.maze_layout[:, 1+self.pos[1], 1+self.pos[0] - 1] != torch.tensor([0, 0, 0], dtype=torch.uint8)).any():

                # Update Position
                self.pos[0] -= 1

                # Check if target pos
                if self.pos == self.targets_pos[self.target_id]:
                    self.target_id = self.get_new_target_id()
                    reward = 1
                else:
                    reward = 0

            # Return State
            else:
                reward = 0

        elif action == 2:

            # Can move
            if (self.maze_layout[:, 1+self.pos[1], 1+self.pos[0] + 1] != torch.tensor([0, 0, 0], dtype=torch.uint8)).any():

                # Update Position
                self.pos[0] += 1

                # Check if target pos
                if self.pos == self.targets_pos[self.target_id]:
                    self.target_id = self.get_new_target_id()
                    reward = 1
                else:
                    reward = 0

            # Return State
            else:
                reward = 0

        elif action == 3:

            # Can move
            if (self.maze_layout[:, 1+self.pos[1] - 1, 1+self.pos[0]] != torch.tensor([0, 0, 0], dtype=torch.uint8)).any():

                # Update Position
                self.pos[1] -= 1

                # Check if target pos
                if self.pos == self.targets_pos[self.target_id]:
                    self.target_id = self.get_new_target_id()
                    reward = 1
                else:
                    reward = 0

            # Return State
            else:
                reward = 0

        elif action == 4:

            # Can move
            if (self.maze_layout[:, 1+self.pos[1] + 1, 1+self.pos[0]] != torch.tensor([0, 0, 0], dtype=torch.uint8)).any():

                # Update Position
                self.pos[1] += 1

                # Check if target pos
                if self.pos == self.targets_pos[self.target_id]:
                    self.target_id = self.get_new_target_id()
                    reward = 1
                else:
                    reward = 0

            # Return State
            else:
                reward = 0

        obs = self.get_obs()
        reward = torch.tensor(reward, dtype=torch.float32)
        done = torch.tensor(False, dtype=torch.float32)
        is_first = torch.tensor(False, dtype=torch.float32)
        is_last = torch.tensor(False, dtype=torch.float32)

        return AttrDict(state=obs, reward=reward, done=done, is_first=is_first, is_last=is_last)


       




    
