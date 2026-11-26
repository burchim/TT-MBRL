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
from nnet import models
from nnet import optimizers
from nnet import envs
from nnet.modules import dreamer_v3 as dreamer_networks
from nnet.structs import AttrDict
from nnet import datasets

# Other
import copy
import itertools
import threading
import os
import glob

class DreamerV3(models.Model):

    """ Dreamer V3

    Mastering Diverse Domains through World Models
    https://arxiv.org/abs/2301.04104

    """

    def __init__(self, env_name, override_config={}, name="DreamerV3: Mastering Diverse Domains through World Models"):
        super(DreamerV3, self).__init__(name=name)

        # Model Sizes
        model_sizes = {
            "XS": AttrDict({
                "deter_size": 256,
                "dim_cnn": 24,
                "hidden_size": 256,
                "num_layers": 1
            }),
            "S": AttrDict({
                "deter_size": 512,
                "dim_cnn": 32,
                "hidden_size": 512,
                "num_layers": 2
            }),
            "M": AttrDict({
                "deter_size": 1024,
                "dim_cnn": 48,
                "hidden_size": 640,
                "num_layers": 3
            }),
            "L": AttrDict({
                "deter_size": 2048,
                "dim_cnn": 64,
                "hidden_size": 768,
                "num_layers": 4
            }),
            "XL": AttrDict({
                "deter_size": 4096,
                "dim_cnn": 96,
                "hidden_size": 1024,
                "num_layers": 5
            }),
        }

        # Config
        self.config = AttrDict()

        # Env
        self.config.env_name = env_name.split("-")
        self.config.env_type = self.config.env_name[0]
        assert self.config.env_type in ["memory_maze_2d", "memory_maze"]
        if self.config.env_type == "memory_maze_2d":
            self.config.image_size = (5, 5)
            self.config.latent_size = (1, 1)
            self.config.env_class = envs.memory_maze_2d.MemoryMaze2d
            self.config.env_params = {"maze_size": self.config.env_name[1], "img_size": self.config.image_size}
            self.config.model_size = "S"
            self.config.time_limit = {"9x9": 1000, "11x11": 2000, "13x13": 3000, "15x15": 4000}[self.config.env_name[1]]
            self.config.time_limit_eval = {"9x9": 1000, "11x11": 2000, "13x13": 3000, "15x15": 4000}[self.config.env_name[1]]
        elif self.config.env_type == "memory_maze":
            self.config.image_size = (64, 64)
            self.config.latent_size = (4, 4)
            self.config.env_class = envs.memory_maze.MemoryMaze
            self.config.env_params = {"maze_size": self.config.env_name[1]}
            self.config.model_size = "M"
            self.config.time_limit = {"9x9": 1000, "11x11": 2000, "13x13": 3000, "15x15": 4000}[self.config.env_name[1]]
            self.config.time_limit_eval = {"9x9": 1000, "11x11": 2000, "13x13": 3000, "15x15": 4000}[self.config.env_name[1]]
        self.config.eval_env_params = {}
        self.config.train_env_params = {}

        # Training
        self.config.batch_size = 64
        self.config.L = 64
        self.config.H = 15
        self.config.num_envs = {"memory_maze_2d": 8, "memory_maze": 32}[self.config.env_type]
        self.config.epochs = {"memory_maze_2d": 100, "memory_maze": 100}[self.config.env_type]
        self.config.epoch_length = {"memory_maze_2d": 15625, "memory_maze": 15625}[self.config.env_type]
        self.config.env_step_period = {"memory_maze_2d": 64, "memory_maze": 64}[self.config.env_type]

        # Eval
        self.config.eval_episodes = 100

        # Optimizer
        self.config.opt_weight_decay = 0.0
        self.config.model_lr = 1e-4
        self.config.value_lr = 3e-5
        self.config.actor_lr = 3e-5
        self.config.model_eps = 1e-8
        self.config.value_eps = 1e-5
        self.config.actor_eps = 1e-5
        self.config.model_grad_max_norm = 1000
        self.config.value_grad_max_norm = 100
        self.config.actor_grad_max_norm = 100
        self.config.grad_init_scale = 32.0
        self.config.precision = torch.float16
        
        # Parallel Env Step
        self.config.parallel_envs = {"memory_maze_2d": False, "memory_maze": True}[self.config.env_type]
        self.config.thread_env_step = {"memory_maze_2d": False, "memory_maze": True}[self.config.env_type]

        # Replay Buffer
        self.config.buffer_capacity = 1e7
        self.config.pre_fill_steps = 100
        self.config.traj_buffer = True
        self.config.load_replay_buffer_state_dict = True

        # Return Norm
        self.config.return_norm_decay = 0.99
        self.config.return_norm_limit = 1.0
        self.config.return_norm_perc_low = 0.05
        self.config.return_norm_perc_high = 0.95

        # Encoder / RSSM / Decoder Params
        model_params = model_sizes[self.config.model_size]
        self.config.norm = {"class": "LayerNorm", "params": {"eps": 1e-3, "convert_float32": True}}
        self.config.free_nats = 1.0
        self.config.image_channels = 3
        self.config.dim_cnn = model_params.dim_cnn
        self.config.model_discrete = 32
        self.config.model_stoch_size = 32
        self.config.deter_size = model_params.deter_size
        self.config.hidden_size = model_params.hidden_size
        self.config.num_layers = model_params.num_layers
        self.config.learn_initial = True

        # Actor Params
        self.config.actor_grad = "reinforce"
        self.config.policy_discrete = True
        self.config.eta_entropy = 0.0003
        self.config.sampling_tmp = 1.0

        # Critic Params
        self.config.lambda_td = 0.95
        self.config.gamma = 0.997
        self.config.target_value_reg = True
        self.config.critic_ema_decay = 0.02
        self.config.critic_slow_reg_scale = 1.0

        # Loss Scales
        self.config.loss_reward_scale = 1.0
        self.config.loss_discount_scale = 1.0
        self.config.loss_decoder_scale = 1.0
        self.config.loss_kl_prior_scale = 0.5
        self.config.loss_kl_post_scale = 0.1

        # TBTT
        self.config.tbtt = False # use prev_state as context during world model training
        
        # Sample Pre Fill Steps
        self.config.sample_pre_fill_steps = True

        # TT-MBRL
        self.config.ttmbrl = False
        self.config.ttmbrl_period = 1
        self.config.ttmbrl_batch_size_test = 16
        self.config.ttmbrl_batch_size_train = 16

        # Log Figure
        self.config.log_figure_context_frames = 5

        # Override Config
        for key, value in override_config.items():
            assert key in self.config, "{} not in config".format(key)

            if key=="precision":
                self.config[key] = {"float16": torch.float16, "float32": torch.float32}[value]
            else:
                self.config[key] = value

        # Create Training Envs
        if self.config.parallel_envs:
            self.env = envs.wrappers.BatchEnvParallel(
                env_class=self.config.env_class, 
                env_params=dict(self.config.env_params, **self.config.train_env_params), 
                time_limit=self.config.time_limit, 
                num_envs=self.config.num_envs
            )
        else:
            self.env = envs.wrappers.BatchEnv([
                envs.wrappers.ResetOnException(
                    envs.wrappers.TimeLimit(
                        self.config.env_class(**dict(self.config.env_params, **self.config.train_env_params)), 
                        time_limit=self.config.time_limit[env_i] if isinstance(self.config.time_limit, list) else self.config.time_limit
                    )
                )
            for env_i in range(self.config.num_envs)])

        # Create Evaluation Env
        if self.config.eval_episodes > 0:
            self.env_eval = envs.wrappers.ResetOnException(
                envs.wrappers.TimeLimit(
                    self.config.env_class(**dict(self.config.env_params, **self.config.eval_env_params)),
                    time_limit=self.config.time_limit_eval
                )
            )
        else:
            self.env_eval = None

        # Networks
        feat_size = self.config.model_stoch_size * self.config.model_discrete + self.config.deter_size
        self.encoder_network = dreamer_networks.EncoderNetwork(
            dim_input_cnn=self.config.image_channels, 
            dim_cnn=self.config.dim_cnn, 
            norm=self.config.norm,
            image_size=self.config.image_size,
            latent_size=self.config.latent_size,
        )
        self.config.embed_size = self.encoder_network.dim_out_cnn
        self.decoder_network = dreamer_networks.DecoderNetwork(
            dim_output_cnn=self.config.image_channels,
            feat_size=feat_size, 
            dim_cnn=self.config.dim_cnn, 
            norm=self.config.norm,
            image_size=self.config.image_size,
            latent_size=self.config.latent_size,
        )
        self.rssm = dreamer_networks.RSSM(
            num_actions=self.env.num_actions, 
            deter_size=self.config.deter_size, 
            stoch_size=self.config.model_stoch_size, 
            hidden_size=self.config.hidden_size, 
            embed_size=self.config.embed_size, 
            discrete=self.config.model_discrete, 
            learn_initial=self.config.learn_initial,
            norm=self.config.norm
        )
        self.policy_network = dreamer_networks.PolicyNetwork(
            num_actions=self.env.num_actions, 
            hidden_size=self.config.hidden_size, 
            feat_size=feat_size, 
            num_mlp_layers=self.config.num_layers, 
            discrete=self.config.policy_discrete,
            norm=self.config.norm,
            sampling_tmp=self.config.sampling_tmp
        )
        self.value_network = dreamer_networks.ValueNetwork(
            hidden_size=self.config.hidden_size, 
            feat_size=feat_size, 
            num_mlp_layers=self.config.num_layers,
            norm=self.config.norm
        )
        self.reward_network = dreamer_networks.RewardNetwork(
            hidden_size=self.config.hidden_size, 
            feat_size=feat_size, 
            num_mlp_layers=self.config.num_layers,
            norm=self.config.norm
        )
        self.continue_network = dreamer_networks.ContinueNetwork(
            hidden_size=self.config.hidden_size, 
            feat_size=feat_size, 
            num_mlp_layers=self.config.num_layers,
            norm=self.config.norm
        )
        
        # Slow Moving Networks
        self.add_frozen("value_network_target", copy.deepcopy(self.value_network))

        # Env Step Networks, avoid training mode / weight update during env_step
        if self.config.thread_env_step:
            self.add_frozen("encoder_network_env", copy.deepcopy(self.encoder_network), persistent=False)
            self.add_frozen("rssm_env", copy.deepcopy(self.rssm), persistent=False)
            self.add_frozen("policy_network_env", copy.deepcopy(self.policy_network), persistent=False)

        # Percentiles
        self.register_buffer("perc_low", torch.tensor(0.0))
        self.register_buffer("perc_high", torch.tensor(0.0))
        
        # Training Infos
        self.register_buffer("episodes", torch.tensor(0))
        self.register_buffer("ep_rewards", torch.zeros(self.config.num_envs), persistent=False)
        self.register_buffer("action_step", torch.tensor(0))

        # World Model
        self.world_model = self.WorldModel(outer=self)

        # Actor Model
        self.actor_model = self.ActorModel(outer=self)

        # Actor Model
        self.value_model = self.ValueModel(outer=self)

    def summary(self, show_dict=False, show_modules=False):

        # Model Name
        print("Model name: {}".format(self.name))

        # Number Params
        print("Model Parameters: {:,}".format(self.num_params([self.encoder_network, self.decoder_network, self.rssm, self.reward_network, self.continue_network, self.policy_network, self.value_network])))
        print("World Model Parameters: {:,}".format(self.num_params([self.encoder_network, self.decoder_network, self.rssm, self.reward_network, self.continue_network])))
        print("Actor Parameters: {:,}".format(self.num_params(self.policy_network)))
        print("Critic Parameters: {:,}".format(self.num_params(self.value_network)))

        # Options
        if show_dict:
            self.show_dict()
        if show_modules:
            self.show_modules()

    def preprocess_inputs(self, state, time_stacked):

        def norm_image(image):

            assert image.dtype == torch.uint8

            return image.type(torch.float32) / 255 - 0.5

        # List of Inputs
        if isinstance(state, list):
            state = [norm_image(s) if s.dim()==(5 if time_stacked else 4) else s for s in state]
        
        # State (could be image of lowd)
        else:
            state = norm_image(state) if state.dim()==(5 if time_stacked else 4) else state

        return state

    def save(self, path, save_optimizer=True, keep_last_k=None):
        
        # Save Model Checkpoint
        torch.save({
            "model_state_dict": self.state_dict(),
            "optimizer_state_dict": None if not save_optimizer else {key: value.state_dict() for key, value in self.optimizer.items()} if isinstance(self.optimizer, dict) else self.optimizer.state_dict(),
            "model_step": self.model_step,
            "grad_scaler_state_dict": self.grad_scaler.state_dict() if hasattr(self, "grad_scaler") else None,
            "replay_buffer_state_dict": self.replay_buffer.state_dict()
            }, path)

        # Print Model state
        print("Model saved at step {}: {}".format(self.model_step, path))

        # Keep last k checkpoints
        if keep_last_k != None:

            # List checkpoints
            save_dir = os.path.dirname(path)
            checkpoints_list = glob.glob(os.path.join(save_dir, "*.ckpt"))
            checkpoints_list = sorted(checkpoints_list, key=lambda s: int(os.path.splitext(s)[0].split("/")[-1].split("_")[-1]))

            # Remove older_checkpoint
            while len(checkpoints_list) > keep_last_k:

                # Pop older_checkpoint
                older_checkpoint = checkpoints_list.pop(0)

                # Remove older_checkpoint
                os.remove(older_checkpoint)

                # Print
                print("Removed old checkpoint {}".format(older_checkpoint))

    def load(self, path, load_optimizer=True, verbose=True, strict=True):

        # Print Load state
        if verbose:
            print("Load Model from {}".format(path))

        # Load Model Checkpoint
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        # Load Model State Dict
        self.load_state_dict({key:value for key, value in checkpoint["model_state_dict"].items()}, strict=strict)

        # Load Optimizer State Dict
        if not self.config.ttmbrl and load_optimizer and checkpoint["optimizer_state_dict"] is not None:

            if isinstance(self.optimizer, dict):
                for key, value in self.optimizer.items():
                    value.load_state_dict(checkpoint["optimizer_state_dict"][key])
            else:
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

            # Model Step, already loaded from optm
            self.model_step.fill_(checkpoint["model_step"])

        # Load replay Buffer State Dict
        if self.config.load_replay_buffer_state_dict:
            self.replay_buffer.load_state_dict(checkpoint["replay_buffer_state_dict"])
        elif verbose:
            print("load_replay_buffer_state_dict set to False: replay buffer state dict not loaded")

        # Load Grad Scaler
        if "grad_scaler_state_dict" in checkpoint:
            self.grad_scaler_state_dict = checkpoint["grad_scaler_state_dict"]

        # Print Model state
        if verbose:
            print("Model loaded at step {}".format(self.model_step))

    def set_replay_buffer(self, replay_buffer):

        # Replay Buffer
        self.replay_buffer = replay_buffer

        # TBTT
        if self.config.tbtt:
            assert isinstance(self.replay_buffer, datasets.ReplayBufferTBTT)
        if isinstance(self.replay_buffer, datasets.ReplayBufferTBTT):
            assert self.config.tbtt

        # Set History
        obs_reset = self.env.reset()
        self.episode_history = AttrDict(
            ep_step=torch.zeros(self.config.num_envs), # (N,)
            hidden=(self.rssm.initial(batch_size=self.config.num_envs, dtype=torch.float32, detach_learned=True), torch.zeros(self.config.num_envs, self.env.num_actions, dtype=torch.float32)), 
            state=obs_reset.state,
            episodes=[AttrDict(
                states=[obs_reset.state[env_i]],
                actions=[torch.zeros(self.env.num_actions, dtype=torch.float32)],
                rewards=[obs_reset.reward[env_i]],
                dones=[obs_reset.done[env_i]],
                is_firsts=[obs_reset.is_first[env_i]],
                model_steps=[self.model_step.clone()]
            ) for env_i in range(self.config.num_envs)]
        )

        # Update Traj Buffer
        if self.config.traj_buffer:
            for env_i in range(self.config.num_envs):
                sample = []
                sample.append(obs_reset.state[env_i])
                sample.append(torch.zeros(self.env.num_actions, dtype=torch.float32))
                sample.append(obs_reset.reward[env_i])
                sample.append(obs_reset.done[env_i])
                sample.append(obs_reset.is_first[env_i])
                sample.append(self.model_step.clone())
                buffer_infos = self.replay_buffer.append_step(sample, env_i)

            # Add Buffer Infos
            for key, value in buffer_infos.items():
                self.add_info(key, value)

    def on_train_begin(self):

        # Pre Fill Buffer
        if self.config.pre_fill_steps > 0 and self.replay_buffer.num_steps < self.config.pre_fill_steps:
            print("Prefill dataset with {} steps, policy={}".format(self.config.pre_fill_steps, "random" if self.config.sample_pre_fill_steps else "sample"))
            while self.replay_buffer.num_steps < self.config.pre_fill_steps:
                self.env_step()

        # Thread Env Step Loop
        if self.config.thread_env_step:
            self.locks_env_step = [torch.multiprocessing.Lock() for _ in range(3)]
            self.locks_env_step[0].acquire()
            self.locks_env_step[2].acquire()
            threading.Thread(target=self.env_step_loop).start()

        # Init TBTT prev_states
        self.tbtt_hidden_states = self.rssm.initial(batch_size=self.replay_buffer.batch_size, dtype=torch.float32, detach_learned=True, device=self.device)

    def compile(self):
        
        # Compile World Model
        model_params = [self.rssm.parameters(), self.reward_network.parameters(), self.continue_network.parameters()]
        if not self.config.ttmbrl:
            model_params.append(self.encoder_network.parameters())
            model_params.append(self.decoder_network.parameters())
        self.world_model.compile(
            optimizer=optimizers.Adam(params=[
                {"params": itertools.chain(*model_params), "lr": self.config.model_lr, "grad_max_norm": self.config.model_grad_max_norm, "eps": self.config.model_eps}, 
            ], weight_decay=self.config.opt_weight_decay), 
            losses={},
            loss_weights={},
            metrics=None,
            decoders=None
        )

        # Compile Actor Model
        self.actor_model.compile(
            optimizer=optimizers.Adam(params=[
                {"params": self.policy_network.parameters(), "lr": self.config.actor_lr, "grad_max_norm": self.config.actor_grad_max_norm, "eps": self.config.actor_eps},
            ], weight_decay=self.config.opt_weight_decay), 
            losses={},
            loss_weights={},
            metrics=None,
            decoders=None
        )

        # Compile Value Model
        self.value_model.compile(
            optimizer=optimizers.Adam(params=[
                {"params": self.value_network.parameters(), "lr": self.config.value_lr, "grad_max_norm": self.config.value_grad_max_norm, "eps": self.config.value_eps}, 
            ], weight_decay=self.config.opt_weight_decay), 
            losses={},
            loss_weights={},
            metrics=None,
            decoders=None
        )

        # Model Step
        self.model_step = self.world_model.optimizer.param_groups[0]["lr_scheduler"].model_step

        # Optimizer
        self.optimizer = {"world_model": self.world_model.optimizer, "actor_model": self.actor_model.optimizer, "value_model": self.value_model.optimizer}

        # Set Compiled to True
        self.compiled = True

    def env_step_loop(self):

        self.locks_env_step[1].acquire()

        # Env Step
        num_env_steps = (self.config.batch_size * self.config.L) / (self.config.env_step_period * self.config.num_envs)

        while 1:

            # Train Step Check
            self.locks_env_step[0].acquire()
            self.locks_env_step[1].release()
            self.locks_env_step[2].acquire()

            self.locks_env_step[0].release()
            self.locks_env_step[1].acquire()
            self.locks_env_step[2].release()
            
            # Env step every n model step
            if 0 < num_env_steps < 1:
                model_step_period = 1 / num_env_steps
                if self.model_step % model_step_period == 0:
                    with torch.cuda.amp.autocast(enabled=self.config.precision!=torch.float32, dtype=self.config.precision):
                        self.env_step()
            
            # n env steps per model step
            else:
                with torch.cuda.amp.autocast(enabled=self.config.precision!=torch.float32, dtype=self.config.precision):
                    for i in range(int(num_env_steps)):
                        self.env_step()

    def env_step(self):

        # Eval Mode for BN
        training = self.training
        if self.config.thread_env_step:
            encoder_network_env = self.encoder_network_env
            rssm_env = self.rssm_env
            policy_network_env = self.policy_network_env
        else:
            encoder_network_env = self.encoder_network
            rssm_env = self.rssm
            policy_network_env = self.policy_network
        encoder_network_env.eval()
        rssm_env.eval()
        policy_network_env.eval()

        ###############################################################################
        # Forward / Env Step
        ###############################################################################

        # Recover State / hidden
        state = self.episode_history.state
        hidden = self.episode_history.hidden

        # Unpack hidden
        latent, action = hidden

        # Transfer to device
        state = self.transfer_to_device(state)
        latent = self.transfer_to_device(latent)
        action = self.transfer_to_device(action)

        # Forward Policy Network
        with torch.no_grad():

            # Repr State
            emb = encoder_network_env(self.preprocess_inputs(state, time_stacked=False))
            latent, _ = rssm_env(latent, action, emb, is_first=torch.zeros(self.config.num_envs))
            feat = rssm_env.get_feat(latent)

            # Policy Sample
            action = policy_network_env(feat).sample().cpu()

        # Clip Action
        if not self.config.policy_discrete:
            action = action.type(torch.float32).clip(self.env.clip_low, self.env.clip_high)

        # Env Step
        if (self.replay_buffer.num_steps < self.config.pre_fill_steps) and self.config.sample_pre_fill_steps:
            action = self.env.sample()
        obs = self.env.step(action.argmax(dim=-1) if self.config.policy_discrete else action)

        # Update Hidden
        hidden = (latent, action)

        ###############################################################################
        # Update Infos / Buffer
        ###############################################################################

        # Update training_infos
        self.action_step += self.env.action_repeat * self.config.num_envs
        self.ep_rewards += obs.reward.to(self.ep_rewards.device)

        # Update History State
        self.episode_history.state = obs.state
        self.episode_history.hidden = hidden
        self.episode_history.ep_step += self.env.action_repeat
        
        # Update History Episodes
        for env_i in range(self.config.num_envs):
            if not obs.error[env_i]:
                self.episode_history.episodes[env_i].states.append(obs.state[env_i])
                self.episode_history.episodes[env_i].actions.append(action[env_i])
                self.episode_history.episodes[env_i].rewards.append(obs.reward[env_i])
                self.episode_history.episodes[env_i].dones.append(obs.done[env_i])
                self.episode_history.episodes[env_i].is_firsts.append(obs.is_first[env_i])
                self.episode_history.episodes[env_i].model_steps.append(self.model_step.clone())

        # Update Traj Buffer
        if self.config.traj_buffer:
            for env_i in range(self.config.num_envs):
                if not obs.error[env_i]:
                    sample = []
                    sample.append(obs.state[env_i])
                    sample.append(action[env_i])
                    sample.append(obs.reward[env_i])
                    sample.append(obs.done[env_i])
                    sample.append(obs.is_first[env_i])
                    sample.append(self.model_step.clone())
                    buffer_infos = self.replay_buffer.append_step(sample, env_i)

                    # Add Buffer Infos
                    for key, value in buffer_infos.items():
                        self.add_info(key, value)

        ###############################################################################
        # Reset Env
        ###############################################################################

        # Is_last / Time Limit
        for env_i in range(self.config.num_envs):
            if obs.is_last[env_i]:

                # Set finished_episode
                finished_episode = []
                finished_episode.append(torch.stack(self.episode_history.episodes[env_i].states, dim=0))
                finished_episode.append(torch.stack(self.episode_history.episodes[env_i].actions, dim=0))
                finished_episode.append(torch.stack(self.episode_history.episodes[env_i].rewards, dim=0))
                finished_episode.append(torch.stack(self.episode_history.episodes[env_i].dones, dim=0))
                finished_episode.append(torch.stack(self.episode_history.episodes[env_i].is_firsts, dim=0))
                finished_episode.append(torch.stack(self.episode_history.episodes[env_i].model_steps, dim=0))

                # Copy Episode
                finished_episode = copy.deepcopy(finished_episode)

                # Add Infos
                self.add_info("episode_steps", self.episode_history.ep_step[env_i].item())
                self.add_info("episode_reward_total", self.ep_rewards[env_i].item())

                # Reset Episode Step
                self.episode_history.ep_step[env_i] = 0

                # Reset Hidden
                latent = self.rssm.initial(batch_size=1, dtype=torch.float32, detach_learned=True)
                action = torch.zeros(self.env.num_actions, dtype=torch.float32)
                for key in self.episode_history.hidden[0]:
                    self.episode_history.hidden[0][key][env_i] = latent[key].squeeze(dim=0)
                self.episode_history.hidden[1][env_i] = action

                # Reset Env
                obs_reset = self.env.reset(env_i)
                self.episode_history.state[env_i] = obs_reset.state

                # Reset Episode History
                self.episode_history.episodes[env_i] = AttrDict(
                    states=[obs_reset.state],
                    actions=[torch.zeros(self.env.num_actions, dtype=torch.float32)],
                    rewards=[obs_reset.reward],
                    dones=[obs_reset.done],
                    is_firsts=[obs_reset.is_first],
                    model_steps=[self.model_step.clone()]
                )

                # Update Traj Buffer
                if self.config.traj_buffer:
                    sample = []
                    sample.append(obs_reset.state)
                    sample.append(torch.zeros(self.env.num_actions, dtype=torch.float32))
                    sample.append(obs_reset.reward)
                    sample.append(obs_reset.done)
                    sample.append(obs_reset.is_first)
                    sample.append(self.model_step.clone())
                    buffer_infos = self.replay_buffer.append_step(sample, env_i)

                    # Add Buffer Infos
                    for key, value in buffer_infos.items():
                        self.add_info(key, value)

                # Update training_infos
                self.episodes += 1
                self.ep_rewards[env_i] = 0.0

                # Append to buffer
                if not self.config.traj_buffer:
                    buffer_infos = self.replay_buffer.append_episode(finished_episode)

                    # Add Buffer Infos
                    for key, value in buffer_infos.items():
                        self.add_info(key, value)

        # Default Mode
        encoder_network_env.train(mode=training)
        rssm_env.train(mode=training)
        policy_network_env.train(mode=training)

    def update_target_networks(self, critic_ema_decay):

        # Update Target Networks
        if 0 <= critic_ema_decay <= 1:

            # Soft Update
            for param_target, param_net in zip(self.value_network_target.parameters(), self.value_network.parameters()):
                param_target.mul_(1 - critic_ema_decay)
                param_target.add_(critic_ema_decay * param_net.detach())
        else:

            # Hard Update
            if self.model_step % critic_ema_decay == 0:
                self.value_network_target.load_state_dict(self.value_network.state_dict())

    def update_env_step_networks(self):

        if self.config.thread_env_step:
            self.encoder_network_env.load_state_dict(self.encoder_network.state_dict())
            self.rssm_env.load_state_dict(self.rssm.state_dict())
            self.policy_network_env.load_state_dict(self.policy_network.state_dict())

    def train_step(self, inputs, targets, precision, grad_scaler, accumulated_steps, acc_step, eval_training):

        # Init Dict
        batch_losses = {}
        batch_metrics = {}

        # Preprocess state (uint8 to float32)
        inputs = self.preprocess_inputs(inputs, time_stacked=True)

        ###############################################################################
        # World Train Step
        ###############################################################################

        # World Model Step
        if self.config.ttmbrl:
            self.set_require_grad([self.policy_network, self.value_network, self.encoder_network, self.decoder_network], False)
            self.set_require_grad([self.rssm, self.reward_network, self.continue_network], True)
        else:
            self.set_require_grad([self.policy_network, self.value_network], False)
            self.set_require_grad([self.encoder_network, self.decoder_network, self.rssm, self.reward_network, self.continue_network], True)
        world_model_batch_losses, world_model_batch_metrics, _ = self.world_model.train_step(inputs, targets, precision, grad_scaler, accumulated_steps, acc_step, eval_training)
        batch_losses.update({"world_model_" + key: value for key, value in world_model_batch_losses.items()})
        batch_metrics.update({"world_model_" + key: value for key, value in world_model_batch_metrics.items()})
        self.infos.update({"world_model_" + key: value for key, value in self.world_model.infos.items()})

        ###############################################################################
        # Actor Model Step
        ###############################################################################

        self.set_require_grad(self.policy_network, True)
        self.set_require_grad([self.encoder_network, self.decoder_network, self.rssm, self.reward_network, self.continue_network, self.value_network], False)
        actor_model_batch_losses, actor_model_batch_metrics, _ = self.actor_model.train_step(inputs, targets, precision, grad_scaler, accumulated_steps, acc_step, eval_training)
        batch_losses.update({"actor_model_" + key: value for key, value in actor_model_batch_losses.items()})
        batch_metrics.update({"actor_model_" + key: value for key, value in actor_model_batch_metrics.items()})
        self.infos.update({"actor_model_" + key: value for key, value in self.actor_model.infos.items()})

        ###############################################################################
        # Value Model Step
        ###############################################################################

        self.set_require_grad(self.value_network, True)
        self.set_require_grad([self.encoder_network, self.decoder_network, self.rssm, self.reward_network, self.continue_network, self.policy_network], False)
        value_model_batch_losses, value_model_batch_metrics, _ = self.value_model.train_step(inputs, targets, precision, grad_scaler, accumulated_steps, acc_step, eval_training)
        batch_losses.update({"value_model_" + key: value for key, value in value_model_batch_losses.items()})
        batch_metrics.update({"value_model_" + key: value for key, value in value_model_batch_metrics.items()})
        self.infos.update({"value_model_" + key: value for key, value in self.value_model.infos.items()})

        ###############################################################################
        # Update Target Networks
        ###############################################################################

        # Update value target
        self.update_target_networks(self.config.critic_ema_decay)

        ###############################################################################
        # Env Step
        ###############################################################################

        if not self.config.ttmbrl:

            if self.config.thread_env_step:

                    self.locks_env_step[0].release()
                    self.locks_env_step[1].acquire()
                    self.locks_env_step[2].release()

                    # Update Env Step Networks
                    self.update_env_step_networks()

                    self.locks_env_step[0].acquire()
                    self.locks_env_step[1].release()
                    self.locks_env_step[2].acquire()

            else:

                # Env Step
                num_env_steps = (self.config.batch_size * self.config.L) / (self.config.env_step_period * self.config.num_envs)

                # Env step every n model step
                if 0 < num_env_steps < 1:
                    model_step_period = 1 / num_env_steps
                    if self.model_step % model_step_period == 0:
                        with torch.cuda.amp.autocast(enabled=precision!=torch.float32, dtype=precision):
                            self.env_step()
                    
                # n env steps per model step
                else:
                    with torch.cuda.amp.autocast(enabled=precision!=torch.float32, dtype=precision):
                        for i in range(int(num_env_steps)):
                            self.env_step()

                # Update Infos
                self.infos["episodes"] = self.episodes.item()
                for env_i in range(self.config.num_envs):
                    self.infos["ep_rewards_{}".format(env_i)] = round(self.ep_rewards[env_i].item(), 2)
                self.infos["step"] = self.model_step
                self.infos["action_step"] = self.action_step.item()

        # Built
        if not self.built:
            self.built = True

        return batch_losses, batch_metrics, _
    
    class WorldModel(models.Model):

        def __init__(self, outer):
            super().__init__(name="World Model")
            object.__setattr__(self, "outer", outer)

        def __getattr__(self, name):
            return getattr(self.outer, name)

        def forward(self, inputs):

            # Unpack Inputs 
            states, actions, rewards, dones, is_firsts, model_steps = inputs

            # Outputs
            outputs = {}

            ###############################################################################
            # Model Forward
            ###############################################################################

            assert actions.shape[1] == self.config.L

            # Forward Representation Network (B, L, D)
            embed = self.encoder_network(states)

            # Model Observe (B, L, D)
            posts, priors = self.rssm.observe(
                embed=embed, 
                prev_actions=actions, 
                is_firsts=is_firsts, 
                prev_state=self.tbtt_hidden_states if self.config.tbtt else None
            )

            # Save Prev States for TBTT
            self.outer.figure_hidden_states = self.tbtt_hidden_states # keep for figures
            self.outer.tbtt_hidden_states = {key: value[:, -1].detach() for key, value in posts.items()}

            # Get feat (B, L, Dfeat)
            feats = self.rssm.get_feat(posts)

            # Predict reward (B, L, 1)
            model_rewards = self.reward_network(feats)

            # Predict Discounts
            discount_pred = self.continue_network(feats)

            ###############################################################################
            # Model Reconstruction Loss
            ###############################################################################

            if not self.config.ttmbrl:

                # Rec Images (B, L, ...)
                states_pred = self.decoder_network(feats)

                # Model Image Loss
                self.add_loss("model_image", - states_pred.log_prob(states.detach()).mean(), weight=self.config.loss_decoder_scale)

            ###############################################################################
            # Model kl Loss
            ###############################################################################

            # KL
            kl_prior = torch.distributions.kl.kl_divergence(self.rssm.get_dist({k:v.detach() for k, v in posts.items()}), self.rssm.get_dist(priors))
            kl_post = torch.distributions.kl.kl_divergence(self.rssm.get_dist(posts), self.rssm.get_dist({k:v.detach() for k, v in priors.items()}))

            # Add losses, Mean after Free Nats
            self.add_loss("kl_prior", torch.mean(torch.clip(kl_prior, min=self.config.free_nats)), weight=self.config.loss_kl_prior_scale)
            self.add_loss("kl_post", torch.mean(torch.clip(kl_post, min=self.config.free_nats)), weight=self.config.loss_kl_post_scale)

            ###############################################################################
            # Model Reward Loss
            ###############################################################################

            # Model Reward Loss
            self.add_loss("model_reward", - model_rewards.log_prob(rewards.unsqueeze(dim=-1).detach()).mean(), weight=self.config.loss_reward_scale)

            ###############################################################################
            # Model Discount Loss
            ###############################################################################

            # Model Discount Loss
            self.add_loss("model_discount", - discount_pred.log_prob((1.0 - dones).unsqueeze(dim=-1).detach()).mean(), self.config.loss_discount_scale)

            ###############################################################################
            # Prepare Inputs
            ###############################################################################

            # Flatten and detach post (B, L, D) -> (B*L, D) = (B', D)
            self.outer.detached_posts = {k: v.flatten(start_dim=0, end_dim=1).detach() for k, v in posts.items()}

            return outputs
        
    class ActorModel(models.Model):

        def __init__(self, outer):
            super().__init__(name="Actor Model")
            object.__setattr__(self, "outer", outer)

        def __getattr__(self, name):
            return getattr(self.outer, name)
        
        def forward(self, inputs):

            # Unpack Inputs 
            states, actions, rewards, dones, is_firsts, model_steps  = inputs

            # Outputs
            outputs = {}

            ###############################################################################
            # Policy Forward
            ###############################################################################

            prev_state = self.detached_posts

            # Model Imagine H next states (B', 1+H, D) with state synchronized actions
            img_states = self.rssm.imagine(p_net=self.policy_network, prev_state=prev_state, img_steps=self.config.H)

            # Get feat (B', 1+H, Dfeat)
            feats = self.rssm.get_feat(img_states)

            # Predict rewards (B', 1+H, 1)
            model_rewards = self.reward_network(feats)

            # Predict Values (B', 1+H, 1)
            if self.config.target_value_reg:
                values = self.value_network(feats)
            else:
                values = self.value_network_target(feats)

            # Predict Discounts (B', 1+H, 1)
            discounts = self.continue_network(feats).mode # 0 / 1

            # Override discount prediction for the first step with the true
            # discount factor from the replay buffer.
            true_first = (1.0 - dones.flatten(start_dim=0, end_dim=1)).unsqueeze(dim=-1).unsqueeze(dim=-1) # 0 or 1
            discounts = torch.cat([true_first, discounts[:, 1:]], dim=1)

            ###############################################################################
            # Policy Loss
            ###############################################################################

            # (B', 1+H, 1)
            weights = torch.cumprod(self.config.gamma * discounts, dim=1).detach() / self.config.gamma

            # Compute lambda returns (B', H, 1), one action grad lost because of next value
            returns = self.compute_td_lambda(rewards=model_rewards.mode()[:, 1:], values=values.mode()[:, 1:], discounts=self.config.gamma * discounts[:, 1:])
            self.add_info("returns_mean", returns.mean().item())

            # Update Perc
            offset, invscale = self.update_perc(returns)

            # Norm Returns using quantiles ema ~ [0:1]
            normed_returns = (returns - offset) / invscale # 1:H+1
            normed_base = (values.mode()[:, :-1] - offset) / invscale # 0:H

            # advantage (B', H), gradient only back-propageted thought normed_returns (Vt+1 and rt+1) since Vt does not depend on At and stop_grad is used to sample action from state
            advantage = (normed_returns - normed_base).squeeze(dim=-1)

            # Policy Dist (B', 1+H, A)
            policy_dist = self.policy_network(feats.detach()) 

            # Actor Loss
            if self.config.actor_grad == "dynamics":
                actor_loss = advantage
            elif self.config.actor_grad == "reinforce":
                actor_loss = policy_dist.log_prob(img_states["action"].detach())[:, :-1] * advantage.detach()
            else:
                raise Exception("Unknown actor grad: {}".format(self.actor_grad))
            
            # Add Negative Entropy loss
            policy_ent = policy_dist.entropy()[:, :-1]
            self.add_info("policy_ent", policy_ent.mean().item())
            actor_loss += self.config.eta_entropy * policy_ent

            # Apply weights
            actor_loss *= weights[:, :-1].squeeze(dim=-1)

            # Add loss
            self.add_loss("actor", - actor_loss.mean())  

            self.outer.detached_feats = feats.detach()
            self.outer.detached_returns = returns.detach()
            self.outer.detached_weights = weights.detach()

            return outputs
        
    class ValueModel(models.Model):

        def __init__(self, outer):
            super().__init__(name="Value Model")
            object.__setattr__(self, "outer", outer)

        def __getattr__(self, name):
            return getattr(self.outer, name)
        
        def forward(self, inputs):

            # Unpack Inputs 
            states, actions, rewards, dones, is_firsts, model_steps  = inputs

            # Outputs
            outputs = {}

            ###############################################################################
            # Value Loss
            ###############################################################################

            feats = self.detached_feats
            returns = self.detached_returns
            weights = self.detached_weights

            # Value (B', H, 1)
            value_dist = self.value_network(feats.detach()[:, :-1])

            # Value Loss
            value_loss = value_dist.log_prob(returns.detach())
            
            # Add Regularization
            if self.config.target_value_reg:
                with torch.no_grad():
                    value_target = self.value_network_target(feats.detach()[:, :-1]).mode()
                value_loss += self.config.critic_slow_reg_scale * value_dist.log_prob(value_target.detach())

            # Weight loss
            value_loss *= weights[:, :-1].squeeze(dim=-1)

            # Add Loss
            self.add_loss("value", - value_loss.mean())
            return outputs
    
    def update_perc(self, returns):

        # Compute percentiles (,)
        low = torch.quantile(returns.detach(), q=self.config.return_norm_perc_low)
        high = torch.quantile(returns.detach(), q=self.config.return_norm_perc_high)

        # Update percentiles ema
        self.perc_low = self.config.return_norm_decay * self.perc_low + (1 - self.config.return_norm_decay) * low
        self.perc_high = self.config.return_norm_decay * self.perc_high + (1 - self.config.return_norm_decay) * high
        self.add_info("perc_low", self.perc_low.item())
        self.add_info("perc_high", self.perc_high.item())

        # Compute offset, invscale
        offset = self.perc_low
        invscale = torch.clip(self.perc_high - self.perc_low, min=1.0 / self.config.return_norm_limit)

        return offset.detach(), invscale.detach()
    
    def get_perc(self):

        # Compute offset, invscale
        offset = self.perc_low
        invscale = torch.clip(self.perc_high - self.perc_low, min=1.0 / self.config.return_norm_limit)

        return offset.detach(), invscale.detach()
    
    def compute_td_lambda(self, rewards, values, discounts):

        # Init for loop
        interm = rewards + discounts * (1 - self.config.lambda_td) * values
        vals = [values[:, -1]]

        # Recurrence loop
        for t in reversed(range(interm.shape[1])):
            vals.append(interm[:, t] + discounts[:, t] * self.config.lambda_td * vals[-1])

        # Stack and slice init val
        lambda_values = torch.stack(list(reversed(vals))[:-1], dim=1)

        return lambda_values

    def play(self, verbose=False, policy_mode="mode"):

        assert policy_mode in ["sample", "mode", "random"], policy_mode

        # Reset
        obs = self.env_eval.reset()

        # TT-MBRL init
        if self.config.ttmbrl:

            # Save Training hiddens
            if hasattr(self, "tbtt_hidden_states"):
                tbtt_hidden_states_save = self.tbtt_hidden_states
            else:
                tbtt_hidden_states_save = None

            # Compile Model
            self.compile()

            # History
            eval_episode_history = AttrDict(
                states=[obs.state],
                actions=[torch.zeros(self.env.num_actions, dtype=torch.float32)],
                rewards=[obs.reward],
                dones=[obs.done],
                is_firsts=[obs.is_first],
                model_steps=[self.model_step.clone()]
            )

            # Grad Scaler
            grad_scaler = torch.cuda.amp.GradScaler(enabled=False)

            if self.config.ttmbrl_batch_size_train > 0:
                dataset_train = iter(torch.utils.data.DataLoader(
                    dataset=self.replay_buffer,
                    batch_size=self.config.ttmbrl_batch_size_train,
                    shuffle=True,
                    num_workers=0,
                    collate_fn=self.replay_buffer.collate_fn,
                    pin_memory=False,
                    drop_last=True
                ))

        # Transfer to device
        state = self.transfer_to_device(obs.state)
        latent = self.transfer_to_device(self.rssm.initial(1, dtype=obs.reward.dtype, detach_learned=True))
        action = self.transfer_to_device(torch.zeros(1, self.env.num_actions, dtype=obs.reward.dtype))

        # Init values
        total_rewards = 0
        step = 0

        # Episode loop
        while 1:

            # Representation Network
            with torch.no_grad():
                emb = self.encoder_network(self.preprocess_inputs(state.unsqueeze(dim=0), time_stacked=False))
                latent, _ = self.rssm(latent, action, emb, is_first=torch.zeros(1))
                feat = self.rssm.get_feat(latent)

            # Policy
            if policy_mode == "sample":
                with torch.no_grad():
                    action = self.policy_network(feat).sample()
            elif policy_mode == "mode":
                with torch.no_grad():
                    action = self.policy_network(feat).mode()
            elif policy_mode == "random":
                action = self.transfer_to_device(self.env_eval.sample().unsqueeze(dim=0))

            # Env step
            obs = self.env_eval.step(action.argmax(dim=-1).squeeze(dim=0) if self.config.policy_discrete else action.squeeze(dim=0))
            state = self.transfer_to_device(obs.state)
            step += self.env_eval.action_repeat
            total_rewards += obs.reward

            # TT-MBRL update
            if self.config.ttmbrl:

                assert self.config.ttmbrl_batch_size_test > 0 or self.config.ttmbrl_batch_size_train > 0

                eval_episode_history.states.append(obs.state)
                eval_episode_history.actions.append(action.squeeze(dim=0).cpu())
                eval_episode_history.rewards.append(obs.reward)
                eval_episode_history.dones.append(obs.done)
                eval_episode_history.is_firsts.append(obs.is_first)
                eval_episode_history.model_steps.append(self.model_step.clone())

                # TT-MBRL step
                if (step / self.env_eval.action_repeat) % self.config.ttmbrl_period == 0:                 

                    # Train Mode
                    self.train()

                    # Test
                    if len(eval_episode_history.actions) < self.config.L:

                        # Pad minibatch with train samples
                        if self.config.ttmbrl_batch_size_test > 0 and self.config.ttmbrl_batch_size_train > 0:

                            assert self.config.ttmbrl_batch_size_train == self.config.ttmbrl_batch_size_test

                            inputs = [
                                torch.stack(eval_episode_history.states, dim=0).repeat(self.config.ttmbrl_batch_size_test, 1, 1, 1, 1),
                                torch.stack(eval_episode_history.actions, dim=0).repeat(self.config.ttmbrl_batch_size_test, 1, 1),
                                torch.stack(eval_episode_history.rewards, dim=0).repeat(self.config.ttmbrl_batch_size_test, 1),
                                torch.stack(eval_episode_history.dones, dim=0).repeat(self.config.ttmbrl_batch_size_test, 1),
                                torch.stack(eval_episode_history.is_firsts, dim=0).repeat(self.config.ttmbrl_batch_size_test, 1),
                                torch.stack(eval_episode_history.model_steps, dim=0).repeat(self.config.ttmbrl_batch_size_test, 1),
                            ]
                            inputs_list_train = next(dataset_train)["inputs"]
                            inputs = [torch.cat([elt_train[:, :-len(eval_episode_history.actions)], elt_test], dim=1) for elt_test, elt_train in zip(inputs, inputs_list_train)]
                        
                        # Repeat minibatch
                        elif self.config.ttmbrl_batch_size_test > 0 and self.config.ttmbrl_batch_size_train == 0:

                            inputs = [
                                torch.stack(eval_episode_history.states, dim=0).repeat(self.config.ttmbrl_batch_size_test, self.config.L // len(eval_episode_history.actions) + 1, 1, 1, 1)[:, :self.config.L],
                                torch.stack(eval_episode_history.actions, dim=0).repeat(self.config.ttmbrl_batch_size_test, self.config.L // len(eval_episode_history.actions) + 1, 1)[:, :self.config.L],
                                torch.stack(eval_episode_history.rewards, dim=0).repeat(self.config.ttmbrl_batch_size_test, self.config.L // len(eval_episode_history.actions) + 1)[:, :self.config.L],
                                torch.stack(eval_episode_history.dones, dim=0).repeat(self.config.ttmbrl_batch_size_test, self.config.L // len(eval_episode_history.actions) + 1)[:, :self.config.L],
                                torch.stack(eval_episode_history.is_firsts, dim=0).repeat(self.config.ttmbrl_batch_size_test, self.config.L // len(eval_episode_history.actions) + 1)[:, :self.config.L],
                                torch.stack(eval_episode_history.model_steps, dim=0).repeat(self.config.ttmbrl_batch_size_test, self.config.L // len(eval_episode_history.actions) + 1)[:, :self.config.L],
                            ]

                    else:

                        # Sample minibatch 
                        if self.config.ttmbrl_batch_size_test > 0:

                            start_ts = torch.randint(0, len(eval_episode_history.actions) - self.config.L + 1, (self.config.ttmbrl_batch_size_test,))
                            inputs = [
                                torch.stack([torch.stack(eval_episode_history.states[start_t:start_t+self.config.L], dim=0) for start_t in start_ts], dim=0),
                                torch.stack([torch.stack(eval_episode_history.actions[start_t:start_t+self.config.L], dim=0) for start_t in start_ts], dim=0),
                                torch.stack([torch.stack(eval_episode_history.rewards[start_t:start_t+self.config.L], dim=0) for start_t in start_ts], dim=0),
                                torch.stack([torch.stack(eval_episode_history.dones[start_t:start_t+self.config.L], dim=0) for start_t in start_ts], dim=0),
                                torch.stack([torch.stack(eval_episode_history.is_firsts[start_t:start_t+self.config.L], dim=0) for start_t in start_ts], dim=0),
                                torch.stack([torch.stack(eval_episode_history.model_steps[start_t:start_t+self.config.L], dim=0) for start_t in start_ts], dim=0),
                            ]

                    # Train
                    if self.config.ttmbrl_batch_size_train > 0:
                        inputs_list_train = next(dataset_train)["inputs"]
                        if self.config.ttmbrl_batch_size_test > 0:
                            inputs = [torch.cat([elt_test, elt_train], dim=0) for elt_test, elt_train in zip(inputs, inputs_list_train)]
                        else:
                            inputs = inputs_list_train

                    # Train Step
                    self.tbtt_hidden_states = self.rssm.initial(batch_size=self.config.ttmbrl_batch_size_test + self.config.ttmbrl_batch_size_train, dtype=torch.float32, detach_learned=True, device=self.device)
                    self.train_step(inputs=self.transfer_to_device(inputs), targets=[], precision=torch.float32, grad_scaler=grad_scaler, accumulated_steps=1, acc_step=0, eval_training=False)

                    # Eval mode
                    self.eval()

            # Is_last = Game Over or Time Limit
            if obs.is_last:
                break

        outputs = AttrDict({"score": total_rewards, "steps": step})

        # Recover Training hiddens
        if self.config.ttmbrl:
            self.tbtt_hidden_states = tbtt_hidden_states_save

        return outputs

    def eval_step(self, inputs, targets, verbose=False):

        # Clone State Dict
        if self.config.ttmbrl:
            state_dict = {key: value.clone() for key, value in self.state_dict().items()}

        # play
        outputs_ = self.play(verbose=verbose)
        outputs = {"score": torch.tensor(outputs_.score), "steps": torch.tensor(outputs_.steps)}

        # Update Infos
        for key, value in outputs.items():
            self.infos["ep_{}".format(key)] = value.item()

        # Load State Dict
        if self.config.ttmbrl:
            self.load_state_dict(state_dict)

        return {}, outputs, {}, {}
    
    def log_figure(self, step, inputs, targets, writer, tag, save_image=False): 

        # Eval Mode
        mode = self.training
        self.eval()

        # Preprocess state (uint8 to float32)
        inputs = self.preprocess_inputs(inputs, time_stacked=True)

        # Unpack Inputs 
        states, actions, rewards, dones, is_firsts, model_steps = inputs

        with torch.no_grad():

            # Forward Representation Network (B, L, D)
            embed = self.encoder_network(states)

            ###############################################################################
            # Model
            ###############################################################################

            # Model Observe (B, L, D)
            posts, _ = self.rssm.observe(
                embed=embed, 
                prev_actions=actions, 
                is_firsts=is_firsts, 
                prev_state=self.figure_hidden_states if self.config.tbtt else None
            )

            # Get feat (B, L, 2*D)
            feats = self.rssm.get_feat(posts)

            # Rec States (B, L, ...)
            states_rec = self.decoder_network(feats).mode()

            ###############################################################################
            # Imaginary
            ###############################################################################

            # Initial State
            if self.config.log_figure_context_frames == 0:
                prev_state = self.transfer_to_device(self.rssm.initial(batch_size=embed.shape[0], dtype=embed.dtype))
            else:
                prev_state = {k: v[:, self.config.log_figure_context_frames-1] for k, v in posts.items()}

            # Model Imagine (B, 1+L-C, D)
            img_states = self.rssm.imagine(p_net=self.policy_network, prev_state=prev_state, img_steps=self.config.L-self.config.log_figure_context_frames)

            # Get feat (B', 1+L-C, 2*D)
            feats_img = self.rssm.get_feat(img_states)

            # Concat Context and Img feats
            feats_img = torch.cat([feats[:, :self.config.log_figure_context_frames], feats_img[:, 1:]], dim=1)

            # Img States (B, L, ...)
            states_img = self.decoder_network(feats_img).mode()

        # Shift to 0 1
        states_shift = states.clip(-0.5, 0.5) + 0.5
        states_rec_shift = states_rec.clip(-0.5, 0.5) + 0.5
        error_shift = 1 - torch.abs(states_rec_shift - states_shift).mean(dim=2, keepdim=True).repeat(1, 1, 3, 1, 1)
        states_img_shift = states_img.clip(-0.5, 0.5) + 0.5

        # Expand is Firsts
        is_firsts = is_firsts.unsqueeze(dim=-1).unsqueeze(dim=-1).unsqueeze(dim=-1).expand_as(states_shift) * states_shift

        # Concat Outputs
        outputs = torch.concat([
            is_firsts, 
            states_shift, 
            states_rec_shift, 
            error_shift,
            states_img_shift, 
        ], dim=1).flatten(start_dim=0, end_dim=1)

        # Add Figure to logs
        if writer != None:

            # Log Image
            fig = torchvision.utils.make_grid(outputs, nrow=self.config.L, normalize=False, scale_each=False).cpu()
            writer.add_image(tag, fig, step)

        # Default Mode
        self.train(mode=mode)