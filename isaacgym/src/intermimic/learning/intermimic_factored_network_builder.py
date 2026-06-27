# Copyright (c) 2018-2022, NVIDIA Corporation
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

from rl_games.algos_torch import network_builder

import torch
import torch.nn as nn
import numpy as np

from .intermimic_obs_gatherer import FactoredObsGatherer

DISC_LOGIT_INIT_SCALE = 1.0


class FactoredActorNet(nn.Module):
    """
    Factored actor network that splits observations into per-body-group features,
    encodes each group with small MLPs (with bilateral weight sharing), and combines
    via a coordination head.
    
    Body groups (SMPL-X ordering from omomo.xml):
      - root: [0] (Pelvis)
      - left_leg: [1,2,3,4] (L_Hip, L_Knee, L_Ankle, L_Toe)
      - right_leg: [5,6,7,8] (R_Hip, R_Knee, R_Ankle, R_Toe)
      - torso: [9,10,11,12,13] (Torso, Spine, Chest, Neck, Head)
      - left_arm: [14,15,16,17] (L_Thorax, L_Shoulder, L_Elbow, L_Wrist)
      - left_hand: [18..32] (15 bodies: L_Index1..L_Thumb3)
      - right_arm: [33,34,35,36] (R_Thorax, R_Shoulder, R_Elbow, R_Wrist)
      - right_hand: [37..51] (15 bodies: R_Index1..R_Thumb3)
    
    Observation layout per timestep (1599d):
      offset   0: root_h_obs (1)
      offset   1: local_body_pos (51 bodies × 3 = 153) [bodies 1..51, root removed]
      offset 154: local_body_rot_obs (52 bodies × 6 = 312)
      offset 466: local_body_vel (52 bodies × 3 = 156)
      offset 622: local_body_ang_vel (52 bodies × 3 = 156)
      offset 778: contact (31)
      offset 809: diff_local_body_pos_flat (21 key × 3 = 63)
      offset 872: diff_local_body_rot_obs (22 nohand × 6 = 132)
      offset 1004: diff_body_contact (31)
      offset 1035: local_ref_body_pos (21 key × 3 = 63)
      offset 1098: local_ref_body_rot (22 nohand × 6 = 132)
      offset 1230: diff_local_vel (21 key × 3 = 63)
      offset 1293: diff_local_ang_vel (22 nohand × 3 = 66)
      offset 1359: task_obs (object, 21)
      offset 1380: ig_all (52 × 3 = 156)
      offset 1536: (ref_ig - ig) (21 × 3 = 63)
    """
    
    def __init__(self, input_shape, actions_num, latent_dims=None, coord_mlp_units=None):
        super().__init__()

        self.gather = FactoredObsGatherer(input_shape)
        self.obs_per_timestep = self.gather.obs_per_timestep
        self.n_timesteps = self.gather.n_timesteps
        
        # Default latent dimensions per group
        if latent_dims is None:
            latent_dims = {
                'root': 128,
                'torso': 48,
                'leg': 96,
                'arm': 96,
                'hand': 144,
            }
        self.latent_dims = latent_dims
        
        # Default coordination MLP units
        if coord_mlp_units is None:
            coord_mlp_units = [1024, 1024, 512]
        
        dummy_obs = torch.zeros(1, self.obs_per_timestep)
        root_in_dim = self.gather.gather_root_features(dummy_obs).shape[-1]
        torso_in_dim = self.gather.gather_body_group_features(dummy_obs, 'torso').shape[-1]
        leg_in_dim = self.gather.gather_body_group_features(dummy_obs, 'left_leg').shape[-1]
        arm_in_dim = self.gather.gather_body_group_features(dummy_obs, 'left_arm').shape[-1]
        hand_in_dim = self.gather.gather_body_group_features(dummy_obs, 'left_hand').shape[-1]
        
        # Create encoders (2-layer MLPs with ReLU)
        self.root_encoder = self._make_encoder(root_in_dim, latent_dims['root'])
        self.torso_encoder = self._make_encoder(torso_in_dim, latent_dims['torso'])
        self.leg_encoder = self._make_encoder(leg_in_dim, latent_dims['leg'])
        self.arm_encoder = self._make_encoder(arm_in_dim, latent_dims['arm'])
        self.hand_encoder = self._make_encoder(hand_in_dim, latent_dims['hand'])
        
        # Coordination MLP
        total_latent_dim = (latent_dims['root'] + latent_dims['torso'] + 
                           2 * latent_dims['leg'] + 2 * latent_dims['arm'] + 
                           2 * latent_dims['hand']) * self.n_timesteps
        
        coord_layers = []
        in_dim = total_latent_dim
        for units in coord_mlp_units:
            coord_layers.extend([
                nn.Linear(in_dim, units),
                nn.ReLU()
            ])
            in_dim = units
        self.coord_mlp = nn.Sequential(*coord_layers)
        
        # Action head
        self.mu = nn.Linear(coord_mlp_units[-1], actions_num)
        
    def _make_encoder(self, in_dim, out_dim, hidden_dim=128):
        return nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
            nn.ReLU()
        )
    
    def forward(self, obs):
        """
        Args:
            obs: (B, n_timesteps * 1599) observation tensor
        
        Returns:
            mu: (B, actions_num) action means
        """
        B = obs.shape[0]
        obs = obs.view(B, self.n_timesteps, self.obs_per_timestep)
        
        # Encode each timestep with shared encoders
        all_latents = []
        for t in range(self.n_timesteps):
            obs_t = obs[:, t]  # (B, 1599)
            
            z_root = self.root_encoder(self.gather.gather_root_features(obs_t))
            z_torso = self.torso_encoder(self.gather.gather_body_group_features(obs_t, 'torso'))
            z_left_leg = self.leg_encoder(self.gather.gather_body_group_features(obs_t, 'left_leg'))
            z_right_leg = self.leg_encoder(
                self.gather.gather_body_group_features(obs_t, 'right_leg', mirror_y=True)
            )
            z_left_arm = self.arm_encoder(self.gather.gather_body_group_features(obs_t, 'left_arm'))
            z_right_arm = self.arm_encoder(
                self.gather.gather_body_group_features(obs_t, 'right_arm', mirror_y=True)
            )
            z_left_hand = self.hand_encoder(self.gather.gather_body_group_features(obs_t, 'left_hand'))
            z_right_hand = self.hand_encoder(
                self.gather.gather_body_group_features(obs_t, 'right_hand', mirror_y=True)
            )
            
            all_latents.append(torch.cat([z_root, z_torso, z_left_leg, z_right_leg,
                                         z_left_arm, z_right_arm, z_left_hand, z_right_hand], dim=-1))
        
        # Concatenate across timesteps
        h = torch.cat(all_latents, dim=-1)  # (B, total_latent_dim)
        
        # Coordination MLP
        h = self.coord_mlp(h)
        
        # Action head
        mu = self.mu(h)
        
        return mu


class InterMimicFactoredBuilder(network_builder.A2CBuilder):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    class Network(network_builder.A2CBuilder.Network):
        def __init__(self, params, **kwargs):
            super().__init__(params, **kwargs)
            
            # Read factored config
            factored_config = params.get('factored', {})
            latent_dims = factored_config.get('latent_dims', None)
            coord_mlp_units = factored_config.get('coord_mlp_units', None)
            
            # Build factored actor
            input_shape = kwargs.get('input_shape')
            actions_num = kwargs.get('actions_num')
            
            self.factored_actor = FactoredActorNet(
                input_shape=input_shape,
                actions_num=actions_num,
                latent_dims=latent_dims,
                coord_mlp_units=coord_mlp_units
            )
            
            # Sigma handling (for continuous actions)
            if self.is_continuous:
                if not self.space_config['learn_sigma']:
                    sigma_init = self.init_factory.create(**self.space_config['sigma_init'])
                    self.sigma = nn.Parameter(torch.zeros(actions_num, requires_grad=False, dtype=torch.float32), requires_grad=False)
                    sigma_init(self.sigma)

            return

        def forward(self, obs_dict):
            obs = obs_dict['obs']
            states = obs_dict.get('rnn_states', None)

            actor_outputs = self.eval_actor(obs)
            value = self.eval_critic(obs)

            output = actor_outputs + (value, states)

            return output

        def eval_actor(self, obs):
            mu = self.factored_actor(obs)
            
            if self.is_discrete:
                raise NotImplementedError("Factored network only supports continuous actions")

            if self.is_multi_discrete:
                raise NotImplementedError("Factored network only supports continuous actions")

            if self.is_continuous:
                mu = self.mu_act(mu)
                
                if self.space_config['fixed_sigma']:
                    sigma = mu * 0.0 + self.sigma_act(self.sigma)
                else:
                    raise NotImplementedError("Learned sigma not yet supported for factored network")

                return mu, sigma
            return

        def eval_critic(self, obs):
            # Critic uses the standard MLP on full flat observation
            c_out = self.critic_cnn(obs)
            c_out = c_out.contiguous().view(c_out.size(0), -1)
            c_out = self.critic_mlp(c_out)              
            value = self.value_act(self.value(c_out))
            return value

    def build(self, name, **kwargs):
        net = InterMimicFactoredBuilder.Network(self.params, **kwargs)
        return net
