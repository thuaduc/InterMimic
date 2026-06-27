# Copyright (c) 2018-2022, NVIDIA Corporation
# All rights reserved.

from rl_games.algos_torch import network_builder

import torch
import torch.nn as nn

from .intermimic_obs_gatherer import FactoredObsGatherer


class TransformerActorNet(nn.Module):
    """
    Tokenize observations into per-body-group tokens (same split as factored policy),
    run a transformer encoder, pool tokens, and output action means.
    """

    def __init__(self, input_shape, actions_num, transformer_config=None):
        super().__init__()

        if transformer_config is None:
            transformer_config = {}

        self.gather = FactoredObsGatherer(input_shape)
        self.obs_per_timestep = self.gather.obs_per_timestep
        self.n_timesteps = self.gather.n_timesteps
        self.n_tokens_per_step = len(FactoredObsGatherer.TOKEN_GROUPS)
        self.max_tokens = self.n_tokens_per_step * self.n_timesteps

        d_model = transformer_config.get('d_model', 256)
        nhead = transformer_config.get('nhead', 8)
        num_layers = transformer_config.get('num_layers', 4)
        dim_feedforward = transformer_config.get('dim_feedforward', 1024)
        dropout = transformer_config.get('dropout', 0.0)
        token_hidden = transformer_config.get('token_hidden', 128)
        pool = transformer_config.get('pool', 'mean')

        self.d_model = d_model
        self.pool = pool

        dummy_obs = torch.zeros(1, self.obs_per_timestep)
        token_in_dims = {}
        for encoder_key, group_name, mirror_y in FactoredObsGatherer.TOKEN_GROUPS:
            feat = self.gather.gather_token_features(
                dummy_obs, encoder_key, group_name, mirror_y=mirror_y
            )
            token_in_dims[encoder_key] = feat.shape[-1]

        self.token_encoders = nn.ModuleDict()
        for encoder_key, in_dim in token_in_dims.items():
            self.token_encoders[encoder_key] = nn.Sequential(
                nn.Linear(in_dim, token_hidden),
                nn.ReLU(),
                nn.Linear(token_hidden, d_model),
            )

        self.time_embed = nn.Embedding(self.n_timesteps, d_model)
        self.group_embed = nn.Embedding(self.n_tokens_per_step, d_model)

        if pool == 'cls':
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.mu = nn.Linear(d_model, actions_num)

    def _encode_tokens(self, obs):
        B = obs.shape[0]
        obs = obs.view(B, self.n_timesteps, self.obs_per_timestep)

        tokens = []
        for t in range(self.n_timesteps):
            obs_t = obs[:, t]
            for group_idx, (encoder_key, group_name, mirror_y) in enumerate(
                FactoredObsGatherer.TOKEN_GROUPS
            ):
                feat = self.gather.gather_token_features(
                    obs_t, encoder_key, group_name, mirror_y=mirror_y
                )
                tok = self.token_encoders[encoder_key](feat)
                tok = tok + self.time_embed.weight[t] + self.group_embed.weight[group_idx]
                tokens.append(tok)

        return torch.stack(tokens, dim=1)

    def forward(self, obs):
        tokens = self._encode_tokens(obs)

        if self.pool == 'cls':
            cls = self.cls_token.expand(obs.shape[0], -1, -1)
            tokens = torch.cat([cls, tokens], dim=1)

        encoded = self.transformer(tokens)

        if self.pool == 'cls':
            pooled = encoded[:, 0]
        else:
            pooled = encoded.mean(dim=1)

        return self.mu(pooled)


class InterMimicTransformerBuilder(network_builder.A2CBuilder):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    class Network(network_builder.A2CBuilder.Network):
        def __init__(self, params, **kwargs):
            super().__init__(params, **kwargs)

            transformer_config = params.get('transformer', {})
            input_shape = kwargs.get('input_shape')
            actions_num = kwargs.get('actions_num')

            self.transformer_actor = TransformerActorNet(
                input_shape=input_shape,
                actions_num=actions_num,
                transformer_config=transformer_config,
            )

            if self.is_continuous:
                if not self.space_config['learn_sigma']:
                    sigma_init = self.init_factory.create(**self.space_config['sigma_init'])
                    self.sigma = nn.Parameter(
                        torch.zeros(actions_num, requires_grad=False, dtype=torch.float32),
                        requires_grad=False,
                    )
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
            mu = self.transformer_actor(obs)

            if self.is_discrete:
                raise NotImplementedError("Transformer network only supports continuous actions")

            if self.is_multi_discrete:
                raise NotImplementedError("Transformer network only supports continuous actions")

            if self.is_continuous:
                mu = self.mu_act(mu)

                if self.space_config['fixed_sigma']:
                    sigma = mu * 0.0 + self.sigma_act(self.sigma)
                else:
                    raise NotImplementedError("Learned sigma not yet supported for transformer network")

                return mu, sigma
            return

        def eval_critic(self, obs):
            c_out = self.critic_cnn(obs)
            c_out = c_out.contiguous().view(c_out.size(0), -1)
            c_out = self.critic_mlp(c_out)
            value = self.value_act(self.value(c_out))
            return value

    def build(self, name, **kwargs):
        net = InterMimicTransformerBuilder.Network(self.params, **kwargs)
        return net
