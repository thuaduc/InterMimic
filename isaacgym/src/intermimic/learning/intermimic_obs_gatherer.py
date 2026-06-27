# Copyright (c) 2018-2022, NVIDIA Corporation
# All rights reserved.

import torch


class FactoredObsGatherer:
    """
    Splits a single-timestep observation (1599d) into per-body-group feature vectors.
    Shared by factored-MLP and transformer policies.
    """

    OBS_PER_TIMESTEP = 1599

    BODY_GROUPS = {
        'root': [0],
        'left_leg': [1, 2, 3, 4],
        'right_leg': [5, 6, 7, 8],
        'torso': [9, 10, 11, 12, 13],
        'left_arm': [14, 15, 16, 17],
        'right_arm': [33, 34, 35, 36],
        'left_hand': list(range(18, 33)),
        'right_hand': list(range(37, 52)),
    }

    KEY_BODIES = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
        33, 34, 35, 36,
    ]

    CONTACT_BODIES = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
        33, 34, 35, 36,
        20, 23, 26, 29, 32,
        39, 42, 45, 48, 51,
    ]

    # (encoder_key, body_group_name, mirror_y) — same order as factored actor
    TOKEN_GROUPS = [
        ('root', 'root', False),
        ('torso', 'torso', False),
        ('leg', 'left_leg', False),
        ('leg', 'right_leg', True),
        ('arm', 'left_arm', False),
        ('arm', 'right_arm', True),
        ('hand', 'left_hand', False),
        ('hand', 'right_hand', True),
    ]

    def __init__(self, input_shape):
        obs_size = input_shape[0]
        self.obs_per_timestep = self.OBS_PER_TIMESTEP
        self.n_timesteps = obs_size // self.obs_per_timestep
        if self.n_timesteps * self.obs_per_timestep != obs_size:
            raise ValueError(
                f"input_shape {obs_size} must be a multiple of {self.obs_per_timestep}"
            )

    def gather_root_features(self, obs_slice):
        root_h = obs_slice[:, 0:1]
        root_rot = obs_slice[:, 154:160]
        root_vel = obs_slice[:, 466:469]
        root_ang_vel = obs_slice[:, 622:625]
        task_obs = obs_slice[:, 1359:1380]
        root_ig = obs_slice[:, 1380:1383]
        return torch.cat(
            [root_h, root_rot, root_vel, root_ang_vel, task_obs, root_ig], dim=-1
        )

    def gather_body_group_features(self, obs_slice, group_name, mirror_y=False):
        B = obs_slice.shape[0]
        bodies = self.BODY_GROUPS[group_name]
        features = []

        for body_idx in bodies:
            if body_idx == 0:
                pos = torch.zeros(B, 3, device=obs_slice.device, dtype=obs_slice.dtype)
            else:
                pos_idx = body_idx - 1
                pos_start = 1 + pos_idx * 3
                pos = obs_slice[:, pos_start:pos_start + 3]

            rot_start = 154 + body_idx * 6
            rot = obs_slice[:, rot_start:rot_start + 6]
            vel_start = 466 + body_idx * 3
            vel = obs_slice[:, vel_start:vel_start + 3]
            ang_vel_start = 622 + body_idx * 3
            ang_vel = obs_slice[:, ang_vel_start:ang_vel_start + 3]

            if mirror_y:
                pos = pos.clone()
                pos[:, 1] *= -1
                vel = vel.clone()
                vel[:, 1] *= -1
                ang_vel = ang_vel.clone()
                ang_vel[:, 1] *= -1

            features.append(torch.cat([pos, rot, vel, ang_vel], dim=-1))

        contact_map = {body: i for i, body in enumerate(self.CONTACT_BODIES)}
        for body_idx in bodies:
            if body_idx in contact_map:
                contact_idx = 778 + contact_map[body_idx]
                features.append(obs_slice[:, contact_idx:contact_idx + 1])

        for body_idx in bodies:
            ig_start = 1380 + body_idx * 3
            ig = obs_slice[:, ig_start:ig_start + 3]
            if mirror_y:
                ig = ig.clone()
                ig[:, 1] *= -1
            features.append(ig)

        key_body_map = {body: i for i, body in enumerate(self.KEY_BODIES)}
        nohand_bodies = list(range(18)) + list(range(33, 37))
        nohand_map = {body: i for i, body in enumerate(nohand_bodies)}

        for body_idx in bodies:
            if body_idx in key_body_map:
                key_idx = key_body_map[body_idx]
                diff_pos = obs_slice[:, 809 + key_idx * 3:809 + key_idx * 3 + 3]
                ref_pos = obs_slice[:, 1035 + key_idx * 3:1035 + key_idx * 3 + 3]
                diff_vel = obs_slice[:, 1230 + key_idx * 3:1230 + key_idx * 3 + 3]
                ref_ig_diff = obs_slice[:, 1536 + key_idx * 3:1536 + key_idx * 3 + 3]

                if mirror_y:
                    diff_pos = diff_pos.clone()
                    diff_pos[:, 1] *= -1
                    ref_pos = ref_pos.clone()
                    ref_pos[:, 1] *= -1
                    diff_vel = diff_vel.clone()
                    diff_vel[:, 1] *= -1
                    ref_ig_diff = ref_ig_diff.clone()
                    ref_ig_diff[:, 1] *= -1

                features.append(
                    torch.cat([diff_pos, ref_pos, diff_vel, ref_ig_diff], dim=-1)
                )

            if body_idx in nohand_map:
                nohand_idx = nohand_map[body_idx]
                diff_rot = obs_slice[:, 872 + nohand_idx * 6:872 + nohand_idx * 6 + 6]
                ref_rot = obs_slice[:, 1098 + nohand_idx * 6:1098 + nohand_idx * 6 + 6]
                diff_ang_vel = obs_slice[:, 1293 + nohand_idx * 3:1293 + nohand_idx * 3 + 3]

                if mirror_y:
                    diff_ang_vel = diff_ang_vel.clone()
                    diff_ang_vel[:, 1] *= -1

                features.append(torch.cat([diff_rot, ref_rot, diff_ang_vel], dim=-1))

        return torch.cat(features, dim=-1)

    def gather_token_features(self, obs_slice, encoder_key, group_name, mirror_y=False):
        if encoder_key == 'root':
            return self.gather_root_features(obs_slice)
        return self.gather_body_group_features(obs_slice, group_name, mirror_y=mirror_y)
