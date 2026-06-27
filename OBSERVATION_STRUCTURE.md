# InterMimic Observation Structure - 100% PRECISE

## Total Observation Size: 3198 dimensions

### Structure: 2 Timesteps × 1599 dimensions

- **t+1**: Observation for next frame (1599 dims)
- **t+16**: Observation for 16 frames ahead (1599 dims)

---

## Single Timestep Breakdown (1599 dimensions)

### 1. Humanoid Observation (1359 dims)
From `_compute_humanoid_obs()` line 652:

| Component | Dims | Description |
|-----------|------|-------------|
| root_h_obs | 1 | Root height |
| local_body_pos | 153 | (52-1) bodies × 3, excluding root |
| local_body_rot_obs | 312 | 52 bodies × 6 (tan_norm representation) |
| local_body_vel | 156 | 52 bodies × 3 |
| local_body_ang_vel | 156 | 52 bodies × 3 |
| contact | 31 | 31 contact bodies (binary flags) |
| diff_local_body_pos_flat | 63 | 21 key bodies × 3 (difference from reference) |
| diff_local_body_rot_obs | 132 | 22 no-hand bodies × 6 (difference from reference) |
| diff_body_contact | 31 | 31 contact bodies (difference from reference) |
| local_ref_body_pos | 63 | 21 key bodies × 3 (reference positions) |
| local_ref_body_rot | 132 | 22 no-hand bodies × 6 (reference rotations) |
| diff_local_vel | 63 | 21 key bodies × 3 (velocity difference) |
| diff_local_ang_vel | 66 | 22 no-hand bodies × 3 (angular velocity difference) |
| **Subtotal** | **1359** | |

### 2. Object/Task Observation (21 dims)
From `compute_obj_observations()` line 699:

| Component | Dims | Description |
|-----------|------|-------------|
| local_tar_vel | 3 | Object linear velocity (local frame) |
| local_tar_ang_vel | 3 | Object angular velocity (local frame) |
| diff_local_obj_pos | 3 | Object position difference from reference |
| diff_local_obj_rot_obs | 6 | Object rotation difference (tan_norm) |
| diff_local_obj_vel | 3 | Object velocity difference from reference |
| diff_local_obj_ang_vel | 3 | Object angular velocity difference from reference |
| **Subtotal** | **21** | |

### 3. Interaction Geometry (219 dims)
From `_compute_ig_obs()` line 713:

| Component | Dims | Description |
|-----------|------|-------------|
| ig_all | 156 | 52 bodies × 3, SDF gradients to object points |
| ref_ig - ig | 63 | 21 key bodies × 3, difference from reference IG |
| **Subtotal** | **219** | |

---

## Configuration Details

### Key Bodies (21 total):
L_Hip, L_Knee, L_Ankle, L_Toe, R_Hip, R_Knee, R_Ankle, R_Toe, Torso, Spine, Chest, Neck, Head, L_Thorax, L_Shoulder, L_Elbow, L_Wrist, R_Thorax, R_Shoulder, R_Elbow, R_Wrist

### Contact Bodies (31 total):
All key bodies PLUS hand fingers:
L_Index3, L_Middle3, L_Pinky3, L_Ring3, L_Thumb3, R_Index3, R_Middle3, R_Pinky3, R_Ring3, R_Thumb3

### Body Counts:
- **Total bodies**: 52 (SMPLX model)
- **No-hand bodies**: 22 (excluding 30 finger joints)
- **Key bodies**: 21 (main body parts for tracking)
- **Contact bodies**: 31 (bodies that can make contact)

---

## Notes

1. **Tan-norm representation**: 6D continuous rotation representation (tangent-normalized)
   - More stable than quaternions for neural networks
   - Used for all rotation observations

2. **Local frame**: All positions/velocities are in the humanoid's local coordinate frame
   - Heading rotation removes z-axis rotation
   - Makes observations invariant to global orientation

3. **Difference observations**: Many components show difference from reference motion
   - Helps policy learn to track reference trajectory
   - Key for imitation learning

4. **SDF gradients (IG)**: Signed Distance Function gradients
   - Encodes geometric relationship between body and object
   - Used for interaction-aware control

---

## Verification

```python
# Single timestep
humanoid = 1359
object = 21
ig = 219
single_timestep = humanoid + object + ig  # 1599

# Two timesteps
total_obs = single_timestep * 2  # 3198 ✓
```

---

Generated: 2026-04-28
Source: `isaacgym/src/intermimic/env/tasks/intermimic.py`
