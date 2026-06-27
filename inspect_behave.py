import torch, glob, os
import numpy as np

files = sorted(glob.glob('InterAct/BEHAVE_YOGAMAT/*.pt'))
print(f"found {len(files)} files\n")

for f in files:
    d = torch.load(f, map_location='cpu').float()
    B = d.shape[0]
    root = d[:, 0:3]
    root_q = d[:, 3:7]
    dof = d[:, 9:162]
    body = d[:, 162:318].view(B, 52, 3)
    obj_t = d[:, 318:321]
    obj_q = d[:, 321:325]
    obj_contact = d[:, 330:331]
    part = d[:, 331:383]              # 52 per-joint contact in {-1,0,1}
    body_q = d[:, 383:591].view(B, 52, 4)

    # ground = min z of body over all frames (Z is up after +pi/2 X)
    zmin_body = body[..., 2].min().item()
    zmax_body = body[..., 2].max().item()
    # feet are mujoco idx 4 (L_Toe/Ankle) ... use min per-joint z at frame0
    z0 = body[0, :, 2]
    # contact stats
    n_obj_contact = (obj_contact > 0.5).float().mean().item()
    # which joints are ever in contact (label==1)
    contact_joints = (part == 1).any(dim=0).nonzero().flatten().tolist()
    hand_left = list(range(17, 33)); hand_right = list(range(36, 52))
    hands = hand_left + hand_right
    hand_contact_frac = (part[:, hands] == 1).any(dim=1).float().mean().item()
    nonhand = [j for j in range(52) if j not in hands]
    nonhand_contact_frac = (part[:, nonhand] == 1).any(dim=1).float().mean().item()

    print(f"{os.path.basename(f):28s} B={B:4d}")
    print(f"   root z(min/mean/max)= {root[:,2].min():.3f}/{root[:,2].mean():.3f}/{root[:,2].max():.3f}")
    print(f"   body z range        = {zmin_body:.3f} .. {zmax_body:.3f}  (frame0 min joint z={z0.min():.3f})")
    print(f"   obj z(min/mean/max) = {obj_t[:,2].min():.3f}/{obj_t[:,2].mean():.3f}/{obj_t[:,2].max():.3f}")
    print(f"   obj-contact frac    = {n_obj_contact:.2f}")
    print(f"   hand contact frac   = {hand_contact_frac:.2f}   nonhand contact frac = {nonhand_contact_frac:.2f}")
    print(f"   contact joints (lbl==1) idx = {contact_joints}")
    print()
