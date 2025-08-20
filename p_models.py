###############################################################################################################
# The TemplateGen and ZoneDisc models, as seen in the paper!
###############################################################################################################

import torch, torch.nn as nn, torch.nn.functional as F
from torch.nn.utils import weight_norm, spectral_norm

# Conv Block, with either spectral or standard conv
def C(cin, cout, ks=4, st=2, pad=1, *, bn=True, sn=False):
    conv = nn.Conv2d(cin, cout, ks, st, pad)
    if sn: conv = spectral_norm(conv)
    return nn.Sequential(
        conv,
        *( [nn.BatchNorm2d(cout)] if bn else [] ),
        nn.LeakyReLU(0.2, inplace=True)
    )

# Generator model
class TemplateGen(nn.Module):
    max_tries = 25
    thresh = 0.00          #  0% tolerance for overlap

    def __init__(self, bank, K = 6, latent_dim = 128, hidden_dim = 512):
        super().__init__()

        # the tremplate_bank and metadata from the dataset
        self.bank_masks = torch.stack([d["mask"] for d in bank])
        self.bank_metadata = [d["members_df"]  for d in bank]
        self.bank_cluster_ids = [d["cluster_id"] for d in bank]


        # geometry parameters
        self.K = K
        self.OUT = 512
        # centroid allowed anywhere on norm canvas
        self.safe = 1.0                      

        # current map context encoder
        self.ctx_dim = 128
        self.ctx_encoder = nn.Sequential(
            nn.Conv2d(1,  64, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(64,128, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(128,256,4, 2, 1), nn.ReLU(True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(256, self.ctx_dim), nn.ReLU(True),
        )

        # pose MLP
        self.pose_in = weight_norm(nn.Linear(latent_dim + self.ctx_dim, hidden_dim))
        self.pose_out = weight_norm(nn.Linear(hidden_dim, 3))  # tx, ty, θ

    # apply pose to template
    def _warp(self, tmpl, tx, ty, th):
        c, s = torch.cos(th), torch.sin(th)
        theta = torch.stack([c, s, tx, -s, c, ty], -1).view(-1, 2, 3)
        grid  = F.affine_grid(theta, (tmpl.size(0), 1, self.OUT, self.OUT),
                              align_corners=False)
        
        # resample the template
        return F.grid_sample(tmpl, grid, mode="bilinear",
                             padding_mode="zeros", align_corners=False)

    # 7 pixel dilation
    @staticmethod
    def _dilate(mask: torch.Tensor) -> torch.Tensor:
        return F.max_pool2d(mask, 7, 1, 3)

    def forward(self, z, ids, need_meta=False):
        B, dev = z.size(0), z.device
        # blank canvas and occupancy mask
        canvas = torch.zeros(B, 1, self.OUT, self.OUT, device=dev)
        occ = torch.zeros_like(canvas)

        placements: list[dict] = []
        stamps = torch.zeros(B, dtype=torch.int32, device=dev)
        
        # place K templates
        for k in range(self.K):
            # encode context, context + latent
            ctx = self.ctx_encoder(occ)
            h = F.relu(self.pose_in(torch.cat([z, ctx], -1)))

            # pose parameters
            raw_tx, raw_ty, raw_th = self.pose_out(h).chunk(3, -1)

            # translation and rotation
            tx0 = raw_tx.tanh().squeeze(-1) * self.safe      
            ty0 = raw_ty.tanh().squeeze(-1) * self.safe
            th0 = torch.tanh(raw_th).squeeze(-1) * torch.pi

            # detached clones, safe to mutate
            tx, ty, th = tx0.detach().clone(), ty0.detach().clone(), th0.detach().clone()
            # whether placement was successful, and final canvas
            success = torch.zeros(B, dtype=torch.bool, device=dev)
            final   = torch.zeros_like(canvas)

            # retry until successful or max_tries
            for _ in range(self.max_tries):
                tmpl = self.bank_masks[ids[:, k]].to(dev, non_blocking=True)
                warped = self._warp(tmpl, tx, ty, th)

                filled = self._dilate((warped > 0.5).float())
                overlap = (filled * occ).flatten(2).sum(-1)
                area = filled.flatten(2).sum(-1) + 1e-6

                # check if the placement is valid (0 overlap)
                ok = ((overlap / area) <= self.thresh).squeeze(1)

                new_ok = ok & ~success
                if new_ok.any():
                    # stamp templates
                    final[new_ok]  = warped[new_ok]
                    success|= new_ok
                    stamps[new_ok] += 1
                if success.all():
                    break

                # resample randomly if failed
                mask = ~success
                tx[mask] = torch.empty_like(tx[mask]).uniform_(-1.0, 1.0)
                ty[mask] = torch.empty_like(ty[mask]).uniform_(-1.0, 1.0)
                th[mask] = torch.empty_like(th[mask]).uniform_(-torch.pi, torch.pi)

            # update occupancy guard and canvas
            canvas = torch.maximum(canvas, final)
            occ = torch.maximum(occ, self._dilate((final > 0.5).float()))

            # metadata for reconstruction
            if need_meta and success.any():
                for b in torch.where(success)[0]:
                    cid = ids[b, k].item()
                    base = {
                        "batch": int(b), "slot": k,
                        "cluster_id": int(self.bank_cluster_ids[cid]),
                        "tx_norm": float(tx[b]), "ty_norm": float(ty[b]),
                        "theta":  float(th[b]),
                    }
                    for _, row in self.bank_metadata[cid].iterrows():
                        placements.append({**base, **row.to_dict()})

        if need_meta:
            return canvas, stamps, placements
        return canvas, stamps

# Patch discriminator model
class ZoneDisc(nn.Module):
    def __init__(self, nf: int = 128):
        super().__init__()
        # using spectral norm
        sn = True 

        # downsample progressively into patches
        self.net = nn.Sequential(
            C(1, nf, sn=sn),            
            C(nf, nf*2, sn=sn),         
            C(nf*2, nf*4, sn=sn),       
            C(nf*4, nf*8, sn=sn),    
            spectral_norm(nn.Conv2d(nf*8, 1, 4, 1, 1)),
        )

    # return a patch map of realism scores
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

