###############################################################################################################
# TRAIN TEMPLATE GENERATOR AND ZONE DISCRIMINATOR
###############################################################################################################

import torch
import random, numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from p_dataset import ZoneDataset, build_template_bank
from p_models import TemplateGen, ZoneDisc

# Hyperparameters
epochs= 5
batch_size = 6
slots = 10
latent_dim = 128
hidden_dim = 512
keep_fraction = 1
g_lr, d_lr = 5e-4, 5e-4

# catchup mechanic - if one is falling behind, allow the other to catch up
acc_high, acc_low  = 0.85, 0.60
max_extra_g, max_extra_d = 1, 2

# Reward for stamp placement
stamp_reward = 0.1
checkpoint = "checkpoint.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"


def calc_gradient_penalty(D, real, fake, device):
    # WGAN-GP: https://arxiv.org/abs/1704.00028
    # WGAN - Wasserstein distance instead of binary classification
    # GP - 1-Lipschitz through gradient penalty, rather than weight clipping
    alpha = torch.rand(real.size(0), 1, 1, 1, device=device)
    inter = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    d_inter = D(inter)
    grad = torch.autograd.grad(d_inter, inter,
                               torch.ones_like(d_inter),
                               create_graph=True)[0].view(real.size(0), -1)
    return ((grad.norm(2, dim=1) - 1) ** 2).mean()

def d_accuracy_mid(dr, df):
    # calculates treshold (mid between real, fake), then computes accuracy
    t = 0.5 * (dr.mean() + df.mean())
    return 0.5 * ((dr > t).float().mean() + (df <= t).float().mean())

def sample_ids(B, K, N, device):
    # pick K random sample ids
    return torch.stack([torch.randperm(N, device=device)[:K] for _ in range(B)])

def grad_norm(model):
    # track gradient norm for model for printing
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += p.grad.data.norm(2).item() ** 2
    return total ** 0.5


def train():
    # set seeds
    seed = 42
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    # load datasets, template bank, models
    loader = DataLoader(ZoneDataset(), batch_size=batch_size,
                        shuffle=True, num_workers=2, pin_memory=True)

    bank = build_template_bank(keep_fraction, device=device)
    G = TemplateGen(bank, K=slots,
                    latent_dim=latent_dim, hidden_dim=hidden_dim).to(device)
    D = ZoneDisc().to(device)

    optG = torch.optim.Adam(G.parameters(), g_lr, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), d_lr, betas=(0.5, 0.999))

    for ep in range(1, epochs + 1):
        extra_g_tot = extra_d_tot = 0
        pbar = tqdm(loader, desc=f"Epoch {ep:02}/{epochs}")

        for Z_real in pbar:
            Z_real = Z_real.to(device)
            B = Z_real.size(0)

            z   = torch.randn(B, latent_dim, device=device)
            ids = sample_ids(B, slots, len(bank), device)
            Z_fake, stamps = G(z, ids)

            # WGAN-GP update
            D_real = D(Z_real)
            D_fake = D(Z_fake.detach())
            gp     = calc_gradient_penalty(D, Z_real, Z_fake.detach(), device)
            lossD  = -D_real.mean() + D_fake.mean() + 10 * gp
            optD.zero_grad(); lossD.backward(); optD.step()

            # dianostics to measure training health
            with torch.no_grad():
                D_real_mean = D_real.mean().item()
                D_fake_mean = D_fake.mean().item()
                wgap  = D_real_mean - D_fake_mean
                accDf = d_accuracy_mid(D_real, D_fake).item()
                avgSt = stamps.float().mean().item()
                D_grad = grad_norm(D)


            # adaptive balancing
            extra_g = extra_d = 0
            accD = accDf

            while True:
                # Strong D, train G
                if accD > acc_high and extra_g < max_extra_g:
                    z = torch.randn(B, latent_dim, device=device)
                    ids = sample_ids(B, slots, len(bank), device)
                    Z_fake, stamps = G(z, ids)
                    lossG = -D(Z_fake).mean() - (stamps.float().mean()/slots)*stamp_reward
                    optG.zero_grad(); lossG.backward(); optG.step()
                    extra_g += 1

                # Weak D, train D
                elif accD < acc_low and extra_d < max_extra_d:
                    z = torch.randn(B, latent_dim, device=device)
                    ids  = sample_ids(B, slots, len(bank), device)
                    with torch.no_grad():
                        Z_fake_tmp = G(z, ids)[0].detach()
                    D_real_ex = D(Z_real.detach())
                    D_fake_ex = D(Z_fake_tmp)
                    gp_ex = calc_gradient_penalty(D, Z_real.detach(), Z_fake_tmp, device)
                    lossD_ex = -D_real_ex.mean() + D_fake_ex.mean() + 10 * gp_ex
                    optD.zero_grad(); lossD_ex.backward(); optD.step()
                    extra_d += 1
                else:
                    break
                
                # check D after extra step
                with torch.no_grad():
                    z_chk = torch.randn(B, latent_dim, device=device)
                    ids_chk = sample_ids(B, slots, len(bank), device)
                    real_chk = D(Z_real)
                    fake_chk = D(G(z_chk, ids_chk)[0].detach())
                    accD = d_accuracy_mid(real_chk, fake_chk).item()

            # if no extra g, do the standard
            if extra_g == 0:
                z = torch.randn(B, latent_dim, device=device)
                ids = sample_ids(B, slots, len(bank), device)

                Z_fake, stamps = G(z, ids)
                lossG = -D(Z_fake).mean() - (stamps.float().mean()/slots)*stamp_reward
                optG.zero_grad(); lossG.backward(); optG.step()

            # training metrics for tqdm
            extra_g_tot += extra_g
            extra_d_tot += extra_d
            pbar.set_postfix(
                D=f"{lossD.item():.2f}",
                G=f"{lossG.item():.2f}",
                accD=f"{accDf:.2f}",
                wgap=f"{wgap:.2f}",
                stamps=f"{avgSt:.2f}",
                cG=extra_g, cD=extra_d,
                D_real=f"{D_real_mean:.2f}",
                D_fake=f"{D_fake_mean:.2f}",
                gradD=f"{D_grad:.2f}",
            )

        # extra steps for D, G, to see which is stronger over the course of training
        print(f"Epoch {ep:02}  extra G={extra_g_tot}  extra D={extra_d_tot}")

    # save generator weights + config + template bank for reproducible inference
    torch.save({
        "weights": G.state_dict(),
        "bank": bank,
        "K": slots,
        "latent_dim": latent_dim,
        "hidden_dim": hidden_dim,
    }, checkpoint)
    print("Saved checkpoint", checkpoint)

if __name__ == "__main__":
    train()
