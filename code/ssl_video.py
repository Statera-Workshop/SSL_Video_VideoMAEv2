"""ssl_video.py - video self-supervised learning on KITTI-MOTS clips, first-pass convergence check (S).

    python p3/ssl_video.py --model videomae     # videomae videomae_v2 motionmae bevt memdpc
Data: data/kmots_vid.npz (p3/prep_p3vid.py): KITTI-MOTS sequences 0000-0020 at 64 x 192 RGB with OXTS forward speed
and yaw rate. Pre-training on 8-frame clips of sequences 0000-0015 (labels unused).
Evaluation (clip probe): frozen clip features -> ridge regression of the clip's mean forward speed and yaw rate
(standardised), train on clips of sequences 0000-0015, test on 0016-0020 (stride 4); metric = test MSE in
target-std units. Reference: the same probe on the same architecture with random weights.
Pass: pre-training loss decreased and probe MSE below the reference.
Backbone (registry 14.7: small): video ViT-Tiny style (dim 192, depth 6, tubelet 2 x 16 x 16 -> 4 x 4 x 12 = 192
tokens); MemDPC: 2D CNN per frame + ConvGRU (as in the paper's 2D-3D ResNet design, reduced).
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import DATA, finish, loss_decreased, make_run, seed  # noqa: E402
from sslkit import ridge_probe  # noqa: E402

NOTES = {
    "videomae": "VideoMAE (Tong et al. 2022): tube masking 90 %, encoder on visible tokens, decoder (dim 128, "
                "2 blocks) reconstructs normalised tubelet pixels",
    "videomae_v2": "VideoMAE V2 (Wang et al. 2023): VideoMAE + dual masking - the decoder reconstructs only a "
                   "random 50 % of the masked tokens (paper: running-cell masking)",
    "motionmae": "MotionMAE (Yang et al. 2022): VideoMAE encoder; two decoder heads reconstruct the normalised "
                 "tubelet pixels and the frame difference inside each tubelet (motion target)",
    "bevt": "BEVT (Wang et al. 2022): shared transformer, image stream (masked image modelling on the first frame, "
            "blockwise 40 %) + video stream (tube masking 50 % with mask tokens); both predict visual tokens. "
            "Workshop: tokens = k-means codebook (256) of 16 x 16 patches (paper: DALL-E VQ-VAE tokenizer)",
    "memdpc": "MemDPC (Han et al. 2020): per-frame CNN, 4 blocks of 2 frames, ConvGRU over blocks 1-3, future "
              "block prediction as a softmax-addressed memory (64 slots), dense InfoNCE (tau 0.1) against the "
              "actual block 4 features",
}
T, H, W = 8, 64, 192


class VideoViT(nn.Module):
    def __init__(self, dim=192, depth=6, heads=3):
        super().__init__()
        self.embed = nn.Conv3d(3, dim, (2, 16, 16), (2, 16, 16))
        self.embed2d = nn.Conv2d(3, dim, 16, 16)                                    # BEVT image stream
        self.n, self.ns = (T // 2) * (H // 16) * (W // 16), (H // 16) * (W // 16)
        self.pos = nn.Parameter(torch.randn(1, self.n, dim) * 0.02)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(dim, heads, 4 * dim, 0.0, "gelu", batch_first=True,
                                                                norm_first=True) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def run(self, t):
        for b in self.blocks:
            t = b(t)
        return self.norm(t)

    def forward(self, x, mask=None, keep=None):
        t = self.embed(x).flatten(2).transpose(1, 2)
        if mask is not None:
            t = torch.where(mask[..., None], self.mask_token.expand_as(t), t)
        t = t + self.pos
        if keep is not None:
            t = torch.gather(t, 1, keep[..., None].expand(-1, -1, t.shape[2]))
        return self.run(t)

    def image(self, x, mask):
        t = self.embed2d(x).flatten(2).transpose(1, 2)
        t = torch.where(mask[..., None], self.mask_token.expand_as(t), t)
        return self.run(t + self.pos[:, : self.ns])

    @torch.no_grad()
    def features(self, x):
        return self(x).mean(1)


class Decoder(nn.Module):
    def __init__(self, n, out, dim=192, dec=128):
        super().__init__()
        self.inp = nn.Linear(dim, dec)
        self.mask = nn.Parameter(torch.zeros(1, 1, dec))
        self.pos = nn.Parameter(torch.randn(1, n, dec) * 0.02)
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(dec, 4, 4 * dec, 0.0, "gelu", batch_first=True,
                                                                norm_first=True) for _ in range(2)])
        self.out = nn.ModuleList([nn.Linear(dec, o) for o in out])

    def forward(self, vis_tok, keep, query):
        """vis_tok [N, K, D] at positions keep; query [N, Q] masked positions to reconstruct."""
        g = lambda t, i: torch.gather(t, 1, i[..., None].expand(-1, -1, t.shape[2]))   # noqa: E731
        pos = self.pos.expand(len(keep), -1, -1)
        h = torch.cat([self.inp(vis_tok) + g(pos, keep), self.mask + g(pos, query)], 1)
        for b in self.blocks:
            h = b(h)
        h = h[:, keep.shape[1]:]
        return [o(h) for o in self.out]


def tubelets(x):
    """[N, 3, 8, 64, 192] -> [N, 192, 2*16*16*3]"""
    n = len(x)
    x = x.reshape(n, 3, T // 2, 2, H // 16, 16, W // 16, 16).permute(0, 2, 4, 6, 3, 5, 7, 1)
    return x.reshape(n, (T // 2) * (H // 16) * (W // 16), -1)


def npix(t):
    return (t - t.mean(-1, keepdim=True)) / (t.var(-1, keepdim=True) + 1e-6).sqrt()


class ConvGRU(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.zr = nn.Conv2d(2 * c, 2 * c, 3, 1, 1)
        self.h = nn.Conv2d(2 * c, c, 3, 1, 1)

    def forward(self, x, h):
        z, r = torch.sigmoid(self.zr(torch.cat([x, h], 1))).chunk(2, 1)
        return (1 - z) * h + z * torch.tanh(self.h(torch.cat([x, r * h], 1)))


class MemDPC(nn.Module):
    def __init__(self, c=128, m=64):
        super().__init__()
        cb = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.BatchNorm2d(o), nn.ReLU())  # noqa: E731
        self.f = nn.Sequential(cb(3, 32), cb(32, 64), cb(64, 128), cb(128, c))              # 4 x 12
        self.gru = ConvGRU(c)
        self.addr = nn.Conv2d(c, m, 1)
        self.mem = nn.Parameter(torch.randn(m, c) * 0.1)

    def blocks(self, x):
        n = len(x)
        f = self.f(x.transpose(1, 2).reshape(n * T, 3, H, W))
        f = f.view(n, T // 2, 2, *f.shape[1:]).mean(2)                                    # N 4 C 4 12
        return f

    def forward(self, x):
        b = self.blocks(x)
        h = torch.zeros_like(b[:, 0])
        for k in range(3):
            h = self.gru(b[:, k], h)
        p = F.softmax(self.addr(h), 1)                                                      # N M 4 12
        pred = torch.einsum("nmhw,mc->nchw", p, self.mem)
        return pred, b[:, 3], h

    @torch.no_grad()
    def features(self, x):
        b = self.blocks(x)
        h = torch.zeros_like(b[:, 0])
        for k in range(4):
            h = self.gru(b[:, k], h)
        return torch.cat([b.mean((1, 3, 4)), h.mean((2, 3))], 1)


def clip_set(z, seqs, stride):
    X, Y = [], []
    for s in seqs:
        k = f"f_{s:04d}"
        if k not in z:
            continue
        f, mo = z[k], z[f"m_{s:04d}"]
        for i in range(0, len(f) - T + 1, stride):
            X.append(f[i:i + T])
            Y.append(mo[i:i + T].mean(0))
    return np.stack(X), np.stack(Y)


def to_clip(u8):
    """[N, T, H, W, 3] uint8 -> [N, 3, T, H, W] in [-1, 1]"""
    return u8.permute(0, 4, 1, 2, 3).float().div(127.5).sub(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max-min", type=float, default=120)
    a = ap.parse_args()
    s = seed()
    rng = np.random.default_rng(s)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = make_run(f"ssl_{a.model}", "SSL_A", "S-train", a.max_min)
    m = a.model
    try:
        z = dict(np.load(DATA / "kmots_vid.npz"))
    except FileNotFoundError as e:
        return finish(run, "blocked", f"data: {e}", notes=NOTES[m])
    tr_seq, te_seq = range(0, 16), range(16, 21)
    pool = [(k, i) for k in (f"f_{s_:04d}" for s_ in tr_seq) if k in z for i in range(len(z[k]) - T + 1)]
    frames = {k: torch.from_numpy(z[k]).to(dev) for k in z if k.startswith("f_")}

    def batch(bs):
        pick = [pool[i] for i in rng.choice(len(pool), bs, replace=False)]
        x = torch.stack([frames[k][i:i + T] for k, i in pick])
        x = to_clip(x)
        if rng.random() < 0.5:
            x = x.flip(-1)
        return x

    net = (MemDPC() if m == "memdpc" else VideoViT()).to(dev)
    ref_net = copy.deepcopy(net).eval()
    extra = nn.ModuleList()
    n_tok, ns = (T // 2) * (H // 16) * (W // 16), (H // 16) * (W // 16)
    if m in ("videomae", "videomae_v2"):
        extra.append(Decoder(n_tok, [1536]))
    elif m == "motionmae":
        extra.append(Decoder(n_tok, [1536, 768]))
    elif m == "bevt":
        extra.append(nn.Linear(192, 256))
        with torch.no_grad():                                                         # k-means visual tokens
            g = torch.Generator(device="cpu").manual_seed(777)
            pts = []
            for _ in range(20):
                x0 = batch(32)[:, :, 0]
                pts.append(F.avg_pool2d(x0, 4).unfold(2, 4, 4).unfold(3, 4, 4).permute(0, 2, 3, 1, 4, 5)
                           .reshape(-1, 48))
            pts = torch.cat(pts)
            cb = pts[torch.randperm(len(pts), generator=g)[:256].to(dev)].clone()
            for _ in range(20):
                asg = torch.cdist(pts, cb).argmin(1)
                for j in range(256):
                    if (asg == j).any():
                        cb[j] = pts[asg == j].mean(0)

        def codes(img):
            p = F.avg_pool2d(img, 4).unfold(2, 4, 4).unfold(3, 4, 4).permute(0, 2, 3, 1, 4, 5).reshape(len(img), ns, 48)
            return torch.cdist(p, cb[None].expand(len(img), -1, -1)).argmin(2)
    extra = extra.to(dev)
    params = list(net.parameters()) + list(extra.parameters())
    opt = torch.optim.AdamW(params, 1.5e-4 if m != "memdpc" else 1e-3, weight_decay=0.05 if m != "memdpc" else 1e-5)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 200))

    step = 0
    for step in range(a.steps):
        x = batch(a.bs)
        n = len(x)
        if m in ("videomae", "videomae_v2", "motionmae"):
            sp = torch.rand(n, ns, device=dev).argsort(1)[:, : max(1, round(ns * 0.1))]       # visible spatial
            vis = torch.zeros(n, ns, dtype=torch.bool, device=dev).scatter_(1, sp, True).repeat(1, T // 2)
            keep = vis.float().argsort(1, descending=True)[:, : int(vis[0].sum())]
            masked = (~vis).float().argsort(1, descending=True)[:, : int((~vis)[0].sum())]
            if m == "videomae_v2":
                masked = masked[:, torch.randperm(masked.shape[1], device=dev)[: masked.shape[1] // 2]]
            enc = net(x, keep=keep)
            outs = extra[0](enc, keep, masked)
            g = lambda t, i: torch.gather(t, 1, i[..., None].expand(-1, -1, t.shape[2]))   # noqa: E731
            loss = F.mse_loss(outs[0], g(npix(tubelets(x)), masked))
            if m == "motionmae":
                d = (x[:, :, 1::2] - x[:, :, ::2])                                             # N 3 4 H W
                dt = d.reshape(n, 3, T // 2, H // 16, 16, W // 16, 16).permute(0, 2, 3, 5, 4, 6, 1).reshape(n, n_tok, -1)
                loss = loss + F.mse_loss(outs[1], g(npix(dt), masked))
        elif m == "bevt":
            img = x[:, :, int(rng.integers(T))]
            im_mask = torch.zeros(n, H // 16, W // 16, dtype=torch.bool, device=dev)
            for i in range(n):                                                               # blockwise ~40 %
                while im_mask[i].float().mean() < 0.4:
                    hh, ww = int(rng.integers(1, 4)), int(rng.integers(1, 7))
                    t0, l0 = int(rng.integers(0, H // 16 - hh + 1)), int(rng.integers(0, W // 16 - ww + 1))
                    im_mask[i, t0:t0 + hh, l0:l0 + ww] = True
            im_mask = im_mask.flatten(1)
            oi = net.image(img, im_mask)
            l_img = F.cross_entropy(extra[0](oi[im_mask]), codes(img)[im_mask])
            sp = torch.rand(n, ns, device=dev) < 0.5
            vm = sp.repeat(1, T // 2)
            ov = net(x, mask=vm)
            vc = torch.stack([codes(x[:, :, 2 * k]) for k in range(T // 2)], 1).flatten(1)       # N 192
            l_vid = F.cross_entropy(extra[0](ov[vm]), vc[vm])
            loss = l_img + l_vid
        else:                                                                                  # memdpc
            pred, tgt, _ = net(x)
            pq = F.normalize(pred.permute(0, 2, 3, 1).reshape(-1, pred.shape[1]), dim=1)
            tk = F.normalize(tgt.permute(0, 2, 3, 1).reshape(-1, tgt.shape[1]), dim=1)
            loss = F.cross_entropy(pq @ tk.T / 0.1, torch.arange(len(pq), device=dev))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 3.0)
        opt.step()
        sched.step()
        if step % 25 == 0:
            run.log(step, loss=loss.item())
        if run.out_of_time():
            run.log(step, stopped="time cap")
            break

    net.eval()
    Xa, Ya = clip_set(z, tr_seq, 4)
    Xb, Yb = clip_set(z, te_seq, 4)

    def feats(model, X):
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 64):
                out.append(model.features(to_clip(torch.from_numpy(X[i:i + 64]).to(dev))).float().cpu())
        return torch.cat(out).numpy()
    mse = ridge_probe(feats(net, Xa), Ya, feats(net, Xb), Yb)
    ref = ridge_probe(feats(ref_net, Xa), Ya, feats(ref_net, Xb), Yb)
    conv = loss_decreased(run)
    ok = conv and mse < ref
    reason = "converged, probe below random-init error" if ok else ("no loss decrease" if not conv else
                                                                    "probe not below random-init error")
    finish(run, "pass" if ok else "fail", reason, "clip-probe test MSE (speed, yaw rate; std units)", mse, ref,
           NOTES[m] + f"; pre-training {step + 1} steps x {a.bs} clips; probe {len(Xa)} train / {len(Xb)} test clips")


if __name__ == "__main__":
    main()
