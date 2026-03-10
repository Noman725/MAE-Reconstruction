# ============================================================
# MAE Gradio App — Run on Local PC
# pip install gradio torch torchvision pillow scikit-image
# ============================================================

import gradio as gr
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torchvision import transforms
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity  as ssim_fn

# ── paste your model classes here (same as Kaggle) ───────────

import math

def get_2d_sincos_pos_embed(embed_dim, grid_size):
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid   = np.meshgrid(grid_w, grid_h)
    grid   = np.stack(grid, axis=0).reshape(2, -1)
    quarter = embed_dim // 4
    omega   = np.arange(quarter, dtype=np.float32) / quarter
    omega   = 1.0 / (10000 ** omega)
    out_h   = np.einsum("n,d->nd", grid[0], omega)
    out_w   = np.einsum("n,d->nd", grid[1], omega)
    emb     = np.concatenate([np.sin(out_h), np.cos(out_h),
                               np.sin(out_w), np.cos(out_w)], axis=1)
    return emb

class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.qkv   = nn.Linear(dim, dim * 3, bias=True)
        self.proj  = nn.Linear(dim, dim)
    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2,-1)) * self.scale
        attn = attn.softmax(-1)
        x    = (attn @ v).transpose(1,2).reshape(B, N, C)
        return self.proj(x)

class FFN(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
    def forward(self, x): return self.net(x)

class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn   = FFN(dim)
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

class MAEEncoder(nn.Module):
    def __init__(self, img_size=224, patch_size=16,
                 embed_dim=768, depth=12, heads=12):
        super().__init__()
        self.patch_size  = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.grid_size   = img_size // patch_size
        self.patch_embed = nn.Linear(patch_size*patch_size*3, embed_dim)
        self.cls_token   = nn.Parameter(torch.zeros(1, 1, embed_dim))
        pos = get_2d_sincos_pos_embed(embed_dim, self.grid_size)
        self.register_buffer("pos_embed",
                             torch.from_numpy(pos).float().unsqueeze(0))
        self.blocks = nn.ModuleList([Block(embed_dim, heads) for _ in range(depth)])
        self.norm   = nn.LayerNorm(embed_dim)

    def patchify(self, imgs):
        p  = self.patch_size
        B  = imgs.shape[0]
        x  = imgs.reshape(B, 3, imgs.shape[2]//p, p, imgs.shape[3]//p, p)
        x  = x.permute(0,2,4,1,3,5).reshape(B, -1, p*p*3)
        return x

    def random_mask(self, x, mask_ratio):
        B, N, D = x.shape
        n_keep  = int(N * (1 - mask_ratio))
        noise   = torch.rand(B, N, device=x.device)
        ids_shuffle  = noise.argsort(dim=1)
        ids_restore  = ids_shuffle.argsort(dim=1)
        ids_keep = ids_shuffle[:, :n_keep]
        x_vis    = torch.gather(x, 1,
                   ids_keep.unsqueeze(-1).expand(-1,-1,D))
        mask = torch.ones(B, N, device=x.device)
        mask.scatter_(1, ids_keep, 0)
        return x_vis, mask, ids_restore

    def forward(self, imgs, mask_ratio=0.75):
        patches = self.patchify(imgs)
        x       = self.patch_embed(patches) + self.pos_embed
        x_vis, mask, ids_restore = self.random_mask(x, mask_ratio)
        for blk in self.blocks: x_vis = blk(x_vis)
        return self.norm(x_vis), mask, ids_restore

class MAEDecoder(nn.Module):
    def __init__(self, num_patches=196, patch_size=16,
                 enc_dim=768, dec_dim=384, depth=12, heads=6):
        super().__init__()
        self.patch_size  = patch_size
        self.num_patches = num_patches
        self.grid_size   = int(num_patches ** 0.5)
        self.proj        = nn.Linear(enc_dim, dec_dim, bias=True)
        self.mask_token  = nn.Parameter(torch.zeros(1, 1, dec_dim))
        pos = get_2d_sincos_pos_embed(dec_dim, self.grid_size)
        self.register_buffer("pos_embed",
                             torch.from_numpy(pos).float().unsqueeze(0))
        self.blocks = nn.ModuleList([Block(dec_dim, heads) for _ in range(depth)])
        self.norm   = nn.LayerNorm(dec_dim)
        self.head   = nn.Linear(dec_dim, patch_size * patch_size * 3)

    def forward(self, x_vis, ids_restore):
        B       = x_vis.shape[0]
        x_vis   = self.proj(x_vis)
        n_mask  = self.num_patches - x_vis.shape[1]
        mask_tok = self.mask_token.expand(B, n_mask, -1)
        x_full   = torch.cat([x_vis, mask_tok], dim=1)
        ids_exp  = ids_restore.unsqueeze(-1).expand(-1,-1, x_full.shape[-1])
        x_full   = torch.gather(x_full, 1, ids_exp)
        x_full   = x_full + self.pos_embed
        for blk in self.blocks: x_full = blk(x_full)
        x_full   = self.norm(x_full)
        return self.head(x_full)

class MAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = MAEEncoder(224, 16, 768, 12, 12)
        self.decoder = MAEDecoder(196, 16, 768, 384, 12, 6)
        self.patch_size = 16

    def forward(self, imgs, mask_ratio=0.75):
        x_vis, mask, ids_restore = self.encoder(imgs, mask_ratio)
        pred = self.decoder(x_vis, ids_restore)
        return pred, mask

    def patchify(self, imgs):
        return self.encoder.patchify(imgs)

    def unpatchify(self, patches):
        p = self.patch_size
        g = int(patches.shape[1] ** 0.5)
        B = patches.shape[0]
        x = patches.reshape(B, g, g, 3, p, p)
        x = x.permute(0,3,1,4,2,5).reshape(B, 3, g*p, g*p)
        return x

# ── load weights ─────────────────────────────────────────────
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WEIGHT_PATH = "mae_weights.pth"   # ← put mae_weights.pth in same folder as this script

model = MAE().to(DEVICE)
model.load_state_dict(torch.load(WEIGHT_PATH, map_location=DEVICE))
model.eval()
print(f"✅ Weights loaded from {WEIGHT_PATH}")
print(f"   Running on: {DEVICE}")

# ── transforms ───────────────────────────────────────────────
MEAN = torch.tensor([0.485, 0.456, 0.406])
STD  = torch.tensor([0.229, 0.224, 0.225])

infer_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

def denorm(t):
    t = t.cpu().float()
    t = t * STD[:,None,None] + MEAN[:,None,None]
    t = t.clamp(0,1).permute(1,2,0).numpy()
    return (t * 255).astype(np.uint8)

# ── inference function ────────────────────────────────────────
def reconstruct(pil_img, mask_ratio_pct):
    mask_ratio = float(mask_ratio_pct) / 100.0
    tensor     = infer_tf(pil_img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred, mask = model(tensor, mask_ratio)

    patches_orig  = model.patchify(tensor)

    # masked input
    masked_p = patches_orig.clone()
    masked_p[mask.bool()] = 0.5
    masked_img = model.unpatchify(masked_p)

    # reconstruction
    recon_p = patches_orig.clone()
    recon_p[mask.bool()] = pred[mask.bool()]
    recon_img = model.unpatchify(recon_p)

    orig_np   = denorm(tensor[0]).astype(np.float32)  / 255.0
    recon_np  = denorm(recon_img[0]).astype(np.float32) / 255.0

    # metrics on masked regions only
    mask_patches = mask.unsqueeze(-1).expand(-1,-1,16*16*3).float()
    mask_img     = model.unpatchify(mask_patches)
    mask_np      = mask_img[0].cpu().permute(1,2,0).numpy()

    p = psnr_fn(orig_np * mask_np, recon_np * mask_np, data_range=1.0)
    s = ssim_fn(orig_np * mask_np, recon_np * mask_np,
                channel_axis=2, data_range=1.0)

    metrics = f"PSNR: {p:.2f} dB     |     SSIM: {s:.4f}"

    return (Image.fromarray(denorm(masked_img[0])),
            Image.fromarray(denorm(recon_img[0])),
            metrics)

# ── Gradio UI ─────────────────────────────────────────────────
with gr.Blocks(title="MAE — Masked Autoencoder Demo", theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # 🎭 Masked Autoencoder (MAE) — Image Reconstruction
    Upload any image, choose a masking ratio, and see how the model reconstructs the hidden patches.
    """)

    with gr.Row():
        with gr.Column(scale=1):
            inp_img     = gr.Image(type="pil", label="📁 Upload Image")
            mask_slider = gr.Slider(50, 90, value=75, step=5,
                                    label="Masking Ratio (%)")
            btn         = gr.Button("🚀 Reconstruct", variant="primary")

        with gr.Column(scale=2):
            with gr.Row():
                out_masked = gr.Image(label="Masked Input")
                out_recon  = gr.Image(label="Reconstruction")
            metrics_box = gr.Textbox(label="Metrics (on masked regions only)",
                                     interactive=False)

    gr.Markdown("### Examples")
    gr.Examples(
        examples=[],
        inputs=inp_img
    )

    btn.click(
        fn=reconstruct,
        inputs=[inp_img, mask_slider],
        outputs=[out_masked, out_recon, metrics_box]
    )

if __name__ == "__main__":
    demo.launch()

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)