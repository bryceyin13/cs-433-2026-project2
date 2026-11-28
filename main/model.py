"""Deterministic Shape2VecSet surface field used in exp."""

import torch
from torch import nn
from torch_cluster import fps


class FourierEmbedder(nn.Module):
    out_dim = 3 * (1 + 2 * 8)

    def __init__(self):
        super().__init__()
        frequencies = 2.0 ** torch.arange(8, dtype=torch.float32)
        self.register_buffer("frequencies", frequencies, persistent=False)

    def forward(self, xyz):
        angles = (xyz[..., None].contiguous() * self.frequencies).flatten(-2)
        return torch.cat((xyz, angles.sin(), angles.cos()), dim=-1)


class FeedForward(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.c_fc = nn.Linear(width, width * 4)
        self.c_proj = nn.Linear(width * 4, width)
        self.gelu = nn.GELU()

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class CrossAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ln_1 = nn.LayerNorm(width)
        self.ln_2 = nn.LayerNorm(width)
        self.mlp = FeedForward(width)
        self.ln_3 = nn.LayerNorm(width)

    def forward(self, queries, context):
        context = self.ln_2(context)
        queries = queries + self.attn(
            self.ln_1(queries), context, context, need_weights=False
        )[0]
        return queries + self.mlp(self.ln_3(queries))


class SurfaceField(nn.Module):
    def __init__(self):
        super().__init__()
        width, heads = 768, 12
        self.embedder = FourierEmbedder()
        self.input_proj = nn.Linear(self.embedder.out_dim + 3, width)
        self.cross_attn = CrossAttention(width, heads)

        encoder = nn.TransformerEncoderLayer(
            width, heads, dropout=0.1, batch_first=True, norm_first=True
        )
        self.self_attn = nn.TransformerEncoder(encoder, 8, norm=nn.LayerNorm(width))

        # Keep the original weight names for the deterministic bottleneck.
        self.pre_kl = nn.Linear(width, 32)
        self.post_kl = nn.Linear(32, width)
        decoder = nn.TransformerEncoderLayer(
            width, heads, dropout=0.1, batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerEncoder(decoder, 16, norm=nn.LayerNorm(width))

        self.query_proj = nn.Linear(self.embedder.out_dim, width)
        self.querier1 = CrossAttention(width, heads)
        self.output_proj1 = nn.Linear(width, 2)

    def encode(self, cloud, tokens):
        """Encode a batch of contour positions and planar normals."""
        batch_size, point_count, channels = cloud.shape
        features = self.input_proj(
            torch.cat((cloud[..., 3:], self.embedder(cloud[..., :3])), dim=-1)
        )
        batch = torch.arange(batch_size, device=cloud.device).repeat_interleave(point_count)
        indices = fps(
            cloud.reshape(-1, channels), batch, ratio=tokens / point_count, random_start=True
        )
        queries = features.flatten(0, 1)[indices].reshape(batch_size, tokens, -1)
        latent = self.self_attn(self.cross_attn(queries, features))
        return self.decoder(self.post_kl(self.pre_kl(latent)))

    def query(self, points, latent):
        """Return the trained SDF channel in normalized, truncated units."""
        features = self.query_proj(self.embedder(points))
        return self.output_proj1(self.querier1(features, latent))[..., 0]

    def forward(self, cloud, points, tokens):
        return self.query(points, self.encode(cloud, tokens))

    def load_checkpoint(self, checkpoint):
        state = {key.removeprefix("core."): value for key, value in checkpoint["model_state"].items()}
        self.load_state_dict({key: state[key] for key in self.state_dict()})
