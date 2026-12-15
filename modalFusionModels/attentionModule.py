import torch
import torch.nn.functional as F
from torch import nn
from torch import Tensor
from einops import rearrange, repeat

from Semantic_AGCN_Bridge import Semantic_AGCN_Bridge
from diffattention import MultiHeadDifferentialAttention
from subjectAlignedModels.SANN import SANN


class InputEmbedding(nn.Module):
    def __init__(self, nodes_channels=62, input_dim=5, emb_size=128):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, emb_size)
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, emb_size))
        self.positions = nn.Parameter(torch.randn(nodes_channels + 1, emb_size))

    def forward(self, x: Tensor) -> Tensor:
        b, _, _ = x.shape
        x = self.projection(x)
        cls_token = repeat(self.cls_token, '() n e -> b n e', b=b)
        x = torch.cat([cls_token, x], dim=1)
        x += self.positions
        return x


class InputEmbedding_eye(nn.Module):
    def __init__(self, input_dim: int = 31, emb_size: int = 128):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, emb_size)
        )

    def forward(self, x: Tensor) -> Tensor:
        b, _, _ = x.shape
        x = self.projection(x)
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_in_size, emb_out_size, num_heads, dropout):
        super().__init__()
        self.emb_size = emb_in_size
        self.num_heads = num_heads
        self.qkv = nn.Linear(emb_in_size, emb_in_size * 3)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_in_size, emb_out_size)

    def forward(self, x: Tensor, mask: Tensor = None) -> Tensor:
        qkv = rearrange(self.qkv(x), "b n (h d qkv) -> (qkv) b h n d", h=self.num_heads, qkv=3)
        queries, keys, values = qkv[0], qkv[1], qkv[2]

        scaling = self.emb_size ** 0.5
        energy = torch.einsum('bhqd, bhkd -> bhqk', queries, keys) / scaling
        if mask is not None:
            fill_value = torch.finfo(torch.float32).min
            energy.mask_fill(~mask, fill_value)


        att = F.softmax(energy, dim=-1)
        att = self.att_drop(att)
        out = torch.einsum('bhal, bhlv -> bhav ', att, values)
        out = rearrange(out, "b h n d -> b n (h d)")
        out = self.projection(out)
        return out


class EEG_SAM(nn.Module):
    # Changed from nn.Sequential to nn.Module to support custom forward pass
    def __init__(self, drop_p=0.1, **kwargs):
        super(EEG_SAM, self).__init__()

        # We assume MultiHeadDifferentialAttention is already defined elsewhere in your code
        self.attention_1 = nn.Sequential(
            MultiHeadDifferentialAttention(d_model=128, num_heads=1, lambda_init=0.2, dropout=0.3),
            nn.Linear(128, 64),
        )
        self.normlayer_1 = nn.LayerNorm(64)

        self.attention_2 = nn.Sequential(
            MultiHeadDifferentialAttention(d_model=64, num_heads=1, lambda_init=0.2, dropout=0.3),
            nn.Linear(64, 128),
        )
        self.normlayer_2 = nn.LayerNorm(128)

        self.attention_3 = nn.Sequential(
            MultiHeadDifferentialAttention(d_model=128, num_heads=1, lambda_init=0.2, dropout=0.3),
            nn.Linear(128, 64),
        )
        self.normlayer_3 = nn.LayerNorm(64)

        self.activate = nn.ReLU()
        self.dropout = nn.Dropout(drop_p)

    def forward(self, input_tensor):
        # 1. Sequence Dimension Fix for Attention Mechanisms
        # If input is [Batch, 128], expand it to [Batch, 1, 128]
        if input_tensor.dim() == 2:
            input_tensor = input_tensor.unsqueeze(1)

        # 2. First block (Compress: 128 -> 64)
        output1 = self.normlayer_1(self.attention_1(input_tensor))
        output1_a = self.activate(output1)

        # 3. Second block (Expand: 64 -> 128)
        output2 = self.normlayer_2(self.attention_2(output1_a))
        output2_a = self.activate(output2)

        # 4. Third block (Compress: 128 -> 64)
        output3 = self.normlayer_3(self.attention_3(output2_a))

        # 5. Long-skip Residual Connection (64 + 64)
        output = self.activate(output1 + output3)
        output = self.dropout(output)

        # 6. Remove the dummy sequence dimension: [Batch, 1, 64] -> [Batch, 64]
        if output.dim() == 3 and output.size(1) == 1:
            output = output.squeeze(1)

        return output


class EFCL_EEG_Branch(nn.Module):


    def __init__(self,config=None):
        super(EFCL_EEG_Branch, self).__init__()

        if config is None:
            config = {}

        self.sann_deep = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU()
        )

        num_nodes = config.get('num_nodes', 32)

        # AGCN 保
        self.agcn_bridge = Semantic_AGCN_Bridge(
            in_dim=128,
            num_nodes=num_nodes,
            embed_dim=10,
            out_dim=128
        )

        self.sam = EEG_SAM(drop_p=0.1)

    def forward(self, eeg_128d, alpha=0):
        feat_32 = self.sann_deep(eeg_128d)  # [Batch, 32]
        graph_feat = self.agcn_bridge(feat_32)  # [Batch, 128]
        final_eeg_feat = self.sam(graph_feat)  # [Batch, 64]

        return final_eeg_feat
    @torch.no_grad()
    def extract_features(self, eeg_128d, alpha=0):
        feat_128 = self.sann_deep(eeg_128d)          # SANN output
        graph_feat = self.agcn_bridge(feat_128)      # AGCN output
        final_eeg_feat = self.sam(graph_feat)        # AGCN + SAM output

        return {
            "sann_feat": feat_128.detach(),
            "agcn_feat": graph_feat.detach(),
            "agcn_sam_feat": final_eeg_feat.detach()
        }
class EYE_SAM(nn.Module):
    def __init__(self, drop_p=0.1, **kwargs):
        super().__init__()

        self.attention_1 = nn.Sequential(
            MultiHeadDifferentialAttention(d_model=256, num_heads=1, lambda_init=0.2, dropout=0.3),
            nn.Linear(256, 64)
        )
        self.normlayer_1 = nn.LayerNorm(64)

        self.attention_2 = nn.Sequential(
            MultiHeadDifferentialAttention(d_model=64, num_heads=1, lambda_init=0.2, dropout=0.3),
            nn.Linear(64, 128)
        )
        self.normlayer_2 = nn.LayerNorm(128)

        self.attention_3 = nn.Sequential(
            MultiHeadDifferentialAttention(d_model=128, num_heads=1, lambda_init=0.2, dropout=0.3),
            nn.Linear(128, 64)
        )
        self.normlayer_3 = nn.LayerNorm(64)

        self.activate = nn.ReLU()
        self.dropout = nn.Dropout(drop_p)

    def forward(self, input_tensor):
        if input_tensor.dim() == 2:
            input_tensor = input_tensor.unsqueeze(1)

        output1 = self.normlayer_1(self.attention_1(input_tensor))
        output1_a = self.activate(output1)

        output2 = self.normlayer_2(self.attention_2(output1_a))
        output2_a = self.activate(output2)

        output3 = self.normlayer_3(self.attention_3(output2_a))

        output = self.activate(output1 + output3)

        if output.dim() == 3 and output.size(1) == 1:
            output = output.squeeze(1)

        return output




def weight_init(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight.data, gain=nn.init.calculate_gain('relu'))
        nn.init.constant_(m.bias, 0.1)





class BCI_MSC_Fusion(nn.Module):


    def __init__(self, feature_dim=64, embed_dim=16, topk_ratio=0.1):
        super().__init__()
        self.q_proj = nn.Linear(1, embed_dim)
        self.k_proj = nn.Linear(1, embed_dim)
        self.v_proj = nn.Linear(1, embed_dim)
        self.o_proj = nn.Linear(embed_dim, 1)

        self.topk_num = max(1, int(feature_dim * topk_ratio))
        self.scale = embed_dim ** -0.5

        self.norm = nn.LayerNorm(feature_dim)
        self.dropout = nn.Dropout(0.1)
        self.activate = nn.GELU()

    def forward(self, eeg, eye):

        q_in = eeg.unsqueeze(-1)
        k_in = eye.unsqueeze(-1)

        q = self.q_proj(q_in)  # [B, 64, embed_dim]
        k = self.k_proj(k_in)  # [B, 64, embed_dim]
        v = self.activate(self.v_proj(k_in))  # [B, 64, embed_dim]

        attn = torch.bmm(q, k.transpose(1, 2)) * self.scale




        mask = torch.zeros_like(attn)
        index = torch.topk(attn, k=self.topk_num, dim=-1)[1]
        mask.scatter_(-1, index, 1.0)

        attn = torch.where(mask > 0, attn, torch.full_like(attn, float('-inf')))
        attn = F.softmax(attn, dim=-1)

        out = torch.bmm(attn, v)
        out = self.o_proj(out).squeeze(-1)
        fused = self.activate(self.norm(eeg + out))
        return self.dropout(fused)

