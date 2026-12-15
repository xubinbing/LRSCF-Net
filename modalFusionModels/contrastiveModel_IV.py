import torch
from torch import nn
import torch.nn.functional as F
from modalFusionModels.attentionModule import EEG_SAM, EYE_SAM, weight_init, BCI_MSC_Fusion, EFCL_EEG_Branch
from einops import rearrange

#
# class MetaClassifier(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.weights = nn.Parameter(torch.tensor([1.0, 1.0, 1.0]))

    # def forward(self, logits_eeg, logits_eye, logits_fusion):
    #     w = F.softmax(self.weights, dim=0)
    #     return logits_eeg * w[0] + logits_eye * w[1] + logits_fusion * w[2]

class EFCL_seed_final(nn.Module):  # EEG Eye Contrastive Learning
    def __init__(self, config=None):
        super().__init__()
        embed_dim = config['embed_dim']
        eeg_width = config['eeg_dim']
        eye_width = config['eye_dim']
        self.EEG_encoder = EFCL_EEG_Branch()
        self.eye_encoder = EYE_SAM()


        topk = config['topk_ratio']
        self.fusionModule11 = BCI_MSC_Fusion(feature_dim=64, topk_ratio=topk)
        self.fusion_E2Y = BCI_MSC_Fusion(feature_dim=64, topk_ratio=topk)
        self.fusion_Y2E = BCI_MSC_Fusion(feature_dim=64, topk_ratio=topk)

        self.classlinear_eeg = nn.Linear(64, 4)
        self.classlinear_eye = nn.Linear(64, 4)

        self.temp = nn.Parameter(torch.ones([]) * 0.2)
        self.queue_size = config['queue_size']
        self.momentum = config['momentum']
        self.efm_head = nn.Linear(128, 2)
        self.fusion_dropout = nn.Dropout(p=0.5)
        self.classlinear1 = nn.Linear(128, 4)
        self.classsoftmax = nn.LogSoftmax(dim=1)
        self.activate = nn.ReLU()
        self.normlayer = nn.LayerNorm(64)


        self.EEG_encoder_m = EFCL_EEG_Branch()
        self.eye_pre_proj_m = nn.Linear(eye_width, 64)
        self.eye_encoder_m = EYE_SAM()

        self.model_pairs = [[self.EEG_encoder, self.EEG_encoder_m],
                            [self.eye_encoder, self.eye_encoder_m]]

        self.copy_params()


        self.register_buffer("eeg_queue", torch.randn(embed_dim, self.queue_size))
        self.register_buffer("eye_queue", torch.randn(embed_dim, self.queue_size))
        self.register_buffer("idx_queue", torch.full((1, self.queue_size), 0))
        self.register_buffer("label_queue", torch.full((1, self.queue_size), -1, dtype=torch.long))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

        self.eeg_queue = nn.functional.normalize(self.eeg_queue, dim=0)
        self.eye_queue = nn.functional.normalize(self.eye_queue, dim=0)

    def forward(self, eeg, eye, alpha, idx, labels):


        eeg_flat = eeg.view(eeg.size(0), -1)
        eeg_embeds = self.EEG_encoder(eeg_flat, alpha)


        eye_flat = eye.view(eye.size(0), -1)
        eye_embeds = self.eye_encoder(eye_flat)  # [Batch, 64]


        labels_c = labels.clone().detach().to(eeg.device).to(torch.long).view(-1, 1)
        labels_all = torch.cat([labels_c.t(), self.label_queue.clone().detach()], dim=1)
        pos_idx = torch.eq(labels_c, labels_all).float()
        valid_mask = (labels_all != -1).float()
        pos_idx = pos_idx * valid_mask
        sim_targets = pos_idx / (pos_idx.sum(1, keepdim=True) + 1e-8)

        with torch.no_grad():
            self._momentum_update()

            eeg_embeds_m = self.EEG_encoder_m(eeg_flat, alpha)

            eye_embeds_m = self.eye_encoder_m(eye_flat)

            eeg_feat_all = torch.cat([eeg_embeds_m.t(), self.eeg_queue.clone().detach()], dim=1)
            eye_feat_all = torch.cat([eye_embeds_m.t(), self.eye_queue.clone().detach()], dim=1)


        sim_e2f = eeg_embeds @ eye_feat_all / self.temp
        sim_f2e = eye_embeds @ eeg_feat_all / self.temp

        loss_e2f = -torch.sum(F.log_softmax(sim_e2f, dim=1) * sim_targets, dim=1).mean()
        loss_f2e = -torch.sum(F.log_softmax(sim_f2e, dim=1) * sim_targets, dim=1).mean()
        loss_efc = (loss_e2f + loss_f2e) / 2
        self._dequeue_and_enqueue(eeg_embeds_m, eye_embeds_m, idx, labels_c)


        out_pos_e2y = self.fusion_E2Y(eeg_embeds, eye_embeds)
        out_pos_y2e = self.fusion_Y2E(eye_embeds, eeg_embeds)
        output_pos = torch.cat([out_pos_e2y, out_pos_y2e], dim=1)

        with torch.no_grad():
            bs = eeg.size(0)
            weights_e2f = F.softmax(sim_e2f[:, :bs] + 1e-4, dim=1)
            weights_f2e = F.softmax(sim_f2e[:, :bs] + 1e-4, dim=1)

        eye_embeds_neg = torch.stack([eye_embeds[torch.multinomial(weights_e2f[b], 1).item()] for b in range(bs)],
                                     dim=0)
        eeg_embeds_neg = torch.stack([eeg_embeds[torch.multinomial(weights_f2e[b], 1).item()] for b in range(bs)],
                                     dim=0)

        eye_embeds_all = torch.cat([eye_embeds, eye_embeds_neg], dim=0)
        eeg_embeds_all = torch.cat([eeg_embeds_neg, eeg_embeds], dim=0)

        out_neg_e2y = self.fusion_E2Y(eeg_embeds_all, eye_embeds_all)
        out_neg_y2e = self.fusion_Y2E(eye_embeds_all, eeg_embeds_all)
        output_neg = torch.cat([out_neg_e2y, out_neg_y2e], dim=1)

        logits_eeg = self.classlinear_eeg(eeg_embeds)
        logits_eye = self.classlinear_eye(eye_embeds)

        output_pos_drop = self.fusion_dropout(output_pos)
        logits_fusion = self.classlinear1(output_pos_drop)

        labels = labels.to(eeg.device).to(torch.int64)

        loss_c_eeg = F.cross_entropy(logits_eeg, labels)
        loss_c_eye = F.cross_entropy(logits_eye, labels)
        loss_c_fusion = F.cross_entropy(logits_fusion, labels)

        total_loss_class = loss_c_eeg + loss_c_eye + loss_c_fusion

        vl_embeddings = torch.cat([output_pos, output_neg], dim=0)
        vl_output = self.efm_head(vl_embeddings)
        efm_labels = torch.cat([torch.ones(bs, dtype=torch.long), torch.zeros(2 * bs, dtype=torch.long)], dim=0).to(
            eeg.device)

        loss_efm = F.cross_entropy(vl_output, efm_labels)

        return loss_efc, loss_efm, total_loss_class, self.classsoftmax(logits_fusion)

    def model_testforward(self, eeg, eye, labels):
        eeg_flat = eeg.view(eeg.size(0), -1)
        eeg_embeds = self.EEG_encoder(eeg_flat)



        eye_flat = eye.view(eye.size(0), -1)
        eye_embeds = self.eye_encoder(eye_flat)



        out_pos_e2y = self.fusion_E2Y(eeg_embeds, eye_embeds)
        out_pos_y2e = self.fusion_Y2E(eye_embeds, eeg_embeds)
        output_pos = torch.cat([out_pos_e2y, out_pos_y2e], dim=1)


        logits_fusion = self.classlinear1(output_pos)

        labels = labels.to(eeg.device).to(torch.int64)
        loss_c_fusion = F.cross_entropy(logits_fusion, labels)

        return loss_c_fusion, logits_fusion

    @torch.no_grad()
    def tsne_forward(self, eeg, eye):

        eeg_flat = eeg.view(eeg.size(0), -1)
        eye_flat = eye.view(eye.size(0), -1)

        raw_eeg = eeg_flat
        raw_eye = eye_flat

        eeg_embeds = self.EEG_encoder(
            eeg_flat,
            alpha=0
        )

        eye_embeds = self.eye_encoder(
            eye_flat
        )

        fusion_e2y = self.fusion_E2Y(
            eeg_embeds,
            eye_embeds
        )

        fusion_y2e = self.fusion_Y2E(
            eye_embeds,
            eeg_embeds
        )

        final_feature = torch.cat(
            [
                fusion_e2y,
                fusion_y2e
            ],
            dim=1
        )

        return {

            "raw_eeg":
                raw_eeg.cpu(),

            "raw_eye":
                raw_eye.cpu(),

            "eeg_feature":
                eeg_embeds.cpu(),

            "eye_feature":
                eye_embeds.cpu(),

            "fusion_e2y":
                fusion_e2y.cpu(),

            "fusion_y2e":
                fusion_y2e.cpu(),

            "final_feature":
                final_feature.cpu()
        }

    @torch.no_grad()
    def copy_params(self):
        for modal_pairs in self.model_pairs:
            for param, param_m in zip(modal_pairs[0].parameters(), modal_pairs[1].parameters()):
                param_m.data.copy_(param.data)  # initialize
                param_m.requires_grad = False  # not update by gradient

    @torch.no_grad()
    def _momentum_update(self):
        for model_pair in self.model_pairs:
            for param, param_m in zip(model_pair[0].parameters(), model_pair[1].parameters()):
                param_m.data = param_m.data * self.momentum + param.data * (1. - self.momentum)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, eeg_feat, eye_feat, idx,labels):
        eeg_feats = eeg_feat
        eye_feats = eye_feat
        idxs = idx
        batch_size = eeg_feats.shape[0]

        ptr = int(self.queue_ptr)
        assert self.queue_size % batch_size == 0
        self.eeg_queue[:, ptr:ptr + batch_size] = eeg_feats.T
        self.eye_queue[:, ptr:ptr + batch_size] = eye_feats.T
        self.idx_queue[:, ptr:ptr + batch_size] = idxs.view(1, -1)
        self.label_queue[:, ptr:ptr + batch_size] = labels.view(-1)
        ptr = (ptr + batch_size) % self.queue_size
        self.queue_ptr[0] = ptr
