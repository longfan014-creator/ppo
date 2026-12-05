#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Stage 2 PPO 策略/价值网络 (entity tokens + attention + LSTM).

相对 Stage 1：entity raw（含推塔交互特征）+ mask，模型侧用 31 个 token
做 self-attention + hero-query cross-attention，再经 LSTM 时序聚合；target 分支用
Hybrid head 对 9 个 env slot 打分（spec 5.4）。
"""
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.nn import ModuleDict

from agent_ppo.conf.conf import Config


def make_fc_layer(in_features: int, out_features: int, gain: float = None, use_bias: bool = True):
    layer = nn.Linear(in_features, out_features, bias=use_bias)
    if gain is None:
        gain = (2.0) ** 0.5
    nn.init.orthogonal_(layer.weight, gain=gain)
    if use_bias:
        nn.init.zeros_(layer.bias)
    return layer


class MLP(nn.Module):
    def __init__(self, dims: List[int], name: str = "", final_gain: float = None):
        super().__init__()
        self.layers = nn.Sequential()
        for i in range(len(dims) - 1):
            is_last = i == len(dims) - 2
            gain = final_gain if is_last else None
            self.layers.add_module(
                f"{name}_fc{i}",
                make_fc_layer(dims[i], dims[i + 1], gain=gain),
            )
            if not is_last:
                self.layers.add_module(f"{name}_ln{i}", nn.LayerNorm(dims[i + 1]))
                self.layers.add_module(f"{name}_relu{i}", nn.ReLU())

    def forward(self, x):
        return self.layers(x)


class EntityEncoder(nn.Module):
    def __init__(self, raw_dim: int, emb_dim: int):
        super().__init__()
        hidden = max(32, min(raw_dim * 2, emb_dim))
        self.net = MLP([raw_dim, hidden, emb_dim], name="entity_enc")

    def forward(self, x):
        return self.net(x)


class EntitySelfAttentionBlock(nn.Module):
    """1-layer MHA over entity tokens + FFN (spec 5.2)."""

    def __init__(self, dim: int = 64, num_heads: int = 4, ffn_hidden: int = 128):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=0.0, batch_first=True
        )
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = MLP([dim, ffn_hidden, dim], name="entity_ffn")
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # mask: 1=valid, key_padding_mask: True=ignore
        key_padding = (mask < 0.5)
        attn_out, _ = self.attn(tokens, tokens, tokens, key_padding_mask=key_padding)
        tokens = self.norm1(tokens + attn_out)
        tokens = self.norm2(tokens + self.ffn(tokens))
        return tokens


class HeroCrossAttentionBlock(nn.Module):
    """Hero slot-0 as query over all other tokens (spec 5.3)."""

    def __init__(self, dim: int = 64, num_heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=0.0, batch_first=True
        )
        self.norm = nn.LayerNorm(dim)

    def forward(
        self, tokens: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        my_hero = tokens[:, 0:1, :]
        others = tokens[:, 1:, :]
        others_mask = mask[:, 1:]
        key_padding = others_mask < 0.5
        cross_out, _ = self.attn(my_hero, others, others, key_padding_mask=key_padding)
        hero_context = self.norm(my_hero + cross_out).squeeze(1)
        my_hero_self = tokens[:, 0, :]
        return my_hero_self, hero_context


class HybridTargetHead(nn.Module):
    """9-way target slot scoring (spec 5.4)."""

    def __init__(self, trunk_dim: int = 512, emb_dim: int = 64):
        super().__init__()
        self.none_embedding = nn.Parameter(torch.zeros(emb_dim))
        nn.init.normal_(self.none_embedding, std=0.02)
        self.score_mlp = MLP(
            [trunk_dim + emb_dim, 256, 1], name="hybrid_target", final_gain=0.01
        )

    def forward(self, trunk_feat: torch.Tensor, entity_embs: Dict[str, torch.Tensor]) -> torch.Tensor:
        target_embs = self._gather_target_slot_embs(trunk_feat.shape[0], entity_embs)
        trunk_exp = trunk_feat.unsqueeze(1).expand(-1, 9, -1)
        cat = torch.cat([trunk_exp, target_embs], dim=-1)
        b, n_slots, _ = cat.shape
        logits = self.score_mlp(cat.reshape(b * n_slots, -1)).reshape(b, n_slots)
        return logits

    def _gather_target_slot_embs(self, batch_size: int, entity_embs: Dict[str, torch.Tensor]):
        none = self.none_embedding.unsqueeze(0).expand(batch_size, -1)
        return torch.stack(
            [
                none,
                entity_embs["hero"][:, 1, :],
                entity_embs["hero"][:, 0, :],
                entity_embs["soldier"][:, 0, :],
                entity_embs["soldier"][:, 1, :],
                entity_embs["soldier"][:, 2, :],
                entity_embs["soldier"][:, 3, :],
                entity_embs["tower"][:, 3, :],
                entity_embs["monster"][:, 0, :],
            ],
            dim=1,
        )


class Model(nn.Module):
    """Stage 2 entity-token PPO model."""

    def __init__(self):
        super().__init__()
        emb = Config.ENTITY_EMB_DIM
        self.encoders = ModuleDict({
            name: EntityEncoder(Config.ENTITY_RAW_DIMS[name], emb)
            for name in Config.ENTITY_SLOTS
        })
        self.global_token_encoder = MLP(
            [Config.GLOBAL_RAW_DIM, emb], name="global_tok", final_gain=(2.0) ** 0.5
        )
        self.self_attn = EntitySelfAttentionBlock(
            dim=emb, num_heads=Config.ATTN_NUM_HEADS
        )
        self.cross_attn = HeroCrossAttentionBlock(
            dim=emb, num_heads=Config.ATTN_NUM_HEADS
        )
        self.lstm = nn.LSTM(
            input_size=Config.LSTM_INPUT_DIM,
            hidden_size=Config.LSTM_UNIT_SIZE,
            num_layers=1,
            batch_first=True,
        )
        for name, param in self.lstm.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param, gain=1.0)
            elif "bias" in name:
                nn.init.zeros_(param)

        trunk_out = Config.LSTM_UNIT_SIZE
        self.label_heads = ModuleDict({
            f"head_{i}": MLP(
                [trunk_out, 256, label_size], name=f"head_{i}", final_gain=0.01
            )
            for i, label_size in enumerate(Config.LABEL_SIZE_LIST)
            if i != Config.TARGET_HEAD_INDEX
        })
        self.hybrid_target_head = HybridTargetHead(trunk_dim=trunk_out, emb_dim=emb)
        self.value_head = MLP([trunk_out, 256, 1], name="value", final_gain=1.0)

        self.label_size_list = Config.LABEL_SIZE_LIST
        self.is_reinforce_task_list = Config.IS_REINFORCE_TASK_LIST
        self.clip_param = Config.CLIP_PARAM
        self.min_policy = Config.MIN_POLICY
        self.var_beta = Config.BETA_START
        self.data_split_shape = Config.DATA_SPLIT_SHAPE
        self.seri_vec_split_shape = Config.SERI_VEC_SPLIT_SHAPE
        self._frame_seri_dim = Config.DATA_SPLIT_SHAPE[0]

    def _encode_entity_tokens(
        self, inputs: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Build [B, 31, 64] tokens and per-type [B, slots, 64] embeddings (post-attn)."""
        token_parts = []
        mask_parts = []
        b = inputs["global_raw"].shape[0]

        for name in Config.ENTITY_SLOTS:
            raw = inputs[f"{name}_raw"]
            mask = inputs[f"{name}_mask"]
            slots = Config.ENTITY_SLOTS[name]
            raw_dim = Config.ENTITY_RAW_DIMS[name]
            emb = self.encoders[name](raw.reshape(-1, raw_dim))
            emb = emb.reshape(b, slots, Config.ENTITY_EMB_DIM)
            token_parts.append(emb)
            mask_parts.append(mask)

        global_tok = self.global_token_encoder(inputs["global_raw"]).unsqueeze(1)
        token_parts.append(global_tok)
        mask_parts.append(torch.ones(b, 1, device=global_tok.device, dtype=global_tok.dtype))

        tokens = torch.cat(token_parts, dim=1)
        mask = torch.cat(mask_parts, dim=1)
        assert tokens.shape[1] == Config.NUM_ENTITY_TOKENS

        tokens = self.self_attn(tokens, mask)
        entity_embs = self._tokens_to_entity_dict(tokens)
        return tokens, mask, entity_embs

    def _tokens_to_entity_dict(self, tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = {}
        offset = 0
        for name in Config.ENTITY_SLOTS:
            slots = Config.ENTITY_SLOTS[name]
            out[name] = tokens[:, offset: offset + slots, :]
            offset += slots
        return out

    def _lstm_inputs_from_tokens(
        self, tokens: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        my_hero_self, hero_context = self.cross_attn(tokens, mask)
        return torch.cat([my_hero_self, hero_context], dim=-1)

    def _heads_from_trunk(
        self, trunk_feat: torch.Tensor, entity_embs: Dict[str, torch.Tensor], inference: bool
    ):
        logits_per_head = []
        for i in range(len(Config.LABEL_SIZE_LIST)):
            if i == Config.TARGET_HEAD_INDEX:
                logits_per_head.append(
                    self.hybrid_target_head(trunk_feat, entity_embs)
                )
            else:
                logits_per_head.append(self.label_heads[f"head_{i}"](trunk_feat))
        value = self.value_head(trunk_feat)
        if inference:
            return [torch.cat(logits_per_head, dim=-1), value]
        return logits_per_head + [value]

    def forward(self, inputs: Dict[str, torch.Tensor], inference: bool = False):
        """单帧推理 T=1；训练请用 forward_sequence。"""
        tokens, mask, entity_embs = self._encode_entity_tokens(inputs)
        lstm_in = self._lstm_inputs_from_tokens(tokens, mask).unsqueeze(1)

        h0 = inputs["lstm_hidden_in"].unsqueeze(0)
        c0 = inputs["lstm_cell_in"].unsqueeze(0)
        lstm_out, (hn, cn) = self.lstm(lstm_in, (h0, c0))
        trunk_feat = lstm_out[:, -1, :]

        out = self._heads_from_trunk(trunk_feat, entity_embs, inference)
        if inference:
            logits, value = out
            return [logits, value, cn.squeeze(0), hn.squeeze(0)]
        return out

    def forward_sequence(
        self,
        seri_vec_batch: torch.Tensor,
        lstm_cell_in: torch.Tensor,
        lstm_hidden_in: torch.Tensor,
        inference: bool = False,
    ):
        """训练：seri_vec_batch [B, T*frame_seri_dim]；返回 head 列表（展平为 B*T）。"""
        b = seri_vec_batch.shape[0]
        t_steps = Config.LSTM_TIME_STEPS
        frames = seri_vec_batch.reshape(b, t_steps, self._frame_seri_dim)

        lstm_ins = []
        entity_embs_steps = []
        for t in range(t_steps):
            frame_in = self._split_seri_vec(frames[:, t, :])
            tokens, mask, entity_embs = self._encode_entity_tokens(frame_in)
            lstm_ins.append(self._lstm_inputs_from_tokens(tokens, mask))
            entity_embs_steps.append(entity_embs)

        lstm_in = torch.stack(lstm_ins, dim=1)
        h0 = lstm_hidden_in.unsqueeze(0)
        c0 = lstm_cell_in.unsqueeze(0)
        lstm_out, _ = self.lstm(lstm_in, (h0, c0))
        trunk_feat = lstm_out.reshape(b * t_steps, Config.LSTM_UNIT_SIZE)

        merged_embs = {}
        for name in Config.ENTITY_SLOTS:
            slots = Config.ENTITY_SLOTS[name]
            parts = [entity_embs_steps[t][name] for t in range(t_steps)]
            merged_embs[name] = torch.cat(parts, dim=0)

        return self._heads_from_trunk(trunk_feat, merged_embs, inference)

    def _split_seri_vec(self, seri_vec: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = {}
        offset = 0
        for name in Config.ENTITY_SLOTS:
            slots = Config.ENTITY_SLOTS[name]
            raw_dim = Config.ENTITY_RAW_DIMS[name]
            n_raw = slots * raw_dim
            out[f"{name}_raw"] = seri_vec[:, offset: offset + n_raw].reshape(-1, slots, raw_dim)
            offset += n_raw
            out[f"{name}_mask"] = seri_vec[:, offset: offset + slots]
            offset += slots
        out["global_raw"] = seri_vec[:, offset: offset + Config.GLOBAL_RAW_DIM]
        offset += Config.GLOBAL_RAW_DIM
        # 样本里 legal_action 已按主动作压成 85 维，不能用 LEGAL_ACTION_SIZE_LIST(含 12*9)。
        legal_dim = Config.SERI_VEC_SPLIT_SHAPE[1][0]
        out["legal_action"] = seri_vec[:, offset: offset + legal_dim]
        return out

    def compute_loss(self, data_list, rst_list):
        frame_dim = self._frame_seri_dim
        t_steps = Config.LSTM_TIME_STEPS
        seri_vec_full = data_list[0].reshape(-1, Config.data_shapes[0][0])
        n_frames = seri_vec_full.shape[0]
        seri_frames = seri_vec_full.reshape(-1, t_steps, frame_dim)
        seri_flat = seri_frames.reshape(-1, frame_dim)

        usq_reward = data_list[1].reshape(-1, 1)
        usq_advantage = data_list[2].reshape(-1, 1)
        usq_label_list = data_list[3: 3 + len(self.label_size_list)]
        for i in range(len(self.label_size_list)):
            usq_label_list[i] = usq_label_list[i].reshape(-1, 1).long()
        old_label_probs = data_list[
            3 + len(self.label_size_list): 3 + 2 * len(self.label_size_list)
        ]
        for i in range(len(self.label_size_list)):
            old_label_probs[i] = old_label_probs[i].reshape(-1, self.label_size_list[i])
        usq_weights = data_list[
            3 + 2 * len(self.label_size_list): 3 + 3 * len(self.label_size_list)
        ]
        for i in range(len(self.label_size_list)):
            usq_weights[i] = usq_weights[i].reshape(-1, 1)
        usq_is_train = data_list[Config.SAMPLE_FIELD_IS_TRAIN_IDX].reshape(-1, 1)
        usq_v_old = data_list[Config.SAMPLE_FIELD_V_OLD_IDX].reshape(-1, 1)

        reward = usq_reward.squeeze(dim=1)
        advantage = usq_advantage.squeeze(dim=1)
        label_list = [e.squeeze(dim=1) for e in usq_label_list]
        weights = [w.squeeze(dim=1) for w in usq_weights]
        frame_is_train = usq_is_train.squeeze(dim=1)
        v_old = usq_v_old.squeeze(dim=1)

        label_result = rst_list[:-1]
        value_result = rst_list[-1]

        split = self._split_seri_vec(seri_flat)
        legal_action = split["legal_action"]
        legal_action_flag_list = torch.split(legal_action, self.label_size_list, dim=1)

        fc2_value = value_result.squeeze(dim=1)
        v_clipped = v_old + (fc2_value - v_old).clamp(
            -Config.VALUE_CLIP_EPS, Config.VALUE_CLIP_EPS
        )
        value_cost = 0.5 * torch.mean(
            torch.maximum(
                torch.square(fc2_value - reward),
                torch.square(v_clipped - reward),
            )
        )

        label_prob_list = []
        epsilon = 1e-5
        policy_cost = torch.tensor(0.0, device=value_result.device)
        kl_accum = []
        clip_accum = []
        for task_idx in range(len(self.is_reinforce_task_list)):
            if not self.is_reinforce_task_list[task_idx]:
                continue
            boundary = torch.tensor(1e20, device=value_result.device)
            one_hot = nn.functional.one_hot(
                label_list[task_idx].long(), self.label_size_list[task_idx]
            )
            mask_max = (1 - legal_action_flag_list[task_idx]) * boundary
            logits_subm = torch.clamp(
                label_result[task_idx]
                - torch.max(
                    label_result[task_idx] - mask_max, dim=1, keepdim=True
                ).values,
                -boundary,
                1,
            )
            exp_logits = (
                legal_action_flag_list[task_idx] * torch.exp(logits_subm) + self.min_policy
            )
            sum_exp = exp_logits.sum(1, keepdim=True)
            label_prob = exp_logits / sum_exp
            label_prob_list.append(label_prob)

            policy_p = (one_hot * label_prob).sum(1)
            policy_log_p = torch.log(policy_p + epsilon)
            old_policy_p = (one_hot * old_label_probs[task_idx] + epsilon).sum(1)
            old_policy_log_p = torch.log(old_policy_p)
            log_ratio = (policy_log_p - old_policy_log_p).clamp(-20.0, 20.0)
            ratio = torch.exp(log_ratio)
            clip_ratio = ratio.clamp(0.0, 3.0)

            surr1 = clip_ratio * advantage
            surr2 = ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param) * advantage
            train_w = weights[task_idx].float() * frame_is_train
            denom = torch.maximum(
                torch.sum(train_w), torch.tensor(1.0, device=value_result.device)
            )
            temp_loss = -torch.sum(torch.minimum(surr1, surr2) * train_w) / denom
            policy_cost = policy_cost + temp_loss

            kl_accum.append(torch.sum((ratio - 1.0 - log_ratio) * train_w) / denom)
            clip_accum.append(
                torch.sum(((ratio - 1.0).abs() > self.clip_param).float() * train_w) / denom
            )

        entropy_loss_list = []
        idx_in_list = 0
        for task_idx in range(len(self.is_reinforce_task_list)):
            if self.is_reinforce_task_list[task_idx]:
                ent = -torch.sum(
                    label_prob_list[idx_in_list]
                    * legal_action_flag_list[task_idx]
                    * torch.log(label_prob_list[idx_in_list] + epsilon),
                    dim=1,
                )
                train_w = weights[task_idx].float() * frame_is_train
                denom = torch.maximum(
                    torch.sum(train_w), torch.tensor(1.0, device=value_result.device)
                )
                ent = -torch.sum(ent * train_w) / denom
                entropy_loss_list.append(ent)
                idx_in_list += 1
            else:
                entropy_loss_list.append(torch.tensor(0.0, device=value_result.device))

        entropy_cost = sum(entropy_loss_list) if entropy_loss_list else torch.tensor(0.0)
        total_loss = value_cost + policy_cost + self.var_beta * entropy_cost
        approx_kl = torch.stack(kl_accum).mean() if kl_accum else torch.tensor(
            0.0, device=value_result.device
        )
        clip_fraction = torch.stack(clip_accum).mean() if clip_accum else torch.tensor(
            0.0, device=value_result.device
        )
        return total_loss, [
            total_loss,
            [value_cost, policy_cost, entropy_cost],
            approx_kl,
            clip_fraction,
        ]

    def set_train_mode(self):
        self.train()

    def set_eval_mode(self):
        self.eval()
