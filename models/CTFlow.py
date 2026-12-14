# -*- coding: utf-8 -*-

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from utils.ExpConfigs import ExpConfigs

try:
    from torchdiffeq import odeint as torchdiffeq_odeint
except Exception:
    torchdiffeq_odeint = None


class MaskedRevIN(nn.Module):
    def __init__(self, num_features: int, eps=1e-5, affine=False):
        """
        Args:
            num_features: 鍙橀噺鏁伴噺 (N)
            eps: 闃叉闄ら浂鐨勫井灏忓€?            affine: 鏄惁浣跨敤鍙涔犵殑浠垮皠鍙樻崲 (Learnable Affine)
        """
        super(MaskedRevIN, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if self.affine:
            self._init_params()

    def _init_params(self):
        # 浠垮皠鍙樻崲鍙傛暟锛氱缉鏀?(weight) 鍜?骞崇Щ (bias)
        self.affine_weight = nn.Parameter(torch.ones(self.num_features))
        self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

    def _get_statistics(self, x, mask):
        """
        鍙熀浜庢湁鏁堣娴嬪€艰绠?Mean 鍜?Stdev
        x: [Batch, Seq_Len, N_vars]
        mask: [Batch, Seq_Len, N_vars] (1=Observed, 0=Missing/Padding)
        """
        # 1. 璁＄畻鏈夋晥鐐圭殑鏁伴噺 [Batch, 1, N_vars]
        # keepdim=True 淇濇寔缁村害浠ヤ究骞挎挱
        valid_count = mask.sum(dim=1, keepdim=True)

        # 闃叉闄や互 0锛氬鏋滄煇鍙橀噺鍏ㄧ己澶憋紝鍒嗘瘝璁句负 1 (姝ゆ椂鍒嗗瓙涔熸槸0锛宮ean=0)
        valid_count = torch.clamp(valid_count, min=1.0)

        # 2. 璁＄畻 Masked Mean
        # sum(x * mask) / count
        self.mean = (x * mask).sum(dim=1, keepdim=True) / valid_count

        # 3. 璁＄畻 Masked Variance -> Stdev
        # sum((x - mean)^2 * mask) / count
        # 娉ㄦ剰锛氳繖閲?x 鍦ㄧ己澶卞铏界劧鏄?锛屼絾 (0 - mean)^2 * 0 = 0锛?        # 鎵€浠ユ垜浠渶瑕佺‘淇濆彧绱姞 mask=1 鐨勯儴鍒嗙殑鏂瑰樊
        var = ((x - self.mean) ** 2 * mask).sum(dim=1, keepdim=True) / valid_count
        self.stdev = torch.sqrt(var + self.eps)

        # 鍋滄姊害鍙嶄紶鍒扮粺璁￠噺锛屼繚鎸佸畠浠綔涓洪潤鎬佺壒寰?        self.mean = self.mean.detach()
        self.stdev = self.stdev.detach()

    def forward(self, x, mask, mode: str):
        """
        x: [Batch, Seq_Len, N]
        mask: [Batch, Seq_Len, N]
        """
        if mode == "norm":
            self._get_statistics(x, mask)
            # 褰掍竴鍖栵細(x - mean) / std
            # 鍗充娇鏄己澶卞€?0)涔熶細琚噺鍘?mean 鍙樻垚闈?鍊硷紝浣嗚繖娌″叧绯伙紝
            # 鍥犱负鍚庣画妯″瀷灞傦紙濡?TTCN/Attention锛変細鍐嶆鐢ㄥ埌 mask 鎶婂畠浠睆钄芥帀銆?            x = (x - self.mean) / self.stdev

            if self.affine:
                x = x * self.affine_weight + self.affine_bias

        elif mode == "denorm":
            # 鍙嶅綊涓€鍖栵細(x - bias) / weight * std + mean
            if self.affine:
                x = (x - self.affine_bias) / (self.affine_weight + 1e-10)
            x = x * self.stdev + self.mean

        return x


class ContinuousTimeEncoding(nn.Module):
    def __init__(self, d_model: int, max_frequency: float = 512.0):
        super().__init__()
        half_dim = max(1, d_model // 2)
        freq = torch.exp(torch.linspace(0.0, math.log(max_frequency), half_dim))
        self.register_buffer("freq", freq)
        self.d_model = d_model

    def forward(self, t: Tensor) -> Tensor:
        if t.dim() == 0:
            t = t.view(1, 1)
        elif t.dim() == 1:
            t = t.unsqueeze(-1)
        elif t.shape[-1] != 1:
            t = t.unsqueeze(-1)

        base_shape = t.shape[:-1]
        t_flat = t.reshape(-1, 1)
        args = 2.0 * math.pi * t_flat * self.freq.view(1, -1)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.size(-1) < self.d_model:
            emb = F.pad(emb, (0, self.d_model - emb.size(-1)))
        elif emb.size(-1) > self.d_model:
            emb = emb[:, : self.d_model]
        return emb.view(*base_shape, self.d_model)


class LearnableTimeEmbedding(nn.Module):
    def __init__(self, te_dim: int):
        super().__init__()
        self.te_dim = te_dim
        self.scale = nn.Linear(1, 1)
        self.periodic = nn.Linear(1, max(1, te_dim - 1))

    def forward(self, tt: Tensor) -> Tensor:
        if tt.dim() == 0:
            tt = tt.view(1, 1)
        elif tt.dim() == 1:
            tt = tt.unsqueeze(-1)
        elif tt.shape[-1] != 1:
            tt = tt.unsqueeze(-1)

        out1 = self.scale(tt)
        out2 = torch.sin(self.periodic(tt))
        time_emb = torch.cat([out1, out2], dim=-1)
        if time_emb.size(-1) < self.te_dim:
            time_emb = F.pad(time_emb, (0, self.te_dim - time_emb.size(-1)))
        elif time_emb.size(-1) > self.te_dim:
            time_emb = time_emb[..., : self.te_dim]
        return time_emb


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        key_padding_mask: Tensor,
        query_mask: Optional[Tensor] = None,
    ) -> Tensor:
        attn_out, _ = self.attn(
            query=query,
            key=key,
            value=key,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        query = self.norm1(query + attn_out)
        query = self.norm2(query + self.ffn(query))
        if query_mask is not None:
            query = query * query_mask.unsqueeze(-1).float()
        return query


class ScalarVectorFieldDecoder(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, te_dim: int):
        super().__init__()
        self.tau_encoder = LearnableTimeEmbedding(te_dim)
        self.time_encoder = LearnableTimeEmbedding(te_dim)
        input_dim = d_model + 2 + 2 * te_dim
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_tau: Tensor, tau: Tensor, physical_time: Tensor, context: Tensor, anchor: Tensor) -> Tensor:
        hidden = torch.cat(
            [
                context,
                anchor,
                x_tau,
                self.tau_encoder(tau),
                self.time_encoder(physical_time),
            ],
            dim=-1,
        )
        return self.mlp(hidden)


class PredictionHead(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, te_dim: int):
        super().__init__()
        self.time_encoder = LearnableTimeEmbedding(te_dim)
        self.mlp = nn.Sequential(
            nn.Linear(d_model + te_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, context: Tensor, physical_time: Tensor) -> Tensor:
        hidden = torch.cat([context, self.time_encoder(physical_time)], dim=-1)
        return self.mlp(hidden)


class RolloutVectorField(nn.Module):
    def __init__(self, model: "Model", physical_time: Tensor, context: Tensor, anchor: Tensor):
        super().__init__()
        self.model = model
        self.physical_time = physical_time
        self.context = context
        self.anchor = anchor

    def forward(self, tau: Tensor, state: Tensor) -> Tensor:
        tau_tensor = tau.view(1, 1, 1, 1).to(state.device).expand_as(state)
        return self.model.vector_field(state, tau_tensor, self.physical_time, self.context, self.anchor)


class Model(nn.Module):
    EVENT_TOKEN = 0
    GAP_TOKEN = 1
    MASK_GAP_TOKEN = 2
    FUTURE_QUERY = 3
    HISTORY_QUERY = 4

    def __init__(self, configs: ExpConfigs):
        super().__init__()
        self.configs = configs
        self.enc_in = configs.enc_in
        self.d_model = configs.d_model
        self.te_dim = configs.tpatchgnn_te_dim
        self.tau_gap = configs.ctflow_tau_gap
        self.span_ratio = configs.ctflow_span_ratio
        self.span_min_points = configs.ctflow_span_min_points
        self.span_max_points = configs.ctflow_span_max_points
        self.future_weight = configs.ctflow_future_weight
        self.history_weight = configs.ctflow_history_weight
        self.eval_steps = max(1, configs.ctflow_ode_steps)
        self.eval_solver = configs.ctflow_solver
        self.use_mask_revin = bool(configs.mask_revin)
        self.mask_revin = MaskedRevIN(configs.enc_in)

        self.abs_time_encoder = ContinuousTimeEncoding(self.d_model)
        self.rel_time_encoder = ContinuousTimeEncoding(self.d_model)

        self.value_proj = nn.Sequential(
            nn.Linear(1, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.var_embeddings = nn.Embedding(self.enc_in, self.d_model)
        self.type_embeddings = nn.Embedding(5, self.d_model)
        self.special_token_bank = nn.Parameter(torch.randn(5, self.d_model) * 0.02)

        self.input_norm = nn.LayerNorm(self.d_model)
        self.input_dropout = nn.Dropout(configs.dropout)

        temporal_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=configs.n_heads,
            dim_feedforward=configs.d_ff,
            dropout=configs.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(temporal_layer, num_layers=configs.e_layers)

        self.query_to_history = CrossAttentionBlock(
            d_model=self.d_model,
            n_heads=configs.n_heads,
            d_ff=configs.d_ff,
            dropout=configs.dropout,
        )
        self.query_norm = nn.LayerNorm(self.d_model)
        self.query_ffn = nn.Sequential(
            nn.Linear(self.d_model, configs.d_ff),
            nn.GELU(),
            nn.Dropout(configs.dropout),
            nn.Linear(configs.d_ff, self.d_model),
            nn.Dropout(configs.dropout),
        )
        self.query_ffn_norm = nn.LayerNorm(self.d_model)

        self.prediction_head = PredictionHead(
            d_model=self.d_model,
            hidden_dim=configs.d_ff,
            te_dim=self.te_dim,
        )
        self.vector_field = ScalarVectorFieldDecoder(
            d_model=self.d_model,
            hidden_dim=configs.d_ff,
            te_dim=self.te_dim,
        )

    def _type_bias(self, type_id: int) -> Tensor:
        return self.special_token_bank[type_id] + self.type_embeddings.weight[type_id]

    def _event_token(self, value: Tensor, abs_time: Tensor, rel_time: Tensor, var_id: Tensor) -> Tensor:
        token = self.value_proj(value)
        token = token + self.var_embeddings(var_id)
        token = token + self.abs_time_encoder(abs_time)
        token = token + self.rel_time_encoder(rel_time)
        token = token + self._type_bias(self.EVENT_TOKEN)
        return token

    def _span_token(self, abs_time: Tensor, span_width: Tensor, var_id: Tensor, masked: bool) -> Tensor:
        type_id = self.MASK_GAP_TOKEN if masked else self.GAP_TOKEN
        token = self.var_embeddings(var_id)
        token = token + self.abs_time_encoder(abs_time)
        token = token + self.rel_time_encoder(span_width)
        token = token + self._type_bias(type_id)
        return token

    def _query_token(self, abs_time: Tensor, rel_time: Tensor, var_id: Tensor, type_id: int) -> Tensor:
        token = self.var_embeddings(var_id)
        token = token + self.abs_time_encoder(abs_time)
        token = token + self.rel_time_encoder(rel_time)
        token = token + self._type_bias(type_id)
        return token

    def _expand_time_grid(self, marks: Tensor) -> Tensor:
        return marks[:, :, 0].unsqueeze(1).expand(-1, self.enc_in, -1)

    def _compute_relative_times(
        self,
        event_mask: Tensor,
        times: Tensor,
        initial_time: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        event_mask = event_mask.bool()
        if initial_time is None:
            initial_time = torch.zeros_like(times[:, :, 0])

        running_source = torch.where(event_mask, times, initial_time.unsqueeze(-1))
        running_last = torch.cummax(running_source, dim=-1)[0]
        prev_times = torch.cat([initial_time.unsqueeze(-1), running_last[..., :-1]], dim=-1)
        deltas = (times - prev_times).clamp_min(0.0) * event_mask.float()
        last_visible = torch.where(event_mask.any(dim=-1), running_last[..., -1], initial_time)
        return deltas, last_visible

    def _sample_history_span_mask_batch(self, x_mark: Tensor, x_mask: Tensor, exp_stage: str) -> Tensor:
        if exp_stage != "train" or self.history_weight <= 0:
            return torch.zeros_like(x_mask, dtype=torch.bool)

        span_masks = [
            self._sample_history_span_mask(
                times=x_mark[b, :, 0],
                mask=x_mask[b],
                exp_stage=exp_stage,
            )
            for b in range(x_mask.size(0))
        ]
        return torch.stack(span_masks, dim=0)

    def _sample_history_span_mask(self, times: Tensor, mask: Tensor, exp_stage: str) -> Tensor:
        span_mask = torch.zeros_like(mask, dtype=torch.bool)
        observed = torch.nonzero(mask > 0, as_tuple=False)
        n_events = observed.size(0)

        if exp_stage != "train" or self.history_weight <= 0 or n_events < self.span_min_points:
            return span_mask

        observed_times = times[observed[:, 0]]
        sort_idx = torch.argsort(observed_times)
        observed = observed[sort_idx]
        observed_times = observed_times[sort_idx]

        time_range = (observed_times[-1] - observed_times[0]).abs().clamp_min(1e-6)
        jitter = 0.75 + 0.5 * torch.rand(1, device=times.device, dtype=times.dtype)
        span_width = time_range * self.span_ratio * jitter
        max_start = observed_times[-1] - span_width
        if float(max_start.item()) <= float(observed_times[0].item()):
            span_start = observed_times[0]
        else:
            span_start = observed_times[0] + torch.rand(1, device=times.device, dtype=times.dtype) * (max_start - observed_times[0])
        span_end = span_start + span_width

        selected = (observed_times >= span_start) & (observed_times <= span_end)

        if int(selected.sum().item()) < self.span_min_points:
            points_to_mask = max(self.span_min_points, int(round(n_events * self.span_ratio)))
            points_to_mask = min(points_to_mask, n_events)
            if self.span_max_points > 0:
                points_to_mask = min(points_to_mask, self.span_max_points)
            start_max = n_events - points_to_mask
            if start_max <= 0:
                start_idx = 0
            else:
                start_idx = int(torch.randint(0, start_max + 1, (1,), device=times.device).item())
            end_idx = start_idx + points_to_mask - 1
            span_start = observed_times[start_idx]
            span_end = observed_times[end_idx]
            selected = (observed_times >= span_start) & (observed_times <= span_end)

        if self.span_max_points > 0 and int(selected.sum().item()) > self.span_max_points:
            active_indices = torch.nonzero(selected, as_tuple=False).squeeze(-1)
            active_indices = active_indices[: self.span_max_points]
            selected = torch.zeros_like(selected)
            selected[active_indices] = True

        chosen = observed[selected]
        span_mask[chosen[:, 0], chosen[:, 1]] = True
        return span_mask

    def _prepare_history(
        self,
        x: Tensor,
        x_mark: Tensor,
        x_mask: Tensor,
        exp_stage: str,
    ) -> tuple[Tensor, Tensor, Tensor, dict[str, Tensor]]:
        batch_size, seq_len_full, _ = x.shape
        times_full = self._expand_time_grid(x_mark)
        values_full = x.permute(0, 2, 1)
        observed_mask = x_mask.bool().permute(0, 2, 1)
        span_mask = self._sample_history_span_mask_batch(
            x_mark=x_mark,
            x_mask=x_mask,
            exp_stage=exp_stage,
        ).permute(0, 2, 1)

        span_mask = span_mask & observed_mask
        observed_counts = observed_mask.sum(dim=-1)
        max_events = int(observed_counts.max().item())

        if max_events <= 0:
            var_ids = torch.arange(self.enc_in, device=x.device).view(1, self.enc_in, 1).expand(batch_size, self.enc_in, 1)
            dummy_times = x.new_zeros(batch_size, self.enc_in, 1, 1)
            dummy_width = x.new_full((batch_size, self.enc_in, 1, 1), 1e-3)
            empty_memory = self._span_token(
                abs_time=dummy_times,
                span_width=dummy_width,
                var_id=var_ids,
                masked=False,
            )
            empty_memory = self.input_dropout(self.input_norm(empty_memory))
            empty_pad = torch.zeros(batch_size, self.enc_in, 1, device=x.device, dtype=torch.bool)
            empty_last_times = x.new_zeros(batch_size, self.enc_in)
            empty_query = {
                "values": x.new_zeros(batch_size, self.enc_in, 1, 1),
                "times": x.new_zeros(batch_size, self.enc_in, 1, 1),
                "deltas": x.new_zeros(batch_size, self.enc_in, 1, 1),
                "mask": torch.zeros(batch_size, self.enc_in, 1, device=x.device, dtype=torch.bool),
            }
            return empty_memory, empty_pad, empty_last_times, empty_query

        positions = torch.arange(seq_len_full, device=x.device).view(1, 1, seq_len_full).expand(batch_size, self.enc_in, -1)
        sort_key = torch.where(observed_mask, positions, positions + seq_len_full)
        gather_idx = torch.argsort(sort_key, dim=-1)[..., :max_events]

        gathered_observed_mask = observed_mask.gather(-1, gather_idx)
        gathered_span_mask = span_mask.gather(-1, gather_idx)
        gathered_times = times_full.gather(-1, gather_idx)
        gathered_values = values_full.gather(-1, gather_idx)

        observed_rel_time, _ = self._compute_relative_times(gathered_observed_mask, gathered_times)
        visible_mask = gathered_observed_mask & ~gathered_span_mask
        visible_rel_time, last_visible_times = self._compute_relative_times(visible_mask, gathered_times)
        visible_rank = torch.cumsum(visible_mask.long(), dim=-1)
        natural_gap_mask = visible_mask & (visible_rank > 1) & (visible_rel_time > self.tau_gap)

        var_ids = torch.arange(self.enc_in, device=x.device).view(1, self.enc_in, 1).expand(batch_size, self.enc_in, max_events)
        event_tokens = self._event_token(
            value=gathered_values.unsqueeze(-1),
            abs_time=gathered_times.unsqueeze(-1),
            rel_time=observed_rel_time.unsqueeze(-1),
            var_id=var_ids,
        )
        if bool(natural_gap_mask.any().item()):
            event_tokens = event_tokens + natural_gap_mask.unsqueeze(-1).float() * self._type_bias(self.GAP_TOKEN).view(1, 1, 1, -1)

        masked_tokens = self._span_token(
            abs_time=gathered_times.unsqueeze(-1),
            span_width=observed_rel_time.unsqueeze(-1).clamp_min(1e-6),
            var_id=var_ids,
            masked=True,
        )

        memory_tokens = torch.where(gathered_span_mask.unsqueeze(-1), masked_tokens, event_tokens)
        memory_tokens = memory_tokens * gathered_observed_mask.unsqueeze(-1).float()
        empty_rows = ~gathered_observed_mask.any(dim=-1)
        if bool(empty_rows.any().item()):
            dummy_times = gathered_times.unsqueeze(-1)
            dummy_width = observed_rel_time.unsqueeze(-1).clamp_min(1e-3)
            dummy_tokens = self._span_token(
                abs_time=dummy_times,
                span_width=dummy_width,
                var_id=var_ids,
                masked=False,
            )
            empty_b, empty_v = torch.nonzero(empty_rows, as_tuple=True)
            memory_tokens[empty_b, empty_v, 0, :] = dummy_tokens[empty_b, empty_v, 0, :]
            gathered_observed_mask = gathered_observed_mask.clone()
            gathered_observed_mask[empty_b, empty_v, 0] = True
        memory_tokens = self.input_dropout(self.input_norm(memory_tokens))

        memory_flat = memory_tokens.reshape(batch_size * self.enc_in, max_events, self.d_model)
        pad_flat = (~gathered_observed_mask).reshape(batch_size * self.enc_in, max_events)
        encoded_flat = self.temporal_encoder(memory_flat, src_key_padding_mask=pad_flat)
        encoded = encoded_flat.reshape(batch_size, self.enc_in, max_events, self.d_model)

        history_query_tensors = {
            "values": gathered_values.unsqueeze(-1),
            "times": gathered_times.unsqueeze(-1),
            "deltas": observed_rel_time.unsqueeze(-1),
            "mask": gathered_span_mask,
        }
        return encoded, ~gathered_observed_mask, last_visible_times, history_query_tensors

    def _target_var_ids(self, device: torch.device) -> Tensor:
        if self.configs.features == "MS":
            return torch.tensor([self.enc_in - 1], device=device, dtype=torch.long)
        return torch.arange(self.enc_in, device=device, dtype=torch.long)

    def _build_query_tokens(self, query_times: Tensor, query_deltas: Tensor, query_mask: Tensor, query_type: int) -> Tensor:
        batch_size, n_vars, query_len = query_mask.shape
        var_ids = torch.arange(n_vars, device=query_times.device).view(1, n_vars, 1).expand(batch_size, n_vars, query_len)
        query_tokens = self._query_token(
            abs_time=query_times,
            rel_time=query_deltas,
            var_id=var_ids,
            type_id=query_type,
        )
        return query_tokens * query_mask.unsqueeze(-1).float()

    def _condition_queries(
        self,
        query_tokens: Tensor,
        query_mask: Tensor,
        memory: Tensor,
        memory_pad_mask: Tensor,
    ) -> Tensor:
        batch_size, n_vars, query_len, d_model = query_tokens.shape
        memory_len = memory.size(2)

        query_flat = query_tokens.reshape(batch_size * n_vars, query_len, d_model)
        query_mask_flat = query_mask.reshape(batch_size * n_vars, query_len)
        memory_flat = memory.reshape(batch_size * n_vars, memory_len, d_model)
        pad_flat = memory_pad_mask.reshape(batch_size * n_vars, memory_len)

        temporal_context = self.query_to_history(
            query=query_flat,
            key=memory_flat,
            key_padding_mask=pad_flat,
            query_mask=query_mask_flat,
        ).view(batch_size, n_vars, query_len, d_model)

        fused = query_tokens + temporal_context
        fused = self.query_norm(fused)
        fused = self.query_ffn_norm(fused + self.query_ffn(fused))
        return fused * query_mask.unsqueeze(-1).float()

    def _predict_from_context(self, context: Tensor, target_times: Tensor, query_mask: Tensor) -> Tensor:
        pred = self.prediction_head(context, target_times)
        return pred * query_mask.unsqueeze(-1).float()

    def _flow_matching_terms(
        self,
        target_values: Tensor,
        target_times: Tensor,
        query_mask: Tensor,
        context: Tensor,
        anchor: Tensor,
    ) -> tuple[Tensor, Tensor]:
        x0 = torch.randn_like(target_values)
        residual_target = (target_values - anchor).detach()
        tau = torch.rand_like(target_values)
        x_tau = torch.lerp(x0, residual_target, tau)
        pred_vector_field = self.vector_field(x_tau, tau, target_times, context, anchor.detach())
        target_vector_field = residual_target - x0
        query_mask = query_mask.unsqueeze(-1).float()
        return pred_vector_field * query_mask, target_vector_field * query_mask

    def _sample_eval_noise(self, reference: Tensor, sample_id: Optional[Tensor]) -> Tensor:
        if sample_id is None:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(self.configs.ctflow_eval_seed)
            return torch.randn(reference.shape, generator=generator, dtype=reference.dtype).to(reference.device)

        noise = torch.zeros_like(reference)
        for b in range(reference.size(0)):
            generator = torch.Generator(device="cpu")
            generator.manual_seed(int(self.configs.ctflow_eval_seed + sample_id[b].detach().cpu().item()))
            sample_noise = torch.randn(reference[b].shape, generator=generator, dtype=reference.dtype)
            noise[b] = sample_noise.to(reference.device)
        return noise

    def _manual_rollout(self, x0: Tensor, physical_time: Tensor, context: Tensor, anchor: Tensor) -> Tensor:
        state = x0
        dt = 1.0 / self.eval_steps
        if self.eval_solver in ["euler", "torchdiffeq_euler"]:
            for step in range(self.eval_steps):
                tau = torch.full_like(state, fill_value=step / self.eval_steps)
                state = state + dt * self.vector_field(state, tau, physical_time, context, anchor)
            return state

        for step in range(self.eval_steps):
            tau = torch.full_like(state, fill_value=step / self.eval_steps)
            k1 = self.vector_field(state, tau, physical_time, context, anchor)
            k2 = self.vector_field(state + 0.5 * dt * k1, tau + 0.5 * dt, physical_time, context, anchor)
            k3 = self.vector_field(state + 0.5 * dt * k2, tau + 0.5 * dt, physical_time, context, anchor)
            k4 = self.vector_field(state + dt * k3, tau + dt, physical_time, context, anchor)
            state = state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return state

    def _torchdiffeq_rollout(self, x0: Tensor, physical_time: Tensor, context: Tensor, anchor: Tensor) -> Tensor:
        if torchdiffeq_odeint is None:
            return self._manual_rollout(x0, physical_time, context, anchor)

        wrapper = RolloutVectorField(self, physical_time, context, anchor)
        tau_grid = torch.linspace(0.0, 1.0, self.eval_steps + 1, device=x0.device, dtype=x0.dtype)
        method = "euler" if self.eval_solver.endswith("euler") else "rk4"
        states = torchdiffeq_odeint(wrapper, x0, tau_grid, method=method)
        return states[-1]

    def _rollout(
        self,
        target_times: Tensor,
        query_mask: Tensor,
        context: Tensor,
        anchor: Tensor,
        sample_id: Optional[Tensor],
        stochastic: bool = False,
    ) -> Tensor:
        if stochastic:
            x0 = self._sample_eval_noise(torch.zeros_like(target_times), sample_id)
        else:
            x0 = torch.zeros_like(target_times)
        if self.eval_solver.startswith("torchdiffeq"):
            pred = self._torchdiffeq_rollout(x0, target_times, context, anchor)
        else:
            pred = self._manual_rollout(x0, target_times, context, anchor)
        return pred * query_mask.unsqueeze(-1).float()

    def _slice_outputs(self, pred: Tensor, true: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        f_dim = -1 if self.configs.features == "MS" else 0
        return pred[:, :, f_dim:], true[:, :, f_dim:], mask[:, :, f_dim:]

    def forward(
        self,
        x: Tensor,
        x_mark: Tensor,
        x_mask: Tensor,
        y: Tensor = None,
        y_mark: Tensor = None,
        y_mask: Tensor = None,
        sample_ID: Tensor = None,
        exp_stage: str = "train",
        **kwargs,
    ) -> dict[str, Tensor]:
        if y is None:
            y = torch.zeros(x.size(0), self.configs.pred_len, self.enc_in, device=x.device, dtype=x.dtype)
        if y_mark is None:
            y_mark = torch.zeros(x.size(0), y.size(1), 1, device=x.device, dtype=x.dtype)
        if y_mask is None:
            y_mask = torch.ones_like(y, device=y.device, dtype=y.dtype)

        if self.use_mask_revin:
            x_model = self.mask_revin(x, x_mask, "norm")
            y_model = (y - self.mask_revin.mean) / self.mask_revin.stdev
            if self.mask_revin.affine:
                y_model = y_model * self.mask_revin.affine_weight + self.mask_revin.affine_bias
        else:
            x_model = x
            y_model = y

        memory, memory_pad_mask, last_visible_times, history_query_tensors = self._prepare_history(
            x=x_model,
            x_mark=x_mark,
            x_mask=x_mask,
            exp_stage=exp_stage,
        )

        future_values = y_model.permute(0, 2, 1).unsqueeze(-1)
        future_times_base = self._expand_time_grid(y_mark)
        future_mask = y_mask.bool().permute(0, 2, 1)
        target_var_mask = torch.zeros(self.enc_in, device=x.device, dtype=torch.bool)
        target_var_mask[self._target_var_ids(x.device)] = True
        future_mask = future_mask & target_var_mask.view(1, self.enc_in, 1)
        future_deltas, _ = self._compute_relative_times(
            event_mask=future_mask,
            times=future_times_base,
            initial_time=last_visible_times,
        )
        future_times = future_times_base.unsqueeze(-1)
        future_tokens = self._build_query_tokens(
            query_times=future_times,
            query_deltas=future_deltas.unsqueeze(-1),
            query_mask=future_mask,
            query_type=self.FUTURE_QUERY,
        )
        future_context = self._condition_queries(
            query_tokens=future_tokens,
            query_mask=future_mask,
            memory=memory,
            memory_pad_mask=memory_pad_mask,
        )
        future_anchor = self._predict_from_context(
            context=future_context,
            target_times=future_times,
            query_mask=future_mask,
        )

        future_flow_pred = None
        future_flow_target = None
        future_flow_mask = None
        if exp_stage == "train" and self.future_weight > 0 and bool(future_mask.any().item()):
            future_flow_pred, future_flow_target = self._flow_matching_terms(
                target_values=future_values,
                target_times=future_times,
                query_mask=future_mask,
                context=future_context,
                anchor=future_anchor,
            )
            future_flow_mask = future_mask.unsqueeze(-1).float()

        history_flow_pred = None
        history_flow_target = None
        history_flow_mask = None
        if exp_stage == "train" and self.history_weight > 0:
            history_values = history_query_tensors["values"]
            history_times = history_query_tensors["times"]
            history_deltas = history_query_tensors["deltas"]
            history_mask = history_query_tensors["mask"]
            if bool(history_mask.any().item()):
                history_tokens = self._build_query_tokens(
                    query_times=history_times,
                    query_deltas=history_deltas,
                    query_mask=history_mask,
                    query_type=self.HISTORY_QUERY,
                )
                history_context = self._condition_queries(
                    query_tokens=history_tokens,
                    query_mask=history_mask,
                    memory=memory,
                    memory_pad_mask=memory_pad_mask,
                )
                history_anchor = self._predict_from_context(
                    context=history_context,
                    target_times=history_times,
                    query_mask=history_mask,
                )
                history_flow_pred, history_flow_target = self._flow_matching_terms(
                    target_values=history_values,
                    target_times=history_times,
                    query_mask=history_mask,
                    context=history_context,
                    anchor=history_anchor,
                )
                history_flow_mask = history_mask.unsqueeze(-1).float()

        dense_pred_model = future_anchor.squeeze(-1).permute(0, 2, 1) * future_mask.permute(0, 2, 1).float()

        if exp_stage in ["val", "test"]:
            residual_events = self._rollout(
                target_times=future_times,
                query_mask=future_mask,
                context=future_context,
                anchor=future_anchor,
                sample_id=sample_ID,
            )
            future_pred_events = future_anchor + residual_events
            dense_pred_model = future_pred_events.squeeze(-1).permute(0, 2, 1) * future_mask.permute(0, 2, 1).float()

        dense_pred = self.mask_revin(dense_pred_model, None, "denorm") if self.use_mask_revin else dense_pred_model
        pred_out, true_out, mask_out = self._slice_outputs(dense_pred, y, y_mask)

        if exp_stage == "test":
            return {
                "pred": pred_out,
                "true": true_out,
                "mask": mask_out,
            }

        if exp_stage == "val":
            return {
                "pred": pred_out,
                "true": true_out,
                "mask": mask_out,
                "history_flow_pred": None,
                "history_flow_target": None,
                "history_flow_mask": None,
            }

        return {
            "pred": pred_out,
            "true": true_out,
            "mask": mask_out,
            "future_flow_pred": future_flow_pred,
            "future_flow_target": future_flow_target,
            "future_flow_mask": future_flow_mask,
            "history_flow_pred": history_flow_pred,
            "history_flow_target": history_flow_target,
            "history_flow_mask": history_flow_mask,
        }
