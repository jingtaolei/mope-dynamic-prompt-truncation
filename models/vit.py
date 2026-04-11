import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class CLIPViT(nn.Module):
    """
    ViT encoder with Swin-equivalent MoPE modes.
    """

    def __init__(
        self,
        vpt_width: int,
        vpt_depth: int = 12,
        use_vpt: bool = True,
        unfreeze: bool = False,
        n_expert: int = 4,
        num_classes: int = 1,
        prompt_dropout: float = 0.1,
        temperature: float = 0.1,
        use_static_prompt: bool = True,
        prompt_init: str = "uniform",
        use_instruct: bool = True,
        d_cross: int = 8,
        d_inter: int = 2,
    ) -> None:
        super().__init__()
        self.use_vpt = use_vpt
        self.vpt_width = vpt_width
        self.vpt_depth = vpt_depth
        self.n_expert = n_expert
        self.temperature = temperature
        self.use_static_prompt = use_static_prompt
        self.use_instruct = use_instruct

        self.backbone = timm.create_model(
            "vit_base_patch16_224",
            pretrained=True,
            num_classes=0,
            global_pool="",
        )
        self.embed_dim = self.backbone.embed_dim
        self.depth = len(self.backbone.blocks)

        for param in self.backbone.parameters():
            param.requires_grad = bool(unfreeze)

        self.prompt_dropout = nn.Dropout(prompt_dropout)
        self.prompt_act = nn.GELU()

        self.static_prompts = nn.Parameter(
            torch.empty(self.depth, vpt_width, self.embed_dim)
        )
        self.prompt_experts = nn.Parameter(
            torch.empty(self.depth, n_expert, vpt_width, self.embed_dim)
        )
        self._init_prompt(self.static_prompts, prompt_init)
        self._init_prompt(self.prompt_experts, prompt_init)

        # === 新增：轻量级动态门控网络 (Dynamic Gating Network) ===
        # 它会根据当前的“视觉特征”和“文本指令”，动态评估难度，预测需要的 Prompt 长度比例
        self.gating_network = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.embed_dim * 2, self.embed_dim // 4),
                nn.ReLU(),
                nn.Linear(self.embed_dim // 4, 1),
                nn.Sigmoid() # 输出 0~1 之间的标量比例
            ) for _ in range(self.depth)
        ])
        # ========================================================

        # Swin-equivalent: multimodal routing from pooled visual + text features
        d_cross = max(int(d_cross), 1)
        d_inter = max(int(d_inter), 1)
        self.mm_prompt_self_proj = nn.ModuleList(
            [nn.Linear(self.embed_dim, d_inter) for _ in range(self.depth)]
        )
        self.mm_prompt_cross_proj = nn.ModuleList(
            [nn.Linear(768, d_cross) for _ in range(self.depth)]
        )
        self.mm_frozen_expert_key_embed = nn.ParameterList()
        for _ in range(self.depth):
            key = nn.Parameter(torch.zeros(d_cross + d_inter, n_expert))
            nn.init.orthogonal_(key)
            key.requires_grad = False
            self.mm_frozen_expert_key_embed.append(key)

        # light instruction mapper to keep trainable params in target range
        self.mm_instruction_proj = nn.Sequential(
            nn.Linear(768, 640),
            nn.GELU(),
            nn.Linear(640, self.embed_dim),
            nn.GELU(),
        )

        self.classifier = nn.Linear(self.embed_dim, num_classes)

    @staticmethod
    def _init_prompt(param, prompt_init):
        if prompt_init == "normal":
            nn.init.normal_(param, std=0.02)
        elif prompt_init == "othorgonal":
            shape = param.shape
            flat = param.view(shape[0], -1)
            for i in range(flat.size(0)):
                nn.init.orthogonal_(flat[i : i + 1])
            param.data = flat.view(shape)
        else:
            nn.init.uniform_(param, -0.02, 0.02)

    def _patch_embed(self, x):
        x = self.backbone.patch_embed(x)
        cls_token = self.backbone.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = self.backbone.pos_drop(x + self.backbone.pos_embed)
        return x

    def _compute_importance_loss(self, all_scores, threshold=0.1):
        scores = torch.stack(all_scores, dim=1)
        sum_scores = torch.sum(scores, dim=0)
        std_scores = torch.std(sum_scores, dim=-1)
        mean_scores = torch.mean(sum_scores, dim=-1)
        importance_loss = (std_scores / (mean_scores + 1e-6)) ** 2
        importance_loss = torch.where(
            importance_loss > threshold,
            importance_loss,
            torch.zeros_like(importance_loss),
        )
        return torch.mean(importance_loss), scores

    def _compose_prompt_tokens(self, layer_idx, dynamic_prompt, instruct_token, batch_size):
        pieces = []
        if self.use_static_prompt:
            static_prompt = self.static_prompts[layer_idx].unsqueeze(0).expand(
                batch_size, -1, -1
            )
            # === 新增：让静态提示词的长度动态跟随动态提示词一起截断 ===
            static_prompt = static_prompt[:, :dynamic_prompt.shape[1], :]
            # ==========================================================
            pieces.append(static_prompt)
        pieces.append(dynamic_prompt)
        if self.use_instruct:
            pieces.append(instruct_token)

        prompt_tok = torch.cat(pieces, dim=1)
        prompt_tok = self.prompt_dropout(self.prompt_act(prompt_tok))
        return prompt_tok

    def _run_block_single_prompt(self, block, x_tokens, prompt_tok):
        cls_tok = x_tokens[:, :1, :]
        patch_tok = x_tokens[:, 1:, :]
        x_block = torch.cat((cls_tok, prompt_tok, patch_tok), dim=1)
        x_block = block(x_block)
        prompt_len = prompt_tok.shape[1]
        x_out = torch.cat((x_block[:, :1, :], x_block[:, 1 + prompt_len :, :]), dim=1)
        return x_out

    def _run_block_attn_fuse(self, block, x_tokens, layer_idx, instruct_token, scores):
        batch_size = x_tokens.shape[0]
        per_expert_out = []
        for expert_idx in range(self.n_expert):
            expert_prompt = self.prompt_experts[layer_idx, expert_idx].unsqueeze(0).expand(
                batch_size, -1, -1
            )
            prompt_tok = self._compose_prompt_tokens(
                layer_idx,
                dynamic_prompt=expert_prompt,
                instruct_token=instruct_token,
                batch_size=batch_size,
            )
            out = self._run_block_single_prompt(block, x_tokens, prompt_tok)
            per_expert_out.append(out)

        expert_stack = torch.stack(per_expert_out, dim=1)
        blended = torch.einsum("bk,bkld->bld", scores, expert_stack)
        return blended

    def _compute_internal_route_scores(self, x_tokens, text_feature, layer_idx):
        x_pooled = x_tokens[:, 1:, :].mean(dim=1)
        moe_self_embd = self.mm_prompt_self_proj[layer_idx](x_pooled)
        moe_cross_embd = self.mm_prompt_cross_proj[layer_idx](text_feature)
        moe_joint = torch.cat([moe_self_embd, moe_cross_embd], dim=-1)
        logits = moe_joint @ self.mm_frozen_expert_key_embed[layer_idx]
        noise = torch.randn_like(logits) / (self.n_expert**2)
        scores = F.softmax(logits / self.temperature + noise, dim=-1)
        return scores

    def _forward_with_mope(
        self,
        x,
        text_feature,
        route_score=None,
        attn_fuse=False,
        internal_router=False,
    ):
        x_tokens = self._patch_embed(x)
        batch_size = x_tokens.shape[0]
        all_scores = []

        instruct_token = self.mm_instruction_proj(text_feature).unsqueeze(1)

        for layer_idx, block in enumerate(self.backbone.blocks):
            if internal_router:
                scores = self._compute_internal_route_scores(x_tokens, text_feature, layer_idx)
            else:
                if route_score is None:
                    scores = self._compute_internal_route_scores(
                        x_tokens, text_feature, layer_idx
                    )
                elif route_score.dim() == 3:
                    scores = route_score[:, layer_idx, :]
                else:
                    scores = route_score

            dynamic_prompt = torch.einsum(
                "bk,kpc->bpc", scores, self.prompt_experts[layer_idx]
            )

            # === 新增：门控截断与动态长度 (Dynamic Length) 核心逻辑 ===
            current_cls = x_tokens[:, 0, :] # 提取当前的视觉 CLS Token
            gate_input = torch.cat([current_cls, instruct_token.squeeze(1)], dim=-1)
            
            # 1. 预测保留比例 (输出 0~1 之间的值)
            keep_ratio = self.gating_network[layer_idx](gate_input) # [Batch, 1]
            
            # 2. 计算当前需要的 Prompt 长度 (向上取整，限制在 1 ~ vpt_width 之间)
            expected_length = torch.ceil(keep_ratio.mean() * self.vpt_width).int()
            expected_length = torch.clamp(expected_length, min=1, max=self.vpt_width)
            
            # 3. 物理层面切片截断！这就是能真正节省算力和显存的秘诀！
            dynamic_prompt = dynamic_prompt[:, :expected_length, :]
            
            # 4. Soft-to-Hard 梯度传递：把 keep_ratio 乘上去，让梯度能流回门控网络
            dynamic_prompt = dynamic_prompt * keep_ratio.unsqueeze(-1)
            
            # 5. 记录门控长度的值，为了后续在总 Loss 里“惩罚”它，逼迫它变短
            if 'gate_loss' not in locals():
                gate_loss = 0.0
            gate_loss += keep_ratio.mean()
            # ==========================================================

            prompt_tok = self._compose_prompt_tokens(
                layer_idx,
                dynamic_prompt=dynamic_prompt,
                instruct_token=instruct_token,
                batch_size=batch_size,
            )

            if attn_fuse:
                x_tokens = self._run_block_attn_fuse(
                    block, x_tokens, layer_idx, instruct_token, scores
                )
            else:
                x_tokens = self._run_block_single_prompt(block, x_tokens, prompt_tok)

            all_scores.append(scores)

        x_tokens = self.backbone.norm(x_tokens)
        cls_feature = x_tokens[:, 0, :]
        logits = self.classifier(cls_feature)

        imp_threshold = 0.1 if internal_router else 0.05
        importance_loss, stacked_scores = self._compute_importance_loss(
            all_scores, threshold=imp_threshold
        )
        extra_out = {
            "importance_loss": importance_loss,
            "moe_scores": stacked_scores,
            "cls": cls_feature,
            "gate_loss": gate_loss / self.depth  # <--- 新增这一行，将长度惩罚传出
        }
        return logits, cls_feature, extra_out

    def _forward_plain(self, x):
        cls_feature = self.backbone.forward_features(x)
        if cls_feature.dim() == 3:
            cls_feature = cls_feature[:, 0, :]
        logits = self.classifier(cls_feature)
        return logits, cls_feature

    def forward(self, x, return_features=False):
        logits, cls_feature = self._forward_plain(x)
        if not return_features:
            return logits
        return logits, cls_feature

    def forward_instruct(self, x, text_feature=None, return_features=False):
        if text_feature is None:
            logits, cls_feature = self._forward_plain(x)
        else:
            # equivalent to static/instruction prompting with internal routing fallback
            logits, cls_feature, _ = self._forward_with_mope(
                x,
                text_feature,
                route_score=None,
                attn_fuse=False,
                internal_router=False,
            )

        if not return_features:
            return logits
        return logits, cls_feature

    def forward_instruct_moe(
        self, x, text_feature, route_score, return_features=False, attn_fuse=False
    ):
        logits, cls_feature, _ = self._forward_with_mope(
            x,
            text_feature,
            route_score=route_score,
            attn_fuse=attn_fuse,
            internal_router=False,
        )
        extra_loss = None
        if not return_features:
            return logits, extra_loss
        return logits, cls_feature, extra_loss

    def forward_instruct_multimodal_moe(self, x, text_feature, return_features=False):
        logits, cls_feature, extra_out = self._forward_with_mope(
            x,
            text_feature,
            route_score=None,
            attn_fuse=False,
            internal_router=True,
        )
        extra_out["cls_"] = cls_feature
        if not return_features:
            return logits, extra_out
        return logits, cls_feature, extra_out



def get_vit_classifier(
    num_classes,
    backbone,
    use_vpt,
    moe_n_experts,
    prompt_length=6,
    use_static_prompt=False,
    prompt_init="uniform",
    use_instruct=True,
    d_cross=0,
    d_inter=0,
):
    del backbone
    return CLIPViT(
        vpt_width=prompt_length,
        vpt_depth=12,
        use_vpt=use_vpt,
        unfreeze=False,
        n_expert=moe_n_experts,
        num_classes=num_classes,
        use_static_prompt=use_static_prompt,
        prompt_init=prompt_init,
        use_instruct=use_instruct,
        d_cross=d_cross,
        d_inter=d_inter,
    )
