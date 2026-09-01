"""GAN controller for lazy discriminator construction and adversarial updates.

本文件保存前面讨论的 ``GANController``。具体损失函数位于同目录的
``gan.py``；``LeCamLogitEMA`` 需要由项目中已有的实现提供。
"""

from contextlib import nullcontext
from typing import Any, Callable, Mapping

import torch
from torch import nn

from gan import _discriminator_loss, _generator_loss


class GANController:
    """在配置的 0-based epoch 懒加载所有对抗训练状态。"""

    def __init__(
        self,
        config: Mapping[str, Any],
        factory: Callable[[], nn.Module],
        *,
        device: torch.device,
    ) -> None:
        # 阶段 1/3：保存配置、判别器工厂函数和目标设备。
        # 复制 config，避免外部之后修改原字典直接影响本对象。
        self.config = dict(config)
        self.factory = factory
        self.device = device

        # 阶段 2/3：先预留状态，不立即创建判别器、优化器或 scheduler。
        # 这就是懒加载：只有到达有效 epoch 时才分配这些资源。
        self.discriminator: nn.Module | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
        self.constructed_epoch: int | None = None

        # 阶段 3/3：规范化损失名称。
        # 例如 "Hinge-G"、" hinge_g " 最终都会变成 "hinge_g"。
        self.generator_loss_type = (
            str(self.config.get("gen_loss_type", "hinge"))
            .strip()
            .lower()
            .replace("-", "_")
        )
        self.discriminator_loss_type = (
            str(self.config.get("disc_loss_type", "hinge"))
            .strip()
            .lower()
            .replace("-", "_")
        )

        # 只接受 gan.py 中支持的损失名称。
        if self.generator_loss_type not in {"hinge", "hinge_g", "ns_g_loss"}:
            raise ValueError(
                f"Unsupported GAN generator loss: {self.generator_loss_type}"
            )
        if self.discriminator_loss_type not in {"hinge", "ns_smooth"}:
            raise ValueError(
                f"Unsupported GAN discriminator loss: "
                f"{self.discriminator_loss_type}"
            )

        # discriminator_weight 优先；没有时兼容旧配置中的 generator_weight；
        # 两者都没有时默认为 1.0。
        self.discriminator_weight = float(
            self.config.get(
                "discriminator_weight",
                self.config.get("generator_weight", 1.0),
            )
        )
        if self.discriminator_weight < 0.0:
            raise ValueError("GAN discriminator weight must be non-negative")

        # LeCam 正则项的系数必须非负。
        self.lecam_weight = float(self.config.get("lecam_weight", 0.0))
        if self.lecam_weight < 0.0:
            raise ValueError("LeCam weight must be non-negative")

        # 只有配置 lecam=True 时才创建 EMA 状态。
        # LeCamLogitEMA 的实现不在当前代码片段中，需要由项目提供。
        lecam_enabled = bool(self.config.get("lecam", False))
        self.lecam = (
            LeCamLogitEMA(
                decay=float(self.config.get("lecam_decay", 0.999))
            )
            if lecam_enabled
            else None
        )

        # 保存最近一次判别器更新的损失和 logits 统计值，供日志使用。
        self.last_discriminator_loss: torch.Tensor | None = None
        self.last_discriminator_base_loss: torch.Tensor | None = None
        self.last_lecam_loss: torch.Tensor | None = None
        self.last_real_logits_mean: torch.Tensor | None = None
        self.last_real_logits_std: torch.Tensor | None = None
        self.last_fake_logits_mean: torch.Tensor | None = None
        self.last_fake_logits_std: torch.Tensor | None = None
        self.last_logit_gap: torch.Tensor | None = None

    def active(self, epoch: int) -> bool:
        # GAN 总开关关闭时，对抗训练不生效。
        if not bool(self.config.get("enabled", False)):
            return False

        # 生成器和判别器可以有不同启动 epoch。
        # 使用较小者，使任一分支需要工作时都能提前完成初始化。
        start_epoch = min(
            int(self.config.get("generator_start_epoch", 40)),
            int(self.config.get("discriminator_start_epoch", 40)),
        )
        return epoch >= start_epoch

    def ensure_initialized(self, epoch: int) -> bool:
        # 阶段 1/3：尚未进入启用阶段时不分配资源。
        if not self.active(epoch):
            return False

        # 已经创建过则直接复用，避免重复创建优化器状态。
        if self.discriminator is not None:
            return True

        # 阶段 2/3：延迟导入构建函数，创建并移动判别器。
        from vrae.training.common.optim import build_optimizer, build_scheduler

        self.discriminator = self.factory().to(self.device)

        # config["optimizer"] 必须符合 build_optimizer 的配置格式。
        self.optimizer = build_optimizer(
            self.discriminator.parameters(),
            self.config["optimizer"],
        )

        # 默认使用恒定学习率 scheduler，不进行 warmup。
        scheduler_config = self.config.get(
            "scheduler",
            {"name": "constant", "warmup_steps": 0},
        )
        self.scheduler = build_scheduler(
            self.optimizer,
            scheduler_config,
        )

        # 记录判别器第一次实际构造发生在哪个 epoch。
        self.constructed_epoch = int(epoch)
        return True

    def generator_loss(
        self,
        reconstructed: torch.Tensor,
        epoch: int,
    ) -> torch.Tensor | None:
        # 尚未到生成器对抗损失的启动 epoch 时，返回 None。
        if epoch < int(self.config.get("generator_start_epoch", 40)):
            return None

        # 确保判别器已创建；调用方必须保证 GAN 已启用。
        self.ensure_initialized(epoch)

        # DDP/DataParallel 包装器通常把真实模块放在 .module 中。
        # 取内部模块是为了直接访问其参数并控制 requires_grad。
        discriminator = getattr(
            self.discriminator,
            "module",
            self.discriminator,
        )
        parameters = list(discriminator.parameters())

        # 保存原始梯度开关，函数结束时完整恢复，避免影响外部训练状态。
        requires_grad = [
            parameter.requires_grad
            for parameter in parameters
        ]
        for parameter in parameters:
            parameter.requires_grad_(False)

        try:
            # 冻结判别器参数，但不能使用 torch.no_grad() 包住前向：
            # 仍然需要保留 reconstructed -> 判别器输出的梯度路径，
            # 这样生成器才能根据判别器反馈更新。
            logits = discriminator(reconstructed)
            return _generator_loss(
                logits,
                self.generator_loss_type,
            )
        finally:
            # 无论前向或损失计算是否报错，都恢复原始 requires_grad 状态。
            for parameter, required in zip(
                parameters,
                requires_grad,
                strict=True,
            ):
                parameter.requires_grad_(required)

    def discriminator_step(
        self,
        real: torch.Tensor,
        reconstructed: torch.Tensor,
        *,
        epoch: int,
        step: int,
        microstep: int = 0,
        accumulation_steps: int = 1,
    ) -> torch.Tensor | None:
        # 阶段 1/5：判断当前 step 是否应该训练判别器。
        if epoch < int(self.config.get("discriminator_start_epoch", 40)):
            return None

        update_interval = int(self.config.get("update_interval", 1))
        # 例如 update_interval=4 时，只在 step=0,4,8,... 更新。
        if step % update_interval:
            return None

        # microstep 必须属于 [0, accumulation_steps)。
        if not 0 <= int(microstep) < int(accumulation_steps):
            raise ValueError("Invalid discriminator accumulation microstep")

        self.ensure_initialized(epoch)

        # 梯度累积周期开始时清空旧梯度。
        if int(microstep) == 0:
            self.optimizer.zero_grad(set_to_none=True)

        # 通过一个参数获取判别器 dtype，例如 float32、float16 或 bfloat16。
        parameter = next(self.discriminator.parameters())
        discriminator_dtype = parameter.dtype

        final_microstep = (
            int(microstep) + 1 == int(accumulation_steps)
        )

        # DDP 模型的非最后一个 microstep 不同步梯度，以减少通信开销。
        no_sync = getattr(self.discriminator, "no_sync", None)
        sync_context = (
            no_sync()
            if not final_microstep and callable(no_sync)
            else nullcontext()
        )

        with sync_context:
            # 阶段 2/5：判别器前向。
            # detach() 切断到生成器的计算图，判别器更新不会反传到生成器。
            real_logits = self.discriminator(
                real.detach().to(dtype=discriminator_dtype)
            )
            fake_logits = self.discriminator(
                reconstructed.detach().to(dtype=discriminator_dtype)
            )

            # 阶段 3/5：计算基础损失和可选 LeCam 正则。
            base_loss = _discriminator_loss(
                real_logits,
                fake_logits,
                self.discriminator_loss_type,
            )

            # 创建与 logits 同设备、同 dtype 的标量 0。
            lecam_loss = real_logits.new_zeros(())
            if self.lecam is not None:
                # 更新真实/伪造 logits 的 EMA 统计。
                self.lecam.update(real_logits, fake_logits)

                # 第二次 EMA 更新后才计算正则，避免没有历史值可参考。
                if self.lecam.updates > 1:
                    lecam_loss = self.lecam_weight * self.lecam.regularization(
                        real_logits,
                        fake_logits,
                    )

            # 最终损失 = 加权基础损失 + LeCam 正则。
            loss = self.discriminator_weight * base_loss + lecam_loss

            # 阶段 4/5：记录最近一次更新的监控指标。
            # 转成 float 后再求统计量，避免半精度统计精度不足。
            real_logits_float = real_logits.detach().float()
            fake_logits_float = fake_logits.detach().float()
            self.last_discriminator_loss = loss.detach()
            self.last_discriminator_base_loss = base_loss.detach()
            self.last_lecam_loss = lecam_loss.detach()
            self.last_real_logits_mean = real_logits_float.mean()
            self.last_real_logits_std = real_logits_float.std(unbiased=False)
            self.last_fake_logits_mean = fake_logits_float.mean()
            self.last_fake_logits_std = fake_logits_float.std(unbiased=False)
            self.last_logit_gap = (
                self.last_real_logits_mean - self.last_fake_logits_mean
            )

            # 梯度累积时除以累积步数。
            # accumulation_steps=4 时，4 次 backward 的梯度之和等于平均梯度。
            (loss / int(accumulation_steps)).backward()

        # 非最后一个 microstep 只累积梯度，不更新参数。
        if not final_microstep:
            return None

        # 阶段 5/5：累积完成后才更新判别器参数和学习率。
        self.optimizer.step()
        self.scheduler.step()
        return loss.detach()

    def monitoring_metrics(self) -> dict[str, torch.Tensor]:
        """返回最近一次判别器更新，供周期性日志记录。"""
        values = {
            "discriminator": self.last_discriminator_loss,
            "discriminator_base": self.last_discriminator_base_loss,
            "discriminator_lecam": self.last_lecam_loss,
            "discriminator_real_logits_mean": self.last_real_logits_mean,
            "discriminator_real_logits_std": self.last_real_logits_std,
            "discriminator_fake_logits_mean": self.last_fake_logits_mean,
            "discriminator_fake_logits_std": self.last_fake_logits_std,
            "discriminator_logit_gap": self.last_logit_gap,
        }

        # 初始化或尚未更新时，部分指标为 None；这里只返回已有值。
        return {
            name: value
            for name, value in values.items()
            if value is not None
        }

    def loss_state_dict(self) -> dict[str, Any]:
        # 只保存损失配置和 LeCam EMA 状态。
        # 判别器权重、optimizer 和 scheduler 状态应由外层 checkpoint 保存。
        return {
            "format_version": 1,
            "generator_loss_type": self.generator_loss_type,
            "discriminator_loss_type": self.discriminator_loss_type,
            "discriminator_weight": self.discriminator_weight,
            "lecam_weight": self.lecam_weight,
            "lecam": (
                self.lecam.state_dict()
                if self.lecam is not None
                else None
            ),
        }

    def load_loss_state_dict(self, state: Mapping[str, Any]) -> None:
        # 阶段 1/3：严格检查 checkpoint 字段集合和格式版本。
        required = {
            "format_version",
            "generator_loss_type",
            "discriminator_loss_type",
            "discriminator_weight",
            "lecam_weight",
            "lecam",
        }
        if set(state) != required:
            raise ValueError(
                f"GAN loss state fields mismatch: expected={sorted(required)} "
                f"actual={sorted(state)}"
            )
        if int(state["format_version"]) != 1:
            raise ValueError("Unsupported GAN loss state format")

        # 阶段 2/3：损失类型和权重属于静态配置，恢复时必须一致。
        static_fields = {
            "generator_loss_type": self.generator_loss_type,
            "discriminator_loss_type": self.discriminator_loss_type,
            "discriminator_weight": self.discriminator_weight,
            "lecam_weight": self.lecam_weight,
        }
        mismatches = {
            key: (state[key], expected)
            for key, expected in static_fields.items()
            if state[key] != expected
        }
        if mismatches:
            raise ValueError(
                f"GAN loss configuration changed across resume: {mismatches}"
            )

        # 阶段 3/3：恢复 LeCam EMA 状态，并检查当前配置的开关一致性。
        lecam_state = state["lecam"]
        if self.lecam is None:
            if lecam_state is not None:
                raise ValueError(
                    "Checkpoint has LeCam state but current config disables LeCam"
                )
        else:
            if not isinstance(lecam_state, Mapping):
                raise ValueError(
                    "Checkpoint is missing enabled LeCam EMA state"
                )
            self.lecam.load_state_dict(lecam_state)
