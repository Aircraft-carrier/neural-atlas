"""Adversarial-training losses and distributed logit statistics.

这些函数只处理 GAN 的对抗训练目标；它们不包含具体的医学数据或模型结构。
"""

import torch
import torch.distributed as dist
import torch.nn.functional as F


def hinge_discriminator_loss(
    real_logits: torch.Tensor,
    fake_logits: torch.Tensor,
) -> torch.Tensor:
    """Compute the hinge loss for a discriminator.

    ``real_logits`` 和 ``fake_logits`` 是判别器的原始输出，通常形状为
    ``[B]``、``[B, 1]`` 或 ``[B, ...]``，不能先经过 sigmoid。
    """
    # 阶段 1/2：分别计算真实样本和伪造样本的间隔损失。
    # 真实样本希望 real_logits >= 1；伪造样本希望 fake_logits <= -1。
    # 超过对应间隔后，F.relu 的结果就是 0，不再继续惩罚。
    real_loss = F.relu(1.0 - real_logits).mean()
    fake_loss = F.relu(1.0 + fake_logits).mean()

    # 阶段 2/2：两类样本损失取平均，输出一个标量张量。
    return 0.5 * (
        real_loss
        + fake_loss
    )


def hinge_generator_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    """Compute the hinge loss for a generator."""
    # 生成器最小化 -mean(fake_logits)，等价于推动判别器
    # 对伪造样本输出更大的 logit，使其更像真实样本。
    return -fake_logits.mean()


def non_saturating_generator_loss(
    fake_logits: torch.Tensor,
) -> torch.Tensor:
    """Compute the non-saturating loss for a generator."""
    # logsigmoid(x) = log(sigmoid(x))，数值上比先 sigmoid 再 log 更稳定。
    # 最小化该损失会推动 fake_logits 变大。
    return -F.logsigmoid(fake_logits).mean()


def smooth_non_saturating_discriminator_loss(
    real_logits: torch.Tensor,
    fake_logits: torch.Tensor,
) -> torch.Tensor:
    """Compute BCE discriminator loss with randomized soft labels."""
    # 阶段 1/2：构造随机软标签。
    # real_target 的范围为 [0.7, 1.0]，而不是固定标签 1。
    real_target = (
        1.0 - torch.randn_like(real_logits).abs() * 0.15
    ).clamp_min(0.7)

    # fake_target 的范围为 [0.0, 0.3]，而不是固定标签 0。
    fake_target = (
        torch.randn_like(fake_logits).abs() * 0.15
    ).clamp_max(0.3)

    # 阶段 2/2：直接把 logits 交给 BCEWithLogitsLoss。
    # 该函数内部完成 sigmoid 和 BCE，并使用稳定的数值实现。
    # 这里两项是相加，不像 hinge 判别器损失那样乘 0.5。
    return F.binary_cross_entropy_with_logits(
        real_logits,
        real_target,
    ) + F.binary_cross_entropy_with_logits(
        fake_logits,
        fake_target,
    )


def _generator_loss(
    logits: torch.Tensor,
    loss_type: str,
) -> torch.Tensor:
    """Dispatch to the configured generator loss."""
    # 统一配置字符串：例如 "Hinge-G" -> "hinge_g"。
    normalized = (
        str(loss_type)
        .strip()
        .lower()
        .replace("-", "_")
    )
    if normalized in {"hinge", "hinge_g"}:
        # "hinge" 和 "hinge_g" 都表示 Hinge 生成器损失。
        return hinge_generator_loss(logits)
    if normalized == "ns_g_loss":
        # "ns_g_loss" 表示非饱和生成器损失。
        return non_saturating_generator_loss(logits)

    # 不对未知名称静默回退，尽早暴露配置错误。
    raise ValueError(f"Unsupported GAN generator loss: {loss_type}")


def _discriminator_loss(
    real_logits: torch.Tensor,
    fake_logits: torch.Tensor,
    loss_type: str,
) -> torch.Tensor:
    """Dispatch to the configured discriminator loss."""
    # 和生成器一样，先规范化损失名称。
    normalized = (
        str(loss_type)
        .strip()
        .lower()
        .replace("-", "_")
    )
    if normalized == "hinge":
        # 标准 Hinge 判别器损失。
        return hinge_discriminator_loss(real_logits, fake_logits)
    if normalized == "ns_smooth":
        # 带随机软标签的非饱和 BCE 判别器损失。
        return smooth_non_saturating_discriminator_loss(
            real_logits,
            fake_logits,
        )
    raise ValueError(f"Unsupported GAN discriminator loss: {loss_type}")


def _distributed_logit_means(
    real_logits: torch.Tensor,
    fake_logits: torch.Tensor,
) -> tuple[float, float]:
    """Return global real and fake logit means across distributed workers."""
    # 阶段 1/3：在当前进程计算总和与元素个数。
    # statistics 的形状为 [4]：
    # [真实 logits 总和、伪造 logits 总和、真实元素数、伪造元素数]。
    # detach() 切断梯度；double() 使用 float64 累加以减少求和误差。
    statistics = torch.stack(
        (
            real_logits.detach().double().sum(),
            fake_logits.detach().double().sum(),
            real_logits.new_tensor(
                real_logits.numel(),
                dtype=torch.float64,
            ),
            fake_logits.new_tensor(
                fake_logits.numel(),
                dtype=torch.float64,
            ),
        )
    )

    # 阶段 2/3：多卡训练时汇总所有进程的数据。
    # all_reduce(SUM) 后，每张卡上的 statistics 都是全局总和。
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(statistics, op=dist.ReduceOp.SUM)

    # 防止空 logits 导致除以 0。
    # 某张卡本地为空并不一定报错，只要全局元素数仍大于 0。
    if (
        float(statistics[2]) <= 0.0
        or float(statistics[3]) <= 0.0
    ):
        raise ValueError("LeCam EMA cannot update from empty logits")

    # 阶段 3/3：总和 / 总数量得到全局均值，再转为 Python float。
    # 例如两张卡分别有 2 个和 6 个元素时，应按 8 个元素整体求均值，
    # 不能简单地平均两张卡的局部均值。
    return (
        float((statistics[0] / statistics[2]).item()),
        float((statistics[1] / statistics[3]).item()),
    )


def main() -> None:
    """展示如何在 GAN 训练循环中使用本文件的损失函数（伪代码）。"""
    # 下面的代码是使用流程示意，不会假设项目中的具体模型接口。
    # 需要把 Generator、Discriminator、real_batch 等替换成实际对象。

    # generator = Generator(...).to(device)
    # discriminator = Discriminator(...).to(device)
    # generator_optimizer = torch.optim.Adam(generator.parameters(), lr=...)
    # discriminator_optimizer = torch.optim.Adam(
    #     discriminator.parameters(), lr=...
    # )

    # for epoch in range(num_epochs):
    #     for real_batch in dataloader:
    #         real_batch = real_batch.to(device)

    #         # 阶段 1：更新生成器。
    #         # 生成器产生伪造样本；此处不更新判别器参数。
    #         for parameter in discriminator.parameters():
    #             parameter.requires_grad_(False)
    #         reconstructed = generator(real_batch)
    #         fake_logits_for_g = discriminator(reconstructed)
    #         generator_loss = _generator_loss(
    #             fake_logits_for_g,
    #             loss_type="hinge_g",  # 或 "ns_g_loss"
    #         )
    #         generator_optimizer.zero_grad()
    #         generator_loss.backward()
    #         generator_optimizer.step()

    #         # 计算完生成器损失后恢复判别器参数的梯度开关，
    #         # 否则下面的判别器更新不会累积判别器梯度。
    #         for parameter in discriminator.parameters():
    #             parameter.requires_grad_(True)

    #         # 阶段 2：更新判别器。
    #         # detach() 很重要：判别器更新不应反传到生成器。
    #         with torch.no_grad():
    #             reconstructed = generator(real_batch)
    #         real_logits = discriminator(real_batch)
    #         fake_logits = discriminator(reconstructed.detach())
    #         discriminator_loss = _discriminator_loss(
    #             real_logits,
    #             fake_logits,
    #             loss_type="hinge",  # 或 "ns_smooth"
    #         )
    #         discriminator_optimizer.zero_grad()
    #         discriminator_loss.backward()
    #         discriminator_optimizer.step()

    #         # 阶段 3：记录指标；分布式训练时可计算全局 logits 均值。
    #         real_mean, fake_mean = _distributed_logit_means(
    #             real_logits,
    #             fake_logits,
    #         )
    #         print(
    #             f"G={generator_loss.item():.4f}, "
    #             f"D={discriminator_loss.item():.4f}, "
    #             f"real_mean={real_mean:.4f}, "
    #             f"fake_mean={fake_mean:.4f}"
    #         )

    pass


if __name__ == "__main__":
    main()
