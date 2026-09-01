class GradientAccumulator:
    """Tracks microsteps while keeping every checkpoint on an update boundary."""

    def __init__(self, steps: int) -> None:
        if int(steps) <= 0:
            raise ValueError("gradient accumulation steps must be positive")
        self.steps = int(steps)
        self.microstep = 0

    @property
    def is_first_microstep(self) -> bool:
        return self.microstep == 0

    @property
    def will_step(self) -> bool:
        return self.microstep + 1 == self.steps

    def sync_context(self, model: nn.Module):
        no_sync = getattr(model, "no_sync", None)
        if not self.will_step and callable(no_sync):
            return no_sync()
        return nullcontext()

    def backward(self, loss: torch.Tensor, scaler: Any = None) -> None:
        scaled_loss = loss / self.steps
        if scaler is None:
            scaled_loss.backward()
        else:
            scaler.scale(scaled_loss).backward()

    def advance(self) -> bool:
        boundary = self.will_step
        self.microstep = 0 if boundary else self.microstep + 1
        return boundary

    def load_data_state(self, data_state: dict[str, Any]) -> None:
        microstep = int(data_state.get("gradient_accumulation_microstep", 0))
        if microstep != 0:
            raise ValueError(
                "Checkpoint is inside a gradient accumulation window but contains no "
                "parameter-gradient state; exact resume requires a boundary checkpoint"
            )
        self.microstep = 0

    def require_boundary(self) -> None:
        if self.microstep != 0:
            raise RuntimeError("Checkpointing is only allowed at an optimizer-step boundary")

# accumulator = GradientAccumulator(steps=3)

# for batch in dataloader:
#     with accumulator.sync_context(model):
#         loss = model_loss(batch)
#         accumulator.backward(loss, scaler)

#     # 返回 True 时，当前累积窗口已经完成
#     if accumulator.advance():
#         if scaler is None:
#             optimizer.step()
#         else:
#             scaler.step(optimizer)
#             scaler.update()

#         optimizer.zero_grad()

#     # 保存前检查是否位于边界
#     accumulator.require_boundary()
#     save_checkpoint_if_needed()