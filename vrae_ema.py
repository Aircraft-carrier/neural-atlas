from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn


class ExponentialMovingAverage:
    """Maintain an exponential moving average of a model's floating-point state."""

    def __init__(self, model: nn.Module, decay: float = 0.9999) -> None:
        # Stage 1/3: validate the decay factor.
        if not 0.0 <= decay < 1.0:
            raise ValueError("EMA decay must be in [0, 1)")

        self.decay = float(decay)

        # Record how many EMA updates have been performed.
        # This value is not used for bias correction; it is kept for logging
        # and checkpointing.
        self.num_updates = 0

        # Stage 2/3: collect the complete model state.
        #
        # model.state_dict() contains more than Parameters. It also contains
        # persistent buffers, such as:
        #   BatchNorm.running_mean
        #   BatchNorm.running_var
        #   BatchNorm.num_batches_tracked
        #
        # Stage 3/3: copy all floating-point state into an independent EMA
        # snapshot. Integer buffers (for example,
        # BatchNorm.num_batches_tracked) are excluded because they are not
        # continuous values suitable for linear interpolation.
        self.shadow: dict[str, torch.Tensor] = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
            if torch.is_floating_point(value)
        }

        # detach():
        #   Separates EMA tensors completely from the autograd graph.
        #
        # clone():
        #   Creates independent storage. Without clone, shadow could share
        #   storage with the model state and change along with the model,
        #   defeating the purpose of a historical average.
        #
        # Example:
        #   model.weight = tensor([1.0, 2.0])
        #   shadow["weight"] is an independent tensor([1.0, 2.0])

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Blend the current model state into the EMA state."""
        # Stage 1/3: collect the model state after the latest update.
        current = model.state_dict()

        # The structure of grouped is:
        #
        # {
        #   (device, dtype): (
        #       [EMA tensor 1, EMA tensor 2, ...],
        #       [current tensor 1, current tensor 2, ...],
        #   )
        # }
        #
        # For example:
        #   (cuda:0, float32) -> all CUDA float32 parameters
        #   (cuda:0, bfloat16) -> all CUDA bfloat16 parameters
        grouped: dict[
            tuple[torch.device, torch.dtype],
            tuple[list[torch.Tensor], list[torch.Tensor]],
        ] = {}

        # Stage 2/3: match each EMA value with the corresponding model state.
        for name, average in self.shadow.items():
            if name not in current:
                raise KeyError(f"EMA model is missing state key: {name}")

            value = current[name]
            if value.shape != average.shape:
                raise ValueError(
                    f"EMA state shape mismatch for {name}: "
                    f"{tuple(value.shape)} vs {tuple(average.shape)}"
                )

            # current[name] may be on a different device or use a different
            # dtype from average. Detach it, then convert it to the EMA
            # tensor's device and dtype.
            value = value.detach().to(
                device=average.device,
                dtype=average.dtype,
            )

            # Group by device and dtype so foreach operations can be batched.
            averages, values = grouped.setdefault(
                (average.device, average.dtype),
                ([], []),
            )
            averages.append(average)
            values.append(value)

        # Stage 3/3: perform the in-place linear interpolation in batches.
        for averages, values in grouped.values():
            torch._foreach_lerp_(averages, values, 1.0 - self.decay)

            # lerp computes:
            #
            # average_new
            #   = average_old
            #     + (1 - decay) * (value - average_old)
            #
            #   = decay * average_old + (1 - decay) * value
            #
            # Example:
            #   decay      = 0.9
            #   average    = 10
            #   value      = 14
            #   average_new = 10 + 0.1 * (14 - 10) = 10.4

        self.num_updates += 1

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        """Copy the EMA state into the model, preserving target dtype/device."""
        # Stage 1/3: obtain the target model state.
        state = model.state_dict()

        # Stage 2/3: iterate over all EMA values and convert each one to the
        # target tensor's device and dtype.
        for name, average in self.shadow.items():
            target = state[name]
            target.copy_(average.to(device=target.device, dtype=target.dtype))

            # state_dict tensors share storage with model parameters/buffers,
            # so model.load_state_dict() is unnecessary here. copy_ directly
            # changes the values used by the model.

    @contextmanager
    def average_parameters(self, model: nn.Module) -> Iterator[None]:
        """Temporarily use EMA values and restore the model afterwards."""
        """
        Before entering: the model uses its normal training parameters.

        with ema.average_parameters(model):
            # After entering: the model temporarily uses EMA parameters.
            model.eval()
            with torch.no_grad():
                prediction = model(input)

        After leaving: the normal training parameters are restored.
        """
        # Stage 1/3: back up the model's current training parameters.
        state = model.state_dict()
        missing = self.shadow.keys() - state.keys()
        if missing:
            raise KeyError(
                "EMA model keys do not match the target model: "
                f"missing {sorted(missing)}"
            )

        backup = {
            name: state[name].detach().clone()
            for name in self.shadow
        }

        try:
            # Stage 2/3: temporarily replace the model values with EMA values.
            self.copy_to(model)
            yield
        finally:
            # Stage 3/3: restore the training parameters whether the block
            # exits normally or raises an exception.
            with torch.no_grad():
                for name, value in backup.items():
                    state[name].copy_(value)

    def state_dict(self) -> dict[str, Any]:
        """Return a detached snapshot suitable for checkpointing."""
        # Export the EMA state. Clone shadow values so the saved checkpoint is
        # not modified by a later in-place update.
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": {
                name: value.detach().clone()
                for name, value in self.shadow.items()
            },
        }

    @torch.no_grad()
    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Load EMA values while keeping the current tensor storage intact."""
        # Stage 1/3: validate the configuration and model structure.
        # The current decay must exactly match the checkpoint decay.
        if float(state["decay"]) != self.decay:
            raise ValueError(
                f"EMA decay mismatch: {state['decay']} vs {self.decay}"
            )

        # Stage 2/3: verify that shadow is a Mapping with exactly the same
        # keys; no keys may be missing or extra.
        shadow = state["shadow"]
        if not isinstance(shadow, Mapping) or set(shadow) != set(self.shadow):
            raise ValueError("EMA state keys do not match the model")

        # Stage 3/3: validate and copy each EMA tensor.
        for name, value in shadow.items():
            target = self.shadow[name]
            if not torch.is_tensor(value) or value.shape != target.shape:
                raise ValueError(f"Invalid EMA tensor: {name}")

            # Copy in place so the current self.shadow device and dtype remain
            # unchanged.
            target.copy_(value)

        self.num_updates = int(state["num_updates"])


def main() -> None:
    """Reference integration pattern for using EMA during training."""

    # Stage 1/3: create EMA after model initialization.
    #
    # ema = ExponentialMovingAverage(
    #     trainable,
    #     decay=float(
    #         config["training"]["ema"]["decay"]
    #     ),
    # )
    #
    # for batch in loader:
    #     # Normal forward and backward pass.
    #     result = graph(video)
    #     total, metrics = loss_module(
    #         result["recon"],
    #         video,
    #     )
    #     total.backward()
    #
    #     # The training parameters have been updated after a successful
    #     # optimizer step.
    #     if not optimizer_step(
    #         optimizer,
    #         scaler=scaler,
    #     ):
    #         # If fp16 overflow skips the optimizer update, EMA should not be
    #         # updated either.
    #         continue
    #
    #     scheduler.step()
    #
    #     # Stage 2/3: incorporate the updated model parameters into EMA.
    #     ema.update(trainable)
    #
    #     step += 1
    #
    #     # Stage 3/3: temporarily use EMA parameters for sampling.
    #     if step % sample_interval == 0:
    #         model.eval()
    #
    #         with (
    #             ema.average_parameters(trainable),
    #             torch.no_grad(),
    #             precision.autocast(),
    #         ):
    #             reconstructed = model(
    #                 fixed_video.to(context.device)
    #             )["recon"]
    #
    #         # Leaving the context restores the normal training parameters.
    pass


if __name__ == "__main__":
    main()
