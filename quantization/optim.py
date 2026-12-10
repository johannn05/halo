"""AdamW for BF16 master weights with stochastic rounding, and the LR schedule.

A BF16 weight near 1.0 has a spacing of about 4e-3 to 8e-3 between adjacent
representable values. With learning rates around 1e-5, the float32 result of
an Adam update almost always rounds back to the value it started from, so
round-to-nearest silently discards the update. ``AdamWBF16`` computes each
update in float32 and writes it back with unbiased stochastic rounding: the
stored BF16 value is one of the two neighbours of the float32 result, chosen
so that its expectation equals that result. Small updates then accumulate
correctly on average.

Adam moments are kept in float32. The rounding uses dedicated generators,
one per device that holds parameters, so the noise is drawn where the
parameter lives and nothing is copied from the CPU on every step. Their
states are part of the optimizer ``state_dict``, so a resumed run reproduces
a continuous run bit for bit.
"""

from __future__ import annotations

import math
import zlib
from typing import Any, Callable, Iterable, Optional, Union

import torch
from torch import Tensor
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR

DEFAULT_LR = 1e-5
DEFAULT_BETAS = (0.9, 0.95)
DEFAULT_EPS = 1e-8
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_WARMUP_RATIO = 0.05
LR_SCHEDULE = "cosine_with_linear_warmup"

_LOW_16_BITS = 65536
_CLEAR_LOW_16 = -65536  # 0xFFFF0000 as a signed 32-bit integer
_SEED_MODULUS = 2**63


def derive_device_seed(seed: int, device: Union[str, torch.device]) -> int:
    """Seed of the rounding generator for ``device``.

    The CPU generator uses ``seed`` itself. Every other device gets ``seed``
    offset by a CRC32 of its name (``"cuda:0"``, ``"cuda:1"``, ...), so the
    streams of different devices differ and each is reproducible across
    processes. Processes that each see their own ``cuda:0`` (one per rank)
    must be given different base seeds by the caller.
    """
    key = str(device)
    if key == "cpu":
        return seed % _SEED_MODULUS
    return (seed + 1 + zlib.crc32(key.encode("utf-8"))) % _SEED_MODULUS


def stochastic_round_bf16(x_fp32: Tensor, generator: Optional[torch.Generator] = None) -> Tensor:
    """Round a float32 tensor to bfloat16 without directional bias.

    A BF16 value is a float32 whose low 16 bits are zero. Adding a uniform
    integer in ``[0, 65535]`` to the raw bit pattern and then clearing the low
    16 bits moves the magnitude up to the next BF16 value with probability
    ``low_bits / 65536`` and truncates it otherwise, so the expected result
    equals the input. The rule acts on the magnitude and is therefore
    symmetric in sign.

    Values already representable in BF16 (including ``+0.0`` and ``-0.0``)
    are returned unchanged. ``inf`` and ``nan`` pass through untouched. A
    finite value that would round up past the largest finite BF16 number is
    truncated instead of overflowing to ``inf``.

    ``generator`` makes the rounding reproducible; it may live on the CPU
    while ``x_fp32`` is on another device.
    """
    if x_fp32.dtype != torch.float32:
        raise TypeError(f"expected a float32 tensor, got {x_fp32.dtype}")
    x = x_fp32.contiguous()
    bits = x.view(torch.int32)
    noise_device = generator.device if generator is not None else x.device
    noise = torch.randint(
        0, _LOW_16_BITS, x.shape, generator=generator, dtype=torch.int32, device=noise_device
    ).to(x.device)

    rounded = ((bits + noise) & _CLEAR_LOW_16).view(torch.float32)
    truncated = (bits & _CLEAR_LOW_16).view(torch.float32)
    rounded = torch.where(torch.isfinite(rounded), rounded, truncated)
    return torch.where(torch.isfinite(x), rounded, x).to(torch.bfloat16)


class AdamWBF16(Optimizer):
    """AdamW with float32 moments and stochastically rounded BF16 write-back.

    Each step upcasts the parameter and its gradient to float32, applies
    decoupled weight decay and the bias-corrected Adam update there, and
    writes the result back: through :func:`stochastic_round_bf16` for
    bfloat16 parameters, directly for float32 parameters. On float32
    parameters the update is the standard AdamW update.

    Rounding noise comes from one ``torch.Generator`` per parameter device,
    created the first time a parameter on that device is updated and seeded
    with :func:`derive_device_seed`. ``seed`` is the base seed (default 0);
    alternatively pass a ``generator``, which is used for its own device and
    whose initial seed becomes the base seed for the others. All generator
    states and the base seed are saved and restored with the optimizer state.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = DEFAULT_LR,
        betas: tuple[float, float] = DEFAULT_BETAS,
        eps: float = DEFAULT_EPS,
        weight_decay: float = DEFAULT_WEIGHT_DECAY,
        seed: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"invalid learning rate: {lr}")
        if eps <= 0.0:
            raise ValueError(f"invalid eps: {eps}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"invalid betas: {betas}")
        if weight_decay < 0.0:
            raise ValueError(f"invalid weight_decay: {weight_decay}")
        if seed is not None and generator is not None:
            raise ValueError("pass either seed or generator, not both")
        if generator is None:
            self._seed = 0 if seed is None else int(seed)
            generator = torch.Generator()
            generator.manual_seed(derive_device_seed(self._seed, "cpu"))
        else:
            self._seed = int(generator.initial_seed())
        self._primary_device = str(generator.device)
        self._generators: dict[str, torch.Generator] = {self._primary_device: generator}
        defaults = dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @property
    def rounding_generator(self) -> torch.Generator:
        """The primary generator: the CPU one unless a generator was passed in."""
        return self._generators[self._primary_device]

    @property
    def rounding_generators(self) -> dict[str, torch.Generator]:
        """All rounding generators created so far, keyed by device name."""
        return dict(self._generators)

    def _new_generator(self, key: str) -> torch.Generator:
        try:
            generator = torch.Generator(device=key)
        except RuntimeError as error:
            raise RuntimeError(f"cannot create a rounding generator on device {key!r}") from error
        generator.manual_seed(derive_device_seed(self._seed, key))
        return generator

    def rounding_generator_for(self, device: Union[str, torch.device]) -> torch.Generator:
        """Generator used for parameters on ``device``, created on first use."""
        key = str(device)
        generator = self._generators.get(key)
        if generator is None:
            generator = self._generators[key] = self._new_generator(key)
        return generator

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], Tensor]] = None) -> Optional[Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.grad.is_sparse:
                    raise RuntimeError("AdamWBF16 does not support sparse gradients")
                if param.dtype not in (torch.bfloat16, torch.float32):
                    raise TypeError(f"AdamWBF16 supports bfloat16 and float32 parameters, got {param.dtype}")

                state = self.state[param]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(param, dtype=torch.float32)
                    state["exp_avg_sq"] = torch.zeros_like(param, dtype=torch.float32)
                state["step"] += 1
                step = state["step"]
                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]

                grad = param.grad.to(torch.float32)
                p_fp32 = param.to(torch.float32, copy=True)
                p_fp32.mul_(1.0 - lr * weight_decay)

                exp_avg.lerp_(grad, 1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                bias_correction1 = 1.0 - beta1**step
                bias_correction2 = 1.0 - beta2**step
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                p_fp32.addcdiv_(exp_avg, denom, value=-lr / bias_correction1)

                if param.dtype == torch.bfloat16:
                    generator = self.rounding_generator_for(param.device)
                    param.copy_(stochastic_round_bf16(p_fp32, generator=generator))
                else:
                    param.copy_(p_fp32)
        return loss

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["rounding_seed"] = self._seed
        state["rounding_generator_states"] = {
            key: generator.get_state().cpu().clone() for key, generator in self._generators.items()
        }
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        state_dict = dict(state_dict)
        if "rounding_generator_states" in state_dict:
            generator_states = dict(state_dict.pop("rounding_generator_states"))
        elif "rounding_generator_state" in state_dict:
            # State saved when a single CPU generator was used.
            generator_states = {"cpu": state_dict.pop("rounding_generator_state")}
        else:
            raise ValueError("optimizer state has no stochastic-rounding generator state")
        if not generator_states:
            raise ValueError("optimizer state lists no stochastic-rounding generator")
        seed = state_dict.pop("rounding_seed", None)

        # Create every generator before changing anything, so that a state
        # naming an unavailable device fails without a partial restore. Their
        # states are overwritten below, so the seed used here does not matter.
        generators = {key: self._generators.get(key) or self._new_generator(key) for key in generator_states}
        super().load_state_dict(state_dict)

        # The base class casts state tensors to the parameter dtype, which
        # would truncate the float32 moments of BF16 parameters. Restore them
        # from the saved state at full precision.
        saved_ids = [pid for group in state_dict["param_groups"] for pid in group["params"]]
        params = [param for group in self.param_groups for param in group["params"]]
        for pid, param in zip(saved_ids, params):
            saved = state_dict["state"].get(pid)
            if saved is None:
                continue
            for key in ("exp_avg", "exp_avg_sq"):
                self.state[param][key] = (
                    saved[key].detach().to(device=param.device, dtype=torch.float32).clone()
                )
        # Generators absent from the saved state had not been used yet; they
        # are dropped and recreated from the restored base seed on first use.
        for key, generator in generators.items():
            generator.set_state(generator_states[key].clone())
        if seed is not None:
            self._seed = int(seed)
        self._generators = generators
        if self._primary_device not in generators:
            self._primary_device = "cpu" if "cpu" in generators else next(iter(generators))


class CosineWarmupSchedule:
    """LR multiplier: linear warmup, then cosine decay to ``min_lr_ratio``.

    With ``s`` the number of optimizer steps already taken, the multiplier is
    ``(s + 1) / warmup_steps`` for ``s < warmup_steps`` (the first step is
    taken at a non-zero learning rate and warmup ends at exactly 1), then
    follows a half cosine from 1 down to ``min_lr_ratio`` at
    ``s = total_steps`` and stays there.

    Implemented as a callable object, not a lambda, so its parameters are
    included in ``LambdaLR.state_dict()``.
    """

    def __init__(self, total_steps: int, warmup_steps: int, min_lr_ratio: float = 0.0) -> None:
        if total_steps < 1:
            raise ValueError("total_steps must be at least 1")
        if not 0 <= warmup_steps <= total_steps:
            raise ValueError("warmup_steps must lie in [0, total_steps]")
        if not 0.0 <= min_lr_ratio <= 1.0:
            raise ValueError("min_lr_ratio must lie in [0, 1]")
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.min_lr_ratio = min_lr_ratio

    def __call__(self, step: int) -> float:
        if step < self.warmup_steps:
            return (step + 1) / self.warmup_steps
        decay_steps = max(self.total_steps - self.warmup_steps, 1)
        progress = min((step - self.warmup_steps) / decay_steps, 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine


def build_cosine_warmup_scheduler(
    optimizer: Optimizer,
    total_steps: int,
    warmup_steps: Optional[int] = None,
    warmup_ratio: float = DEFAULT_WARMUP_RATIO,
    min_lr_ratio: float = 0.0,
) -> LambdaLR:
    """Cosine schedule with linear warmup as a ``LambdaLR``.

    ``warmup_steps`` defaults to ``round(warmup_ratio * total_steps)``. Call
    ``scheduler.step()`` once after every ``optimizer.step()``.
    """
    if warmup_steps is None:
        if not 0.0 <= warmup_ratio <= 1.0:
            raise ValueError("warmup_ratio must lie in [0, 1]")
        warmup_steps = int(round(warmup_ratio * total_steps))
    return LambdaLR(optimizer, CosineWarmupSchedule(total_steps, warmup_steps, min_lr_ratio))
