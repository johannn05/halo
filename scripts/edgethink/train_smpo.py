"""SMPO preference training of the wrapped student through Halo's own SMPO script (Prompt 20a).

    python scripts/edgethink/train_smpo.py configs/edgethink/recipes/smpo_b1_step600_smoke.yaml --dry-run-config
    python scripts/edgethink/train_smpo.py RECIPE --set 'dataset=[pairs.jsonl]' --stop-at-step 2 --smoke-metrics m.json

Halo's ``scripts/training/preference/smpo.py`` and ``SMPOTrainer``, with the same two names replaced as in
``train_sft.py``. Rows are ``{prompt, chosen, rejected}`` message lists; Halo renders each pair under the pinned
template, tokenizes it with one joint prompt boundary and truncates a completion past ``max_completion_length``. The
loss is Halo's: the margin loss on length-normalized, clipped sequence log-probs plus
``chosen_sft_ratio * chosen NLL + (1 - chosen_sft_ratio) * rejected NLL``; at ``chosen_sft_ratio: 1.0`` the rejected
completion reaches the gradient through the margin term alone.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import train_sft  # noqa: E402

SMPO_SCRIPT = "scripts/training/preference/smpo.py"
REQUIRED_SMPO = {
    **train_sft.REQUIRED_SHARED,
    "generate_eval_examples": False,  # generation during evaluation is not what a preference run measures here
}


def validate_smpo_recipe(halo: Mapping[str, Any], edge: Mapping[str, Any]) -> dict[str, Any]:
    plan = train_sft.validate_recipe(halo, edge, stage="smpo", required=REQUIRED_SMPO, script=SMPO_SCRIPT)
    set_here = ("chosen_sft_ratio", "loss_type", "beta", "target_margin")
    plan["loss"] = {key: halo[key] for key in set_here if key in halo}  # the rest are Halo's defaults
    return plan


def main(argv: Optional[Sequence[str]] = None) -> int:
    return train_sft.launcher_main(argv, validate_smpo_recipe, __doc__.splitlines()[0])


if __name__ == "__main__":
    sys.exit(main())
