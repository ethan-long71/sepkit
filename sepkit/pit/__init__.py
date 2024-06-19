"""置换不变训练（PIT）：置换枚举、指派求解与判据。"""

from .criterion import (
    PITResult,
    pairwise_matrix,
    reorder,
    resolve_permutation,
)
from .hungarian import hungarian
from .permutations import (
    all_permutations,
    best_permutation_bruteforce,
    score_all_permutations,
)

__all__ = [
    "resolve_permutation",
    "reorder",
    "pairwise_matrix",
    "PITResult",
    "hungarian",
    "all_permutations",
    "best_permutation_bruteforce",
    "score_all_permutations",
]
