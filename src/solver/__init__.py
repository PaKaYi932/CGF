"""by lyuwenyu
"""
# Modified for CGF (2026) -- see NOTICE.

from .solver import BaseSolver
from .det_solver import DetSolver


from typing import Dict 

TASKS :Dict[str, BaseSolver] = {
    'detection': DetSolver,
}