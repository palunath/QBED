"""Matrix analysis, method metadata, and compatibility assessment."""

from qbed.discovery.matrix_analyzer import (
    CoefficientDistribution,
    MatrixAnalysisConfig,
    MatrixProperties,
    MethodAssessment,
    analyze_matrix,
    assess_methods,
)
from qbed.discovery.method_registry import (
    METHODS,
    METHODS_BY_ID,
    MethodSpec,
    MethodStatus,
    get_method,
)
from qbed.discovery.strategy_selector import StrategyAssessment, select_strategies

__all__ = [
    "CoefficientDistribution",
    "METHODS",
    "METHODS_BY_ID",
    "MatrixAnalysisConfig",
    "MatrixProperties",
    "MethodAssessment",
    "MethodSpec",
    "MethodStatus",
    "StrategyAssessment",
    "analyze_matrix",
    "assess_methods",
    "get_method",
    "select_strategies",
]
