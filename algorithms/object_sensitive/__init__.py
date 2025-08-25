"""
Object-Sensitive Reinforcement Learning Package

This package contains implementations of state-of-the-art Object-Sensitive RL algorithms
based on recent research papers in the field.

Author: Dinesh Saggurthi
Affiliation: IIT Madras - A.I. Club Research Team
"""

from .object_sensitive_rl import (
    ObjectDetector,
    ObjectAttention,
    ObjectAwarePolicy,
    ObjectAwareValue,
    ObjectSensitivePPOAgent
)

__all__ = [
    'ObjectDetector',
    'ObjectAttention', 
    'ObjectAwarePolicy',
    'ObjectAwareValue',
    'ObjectSensitivePPOAgent'
]
