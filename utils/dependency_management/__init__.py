"""
Dependency management utilities for the Trading Bot System.

This package provides tools for managing dependencies, including:
- Generating requirements.txt based on imports in the code
- Merging generated requirements with existing requirements.txt
- Checking for missing dependencies

Usage:
    from utils.dependency_management.generate_requirements import generate_requirements
    generate_requirements()
"""

from .generate_requirements import generate_requirements

__all__ = ['generate_requirements']