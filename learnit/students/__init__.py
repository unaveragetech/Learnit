"""Student implementations behind a common interface."""

from .base import Student, StudentProfile
from .numpy_student import NumpyStudent, default_students

__all__ = ["Student", "StudentProfile", "NumpyStudent", "default_students"]
