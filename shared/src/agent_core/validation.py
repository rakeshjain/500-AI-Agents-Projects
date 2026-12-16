"""
Input validation utilities for agents.
"""

from dataclasses import dataclass, field
from typing import Any, Callable
import re

from agent_core.config import get_config
from agent_core.errors import ValidationError


@dataclass
class ValidationResult:
    """Result of input validation."""

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def add_error(self, error: str) -> None:
        self.is_valid = False
        self.errors.append(error)

    def add_warning(self, warning: str) -> None:
        self.warnings.append(warning)

    def merge(self, other: "ValidationResult") -> "ValidationResult":
        """Merge another validation result into this one."""
        self.is_valid = self.is_valid and other.is_valid
        self.errors.extend(other.errors)
        self.warnings.extend(other.warnings)
        return self

    def __bool__(self) -> bool:
        return self.is_valid


def validate_input(input_data: Any, rules: dict[str, Callable[[Any], ValidationResult]]) -> ValidationResult:
    """
    Validate input against a set of rules.

    Args:
        input_data: The input to validate (typically AgentInput)
        rules: Dict mapping field names to validator functions

    Returns:
        ValidationResult with any errors/warnings
    """
    result = ValidationResult(is_valid=True)

    for field_name, validator in rules.items():
        value = getattr(input_data, field_name, None)
        field_result = validator(value)
        result.merge(field_result)

    return result


def make_string_validator(
    min_length: int = 0,
    max_length: int | None = None,
    pattern: str | None = None,
    allowed_values: list[str] | None = None,
    required: bool = True,
) -> Callable[[Any], ValidationResult]:
    """Create a string validator with common constraints."""

    def validator(value: Any) -> ValidationResult:
        result = ValidationResult(is_valid=True)

        if value is None or value == "":
            if required:
                result.add_error("Field is required")
            return result

        if not isinstance(value, str):
            result.add_error(f"Expected string, got {type(value).__name__}")
            return result

        if len(value) < min_length:
            result.add_error(f"Must be at least {min_length} characters")

        if max_length is not None and len(value) > max_length:
            result.add_error(f"Must be at most {max_length} characters")

        if pattern is not None and not re.match(pattern, value):
            result.add_error(f"Does not match required pattern: {pattern}")

        if allowed_values is not None and value not in allowed_values:
            result.add_error(f"Must be one of: {', '.join(allowed_values)}")

        return result

    return validator


def make_dict_validator(
    required_keys: list[str] | None = None,
    optional_keys: list[str] | None = None,
    value_validators: dict[str, Callable[[Any], ValidationResult]] | None = None,
) -> Callable[[Any], ValidationResult]:
    """Create a dictionary validator."""

    def validator(value: Any) -> ValidationResult:
        result = ValidationResult(is_valid=True)

        if value is None:
            result.add_error("Field is required")
            return result

        if not isinstance(value, dict):
            result.add_error(f"Expected dict, got {type(value).__name__}")
            return result

        if required_keys:
            for key in required_keys:
                if key not in value:
                    result.add_error(f"Missing required key: {key}")

        if optional_keys is not None:
            allowed = set(required_keys or []) | set(optional_keys)
            for key in value:
                if key not in allowed:
                    result.add_warning(f"Unexpected key: {key}")

        if value_validators:
            for key, val_validator in value_validators.items():
                if key in value:
                    field_result = val_validator(value[key])
                    if not field_result.is_valid:
                        for error in field_result.errors:
                            result.add_error(f"{key}: {error}")

        return result

    return validator


def validate_agent_input(input_data: Any) -> ValidationResult:
    """Validate standard AgentInput fields."""
    config = get_config()

    rules = {
        "query": make_string_validator(
            min_length=1,
            max_length=config.max_input_length,
            required=True,
        ),
        "context": make_dict_validator(),
        "metadata": make_dict_validator(),
    }

    return validate_input(input_data, rules)


def sanitize_input(text: str, max_length: int | None = None) -> str:
    """Sanitize input text for safe processing."""
    config = get_config()
    effective_max = max_length or config.max_input_length

    # Truncate
    if len(text) > effective_max:
        text = text[:effective_max] + "... [truncated]"

    # Remove null bytes
    text = text.replace("\x00", "")

    return text


# Common validators
validate_non_empty_string = make_string_validator(min_length=1, required=True)
validate_optional_string = make_string_validator(min_length=0, required=False)
validate_email = make_string_validator(pattern=r"^[^@]+@[^@]+\.[^@]+$", required=False)
validate_url = make_string_validator(pattern=r"^https?://", required=False)
validate_json_string = make_string_validator(
    pattern=r"^\s*[\{\[].*[\}\]]\s*$",
    required=False,
)