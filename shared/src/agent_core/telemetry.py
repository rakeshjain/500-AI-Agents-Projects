"""
OpenTelemetry integration for agent observability.

Provides tracing, metrics, and structured logging integration.
"""

import os
from contextlib import contextmanager
from functools import wraps
from typing import Any

from agent_core.config import get_config
from agent_core.logging import get_logger

# OpenTelemetry imports (optional)
_otel_available = False
_tracer = None
_meter = None

try:
    from opentelemetry import metrics, trace
    from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import (
        ConsoleMetricExporter,
        PeriodicExportingMetricReader,
    )
    from opentelemetry.sdk.resources import SERVICE_NAME, Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
    from opentelemetry.trace import SpanKind, Status, StatusCode
    _otel_available = True
except ImportError:
    pass


logger = get_logger(__name__)


def setup_telemetry(service_name: str | None = None) -> Any | None:
    """
    Initialize OpenTelemetry tracing and metrics.

    Args:
        service_name: Service name for telemetry (defaults to agent name from config)

    Returns:
        Tracer instance or None if OpenTelemetry not available
    """
    global _tracer, _meter

    if not _otel_available:
        logger.debug("OpenTelemetry not available, skipping telemetry setup")
        return None

    config = get_config()
    if not config.enable_telemetry:
        logger.debug("Telemetry disabled in config")
        return None

    service_name = service_name or config.default_model.replace("/", "-")

    # Create resource
    resource = Resource.create({
        SERVICE_NAME: service_name,
        "service.version": "1.0.0",
        "deployment.environment": os.getenv("ENVIRONMENT", "development"),
    })

    # Setup tracing
    trace_provider = TracerProvider(resource=resource)

    # Add OTLP exporter if endpoint configured
    if config.otlp_endpoint:
        try:
            otlp_exporter = OTLPSpanExporter(endpoint=config.otlp_endpoint)
            trace_provider.add_span_processor(BatchSpanProcessor(otlp_exporter))
            logger.info(f"OTLP trace exporter configured: {config.otlp_endpoint}")
        except Exception as e:
            logger.warning(f"Failed to configure OTLP exporter: {e}")

    # Always add console exporter for development
    trace_provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))

    trace.set_tracer_provider(trace_provider)
    _tracer = trace.get_tracer(__name__)

    # Setup metrics
    metric_reader = PeriodicExportingMetricReader(ConsoleMetricExporter())
    if config.otlp_endpoint:
        try:
            otlp_metric_exporter = OTLPMetricExporter(endpoint=config.otlp_endpoint)
            metric_reader = PeriodicExportingMetricReader(otlp_metric_exporter)
        except Exception as e:
            logger.warning(f"Failed to configure OTLP metric exporter: {e}")

    meter_provider = MeterProvider(resource=resource, metric_readers=[metric_reader])
    metrics.set_meter_provider(meter_provider)
    _meter = metrics.get_meter(__name__)

    logger.info(f"Telemetry initialized for service: {service_name}")
    return _tracer


def get_tracer() -> Any | None:
    """Get the current tracer instance."""
    return _tracer


def get_meter() -> Any | None:
    """Get the current meter instance."""
    return _meter


def trace_agent_call(agent_name: str):
    """
    Decorator to trace agent execution.

    Usage:
        @trace_agent_call("my-agent")
        def run(self, input):
            ...
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            tracer = get_tracer()
            if not tracer:
                return func(*args, **kwargs)

            with tracer.start_as_current_span(
                f"agent.{agent_name}.{func.__name__}",
                kind=SpanKind.INTERNAL,
            ) as span:
                span.set_attribute("agent.name", agent_name)
                span.set_attribute("agent.method", func.__name__)

                try:
                    result = func(*args, **kwargs)
                    span.set_status(Status(StatusCode.OK))
                    return result
                except Exception as e:
                    span.set_status(Status(StatusCode.ERROR, str(e)))
                    span.record_exception(e)
                    raise

        return wrapper
    return decorator


@contextmanager
def trace_operation(name: str, attributes: dict[str, Any] | None = None):
    """
    Context manager for tracing arbitrary operations.

    Usage:
        with trace_operation("database.query", {"table": "users"}):
            results = db.query(...)
    """
    tracer = get_tracer()
    if not tracer:
        yield None
        return

    with tracer.start_as_current_span(name, kind=SpanKind.INTERNAL) as span:
        if attributes:
            for key, value in attributes.items():
                span.set_attribute(key, value)
        try:
            yield span
            span.set_status(Status(StatusCode.OK))
        except Exception as e:
            span.set_status(Status(StatusCode.ERROR, str(e)))
            span.record_exception(e)
            raise


def record_metric(name: str, value: float, attributes: dict[str, Any] | None = None, unit: str = "1"):
    """Record a metric value."""
    meter = get_meter()
    if not meter:
        return

    # Create counter/histogram on first use
    if not hasattr(record_metric, "_instruments"):
        record_metric._instruments = {}

    key = (name, unit)
    if key not in record_metric._instruments:
        if unit in ("ms", "s", "bytes"):
            record_metric._instruments[key] = meter.create_histogram(name, unit=unit)
        else:
            record_metric._instruments[key] = meter.create_counter(name, unit=unit)

    instrument = record_metric._instruments[key]
    instrument.add(value, attributes or {})


def increment_counter(name: str, value: int = 1, attributes: dict[str, Any] | None = None):
    """Increment a counter metric."""
    record_metric(name, value, attributes, unit="1")


def record_latency(name: str, latency_ms: float, attributes: dict[str, Any] | None = None):
    """Record a latency metric in milliseconds."""
    record_metric(name, latency_ms, attributes, unit="ms")


# Convenience decorators for common patterns
def trace_llm_call(provider: str, model: str):
    """Decorator to trace LLM API calls."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            with trace_operation(
                f"llm.{provider}.call",
                {"llm.provider": provider, "llm.model": model}
            ) as span:
                result = func(*args, **kwargs)
                if span and hasattr(result, "usage_metadata"):
                    usage = result.usage_metadata
                    span.set_attribute("llm.usage.prompt_tokens", usage.get("input_tokens", 0))
                    span.set_attribute("llm.usage.completion_tokens", usage.get("output_tokens", 0))
                    span.set_attribute("llm.usage.total_tokens", usage.get("total_tokens", 0))
                return result
        return wrapper
    return decorator


def trace_tool_call(tool_name: str):
    """Decorator to trace tool/function calls."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            with trace_operation(
                f"tool.{tool_name}",
                {"tool.name": tool_name}
            ) as span:
                result = func(*args, **kwargs)
                return result
        return wrapper
    return decorator
