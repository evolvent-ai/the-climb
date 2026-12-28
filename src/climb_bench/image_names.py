"""Canonical GHCR paths and source metadata for The Climb."""


IMAGE_NAMESPACE = "ghcr.io/evolvent-ai/the-climb"
SOURCE = "org.opencontainers.image.source=https://github.com/evolvent-ai/the-climb"


def image_name(task_name: str) -> str:
    """Use the current task directory name with hyphens in the image URL."""
    return task_name.replace("_", "-")


def image_repository(task_name: str) -> str:
    return f"{IMAGE_NAMESPACE}/{image_name(task_name)}"


def source_args(tag: str) -> list[str]:
    """Mark official pushes in both the config and the OCI manifest."""
    if not tag.startswith(IMAGE_NAMESPACE + "/"):
        return []
    return ["--label", SOURCE, "--annotation", SOURCE]
