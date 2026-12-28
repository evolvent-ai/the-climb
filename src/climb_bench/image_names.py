"""Canonical repository suffixes for newly built task images."""


def image_name(task_name: str) -> str:
    """Use the current task directory name with hyphens in the image URL."""
    return task_name.replace("_", "-")
