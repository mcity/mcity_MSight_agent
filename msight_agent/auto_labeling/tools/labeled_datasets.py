"""Labels are imported under a temporary name and published only if non-empty; an earlier
<dataset>_labeled is kept under a dated name."""
import time
import uuid
from typing import Optional

import fiftyone as fo


def staging_name(labeled_name: str) -> str:
    return f"__import_{labeled_name}_{uuid.uuid4().hex[:8]}"


def publish_labeled(dataset: fo.Dataset, labeled_name: str) -> Optional[str]:
    """Give `dataset` the name `labeled_name` and make it persistent. Returns the dated name
    an existing dataset of that name was kept under, if there was one."""
    kept = None
    if labeled_name in fo.list_datasets():
        kept = f"{labeled_name}_{time.strftime('%Y%m%d_%H%M%S')}"
        fo.load_dataset(labeled_name).name = kept
    dataset.name = labeled_name
    dataset.persistent = True
    return kept


def kept_note(kept: Optional[str]) -> str:
    return f"\nThe previous import was kept as '{kept}'." if kept else ""
