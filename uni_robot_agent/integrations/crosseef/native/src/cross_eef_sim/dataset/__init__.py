"""Dataset I/O helpers (HDF5 / metadata) aligned with ManiSkill-style layouts."""

from cross_eef_sim.dataset.trajectory_hdf5 import (
    SCHEMA_VERSION,
    build_metadata_document,
    intrinsic_cv_from_fovy_vertical,
    load_actions_array,
    metadata_json_path,
    resolve_trajectory_group,
    write_metadata_json,
    write_trajectory_hdf5,
)

__all__ = [
    "SCHEMA_VERSION",
    "build_metadata_document",
    "intrinsic_cv_from_fovy_vertical",
    "load_actions_array",
    "metadata_json_path",
    "resolve_trajectory_group",
    "write_metadata_json",
    "write_trajectory_hdf5",
]
