"""TransferMesh - Efficient Weight Synchronization Library.

TransferMesh enables efficient model weight transfer between senders and receivers
using topology-aware communication strategies.

- Same-card transfers use IPC handles for zero-copy
- Cross-card transfers use NCCL
- Gloo for metadata and IPC handle transmission
"""

from .channel import (
    ByteStats,
    TransferMeshChannel,
    Role,
    ChannelMeta,
    create_channel,
    create_sender_channel,
    create_receiver_channel,
)
from .protocol import (
    LEGACY_PROTOCOL_VERSION,
    PROTOCOL_VERSION,
    ManifestEntry,
    MetaFrame,
    ProtocolError,
    ProtocolVersionError,
    RolloutRankReport,
    RoundControl,
    StaleAttemptError,
    SyncMode,
    TensorSpec,
    TransferMode,
    manifest_digest,
    str_to_dtype,
    supports_delta,
    validate_frame_meta,
    validate_frame_tensor_specs,
    validate_manifest_entries,
)
from .topology import (
    RankInfo,
    partition_receivers,
)
__version__ = "0.1.0"

__all__ = [
    # Channel
    "TransferMeshChannel",
    "Role",
    "ChannelMeta",
    "ByteStats",
    "create_channel",
    "create_sender_channel",
    "create_receiver_channel",
    # Protocol
    "TensorSpec",
    "MetaFrame",
    "str_to_dtype",
    "PROTOCOL_VERSION",
    "LEGACY_PROTOCOL_VERSION",
    "SyncMode",
    "TransferMode",
    "RoundControl",
    "RolloutRankReport",
    "ManifestEntry",
    "manifest_digest",
    "ProtocolError",
    "ProtocolVersionError",
    "StaleAttemptError",
    "supports_delta",
    "validate_frame_meta",
    "validate_frame_tensor_specs",
    "validate_manifest_entries",
    # Topology
    "RankInfo",
    "partition_receivers",
]