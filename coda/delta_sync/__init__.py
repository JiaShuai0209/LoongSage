"""Delta weight synchronization core (sender-side planning and reorder).

Known limitation for mode C: while the run is active, external processes must
not call SGLang's weight-update HTTP endpoints directly; coda cannot detect
such out-of-band weight writes and they invalidate the receiver baseline.
"""

from coda.delta_sync.types import FullSendReason, TensorEncoding

__all__ = ["FullSendReason", "TensorEncoding"]
