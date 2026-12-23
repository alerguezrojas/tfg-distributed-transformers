"""Closing the process group of a distributed run without aborting the process."""
import gc
import time

import torch.distributed as dist

# Time the main thread stays out of the interpreter after the last collective; gloo's threads need
# microseconds of it.
_SETTLE_S = 0.2


def close_process_group() -> None:
    """Wait for every rank, let gloo's threads finish, and destroy the group.

    gloo runs each collective in a thread of its own, and that thread is the one that releases the
    tensors of the operation, for which it needs the interpreter's lock. If the main thread reaches
    the end of the program first, Python ends the waiting thread in the middle of a C++ destructor
    and the process aborts: "terminate called without an active exception", exit code SIGABRT, with
    the training already finished and saved (issue #457; core dumps of the CI). Sleeping gives up
    the lock, so the threads are idle by the time the interpreter closes.

    The collection first: reference cycles that keep DDP or ZeRO alive would otherwise be destroyed
    at exit, with the group already gone.
    """
    gc.collect()
    dist.barrier()
    if dist.get_backend() == "gloo":
        time.sleep(_SETTLE_S)
    dist.destroy_process_group()
