"""(Lapilli, v0.18) A file's data on the disk before the file takes its name: a power cut leaves the old file or the new one, whole."""
import errno
import os

# How a disk says that it does not take the request: a network drive under Windows (EBADF, its only answer to a flush that fails), a folder
# that a virtual machine shares.
NOT_TAKEN = (errno.EBADF, errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP)


def to_disk(f) -> None:
    """Wait until what was written to `f` is on the disk. Where the disk does not take the request, the system writes it in its own time, as
    everywhere up to v0.17; another failure (a full disk, one that ends) is an error."""
    f.flush()
    try:
        os.fsync(f.fileno())
    except OSError as e:
        if e.errno not in NOT_TAKEN:
            raise
