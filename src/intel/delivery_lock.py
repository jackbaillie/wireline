"""The per-user lock file that serialises every write to one project list file.

Locks live in ``<tmp>/wireline-project-delivery-locks-<euid>``: a directory this user created
with mode 0700, opened without following symlinks, and refused unless this user owns it with
exactly that mode. The lock file is opened the same way and must be a regular file this user
owns. Another local user can therefore neither block filing by pre-creating the directory nor
redirect a write through a planted symlink.

Stdlib only, no relative imports and Python 3.8 compatible: ``project_delivery`` uses it locally
and embeds this source verbatim in the helper it runs on remote hosts.
"""
import hashlib
import os
import stat
import tempfile

LOCK_DIR_PREFIX = "wireline-project-delivery-locks-"
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def open_lock(canonical_path, lock_root=None):
    """An fd for ``canonical_path``'s lock file, ready for ``flock``; raises ``ValueError`` when
    the lock directory or file is not private to this user."""
    temp_fd = os.open(lock_root or tempfile.gettempdir(), _DIR_FLAGS)
    private_fd = None
    try:
        private_name = LOCK_DIR_PREFIX + str(os.geteuid())
        created = False
        try:
            os.mkdir(private_name, mode=0o700, dir_fd=temp_fd)
            created = True
        except FileExistsError:
            pass
        if created:
            os.chmod(private_name, 0o700, dir_fd=temp_fd)
        try:
            private_fd = os.open(private_name, _DIR_FLAGS, dir_fd=temp_fd)
        except OSError as exc:  # ELOOP / ENOTDIR: a symlink or file planted in its place
            raise ValueError("lock directory is not private: " + str(exc)) from None
        private_st = os.fstat(private_fd)
        if (
            not stat.S_ISDIR(private_st.st_mode)
            or private_st.st_uid != os.geteuid()
            or stat.S_IMODE(private_st.st_mode) != 0o700
        ):
            raise ValueError("lock directory is not private")
        digest = hashlib.sha256(canonical_path.encode("utf-8")).hexdigest()
        try:
            lock_fd = os.open(
                digest + ".lock",
                os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC,
                0o600,
                dir_fd=private_fd,
            )
        except OSError as exc:
            raise ValueError("lock file is unsafe: " + str(exc)) from None
        try:
            lock_st = os.fstat(lock_fd)
            if not stat.S_ISREG(lock_st.st_mode) or lock_st.st_uid != os.geteuid():
                raise ValueError("lock file is unsafe")
            os.fchmod(lock_fd, 0o600)
            return lock_fd
        except BaseException:
            os.close(lock_fd)
            raise
    finally:
        if private_fd is not None:
            os.close(private_fd)
        os.close(temp_fd)
