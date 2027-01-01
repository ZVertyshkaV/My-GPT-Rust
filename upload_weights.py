"""Publish a completed checkpoint to main through Git LFS. Token stays in environment."""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
import sys


def publish(repo, checkpoint, token):
    repo, checkpoint = Path(repo).resolve(), Path(checkpoint).resolve()
    if not token:
        raise ValueError("Нет GitHub token")
    with checkpoint.open("rb") as f:
        header = f.readline(4096).split()
    if len(header) != 5 or not header[2].isdigit():
        raise ValueError("Некорректный заголовок checkpoint")
    step = int(header[2])
    with tempfile.TemporaryDirectory() as temp:
        ask = Path(temp) / "askpass.sh"
        ask.write_text('#!/bin/sh\ncase "$1" in *Username*) echo x-access-token;; *) printf "%s\\n" "$VT_GH_TOKEN";; esac\n')
        ask.chmod(0o700)
        env = dict(os.environ, GIT_ASKPASS=str(ask), GIT_TERMINAL_PROMPT="0", VT_GH_TOKEN=token)
        def git(*args):
            subprocess.run(["git", "-c", "credential.helper=", "-C", str(repo), *args],
                           env=env, check=True)
        git("lfs", "version")
        git("fetch", "origin", "refs/heads/main")
        git("switch", "--detach", "FETCH_HEAD")
        git("lfs", "install", "--local")
        dest = repo / "weights" / f"brain_step_{step}.bin"
        dest.parent.mkdir(exist_ok=True)
        if dest.exists():
            raise RuntimeError(f"{dest.name} уже существует; перезапись запрещена")
        shutil.copyfile(checkpoint, dest)
        git("add", "--", str(dest.relative_to(repo)))
        # Refuse to publish a raw large Git blob.
        pointer = subprocess.check_output(["git", "-C", str(repo), "show",
                                          ":" + dest.relative_to(repo).as_posix()], env=env)
        if not pointer.startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise RuntimeError("Git LFS не создал указатель")
        git("-c", "user.name=Vertyshka Colab", "-c", "user.email=colab@users.noreply.github.com",
            "commit", "-m", f"Publish checkpoint at step {step}")
        git("push", "origin", "HEAD:refs/heads/main")
        return dest.name


if __name__ == "__main__":
    print(publish(sys.argv[1], sys.argv[2], os.environ.get("VT_GH_TOKEN", "")))
