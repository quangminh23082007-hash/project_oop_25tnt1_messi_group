"""Run independent model training jobs on isolated GPUs.

Each child sees one GPU as cuda:0. This schedules two distinct models at once;
it does not turn an individual model into a distributed training job. Review
encoding can use both GPUs in a separate stage before this queue starts.
"""
from __future__ import annotations

import copy
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
import math
from numbers import Integral, Real
import os
from pathlib import Path
import re
import subprocess
import time


@dataclass(frozen=True)
class Job:
    name: str
    command: list[str] | tuple[str, ...]
    log_file: Path


class GPUJobError(RuntimeError):
    """A training job/scheduler failed; statuses retain all available evidence."""
    def __init__(self, message, statuses):
        super().__init__(message)
        self.statuses = copy.deepcopy(statuses)


def _checked_tokens(tokens):
    if isinstance(tokens, (str, bytes)):
        raise ValueError('gpu_tokens must be a collection of individual GPU tokens')
    tokens = tuple(tokens)
    # Numeric aliases such as 0 and 00 must never allocate the same GPU twice.
    tokens = tuple(str(int(t)) if isinstance(t, str) and t.isascii() and t.isdecimal() else t
                   for t in tokens)
    pattern = r'(?:[0-9]+|GPU-[A-Za-z0-9-]+|MIG-[A-Za-z0-9/_-]+)'
    if (not tokens or any(not isinstance(t, str) or re.fullmatch(pattern, t) is None for t in tokens)
            or len(set(tokens)) != len(tokens)):
        raise ValueError('GPU tokens must be unique numeric IDs or CUDA GPU/MIG UUIDs')
    return tokens


def resolve_gpu_tokens(gpu_count=2, visible_mask=None):
    """Map logical devices to parent-visible physical tokens, without importing Torch.

    gpu_count is the number of slots requested. The caller separately verifies
    CUDA availability/device count. An explicit empty mask means no visible GPU.
    """
    if isinstance(gpu_count, bool) or not isinstance(gpu_count, Integral) or gpu_count <= 0:
        raise ValueError('gpu_count must be a positive integer')
    mask = os.environ.get('CUDA_VISIBLE_DEVICES') if visible_mask is None else visible_mask
    if mask is None:
        return tuple(str(i) for i in range(int(gpu_count)))
    if not isinstance(mask, str):
        raise ValueError('visible_mask must be a CUDA_VISIBLE_DEVICES string or None')
    tokens = _checked_tokens(tuple(part.strip() for part in mask.split(',')))
    if len(tokens) < gpu_count:
        raise ValueError(f'Requested {gpu_count} GPU slots, but the visible mask provides {len(tokens)}')
    return tokens[:int(gpu_count)]


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _validated_jobs(jobs):
    jobs = tuple(jobs)
    names, logs, checked = set(), set(), []
    for job in jobs:
        if not isinstance(job, Job):
            raise ValueError('Every training job must be a Job instance')
        if not isinstance(job.name, str) or not job.name.strip() or job.name in names:
            raise ValueError('Job names must be unique nonempty strings')
        if (not isinstance(job.command, (list, tuple)) or not job.command
                or any(not isinstance(arg, str) or not arg or '\x00' in arg for arg in job.command)):
            raise ValueError('Job commands must be nonempty argument lists without NUL bytes')
        log = Path(job.log_file).expanduser().resolve()
        if log in logs or log.exists():
            raise ValueError(f'Each job requires a new distinct log path: {log}')
        for parent in log.parents:
            if parent.exists():
                if not parent.is_dir():
                    raise ValueError(f'Log parent is not a directory: {parent}')
                break
        names.add(job.name); logs.add(log)
        checked.append(Job(job.name, tuple(job.command), log))
    return checked


def run_gpu_jobs(jobs, gpu_tokens=('0', '1'), *, poll_interval=.5,
                 threads_per_job=1, on_status=None):
    """Run a FIFO job queue, with at most one owned child per GPU token.

    on_status receives a deep-copied *complete list* in submission order on
    transitions. Child output is retained in new files, with a bounded live tail
    printed to the parent. No shell command strings, PIPE buffers or global
    process termination are used. Failure/interrupt stops only owned children.
    """
    jobs = _validated_jobs(jobs)
    tokens = _checked_tokens(gpu_tokens)
    if (isinstance(poll_interval, bool) or not isinstance(poll_interval, Real)
            or not math.isfinite(poll_interval) or poll_interval <= 0):
        raise ValueError('poll_interval must be finite and positive')
    if isinstance(threads_per_job, bool) or not isinstance(threads_per_job, Integral) or threads_per_job <= 0:
        raise ValueError('threads_per_job must be a positive integer')
    if on_status is not None and not callable(on_status):
        raise ValueError('on_status must be callable or None')
    statuses = [dict(name=j.name, command=list(j.command), log_file=str(j.log_file),
                     status='queued', gpu_token=None, pid=None, returncode=None,
                     started_at=None, finished_at=None, started_seconds=None,
                     finished_seconds=None, duration_seconds=None, error=None, cleanup_error=None)
                for j in jobs]
    pending = list(range(len(jobs)))
    running = {}

    def notify():
        if on_status is not None:
            on_status(copy.deepcopy(statuses))

    def finish(index, state, code=None, error=None):
        row = statuses[index]
        row.update(status=state, returncode=code, finished_at=_utc_now(),
                   finished_seconds=time.monotonic(), error=error)
        if row['started_seconds'] is not None:
            row['duration_seconds'] = row['finished_seconds'] - row['started_seconds']

    def tail(entry):
        reader = entry['reader']
        size = os.fstat(reader.fileno()).st_size
        unread = size-reader.tell()
        if unread <= 0:
            return
        if unread > 8192:
            reader.seek(size-8192)
            print(f"[{jobs[entry['index']].name}] Earlier output retained in its log file.", flush=True)
        contents = reader.read(8192)
        if contents:
            label = jobs[entry['index']].name
            for line in contents.decode('utf-8', errors='replace').splitlines():
                print(f'[{label}] {line}', flush=True)

    def close_entry(entry):
        # Every close must be attempted even when the tail or another close
        # fails (in particular, do not leave the writer locked on Windows).
        with ExitStack() as closing:
            closing.callback(entry['writer'].close)
            closing.callback(entry['reader'].close)
            tail(entry)

    def stop_child(process):
        """Stop and reap one owned child, retaining cleanup failures as evidence."""
        errors = []
        if process.poll() is None:
            try:
                process.terminate()
            except OSError as error:
                errors.append(f'terminate: {error}')
        try:
            code = process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
            except OSError as error:
                errors.append(f'kill: {error}')
            try:
                code = process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired) as error:
                errors.append(f'wait: {error}')
                code = process.poll()
        except OSError as error:
            errors.append(f'wait: {error}')
            code = process.poll()
        if code is None:
            errors.append(f'Could not confirm owned child {process.pid} stopped')
        # A racing exit can make terminate/kill fail even though wait succeeds.
        # Retain those diagnostics rather than silently discarding them.
        return code, '; '.join(errors) or None

    def cancel_owned(reason):
        # These handles are exclusively processes created by this function.
        # A racing exit or log/console failure must not prevent other cleanup.
        for entry in running.values():
            if entry['process'].poll() is None:
                try:
                    entry['process'].terminate()
                except OSError:
                    pass  # Reap an already-exiting child, or escalate below.
        for entry in running.values():
            process = entry['process']
            code, cleanup_error = stop_child(process)
            finish(entry['index'], 'cancelled', code, reason)
            try:
                close_entry(entry)
            except (OSError, ValueError) as error:
                cleanup_error = cleanup_error or f'Log/console cleanup failed: {error}'
            statuses[entry['index']]['cleanup_error'] = cleanup_error
        running.clear()
        for index in pending:
            finish(index, 'cancelled', error=reason)
        pending.clear()

    try:
        notify()
        while pending or running:
            failed = None
            for token, entry in list(running.items()):
                tail(entry)
                code = entry['process'].poll()
                if code is None:
                    continue
                entry['process'].wait()
                index = entry['index']
                finish(index, 'completed' if code == 0 else 'failed', code)
                close_entry(entry)
                del running[token]
                print(f'[{jobs[index].name}] {statuses[index]["status"]}; GPU {token}; exit {code}', flush=True)
                notify()
                if code != 0:
                    failed = index
            if failed is not None:
                job = jobs[failed]
                raise GPUJobError(f'Training job {job.name} failed; inspect {job.log_file}', statuses)
            for token in tokens:
                if not pending:
                    break
                if token in running:
                    continue
                index = pending.pop(0)
                job, row = jobs[index], statuses[index]
                row.update(gpu_token=token, started_at=_utc_now(), started_seconds=time.monotonic())
                writer = reader = process = None
                try:
                    job.log_file.parent.mkdir(parents=True, exist_ok=True)
                    writer = job.log_file.open('xb')
                    environment = os.environ.copy()
                    environment.update(CUDA_VISIBLE_DEVICES=token,
                        OMP_NUM_THREADS=str(threads_per_job), MKL_NUM_THREADS=str(threads_per_job),
                        OPENBLAS_NUM_THREADS=str(threads_per_job), NUMEXPR_NUM_THREADS=str(threads_per_job),
                        PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8')
                    process = subprocess.Popen(list(job.command), stdout=writer,
                                               stderr=subprocess.STDOUT, env=environment)
                    # Popen has duplicated stdout for the child. The parent
                    # never writes to it, so do not retain its extra file handle.
                    writer.close()
                    reader = job.log_file.open('rb')
                except BaseException as error:
                    cleanup_errors = []
                    if process is not None:
                        _, cleanup_error = stop_child(process)
                        if cleanup_error:
                            cleanup_errors.append(cleanup_error)
                    for stream in (reader, writer):
                        if stream is not None:
                            try:
                                stream.close()
                            except (OSError, ValueError) as close_error:
                                cleanup_errors.append(f'Log cleanup failed: {close_error}')
                    finish(index, 'failed', error=str(error))
                    row['cleanup_error'] = '; '.join(cleanup_errors) or None
                    raise
                row.update(status='running', pid=process.pid)
                running[token] = dict(index=index, process=process, writer=writer, reader=reader)
                print(f'[{job.name}] started on GPU {token}; log: {job.log_file}', flush=True)
                notify()
            if pending or running:
                time.sleep(float(poll_interval))
        return copy.deepcopy(statuses)
    except BaseException as error:
        cancel_owned(f'Stopped after scheduler failure: {type(error).__name__}: {error}')
        try:
            notify()
        except BaseException:
            pass  # Preserve the original failure rather than a callback failure.
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise
        if isinstance(error, GPUJobError):
            raise GPUJobError(str(error), statuses) from error
        raise GPUJobError(f'GPU scheduler failed: {error}', statuses) from error


__all__ = ['Job', 'GPUJobError', 'resolve_gpu_tokens', 'run_gpu_jobs']
