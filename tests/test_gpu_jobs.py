"""Exercise two-GPU isolation and process lifecycle using tiny CPU children."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from src.models.gpu_jobs import Job, GPUJobError, resolve_gpu_tokens, run_gpu_jobs

CHILD = r"""import json,os,sys,time
print(json.dumps({'gpu':os.environ.get('CUDA_VISIBLE_DEVICES'),
 'omp':os.environ.get('OMP_NUM_THREADS'),'mkl':os.environ.get('MKL_NUM_THREADS'),
 'openblas':os.environ.get('OPENBLAS_NUM_THREADS'),
 'unbuffered':os.environ.get('PYTHONUNBUFFERED'),
 'started':time.monotonic()}),flush=True)
time.sleep(float(sys.argv[1]))
print('child finished',flush=True)
sys.exit(int(sys.argv[2]))
"""


def _is_transient_windows_sharing_violation(error):
    """Recognize a direct lock or Python 3.10's rmtree NotADirectory wrapper."""
    if os.name != 'nt':
        return False
    if isinstance(error, PermissionError):
        return getattr(error, 'winerror', None) == 32
    # Do not retry arbitrary filesystem errors merely because an older sharing
    # violation is still attached as their context.
    if not isinstance(error, NotADirectoryError) or getattr(error, 'winerror', None) != 267:
        return False
    pending = [error]
    visited = set()
    while pending:
        current = pending.pop()
        if id(current) in visited:
            continue
        visited.add(id(current))
        if isinstance(current, PermissionError) and getattr(current, 'winerror', None) == 32:
            return True
        for linked in (current.__cause__, current.__context__):
            if linked is not None:
                pending.append(linked)
    return False


def cleanup_test_directory(directory, *, timeout=.5):
    """Allow only transient Windows sharing violations after child/stream checks.

    A reaped TerminateProcess child can briefly leave its log awaiting Windows
    handle cleanup. Instrumented stress runs reproduced this with every owned
    process stopped and every Python log stream closed. Python 3.10 can wrap
    the sharing violation in NotADirectoryError 267. Retry only a verified lock,
    with a deadline; persistent locks and unrelated cleanup errors still fail.
    """
    deadline = time.monotonic() + timeout
    while True:
        try:
            directory.cleanup()
            return
        except OSError as error:
            if (not _is_transient_windows_sharing_violation(error)
                    or time.monotonic() >= deadline):
                raise
            time.sleep(.01)


class GPUJobTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='gpu_job_tests_')
        self.addCleanup(cleanup_test_directory, self.tmp)
        self.root=Path(self.tmp.name)

    def job(self,name,duration=.1,code=0):
        return Job(name,[sys.executable,'-B','-c',CHILD,str(duration),str(code)],self.root/(name+'.log'))

    def run_jobs(self,jobs,**kwargs):
        kwargs.setdefault('poll_interval',.01)
        with contextlib.redirect_stdout(io.StringIO()):
            return run_gpu_jobs(jobs,**kwargs)

    def test_visible_tokens_map_logical_to_original_physical_devices(self):
        with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':' 4,7,9 '}):
            self.assertEqual(resolve_gpu_tokens(2),('4','7'))
        self.assertEqual(resolve_gpu_tokens(2,'GPU-alpha,MIG-GPU-beta/1/0'),
                         ('GPU-alpha','MIG-GPU-beta/1/0'))
        for mask in ('','-1','0','0,0','0,00','0,,1'):
            with self.subTest(mask=mask),self.assertRaises(ValueError):resolve_gpu_tokens(2,mask)
        with patch.dict(os.environ,{},clear=True):self.assertEqual(resolve_gpu_tokens(),('0','1'))

    def test_two_slots_run_concurrently_and_next_job_reuses_only_a_free_gpu(self):
        snapshots=[]
        jobs=[self.job('TextBPR',.15),self.job('BPR',.7),self.job('LightGCN',.1)]
        with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'4,7','OMP_NUM_THREADS':'9'}):
            statuses=self.run_jobs(jobs,gpu_tokens=resolve_gpu_tokens(),on_status=snapshots.append)
            self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'],'4,7')
            self.assertEqual(os.environ['OMP_NUM_THREADS'],'9')
        self.assertEqual([s['name'] for s in statuses],['TextBPR','BPR','LightGCN'])
        self.assertTrue(all(s['status']=='completed' and s['returncode']==0 for s in statuses))
        self.assertTrue(any(sum(s['status']=='running' for s in batch)==2 for batch in snapshots))
        self.assertEqual([s['gpu_token'] for s in statuses],['4','7','4'])
        self.assertGreaterEqual(statuses[2]['started_seconds'],statuses[0]['finished_seconds'])
        for job,status in zip(jobs,statuses):
            first=json.loads(Path(job.log_file).read_text(encoding='utf-8').splitlines()[0])
            self.assertEqual(first['gpu'],status['gpu_token'])
            self.assertEqual(first['omp'],'1');self.assertEqual(first['mkl'],'1')
            self.assertEqual(first['openblas'],'1');self.assertEqual(first['unbuffered'],'1')
            self.assertGreater(status['duration_seconds'],0)
            self.assertIsInstance(status['pid'],int)
        # The callback owns copies; final progress cannot mutate an earlier event.
        self.assertTrue(all(s['status']=='queued' for s in snapshots[0]))

    def test_child_failure_stops_owned_peer_and_keeps_logs_and_queued_status(self):
        jobs=[self.job('fails',.1,3),self.job('peer',3),self.job('queued')]
        real_popen=subprocess.Popen; children=[]
        def capture(*args,**kwargs):
            child=real_popen(*args,**kwargs);children.append(child);return child
        with patch('src.models.gpu_jobs.subprocess.Popen',side_effect=capture):
            with self.assertRaises(GPUJobError) as caught:self.run_jobs(jobs)
        statuses=caught.exception.statuses
        self.assertEqual(statuses[0]['status'],'failed');self.assertEqual(statuses[0]['returncode'],3)
        self.assertEqual(statuses[1]['status'],'cancelled')
        self.assertEqual(statuses[2]['status'],'cancelled');self.assertIsNone(statuses[2]['pid'])
        self.assertTrue(all(p.poll() is not None for p in children))
        self.assertTrue(Path(jobs[0].log_file).is_file());self.assertTrue(Path(jobs[1].log_file).is_file())
        self.assertFalse(Path(jobs[2].log_file).exists())
        self.assertTrue(all(s['cleanup_error'] is None for s in statuses))

    def test_parent_log_streams_are_closed_after_failure_and_writer_released_at_launch(self):
        real_open=Path.open;streams=[];running_writers=[]
        def capture(path,*args,**kwargs):
            stream=real_open(path,*args,**kwargs)
            if path.parent == self.root:streams.append((args[0],stream))
            return stream
        def snapshot(statuses):
            if any(s['status']=='running' for s in statuses):
                running_writers.extend(stream.closed for mode,stream in streams if mode=='xb')
        with patch.object(Path,'open',capture):
            with self.assertRaises(GPUJobError):
                self.run_jobs([self.job('fails',.1,3),self.job('peer',3)],on_status=snapshot)
        self.assertTrue(running_writers)
        self.assertTrue(all(running_writers))
        self.assertTrue(streams)
        self.assertTrue(all(stream.closed for _,stream in streams))

    def test_launch_reader_failure_still_reaps_child_and_closes_writer(self):
        real_open=Path.open;real_popen=subprocess.Popen;writers=[];children=[]
        def open_log(path,mode,*args,**kwargs):
            if path.parent==self.root and mode=='rb':raise OSError('reader failed')
            stream=real_open(path,mode,*args,**kwargs)
            if path.parent==self.root and mode=='xb':writers.append(stream)
            return stream
        def capture(*args,**kwargs):
            child=real_popen(*args,**kwargs);children.append(child);return child
        with patch.object(Path,'open',open_log), \
             patch('src.models.gpu_jobs.subprocess.Popen',side_effect=capture):
            with self.assertRaisesRegex(GPUJobError,'reader failed') as caught:
                self.run_jobs([self.job('unreadable',3)])
        self.assertTrue(children)
        self.assertTrue(all(child.poll() is not None for child in children))
        self.assertTrue(all(writer.closed for writer in writers))
        self.assertEqual(caught.exception.statuses[0]['status'],'failed')
        self.assertIsNone(caught.exception.statuses[0]['cleanup_error'])

    def test_windows_cleanup_retries_only_transient_sharing_violation_and_has_deadline(self):
        error=PermissionError('file is still shared');error.winerror=32
        directory=unittest.mock.Mock()
        directory.cleanup.side_effect=[error,None]
        with patch('tests.test_gpu_jobs.os.name','nt'), \
             patch('tests.test_gpu_jobs.time.sleep') as sleep:
            cleanup_test_directory(directory)
        self.assertEqual(directory.cleanup.call_count,2);sleep.assert_called_once_with(.01)
        directory.reset_mock();directory.cleanup.side_effect=error
        with patch('tests.test_gpu_jobs.os.name','nt'), \
             patch('tests.test_gpu_jobs.time.monotonic',side_effect=[0,.01,.03]), \
             patch('tests.test_gpu_jobs.time.sleep'),self.assertRaises(PermissionError):
            cleanup_test_directory(directory,timeout=.02)
        self.assertEqual(directory.cleanup.call_count,2)
        error.winerror=5;directory.reset_mock()
        with patch('tests.test_gpu_jobs.os.name','nt'), \
             patch('tests.test_gpu_jobs.time.sleep') as sleep,self.assertRaises(PermissionError):
            cleanup_test_directory(directory)
        self.assertEqual(directory.cleanup.call_count,1);sleep.assert_not_called()

    def test_windows_cleanup_retries_python310_wrapped_sharing_violation(self):
        for link in ('__context__', '__cause__'):
            with self.subTest(link=link):
                original=PermissionError('file still shared');original.winerror=32
                intermediate=PermissionError('rmtree unlink retry');intermediate.winerror=32
                intermediate.__context__=original
                wrapped=NotADirectoryError('rmtree wrapper');wrapped.winerror=267
                setattr(wrapped,link,intermediate)
                directory=unittest.mock.Mock()
                directory.cleanup.side_effect=[wrapped,None]
                with patch('tests.test_gpu_jobs.os.name','nt'), \
                     patch('tests.test_gpu_jobs.time.sleep') as sleep:
                    cleanup_test_directory(directory)
                self.assertEqual(directory.cleanup.call_count,2)
                sleep.assert_called_once_with(.01)

    def test_windows_cleanup_preserves_wrapped_error_when_deadline_expires(self):
        original=PermissionError('file still shared');original.winerror=32
        wrapped=NotADirectoryError('rmtree wrapper');wrapped.winerror=267
        wrapped.__context__=original
        directory=unittest.mock.Mock();directory.cleanup.side_effect=wrapped
        with patch('tests.test_gpu_jobs.os.name','nt'), \
             patch('tests.test_gpu_jobs.time.monotonic',side_effect=[0,.1,.5]), \
             patch('tests.test_gpu_jobs.time.sleep') as sleep, \
             self.assertRaises(NotADirectoryError) as caught:
            cleanup_test_directory(directory)
        self.assertIs(caught.exception,wrapped)
        self.assertEqual(directory.cleanup.call_count,2)
        sleep.assert_called_once_with(.01)

    def test_windows_cleanup_does_not_retry_unrelated_filesystem_errors(self):
        lock=PermissionError('old sharing violation');lock.winerror=32
        denied=PermissionError('access denied');denied.winerror=5
        bare=NotADirectoryError('not a directory');bare.winerror=267
        other_context=NotADirectoryError('not a directory');other_context.winerror=267
        other_context.__context__=denied
        historical_lock=PermissionError('access denied');historical_lock.winerror=5
        historical_lock.__context__=lock
        missing=FileNotFoundError('missing file');missing.__context__=lock
        wrong_code=NotADirectoryError('different directory error');wrong_code.winerror=3
        wrong_code.__context__=lock
        for error in (denied,bare,other_context,historical_lock,missing,wrong_code):
            with self.subTest(error=error):
                directory=unittest.mock.Mock();directory.cleanup.side_effect=error
                with patch('tests.test_gpu_jobs.os.name','nt'), \
                     patch('tests.test_gpu_jobs.time.sleep') as sleep, \
                     self.assertRaises(type(error)) as caught:
                    cleanup_test_directory(directory)
                self.assertIs(caught.exception,error)
                self.assertEqual(directory.cleanup.call_count,1)
                sleep.assert_not_called()

    def test_cleanup_exception_chain_is_cycle_safe(self):
        for has_lock in (False,True):
            with self.subTest(has_lock=has_lock):
                first=NotADirectoryError('first wrapper');first.winerror=267
                second=NotADirectoryError('second wrapper');second.winerror=267
                first.__context__=second;second.__context__=first
                if has_lock:
                    lock=PermissionError('file still shared');lock.winerror=32
                    second.__cause__=lock
                directory=unittest.mock.Mock();directory.cleanup.side_effect=[first,None]
                with patch('tests.test_gpu_jobs.os.name','nt'), \
                     patch('tests.test_gpu_jobs.time.sleep') as sleep:
                    if has_lock:
                        cleanup_test_directory(directory)
                    else:
                        with self.assertRaises(NotADirectoryError):cleanup_test_directory(directory)
                self.assertEqual(directory.cleanup.call_count,2 if has_lock else 1)
                self.assertEqual(sleep.call_count,1 if has_lock else 0)

    def test_cleanup_does_not_retry_windows_error_codes_outside_windows(self):
        lock=PermissionError('file still shared');lock.winerror=32
        wrapped=NotADirectoryError('rmtree wrapper');wrapped.winerror=267
        wrapped.__cause__=lock
        for error in (lock,wrapped):
            with self.subTest(error=error):
                directory=unittest.mock.Mock();directory.cleanup.side_effect=error
                with patch('tests.test_gpu_jobs.os.name','posix'), \
                     patch('tests.test_gpu_jobs.time.sleep') as sleep, \
                     self.assertRaises(type(error)):
                    cleanup_test_directory(directory)
                self.assertEqual(directory.cleanup.call_count,1)
                sleep.assert_not_called()

    def test_launch_cleanup_terminate_error_does_not_skip_wait_or_stream_closure(self):
        real_open=Path.open;real_popen=subprocess.Popen;writers=[];children=[]
        def open_log(path,mode,*args,**kwargs):
            if path.parent==self.root and mode=='rb':raise OSError('reader failed')
            stream=real_open(path,mode,*args,**kwargs)
            if path.parent==self.root and mode=='xb':writers.append(stream)
            return stream
        def capture(*args,**kwargs):
            child=real_popen(*args,**kwargs)
            child.terminate=unittest.mock.Mock(side_effect=OSError('termination refused'))
            children.append(child)
            return child
        with patch.object(Path,'open',open_log), \
             patch('src.models.gpu_jobs.subprocess.Popen',side_effect=capture):
            with self.assertRaisesRegex(GPUJobError,'reader failed') as caught:
                self.run_jobs([self.job('cleanup_error',.03)])
        self.assertTrue(all(child.poll() is not None for child in children))
        self.assertTrue(all(writer.closed for writer in writers))
        self.assertIn('termination refused',caught.exception.statuses[0]['cleanup_error'])

    def test_launch_failure_stops_previously_started_owned_child(self):
        jobs=[self.job('peer',3),Job('missing',['nonexistent_gpu_training_command_2749'],self.root/'missing.log')]
        real_popen=subprocess.Popen;children=[]
        def capture(*args,**kwargs):
            child=real_popen(*args,**kwargs);children.append(child);return child
        with patch('src.models.gpu_jobs.subprocess.Popen',side_effect=capture):
            with self.assertRaises(GPUJobError) as caught:self.run_jobs(jobs)
        self.assertEqual(caught.exception.statuses[1]['status'],'failed')
        self.assertEqual(caught.exception.statuses[0]['status'],'cancelled')
        self.assertTrue(all(p.poll() is not None for p in children))

    def test_interrupt_joins_owned_children_and_preserves_keyboard_interrupt(self):
        real_popen=subprocess.Popen;children=[];snapshots=[]
        def capture(*args,**kwargs):
            child=real_popen(*args,**kwargs);children.append(child);return child
        real_sleep=time.sleep
        interrupted=False
        def interrupt_once(seconds):
            nonlocal interrupted
            if not interrupted:
                interrupted=True
                raise KeyboardInterrupt
            return real_sleep(seconds)
        with patch('src.models.gpu_jobs.subprocess.Popen',side_effect=capture), \
             patch('src.models.gpu_jobs.time.sleep',side_effect=interrupt_once):
            with self.assertRaises(KeyboardInterrupt):
                self.run_jobs([self.job('a',3),self.job('b',3)],on_status=snapshots.append)
        self.assertEqual(len(children),2)
        self.assertTrue(all(p.poll() is not None for p in children))
        self.assertTrue(all(s['status']=='cancelled' for s in snapshots[-1]))

    def test_invalid_jobs_and_existing_logs_are_rejected_before_any_launch(self):
        existing=self.root/'existing.log';existing.write_text('preserve',encoding='utf-8')
        good=self.job('good')
        invalid=[([good,self.job('good')],{}),
                 ([Job('x',[],self.root/'x.log')],{}),
                 ([Job('x','python script.py',self.root/'x.log')],{}),
                 ([Job('x',['python'],existing)],{}),
                 ([good],{'gpu_tokens':('0','0')}),
                 ([good],{'gpu_tokens':('0','00')}),
                 ([good],{'threads_per_job':0}),
                 ([good],{'poll_interval':0}),
                 ([good],{'on_status':7})]
        with patch('src.models.gpu_jobs.subprocess.Popen') as spawn:
            for jobs,options in invalid:
                with self.subTest(options=options),self.assertRaises(ValueError):self.run_jobs(jobs,**options)
            spawn.assert_not_called()
        self.assertEqual(existing.read_text(encoding='utf-8'),'preserve')

    def test_callback_failure_stops_only_children_it_started(self):
        real_popen=subprocess.Popen;children=[]
        def capture(*args,**kwargs):
            child=real_popen(*args,**kwargs);children.append(child);return child
        def broken(snapshot):
            if any(s['status']=='running' for s in snapshot):raise RuntimeError('manifest writer failed')
        with patch('src.models.gpu_jobs.subprocess.Popen',side_effect=capture):
            with self.assertRaisesRegex(GPUJobError,'manifest writer failed'):
                self.run_jobs([self.job('one',3),self.job('two',3)],on_status=broken)
        self.assertTrue(children)
        self.assertTrue(all(p.poll() is not None for p in children))

    def test_empty_queue_does_not_start_any_process(self):
        with patch('src.models.gpu_jobs.subprocess.Popen') as spawn:
            self.assertEqual(self.run_jobs([]),[]);spawn.assert_not_called()


if __name__=='__main__':unittest.main()
