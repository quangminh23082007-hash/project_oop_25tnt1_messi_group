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


class GPUJobTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='gpu_job_tests_')
        self.addCleanup(self.tmp.cleanup)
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
