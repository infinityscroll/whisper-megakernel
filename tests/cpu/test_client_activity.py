"""SQLite and pipe fixtures only; never a hardware result."""
from contextlib import closing
import sqlite3
import subprocess
import sys
import time

import pytest

from bench.client_activity import activity, union_ns
from bench.client_study import deadline, exchange, workers


def test_kernel_and_copy_union_not_sum_or_host_span():
    with closing(sqlite3.connect(':memory:')) as db:
        db.executescript('''
            CREATE TABLE META_DATA_EXPORT(name,value);
            INSERT INTO META_DATA_EXPORT VALUES ('EXPORT_SCHEMA_VERSION','3.24.8');
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,deviceId,globalPid);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1,10,0,4),(7,12,0,4),(19,21,0,4);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,deviceId,globalPid,bytes);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (9,15,0,4,2048);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(start,end,deviceId,globalPid,bytes);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (1,2,0,4,48);
        ''')
        result = activity(db)
        assert result['gpu_union_ns'] == 16 and result['no_recorded_activity_within_span_ns'] == 4
        assert result['activity']['KERNEL'] == dict(rows=3, union_ns=13)
        assert result['activity']['MEMCPY']['bytes'] == 2048
        db.execute('UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET globalPid=5')
        with pytest.raises(ValueError, match='one process'):
            activity(db)
        db.executescript("CREATE TABLE DIAGNOSTIC_EVENT(text); INSERT INTO DIAGNOSTIC_EVENT VALUES ('lost data');")
        with pytest.raises(ValueError, match='trace loss'):
            activity(db)
    with pytest.raises(ValueError, match='interval'):
        union_ns([(3, 2)])


def test_worker_ipc_timeout_and_cleanup(monkeypatch):
    from bench.client_plan import PLAN
    # An actual isolated Python child, not a CUDA worker. Stall on a partial output line.
    code = '''
import sys, json, time
print(json.dumps(dict(mode='fixture')), flush=True)
for line in sys.stdin:
    if json.loads(line)['stall']:
        print('{', end='', flush=True)
        time.sleep(10)
    print(json.dumps(dict(mode='fixture', ack=True)), flush=True)
'''
    with pytest.raises(TimeoutError):
        with workers() as active:
            child = active['fixture'] = subprocess.Popen([sys.executable, '-c', code], text=True,
                                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            assert exchange(child, 'fixture') == dict(mode='fixture')
            assert exchange(child, 'fixture', dict(stall=False))['ack']
            monkeypatch.setitem(PLAN, 'request_timeout_s', .1)
            exchange(child, 'fixture', dict(stall=True))
    assert child.poll() is not None
    with deadline(1, 'cleaned up'):
        time.sleep(.01)
