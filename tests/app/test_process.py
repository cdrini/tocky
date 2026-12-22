import asyncio
import json
import time
import uuid

import pytest

import app.process
from app.db.utils import DbContext, init_db
from app.process import process_book
from tocky.bulk_processor import get_process_id_str


def insert_job(ocaid: str, state: str, process_id_str: str = '') -> int:
  record = {'ocaid': ocaid, 'job_type': 'description', 'status': state}
  with DbContext() as (conn, cur):
    cur.execute(
      'INSERT INTO toc_queue (process_id_str, state, record) VALUES (?, ?, ?)',
      (process_id_str, state, json.dumps(record)),
    )
    conn.commit()
    return cur.lastrowid


def set_job_state(job_id: int, state: str):
  with DbContext() as (conn, cur):
    cur.execute('UPDATE toc_queue SET state = ? WHERE id = ?', (state, job_id))
    conn.commit()


def count_jobs(ocaid: str) -> int:
  with DbContext() as (_, cur):
    return cur.execute("SELECT COUNT(*) FROM toc_queue WHERE record->>'$.ocaid' = ?", (ocaid,)).fetchone()[0]


@pytest.fixture
def fake_jobs(monkeypatch):
  """Replaces running a job with one that saves its row, then finishes after `duration` seconds"""
  init_db()
  monkeypatch.setattr(app.process, 'POLL_SECONDS', 0.05)
  started: list[str] = []
  duration = {'seconds': 0.5}

  def fake_process_from_options(options: dict, push: bool):
    ocaid = options['input_book']['ia_id']
    started.append(ocaid)
    job_id = insert_job(ocaid, 'Extracting', get_process_id_str())
    time.sleep(duration['seconds'])
    set_job_state(job_id, 'To Review')

  monkeypatch.setattr(app.process, 'process_from_options', fake_process_from_options)
  return started


def make_options(ocaid: str) -> dict:
  return {'input_book': {'ia_id': ocaid}, 'job_type': 'description', 'extractor': {}}


def test_returns_existing_finished_job_without_starting_one(fake_jobs):
  ocaid = f'test_{uuid.uuid4().hex}'
  job_id = insert_job(ocaid, 'Done')

  result = asyncio.run(process_book(make_options(ocaid), timeout=1))

  assert result['done'] and result['id'] == job_id and result['state'] == 'Done'
  assert fake_jobs == []


def test_concurrent_requests_share_one_job(fake_jobs):
  ocaid = f'test_{uuid.uuid4().hex}'

  async def run():
    return await asyncio.gather(
      process_book(make_options(ocaid), timeout=0.1),
      process_book(make_options(ocaid), timeout=0.1),
    )

  first, second = asyncio.run(run())

  assert not first['done'] and not second['done']
  assert fake_jobs == [ocaid]


def test_waits_for_running_job_to_finish(fake_jobs):
  ocaid = f'test_{uuid.uuid4().hex}'

  async def run():
    pending = await process_book(make_options(ocaid), timeout=0.1)
    finished = await process_book(make_options(ocaid), timeout=5)
    return pending, finished

  pending, finished = asyncio.run(run())

  assert not pending['done']
  assert finished['done'] and finished['state'] == 'To Review'
  assert finished['id'] == pending['id'] or pending['id'] is None
  assert count_jobs(ocaid) == 1


def test_restarts_errored_and_orphaned_jobs(fake_jobs):
  errored, orphaned = f'test_{uuid.uuid4().hex}', f'test_{uuid.uuid4().hex}'
  insert_job(errored, 'Errored')
  # A running job whose process is gone
  insert_job(orphaned, 'Extracting', '999999999#0.0')

  async def run():
    return await asyncio.gather(
      process_book(make_options(errored), timeout=5),
      process_book(make_options(orphaned), timeout=5),
    )

  for result in asyncio.run(run()):
    assert result['done'] and result['state'] == 'To Review'
  assert sorted(fake_jobs) == sorted([errored, orphaned])
