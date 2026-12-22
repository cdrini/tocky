"""
Process a book on request: reuse the book's latest job of that type if there is one, start a new
one if not, and wait (without holding a thread) for it to finish.
"""
import asyncio
import json
import time
from dataclasses import dataclass

from app.db.utils import DbContext, is_process_running
from tocky.bulk_processor import process_from_options
from tocky.jobs import JobType

RUNNING_STATES = ('To Detect', 'Detecting', 'To Extract', 'Extracting')
POLL_SECONDS = 2


@dataclass
class StartingJob:
  future: asyncio.Future
  after_id: int
  """The new job's row will have an ID above this"""


# Jobs started by this process whose row might not exist yet, so that concurrent requests for the
# same book wait on the one job rather than each starting their own
starting_jobs: dict[tuple[str, JobType], StartingJob] = {}


def get_latest_job(ocaid: str, job_type: JobType) -> dict | None:
  with DbContext() as (_, cur):
    row = cur.execute("""
      SELECT id, created, state, assignee, batch_id, process_id_str, record FROM toc_queue
      WHERE record->>'$.ocaid' = ? AND coalesce(record->>'$.job_type', 'toc') = ?
      ORDER BY id DESC
      LIMIT 1
    """, (ocaid, job_type)).fetchone()
  return dict(row) if row else None


def is_job_running(job: dict) -> bool:
  """Whether the job is in a running state and the process running it is still alive"""
  if job['state'] not in RUNNING_STATES:
    return False
  pid, _, create_time = (job['process_id_str'] or '').partition('#')
  return bool(pid) and is_process_running(int(pid), float(create_time))


def to_response(job: dict | None, done: bool) -> dict:
  if not job:
    return {'done': False, 'id': None, 'state': 'Starting', 'record': None}
  record = json.loads(job['record'])
  for key in ('raw_ocr', 'toc_raw_ocr'):
    record.pop(key, None)
  return {
    'done': done,
    'id': job['id'],
    'created': job['created'],
    'state': job['state'],
    'assignee': job['assignee'],
    'batch_id': job['batch_id'],
    'record': record,
  }


def start_job(options: dict, after_id: int) -> asyncio.Future:
  key = (options['input_book']['ia_id'], options['job_type'])
  future = asyncio.get_running_loop().run_in_executor(None, process_from_options, options, True)
  starting_jobs[key] = StartingJob(future, after_id)

  def on_done(future: asyncio.Future):
    starting_jobs.pop(key, None)
    # Retrieve it so asyncio doesn't log it as unhandled; the starting request reports it
    future.exception()

  future.add_done_callback(on_done)
  return future


async def process_book(options: dict, timeout: float) -> dict:
  """
  Get the result of the book's latest job of this type, starting a new job if it has none (or its
  last one errored or died), waiting up to `timeout` seconds for it to finish.

  :raises Exception: if a job this call started failed before it could be saved
  """
  key = (options['input_book']['ia_id'], options['job_type'])
  deadline = time.monotonic() + timeout

  started = None
  job = get_latest_job(*key)
  if key not in starting_jobs and (
    not job or job['state'] == 'Errored' or (job['state'] in RUNNING_STATES and not is_job_running(job))
  ):
    started = start_job(options, after_id=job['id'] if job else 0)

  while True:
    if started and started.done() and (exception := started.exception()):
      raise exception

    job = get_latest_job(*key)
    starting = starting_jobs.get(key)
    if starting and job and job['id'] <= starting.after_id:
      # The new job hasn't saved its row yet
      job = None
    if job and not is_job_running(job):
      return to_response(job, done=True)

    remaining = deadline - time.monotonic()
    if remaining <= 0:
      return to_response(job, done=False)
    await asyncio.sleep(min(POLL_SECONDS, remaining))
