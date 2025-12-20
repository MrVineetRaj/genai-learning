from redis import Redis
from rq import Queue


queue  = Queue(connection=Redis(
    host="localhost",
    port="6379"
))


"""
{
  "status": "queued",
  "jon_id": "2c144aac-8616-4eb0-8da2-a52cf1e3942e"
}

{
  "status": "queued",
  "job_id": "c4990f20-2637-4e83-a9cf-dbe3d69876b6"
}
"""

