#!/usr/bin/env python3
"""Record one Slurm job's status; tolerate scheduler outages and requeues."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job-id-file', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--poll-seconds', type=float, default=30)
    args = parser.parse_args()
    if args.poll_seconds <= 0:
        parser.error('--poll-seconds must be positive')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    while True:
        record = {'checked_at': datetime.datetime.now().astimezone().isoformat()}
        try:
            job = args.job_id_file.read_text().strip()
            if not job.isdigit():
                raise ValueError('Invalid job ID')
            record['job_id'] = job
            q = subprocess.run(['squeue', '--noheader', '-j', job, '-o', '%j|%T|%R|%M'],
                               check=True, capture_output=True, text=True, timeout=20)
            record['scheduler'] = q.stdout.strip()
            if not q.stdout.strip():
                q = subprocess.run(['sacct', '-X', '-j', job, '--noheader', '-P', '-o', 'JobID,State,ExitCode'],
                                   check=True, capture_output=True, text=True, timeout=20)
                record['accounting'] = q.stdout.strip()
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            record.update(state='UNKNOWN', error=str(error))
        temporary = args.output.with_suffix('.tmp')
        temporary.write_text(json.dumps(record, indent=2) + '\n')
        temporary.replace(args.output)
        print(json.dumps(record), flush=True)
        if any(state in record.get('accounting', '') for state in
               ('COMPLETED', 'CANCELLED', 'FAILED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL')):
            return
        time.sleep(args.poll_seconds)


if __name__ == '__main__':
    main()
