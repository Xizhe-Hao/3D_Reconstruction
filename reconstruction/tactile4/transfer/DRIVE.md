# Capture transfer worker

This worker downloads an existing Google Drive package into a private Linux directory. It needs Python 3.10+, requests, and a trusted sessions.csv in the directory. It only enumerates the named package, its calibration, code and sessions folders. It skips shortcuts and limits capture archives to names from the CSV.

A separate local controller verifies the account and exact read-only Drive scope before starting the worker. Send only a short-lived access token through stdin over an authenticated encrypted pipe. Do not put tokens in commands, environment variables, configuration files, logs, or this repository. Keep the browser session and any refresh credentials off shared servers.

The arguments are the absolute destination and the Drive package folder ID. Progress is emitted as JSON lines. A ready event requires a matching byte count and Drive MD5. Existing files with differing contents are rejected. Resume a partial file by running the same command with fresh authorization. Exit 41 signals authorization expiry, 42 indicates missing or incomplete captures. A nonzero return requires checking the log and retrying the outstanding files.

Run python3 -m unittest -v in this directory. The tests use mocked responses and temporary local files. They do not require account access.
