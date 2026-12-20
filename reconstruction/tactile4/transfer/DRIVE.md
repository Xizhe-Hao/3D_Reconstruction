# Capture transfer worker

This worker downloads an existing Google Drive package into a private Linux directory. It needs Python 3.10+, requests, and a trusted sessions.csv in the directory. It only enumerates the named package, its calibration, code and sessions folders. It skips shortcuts and limits capture archives to names from the CSV.

A separate local controller verifies the account and exact read-only Drive scope before starting the worker. Send only a short-lived access token through stdin over an authenticated encrypted pipe. Do not put tokens in commands, environment variables, configuration files, logs, or this repository. Keep the browser session and any refresh credentials off shared servers.

The arguments are the absolute destination and the Drive package folder ID. Progress is emitted as JSON lines. A ready event requires a matching byte count and Drive MD5. Existing files with differing contents are rejected. Resume a partial file by running the same command with fresh authorization. Exit 41 signals authorization expiry, 42 indicates missing or incomplete captures. A nonzero return requires checking the log and retrying the outstanding files.

Run python3 -m unittest -v in this directory. The tests use mocked responses and temporary local files. They do not require account access.

## Prioritized sample packs

The optional sample_drive.py worker takes the archive directory and the ID of its parent in Drive. It looks up both package formats under that parent. It skips duplicate loose sessions when a ZIP is available. Pass a short-lived read-only token to stdin. It first writes session-specific signals/*.zip files with all tactile frames and force labels, then samples/*.zip files containing those traces plus a common set of four-view frames. The ZIPs are new, bounded subsets, not full original archives.

The remote ZIP reader fetches the tail to read the central directory, then reads only the selected members, verifying their CRCs. Loose files use Drive MD5. Frames with camera offsets over 40 ms are rejected before selecting three initial references and up to eight distinct loaded frames across force levels. Label-based subsampling is for a stratified development set. Do not interpret these as representative full-sequence errors.

## Remaining full loose recordings

The full_loose.py worker handles only the entries missing from the ZIP source. Run it on the same destination as sample_drive.py, using the same parent folder and short-lived authorization method. Its scope is the manifest-listed sensor, alignment, timing, session, and four calibrated camera folders. It retains the local loose files on the download server for restart, verifies Drive MD5 per file, requires exact agreement between colour/depth filenames and the frame index, and checks the stored ZIP with CRC before publication. The archive is assembled locally, not supplied by the original uploader. Budget space for both the downloaded members and their verified archives. Exit 41 requires a new token. Treat 42 from the archive-only worker as partial and reconcile the union of both layouts against sessions.csv.
