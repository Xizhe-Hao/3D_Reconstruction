# Capture transfer worker

This worker downloads an existing Google Drive package into a private Linux directory. It needs Python 3.10+, requests, and a trusted sessions.csv in the directory. It only enumerates the named package, its calibration, code and sessions folders. It skips shortcuts and limits capture archives to names from the CSV.

A separate local controller verifies the account and exact read-only Drive scope before starting the worker. Send only a short-lived access token through stdin over an authenticated encrypted pipe. Do not put tokens in commands, environment variables, configuration files, logs, or this repository. Keep the browser session and any refresh credentials off shared servers.

The arguments are the absolute destination and the Drive package folder ID. Progress is emitted as JSON lines. A ready event requires a matching byte count and Drive MD5. Existing files with differing contents are rejected. Resume a partial file by running the same command with fresh authorization. Exit 41 signals authorization expiry, 42 indicates missing or incomplete captures. A nonzero return requires checking the log and retrying the outstanding files.

Run python3 -m unittest -v in this directory. The tests use mocked responses and temporary local files. They do not require account access.

## Prioritized sample packs

The optional sample_drive.py worker takes the archive directory and the ID of its parent in Drive. It looks up both package formats under that parent. It skips duplicate loose sessions when a ZIP is available. Pass a short-lived read-only token to stdin. It first writes session-specific signals/*.zip files with all tactile frames and force labels, then samples/*.zip files containing those traces plus a common set of four-view frames. The ZIPs are new, bounded subsets, not full original archives.

The remote ZIP reader fetches the tail to read the central directory, then reads only the selected members, verifying their CRCs. Loose files use Drive MD5. Frames with camera offsets over 40 ms are rejected before selecting three initial references and up to eight distinct loaded frames across force levels. Label-based subsampling is for a stratified development set. Do not interpret these as representative full-sequence errors.

## Parallel ZIP mode

Use parallel_drive.py in place of drive_fetch.py for the ZIP lane only, with the same dataset directory, Drive folder and ephemeral read-only token on stdin. Keep the pinned drive_fetch.py module alongside it. The launchers share .drive.lock and cannot write to the same partial file concurrently. The parallel process uses one ZIP at a time and prioritizes the two partially recorded replay conditions.

The downloader starts at eight simultaneous 4 MiB HTTP ranges and tries up to twelve after a minute. A gain under 8% reverts to the earlier count. HTTP 429 triggers backoff and reduces concurrency. The rate event measures new response bytes for this lane alone. Out-of-order ranges are staged adjacent to the existing partial. Only a contiguous prefix contributes to snapshot progress. Up to 36 completed ranges plus in-flight requests may be waiting behind a slow range. A server that ignores Range or returns the wrong Content-Range is rejected. Only an exact Drive MD5 match generates a ready event. The local relay separately checks the destination SHA-256. An expired token stops the lane without deleting the verified prefix or complete staged blocks. No refresh token is used.

## Optional Mac-only in-memory OAuth

The local helper uses google-auth-oauthlib 1.6.0 with a desktop application, PKCE, a random loopback port and the Drive read-only scope. Run it only in the private task directory next to the existing afs_job, video_job, sample_job, loose_job and relay modules. Set account.txt locally to the expected email. Select the desktop client JSON by dragging it into the local launcher. The client configuration stays on the Mac. Never add it to Git.

The parent process holds refresh credentials in RAM. It validates each new access token against the expected audience, scope and Drive account. Each local relay child receives only the short-lived token on stdin. An expired lane can request a new generation independently, and concurrent expirations share a refresh. A failed or revoked grant requires another interactive login. Closing the launcher ends renewal. It does not revoke the Google-side grant or invalidate already issued access tokens. Run the OAuth tests in the helper environment with python -m unittest -q test_mac_oauth.

## Training-first mode

Enable the private Mac launcher's .depth-mode marker only after sample packs and calibration are verified. Those packs already contain the tactile record, load and travel labels, timing, camera metadata and one RGB reference per view. The two completed original archives and all staged files remain available. The depth worker replaces both legacy full-file fetch lanes. Use the automatic launcher, not a separate legacy downloader.

The Mac companion opens a temporary SSH reverse forward bound only to the remote loopback interface. A per-run authenticated CONNECT relay restricts the local proxy to www.googleapis.com:443, leaving TLS end-to-end. Both routes fetch separate batches after comparing one identical byte range. The Mac relay uses memory buffers. It stores no video files or access credentials. The Mac helper's SHA-256 pins must match the deployed modules. If the reverse tunnel is unavailable the ordinary route remains available.

The AFS worker checks every recorded depth filename against the relevant camera frames.csv. It preserves camera gaps and checks each PNG against Drive MD5 or the ZIP member CRC. Existing partial ZIP members and loose files are reused if valid. Only depth images enter depth/<session>.zip. Pair these archives with samples/<session>.zip for calibration, position registration, timing, tactile and force data. Delivery uses a separate receipt-driven depth_relay.py process so token renewal does not wait for TOS transfer. The optional depth-index.json contains per-session counts from the four capture indices. The progress widget counts these depth observations once per camera, excludes duplicate demonstration data and reports fully transferred sessions separately.

## Optional route benchmark and shared AFS relay

Run proxy_compare.py from an empty private directory on the Mac with requests installed. It reads the active Clash Verge configuration and optionally the subscription named by SECOND_PROFILE. It opens temporary loopback listeners and fetches public Google API byte ranges with TLS verification. It never uses Drive credentials. Treat the local results as private since they contain node names. Compare successful responses by content hash and repeat the finalists through the reverse SSH tunnel. Public object timings are a shortlist. Check the worker's paired Drive probe and progress counters after switching.

An optional private .depth-node beside mac_route.py contains a single main/ entry name from the active profile. On the next worker launch, the helper starts a separate temporary listener for that node. Removing the file restores the default local proxy at the next launch. Keep mac_route.py and proxy_compare.py together. Startup errors or a missing selection fall back to the default proxy. The existing Google-only CONNECT policy remains in force.

Install fast_relay.py alongside depth_relay.py and the private relay helper. To enable the shared AFS route, put the independently verified engine3 hostname in .receiver-hostname inside the private task directory. Without this file the old delivery function stays active. Confirm both sources see the same AFS files first. Up to three immutable chunks upload concurrently from a800-1 through the public TOS endpoint. Every third attempt uses the original source. The pinned engine3 receiver checks for existing chunks over the private endpoint before each group. Ordered assembly verifies chunk and whole-file SHA-256 before the local receipt is recorded. A receipt is required to count a depth archive as delivered. No credentials, private host pins, profiles, or result files belong in Git.

## Remaining full loose recordings

The full_loose.py worker handles only the entries missing from the ZIP source. Run it on the same destination as sample_drive.py, using the same parent folder and short-lived authorization method. Its scope is the manifest-listed sensor, alignment, timing, session, and four calibrated camera folders. It retains the local loose files on the download server for restart, verifies Drive MD5 per file, requires exact agreement between colour/depth filenames and the frame index, and checks the stored ZIP with CRC before publication. The archive is assembled locally, not supplied by the original uploader. Budget space for both the downloaded members and their verified archives. Exit 41 requires a new token. Treat 42 from the archive-only worker as partial and reconcile the union of both layouts against sessions.csv.
