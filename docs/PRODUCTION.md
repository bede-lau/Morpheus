# Morpheus production

Use [Vercel](https://morpheus-swart.vercel.app/) for the public site. The browser
calls same-origin `/api/*` paths. Vercel forwards simulation, planning, replays,
validation and exports to [Railway](https://morpheus-production-0cbad816.up.railway.app/).
The object matcher, its status check, and optional language decomposition use the
OpenAI credential on Vercel. Training and camera discovery require local workers.
The G1 tabletop Chore and Robustness experiments use [hosted workers](HOSTED_WORKERS.md)
when Railway has a writable persistent volume. The tabletop demo runs offline.

## Visitor state

Keep the Vercel hostname, browser visitor ID and private Blob store unchanged.
Vercel hashes the ID, loads the existing snapshot and sends only the files needed
for the current operation over HTTPS. The Railway gateway uses an isolated
temporary directory per request. Vercel merges successful edits into the snapshot
and saves conditionally using its ETag. A concurrent edit returns HTTP 409.
An unavailable backend fails the request without switching to another save store.

The browser compresses large JSON requests. Vercel bounds decompression,
then gzip-compresses the private request to Railway. Neither the browser's
visitor ID nor cookies, Blob token or OpenAI key are forwarded. Opening Railway
directly uses a separate browser origin and its own ephemeral scene files.
Worker job records and replays are separate from Blob snapshots. They reside
under the visitor digest on the Railway volume. Preserve the mount on rollback.

## Release and rollback

1. Keep `BLOB_READ_WRITE_TOKEN`, `MORPHEUS_BLOB_STORE_ID` and `OPENAI_API_KEY`
   on Vercel. Configure the same high-entropy `MORPHEUS_GATEWAY_KEY` as a
   server secret on both services. Never use a VITE-prefixed key.
2. Deploy Railway from main first. Check that `/api/health` reports ready and
   `X-Morpheus-Revision` matches the Git commit. Keep the private protocol
   compatible while the two deployments roll forward independently.
3. Set `MORPHEUS_RAILWAY_HOST` in Vercel production to the Railway hostname
   without scheme or path. Redeploy Vercel. Verify its health response has
   `X-Morpheus-Backend: railway` and the matching revision.
4. Check a test visitor's pre-release saved scene and replay, another visitor's
   isolation, compressed scene save, stale edit rejection and ZIP download.
5. To roll back, remove the host setting and redeploy Vercel, or promote the last
   working Vercel deployment. The bundled API uses the same private snapshots.
   No visitor data migration or restoration is needed.

Run `python -m pytest -q tests/test_railway_gateway.py tests/test_vercel_adapter.py
tests/test_railway_release.py tests/test_hosted_visitors.py` with the API and test
dependencies installed. The gateway suite starts a temporary HTTP backend and
uses an in-memory Blob substitute.
