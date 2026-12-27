# User-funded GPU training from the website

## Personal API token

1. Open the [production SO-101 trainer](https://morpheus-swart.vercel.app/?view=train&robot=so101) and select **Modal GPU · API token**. The token form is restricted to this origin. It works without registering an OAuth client or installing the helper.
2. Create a dedicated API token in [Modal settings](https://modal.com/settings/tokens). Treat both fields as secrets. A personal token may authorize broad workspace access. Choosing an environment does not limit the token's permissions. If you prefer keeping credentials on your computer, use [Modal via helper](PORTABLE_TRAINING.md) instead.
3. Enter the ID and secret, verify the environment (default `main`), select a supported GPU and confirm charges. Press **Train and watch**. The first run can take several minutes to compile Warp kernels. The host starts one fixed sandbox and evaluates its resulting policy on 24 native CPU starts. Download your policy before the run expires.
4. Check the sandbox has stopped and revoke the token in Modal. Closing the page does not stop the job. The token remains valid at Modal until revoked. Morpheus asks for credentials again on every new training run.

The browser clears the fields on submission. Vercel and Railway process the token over HTTPS. The Railway parent sends it to a short-lived subprocess through stdin. The [Modal SDK](https://modal.com/docs/sdk/py/latest/Client) authenticates with it. Morpheus keeps it out of the GPU payload, application logs, visitor storage, job status and policy files. Do not use session recording, request-body logging or tracing that captures credentials. Never paste tokens into chat or issues.

## Optional OAuth sign-in

Sign-in is disabled until a service operator registers an [OAuth client with Modal](https://modal.com/docs/guide/oauth-clients).

### One-time operator setup

1. A workspace owner or manager on Modal Team or Enterprise opens [OAuth clients](https://modal.com/settings/oauth-clients). Use a development environment with a small budget for the first test. Registration alone does not authorize GPU usage.
2. Generate a dedicated RSA signing key of at least 3072 bits following Modal's instructions. Register only the public key. Use the exact redirect URI `https://morpheus-swart.vercel.app/?view=train&robot=so101&compute=modal-cloud`. For a fork, replace the fixed origin in both `src/so101-training.tsx` and `pipeline/modal_oauth.py` before registration.
3. Set `MORPHEUS_MODAL_CLIENT_ID` and `MORPHEUS_MODAL_SIGNING_KEY` (multiline private PEM) as private Railway service variables. Never put either credential in frontend build variables, Git, visitor saves, chat or logs. Do not configure a shared Modal access token. Deploy the Docker image as one Railway replica with the Vercel gateway connected.
4. Before public rollout, authorize a separate test workspace and confirm its name and environment. Run one L4 job with charge consent, check all 40 updates, 24 native holdouts, a fresh trial, and policy export. Confirm the run appears under the intended workspace. Try disconnect and check revocation in the Modal dashboard. Test live cancellation and verify the sandbox stopped. The automated OAuth tests simulate the provider and cannot establish live billing or revocation.

### OAuth user journey

Open **Teach → Tabletop arm → Compute → Modal GPU · Sign in**. Select **Sign in with Modal**. Grant access only to a dedicated environment, then select the GPU and enter the authorized environment name. A contributor grant can change resources in that environment. Set [spending controls](https://modal.com/docs/guide/billing) before training. Check the named workspace, confirm the charge and press **Train and watch**. Import weights after returning from sign-in. Each job is billed by Modal to that workspace. Starting a fresh trial runs on Railway CPU.

The callback exchanges a one-time code using PKCE, a browser-bound state and a signed assertion. The single Railway process holds encrypted session grants in memory for up to one hour of access. A restart clears them. Disconnect requests revocation. Expiring the local session does not revoke a provider-side grant. Users can remove access in [Modal account settings](https://modal.com/docs/guide/account) at any time.

The hosted worker uses the existing admission limits. One sandbox receives the public tabletop and fixed training code, the selected sensor mode and optional weights. It has a 900-second runtime cap. Startup and image preparation may take additional time. A forced disconnect may leave compute running until the provider stops it. Check the Modal dashboard before retrying. Railway accepts bounded JSON events and independently evaluates the selected actor in native MuJoCo. No OAuth tokens, signing keys or raw scans are sent to the sandbox. No training snapshots are saved to Vercel Blob.
