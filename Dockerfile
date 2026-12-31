FROM node:24-bookworm-slim AS frontend
WORKDIR /app
COPY package*.json ./
RUN npm ci
COPY . .
RUN VITE_MORPHEUS_HOSTED=1 npm run build && cp -R public/. dist/

# Never copy local models or visitor data. Verify only the supported G1 demo
# assets in a separate layer, independent of the frontend and native packages.
FROM python:3.12-slim-bookworm AS chore-assets
WORKDIR /app
COPY pipeline/training/prepare.py pipeline/training/prepare_vision.py pipeline/training/vision_assets.json pipeline/training/prepare_hosted_chore.py ./pipeline/training/
RUN python -m pipeline.training.prepare_hosted_chore

# Keep native training on the same physics version as the local trainer.
# The kitchen service and its saved fixtures still use MuJoCo 3.17.
FROM python:3.12-slim-bookworm AS trainer
RUN python -m venv /opt/arm && /opt/arm/bin/pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    "torch==2.15.0+cpu" "mujoco==4.1.0" "numpy>=2,<3"
RUN /opt/arm/bin/pip install --timeout 90 --no-cache-dir "modal[oauth]==1.6.4"
RUN /opt/arm/bin/pip install --timeout 90 --no-cache-dir \
    "scipy==1.18.1" "Pillow>=11,<13" "aiohttp>=3.11,<4"

FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 MUJOCO_GL=egl MORPHEUS_COLLIDER_PATH=/app/output/kitchen/collider.glb
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libegl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-assets.txt ./
RUN pip install --no-cache-dir -r requirements-assets.txt
RUN pip install --timeout 90 --no-cache-dir "PyJWT[crypto]==2.15.1"
COPY --from=trainer /opt/arm /opt/arm
ENV MORPHEUS_ARM_PYTHON=/opt/arm/bin/python MORPHEUS_DISCOVERY_PYTHON=/opt/arm/bin/python
COPY --from=chore-assets /app/.morpheus/assets ./.morpheus/assets
COPY src/web-arm/model.json src/web-arm/LICENSE.txt ./src/web-arm/
COPY pipeline ./pipeline
COPY licenses ./licenses
COPY rollouts ./rollouts
COPY output /seed-output
COPY --from=frontend /app/dist ./dist
CMD ["python", "-m", "pipeline.hosted"]
