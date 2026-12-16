# EmberCast: one image for API, training and tests.
# GPU: --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu121

ARG GDAL_VERSION=3.12.0
FROM ghcr.io/osgeo/gdal:ubuntu-full-${GDAL_VERSION}

# cpu (default) or a CUDA index
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

ENV DEBIAN_FRONTEND=noninteractive \
    MPLCONFIGDIR=/tmp/matplotlib \
    TMPDIR=/tmp \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1

WORKDIR /app

# base image's Arrow apt source has a stale key that breaks apt get update;
# refresh it via Apache's apt source package. codename must match GDAL base.
ARG UBUNTU_CODENAME=noble
RUN mkdir -p /tmp/arrow-fix \
    && mv /etc/apt/sources.list.d/*arrow* /tmp/arrow-fix/ 2>/dev/null; \
    apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates wget \
    && ( \
         wget -q -O /tmp/arrow-fix/apache-arrow-apt-source.deb \
           "https://apache.jfrog.io/artifactory/arrow/ubuntu/apache-arrow-apt-source-latest-${UBUNTU_CODENAME}.deb" \
         && apt-get install -y -V /tmp/arrow-fix/apache-arrow-apt-source.deb \
         && echo "Arrow apt source refreshed with current signing key." \
       ) || echo "WARNING: could not refresh the Arrow apt source (network or URL changed since this Dockerfile was written). Continuing without it - GDAL's already-compiled Arrow/Parquet support is unaffected, only NEW installs/updates of Arrow packages would need this repo." \
    && rm -rf /tmp/arrow-fix \
    && rm -rf /var/lib/apt/lists/*

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3-pip python3-dev build-essential curl \
    && rm -rf /var/lib/apt/lists/*

# separate install keeps CUDA wheels out of CPU builds.
RUN pip3 install --ignore-installed --index-url ${TORCH_INDEX} torch

# replace the base image's system numpy (flag confined to this line).
RUN pip3 install --ignore-installed numpy

# bindings must match libgdal exactly; ".*" allows PyPI post releases.
# force reinstall + remove the apt osgeo, which was built against NumPy 1.x.
RUN pip3 install --force-reinstall --no-deps \
      "gdal==$(gdal-config --version 2>/dev/null || echo ${GDAL_VERSION}).*" \
    && rm -rf /usr/lib/python3/dist-packages/osgeo*

# sources stay flat in /app.
COPY python/requirements.txt .
# no --ignore-installed here, and constrain transitive gdal, so the pin holds.
RUN GDAL_VER="$(gdal-config --version 2>/dev/null || echo ${GDAL_VERSION})" \
    && echo "gdal==${GDAL_VER}.*" > /tmp/constraints.txt \
    && echo "Pinning transitive gdal to ${GDAL_VER}.* to match libgdal" \
    && grep -vE '^(torch|gdal)$' requirements.txt > /tmp/req.txt \
    && pip3 install -c /tmp/constraints.txt -r /tmp/req.txt

COPY python/*.py ./
COPY docker-entrypoint.sh /usr/local/bin/entrypoint
# the released model, if it was downloaded into checkpoints/ before the build (the image workflow does)
COPY checkpoints/ ./checkpoints/
RUN chmod +x /usr/local/bin/entrypoint \
    && mkdir -p /tmp/matplotlib /app/checkpoints /app/tmp \
    && chmod -R 777 /tmp

# fail the build on a broken import (see python/build_check.py)
RUN python3 build_check.py

EXPOSE 8000
ENTRYPOINT ["entrypoint"]
CMD ["api"]
