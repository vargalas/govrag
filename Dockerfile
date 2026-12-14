# GovRAG's one image (D6.1-03): every service and job runs `govrag <command>` from it. It is built
# under two names, govrag-app:local and govrag-ui:local, by scripts/package.sh up, which first
# writes the two inputs under build/package/ on the host:
#   requirements.txt  the lock's runtime packages with their hashes (D6.1-04)
#   dist/             the project's own wheel, built on the host (D6.1-05)
# There is no syntax directive on purpose: it makes Docker fetch a frontend image, which nobody
# approved (D6.1-02). Nothing else is installed: no apt, no curl, no uv.
FROM python:3.12.16-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV GOVRAG_CONTAINER=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# The user: uid and gid 10001, no shell, no home. /etc/govrag-image is the marker that, with
# GOVRAG_CONTAINER=1 on Linux, says "this is the package's image" (D6.1-07). The four folders are
# mount points (D6.1-13): a fresh named volume takes its owner from the folder it is mounted on.
RUN groupadd --gid 10001 govrag \
 && useradd --uid 10001 --gid 10001 --home-dir /nonexistent --no-create-home \
            --shell /usr/sbin/nologin govrag \
 && touch /etc/govrag-image \
 && mkdir -p /models /certs /app/docs/evidence /app/data/evaluation \
 && chown 10001:10001 /models /certs /app/docs/evidence /app/data/evaluation

WORKDIR /app

# The dependencies: the hashed requirements only, wheels only, nothing resolved (D6.1-04).
COPY build/package/requirements.txt /build/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --require-hashes --only-binary=:all: --no-deps -r /build/requirements.txt \
 && rm -f /build/requirements.txt

# The project's own wheel: no index, no dependencies (D6.1-05).
COPY build/package/dist/ /build/dist/
RUN python -m pip install --no-deps --no-index /build/dist/*.whl \
 && rm -rf /build

COPY data/corpus /app/data/corpus
COPY data/records /app/data/records
COPY data/lookup /app/data/lookup

USER 10001:10001

# Last, so that a new revision changes no layer above. A build without the arguments is labelled
# dirty, and the package check does not run on it (D6.1-03).
ARG GOVRAG_REVISION=unknown
ARG GOVRAG_TREE=dirty
LABEL org.opencontainers.image.revision="${GOVRAG_REVISION}" \
      org.govrag.tree="${GOVRAG_TREE}"

# No health check here: the image has five roles, so each service's check is in the Compose file
# (D6.1-14).
ENTRYPOINT ["govrag"]
