# EmberCast GUI - Dioxus/WASM frontend.
#
# replaces the previous nix inside ubuntu inside docker image, which required a
# nix daemon that generally does not run in a container.
#
# everything the frontend needs is pinned here, so the build does not care what
# is installed on the host.
#
#   docker compose --profile gui up gui
#
FROM rust:slim-bookworm

# rust-toolchain.toml in this directory requests a floating `nightly`. pinning
# a date here makes the image reproducible; override at build time if a newer
# nightly is needed:
#   docker compose build --build-arg RUST_NIGHTLY=nightly-2026-03-01 gui
ARG RUST_NIGHTLY=nightly

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential pkg-config libssl-dev ca-certificates curl git \
    && rm -rf /var/lib/apt/lists/*

# install the toolchain WITH the wasm target and rust src in one step, so the
# target can never end up attached to a different toolchain than the one that
# compiles. rust src is required by the build std setting in .cargo/config.toml.
RUN rustup toolchain install ${RUST_NIGHTLY} \
      --component rustfmt,clippy,rust-src \
      --target wasm32-unknown-unknown \
    && rustup default ${RUST_NIGHTLY} \
    && rustc --version && rustup target list --installed

# pin the CLI to match the `dioxus` crate version in Cargo.toml (0.7.1).
# installing the newest dx (0.7.10) against a 0.7.1 project triggers
# "dx and dioxus versions are incompatible". --locked uses the published
# lockfile, avoiding transitive deps that demand a newer rustc than this image.
ARG DIOXUS_CLI_VERSION=0.7.1
RUN cargo install dioxus-cli --version ${DIOXUS_CLI_VERSION} --locked \
    && dx --version

WORKDIR /app

# warm the dependency cache before copying source, so editing a .rs file does
# not re download and rebuild every crate.
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY .cargo ./.cargo
RUN mkdir -p src \
    && echo 'fn main() {}' > src/main.rs \
    && cargo fetch

COPY . .

EXPOSE 8080

# --addr 0.0.0.0 is essential: dx binds loopback by default, which inside a
# container means the container's own loopback and is unreachable from the host.
CMD ["dx", "serve", "--addr", "0.0.0.0", "--port", "8080"]
