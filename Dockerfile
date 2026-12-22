# syntax=docker/dockerfile:1
# Match the channel in rust-toolchain.toml.
FROM rust:1.85-slim-bookworm AS builder

# ort-sys downloads ONNX Runtime with native-tls. Linking needs libstdc++.
# hadolint ignore=DL3008
RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ libssl-dev pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY rust-toolchain.toml ./
COPY contracts/ contracts/
COPY crates/ crates/
COPY benchmarks/hub_card_map.json benchmarks/
RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,target=/src/target,sharing=locked \
    cargo build --release --locked -p scm-cli \
    && install -D -m 0755 target/release/scm /out/scm

FROM debian:bookworm-slim

LABEL org.opencontainers.image.title="Small Classification Models" \
      org.opencontainers.image.source="https://github.com/nathanBurg/small-classification-models" \
      org.opencontainers.image.licenses="Apache-2.0"

# Keep the base CA bundle. scm uses rustls with the system trust store for Hub HTTPS.
# hadolint ignore=DL3008
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /out/scm /usr/local/bin/scm
# License texts and third-party notices for the binary and its statically linked ONNX Runtime.
COPY LICENSE /usr/share/licenses/scm/LICENSE
COPY licenses/ /usr/share/licenses/scm/licenses/
# Supply the model as a read-only mount at /model.
USER 10001:10001
RUN ["scm", "--version"]
EXPOSE 8000
ENTRYPOINT ["scm", "serve", "/model", "--host", "0.0.0.0", "--allow-remote", "--port", "8000"]
