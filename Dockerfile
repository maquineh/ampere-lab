FROM rust:1.98-bookworm AS builder
WORKDIR /build
COPY Cargo.toml Cargo.lock build.rs ./
COPY db/vector.proto db/vector.proto
COPY examples examples
COPY src src
RUN cargo build --release --locked --features gpu,onnx-cuda --bin vector

FROM nvidia/cuda:12.8.1-devel-ubuntu24.04
RUN mkdir /data && chown 10001:10001 /data
COPY --from=builder /build/target/release/vector /usr/local/bin/vector
ENV AMPERE_BIND=0.0.0.0 AMPERE_DB=/data/ampere.sqlite NVIDIA_DRIVER_CAPABILITIES=compute,utility
USER 10001:10001
EXPOSE 8080 50051
ENTRYPOINT ["/usr/local/bin/vector","--serve"]
