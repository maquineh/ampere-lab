@echo off
setlocal
cd /d "%~dp0"
if not defined KEYCLOAK_ISSUER (
  set "AMPERE_LOCAL=1"
  set "AMPERE_BIND=127.0.0.1"
  echo Local loopback only. Authentication disabled.
)
cargo run --release --locked --bin vector %* -- --serve
