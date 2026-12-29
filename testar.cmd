@echo off
setlocal
cd /d "%~dp0"
where cargo >nul || (echo Instale Rust com Cargo & exit /b 1)
nvidia-smi -L || exit /b 1
if defined CUDA_PATH set "PATH=%CUDA_PATH%\bin;%PATH%"
where nvrtc64_120_0.dll || (echo Verifique o CUDA Toolkit 12.x no PATH & exit /b 1)
cargo test --locked --features gpu --lib || exit /b 1
cargo run --locked --release --features gpu -- %*
