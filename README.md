# Ampere Lab 0.1 · RTX 3080 10 GB

No Windows x64 instale o driver NVIDIA, [Rust estável MSVC](https://rustup.rs/) com Build Tools C++ e [CUDA Toolkit 12.x](https://developer.nvidia.com/cuda-toolkit-archive) com NVRTC. Reabra o terminal. A primeira compilação baixa dependências do Cargo.

No PowerShell, nesta pasta, execute `.\testar.cmd`. Para selecionar o dispositivo CUDA 1 use `.\testar.cmd 32768 1`. Confira o nome impresso pelo programa. O padrão é dispositivo 0. Se houver erro de PTX incompatível confira a compatibilidade entre driver e Toolkit.

Linux com libnvrtc.so no caminho de bibliotecas e driver NVIDIA disponível ou Windows com CUDA no PATH

    cargo run --locked --release --features gpu -- 32768 0

Somente CPU

    cargo test --locked
    cargo run --locked --release

## Interpretação

Uma consulta é a cópia da linha 2 (índice começa em zero) de uma base sintética gerada com semente 42. A busca por cosseno deve recuperar 2 em primeiro lugar. O programa verifica cada resultado com tolerância absoluta 1e-4 mais relativa 1e-5 e falha se houver divergência. O top 5 é calculado na CPU fora dos tempos. Empates próximos podem mudar a ordem.

A base usa 96 MiB em FP32 para 32768 linhas de 768 dimensões. Com 524288 linhas chega a 1536 MiB, além do contexto e das saídas. Comece pelo padrão. Cada tempo CUDA inclui preparação, compilação NVRTC, alocação, cópias e execução. A CPU usa uma thread. Este teste mede uma chamada completa. Para medir vazão em produção mantenha os dados na GPU e repita consultas após aquecimento.

## API

cpu(a,b,d,cos) e gpu(a,b,d,cos,device) recebem matrizes por linhas de largura d. Retornam uma matriz com uma linha por consulta e uma coluna por candidato. false calcula A × Bᵀ, true calcula cosseno (zero para vetor nulo). Use entradas finitas de pequena magnitude. top recebe uma linha e k. Para várias consultas divida em lotes para limitar a memória da saída. O kernel usa um bloco por par e redução em memória compartilhada. A versão inicial não inclui integração com banco ou grafo.
