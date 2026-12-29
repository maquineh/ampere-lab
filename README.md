# Ampere Lab 0.2 · RTX 3080 10 GB

No Windows x64 instale o driver NVIDIA, [Rust estável MSVC](https://rustup.rs/) com Build Tools C++ e [CUDA Toolkit 12.x](https://developer.nvidia.com/cuda-toolkit-archive) com NVRTC. Reabra o terminal. A primeira compilação baixa dependências do Cargo.

No PowerShell, nesta pasta, execute `.\testar.cmd`. Para selecionar o dispositivo CUDA 1 use `.\testar.cmd 32768 1`. Confira o nome impresso pelo programa. O padrão é dispositivo 0. Se houver erro de PTX incompatível confira a compatibilidade entre driver e Toolkit.

Linux com libnvrtc.so no caminho de bibliotecas e driver NVIDIA disponível ou Windows com CUDA no PATH

    cargo run --locked --release --features gpu -- 32768 0

Somente CPU

    cargo test --locked
    cargo run --locked --release

## Teste na RTX 3080 de 10 GB

    .\testar.cmd 32768 0 8 17

Ordem dos argumentos com os valores padrão acima

1. Número de vetores FP32 de 768 dimensões (5 a 524288)
2. Dispositivo CUDA (índice lógico)
3. Consultas por lote (1 a 128)
4. Total de consultas (1 a 4096)

A execução padrão envia uma base de 96 MiB uma vez. Executa produto escalar e cosseno na mesma instância em lotes de 8, 8 e 1. Compara todos os resultados com a CPU e verifica o vizinho mais próximo no cosseno. Os tempos incluem as cópias das consultas e resultados, excluindo validação e ranking em CPU. O custo inicial aparece separado. A validação completa pode levar mais tempo que a busca.

## API Rust com feature gpu

```rust
use ampere_lab::{GpuIndex, LabResult, top};
fn exemplo() -> LabResult<()> {
    let mut index = GpuIndex::new(&[1.,0.,0.,1.], 2, 8, 0)?;
    for q in [[1.,0.], [0.,1.]] {
        index.visit(&q, true, |offset, scores| {
            for (i, row) in scores.chunks_exact(2).enumerate() {
                println!("{} {:?}", offset+i, top(row, 1));
            }
        })?;
    }
    Ok(())
}
```

Mantenha GpuIndex vivo entre chamadas. O módulo, a base e os buffers são reutilizados até o descarte da instância. A VRAM não persiste após encerrar o processo. A função gpu da v0.1 continua disponível e recria o índice a cada chamada.

A base inteira deve caber na GPU. O planejamento limita os buffers a 8 GiB e desconta 1 GiB da memória livre medida após carregar o módulo. O lote diminui se necessário. Se nem uma consulta couber, a criação retorna erro. Outros processos ainda podem disputar memória. Para N linhas, D dimensões e lote L, os buffers ocupam 4 × (ND + L(D + N)) bytes em VRAM. A saída também usa 4LN bytes em RAM. A execução é síncrona e o callback recebe os resultados antes da reutilização.

Use embeddings FP32 finitos com magnitudes moderadas. Cosseno com vetor zero retorna zero. O teste físico adicional usa dispositivo 0 e dimensões pequenas.

    cargo test --locked --features gpu --lib resident::reuse -- --ignored
