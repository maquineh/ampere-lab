# Ampere Lab 0.9 · RTX 3080 10 GB

**[v0.9 · Grafo persistente, HTTP, MCP, Merge Requests, SonarQube, Vue 3, GPU e benchmark](V09.md)**

**[v0.8 · GraphRAG, impacto entre projetos, reranking ONNX, Ollama, webhooks e painel de GPU](V08.md)**

**[v0.7 · MiniLM ONNX, CUDA, sincronização GitLab e busca federada](V07.md)** — No Windows use `neural.cmd cpu` ou `neural.cmd cuda`. Os comandos antigos abaixo usam hashing por padrão.

[Guia da v0.6](V06.md) · [Painel Vue](dashboard/) · [SDKs](sdk/) · [Replicação RustFS](ops/)

A v0.6 acrescenta escopo por tenant e projeto GitLab, embeddings locais, busca híbrida BM25 + cosseno e importação do Graphify. O modo anterior de coleção única continua disponível. Para ativar isolamento, configure AMPERE_PROJECTS antes de iniciar o serviço.

Local vector database with a Rust search engine, SQLite persistence, native REST/gRPC, HNSW, MCP, Keycloak, Prometheus and optional CUDA ranking. See [setup, protocol and benchmark](db/README.md).

## Banco vetorial local

No Windows com Rust e Build Tools C++, execute no PowerShell

    .\database.cmd

Para habilitar também a opção de busca GPU com CUDA 12 e cuBLAS

    .\database.cmd --features gpu

Sem KEYCLOAK_ISSUER o script ativa o modo local sem autenticação, acessível pelo próprio computador. O servidor usa REST e MCP na porta 8080 e gRPC na 50051. O arquivo ampere.sqlite fica no diretório do projeto. A busca padrão continua sendo IVF-Flat na CPU. Escolha o modo hnsw ou gpu em cada requisição.

- [Servidor Rust, Docker NVIDIA, autenticação, métricas e benchmarks](db/README.md)
- [Contrato gRPC](db/vector.proto)
- [Compose com GPU](compose.yaml)

## Busca GPU residente no banco

Com `mode="gpu"`, o processo `vector` mantém a base FP16 e os buffers CUDA para buscas sucessivas no mesmo snapshot do SQLite. Alterar a consulta, o filtro, K ou probes reutiliza a alocação. Se a coleção exceder o orçamento de VRAM, o worker percorre as páginas que contêm candidatos. Consulte o [guia de memória, testes e comparação com FAISS e pgvector](db/README.md).

## Biblioteca CUDA da v0.3


Rust + CUDA vector search. The FP16 index keeps normalized embeddings on device, runs cuBLAS GEMM with FP32 accumulation and returns only the best K matches. The original FP32 path remains available.

## Benchmark FP16 no Windows

Instale Rust MSVC x64, Build Tools C++, driver NVIDIA e CUDA Toolkit 12.x com cuBLAS e NVRTC no PATH. Na raiz do projeto execute no PowerShell

    .\benchmark.cmd
    .\benchmark.cmd 524288 0 32 129 10 20

No Linux com as bibliotecas CUDA disponíveis

    cargo run --release --locked --features gpu --example bench3080 -- 32768 0 32 129 10 20

| Argumento em ordem | Padrão | Intervalo |
|---|---:|---|
| Vetores de 768 dimensões | 32768 | 32 a 1000000 |
| Dispositivo CUDA | 0 | índice lógico |
| Consultas por stream em cada rodada de lotes | 32 | 1 a 128 |
| Consultas por chamada | 129 | 1 a 4096 |
| K | 10 | 1 a 32 |
| Repetições medidas | 20 | 1 a 10000 |

O programa separa a preparação da base, valida a primeira chamada e executa mais duas para aquecimento. QPS mede consultas por segundo. P50 e P95 medem a chamada inteira com conversão de consultas, transferências, GEMM e seleção. A validação compara até oito consultas com a CPU em FP32. A primeira é idêntica à primeira linha da base. Recall@K informa a fração dos vizinhos de referência recuperados e pode cair com o arredondamento. O teste falha se o erro absoluto de uma pontuação verificada ultrapassar 0,005.

## TensorIndex

Use ampere_lab::tensor::TensorIndex com a feature gpu. Crie o índice com TensorIndex::new(&base, dimensao, k, lote, dispositivo) e reutilize index.search(&consultas). A saída contém K pares (índice, pontuação) por consulta em ordem decrescente, com desempate pelo menor índice. Dimensões múltiplas de 8 até 8192. Linhas nulas ficam zeradas.

- O índice normaliza na CPU antes de converter para FP16. Para 524288 × 768 a base ocupa 768 MiB na GPU, fora buffers e contexto. A entrada em RAM permanece FP32.
- Dois streams independentes processam até dois lotes simultaneamente. As cópias entre CPU e GPU são síncronas. O tamanho do lote diminui conforme a memória disponível. O planejamento limita buffers a 8 GiB e desconta 1 GiB da memória livre. Bibliotecas podem alocar memória extra.
- A operação GemmEx solicita o algoritmo Tensor Op com acumulação FP32. A escolha final do kernel cabe à cuBLAS. Para confirmar a atividade dos Tensor Cores, capture a GEMM no NVIDIA Nsight Compute e examine a utilização do pipeline Tensor.
- Dois passes de redução selecionam os melhores resultados de blocos de 2048 candidatos e depois mesclam os vencedores. Só IDs e pontuações finais voltam ao host.

Para testar empates, último bloco parcial e reutilização na GPU 0

    cargo test --locked --features gpu --lib -- --ignored

## Caminho FP32 da v0.2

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
