# Ampere Lab 0.4 — guia local

Execute na raiz do repositório em um ambiente Python 3.12 isolado. No Windows, database.cmd automatiza a instalação. No Linux use os comandos abaixo.

    python -m pip install -r db/requirements.txt
    cargo build --locked --release --bin vector
    python db/test_db.py
    python db/service.py

O binário vector recebe um caminho SQLite e aceita uma requisição JSON por linha no stdin. O serviço Python gerencia um processo Rust e serializa as chamadas. AMPERE_DB seleciona o arquivo. Há uma coleção por arquivo. Use apenas em ambiente local confiável. Os servidores escutam em loopback sem autenticação ou TLS. Filtros de metadados não controlam permissões.

## REST no PowerShell

Em outro terminal, com o serviço ativo

~~~powershell
$api = 'http://127.0.0.1:8080'
$body = '{"items":[{"id":"doc1","vector":[1,0,0,0,0,0,0,0],"metadata":{"project":"one"}},{"id":"doc2","vector":[0,1,0,0,0,0,0,0]}]}'
Invoke-RestMethod "$api/vectors" -Method Post -ContentType application/json -Body $body
$query = '{"vector":[1,0,0,0,0,0,0,0],"k":1,"mode":"flat","filter":{"project":"one"}}'
Invoke-RestMethod "$api/search" -Method Post -ContentType application/json -Body $query
Invoke-RestMethod "$api/vectors/doc1" -Method Delete
~~~

POST aceita até 16 MiB. IDs são strings. Upsert substitui o registro inteiro por ID em uma transação por lote. Vetores devem ser finitos, não nulos e ter entre 1 e 8192 dimensões iguais. O filtro combina igualdades de campos de primeiro nível com AND. Use metadados textuais para interoperabilidade com gRPC.

## gRPC

Contrato em [vector.proto](vector.proto). Use google.protobuf.Struct com o mesmo corpo REST e o campo op. Exemplo com grpcurl

    grpcurl -plaintext -import-path db -proto vector.proto -d '{"op":"search","mode":"ivf","vector":[0,1,0,0,0,0,0,0],"k":1}' 127.0.0.1:50051 ampere.Database/Execute

Operações disponíveis incluem upsert com items, delete com id, search e export. A resposta contém result. O teste test_db.py executa uma operação REST seguida de consulta gRPC e exclusão REST.

## Como escolher a busca

| mode | Cálculo |
|---|---|
| flat | Busca exata por cosseno FP32 em todas as listas |
| ivf | IVF-Flat com produto escalar FP32 em vetores normalizados |
| pq | IVF-PQ global sem resíduos, até oito subvetores, até 64 centroides por subvetor |
| rerank | Recalcula em FP32 os 16 × K melhores candidatos PQ |
| gpu | Seleção de listas na CPU e ranking por TensorIndex FP16 no dispositivo 0 |

K padrão 5, máximo 100. Probes padrão 4, máximo 64. Mais probes examinam mais listas. Filtros seletivos podem devolver menos que K correspondências. Use flat quando precisar de cobertura completa. Para gpu, compile com --features gpu e use dimensões múltiplas de 8, K até 32 e no máximo dois milhões de candidatos. O conjunto filtrado é enviado a cada consulta. A API Rust TensorIndex continua disponível para reutilização de VRAM.

SQLite persiste os documentos originais. A primeira consulta após abrir ou alterar a base reconstrói em RAM os índices com treino determinístico em até 2048 amostras. Use lotes de gravação. Os originais ficam em memória junto dos códigos PQ. A versão é experimental, com custo alto de reconstrução para grandes bases.

## PostgreSQL e pgvector

Prepare um banco de teste com a extensão vector habilitada. Defina DATABASE_URL no ambiente e selecione o mesmo AMPERE_DB usado pelo servidor. Não grave credenciais no repositório.

    python db/postgres.py push
    python db/postgres.py pull

Push copia SQLite para ampere_vectors e pull faz o inverso. Ambas sobrescrevem IDs coincidentes e preservam registros ausentes na origem. Exclusões não se propagam. A transferência carrega a coleção inteira em RAM. Use dados homogêneos e uma tabela dedicada.

## Benchmark reproduzível

    python db/compare.py

Com DATABASE_URL, cria uma tabela PostgreSQL temporária para medir pgvector. Sem essa variável, executa Ampere e FAISS. Uma execução local em CPU com PostgreSQL 16.2, FAISS 1.16.1, seed 42, 4096 linhas de 64 dimensões, 100 consultas independentes, K=10, 64 listas e 8 probes produziu os números abaixo. O treino e uma consulta de aquecimento ficam fora da medição. A referência é a busca densa NumPy. FAISS roda em processo com uma thread, Ampere inclui JSON e IPC e pgvector inclui TCP local. Os tempos refletem esses custos distintos.

| Método | P50 ms | P95 ms | Recall@10 |
|---|---:|---:|---:|
| Ampere flat | 0.334 | 0.481 | 1.000 |
| Ampere ivf | 0.087 | 0.225 | 0.449 |
| Ampere pq | 0.067 | 0.203 | 0.192 |
| Ampere rerank | 0.095 | 0.252 | 0.440 |
| FAISS FlatIP | 0.020 | 0.075 | 1.000 |
| FAISS IVFFlat | 0.009 | 0.021 | 0.451 |
| pgvector exato | 0.517 | 0.898 | 1.000 |
| pgvector IVF | 0.172 | 0.322 | 0.470 |

Este ensaio usa dados aleatórios. Meça recall e latência nos embeddings do seu projeto antes de escolher o índice. Para medir a GPU use benchmark.cmd, que exercita diretamente a biblioteca CUDA.
