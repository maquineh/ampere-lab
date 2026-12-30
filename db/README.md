# Ampere Lab 0.6 — servidor vetorial

Veja [configuração multi-tenant, GitLab e busca por texto](../V06.md). As instruções de coleção única abaixo pressupõem AMPERE_PROJECTS ausente.

O serviço usa Rust, Axum, Tonic e SQLite. Execute na raiz com Rust 1.98 e as ferramentas C++ do sistema. O build inclui protoc. Python é opcional para testes e utilitários. Antes de migrar uma base existente, pare os processos e faça backup do SQLite.

## Execução local

No Windows, use database.cmd ou database.cmd --features gpu. No Linux

    AMPERE_LOCAL=1 cargo run --release --locked --bin vector -- --serve

AMPERE_LOCAL=1 permite acesso sem autenticação apenas em loopback. O binário sem --serve mantém o protocolo de uma requisição JSON por linha da v0.4. A variável AMPERE_DB escolhe o arquivo do servidor. Cada arquivo representa uma coleção. Não execute o antigo db/service.py em paralelo. Ele é um adaptador legado sem autenticação.

## Keycloak, Docker NVIDIA e métricas

Use um cliente de API com audiência explícita. Inclua os papéis do realm no access token em realm_access.roles. O servidor exige assinatura RS256, kid, typ Bearer no payload, sub, iss, aud e exp. Valida nbf quando presente e consulta as chaves em KEYCLOAK_ISSUER/protocol/openid-connect/certs. O cache dura cinco minutos. Após rotação de chaves, aguarde a renovação ou reinicie o servidor.

| Papel | Acesso |
|---|---|
| ampere-read | Busca REST, gRPC e MCP |
| ampere-write | Upsert e exclusão REST ou gRPC |
| ampere-metrics | GET /metrics |

GET /health é público. Papéis são independentes e abrangem a coleção inteira. Filtros de metadados não isolam usuários nem projetos. Não use dados de repositórios com permissões distintas na mesma coleção. Use TLS em um proxy confiável antes de qualquer exposição externa. Os sockets do processo usam HTTP e gRPC sem TLS.

Com driver NVIDIA, Container Toolkit e Compose, configure um issuer HTTPS acessível pelo contêiner. Exemplo PowerShell

~~~powershell
$env:KEYCLOAK_ISSUER = 'https://keycloak.example.org/realms/lab'
$env:KEYCLOAK_AUDIENCE = 'ampere-api'
$env:AMPERE_GPU_ID = '0'
docker compose up --build
~~~

O Compose publica as portas somente no host local e grava em volume nomeado. O modo local anônimo é recusado quando o processo escuta fora do loopback. O exemplo [Prometheus](prometheus.yml) pressupõe coleta no host. Ajuste token_url, audiência e segredo para a conta de serviço com ampere-metrics. Os contadores incluem requisições ao motor, falhas, recusas de autorização, tempo acumulado em microssegundos, ampere_gpu_hits_total e ampere_gpu_loads_total.

AMPERE_WORKERS de 1 a 8 controla leitores concorrentes (padrão 1). Cada trabalhador mantém uma cópia em RAM, conexão própria e fila de 16 operações. Escritas e GPU passam pelo primeiro trabalhador. Em modo autenticado envie Authorization com o valor Bearer seguido do access token em HTTP ou nos metadados do gRPC.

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

Operações disponíveis incluem upsert com items, delete com id, e search. Export fica restrito ao processo local via stdin. A resposta contém result.

## MCP

Use POST /mcp com JSON-RPC 2.0, protocolo 2025-06-18 e transporte HTTP sem estado. O endpoint aceita initialize, notifications/initialized, ping, tools/list e tools/call. A ferramenta vector_search é somente leitura. Configure o cliente para enviar o mesmo bearer token. Clientes de navegador com cabeçalho Origin são recusados.

~~~json
{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"vector_search","arguments":{"mode":"hnsw","vector":[1,0,0,0,0,0,0,0],"k":5,"ef":64}}}
~~~

## Como escolher a busca

| mode | Cálculo |
|---|---|
| flat | Busca exata por cosseno FP32 em todas as listas |
| ivf | IVF-Flat com produto escalar FP32 em vetores normalizados |
| pq | IVF-PQ global sem resíduos, até oito subvetores, até 64 centroides por subvetor |
| rerank | Recalcula em FP32 os 16 × K melhores candidatos PQ |
| hnsw | Grafo multicamada com M=12, ef de 1 a 4096 (padrão 64). Se o filtro deixar menos de K vizinhos, usa busca exata filtrada |
| gpu | Seleção de listas na CPU e ranking por TensorIndex FP16 no dispositivo 0 |

K padrão 5, máximo 100. Probes padrão 4, máximo 64. Mais probes examinam mais listas. Filtros seletivos podem devolver menos que K correspondências. Use flat quando precisar de cobertura completa. Para gpu, compile com --features gpu e use dimensões múltiplas de 8, K até 32 e no máximo dois milhões de candidatos. O modo gpu mantém a base inteira em FP16 na VRAM. A máscara de candidatos muda a cada consulta e é aplicada antes da seleção Top-K. A GEMM ainda percorre a base completa. O limite planejado dos buffers é 8 GiB com margem de 1 GiB livre. Não há paginação nem fallback se a base não couber. A primeira consulta após uma escrita ou alteração externa recarrega a base. Use duas consultas com filtros diferentes sem escrita entre elas e confira os contadores de carga e acerto.

## Persistência e custo de escrita

Cada lote atualiza os documentos, as listas IVF, os códigos PQ e as ligações do grafo na mesma transação. A tabela snapshot05 armazena os índices em um blob JSON sem duplicar os vetores. Após reinício o motor recupera esses vetores da tabela embeddings. A primeira carga da v0.4 treina os índices. Escritas externas em embeddings invalidam o snapshot por triggers. PRAGMA data_version sinaliza alterações entre conexões.

A manutenção em memória é incremental. A exclusão compacta IDs internos e a gravação reserializa o snapshot completo. Cargas grandes em relação aos centroides existentes podem provocar novo treino até 64 listas. Prefira lotes. A capacidade é limitada também pela RAM, pelo tamanho máximo de um blob SQLite e pelo tempo de treino.

## PostgreSQL e pgvector

Prepare um banco de teste com a extensão vector habilitada. Defina DATABASE_URL no ambiente e selecione o mesmo AMPERE_DB usado pelo servidor. Não grave credenciais no repositório.

    python db/postgres.py push
    python db/postgres.py pull

Push copia SQLite para ampere_vectors e pull faz o inverso. Ambas sobrescrevem IDs coincidentes e preservam registros ausentes na origem. Exclusões não se propagam. A transferência carrega a coleção inteira em RAM. Use dados homogêneos e uma tabela dedicada.

## Testes e benchmark

    cargo test --locked
    cargo build --release --locked --bin vector
    python -m pip install -r db/requirements.txt
    python db/test_native.py
    python db/test_db.py
    python db/compare.py

O teste nativo precisa das portas 8080 e 50051 livres. Ele gera uma chave temporária e simula o endpoint JWKS localmente. Para testar fisicamente a reutilização da VRAM com CUDA 12, cuBLAS e NVRTC

    cargo test --locked --features gpu --bin vector filtered_reuse -- --ignored
    cargo build --release --locked --features gpu --bin vector

Defina AMPERE_BENCH_GPU=1 para incluir GPU no compare.py após o build CUDA. DATABASE_URL ativa a comparação em tabela temporária com pgvector habilitado e suporte HNSW.

Ensaio local em CPU com 4096 vetores sintéticos de 64 dimensões, 100 consultas, seed 42, K=10, 64 listas e 8 probes. HNSW usou M=12, ef de construção e busca 64. Referência exata NumPy. Tempos excluem treino e uma consulta de aquecimento. Ampere inclui IPC e JSON, FAISS roda no processo em uma thread e pgvector inclui TCP local. Os números representam uma execução, sem GPU.

| Método | P50 ms | P95 ms | Recall@10 |
|---|---:|---:|---:|
| Ampere flat | 0.336 | 0.420 | 1.000 |
| Ampere ivf | 0.091 | 0.141 | 0.449 |
| Ampere pq | 0.078 | 0.109 | 0.192 |
| Ampere rerank | 0.092 | 0.125 | 0.440 |
| Ampere HNSW | 0.244 | 0.315 | 0.834 |
| FAISS FlatIP | 0.028 | 0.034 | 1.000 |
| FAISS IVF | 0.013 | 0.018 | 0.451 |
| FAISS HNSW | 0.029 | 0.032 | 0.884 |
| pgvector exato | 0.432 | 0.657 | 1.000 |
| pgvector IVF | 0.103 | 0.191 | 0.467 |
| pgvector HNSW | 0.246 | 0.564 | 0.925 |
