# Ampere Lab 0.5 — guia local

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

K padrão 5, máximo 100. Probes padrão 4, máximo 64. Mais probes examinam mais listas. Filtros seletivos podem devolver menos que K correspondências. Use flat quando precisar de cobertura completa. Para gpu, compile com --features gpu e use dimensões múltiplas de 8, K até 32 e no máximo dois milhões de candidatos. O snapshot do worker é dono do índice CUDA, criado na primeira consulta GPU com candidatos. A seleção IVF e o filtro por igualdade continuam na CPU. Na GPU, a GEMM cobre o intervalo entre o primeiro e o último candidato de cada página visitada. O ranking lê apenas posições elegíveis. Candidatos esparsos podem ampliar o custo da GEMM. Empates em FP16 favorecem a menor posição no snapshot, carregado em ordem de ID SQLite.

O worker usa um stream para as consultas serializadas. O limite de buffers é o menor entre 8 GiB e a memória livre menos 1 GiB, consultada após criar o módulo e o handle cuBLAS. O cálculo inclui base FP16, consulta, scores FP32, IDs de seleção, buffers de redução e vencedores. Driver, cuBLAS e outros processos também podem usar VRAM. Se nem uma linha couber, a busca devolve erro.

Quando a coleção cabe em uma página, o upload da base ocorre uma vez por snapshot usado na GPU. Páginas comportam até dois milhões de linhas. Em coleções maiores, apenas uma página permanece residente, e o worker reutiliza a alocação para as demais. Revisitar uma página substituída exige novo upload. O carregamento usa blocos de até 1 MiB de entrada FP32 mais a conversão FP16 temporária. Os índices CPU continuam em RAM.

O worker invalida o snapshot após um upsert ou delete efetivo confirmado. Um lote revertido preserva o anterior. A cada busca, uma transação de leitura verifica `PRAGMA data_version` para detectar commits de outras conexões. Ao reconstruir o índice, lê as linhas na mesma transação e libera a leitura antes do treino IVF/PQ. Uma busca em andamento usa o snapshot que abriu.

SQLite persiste os documentos originais. A primeira consulta após abrir ou alterar a base reconstrói em RAM os índices com treino determinístico em até 2048 amostras. Use lotes de gravação. Os originais ficam em memória junto dos códigos PQ. A versão é experimental, com custo alto de reconstrução para grandes bases.

## PostgreSQL e pgvector

Prepare um banco de teste com a extensão vector habilitada. Defina DATABASE_URL no ambiente e selecione o mesmo AMPERE_DB usado pelo servidor. Não grave credenciais no repositório.

    python db/postgres.py push
    python db/postgres.py pull

Push copia SQLite para ampere_vectors e pull faz o inverso. Ambas sobrescrevem IDs coincidentes e preservam registros ausentes na origem. Exclusões não se propagam. A transferência carrega a coleção inteira em RAM. Use dados homogêneos e uma tabela dedicada.

## Benchmark reproduzível

Compile o worker em release e instale as dependências indicadas acima. Para incluir pgvector, configure `DATABASE_URL` para um PostgreSQL de teste com a extensão `vector` habilitada e permissão para criar tabelas temporárias. O script mede FAISS na CPU com uma thread e busca exata e IVF no pgvector.

    python db/compare.py

Para incluir o worker GPU na RTX 3080, use CUDA Toolkit 12.x com cuBLAS e NVRTC disponíveis no PATH. Execute na raiz do projeto com o ambiente Python ativo.

    cargo build --locked --release --features gpu --bin vector
    python db/compare.py --gpu --rows 4096 --dim 64 --queries 100

Para medir o efeito da mudança na mesma placa, prepare o binário do commit-base em outro worktree. No PowerShell, use

    git worktree add --detach ../ampere-lab-v04 9752876ad0183c902b84c3bae92f3e594a050dbd
    cargo build --manifest-path ../ampere-lab-v04/Cargo.toml --target-dir ../ampere-lab-v04/target --locked --release --features gpu --bin vector
    python db/compare.py --gpu --baseline-worker ../ampere-lab-v04/target/release/vector.exe

O comparativo usa a mesma base FP32 normalizada e as mesmas consultas para todos os motores. Uma consulta dedicada mede a primeira chamada após o preparo CPU e o treino dos índices. Para o modo GPU, essa chamada inclui a inicialização CUDA e o primeiro upload. P50 e P95 medem as consultas seguintes, uma por vez, até a entrega dos IDs. Recall@10 usa os dez primeiros IDs do produto escalar exato NumPy. Ampere inclui serialização JSON e IPC, pgvector inclui o trajeto até o PostgreSQL e FAISS roda no processo Python. O conjunto padrão usa seed 42, 4096 × 64, 100 consultas medidas e 8 de 64 listas. O treino IVF de cada motor pode produzir listas diferentes.

### Medição da v0.5 em CPU

Uma execução em Linux x86_64, AMD EPYC 9V45, Python 3.12.16, NumPy 2.6.0, FAISS CPU 1.16.1, PostgreSQL 16.2 por TCP local e pgvector 0.6.2. Worker em release, OpenBLAS com uma thread e parâmetros padrão. Tempos em milissegundos.

| Método | Primeira consulta | P50 | P95 | Recall@10 |
|---|---:|---:|---:|---:|
| Ampere 0.5 flat | 0.965 | 0.337 | 0.430 | 1.000 |
| Ampere 0.5 ivf | 0.227 | 0.104 | 0.141 | 0.447 |
| Ampere 0.5 pq | 0.172 | 0.090 | 0.117 | 0.192 |
| Ampere 0.5 rerank | 0.332 | 0.100 | 0.127 | 0.438 |
| FAISS CPU IndexFlatIP | 0.066 | 0.017 | 0.019 | 1.000 |
| FAISS CPU IndexIVFFlat | 0.056 | 0.008 | 0.011 | 0.449 |
| pgvector exact | 2.140 | 0.444 | 0.772 | 1.000 |
| pgvector IVF | 0.328 | 0.109 | 0.161 | 0.460 |

A medição física da RTX 3080 está pendente. Para verificar o caminho CUDA, os testes abaixo exercitam reutilização sem reler a base residente, variação de K e candidatos, troca de página, filtros, rollback e alterações SQLite de outra conexão. O primeiro comando pressupõe o binário release compilado com a feature GPU.

    $env:AMPERE_TEST_GPU = "1"
    python db/test_db.py
    cargo test --locked --features gpu --lib -- --ignored
