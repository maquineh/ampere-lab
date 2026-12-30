"""Offline retrieval fixture. No network or production data. Python 3.10+."""
import json
import os
import subprocess
import sys
from pathlib import Path

# Synthetic incident descriptions and two query styles per expected document.
CASES = [
    ("oracle", "ORA-17002 Oracle timeout ao obter conexão JDBC do pool.",
     "Oracle timeout JDBC", "Já resolvemos demora para abrir sessão no banco de dados?"),
    ("logout", "Keycloak logout OIDC falha com post_logout_redirect_uri inválida.",
     "Keycloak logout OIDC", "Como voltar ao portal depois de sair da conta?"),
    ("cache", "Infinispan ISPN000078 falha na descoberta dos membros do cluster.",
     "Infinispan ISPN000078", "Por que os nós do cache não se enxergam?"),
    ("ci", "GitLab Runner retorna HTTP 413 ao enviar artifacts do pipeline.",
     "GitLab artifacts 413", "O pacote da compilação ultrapassou o limite de envio."),
    ("queue", "RabbitMQ redelivery duplicou pagamentos após perda de ACK do consumidor.",
     "RabbitMQ perda ACK", "Como evitar processar uma cobrança duas vezes?"),
    ("gpu", "CUDA out of memory ao criar índice vetorial na VRAM.",
     "CUDA VRAM", "Faltou espaço na placa de vídeo para os embeddings."),
    ("access", "GitLab revogação de membership deve invalidar o acesso ao repositório.",
     "GitLab revogação membership", "Um ex-integrante ainda consegue consultar código privado."),
    ("proxy", "HAProxy HTTP 504 por timeout de resposta do backend.",
     "HAProxy 504 timeout", "O servidor de aplicação demorou a responder ao balanceador."),
    ("migration", "Flyway checksum divergente após alteração de migration aplicada no PostgreSQL.",
     "Flyway checksum", "Script de atualização do banco foi editado depois da execução."),
    ("mail", "Falha DMARC por desalinhamento entre remetente e assinatura DKIM.",
     "DMARC DKIM", "Por que as mensagens acabam na caixa de spam?"),
    ("storage", "RustFS S3 AccessDenied na política de leitura do bucket.",
     "RustFS AccessDenied", "Permissão negada ao baixar objetos armazenados."),
    ("jwt", "JWT recusado por audiência incorreta no access token do Keycloak.",
     "JWT audiência Keycloak", "A API rejeita a credencial emitida para outro cliente."),
]


def evaluate(binary):
    with subprocess.Popen([str(binary.resolve()), ":memory:"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True, encoding="utf8") as worker:
        def call(**body):
            print(json.dumps(body), file=worker.stdin, flush=True)
            reply = json.loads(worker.stdout.readline())
            if "error" in reply:
                raise RuntimeError(reply["error"])
            return reply["result"]

        if not call(op="stats")["version"].startswith(("0.6.", "0.7.")):
            raise ValueError("expected Ampere Lab 0.6 or 0.7")
        if call(op="upsert", items=[dict(id=i, text=t) for i, t, *_ in CASES]) != len(CASES):
            raise RuntimeError("incomplete ingestion")
        for mode in ("flat", "hybrid"):
            for col, style in [(2, "literal"), (3, "paraphrase")]:
                ranks = {}
                for case in CASES:
                    hits = call(op="search", mode=mode, text=case[col], k=3)
                    ids = [hit["id"] for hit in hits]
                    ranks[case[0]] = ids.index(case[0])+1 if case[0] in ids else None
                found = [r for r in ranks.values() if r]
                print(json.dumps(dict(mode=mode, style=style, top1=found.count(1),
                                      top3=len(found), total=len(CASES),
                                      mrr3=round(sum(1/r for r in found)/len(CASES), 4),
                                      ranks=ranks)))
        worker.stdin.close()
        if worker.wait(timeout=10):
            raise RuntimeError("worker failed")


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("target/debug/vector" + (".exe" if os.name == "nt" else "")))
