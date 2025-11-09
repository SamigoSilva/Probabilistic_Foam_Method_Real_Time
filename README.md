# Experimentos — Espuma Probabilística (versão de exemplo com grid-search reduzido)

## Objetivo
Script de exemplo que executa uma pequena **grid-search 2×2×2** sobre parâmetros do algoritmo de navegação baseado em espuma probabilística, grava métricas, gera gráficos comparativos e relatório textual.

---

## Arquivos gerados
Todos os resultados são salvos dentro da pasta `resultados/`:

- `resultados/metrics_log.csv` — histórico acumulado (uma linha por execução).
- `resultados/*.gif` — GIFs gerados por execução (se frames forem produzidos).
- `resultados/charts/*.png` — gráficos comparativos (steps, time, success).
- `resultados/reports/summary_<timestamp>_report.txt` — relatório interpretativo automatizado.
- `resultados/frames_example/` — frames PNG usados para compor GIFs (opcional).

---

## Dependências
Recomendado:
- Python 3.8+
- numpy
- matplotlib
- pillow (PIL) — para salvar GIFs via PIL
- (opcional) pandas — não obrigatório para o script de exemplo

Instalação rápida:
```bash
pip install numpy matplotlib pillow
