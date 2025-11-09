# run_simulation.py
from environment import initialize_environment
from navigation import navigate_with_successive_bubbles_escape
from reporting import generate_summary_and_charts
from config import SEED, BUBBLE_RADIUS, RESULTS_DIR
import os

def main():
    grid, foam, ROBOT_POS, GOAL_POS = initialize_environment(seed=SEED)
    path, frames, metrics, gif = navigate_with_successive_bubbles_escape(
        grid, foam, ROBOT_POS, GOAL_POS,
        bubble_radius=BUBBLE_RADIUS,
        foam_decay=0.01,
        revisit_penalty=0.2,
        revisit_window=100,
        max_steps=5000,
        frame_every=3,
        save_gif=True,
        run_id="run_main"
    )
    print("Execução finalizada. Métricas:", metrics)
    # gerar resumo e gráficos
    out = generate_summary_and_charts(out_prefix=f"summary_{metrics['timestamp']}")
    print("Relatório e gráficos gerados:", out)

if __name__ == "__main__":
    main()
