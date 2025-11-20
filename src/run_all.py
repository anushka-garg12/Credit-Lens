"""Entry point to run the full Credit Lens workflow."""

try:
    from .data_prep import main as prep_main
    from .train_pd_model import main as train_main
    from .monitoring import main as monitor_main
except ImportError:
    from data_prep import main as prep_main
    from train_pd_model import main as train_main
    from monitoring import main as monitor_main


def main() -> None:
    print("Step 1: data preparation")
    prep_main()
    print("Step 2: model training")
    train_main()
    print("Step 3: monitoring")
    monitor_main()


if __name__ == "__main__":
    main()
