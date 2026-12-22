from pathlib import Path
import sys

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
import run_batch_4 as rb

rb.DEFAULT_ROOT = Path(__file__).resolve().parents[1] / 'runs/shallow4'
rb.SEED_BASE = 627_700_000
rb.RECIPES = {
    'S001': ('train', [12, 8]),
    'S002': ('evaluation', [0, 1]),
    'S003': ('train', [0, 1, 8]),
    'S004': ('evaluation', [1, 16, 8]),
}

if __name__ == '__main__':
    rb.main()