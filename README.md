# Setup

1. Create a folder named `data`.

2. Download the dataset from Kaggle:

   https://www.kaggle.com/datasets/arevel/chess-games

3. Extract the downloaded archive.

4. Place `chess_games.csv` inside the `data` folder.

Directory structure:

```text
ChessPredictor/
├── data/
│   └── chess_games.csv
├── train.py
└── requirements.txt
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

6. Run:

```bash
python train.py
```
