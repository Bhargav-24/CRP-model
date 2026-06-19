"""
Lichess Web Extension Predictor
================================

This module shows how the trained model will be used in the web extension.

FLOW:
1. Extension scrapes: 
   - Your Elo, opponent's Elo → EloD, AvgE
   - Time control → TC_E
   - Your opponent's last 20 games

2. For each opening the opponent played:
   - Calculate their personal win rate with that opening (last 20 games)
   - Apply Laplace smoothing to handle small sample sizes
   - Model predicts outcome for that opening
   - Weight prediction by opponent's personal performance

3. Show recommendations:
   - Openings where opponent has LOW winrate + model predicts low Black win → RECOMMENDED
   - Openings where opponent has HIGH winrate + model predicts high Black win → NOT RECOMMENDED

Example:
-------
Opponent info:
- EloD: +150 (they're stronger)
- AvgE: 1900
- TimeControl: Rapid

Their last 20 games:
- E4: 8 wins, 2 losses (80% - good at this!)
- D4: 4 wins, 6 losses (40% - weak at this)
- C4: 6 wins, 4 losses (60% - decent)

Predictions:
- E4: Model says White wins 65% → Opponent strong here → NOT RECOMMENDED
- D4: Model says White wins 55% → Opponent weak here → RECOMMENDED  
- C4: Model says White wins 60% → Opponent okay here → NEUTRAL
"""

import pandas as pd
import joblib
import numpy as np
from typing import Dict, List, Tuple

class LichessOpeningAdvisor:
    def __init__(self, model_path='model.pkl', encoder_eco_path='encoder_eco.pkl', 
                 encoder_tc_path='encoder_tc.pkl'):
        """Load trained model and encoders"""
        self.model = joblib.load(model_path)
        self.le_eco = joblib.load(encoder_eco_path)
        self.le_tc = joblib.load(encoder_tc_path)
    
    def calculate_opponent_opening_stats(self, 
                                        opponent_games: List[Dict],
                                        alpha: float = 1.5,
                                        beta: float = 2.0) -> Dict[str, float]:
        """
        Calculate opponent's win rate for each opening using Laplace smoothing.
        
        Args:
            opponent_games: List of dicts with 'opening' (ECO) and 'result' (from opponent's perspective)
            alpha: Laplace smoothing parameter (pseudocount wins)
            beta: Laplace smoothing parameter (pseudocount games)
            
        Returns:
            Dict mapping opening → win_rate with smoothing
        """
        opening_stats = {}
        
        for game in opponent_games:
            eco = game['opening']
            result = game['result']  # 1 if opponent won, 0 if lost
            
            if eco not in opening_stats:
                opening_stats[eco] = {'wins': 0, 'total': 0}
            
            opening_stats[eco]['wins'] += result
            opening_stats[eco]['total'] += 1
        
        # Apply Laplace smoothing: (wins + α) / (total + β)
        opponent_opening_rates = {}
        for eco, stats in opening_stats.items():
            smoothed_rate = (stats['wins'] + alpha) / (stats['total'] + beta)
            opponent_opening_rates[eco] = smoothed_rate
        
        return opponent_opening_rates
    
    def predict_for_opening(self,
                           opening_eco: str,
                           elo_diff: float,
                           avg_elo: float,
                           time_control: str) -> Tuple[float, float, float]:
        """
        Predict outcome probabilities for a specific opening.
        
        Returns:
            (black_win_prob, draw_prob, white_win_prob)
        """
        # Encode categorical features
        try:
            eco_encoded = self.le_eco.transform([opening_eco])[0]
        except ValueError:
            # Unknown opening, use average
            eco_encoded = len(self.le_eco.classes_) // 2
        
        try:
            tc_encoded = self.le_tc.transform([time_control])[0]
        except ValueError:
            # Unknown time control
            tc_encoded = len(self.le_tc.classes_) // 2
        
        # Create feature vector
        X = np.array([[elo_diff, avg_elo, eco_encoded, tc_encoded, 0.5]])  # 0.5 is default EcoW
        
        # Get probabilities: [black_win, draw, white_win]
        proba = self.model.predict_proba(X)[0]
        
        return float(proba[0]), float(proba[1]), float(proba[2])
    
    def get_recommendations(self,
                           your_elo: float,
                           opponent_elo: float,
                           time_control: str,
                           opponent_games: List[Dict],
                           candidate_openings: List[str],
                           alpha: float = 1.5,
                           beta: float = 2.0,
                           num_recommend: int = 3) -> Dict:
        """
        Generate opening recommendations.
        
        Args:
            your_elo: Your rating
            opponent_elo: Opponent's rating
            time_control: e.g., "5+0", "10+0", "30+0"
            opponent_games: Their last 20 games [{'opening': 'E4', 'result': 1}, ...]
            candidate_openings: List of ECO codes to consider
            alpha, beta: Laplace smoothing params
            num_recommend: How many to recommend/warn against
            
        Returns:
            Dict with 'recommended', 'neutral', 'not_recommended' openings
        """
        # Calculate opponent stats
        opponent_rates = self.calculate_opponent_opening_stats(opponent_games, alpha, beta)
        
        # Predict for all candidate openings
        elo_diff = your_elo - opponent_elo
        avg_elo = (your_elo + opponent_elo) / 2
        
        predictions = []
        
        for eco in candidate_openings:
            bw_prob, d_prob, ww_prob = self.predict_for_opening(eco, elo_diff, avg_elo, time_control)
            
            # Your win rate prediction (White)
            model_white_win = ww_prob
            
            # Opponent's personal rate with this opening (from their games)
            opponent_rate = opponent_rates.get(eco, 0.5)
            
            # "Not good for us" = opponent has high rate AND model predicts low white win
            # "Good for us" = opponent has low rate OR model predicts low black win
            desirability = model_white_win - opponent_rate
            
            predictions.append({
                'opening': eco,
                'model_white_win': model_white_win,
                'opponent_rate': opponent_rate,
                'desirability': desirability,
                'black_prob': bw_prob,
                'draw_prob': d_prob,
                'white_prob': ww_prob
            })
        
        # Sort by desirability
        predictions.sort(key=lambda x: x['desirability'], reverse=True)
        
        return {
            'recommended': predictions[:num_recommend],
            'not_recommended': predictions[-num_recommend:],
            'all': predictions
        }


# ===== EXAMPLE USAGE =====
if __name__ == "__main__":
    advisor = LichessOpeningAdvisor()
    
    # Example: You're 1800, opponent is 1900, playing Rapid
    your_elo = 1800
    opponent_elo = 1900
    time_control = "10+0"
    
    # Opponent's last 20 games (simulated)
    opponent_games = [
        {'opening': 'E4', 'result': 1},  # Won
        {'opening': 'E4', 'result': 1},  # Won
        {'opening': 'E4', 'result': 0},  # Lost
        {'opening': 'D4', 'result': 1},  # Won
        {'opening': 'D4', 'result': 0},  # Lost
        {'opening': 'D4', 'result': 0},  # Lost
        {'opening': 'C4', 'result': 1},  # Won
        {'opening': 'C4', 'result': 1},  # Won
        {'opening': 'C4', 'result': 1},  # Won
    ]
    
    candidate_openings = ['E4', 'D4', 'C4', 'Nf3', 'G3']
    
    results = advisor.get_recommendations(
        your_elo=your_elo,
        opponent_elo=opponent_elo,
        time_control=time_control,
        opponent_games=opponent_games,
        candidate_openings=candidate_openings,
        num_recommend=2
    )
    
    print("\n" + "="*70)
    print("OPENING RECOMMENDATIONS vs opponent")
    print("="*70)
    
    print("\n✅ RECOMMENDED OPENINGS:")
    for pred in results['recommended']:
        print(f"   {pred['opening']:6s} - Your winning chances: {pred['white_prob']:.1%} "
              f"(Opponent win rate: {pred['opponent_rate']:.1%})")
    
    print("\n❌ NOT RECOMMENDED OPENINGS:")
    for pred in results['not_recommended']:
        print(f"   {pred['opening']:6s} - Your winning chances: {pred['white_prob']:.1%} "
              f"(Opponent win rate: {pred['opponent_rate']:.1%})")
    
    print("\n" + "="*70)
